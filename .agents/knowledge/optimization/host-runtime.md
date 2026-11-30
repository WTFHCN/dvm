# Host 与动态运行时优化：真实调用开销及整网收益

## 1. 区分不同层级的开销

同一个训练/推理 step 中包含框架图捕获或重编译、wrapper、view 计算、内存分配、CPU dispatcher、kernel launch、Device 计算、通信和同步等待。如果 Device task 时间几乎不变但同步 E2E 有明显差距，瓶颈可能在 Host 或等待，而不应继续尝试缩小 Device CCE 指令数。

| 现象 | 可能的性能成因 | 对应可优化的对象 |
| --- | --- | --- |
| wrapper 多次 view/permute/reinterpret | metadata 与通用 dispatcher 固定开销 | 保持 storage 契约的直接 view |
| 大量短输出和 workspace alloc | dispatch 分配路径、shape 规划、allocator 等待 | 合适的 device 快速分配/复用 |
| 动态输入多轮调用时 Host 慢或行为异常 | Normalize、tiling、CodeGen 与动态状态/线程耦合 | 按本轮快照规划、独立 workspace 与恢复语义 |
| 整网 task sum 大，step 耗时变化小 | 任务并行、通信、Host 和 Device overlap | 实际临界路径与调用频次 |
| Device 同 shape 同 DAS 异常 | binary、内存页/地址、实际执行路径或同步不同 | [内存优化](memory.md)和[流水优化](pipeline.md)的受控对照，非 Host 代换 |

CPU dispatcher 与 Device VM Scalar 是不同对象。当 wrapper Trace 和设备 Profile 显示不同瓶颈时，分别用相应的时间与任务统计解释。对 VMM 触发的分配回收等待，不能只保留 Device Event 的改善作为 E2E 结论。

## 2. Metadata 快路与输出快速分配

### 2.1 纯 view 不是 GM Copy

很多 permute、reshape、reinterpret 只是改变 size/stride/storage offset。若真实 tensor 不需新增存储，可通过目标 adapter/版本的轻量 metadata-only fast path（历史 PyTorch lowering/wrapper 有 `reinterpret_tensor` 等入口）降低通用 ATen dispatcher 及重复 layout 计算的固定成本。若原本就是 view，则性能收益是 Host 减少，不声称减少 GM Copy。

正确性取决于真实物理 storage、offset、stride、bounds、size、dtype 与 device；涉及重叠 view、必须物化的非连续 reshape、对外 alias 或捕获限制时不能无条件走快路。metadata 的来源也重要：FakeTensor/Meta 的 stride 和 eager 的真实输出若不一致，后续 codegen 可能生成错误的连续/转置假设。例如历史 adapter 诊断中，同一逻辑 `[151936,2560]`，FakeTensor stride 为 (1,151936)、eager 为 (2560,1)。其修正应针对产生错误布局的 Meta/推导，而不是在任意下游消费者增加 copy 掩盖差异。

### 2.2 减少分配调用固定开销

在目标 backend 确实提供快速分配入口时（历史 `_empty_strided_npu`），可评估减少通用 dispatcher/包装开销；真实输出内存分配仍存在。非默认 device、dtype/requires_grad、原始 stride、deterministic empty 填充、pinned memory、共享/别名、异步执行生命周期、capture 等条件可能决定是否需保留原路径。不能通过常量化输出 shape 或缩小分配范围来改变调用契约。

MobileBERT 的历史测量中，wrapper 曾存在约 458 次 permute、266 次 empty_strided。通过 metadata view 和快分配相关优化，严格精度通过，结果为：

| 工作负载 | Device 时间（ms） | E2E 时间（ms） |
| --- | ---: | ---: |
| MobileBERT MLM | 8.55→8.43 | 36.56→26.11 |
| MobileBERT QA | 7.16→7.06 | 39.09→29.03 |

此例的大部分收益发生在 Host/E2E，而非 Device kernel 计算；这些是历史工作负载的实际对照而不是任意网络的比例。快分配策略若造成更多 Host allocator 等待或剧烈改变内存映射，也需按整次调用重新衡量。

## 3. 动态 shape 的规划与执行状态

DVM 的 Host 图对象与设备运行数据存在不同生命周期。动态 shape 要从本次实际输入获取 size、stride、地址、symbol 等，并且 Normalize、tiling、CodeGen、workspace 估计和执行可能在不同线程或时点发生。仅用上次 shape 的内部对象或本次执行时正在改写的对象规划 workspace 可能造成多余工作、错误容量或动态状态残留。

一种历史方案以独立 builder 产生 workspace_kernel，由调用线程按本次输入快照完成规划，主 kernel 保持实际执行职责。适用条件与代价包括：

- 规划与执行要使用等价的图、Kernel 模式和本轮真实 shape/stride/symbol；规划对象的 owner/borrowed metadata 生命周期必须覆盖读取，不能复制悬空的图指针。
- 带有 Mix/VF/ExtOut、动态 Normalize 临时替换、物理 layout 修正或特定 fusion pass 的图，需要区分持久配置、临时状态、当前调用的生成产物。规划不能影响主执行图中下一轮仍使用的状态。
- 运行时 workspace 大小需反映真实 stage、SplitK、CV staging、归约和外部输出。返回值一致与实际可执行是两种不同的证据；如果存在多线程/并发调用，不能共享会被另一调用改写的本轮元数据。
- 合适的优化可减少不必要的重复 Normalize/CodeGen、锁等待或分配；若为隔离状态引入整图重复构建，也要衡量 Host wall 与 workspace 大小。缓存仅在 key 覆盖真实 shape、布局、配置与生命周期语义时成立。

基线 DVM 相关入口位于 `src/pybind_api.cc`、`src/dvm.cc`、`src/kernel.cc`、`src/xkernel.cc` 和 `src/code.cc`。历史 workspace_kernel 等名称或机制依其分支为准，不承诺当前代码具有同名接口。

动态状态的正确性需要跨轮证据，而非单 Shape 运行：例如 A→B→A 序列，A/B 单独运行成功也不能说明临时对象、load、配对 set/wait 和 workspace relocate 都被恢复。一个历史多轮问题表现为 A→B 后第二轮缺 Load/对应 set，而 B 单独正常；当时的证据为 C220 生成码和修复后 C310 simulator，不是原现场设备挂死的复现。在这类状态未弄清前，仅依靠省掉一轮规划或同步可能掩盖错误。

## 4. 整网性能：从计算图到真实任务

框架的 FX/AOTAutograd 图、lowering、wrapper output_code、DVM bytecode 与 Device Trace 不是一一对应。单个 graph node 可生成 fallback 或多个 DVM/ACLNN task；多个 graph node 也可合并为一个 kernel、一个 VF 或一个 MIX 的完整调用。MatMul 还可能含 Layout 转换、初始化、多个 Cube stage、Cast 与 epilogue。

对于候选优化 i，在一次同步 step 中调用频次为 fi、单次等价逻辑调用的设备差值为 Δti，可用 `fi * Δti` 估算减少的工作量，排序哪类优化值得投入。若图有重叠、通信或某些 task 不在临界路径，工作量节省不一定等于 wall time 节省；只有对同一配置、输入、训练/推理条件、预热、同步边界实测的 step 差值才能量化 E2E。Host 部分同样可能与 Device overlap。

可靠的对照对应同一实际路径：相同 revision/工具链、实际加载的 kernel binary、输入物理布局、模型参数及输出语义；A 已经存在时，评估 B 的增量比较 A 与 A+B，而不是拿另一个原始基线计算 B。逐项增量来自不同前置组合；独立的无优化和最终组合复跑另记。统计 profile 时要将实际 Task ID/调用和包含的所有阶段匹配，不能只挑耗时最大的主 task 或用全 profile 中并发任务总和代替 wall time。

历史快慢 MoE 归档中，step 911.5/877.8 ms；不同 wheel 分档稳定，external launch 的对照出现约 +36.3% 延迟，而 DVM 原生或模拟器未能复现同幅度变化，未完成最终回网闭环。bin/入口布局等只能作为候选，不应把该现象写成已确认的单一 DVM 算法回退原因。

## 5. 整网组合实例：Qwen3-4B 训练

历史环境：单卡 Ascend950PR、CANN 9.3、torch 与 torch_npu 2.13、DVM 20ef71e、Qwen3-4B BF16 全参数训练、B=2、S=2048、CV=1/VF=2。每组 10 步预热、3 轮×10 步采样，取轮均值中位数。此前的系列配对实验记录：

| 优化 | 相应真实任务数/step | 相对该项前置配置的同步 step 节省 |
| --- | ---: | ---: |
| FFN 反向 GEMM 接两路 SwiGLU backward | 72→36 | 5.00 ms |
| 4 个 view 表达 GQA 短归约 | 216→72 | 4.16 ms |
| dW GEMM 直接写参数物理布局 | transpose/copy 256→1 | 19.13 ms |
| AdamW 联合参数及两份动量更新 | 3184→398 | 53.16 ms |

独立无优化与最终组合复跑为 **526.60→447.26 ms/step**（约 15.1% 时延降低，按这组独立基线计算）。前四行是递进的配对贡献，不能直接相加后声称等于独立复跑的差；也不能从其中的任务减少数算出其他网络的收益。

- FFN 对应[CV 流水](pipeline.md)和[算法与图融合](algorithm-fusion.md)中的 post fusion，GQA 对应[组内归约切分](tiling.md)，dW 与 AdamW 是图级减少物化/调用的例子。
- 组合的功能约束不仅是 loss：训练的梯度及参数需要正确，对 AdamW 应使用等价梯度跨 step 比较参数和一/二阶动量、step 等状态，避免联合更新改变数值或跳步语义。
- 另一个历史 GQA 单换 DVM 库的 step 对照是不同基线，不可混入上表。DeepSeek/torchtitan 的历史 100-step 组合（转置改进、view level、cat 策略、int64 修复等）TPS 3224.8→3444.1（+6.8%）、显存 55.12→53.74 GiB，也不能按单项优化归因。不同网络、SoC、CANN、模型批量/序列长度都可能改变主要开销。

整网优化最大的可复用结论是确认实际计算/调用链并按真实频次量化，而不是把某个 Kernel 微基准的倍数当作整个模型的倍数。
