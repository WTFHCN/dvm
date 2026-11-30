# 内存优化：数据流量、驻留与地址翻译

## 1. 实际流量与瓶颈

DVM 的访存成本取决于**物理数据通路**。典型 Vector 经过 GM/L2→UB→Vector→UB→GM；典型 Cube 经过 GM/L2→L1→L0A/L0B→L0C→输出。View、padding、Cast、SplitK、CV staging 都可能改变搬运量或者路径。逻辑 tensor 的 numel×itemsize 只是有用数据量。

| 瓶颈 | 可能的成因 | 对应优化方向 |
| --- | --- | --- |
| MTE2 active 高，带宽随核数增加停止增长 | HBM 流式带宽已经饱和，数据重复读 | 减流量、调整访问顺序或复用 |
| MTE2 长尾，但同 shape 的大部分调用正常 | 输入实际地址、页粒度、TLB、ND2NZ 或 cache 状态不同 | 固定指令与布局，改变单个地址属性 |
| MTE2/MTE3 短小操作很多 | 非连续 stride、padding、burst 太窄、低效 tail | [分型与批量搬运](fractal.md) |
| UB 峰值高、反复 Load/Store、Tile 小 | 存活区间重叠、scratch、双缓冲、宽类型 partial | 内存生命周期、[切分](tiling.md)、寄存器复用 |
| L0C partial 反复回写 | L1 输入复用或 K 分段牺牲完整累加 | 保留 L0C 累加、减少 partial 往返 |

对于一条规则 DMA 指令，搬运字节近似 `nBurst × lenBurst × 搬运单位字节`；对于多层循环、body/tail、repeat 和多核执行，需要对实际发射数分别求和。地址步长由 burst 长度和 gap 决定，gap 不是实际传输字节；不连续的小 burst 仍可能引入较大的 cache line 流量。对按 byte、element、32B block 或 fractal 编码的字段不可混用。DMA 指令字节和 HBM 真实读写也不同，后者受 cache hit、line fill、writeback 等影响。

- 有效带宽 `BW_useful = 有效业务字节 / 完整 device time`；若比较 DMA 路径的吞吐，也可用实际发射的搬运字节，但必须注明口径。同一 kernel 的 MTE2 busy 比率不等于物理 HBM 利用率。
- 对一个中间张量，若原本必须先写 GM 再读，融合后直接在片上消费，理论可少一次写加一次读（有效字节约 `2 × numel × itemsize`）。若原本读命中 L2，则不是等额减少 HBM；若存在外部消费者、保存值或额外 layout 转换，同样不能直接减掉全部字节。
- Device Task、DAS 与指令的职责不同。`src/isa.h` 定义字节码字段，`src/ops.cc` 生成具体访问编码，`src/vm_aiv.cce`、`src/vm_aiv_c310.cce` 解码后发射访存指令；Cube 访问还涉及 `src/ops_m.cc`、`src/vm_aic.h` 和对应 CCE 实现。性能的真实对象是实际加载的 Device binary。

## 2. HBM/L2：工作集、带宽平台、多核访问

流式带宽和 L2 热读不是同一硬件指标。固定 DMA 路径、每次 transfer bytes、每核访问模式与执行量，改变参与核数；独立区域的总工作集远大于 L2 时，观察流式带宽平台；反复访问可驻留 L2 的小工作集，则反映 cache 路径吞吐。避免让所有核只读同一地址而误将复用结果作为 HBM 带宽。

历史 GM→L1 带宽对照：

| 环境与工作集 | 实际参与核数 | 吞吐 |
| --- | ---: | ---: |
| 950PR，64 KiB/transfer，约 1 GiB 流式工作集 | 14 | 1.633 TB/s |
| 同一流式 workload | 28 | 1.634 TB/s |
| 950PR，每核 1 MiB 的热小工作集 | 28 | 4.592 TB/s |
| 910B3 的独立历史实验，1～20 Cube 核扫核 | HBM 平台 / L2 末端 | 约 1.40 / 4.85 TB/s |

这些是特定传输和访问模式的历史实测，不是设备带宽规格。14→28 核的流式数据几乎不变，说明对该 workload 继续加核不能显著提高此路径的总吞吐；小工作集明显更快说明 L2 驻留与真实地址模式有意义。

**复用和 cache 策略：**

- MatMul 固定 A 的多个 N Tile 或固定 B 的多个 M Tile 可以减少输入重复访问；调整输出 tile 遍历、batch fold、swizzle 或 K/slice 起点错峰，可以改变多核命中与争用。是否有效取决于各核同时访问的地址、实际 L2 工作集、驻留时间与负载。
- 热区域要考虑其他核组、输出及 workspace 的共同 footprint；大工作集不一定全部留 L2，局部 hot tile 仍可能有复用价值。一次性流式 load 在实际指令支持时可试不分配或较弱 cache hint，保护反复访问的热点；reservation 会挤压其他流量，不能一律启用，更不能用历史地址位编码替代目标工具链的 hint 定义。
- 主区连续并对齐，tail 独立处理。UB/L1 bank 冲突可以由相同计算及工作集的 stride/offset 对照定位，不能仅凭历史 bank 数或静态容量认定冲突。多个核或 V 子核共享 DMA 等资源时，单核吞吐不能线性推到满核。
- 为 L1 复用输入，不应迫使 L0C FP32 累加频繁写 GM。一个每 tile 只写最终结果的方案，可能优于读得少但反复写读 FP32 partial 的方案。K 分段和容量权衡见[切分优化](tiling.md)。

## 3. L1/L0、UB 和工作区复用

Cube 的 L1 A/B 驻留、L0A/L0B 子块及 L0C FP32 累加是不同容量约束。L1 K0 depth 与发往 L0 的指令 K slice 未必相等。矩阵转置、ND/NZ、dtype、对齐、双缓冲、bias 与 Fixpipe 共同决定物理 footprint。减少某一级的用量不保证可以一比一增加另一层的 Tile。

Vector 内存按**同时存活的物理区域**计：

`UB_peak = max_t(同一时刻所有独立存活 UB 区域的字节 + 必须的 scratch/staging)`

对可合法 alias 的 buffer 只计一次。字节码、固定预留和访存对齐另计。不能以所有图节点的逻辑 tensor 大小之和估计峰值；也不能因为输入的最后一个计算 op 已完成就忽略尚未消费完的 MTE3 写回。若每元素额外引入 FP32 partial、第二槽或者 padding，它们会压缩合法 Tile，并改变每核固定开销。

| 方式 | 实际减少什么 | 必要边界 |
| --- | --- | --- |
| 原 buffer 接管或 in-place | 重复 UB Copy 与峰值 | 真实物理域/stride 相同；旧值不再被计算、Store、外部用户引用；目标 op 允许 alias |
| slot/workspace 回收 | 中间 GM 或 UB 存储占用 | 前一消费者完成且写回可见；不同 reduce 或并行 group 的 partial 不重叠 |
| 片上 compact 与短 partial 合批 | padding 传播、碎片 DMA 与发射 | 保留真实 GM stride、mask、尾部及合法累加顺序 |
| SIMD-VF 复用寄存器 | 多个中间值 VReg↔UB 往返 | 寄存器压力与混合位宽不能引起更差的 Tile 或计算组织 |
| 双缓冲 | 隐藏搬运等待 | 额外的 slot 占用不得抵消并行收益；复用时仍有依赖 |

`src/kernel.cc` 中 Vector tiling 和内存分析、`src/ops.cc` 中各访问/归约/Broadcast Emit、`src/pass.cc` 中相关 buffer 与 RemovePad 变换，可用于确定实际峰值变化。[流水优化](pipeline.md) 详述 CV 两槽 workspace 和 UB staging；[算法与图融合](algorithm-fusion.md) 详述 ReduceJoin 紧排、identity Broadcast、AtomicCum 等有效数据复用。

## 4. FSDP flat storage 与实际参数对齐

矩阵地址由 storage base 加实际 storage offset 得到，base 对齐不意味着被 flatten 的内部权重仍满足期望对齐。dtype、前置参数 numel、padding 与 FSDP 的 flatten/unflatten 顺序会影响消费者地址。例如一个地址按 512B 计算余 64，和余 0 的地址，在同一 MM 的相同指令和 shape 下可能走不同效率的搬运路径。

适用的优化是使用目标版本现有对齐机制，根据**实际内部参数起点**计算合法的 numel padding，而不是对所有消费者调用 contiguous。若所需字节对齐为 `A`、当前逻辑起点字节为 `o`，到下一个边界的偏移为 `(A - o % A) % A`；还须检查 dtype 元素粒度和共享 storage 布局。多个参数必须逐个按其实际消费者地址约束，保存原 alias、参数内容及梯度、分片语义，并核算显存和通信 padding 的开销。

历史 910B2C 目标调用中，修正内部 weight 对齐后 MM 11.756→5.173 ms、MM+GELU 33.326→14.939 ms，正常地址对照近似不变。收益是目标慢调用的实测改善，不是整个训练 step 的收益，也不能据此将 512B 解释为所有 SoC/所有指令的普遍硬约束。最有区分力的实验是同一 binary、计算、布局和内容，仅让一个输入的实际地址变化，并和正常地址同时比较。

## 5. 页粒度、TLB、allocator 与 VMM

同样的逻辑 MM 和 DAS 可因物理内存映射不同而具有不同 MTE2 行为。4 KiB 页与 2 MiB 页的地址翻译粒度相差 512 倍；分散 load 在小页上可能引发更多 TLB miss 和页表访问，进而产生长尾。页粒度也受 allocator、VMM、内存压力、释放回收历史影响。

- 目标 CANN 的指针属性接口（如支持的 `aclrtPointerGetAttributes`）可核实分配设备/位置、pageSize 等实际字段；应按目标版本的 ABI 解释。这是映射属性，不是物理页地址或带宽测量，也不能用虚拟地址低位推断页粒度。
- 受控对照保留相同 kernel/binary、shape、stride、其他输入、workspace、内容、输出与计时范围，仅改变 A、B、输出或 workspace 之一的分配属性。固定 TLB/MTE2 指标口径，记录压力状态和正常对照。小页与大页的性能差异如果只在某个变换上出现，不能直接归因为任意 SplitK 状态或代码生成变化。
- 算法侧可减少跨页访问的重复读、尝试不同 K 分工与访问顺序。但正常大页的吞吐和 partial/同步代价也必须计入。如果 K 长度与分核标记混淆，还会引入正确性问题，见[大 K 切分](tiling.md)。
- 分配侧可评估目标 allocator 的 expandable_segments、VMM 路径、fallback/retry/reclaim。通过保留大页避免 Device 慢计算的方案可能把时间转移到 Host 分配、回收或等待；Device Event 不能覆盖调用前的所有分配等待，完整 workload 还受显存峰值和 allocator 选择影响。

| 历史受控结果 | 相同工作负载下的观察 | 证据边界 |
| --- | --- | --- |
| 910B3 / CANN 9.1，MatMul | 2 MiB 约 4.08 ms；单侧/双侧 4 KiB 约 110/205 ms | 结果正确；TLB miss 指标在小页 case 大幅升高（约 49.7%～99.3%，大页近零）；是本地复现，原 910C 现场没有确认 |
| 同原 wheel、queue=1 的两类受控内存压力实验 | 109.93/123.41→约 4.09 ms，页从 4 KiB→2 MiB | VMM/回收策略实验；该 Device Event 不含人为 gate 下的回收等待，不能当作整体分配性能或训练收益 |

同一系列小页实验还测试了算法侧临时 K-parallel 原型：在不改变输入实际地址、首段初始化和末段后处理的条件下，让不同核组承担中间 FP32 atomic-add 阶段的不同 K 区间。全部四种组合的输出检查通过：

| A/B 页粒度 | 原路径 (ms) | K-parallel 原型 (ms) |
| --- | ---: | ---: |
| 2 MiB / 2 MiB | 4.08 | 4.24 |
| 4 KiB / 2 MiB | 110.46 | 9.39 |
| 2 MiB / 4 KiB | 109.90 | 9.23 |
| 4 KiB / 4 KiB | 204.65 | 18.74 |

这是本地 910B3 / CANN 9.1 定向实验，不是已发布默认 tactic；正常大页稍有回退，小页也未恢复到大页基线。它说明页异常既可从分配策略改善，也可从 K 区间访问方式减轻，不能因小页 case 有收益就给所有大 K 或确定性路径改分工。

对于真正受地址/页限制的 workload，优先衡量可重复的大页/小页对照，而不是只重调 Tile。对于流式带宽、DMA 粒度或算法重复读造成的瓶颈，则不能期待靠 allocator 解决。
