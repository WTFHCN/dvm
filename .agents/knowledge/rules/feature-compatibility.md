# DVM 特性之间的兼容条件与冲突

以下区分 **硬限制**（当前实现/指令拒绝或不覆盖）、**条件限制**（满足前提/走特定路径才能组合）与 **性能取舍**（合法但可能互相抵消收益）。依据本仓 `ff6375c`；历史优化案例中的特定分支或硬件常量不自动成为当前全局规则。

## 编译 Pass 的先后关系

`src/pass.cc::CreateOptimizer` 当前生产默认顺序：

- C220：DeadCodeEliminate → EliminateReshape（仅静态）→ EliminateDiamondView → CompactPeakLiveness → ReorderLoad → ReorderStore → InsertRemovePad → VectorDoubleBuffer。
- C310：DeadCodeEliminate → EliminateReshape（仅静态）→ EliminateDiamondView → AxpyFusion → CompactPeakLiveness → VfFusion（mode 非零）→ ReorderLoad → ReorderStore → VectorDoubleBuffer。

这不是声明任意手工 passes 顺序都等价。Tester 默认空 passes，显式 use_pass_opt=True 走生产优化器；非 Split 的 `RtKernelPy::CodeGen` 可通过名称列表替换，Split 路径单独生成。因 `VfFusion` 本身仅检查 mode，Tester 强制选它不能代替 C310 架构判断，须按目标架构选择测试。

## Reduce、View、Spec 和确定性

| 特性组合 | 类型 | 当前限制与处理 |
| --- | --- | --- |
| Reduce → 后续 Pointwise / 多轮 Tile | 条件 | `SpecVector::CodeGen/ReduceTileInfer` 根据归约轴、域和 Tile 容量判断（ReduceTileInfer 同时要求合适的非归约维度）；归约组不能满足条件时进入 FallCodeGen，不能把未归并值直接交给后继。一般结构见 [Kernel 使用](kernel-usage.md)。 |
| 确定性 Sum × 跨核/跨轮 AtomicCum | 硬限制 | ReduceOp 构造为确定性 Sum 保留两份 workspace 和 RedVisitCoder。Emit 按真实轮数选择 EmitDeterm 或局部归约；普通 cum 只有 round 条件成立且 !deterministic_ 时使用。不要以增加 atomic 替换确定性归并。Max/Min 与 Sum 语义不同，不能将该限制扩为所有原子写均禁用。 |
| 确定性 Reduce × RemovePad / DupTiling | 硬限制（对应 Pass/快路） | `InsertRemovePad` 对确定性 Reduce 的直接 Store 不插该优化；`NDAccess::IsSupportView` 排除确定性 Reduce Store/ElementAny Store 的 DupTiling 候选。不是所有确定性计算都不支持 View 或拆 Tile。 |
| RemovePad × Concat/Split | 硬限制（默认 Pass） | InsertRemovePad 在静/动态图中遇 kConcat/kSplitOp 返回；仅接受 2/4 字节数据。跨轮 cum 与 compaction 要保持真实 stride、写回及 partial identity；不能擅自开 Pass 越过限制。 |
| VectorDoubleBuffer × Reduce/RemovePad Store | 条件 | VectorDoubleBuffer 不选其直接 Store 做该双缓冲候选；其他 Load/Store 可按生命期、跨度和规模判断。不能由一处跳过推断整个 Reduce Kernel 不允许双缓冲。 |
| opt_fractal × Concat/Split/Slice | 条件（调度选择） | `VKernelS::SchInit` 在 opt_fractal 与 BuildViewSch 间二选一。FractalSchGen 不是普通 View scheduler 的叠加选项；找不到合适转置会返回 -1 走常规 tiling，不能据此假设普通 View 分段调度仍自动生效。复合 View 走 GeneralViewSchGen 等正确路径。 |
| spec × 其它 flags | 条件（实现选择） | 旧 SpecVector 构造仅根据 dynamic 选择类型，不能假定传入的 opt_fractal 等其它 flag 被保留；priv1 与普通 spec 的构造、SpecNext/fallback 机制不同，ParallelAdd 也不通过完整 NewKernel 选择器。按 [Kernel 使用](kernel-usage.md) 确认实际实现。 |
| 动态 shape × 静态 Pass / alias 复用 | 条件 | EliminateReshape 默认只在静态运行；符号域相等/仿射及实际 stride 需要证明。动态 Normalize 必须恢复真实输入，复用不得跨活跃值，避免将一次命中固化为所有轮的 metadata。 |

规约实现查 `src/ops.h::ReduceOp`、`src/ops.cc::ReduceOp::Emit`、`src/kernel.cc`、`src/pass.cc`、`src/schedule.cc`。

## Cube、CV、SplitK 和通信

| 特性组合 | 类型 | 当前限制与处理 |
| --- | --- | --- |
| Mix × 多 Cube / Vector 前融合 | 硬限制 | 一个 Mix 只含一个 Cube；依赖的 Vector 前处理需先生成 GM 输入，第二个 Cube 放其他 stage。Post 计算必须能按 Cube tile 分配。 |
| 自动 CV × Reduce/View / 非 K-type GMM | 条件（自动融合限制） | 普通 Split/Eager 的 cube_check 拒绝已有 pattern（Reduce/View 等）；非 K-type GMM area 标记 submitted。手工 Mix、符号 GraphKernel 是不同路径，不能把自动拒绝等同于所有手工后融都不支持。依据 [计算图融合准入](fusion.md#计算图融合准入) 判断。 |
| GatherLoad × CV shard | 硬限制 | GatherLoad 仅 C310，Emit 要求 `k.shard_ == nullptr`；不能直接塞入 Cube shard 的后处理，先走独立 Vector/适当 stage。 |
| C310 CV UB 直通 × FP32 Cube 输出 / externally visible Store / Comm | 条件 | 默认 C220 CubeStoreGM、C310 CubeStoreUB；`MixKernelBase::DoCodeGen` 的 StageIO 选择仅对内部输出生效，FP32 Cube 输出强制 GM。真实外部 Cube Store 绑定实际输出；通信有独立路径。不能用 UB 临时区替代外部语义，GM 路径按别名合法性选择复用或 Ping/Pong workspace。 |
| CV UB 直通 × 大 VF / UB 多 live buffers | 性能取舍 | 需要为 Cube staging（含 16 行 padding）和 Vector subtile 留空间；额外寄存器/UB、Cast、VF 与双缓冲可能缩小 Tile、增加 rounds，需测完整 CV 调用与反压。不是全局互斥。 |
| 内部 SplitK × GMM kSplit_K | 硬限制 | `GmmOp::InferTactics` 明确关闭该组合。GMM kSplit_K 已为每组产生独立 [M,N]，与普通 MatMul SplitK 的 FP32 partial 累加不同；M-type GMM 可在自身条件下使用内部 SplitK。 |
| GMM × ND2NZ | 硬限制（当前 Host tactic） | `CubeOp::InferTactics` 仅对 kCubeOp 选择 NZ input tactic，GMM 不支持该 NZ 转换路径；合法 padding 与实际分组地址另行处理。 |
| C310 × C220 自动补齐/SplitK/BF16 bias cast | 条件（架构分支） | 当前 InferTactics 初始化所有 tactic 后在 C310 提前返回；不能把 C220 的自动 padding、ND2NZ、SplitK、bias cast 策略套到 C310。 |
| 内部 SplitK × 确定性 / CV | 条件 | 当前 CubeOp::InferTactics 未对 deterministic_ 整体关闭 SplitK；必须区别顺序 stage 累加与改变核间加法顺序的并行 atomic 设计。StageCodeGen 保持首段、后续 FP32 partial、尾段 Cast 和 epilogue；后处理不能提前消费未完成的累加。历史某些分支的 partition_k 标志约束也需按目标版本核实。 |
| 通信 × 架构/复杂融合 | 硬限制 + 条件 | 当前 peer/comm 指令在 C220 VM；C310 无相应 dispatch。Vector StaticInit 只接纳一个 comm op，Mix 通信有专用地址和同步路径；不因普通 Pointwise 可融合就假设通信相互堆叠合法。按通信域、rank 和 [类型矩阵](operator-types.md) 核对。 |

源码：`src/xkernel.cc::MixKernelBase::Append/DoCodeGen/StageCodeGen/_SplitKernel::AppendCube`、`src/ops_m.cc::CubeOp::InferTactics/GmmOp::InferTactics`、`src/system.cc`。

## VF、Axpy、动态与其它 Pass

| 特性组合 | 类型 | 当前限制与处理 |
| --- | --- | --- |
| VF × C220 / Int64 / ScalarRef / 非白名单节点 | 硬限制 | C310 默认 Pass 才有 VF；含 I64 输入/输出、ScalarRef BinaryS/CompareS 和未列入 [VF 白名单](fusion.md#c310-vf-融合准入) 的节点不进入分区。原 VM 支持不等于 VF 支持。 |
| VF × dynamic mode 1/2 / Broadcast | 条件 | mode 1 动态仅单输入节点；mode 2 扩大多输入准入，要求实际迭代域一致、输出域正确，必要 Broadcast 先在 VF 外合法生成。VF Normalize 不替调用方解决任意广播。 |
| VF × AxpyFusion | 条件（Pass 顺序） | C310 AxpyFusion 先识别 FP32 单用户、常量 alpha 的 Mul+Add；Axpy 私有 Binary tag 不在 VF 白名单，可能切断 VF 候选。应比较默认 Pass 路径与隔离实验，不能把关闭 VF 当作关闭 Axpy。 |
| VF × Cast/保存值/多输出 | 条件 + 性能取舍 | Cast 跨位宽边界限制分区合并；保留全部外部输出/依赖且 IO、op、instruction cost 满足限制。保存值可能增加 store 或寄存器生命期，收益不佳时可合法拆段，不能删掉外部输出。 |
| VF / Custom × VectorDoubleBuffer / Reduce tiling | 性能取舍 | C310 默认先 VF 再重排及 DB；DB 对 Custom 指令按较长跨度估算。额外 live buffers 可能压缩 UB Tile，使后续 Reduce 多轮及新增清零/atomic；固定 Tile 对照机制、默认 Tile 比较净收益。只有超具体限制才拒绝，不一律关闭组合。 |
| VF × Spec/Dynamic 多轮 | 条件 | Pass 替换的 Custom/ExtOut、真实生成域、GraphTracker 恢复和 stage fallback 都要保持一致；验证 A→B→A、同 shape 重复及不同广播/尾块，不以一次静态 Custom 命中代替动态正确性。 |

依据 `src/vf_fusion.cc/.h`、`src/pass.cc`、`src/kernel.cc`、`tests/ut/test_vf_fusion.py`。
