# 切分优化：Tile、分核、SplitK 与 VF 分区

## 1. 切分为何影响性能

Tile 是容量、分核并行度、固定成本与数据复用的共同选择，不是把最大 UB 或 L0 容量填满即可。每 Tile 的实际代价由计算域、物理布局、同时存活 buffer、重复 Load/Broadcast、VM dispatch、同步、padding、归约与工作区决定。同形状在不同架构、dtype 或融合段中可能有不同 Tile，尺寸相近也不保证切分结果相近。

## 2. Vector 容量、body/tail 与分核

`src/kernel.cc` 的 `VectorKernel::TileSizeLimit`、`ShapeTiling`、`AnalyzeTileSizeLimit`、`TryDupTilingImpl` 将实际 live footprint 与切分策略结合；归约还涉及 `ReduceTileInfer`。容量受到 dtype/lead/block 对齐、固定 workspace、动态 shape、双缓冲及具体 op 的物理空间限制。

令可用 UB 容量为 U、固定预留和 scratch 为 S，每个 Tile 的物理存活区最大用量为 F(N)（N 为有效元素）。必须满足 `F(N)+S<=U`，F 还包括对齐/布局膨胀。只有所有 buffer 都随 N 线性增长时才近似以 U 除以每元素峰值。新增 VF、cast 或双缓冲会改变 F，合法 N 也随之变化。

- **较大的有效 Tile：** 可以减少每个输出的重复 Load、Broadcast、dispatch 和 sync；但 Tile 数太少时有效核数下降，单核临界路径或 cache 足迹可能变差。大 Tile 降低固定成本与充分分核须同时考虑。
- **非整除 body/tail：** 只允许等分且要求每一维能整除时，某些质数维度会迫使切分用极小因子。若 op 与代码生成支持，可以选更大合法 body 加 masked/compact tail，或者为 body/tail 分别生成程序。多维 body/tail 组合的程序数和 code size、mask、最后一块及 load/store 的真实 stride 都要纳入代价。
- **多核平衡：** 如果 body/tail 的每 Tile 实际成本不同，仅按元素数或 Tile 数平均分核可能让一个核成为长尾。并行中有多个 program 时，以每种 program 的实际工作和发射/同步成本估计核分配；避免空 tail 仍发任务、零 core 或最后一轮有大量空核。

历史 Inception BN 的 149×149 与 147×147 分别为 5.171 ms、0.267 ms，是不同 shape 且原整除策略有很大差异的定位案例，**不是同 shape A/B 加速结果**。它说明 prime/不整除切分值得单独检查，而不是所有 149 的输入都应该选固定 Tile。

## 3. 归约：保持短组完整，沿保留维分核

归约的计算域应区分归约轴 R 和非归约维。若每个短归约组能完整放入 UB、并且非归约维有足够工作分给多个 V 核，沿非归约轴切分、让一个核处理每个输出的完整归约，可以消除多核 partial、clear、atomic 或 join。若非归约维太小、归约组太长或 layout 导致 UB footprint 太大，就可能仍需切归约轴。

以 GQA 为例，因 head 共享关系可将 `[B,Hq,S,D]` 逻辑视为 `[B,Hkv,G,S,D]`，其中 `Hq=Hkv*G`。在 axis=2 对每个 KV head 的 G 个 Q head 梯度做 Sum。对合适的物理 stride，用 `SpaceSplit/SpaceTrans` 或等价域变换组织遍历，把连续的 S/D 非归约数据分核，并在片上保留整个 G 维；仅为了连续 view 额外物化整张量，反而可能抵消收益。FP32 累加、BF16 最终输出、tail、确定性与真实加法次序必须保留。

历史对照：BF16 `[2,32,2048,128]`→`[2,8,4,2048,128]`，axis=2、FP32 累加和 BF16 输出，C310 非确定性路径、固定 I/O、warmup 30、56 样本设备均值：

| 实现 | 设备均值 |
| --- | ---: |
| 当时 DVM 原切分 | 53.43 μs |
| 短轴组完整、切非归约维 | 18.49 μs |
| 同实验 ACLNN 对照 | 16.88 μs |

相应 C220 当时只有生成码验证，不是 C220 真机数字。单换 DVM 库的独立训练测量中，目标 GQA 5.07→1.92 ms/step，整步 534.07→530.70 ms；不同于[整网组合优化](host-runtime.md)的基线。无法保持组内完整的场景，仍要评估 [ReduceJoin/AtomicCum](algorithm-fusion.md) 和实际输出合并代价。

## 4. Cube：矩形 Tile、尾 wave 与缓存复用

单 batch、每输出 tile 工作大致等量且不附加 K 分核时，可用 AIC 核数 C、矩形基块 m0/n0 估计：

- 输出 Tile 数 `T = ceil(M/m0) * ceil(N/n0)`；
- wave 数 `W = ceil(T/C)`；
- 理想等量 tile 的平均核利用率近似 `T/(W*C)`。

T<C 时部分核空闲；T 略大于 C 时第二轮很空，调整矩形 Tile、核分工或合法 K 分段可能减少尾轮。边缘 Tile 的 K 循环、对齐和实际发射成本不一定一样，假设等量 tile 的平均利用率不能代替逐核时间。多 batch、GMM group、K 任务或不同 shape 的每组 work 须按实际情况计数。若设备没有额外的尾轮分工，就不能把它假设进利用率模型。

矩形候选同时满足 L0A/B、L0C（通常 FP32 累加）的物理容量，L1 depth、双缓冲、dtype/ND/NZ/trans 对齐和 Fixpipe。以常见未分 K 且输入在不同输出 tile 间不复用的近似，单 tile 读量约 `(m0+n0)*K*itemsize`，每个输出元素对应输入读量约 `K*itemsize*(1/m0+1/n0)`，所以 `1/m0+1/n0` 可作为重复 input load 的代理；它不能反映 L1/L2 实际驻留、DMA 效率或 wave 尾轮。大 m0/n0 可能减少重复读却减少 T，小 m0/n0 可能增大核并行却加重 L1/L2 load。`src/ops_m.cc`、`src/xkernel.cc` 与 Cube CCE 的 Host tiling 及 Device loop 要结合解释，[内存优化](memory.md)提供 cache 工作集与带宽平台的依据。

历史 950PR/CANN 9.1，BF16 右转置 MatMul，(M,K,N)=(512,2560,1024)，28 AIC：

| Tile (m0,n0,k0) 的历史记录 | 参与工作的组数 | Device 时间 |
| --- | ---: | ---: |
| (256,256,256) | 8 | 29.25 μs |
| (128,160,128) | 28 | 13.80 μs |

按上述顺序，T 从 ceil(512/256)×ceil(1024/256)=8 变为 ceil(512/128)×ceil(1024/160)=28。M/N/K Tile 都发生变化，不能把全部收益归因于核利用率或 K0。以每 step 72 次计算潜在工作量节省约 1.11 ms，仅为频次数×单次差值，不代表实际同步 step 已减少 1.11 ms。

## 5. SplitK / GMM：工作分配与 partial 代价

### 5.1 大 K 的两类分割

K 的数据区间分段与同一 task 内的分核方式不同：

- 可按 K 分段成多个执行阶段，使每段 A/B 工作集适于 L2/L1，首段初始化/覆盖 FP32 累加，后续依法合并 partial，末段完成 Cast/epilogue。若多个 K 段并行累加同一输出，应有正确的初始化、同步/atomic/reduce 和确定性方案。
- 一个 task 内也可以让不同核组处理不同 K 区间，或让不同核各自处理不同 M/N tile。K 段的长度/尾长并不自动决定设备按 K 分核；历史分支中的 `k_edge`、`partition_k_` 和 `V_CUBE_FLAG_PARTITION_K` 分别体现不同职责。具体字段的存在及含义以目标 Host 编码/Device 实现为准，不将历史状态字段当作接口契约。

真实额外成本包括多阶段 launch、FP32 workspace 的读写、首清零/覆盖、尾 Cast/MIX、同步、K offset 和 pad。若利用 A/B 的 L1 驻留导致每个 tile 的 L0C partial 反复往返，省下的读流量可能远小于增加的读写。

### 5.2 当前 C220/C310 与 GMM 的边界

在本知识库基线 `src/ops_m.cc` 的 `CubeOp::InferTactics` 中，先初始化 tactics，C310 直接返回；C220 路径对足够大 K 按输入/输出规模、L2 预算和对齐决定是否走该大 K 分段方案，还考虑 padding、NZ 和 bias cast。这只描述该版本该 Host tactic，不表示 C310 硬件不具备其他 K 向分割能力。

GMM kSplit_M 与 kSplit_K 的计算域不同：

| 形式 | 计算/输出 |
| --- | --- |
| 普通 MatMul 的内部 SplitK | 把同一个输出矩阵的 K 点积拆成 partial，最终合并为 [M,N] |
| GMM kSplit_M | 依据 group offsets 分 M 行工作及相应权重，组合各组行结果；在适用 tactic 下可在各组再做内部 SplitK |
| GMM kSplit_K | 各组 K 区间对应独立的 [M,N] 输出，整体 [G,M,N]，不是将各组直接累加成一个 [M,N] |

基线 GMM 的 tactic 在 kSplit_K 下关闭上述内部 SplitK 组合。优化须分别保持真实 group offsets、stride/shape、trans、bias、dtype、输出指针、必要的 Cast 与确定性。任意扩大 K 段的 bounds 或照搬别的硬件的 K0 都可能造成回退或错误。

### 5.3 历史正负例

C220 / 20 AIC，BF16 2D 连续 ND TN、无 bias、输出 2048×1024 或其对称形状的历史大 K 实验，将两个**后续** K20480 阶段配为一个 K40960 task，采用不同核组处理相应区间，6→4 task，保持首写、末段 MIX、workspace/写出量。两轮 20 例 Event 中位变化分别为 -6.69%/-6.66%，仍没有追平 ACLNN。不能直接用于不同 trans、K 尾部或确定性路径。

| 其他历史试验 | 结果 | 教训 |
| --- | --- | --- |
| 单独照搬 K384/单缓冲 | 耗时增加约 32% | L1/L0 步长、缓冲与数据分工应成套衡量 |
| 跨 output tile 复用输入 | FP32 partial 回写 1→80 次，耗时增加约 78% | 优先保护 L0C 完整累加，而非只减少 A/B Load |
| 另一 single-kernel SplitK 对照 | 多 shape 下降约 3.4%～11.8% | 不同历史实现；不能与配对 K 的收益相加 |
| 10 组 GMM workload | 4065.18→3725.84 μs（包含 Cast） | 需要比较整个逻辑调用而不是主 Cube task |

小页/TLB 异常会影响看似相同的 SplitK 时延，见[内存优化](memory.md)。末段 epilogue 结合 Vector 时，工作分配和 CV 跨 wave 同步代价见[流水优化](pipeline.md)。

## 6. VF 分区：保存值、位宽、资源与 Tile

合法图分段必须保持计算域、DAG 拓扑、全部消费者、alias 和对外输出。VF 的性能目标不仅是减少 DVM 调用，还包括减少寄存器到 UB 之间的往返、减少发射与保留正确 lanes；一般图融合的局部合法性并不保证 VF 分区越大越快。

**保存值边界。** 例如 A→B→C→D，B 既需对外保存又供 C 使用，可比较 VF[A,B] + VF[C,D]，切点在首个后续消费者之前，B 的生产仍属前段。最终 Store、不再供下游计算的普通输出不必因此一律分段。分段新增的 UB 写读、输入输出、mask 与依赖，同单段的计算组织一起决定收益。

**位宽边界。** 若 VF loop 按最大 ITEM_SIZE 选有效步长，将 BF16/FP16 与 FP32 混入一段可能使低精度阶段的 lanes 下降（历史 C310 案例中 128 对 64）。升位 Cast 前切、降位 Cast 后切可将 Cast 与宽类型段一起组织；相同位宽不适用这个依据。分支绕过 Cast 的消费者、保存值和段依赖必须全部纳入，不能制造环或删除 BF16/FP16 必须的舍入。

**资源上限。** `src/vf_fusion.h` 中本基线的 segment 计量包括最少 2、最多 12 节点，instruction cost 上限 16，IO 上限 14；具体合法性还要满足实现中其他判断。这些只是基线实现的限额，不是硬件普适参数或最佳段长度。增大段的 live values、UB 和 reg 压力也可能导致 Vector Tile 退化。历史 FP32 `[260000,8192]` 子图 `((a+b)*c).sum(1)`，VF=2 仅融合 Add/Mul 后，Tile 8192→4096，使单 task→清零+归约；主 task 的局部性能不能代表这次调用的净收益。

固定 Tile 的分段消融可区分计算组织和 tiling 改变。950PR 热缓存、Qwen FFN 子图、4 路 BF16 `[512,9728]` 输入，固定 tile=14512、50 V 核、预热后 100 次设备均值：

| 变体 | μs/次 |
| --- | ---: |
| 12 节点单 VF | 25.66 |
| 保存值边界分 4+8 | 18.67 |
| 4+8 但推迟 GM Store | 18.78 |
| 单段仅提前 UB Store | 25.61 |

即使分段且推迟 GM Store，收益仍存在；单段只提前 UB Store 也没有类似改善。这支持进一步分析指令组织、宽度和依赖，不足以认定 register spill。固定 Tile 说明分区本身的影响；实际部署还需比较各自默认 tiling、清零/atomic、完整调用时间及正确性，Reg API 机制见[CCE 优化](cce.md)。
