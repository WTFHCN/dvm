# CCE 与指令优化：VM Scalar、C220 Vector、C310 Reg API

## 1. Device Scalar 与实际指令成本

DVM 的 VM bytecode 由 Host 生成，Device handler 进行解码、地址计算、mask 和指令发射。CPU wrapper/dispatcher 开销与 Device Scalar 是两个层级。即使外部已经融合成一个 Vector kernel，多个短 handler 仍可能产生大量 Device Scalar 开销、UB 往返或同步。

| 层级 | 源码入口（以本知识库基线为参照） | 优化对象 |
| --- | --- | --- |
| Host codegen | `src/ops.cc`、`src/kernel.cc`、`src/isa.h` | opcode、header、rounds、Tile、常量和访问编码 |
| VM | `src/vm_aiv.h`、`src/vm_aiv.cce`、`src/vm_aiv_c310.cce` | dispatch、解码、index、软件循环、同步与实际指令发射 |
| VF pass | `src/vf_fusion.cc`、`src/vf_fusion.h`、`src/pass.cc` | 向量计算段的节点、位宽、输入输出、寄存器计算组织 |
| Cube 路径 | `src/vm_aic.h`、`src/vm_aic.cce`、`src/vm_aic_c310.cce` | L1/L0 数据路径、MAC、循环和实际 Fixpipe/同步 |

DAS 中一个 opcode 的成本可能因 repeat、rounds、shape、mask 或走不同 handler 而不同。等量逻辑工作中，应区分是 Tile 过小导致 dispatch 次数过多，还是单个 opcode 内存在大量软循环、除法、UB→Scalar 取值或跨 pipe 等待。前者主要由[切分优化](tiling.md)解决；后者才适于特化 CCE 和指令组织。

## 2. Dispatch 与 rounds/index

### 2.1 预准备下一 PC 地址

可从已读入的当前 header 提取 bytecode 长度，计算下一指令地址，减少 handler 返回后的寻址依赖，让编译器在可证明的范围内调度。注意保持当前 PC 供 handler 正常解码。

**不能任意提前读取下一条指令 header 或预执行其分支。** 在基线中 `ElementAny` 可能通过 `vStoreCond::EncodeCond` 修改后续 bytecode 的条件字段；如果提前读取了旧 header/参数，就可能改变条件 Store 的语义。因此提早算地址与提早读取内容是两件不同的变换。源码重排若编译器发射仍相同，也可能没有收益。

### 2.2 索引常量特化与复用

`src/vm_aiv.h` 中的 `RoundUpTileIdx` 按不同 round_rank 与 cache mode，把当前 tile_idx 映射到相应 Load/Store 或 AtomicCum 的分片。既有通用代码包含除法、模、范围与开始/结束/skip 判断。Host codegen 若能证明 rounds、范围和执行路径，可以减少热循环中的通用计算：

- 当 `0 <= tile_idx < r1` 可证明时，`tile_idx / r1 = 0`；当非负无符号索引且除数为 `2^k` 时，可用 shift 和 mask。其他范围或布局仍需正确除模，不能认为 Host 知道某值就足以让 Device 侧自动生成常量指令。
- 多个 Load 如果在同一 Tile 的同一执行路径共享完全相同的 rounds、模式及输入 index，生成时可在首个 Load 计算 index，其余直接复用。索引定义须在使用前执行、中间不会更改，并且能正确处理 begin/skip。不同 cache mode 的首轮加载、末轮累加与 invalid 标记语义并不相同，不能只比较 rounds 数组就合并 Load 与 Store。
- 固定 stride 地址可以做合法递推，避免逐元素除模；回绕点、动态尾部、stride=0 广播、shard 坐标及 conditional execution 必须一致。动态路径不能从一个成功 shape 外推到另一 shape。
- 若融合专用 handler 给通用 V_LOAD 的热路径增加 runtime branch/cache-hit 判断，其每 Tile 固定成本可能超过节省。codegen 层一次分组与 device 每次判断的代价不同。

### 2.3 历史 Scalar 对照

910B3 / CANN 9.2.0.beta.2，FP32 BN `[32,256,56,56]` 的历史对照：

| 变体 | 完整独立 kernel / 现象 |
| --- | --- |
| 当时多项 master 改进 | 576.97→437.49 μs；DAS 45→37，冗余 BroadcastY 8→0；Scalar active 516.44→386.43 μs |
| 独立 rounds 共享对照 | 436.28→407.25 μs，重复索引计算 8→1，新旧输出逐位一致 |
| 专用 handler 合回 V_LOAD，新增 runtime 分支 | 回退约 6.9% |

三组来自不同改动或基线，不能相加。该机制说明减少 opcode、发射前 Scalar 和重复寻址都可能改善 Device 时间，不表示上述特化在所有当前分支存在。单独比较 codegen、实际 handler、DAS/native 指令和完整 Event，比单看 CCE 源码行数更准确。

## 3. C220：Count / Repeat 与连续区域批量计算

### 3.1 ReduceX / ReduceY

基线 `src/vm_aiv.cce` 的 `ReduceBisectLoop` 把连续向量数据按层二分，使用 Count 模式一次处理大片连续区域。与在 Scalar 中逐行或逐 SIMD 块循环相比，可以减少向量指令发射与层间 barrier；同一层中独立组不要求每组之间都 barrier。

**ReduceX（横向归约）**：若每组有 G 个 SIMD 块、每块 W 个 lane、共有 D 个独立组，先沿块维做逐 lane 的二分，再对最后一块做 W→1 的横向归约。

- 对每层的 G，主区使用 `floor(G/2)*W` 的 Count，把前半与后半对应元素合并。每个独立组用真实 group stride 定位，在同一层连续发射。
- 若 G 为奇数，尾块用 Count=W 合入有效区。尾块读旧结果时需要主区写完；下一层同样需要上一层结果可见。
- G 最终为 1 后用 vcadd/vcmax/vcmin（Vcxx）完成横向归约，采用合法的硬件 Repeat 批量处理多个独立结果，而不为每行进行一次完整的软件调度。

**ReduceY（纵向归约）**：每个独立组有 R 行归约、每行 I 个连续有效/对齐的保留元素，组间 stride 为实际布局的跨度。

- 每层 Count 为 `floor(R/2)*I`，先压缩归约维，奇数尾用 I 对应的 Count 合入。
- 当归约到一行后，用多个 burst 以真实组距读、紧排写出多个独立结果（nBurst 为可合批的组数）；R=1 的情况可直接走正确 copy/复用快路。
- 独立组同层批量发射不等于跨层没有依赖。Sum、Min、Max 的 identity、NaN、末块 mask、累加 dtype 与确定性要求仍决定合法合并次序。

上述 Count/Repeat 是结构分析，并非独立量化加速结论。基线中 `ReduceX` / `ReduceY` 及 `BisectReduce` 可用于核对 Count、正常 mask/Count mask 恢复、Repeat 上限和真实步长。C310 同名 handler 的实现并不沿用全部 C220 指令形式。

### 3.2 BroadcastX：vbrcb 批量播种再扩展

逐值从 UB 读到 Scalar 后用 vector_dup 填一行，会引入 V→S 数据依赖和大量 Scalar 循环。C220 基线 `BroadcastX` 采用 vbrcb，一次处理 8 个源值，为每行生成一个 32B seed block，随后 vcopy 将 seed 扩展到该行剩余位置。对于每行输出 C 个元素、dtype 宽度 s，可把每行初始 32B 与剩余 `C*s-32B` 分开；若 C*s=32B，主区不需要后续扩展。

当有效源值不足 8 个时不能把全部 8 个播种结果写到输出：先在合法 scratch 播种，再只搬回实际尾部 P 个有效 block。源地址是否 32B 对齐与 16-bit 数据每批的推进有关；基线中限制长 repeat chunk 为 254 而不是 255，并单独处理部分 16-bit 奇数组的尾部。要同时保留输入可读范围、workspace 大小、源/目标 stride 和真实 PIPE_V 依赖。

这种分批播种、扩展主要减少 UB→Scalar 往返和发射次数，输出本身仍需写足所有业务元素，不能把指令数变化直接当成同等比例的带宽提升。更高层的 compact、identity 与 BroadcastY 倍增见[算法与图融合](algorithm-fusion.md)。

## 4. C310 / A5：SIMD-VF、Reg API 与寄存器复用

C310 可通过适用的 SIMD-VF/Reg API 将多算子链的中间值、partial 放在寄存器内。例如原序列为 VReg load(A)→op1→UB store→VReg load→op2→UB store，若没有外部保存/别名依赖，可将 op1→op2 直接在寄存器内连接，减少多次 VReg↔UB 往返。DVM 图融合（主要消除外部 GM/launch）不保证内部已做 VF 融合。

| 方向 | 减少的开销 | 适用边界 |
| --- | --- | --- |
| register chain / partial | 中间 UB store/load 与同步 | 外部保存、独立消费者、跨 Tile live range、寄存器压力 |
| load distribution | broadcast/unpack/deinterleave 的软件处理 | 真实类型、地址对齐、lane 布局和目标 overload |
| store distribution | pack/interleave/compact narrowing | precise cast、mask、尾部写出和消费者布局 |
| post-update | 固定跨度循环中的 Scalar 地址计算 | 地址推进单位、stride、最后一轮与回绕 |
| scalar/fused forms | 常量向量 load 和独立计算指令 | 目标 API 实际支持；FMA/合并前后舍入可能不同 |
| 独立 accumulator / ILP | 依赖链延迟、长归约的串行部分 | 真正独立的输入、累加顺序、可用 Reg 与最终合并成本 |

向量 lanes 等于目标实际可用寄存器表示的相应元素数，不应硬编码一个历史 256B 宽度给所有类型和 API。真实 CCE 或 Ascend C 入口（如 `__aicore__→asc_vf_call→__simd_vf__` 路径）取决于实现和工具链；`MaskReg/UpdateMask` 限定 tail，须正确处理 inactive lanes 的 zero/merge。`LocalMemBar` 仅解决真实 local store→load 可见性依赖，不替代其他 pipe 或跨核同步。简单 MTE-bound 单算子把 MemBase API 强换为 VF 不一定更快。

### C310 BroadcastX 的例子

按目标硬件 supported broadcast load，将一个源值直接展开到一整个 register，store 首个 W 元素，再以 UB copy 或合法 ND-DMA 扩展剩余区域。对于独立 I×L 行、每行 C 个元素，若逐 register 写入原先约需 `I*L*ceil(C/W)` 次 store；首块播种则约 I×L 次，剩余可由宽 UB 区间倍增完成。示例 I=1、L=16、C=1024、W=64，逐块 256 次 vector store 对比 16 次 seed store 和约 4 层成批 UB copy。这是理想结构计数，实际 copy 发射仍取决于 stride、repeat 与对齐，不是实测时延。UB 重读 seed 前应有真实依赖所需的 mem_bar。

C310 基线 `BroadcastX`、`ReduceXLoop/ReduceXGroup`、`ReduceYRows/ReduceYPack`（`src/vm_aiv_c310.cce`）体现不同的寄存器与搬运组织；不可直接把 C220 的 vbrcb/Count 限制搬到 C310。

### 历史 VF 仿真与边界

950PR_9599 simulator、`[32,1024]` 的历史 SIMD-VF 对照：GELU 9897→7099 tick，Sigmoid 9075→7250 tick，parallel-exp 7993→7071 tick（包含切分改动）。同一 GELU 实验分为两个 4-op VF 时为 7286 tick，仍慢于 7099 tick 的单 8-op VF。它们说明中间值复用、独立运算和分区长度值得比较，并不说明段越长越好，也不能换算成真机 μs。

VF 的最大位宽可能改变低精度 lanes，保存值、payload/IO、reg/UB 使用可能改变 Tile；具体分区的正负例见[切分优化](tiling.md)。真实生成的 VF、DAS、native 指令可分别说明结构，`python/dvm/tester.py` 暴露的 `reg_custom` 与 `run_check` 等可用于构造相关微基准和正确性对照；命中与否和真机时间仍需按实际加载的库确认。
