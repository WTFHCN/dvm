# 分型优化：Fractal 布局、转置、View 与 ND2NZ

## 1. 物理布局决定搬运效率

逻辑 transpose、reshape、slice 与实际物化是不同概念。可以用 metadata 表达的 view 不必先生成一个 contiguous tensor；但真正的 load/store 仍须按 stride 取值。分型（fractal）优化通过组织片上块的物理布局，把许多窄、散、重复的 DMA 或片上 Copy 改为较宽、连续、可合批的搬运和转置，在同等有效元素下减少发射及 padding。

连续 ND、转置 ND 和 NZ 是不同的物理排列。ND→NZ 的预转换有自己的计算、搬运、补零和 workspace 成本；Vector 内部的 fractal 也不等同于整个 GM tensor 已变成 NZ。优化需保持后续 op 可直接消费的 UB layout 与最终接口的 shape/stride。真实地址计算中的元素、byte、32B 单位、fractal 单位要区分（见[内存优化](memory.md)）。

## 2. C220 ViewLoadT：把窄小转置变成长连续写

在适合的转置中，C220 可使用多行 GM→UB 搬运加 vnchwconv，直接形成后续 V 或 GM Store 需要的 row-major/padded 片上布局。若旧方案为每个很窄的 fractal 做一段写，新方案可以重组 fractal 的 H/W 组合，增大连续写宽。在容量固定时有时可以同时减少调用与低效 gap，而不是增加业务字节。

历史 FP16 例子，同一个 64 KiB 数据处理单元，按实际 fractal 编号从 128×1 改为 8×16：

| 物理组织 | MTE3 有效搬运粒度 | 传输有效字节 |
| --- | --- | ---: |
| 原 128×1 fractal | 32 B × 2048 | 64 KiB |
| 改为 8×16 fractal | 512 B × 128 | 64 KiB |

收益来自连续粒度、地址及发射变化，而非少计算了 16 倍元素。vnchwconv 若可以直接写入后续计算或 Store 所需的排列，可消除独立 Copy；若后续还有 Add/Cat 等使用原 UB layout 的计算，就必须让所有消费者使用正确的布局，必要时保留或延后 relayout。

### 主块与尾块的代价

- H、W 的主区、tail 可以分别产生 program，避免主区为边缘最小维度牺牲整块有效传输。不同安排必须同时满足 UB footprint、vnchwconv repeat/stride、实际源/目标地址、dim fold 和最终输出范围。
- lenBurst、row bytes、gap 与 stride 的关系不能只用逻辑维度推导。例如重叠源行或者小 stride 使 `row_src_stride < row_bytes` 时，不能直接让无符号 gap 为负；需用相应重叠/合批/通用路径。
- H/W repeat 的选择同时影响 MTE2 的 load 合批、MTE3 的写出和 V 转置。只压缩 vnchwconv 次数可能使 MTE2 次数暴涨。多核分配还须避免 tail 形成占用极少但成本较高的一轮。
- 对不规则 stride、短行、非连续输入/输出与不适合消费者布局的情况，直接 View、通用 Load/Store、一次物化或分段执行都可能更好。

历史 C220 FP16 转置设备对照：

| 对照 | Device 时间 | 说明 |
| --- | --- | --- |
| 4096²，同一轮 12 shape 中的代表例 | 160.65→39.02 μs | 40 次 Device Event；MTE3 粒度从 32B×2048 变为 512B×128；同轮部分 shape 回退 |
| 8129×8192，同历史转置系列 | 818.79→266.14 μs | 非整除边缘形状的有效对照 |
| 另一独立 4096² 原型 | 151.02→34.78 μs | 其中 MTE3 125.3→6.41 μs；不能与上一行混用基线 |
| H/W repeat 互换的反例 | 164.002→385.832 μs | MTE2 发射从 16→128，表明写侧/转置局部改善不足以判定有净收益 |

## 3. C220 ViewLoadX / ViewStoreX：合并小 stride 访存

当连续目标列在 GM 中按元素或短行交错（历史优化考虑 stride 2～7 等）时，逐元素/逐行发 DMA 会使 MTE 粒度很小，还需大量 Scalar 发射。合法的组织方法是合并读取多个源行到 UB scratch，再用 FixedGather/CustomGather（如 vreducev2）抽取所需值，使 DMA 的 repeat/burst 处理更多有效区域。写侧反过来按照目的 layout 组织片上数据，合并写出能够真正合并的行。

例如相邻目标行在源中的 byte stride 为 S、每行实际读取长度为 L，合批 n 行覆盖地址跨度为 `(n-1)*S+L`。如果直接连续搬运覆盖区，读取无用间隙的成本也要计入；若用多 burst，则按实际 stride/gap、对齐和硬件字段计算。原行是否重叠、gap 大小和可读取范围决定用何种加载，不能把所有行当作相邻。对于固定重复花样，可以采用硬件支持的固定 pattern 代替动态构造 mask，非固定则保留真实 mask/索引；实际 scratch 与 tail 大小不能超出 UB 或真实可读 GM。

`src/ops.cc` 的 view Emit 和 `src/isa.h` 的 `vViewLoadX/vViewStoreX` 编码、`src/vm_aiv.cce` 的 `ViewLoadXNormal/FixedGather/CustomGather` 等是基线的对应入口。合批后 MTE2/V 或 V/MTE3 可应用[流水优化](pipeline.md)中的 Ping/Pong，但首批 scratch 的原有依赖不能被新增事件替代。历史 ViewStoreX 的实测收益及入口依赖见该专题。

## 4. 大 shape 的 ND2NZ：随路转换与 Vector 预转换

C220 的 Cube 随路 GM→L1 ND2NZ 受 stride 字段、对齐和输入物理布局限制。基线 `CubeOp::InferTactics`（`src/ops_m.cc`）针对普通 CubeOp 检查对齐后的 size 是否突破 16-bit ND2NZ stride 上限；适用时可安排输入 NZ 预转换。GMM 不直接走这个普通 MM 的 NZ 输入 tactic。

大 shape 若必须预转换，可以比较：

- 保持合法的随路转换，调整 CUBE 读指令的 Tile 和对齐。
- 从连续 GM 区域分批 load，用 Vector 片上块式排列得到 NZ，输出布局供后续 Cube 直接消费；约束包括真实 NZ strides、padding、有效/无效 lane 的确定值、转置方向及转换后的 GM footprint。
- 完整逻辑调用还包括预转换/必要补零、MatMul、回写与所有 Cast。只优化 ND2NZ 子任务可能被增加的转换读写抵消。

历史称为 ViewLoadZ 的块式预转换方案，910B3 FP16、原记录形状 30,000×70,000×512，完整 MM 为 DVM 16.441 ms、ACLNN 20.673 ms。该名称属于历史实现；本基线实际相关入口包括 `src/xkernel.cc` 中的 `NDNzBindLoad`、`NDNzClearPad`、`NDNzViewStore`、`BuildNZ`，不能认为历史 ViewLoadZ handler 在当前 binary 中仍存在。该数据是两种完整实现的设备对照，不是孤立转换时间，也不能用于所有矩阵尺寸。

## 5. C310 / A5：原生多维 ND-DMA

在实际支持的通路中，多维 ND-DMA 可以通过独立的 src/dst strides 描述转置、非连续 view、交错搬运、填充或合法 zero-stride broadcast，减少 C220 式的手工循环、scratch 和 gather。以二维转置为便于理解的索引例子，需将 `A[i,j]` 放到 `B[j,i]`，源地址为 baseA+i·as0+j·as1，目标为 baseB+i·bs1+j·bs0；将独立的源、目标步长交给支持该映射的 DMA 描述符可以减少 Scalar 逐行发射，而不是先物化再 transpose。

| 维度 | 必须匹配的实际实现条件 |
| --- | --- |
| 传输路径 | GM→UB 与 UB→UB（例如 compact/broadcast）可能使用不同 API、desc 与地址约束 |
| stride/layout | 支持的维数、元素/字节单位、src/dst stride 字段、zero-stride 或 gather index 所在空间 |
| 对齐/tail | UB partial write、cache line、GM/UB 地址与尾部合法读写范围 |
| 资源与可见性 | DMA engine 共享、outstanding、cache 行为、consumer 对 copy 完成的依赖 |

在 DVM 基线 `src/vm_aiv_c310.cce` 中，`nddma` 设定 loop0～loop4 stride，清除 pad 配置并依据元素宽度发射 `nddma_out_to_ub_b8/b16/b32`，实际用于 ViewLoadX/T 的相关分支；这是 GM→UB 路径（该实现还设 `set_pcie_rd_ctrl(0)`），不是适用于所有通路的通用 descriptor。应结合目标 CANN overload 到真实指令的 lowering，不能将不同架构文章中的 descriptor、地址位或容量数字直接套用。多个 AIV 若共享 DMA engine，增加参与核数不保证吞吐线性上升；大块 ND-DMA 对非连续高效，但小 view 的描述、同步成本也可能超过简单 copy。实际吞吐与 padding 分开核算。

## 6. FractalSchGen 的调度选择与下游 padding

本知识库基线：

- `src/kernel.cc` 中 `VKernelS::SchInit` 的 `kOptFractalTrans` 分支选择 `FractalSchGen`，否则由 `BuildViewSch` 处理 Slice/Concat/Split 等 view 调度，多个相应节点可能进 `GeneralViewSchGen`。这是实际静态 scheduler 的选路，不是所有 View 都自动使用 Fractal。
- `src/schedule.cc` 中 `FractalSchGen::CodeGen` 对非连续 load 搜索可用于分型的连续维；当前实现考虑 2B/4B 元素及最小维度条件，例如 w_fractal 在 C310 为 128、其他该分支（C220）为 16，h_fractal 对 2B 为 16、4B 为 8。这是特定实现的块组织，不是硬件中唯一的合法 fractal size。还需看最后实际生成的 Emit 和 body/tail program。
- `src/pybind_api.cc` 中 `opt_fractal` 对应配置入口。只改变 adapter 的 view_fusion_level 等上层参数不能证明命中；实际支持的节点、shape、stride、代码路径和执行产物才有说服力。

对于短轴广播/归约，若 UB 中每个 4B 有效标量要占 32B 行，相关 V op 可能按 8 倍 padding 域执行。分型可改善 load/store，不一定消除整个融合组的 padding；可以在合法边界先 compact/展开，再使用主要 compute domain，或避免不利的 view 融合。若融合后仍需大量收集或补零，其成本可能高于独立 contiguous copy。

历史正负例：

- GPT-J RoPE 相关子图，原融合约 1562 μs，分开处理展开与主计算约 161 μs，输出一致；主要教训是短轴 padding 传播可能抵消减少 launch 的收益，不是所有 RoPE 都应拆。GLM/DeepSeek 的小 stride 例子存在回退，BLOOM/GPT-2 的大转置场景有收益。
- Llama-3.2-3B 一次历史 Level 1/2 比较中前反向生成代码相同，未命中 vector:opt_fractal，训练步均值差异只有 0.27%。无法据配置不同就推断分型性能变化；命中转置路径与未命中对照是不同实验。

分型的最终目标是减少真实搬运与布局代价，确保下游可消费，而不是强制所有 view 转为某一种物理 layout。body/tail 与核分配见[切分优化](tiling.md)，图级物化的取舍见[算法与图融合](algorithm-fusion.md)。
