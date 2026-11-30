# 算法与图融合优化：减少有效工作外的计算及物化

## 1. 等价代数变换与真实计算域

相比调微小指令序列，先消除不必要的数学计算和中间物化可能产生更大的收益。前提是保留真正的算子契约，包括 dtype、广播、alpha/beta/bias、反向、保存值及别名。DVM 的 Kernel/算子准入规则与这里的性能收益属于不同层次。

### K=1 的 MatMul / BMM

对 `A[...,M,1] @ B[...,1,N]`，每个 C 元素只有一项乘积，因此等价于 `A * B` 的广播乘法，不需要一般 Cube 的点积循环。输出 shape 与 batch 广播依旧遵循原语义；如果来自 addmm，bias、alpha/beta 或额外 post op 不能丢失。低精度路径仍需比较原算子的实际累加/输出舍入约定。

前向 K=1 不意味着其 backward 中相应点积的 K 也为 1。一般反向 GEMM 的梯度若包含多项求和就不能直接换成 Mul；如尝试 Mul+Reduce，还要计算扩展中间量、正确累加 dtype 和整个调用的代价。历史 N=8964 的目标 K=1 BMM→Mul 对照 2.075→0.144 ms，前向逐位一致；这是有特殊数学结构的定向优化。

### 广播共享权重的 BMM

如果某侧是真正的 batch 共享矩阵，例如 `A[B,M,K] @ W[K,N]`，可以在 A 的物理 layout 允许时把 A 视为 `[B*M,K]` 做一个更大的 MM，再恢复原 shape，减少每个 batch 的启动、尾 wave 与重复权重 load。另一个常见输入为 expand 后 stride=0 的 batch 维，需确认真实共享，而不是仅凭相同 shape 认为所有 batch 的值相同。若各 batch 权重不同或 flatten 需要昂贵 copy，不可直接应用。

历史 CLIP 的广播 BMM 优化，Device 时间 29.69→21.29 ms，E2E 30.41→23.58 ms，网络精度通过。Device/Host 两个口径都记录，不能单从 BMM 数目推导整网省时。

### 梯度直接写参数的物理布局

若前向线性层为 `Y=X @ W.T`、W 的存储形状为 `[O,I]`，令 dY 为 `[N,O]`、X 为 `[N,I]`，则 `dW=dY.T @ X` 直接产生 `[O,I]`。一些 lowering 先构造 `X.T @ dY` 再 transpose/copy 回参数物理布局；可选择前者的 GEMM 方向减少物化。比较时不能忽略改变 trans/Tile/K 方向本身的 Cube 性能，且要保持真实参数 stride、AccumulateGrad 和优化器期望布局。参数可能非连续或共享 storage，shape 正确不代表写成了正确物理布局。历史 Qwen3 的整网对照见[Host 与整网归因](host-runtime.md)。

## 2. Vector 算法：广播、partial、UB 累加

### 2.1 BroadcastY 倍增与 BroadcastX 紧排

BroadcastY 若需每个独立 group 共生成 D 份相同连续数据，逐份 copy 产生约 D 次调用。先生成第一份，然后将已经生成的连续区复制为后一段，按 1→2→4 扩张，最后复制剩余份，理想高层 copy 调用约从 D 变为 `1+ceil(log2 D)`（D>=1）。

这减少的是发射与重复小 burst，而输出仍包含 D 份有效字节。各 group 独立的真实 gap/stride、源/目标合法 overlap、UB 可见性和 repeat 字段决定实际指令数；倍增的上一轮结果必须在下轮读取前可见。`src/vm_aiv.cce`、`src/vm_aiv_c310.cce` 的 `BroadcastY` 为基线入口。

当 BroadcastX 的源含有许多被 padding 隔开的短组时，合法的 compact 可把有效标量集中起来再用播种扩展，而不是每组进入独立广播循环。C220 vbrcb、C310 register seed 的实际指令组织见[CCE 优化](cce.md)。应保留其他消费者原本需要的输入布局，compact scratch 也包含在 UB 峰值。一个历史非连续 View 的 BroadcastX 优化对照为 956.40→623.76 μs；后续组合/hardware/layout 不同不能沿用该数字。

切分后如果 Broadcast 实际在同一个计算域中成为 identity，还可省去复制：只有真实 shape、物理 stride、live range 均允许，原输入已经不再被其他消费者读取、目标 buffer 未分配且不需要特殊 workspace 时才可接管原 UB。无意覆盖外部用户或前一轮存活值不是性能优化。

### 2.2 ReduceJoin：批量读入短 partial

需要分核归约时，每个核产生 partial，最终按真实 peer/task 布局合并。一种低效路径是输出很小但每个 peer 要单独发起 GM DMA，产生很多小发射和同步。可按实际行距在 scratch 一次装入多个 partial，再在 UB 合并。

若每个 partial 的有效数据为 L 字节、片上按 A 对齐、scratch 可用 W 字节，最多可同时驻留的行数近似 `floor(W/round_up(L,A))`；双槽时还需将容量分配给两个实际区域。GM 行距不能用这个紧排后的 UB 行距覆盖，二者可能完全不同。FP32 scalar partial 在合法的搬运和写出路径中可采用 4B 紧排，更宽的 vector partial 按实际目标对齐（例如历史 C310 的部分 32B 行布局）。确定性若要求 peer 加法顺序，应保留该顺序，而非任意重排为新的二分树。

基线 `src/vm_aiv.cce`、`src/vm_aiv_c310.cce` 中 `ReduceJoin` 及 cross-core 等分支反映真实协议、workspace 和搬运组织。只有数量足够的小 partial 且合批代价合理时才会有明显收益；更长行、较大输出或不同 tail 未必更快。

| 历史对照 | 设备结果与范围 |
| --- | --- |
| FP32 [416]，固定 52 tiles | 8.347→5.035 μs；保持 GM source stride 及 peer 加法顺序 |
| 同系列的长行/中轴/尾块 | 约 ±1.2%，未显示普遍收益 |
| 910B3 / C220 FP32 小 [40000]、[4096,4]、[16384,16] | 历史延迟分别降低 16.0%、22.2%、24.0% |
| 同类 1～2 GiB 大输入 | 近零或部分组合回退 |

固定 tiling 的数据用于定位合批机制；是否默认选择该算法还取决于实际自动切分。能优先通过组内完整归约避免 partial 的场景见[切分优化](tiling.md)。

### 2.3 AtomicCum 和 RemovePad

多轮归约可在合法的 UB live range 内把 partial 继续累加，在最后一轮统一写回，减少中间 GM atomic。基线 `src/ops.cc` 的 Reduce Emit 与 `src/vm_aiv*.cce` 的 `AtomicCum` 包含相关 rounds 逻辑。初始化、begin/end/skip、遍历顺序、核间合并、不同 reduce 的 scratch lifetime、必须的确定性是约束；不能将某个确定性 Reduce 的局部性质推到整个 kernel，也不能为减少 atomic 丢失一轮 partial。只有真正在 UB 跨轮累加时才应以对应 rounds 解释相关编码。

RemovePad 可把实际有效元素恢复为紧排，避免下游持续计算 padding。相关入口为 `src/pass.cc` 的 `InsertRemovePad`、`src/ops.cc` 的 `RemovePadOp::Emit` 及相关 Store/Reduce Emit。必须结合真实输出 stride、尾长度与 atomic/writeback；插入一个额外 compact 指令也有成本，不能仅为了让某个 NDStore 看起来更规则就破坏 UB cum 语义。短轴 padding 的分型反例见[分型优化](fractal.md)。

## 3. Graph lowering、分解与 CV 后融合

**MatMul 后融合。** 将 backward 暴露为 grad_input/grad_weight 等 GEMM 后，内部计算中间值有机会直接用于后处理。例如 FFN backward 中，对 SwiGLU 的梯度 dZ 可由 dY @ W_down 生成，接两路梯度计算，而独立的 dW GEMM 仍保留。合法 CV 可以使中间 tile 直接进入 Vector，不必整个中间矩阵写出再读。真实 Cube/CV 计算域、保存值与两路梯度的 dtype/stride 决定是否可行。省下的逻辑字节并不等同于物理 HBM 字节，[流水优化](pipeline.md)记录了融合小 shape 的负例和大 shape 的正例。

**算子分解。** Norm、GELU、Mish、Softplus 等分解只有在完整 lowering、数值语义一致且总代价更低时才有收益。若中间算子缺失支持，可能被切成多个 DVM kernel 和 ACLNN fallback，增加 launch 与 GM 物化。历史 A2/A3 Softplus/Mish 里 log1p 支持相关改动使调用结构由 2 DVM+1 log1p 变为 1 原生 DVM 调用；动态 LayerNorm 的 FloorDiv 相关改动使 2→1 kernel。两者为历史生成/调用结构和正确性证据，没有整网时延 A/B，不能按 kernel 数比例推导速度。

**输出剪裁。** 一个中间值所有用户都在融合组内时可不暴露 GM call output，但保留外部用户、反向保存值、alias 以及实际输出 layout。如果用于保存并还给内部后续计算，可能更适合调整 VF 边界而不是删除保存，见[切分优化](tiling.md)。

**Cat/Split/Slice 与 pointwise。** 若各 segment 计算域彼此独立，可将结果直接写最终物理 offset，而不是先各自生成临时 tensor 再拼接。目标 offset、每段 size/stride、空 segment、tail program、消费者和共享输出必须正确。在 DVM `src/schedule.cc` 的 Concat/Split/Slice 相关 SchGen 中可观察实际路径；若 adapter 使用 NonOwningLayout 等，需要检查生成代码的真实写入。历史 80-cat（431 个输入张量的子图）单图由 9.761→8.648 ms，包含 tail 零 core 相关修正；不是整个模型 A/B 或任意 Cat 的通用收益。大图如果受调用参数、非连续 view、Reduce/Tile 或 padding 限制，适当分段或保留独立物化反而更合适。

## 4. 精度语义决定可合并的计算

- Compare/Select/Bitwise 可在契约允许时传递 bool 结果，避免重复整数/浮点 Cast；mask 的真实物理表示与最终用户 dtype 仍须正确。
- 静态 scalar 除法可在精度允许时乘倒数；动态除数由调用时确定，Host FP64 倒数与 Device/ACLNN FP32 计算再舍入不必然等价。不能只以实数代数等式认定具体低精度指令逐位一致。
- BF16/FP16 的 eager 中间值可能要求显式 cast-back。把一段计算都 promote 到 FP32 再尾部 cast 可能节省指令并提高某些吞吐，但改变应有的逐步舍入。历史 Qwen profile 曾观察约 3.13% 改善，同时部分 case 不满足 eager BF16 舍入；不是安全默认优化。数值参考不能只用同样被提升精度的表达式。
- 对 AdamW 等联合更新，可以合并参数、一阶和二阶动量的合法 per-element 计算，减少调用及中间物化；不能改变 step/lr/weight_decay/bias correction、跳过更新条件、梯度、参数 dtype 等语义。验证跨 step 的参数和 optimizer state 比只对比一次 loss 更能发现状态漂移。

图级优化的收益应以同一计算契约下的有效任务和真实执行时间解释，而不是以融合节点数为指标。整网任务数与实际 step 的组合对照见[Host 与动态运行时](host-runtime.md)。
