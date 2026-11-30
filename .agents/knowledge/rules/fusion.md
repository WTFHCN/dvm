# DVM 融合规则

适用范围：以本仓 `ff6375c` 的 Host 构图、tiling、Pass、C220/C310 VM 和现有 UT 为基线。以下是源码支持及调用约束，不是本次真机实测结论。融合准入需同时满足算子数据类型、Kernel 计算域、执行模式、布局及特性组合；PyTorch/其他框架的 capability gate 还可能进一步收窄。

| 查阅主题 | 内容 |
| --- | --- |
| [算子类型支持](operator-types.md) | C220/C310 原生指令、构图分解、Tensor/Scalar、Cast、Reduce、Cube 和特殊算子的 dtype 矩阵 |
| [Kernel 使用规范](kernel-usage.md) | KernelType/flags 选择，构图、Normalize、重定位、下发、动态复用规则 |
| [特性兼容与冲突](feature-compatibility.md) | CV、SplitK、VF、Spec、确定性、View、RemovePad、DoubleBuffer、通信的限制及收益冲突 |

## 计算图融合准入

| 计算组合或模式 | 允许条件、拒绝边界 |
| --- | --- |
| Pointwise、Broadcast → Vector | 输入按实际维度右对齐，只允许相等或维度 1 的广播；输出计算域能够仿射合并。相同 numel 不等于相同坐标、stride 或合法广播。二元计算先按所需 dtype 构图，不依赖隐式 PyTorch 类型提升。 |
| Vector → Reduce / 多 Reduce | 保持归约轴、keepdims、输出形状和累加类型。普通 Vector 中多个 Reduce 的输出计算域需一致；归约结果有后继计算时还需满足 Tile 内完整归约，或使用 Spec/拆分后继，不能让后继读取未归并 partial。 |
| MatMul/GMM → Vector（CV） | 一个 Cube op，Cube 输入为实际 GM access，后接与 Cube 输出域兼容的 elemwise 计算。不得把第二个 MatMul、需要跨 Cube tile 归并的 Reduce、任意 Vector 前处理强塞入同一 Mix；前处理先物化，必要时使用 Sequence/Split。 |
| Reshape、Permute、ViewLoad/Store | 保留 numel、轴对应关系、真实物理 stride/offset、访问范围及合法 alias；不同域通过 affine/broker 判断，不能仅修改 shape 描述跨越实际转置或物化。动态符号相等必须有证明，失败则走支持的拆分。 |
| Cat、Split、Slice 与 Pointwise | 可按 segment 写最终 offset，要求连续区间和边界合法、外部用户不丢失。当前 Concat 输入数 2～120、Split 输出数最多 120（`src/dvm.cc` 的编码约束）；与特定调度/RemovePad 的冲突见 [特性兼容](feature-compatibility.md)。 |
| 自动 Split / Eager | `src/xkernel.cc` 的 `EagerArea::FuseCheck` 要求实际计算域各维相等，交换边不能直接是 Reduce 结果；Cube 后融合还拒绝已有的 reduce/view 等 pattern。非 K-type GMM 在 `_SplitKernel::AppendCube` 中直接标记 submitted，不走该自动 CV 合并。 |
| 符号图自动 Split（当前 priv1 路径） | `src/gkernel.cc` 的 `GraphKernel` 依据 ShapeEqual/ShapeAffine、VFuseCheck/HFuseCheck、环检测和评分选区。kCubeOp→elemwise/broadcast 要求同输出域且候选 consumer 区 op 数 < 8；Reduce 后融受 ReducePostCheck 和计算空间限制；横向合并不跨 Cube，且域相等、两个 Reduce 的轴需一致。它与普通 Split/Eager 是不同算法，不能沿用对方的准入结论。 |

## C310 VF 融合准入

VF 是 Vector 元 Kernel 内的寄存器分区 Pass，不等同于 DVM 图融合。默认 C220 优化器不调用 VF；C310 需要开启 `Config::SetVfFusion`，具体 `IsCapabilityNode`、intrinsic 白名单及限制见 `src/vf_fusion.cc/.h`。

| 规范化后的 op | 静态（mode 1/2） | 动态 mode 1 | 动态 mode 2 |
| --- | --- | --- | --- |
| Unary: Sqrt、Abs、Log、Exp | 是 | 是 | 是 |
| Binary: Add、Sub、Mul、Div、Maximum、Minimum | 是 | 否 | 同域条件下可选 |
| BinaryS: Adds、Muls、Divs/ScalarDiv、Maximums、Minimums（常量） | 是 | 是 | 是 |
| Compare（Equal/NotEqual/Greater/GreaterEqual/Less/LessEqual） | 是 | 否 | 同域条件下可选 |
| CompareS（上述比较，常量） | 是 | 是 | 是 |
| Cast | 是 | 是 | 是 |
| Select（3 个输入） | 是 | 否 | 同域条件下可选 |

- mode 0 关闭；动态 mode 1 仅接纳单 Tensor 输入的上述节点，并不是对任意 Binary 做运行时同 shape 检查。mode 2（`kSameShapeMode`）放宽多输入算子准入，调用方必须保证迭代域一致。动态 `VfFusionOp::Normalize` 直接以首个输入的 nd 域建立全部输出，并未为任意不同 shape 自动插入 Broadcast。需要广播时先在 VF 区外按正确语义表达；不能仅凭开启 mode 2 就融合不等域输入。
- VF 的类型表示覆盖 Bool/FP16/BF16/FP32/Int32；静态多输入仍以 Normalize 后一致的有效计算域为前提。输入及输出含 Int64 的节点、ScalarRef 形式 BinaryS/CompareS、Power、Reduce、Broadcast、View、Axpy 私有 op 等不在此白名单。白名单按 op kind 判断，仍须满足 [实际类型支持](operator-types.md) 和 Reg API lowering；不能由白名单推导任意 dtype 都支持。
- 当前 `VfFusionLimits`：每个分区 2～12 op，instruction cost ≤16（Compare/CompareS/Select、I32→FP16 Cast 各按 2 计），去重后的外部 input+output ≤14，且输入、输出非空。14 是当前 Custom payload 限制而非硬件算力常量。超限尝试合法分段，无合法分段则保留原计算。
- 分区收缩不得成环；安全插入点必须在外部 producer 之后、consumer 之前。升位 Cast 前与降位 Cast 后阻止跨宽度合并；等宽 Cast 不按此规则切。多输出保存值、同一输入的多次使用、ExtOut 及动态图 shape 引用必须完整保留。编译/注册失败的 partition 不应替换原图。

## 框架适配限制

先确认实际 PTA revision、capability、Scheduler MemoryDep、read/write 域、numel/rnumel、自由符号和 layout。复合 size/stride symbols 需要传入子图；FloorDiv 等价需要证明，不能绕过 guard。动态 M 在反向可能成为动态 K。

- MatMul backward 暴露两个 GEMM、MM 后融与 Norm/GELU/Mish/Softplus 分解，只有每个中间原语及 dtype 路径可用才有候选。K=1 可做广播 Mul 改写，但不能把一般 K>1 点积换成逐元素 Mul；保留 bias/alpha/beta、BF16/FP16 舍入、中间保存值、随机和 alias 语义。
- 历史 PTA `matmul_fusion_rule(n,m,k)` 仅显式 False 额外 veto，不能替代已有全局 enable、capability、shape/rank/dtype/layout gate；历史分解 allow/deny 中 disable 优先，涉及 random decomp 时核对缓存与 import 生效时机。具体配置以目标版本为准，不当作 DVM 公共 API。
- Cat/View 和输出剪裁必须保留真实消费者及反向保存值，原地/out= 不能用 functional 假设代替。合法融合不等于性能收益；按目标输入、设备和相同计时口径对照完整调用及正确输出。
