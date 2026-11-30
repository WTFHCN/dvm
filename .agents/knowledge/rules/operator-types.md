# 算子数据类型与 C220/C310 支持矩阵

## 判定口径

`include/dvm.h::DataType` 当前只有 Bool、FP16、BF16、FP32、Int32、Int64 六种公开类型（下表简称 B、F16、BF16、F32、I32、I64）。C220 包括本仓映射的 910B/910 系列，C310 包括 950PR/DT；以 `Device.arch()` / `src/system.cc` 的实际 SoC 映射为准。

本表核对 `ff6375c` 的源码：
- **原生**：常规 VM 有对应 dtype 指令及目标架构 dispatch；不等于每个 shape、布局、KernelType 或 VF 都支持。
- **分解**：公共 `Kernel` 构图接口将算子转换为其他原语，例如 Cast、Broadcast、Extract/Pack。仍要检查这些原语在目标架构的支持和精度。
- **显式转换/不支持**：当前没有直接路径或没有该组合的通用语义，调用方须以正确语义显式转换或走其他实现，不能只依据公共枚举和 Host 指令表放行。

判断依据：`src/dvm.cc` 的 Kernel::Unary/Binary/GetBinaryS/Cast/Select/Broadcast，`src/ops.cc` 中 unary_id_list、binary_id_list、binarys_id_list、cast_id_list、reduce_x/y_list，及 `src/vm_aiv.cce`（C220）、`src/vm_aiv_c310.cce`（C310）各 DEF_DISP_*。表里出现 V_* 并不代表两架构都有 dispatch。UT 名称用于找到已有覆盖，不表示本次运行通过。

## Vector 计算

| 算子（Tensor 输入） | C220 | C310 | 限制 / 结果 |
| --- | --- | --- | --- |
| Sqrt、Log、Exp | 原生 F16/F32；BF16 经 F32 分解 | 同左 | 结果为输入 dtype；BF16 Unary 在当前公共构图中统一升 F32 再转回。 |
| Abs | 原生 F16/F32；I32 分解为 max(x,-x)，BF16 经 F32 | 原生 F16/F32/I32；BF16 经 F32 | I64 无通用 Abs；I32 边界需保持目标算术语义。 |
| Round、Floor、Ceil、Trunc | 原生 F32；F16/BF16 经 F32 | 同左 | 不把整数输入的这些 API 直接映射为浮点指令。 |
| Reciprocal | F16/F32 分解为 1/x；BF16 经 F32 | 同左 | I32/I64 没有整型 Div 支持。 |
| IsFinite | 原生 F16/F32；BF16 经 F32 | 原生 F16/F32；公共 BF16 Unary 仍先 F32（底层另有 BF16 handler） | Unary 返回输入 dtype 的 0/1，不是公共 Bool 结果。按消费者需要转换。 |
| Add、Sub | 原生 F16/F32/I32；I64 用 Extract/Pack 及 carry/borrow 分解；BF16 需显式转 F32 | 原生 F16/BF16/F32/I32/I64 | 输入 dtype 一致；不要因 C220 有 BF16 Cast/Cube 就直接使用 BF16 Vector 算术。 |
| Mul、Maximum、Minimum | 原生 F16/F32/I32；BF16 需显式转 F32 | 原生 F16/BF16/F32/I32 | I64 无此类 Binary 路径。 |
| Div | 原生 F16/F32；BF16 经 F32 | 同左 | I32/I64 无直接整型 Div。 |
| Pow（Tensor-Tensor） | F32 PowerOp handler；F16/BF16 先转 F32 | 同左 | Pow 不在普通 Binary 指令表中；Tensor PowerOp 只接受 F32，不把整数指数常量的特化用于任意 Tensor 指数。 |
| Equal、NotEqual | 原生 F16/F32/I32；B 经 F16、I64 分解 | 原生 B/F16/BF16/F32/I32/I64 | 高层 Compare 返回 B；中间比较结果可能为数值 mask（I64 比较中间为 I32）。C220 BF16 比较需显式 F32。 |
| Greater/GreaterEqual/Less/LessEqual | 原生 F16/F32；I32 用 min/max+等值比较，B 经 F16、I64 分解 | 原生 B/F16/BF16/F32/I32/I64 | C220 不直接发射 I32 的顺序比较或 V_CMP_INT64；高层分解有独立实现。 |
| LogicalAnd/Or、LogicalNot | B 经 F16；F16/F32/I32 的已归一化 0/1 mask 按 min/max、1-x 表达 | B 有原生逻辑指令；F16/F32/I32 的数值 mask 路径仍受 0/1 约束 | 数值逻辑仅可用于已证明 0/1 的 mask，不等同任意数值 truthiness。当前 BF16 And/Or 的公共映射不同于 F16/F32，未把它列作可直接依赖的逻辑语义；先转换合法 Bool/mask。 |
| Select（分支值类型） | 原生 F16/F32/I32；I64 拆成两路 I32；BF16 需显式转换 | 原生 F16/BF16/F32/I32/I64 | 两个分支同 dtype；cond 为合法 0/1 mask，Kernel 会转为分支 dtype，I64 用 I32 cond；Bool 分支没有 V_SEL 对应项。 |
| Axpy(x,y,alpha) | F32 分解为 Mul+Add | F32 原生 Axpy | 两个输入必须 F32，否则接口返回 nullptr。 |

Bool 不是通用数值算术 dtype：C220 的若干 Binary 会自动升 F16，C310 的 Add/Sub/Mul 等没有 Bool 算术 dispatch；不要利用这种架构差异代替上层明确的类型转换。

### Tensor-Scalar / ScalarRef

| 形式 | C220 | C310 |
| --- | --- | --- |
| Add/Mul/Max/Min 的常量或合法 ScalarRef | F16/F32/I32 原生 BinaryS；BF16 算术需先转 F32 | F16/BF16/F32/I32 原生 BinaryS |
| Div/ScalarDiv | F16/F32 BinaryS；BF16 先转 F32 | 同左 |
| CompareS | F16/F32 原生；I32 回退为 Broadcast+Tensor Compare；B 经 F16；BF16 比较需显式 F32 | B/F16/BF16/F32/I32 原生 |
| I64 Add/Sub/六种比较 | 编译期常量走宽整数专用拆分；ScalarRef 走 Broadcast+I64 Tensor 路径 | 走 Broadcast+原生 I64 Tensor 路径（无直接 I64 BinaryS/CompareS） |

- 常量减法可转 Adds/Muls；动态 ScalarRef 减法回退到 Broadcast+Tensor Sub。常量整数 exponent 的 PowS 分解乘法（负指数再 Reciprocal），应在可表示的指数范围和支持的 dtype 内使用；C220 BF16 并不会因此获得 BF16 Mul。其他 exponent 或 ScalarRef 走相应 Tensor 路径；正的标量底数另有 log×exp 快路。
- ScalarRef 在 emit 时编码，更新引用后按动态调用流程重新生成；不能在静态已生成的字节码中假设常量自动刷新。VF 不接纳 ScalarRef BinaryS/CompareS。

### Cast 原生转换边（两架构）

当前两架构常规 VM 均有下列直接边，其他高层 Cast 可能通过 `g_cast_staff_type` 串联中间类型：

| 源 dtype | 直接目标 dtype |
| --- | --- |
| B | F16 |
| F16 | B、F32、I32 |
| BF16 | F32、I32 |
| F32 | F16、BF16、I32、I64 |
| I32 | F16、F32、I64 |
| I64 | F32、I32 |

同 dtype Cast 返回原对象；公共 Cast 到 Bool 对一般数值先做 !=0（C220 的 BF16 先升 F32），不是简单截断。比较/逻辑结果有 NoLossCast 路径，可消除中间 mask Cast。中间浮点转换、rounding、截断及超范围行为需按目标语义验证，函数名 NoLossCast 不代表任意整型/浮点转换精确无损。

## Reduce、访存及特殊算子

| 原语 | C220 | C310 | 额外约束 |
| --- | --- | --- | --- |
| Reduce Sum | F32 | F32 | `Kernel::_Reduce` 对非 F32 Sum 返回 nullptr；F16/BF16 先 Cast 到 F32，之后按所需输出 dtype Cast。 |
| Reduce Max/Min | F16、F32 | F16、F32 | BF16/I32/I64/B 没有当前 ReduceX/Y 对应项；不能任意把 I32 转 F32 假装精确 max/min。 |
| ElementAny | F32 | F32 | `ElementAnyOp` 构造要求 F32，输出为单元素；非通用 Bool reduce。 |
| Load/Store/Copy、Reshape | 六种公开 dtype 的数据与元信息 | 同左 | Load/Store 连续数据类型与实际字节数一致；Reshape 保持 numel，不因此保证任意非连续布局可融合。 |
| Broadcast | F16/BF16/F32/I32；B 经 F16、I64 tensor 经 Extract/Pack，I64 scalar 有 B64 指令 | B/F16/BF16/F32/I32/I64 | B16/B32 是搬运宽度，不代表 BF16 算术；合法广播要求每个轴相等或为 1。 |
| ViewLoad/ViewStore、Slice 等 | 支持的 stride 与搬运路径 | 支持的 stride 与搬运路径 | View stride API 以元素为单位，Host 转字节；特殊转置/fractal/gather 搬运有位宽、shape、对齐及 tail 限制，不由 Load 的六种类型泛化；核对 `src/ops.cc`、`src/schedule.cc` 及目标 VM 的实际路径。 |
| GatherLoad | 不支持（Kernel 显式架构拒绝） | B16/B32 handler | 数据宽度 2/4 字节（FP16/BF16/FP32/I32 的候选搬运，现有 UT 覆盖 FP16/FP32/I32）；index 必须是实际 GM Int32 access，axis 与 shape 合法，index 在有效范围；支持 element/slice 两种输出形状。Emit 要求无 shard，不直接进入 Mix 的 CV shard。 |
| OneHot | F16/BF16/F32/I32 输出 | 同左 | Int32 indices、有效 depth 和 axis；按实际 on/off 值 dtype 构造。类型实例见 `Kernel::OneHot`，UT 有四类输出；不宣称 Bool/I64 输出。 |
| RemovePad | 2/4 字节数据 | 2/4 字节 handler | C220 默认 InsertRemovePad Pass，C310 默认不启用该 Pass；其与确定性、Concat/Split 的限制见 [兼容规则](feature-compatibility.md)。 |
| AllReduce/AllGather/ReduceScatter/MultiLoad | 当前 peer/comm 指令路径 | 当前 VM 没有对应 peer/comm dispatch | 不能由公共通信 API 决定通用类型。AllReduce 的 sum/max 路径及 BF16 经 F32 累加实现在 `src/ops_c.cc`；ReduceScatter 受 rank 和 dtype 对应 Add 指令约束，AllGather 保持数据布局。按 `tests/ut/comm/` 对应 dtype、rank/通信域及模式核对，不当作任意类型支持。 |

## Cube / GMM

两架构的 MatMul/GMM 输入只用相同 FP16 或 BF16；不支持将 F32/Int32/Int64/Bool 当作 Cube 输入（`CubeOp::CodeGen`）。输出通常与输入类型一致，FP32 partial/accumulation 由内部 Cube 策略控制，不能等同于公开 F32 输入能力。支持 bias、A/B transpose、矩阵的至多两层可广播 batch 维；检查有效 M/N/K、对齐与 GM 布局。C220 BF16 bias 可由 StageCodeGen 转 F32；C310 走其实际 device 路径。

- GMM `kSplit_M`：A 的 M 行按 group_list 分段，对每组权重计算，B 为三维 [G,...]，输出 [M,N]。`kSplit_K`：A/B 沿 K 按组计算，每组输出一个 [M,N]，总输出 [G,M,N]；不是普通 SplitK 的同一输出累加。group_list 使用 Int64，边界/长度模式分别按 bound/size 解释；组维、bias 和总范围正确，空组及尾组按版本处理。
- `kSplit_N` 虽在 enum 中，当前 GmmOp 的分组输出和 device 路径主要实现 M/K；不将枚举存在视为 N 分组已支持。
- C220 的 padding、ND2NZ、内部 SplitK 属于 Host tactic；C310 在当前 `CubeOp::InferTactics` 中提前返回。更细的分工和出数约束见 [特性兼容](feature-compatibility.md)。

源码：`src/ops_m.cc/.h`、`src/xkernel.cc`、`src/vm_aic.cce` / `src/vm_aic_c310.cce`。现有 UT：`test_elemwise.py`（含 C310 BF16、int64、Axpy）、`test_cmp.py`、`test_select.py`、`test_cast.py`、`test_broadcast.py`、`test_reduce.py`、`test_onehot.py`、`test_gather_load.py`、`test_matmul.py`、`test_gmm.py`。涉及 VF 还需单独满足 [VF 准入](fusion.md#c310-vf-融合准入)。
