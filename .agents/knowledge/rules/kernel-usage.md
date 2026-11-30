# KernelType 选择与使用规范

以 `include/dvm.h`、`src/dvm.cc::NewKernel`、`src/kernel.cc`、`src/xkernel.cc` 和 `docs/tutorial.md` 为准。KernelType 是计算组织形式，[算子 dtype](operator-types.md) 和 [特性兼容](feature-compatibility.md) 是另外的准入条件；不能因一种 Kernel 能创建就认为内部任意 op 组合合法。

## KernelType 选择

| C++ 类型 | Tester 类型名 | 用途及限制 |
| --- | --- | --- |
| kVector | `vector`（默认空字符串） | Vector 元 Kernel。构图域必须能仿射统一；多个 Reduce 需同输出域，View/Reduce 后融若不能统一域选 Spec 或显式切分。不能包含 Cube 计算。 |
| kCube | `cube` | 一个 MatMul/GMM 的纯 Cube 调用；A、B、可选 bias/组表为实际 GM access，Store 输出。在当前顶层 NewKernel 中和 Mix 共用实现，仍按纯 Cube 契约使用。 |
| kMix | `mix` | 一个 Cube 后融合 Vector；`MixKernelBase::Append` 拒绝第二个 Cube。后处理沿 Cube 输出 tile，需满足仿射和 shard；Cube 前面的计算先在其他 stage 生成 GM 输入。Cube 输出如被外部消费必须保留 Store。 |
| kParallel | `parallel` | 手工堆叠相互独立的 Vector/Cube/Mix，显式 ParallelAdd。各类核数配额不超过对应可用资源；不要依赖 sub-kernel 间先后顺序，不传跨并行组的未完成中间值。 |
| kSequence | `seq` | 手工顺序堆叠 Vector/Cube/Mix/Parallel，先 SequenceAdd 再构图。允许依赖，SequenceKernel::Append 自动插入跨 stage Store/Load 和 workspace；不能直接引用前 stage 的 Load 对象代替当前输入。不能嵌套 Sequence/Split/Eager。 |
| kSplit | `split` | 图模式自动切分复杂图。DVM 保存 build graph，按实际 shape/域建多个子 Kernel；需要多 Cube、异构域或复杂数据流时可选。 |
| kEager | `eager` | Eager 实时构图并自动切分；遇到外部消费/同步或不可融合算子时完成 Store、编译、下发；一次执行结束后 Clear，再构下一批。它不是静态图的 kDynamic 标志。 |

显式选择 kVector/kMix 适用于用户已知融合范围的情况；不能满足其域约束时，可用 Sequence、Split 或保留框架 fallback。自动切分也不能补救不支持的 dtype/API；仍需预先满足 [融合准入](fusion.md)。

## Flags 与模式

C++ `Reset(KernelType, flags)`，Tester 类型串用冒号和逗号，例如 `vector:dyn,spec`、`split:dyn,unify_ws`。

| flag / 配置 | 适用条件 |
| --- | --- |
| kDynamic / dyn | 静态图、输入 shape/stride/标量可能变化：在每一轮执行准备好实际元信息，再 Normalize/生成。Parallel/Sequence 父 Kernel 会传递 dynamic flag 给子 Kernel；Eager 另有生命周期。 |
| kSpeculate / spec | Vector 推测性组合（如 Reduce 后融）。旧 `_SpecVector::Next` 由 SpecNext 标记候选 stage 的边界，无法合法单 Kernel 时使用回退 stage。仅在对应 Spec Vector 使用 SpecNext；普通 Kernel 调用该接口不安全（实现是类型转换）。 |
| kUnifyWS / unify_ws | 当前 NewKernel 选择动态 Split 与 Eager 的统一 workspace 变体；不是所有类型通用的共享内存开关。 |
| kLazyCodeGen / lazy | 当前 Eager 的 lazy codegen 分支，不能由普通 kVector/kMix 的 flag 解析推导相同能力。 |
| kOptFractalTrans / opt_fractal | 常规 Vector 选择 FractalSchGen 以优化符合条件的转置；它与普通 Slice/Concat/Split View scheduler 的组合有约束。 |
| kPrivate1 / priv1、kPrivate2 / priv2 | 内部实验或版本专用标记；当前 priv1 可选择 SpecVecKernel/GraphKernel，priv2 未形成对应公共使用契约。不要作为对外稳定 flag；核对 NewKernel、实际类型和 UT，尤其当前 priv1 的 SpecNext 是 no-op，与旧版按 stage 分隔的语义不同。 |

不要任意叠加 flag：`NewKernel`/`ParallelKernel::AddKernel` 实际选择的实现决定是否生效。例如 ParallelAdd 的 Vector 子 Kernel 直接创建 VKernelS，不能假定 spec flag 自动创建 _SpecVector。

## 构图与执行生命周期

1. **初始化与构图。** Reset 选对类型，再以 Load/ViewLoad/GlobalAccess（仅需 GM access 的专用原语）等构建输入，组合合法原语，明确每个外部输出 Store。当前构图的 NDObject 不跨 Kernel Reset/销毁复用；GlobalAccess 等用于 GM 地址的 handle 也要保持调用期有效。Kernel 的 C++ 拷贝构造/赋值转移实现指针，不是深拷贝；需要独立构图用 Clone 和正确的 CloneHelper 映射。
2. **元信息。** `IntArrayRef` 是非 owning 指针+长度，shape/stride 所指存储需在使用期有效，更新后才 Normalize；stride 单位为元素，GM offset/设备搬运另按接口处理。`ScalarRef` 同样在生成时读取。Tensor 算子的两个输入按目标 dtype 显式对齐；广播轴必须合法，不依赖 Release 中的断言检查所有输入。
3. **生成与重定位。** 常规静态图静态 shape 的 Normalize（或等价生成入口）完成一次编译，之后 CodeGenR 主要重定位真实 Load/Store GM 地址并分配 workspace；静态图动态 shape 每轮更新 shape/stride/ScalarRef 后重新 Normalize，再 CodeGen 重定位和分配当轮 workspace。`Kernel::PreCodeGen`/`Launch(relocs,..., workspace, stream)` 是分离预生成和下发的另一入口，使用时保持同一轮状态。Split 变体有独立 CodeGenR；Eager 构图时已 Normalize，不要求单独 Normalize。
4. **执行和复用。** Launch 使用正确 stream，workspace、输入及输出内存在设备操作完成前有效。静态复用仅更新正确的地址等运行值；需要重新编码的 shape/常量不能只改地址。动态多次调用应保持 build graph 和输入/引用恢复一致。Eager 在上一次执行所需资源生命周期结束后 Clear，或 Reset 重建。单个 Kernel 不支持多线程竞争重入，不同线程执行阶段需有明确串行交接。
5. **特殊绑定和输出。** SetStoreInplace 仅适用于 IsSplit（Split/Eager）；复用要求实际 dtype/字节数、shape/layout、别名和最后消费者允许。SetStoreTemp、SetLoadBind 是临时中间输出/绑定机制，不是普通全局 Store 的替代。Custom 多输出通过 ExtOut 获取，并保留所有外部用户；不要丢失跨 stage 依赖、反向保存值或实际写回。

进程级 Config（确定性、tuning、VF 等）在构图与生成前设置，不能在同一活跃 Kernel 对象的构图/Emit 之间随意切换，尤其 ReduceOp 的构造与 Emit 都依赖确定性状态。动态异常须保留真实输入序列，对照每轮 shape/stride、workspace、DAS 与临时构图状态恢复；不能仅用单次成功代替多轮行为。

## Tester 与验证入口

`python/dvm/tester.py` 中的 Tester 提供构图/输入绑定、run_check、dump/DAS、采样。Tester 空显式 passes 与 use_pass_opt=True 不等价：要核验生产默认 Pass，选择实际默认优化器；要隔离某 Pass，明确 set_passes 的作用路径。并行、顺序、Spec、Split、静动态模式分别可参考 `tests/ut/test_parallel_fusion.py`、`test_sequence_fusion.py`、`test_spec_vector.py`、`test_split_graph.py`、`test_split_sym_graph.py`、`test_eager_fusion.py`、`test_dynamic_shape.py`，API 细节直接查源码。
