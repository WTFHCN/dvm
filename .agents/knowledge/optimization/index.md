# DVM 算子优化方法索引

Optimization 知识库说明**已有性能问题的成因、可复用的优化原理、适用边界及收益证据**。与其他知识的职责不同：`api/` 描述接口契约，`rules/` 描述合法融合、Kernel 类型及特性兼容，`debug/` 解释诊断产物，`optimization/` 解释在满足正确性和准入条件后如何降低开销。Skill 可引用这些知识，但任务入口、执行步骤和工作流不在本目录维护。

## 专题

| 专题 | 主要开销与适用场景 | 技术内容 |
| --- | --- | --- |
| [内存优化](memory.md) | GM 带宽、L2 miss、UB/workspace 容量、同 shape 地址敏感 | 真实流量、HBM/L2 带宽平台、L1/L0/UB 复用、FSDP 对齐、页/TLB、VMM |
| [流水优化](pipeline.md) | MTE 等待、Vector/Cube 空闲、MIX_AIC 尾轮长、CV 中间量 | MTE2/V/MTE3 Ping/Pong、CV shard/slot、C310 L0C→UB、同步与反压 |
| [CCE / 指令优化](cce.md) | Device Scalar 高、重复 decode/发射、短算子计算开销 | VM rounds/dispatch、C220 Count/Repeat/vbrcb、C310 Reg API、SIMD-VF |
| [切分优化](tiling.md) | 小 Tile、核数不足、尾 Wave、大 K、短归约、过度 VF | UB 约束、body/tail、非归约轴切分、Cube tiling、SplitK/GMM、VF 分区 |
| [分型优化](fractal.md) | 转置/非连续 View 大量窄 DMA、ND2NZ、padding 膨胀 | C220 ViewLoadT/X/StoreX、Fractal 布局、NZ 预转、C310 ND-DMA、选路 |
| [算法与图融合优化](algorithm-fusion.md) | 无效计算、重复广播/归约、物化中间量、图节点过多 | 等价代数变换、Vector 算法、保存值/精度、MatMul 后融合、直接输出 |
| [Host 与动态运行时优化](host-runtime.md) | Device 时间不变但 step 慢、动态规划开销、整网重复任务 | metadata view、输出分配、动态 workspace、实际 task/step 归因与组合收益 |

同一个问题可能同时涉及多个专题。例如缩小转置的 Tile 可以降低 UB 峰值，却增加 VM dispatch；CV 直通可能减少 GM 往返，却因 staging 容量使 epilogue Tile 变小；大 K 分段可以改善 L2 驻留，却引入 FP32 partial 和额外 launch。各专题分别记录这些代价，而不是将某个配置当作通用加速开关。

## 技术证据与比较口径

- **实现版本：** 文中源码入口与实现示例以本知识整理时的 DVM 基线 `ff6375c` 为参照，可在 `src/` 和 `python/dvm/` 定位。C220 与 C310 是不同的 Device 架构；910B/910C、950PR/950DT、CANN 版本、模拟器均有各自条件，不能把历史 Tile、lane、event 或容量参数当作跨版本规格。
- **等价工作量：** 同一 shape、dtype、stride/format、trans、确定性、数值契约才适合直接做 A/B。相同节点数不代表相同任务；一次逻辑算子调用要包括实际初始化、padding/Layout 转换、所有 SplitK 或归约阶段、Cast 与输出。
- **计时层级：** 源码、DAS（DVM 字节码反汇编）和生成指令证明结构；simulator tick 证明仿真行为；Device task sum 统计任务工作量，stream Event 统计该流上的完整调用时间；同步 Host wall/训练 step 才包含相应 Host、launch、等待和与其他任务的重叠。Scalar、MTE、MAC、Vector active 区间可以重叠，不能把各流水 busy 时间直接相加。相同设备、频率、工具链、binary、预热与采样条件是定量数据可比较的前提。
- **收益边界：** 优化后的有效输出、必须的中间舍入、确定性、别名与写出范围不能变；小 shape、非整除尾块、不同布局、静/动态及跨轮输入是重要反例。结构减少但没有时间对照时，记为机制或候选；仿真改善不换算成真机时间；局部 Event 或 task sum 不换算成整网实测收益。

专题中的历史数据来源于已有 PyTorch/DVM 性能复盘和[此前的专题指南](https://github.com/WTFHCN/dvm/commit/28eb5834efce5ee332c946db20a5533aee0db5c5)。表述区分实测、仿真、生成码和分析模型；历史分支与实验不代表全部方法已在本基线实现，不将未记录的样本、版本或硬件信息补写为已知事实。本次知识整理未新增设备基准测试。
