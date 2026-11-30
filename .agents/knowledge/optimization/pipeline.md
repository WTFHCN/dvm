# 流水优化：MTE、Vector、Cube 与同步

## 1. 从串行开销到合法重叠

流水优化不只是合并 launch，而是让独立数据块在不同执行单元并行。Vector 的基本环节为 GM→UB (MTE2)、片上计算 (V)、UB→GM (MTE3)；Cube 包括 L1/L0 load、MAC、Fixpipe；CV 额外涉及 AIC/AIV 的跨核组生产消费。

令完全独立的两个阶段耗时为 `TC` 和 `TV`，T 个等量 tile 且可以无额外开销重叠时，串行时间为 `T × (TC + TV)`，双阶段理想吞吐模型为 `TC + TV + (T-1) × max(TC, TV)`。这只是上限分析：流水启动、尾部 drain、不同 tail、slot 数、内存争用、反压、实际依赖都会偏离该模型。三种流水的 active 也可以重叠，不能把 MTE2、Scalar、Vector、MAC 的 busy 数直接相加得到 kernel 用时。

## 2. Vector 搬运 Ping/Pong

小 stride View 或短 partial 的旧路径可能对每行独立 DMA 后立刻计算，内核同时受 Scalar 发射、MTE 和同步限制。沿真实连续区域把多行读入 scratch，再片上 gather/transpose，合批后交错两槽，使 MTE2 读取下一批与 Vector 计算当前批重叠；Store 的 V 构造下一批也可与 MTE3 写出当前批重叠。[分型优化](fractal.md) 说明实际 batch 形状和读写粒度。

以 MTE2→V 为例，slot 的生命周期如下，MTE3 存在时还须覆盖写回对该 slot 的引用：

~~~text
                  t0         t1          t2         t3
MTE2 (load)       A→ping     B→pong      C→ping     D→pong
Vector (consume)             ping(A)     pong(B)    ping(C)
slot A            produce → ready → consume done → free
~~~

- 各槽有独立的 ready/consume/free 所有权，生产下一轮先等该槽旧数据的最后消费者；跨槽等待不能代表本槽已空闲。
- 首轮也可能依赖前一个 op 的 workspace 或前序 PIPE_V 读写，不能因为新增双槽事件就删除入口依赖。尾程序处理不足一批时，仅对实际发射的 load/store 匹配事件，最后 drain 所有仍在使用的 scratch。
- MTE2、V、MTE3 均可有不同的单批成本。双缓冲只有在 DMA 与计算能独立发射、可重叠且额外 scratch 不显著压缩 Tile 时有效；非常短的单批、共享 DMA 饱和、片上重排过重等场景可能不受益。
- 内部 V→V 层间依赖不同于 MTE→V 跨 pipe 依赖；在 auto-sync-off 时 Scalar 写 UB 后由 V 读取，可能需要真实 S→V 屏障。连续独立组可以合批发射，但有读后写/写后读 hazard 的区域不能仅靠源码指令顺序保证可见性。

历史 C220 ViewStoreX 流水对照 FP16 271.990→237.240 μs、FP32 210.583→193.482 μs；实现仍保留真实入口 PIPE_V 依赖。减少同步数并不是性能结论，比较的是完整调用的实际时间及 Store 的正确性。

## 3. CV 的基本块映射

一个 Cube 输出 tile 由若干 Vector subtile 消费，V kernel 不必等待所有矩阵计算完成。概念上对于连续 ND、每 batch 输出 `[M,N]`，Cube tile `[Bm,Bn]`：

- 逻辑 tile 数 `T = batch × ceil(M/Bm) × ceil(N/Bn)`（仅 M/N 均匀分块的例子）。
- 以 batch、行块、列块坐标 `(cidx,midx,nidx)` 表示整 tile 时，元素起始 offset 为 `(cidx*M + midx*Bm)*N + nidx*Bn`。
- 对完整 tile 内采用线性切分的 V subtile `t`，其起始元素 `begin = t*tile_stride`；相对位置 `row = begin/Bn`、`col = begin%Bn`。实际 shard 采用运行时 slice_n、stride、tail、padding 和 broadcast，边缘不能盲用 Bn 或全矩阵通用公式。
- `SLoad/SStore` 根据 shard 的实际 slice、坐标进行二维搬运；相对于整矩阵物理 stride 定位普通输入/输出，对 tile-local workspace 或 L0C→UB 的输入按其特殊布局定位。广播 M/N、batch 的输入使用各自 stride 或 rounds 映射，广播输出须有唯一写者。末行/末列和非整除 subtile 有实际写出限制。

当前源码参照 `src/vm_aiv.cce`、`src/vm_aiv_c310.cce` 中 `SLoad/SStore`，`src/xkernel.cc` 中 `MixKernelBase::DoCodeGen` 和 `src/code.cc` 中 Mix entry 生成。真实 DVM shard 的坐标、方向和偏移优先于上述便于理解的连续 ND 公式。

## 4. 直接输出绑定、Ping/Pong workspace 与 C310 直通

设 full tile 数据的字节数 `Btile = Bm*Bn*itemsize`、实际 Cube work 数 `T`、CV 组数 `P`。若中间值不能合法绑定最终输出，按组使用两个 slot 的 GM workspace：

`Wslot = min(T, 2P) * Btile`

一组内各 tile 在 Ping/Pong 间交替；以常见轮次和核组编号为例，地址可由 `(parity*P + group_id)*Btile` 确定，但实际实现须遵循真实 tile/work 编号。首 wave 少于 P 个 tile 和最后的 vacated slot 不需额外整矩阵存储。这个公式仅为 tile staging 大小，不含同步消息、其他中间量或通信临时区。

当前源码中的 `CubeOp::PostFusionWorkSpace`（`src/ops_m.h`）按 `min(core_loop_, 2*block_dim_) * BaseSize()` 计算 tile staging。`MixKernelBase::DoCodeGen` 区分下列通路：

| 通路 | 条件与实现 | 代价/约束 |
| --- | --- | --- |
| 外部输出绑定 | Cube 本身存在真实输出，不是 stage-only | V 读取合法结果；不能为内部融合省掉需对外保存的值 |
| 输出 in-place 复用 | stage-only，GM 路径下 `InOutReusePlan/InOutReuseFind` 能找到合法复用 | 同类型与物理布局、生命周期及别名约束依旧成立；非原地全量覆盖时不能强用 |
| GM Ping/Pong | 无合法复用且为普通 stage-only GM 路径 | 可降低 workspace 的活跃 footprint；仍有 Fixpipe 写出与 V MTE2 读取 |
| C310 L0C→UB | stage-only 且模式为 `kCubeStoreUB`；非强制 GM 的 FP32 输出 | 两个 AIV 的实际 staging 容量、Fixpipe 对齐与 subtile 计划需要联动 |
| 通信相关路径 | peer store 等有专用通信和同步协议 | 不能套用普通本地 GM/UB 的 slot 与可见性假设 |

C220 的 Mix 需额外分配每组消息区；C310 直通 case 省去 Cube 中间量的 FIX→GM/L2→V MTE2 往返，但 V 的最终 Store、其他输入或 FP32 partial 仍可能访问 GM。历史实现有在 UB 保留整 Cube tile 或按 Vector subtile 预留 staging 的不同选择。当前 `DoCodeGen` 从半个 `BaseSize()` 预算出发，调用 Vector tiling 并根据两个 AIV 的最大分片（含 Fixpipe 16 行 padding）增大预算；**实际 staging 与 epilogue 的合法 Tile 是耦合的**。当 split_m 未对齐时还涉及具体 UnitFlag 行为，不能以整个 Cube tile / 2 简单认定每个 AIV 的容量足够。

## 5. C-bound、V-bound 与跨 wave 反压

C-bound 时，合理的 CV 可能在长 MatMul 过程中隐藏 V；V-bound 时，epilogue 的计算或访存慢会填满 staging、迫使 C 等待 free。C220 常见的 1 AIC : 2 AIV 模式中，两个消费者都满足相应分片及协议后，生产者才能复用相应数据。短 V 也可能让 MIX_AIC 变长：当 group_num>block_dim 时，同一核组要处理多个 wave，若跨 wave 的 ack/ready 状态等待不匹配，AIC 等待并非 V 的纯计算开销。

对该类依赖的判断包含：

| 通信阶段 | 生产方 | 消费/复用方 |
| --- | --- | --- |
| 计算完成和 ready | AIC / Fixpipe | 对应 AIV 在可见后开始读取 |
| 对应 subtile 消费完成 | 各 AIV | slot/group 的 owner 以协议等待 free |
| 多 wave 与空块 | 实际参与该轮的生产者 | 只等待实际发出的消息，避免尾轮多/少一次 |
| SplitK/归约相关阶段 | 首写、合法 partial 累加、末段生产者 | 只能消费完整有效值，或按专门协议消费合法 partial |

同一 event ID 的复用需要有效计数与正确 scope，不能以某次 C220 或 C310 实验的 counter 容量为通用硬件规格。跨核 flag 表示的同步条件还要覆盖实际数据 ordering；DCache 的 GM 可见性、L2 hint 和 LocalMemBar 属于不同层级。普通 cached scalar access 与其他 bypass 通路只有存在真实一致性依赖时才使用适当 cache/sync 指令；增加全局 barrier 可能使本来独立的流水串行。

历史 C220 simulator 中，group_num>block_dim 时确认跨 wave 的反向 ack 等待可以拉长 MIX_AIC，V add 自身并不慢；另一 950 simulator 实验用 BufferID 替换 flag 实现的耗时反而增加约 9%～13%。这些属于仿真或控制流证据，不是物理 Device timing。

## 6. CV 何时有净收益

CV 的任务减少、省中间字节与额外同步、分工、UB staging 都需要一起比较，尤其不能只拿已融合任务与原 MM 的单任务比。950PR BF16、按 K 分 8 组的 GMM+ReLU/residual 历史任务合计：

| (M,K_total,N) | 分开执行 | CV 融合 | 现象 |
| --- | ---: | ---: | --- |
| (256,2048,256) | 10.120 μs | 10.499 μs | 小问题额外开销略高 |
| (1024,8192,1024) | 78.834 μs | 64.261 μs | 较大 workload 具有净收益 |

上述形状是同一输出语义的两组对照，不是建议所有 GMM 开 CV。若 V subtiles 显著改变 Cube/Vector 分核、padding 或多轮归约，真实 task 构成与完整 Event 更有代表性。Qwen FFN 的 GEMM + SwiGLU backward 组合收益及证据口径见[算法与图融合](algorithm-fusion.md)及[整网归因](host-runtime.md)。
