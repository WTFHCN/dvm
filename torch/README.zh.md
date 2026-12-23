# torch_dvm · PyTorch Eager 模式下的 CUDA 算子融合

[English](README.md) | **简体中文**

`torch_dvm` 为 NVIDIA GPU 上的 PyTorch Eager 程序提供运行时算子融合。模型代码可以直接使用标准 `torch.Tensor` 和 Python 控制流。
启用后，扩展通过 PyTorch 的 ATen 分派层将可融合的算子组成局部计算图。DVM（Device Virtual Machine）根据张量的实际形状将图编译为字节码，并在当前 CUDA 流上执行。

例如，对形状相同的连续 FP32 CUDA 张量，`(a * b + c).relu()` 中的乘法、加法和 ReLU 可在一个 GPU 内核中完成，减少内核启动次数和中间结果的显存读写。
`sum` 和 `mean` 等归约也可与上游逐元素运算融合，DVM 根据数据依赖决定是否分段执行。

## 安装

### 安装预编译 wheel

[DVM v2.12.0](https://github.com/mindspore-ai/dvm/releases/tag/v2.12.0) 提供适用于 Linux x86_64 和 CPython 3.11 的 wheel。
每个 wheel 都包含 DVM CUDA 后端。请根据 PyTorch 版本下载对应的 wheel。

| PyTorch 版本 | 下载 |
| --- | --- |
| `2.15.0+cu132` | [适用于 PyTorch 2.15.0 的 torch_dvm](https://github.com/mindspore-ai/dvm/releases/download/v2.12.0/torch_dvm-2.12.0%2Bpt2.15.0.cu132-cp311-cp311-linux_x86_64.whl) |
| `2.16.0+cu132` | [适用于 PyTorch 2.16.0 的 torch_dvm](https://github.com/mindspore-ai/dvm/releases/download/v2.12.0/torch_dvm-2.12.0%2Bpt2.16.0.cu132-cp311-cp311-linux_x86_64.whl) |

下载后对照 [SHA256SUMS](https://github.com/mindspore-ai/dvm/releases/download/v2.12.0/SHA256SUMS) 校验文件。
以 PyTorch 2.16.0 为例，在下载目录中运行以下命令。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu132 'torch==2.16.0+cu132'
python -m pip install ./torch_dvm-2.12.0+pt2.16.0.cu132-cp311-cp311-linux_x86_64.whl
python -m pip check
```

### 从源码构建

在仓库根目录运行 `bash build.sh -t` 默认构建 **cu132**。每个 PyTorch、CUDA、Python ABI 和平台组合
在 `dist/` 下生成一个多架构 wheel，内含 DVM CUDA 后端。构建时，所选 Python 环境的
`torch.version.cuda` 和 `nvcc` 的主、次版本都须与目标一致。可以用 `PYTHON` 和 `CUDA_HOME` 选择环境。

所有 CUDA 版本的 wheel 都以计算能力 7.0（`sm_70`）为下限。默认编入所选 PyTorch 列表中达到该下限的全部原生代码（`sm_*`）和 PTX（`compute_*`）目标。
在构建环境中运行 `python -c "import torch; print(torch.cuda.get_arch_list())"` 即可查看 PyTorch 的列表。构建机可以在没有 GPU 的情况下交叉编译。

| CUDA 目标 | 构建命令 |
| --- | --- |
| cu132（默认） | `bash build.sh -t` |
| cu126 | `bash build.sh -t -c cu126` |
| cu130 | `bash build.sh -t -c cu130` |
| cu134 | `bash build.sh -t -c cu134` |

例如，在 CPython 3.11、`torch==2.16.0+cu132` 和 CUDA Toolkit 13.2 的 Linux x86_64 环境中运行

```bash
bash build.sh -t
python -m pip install dist/torch_dvm-<version>+pt2.16.0.cu132-cp311-cp311-linux_x86_64.whl
```

使用上述官方 PyTorch wheel 时，`torch_dvm` 会编入 `sm_75`、`sm_80`、`sm_86`、`sm_90`、`sm_100` 和 `sm_120` 六个原生目标。[PyTorch 2.16.0 官方 wheel 构建配置](https://github.com/pytorch/pytorch/blob/v2.16.0/.ci/wheel/linux/build_env_setup.py#L84-L87)

安装时使用构建日志打印的 wheel 路径。安装后的版本号包含 PyTorch 和 CUDA 版本，例如 `2.12.0+pt2.16.0.cu132`。安装依赖锁定到构建时的 PyTorch 发行版本。

## 使用示例

融合默认关闭。在训练或推理脚本入口导入 `torch_dvm`，启动 Python 时设置 `TORCH_DVM_FUSION=True`。扩展在首次导入时读取这个变量。

将下面的 CUDA 算例保存为 `example.py`。

```python
import torch
import torch_dvm

x = torch.tensor([-2.0, 0.0, 3.0], device="cuda")
y = (x * 2 + 1).relu()
print(y.cpu().tolist())  # [0.0, 1.0, 7.0]
print(torch_dvm.stats()["graph_sizes"])
```

运行示例并启用融合。

```bash
TORCH_DVM_FUSION=True python example.py
```

`y.cpu()` 会触发融合计算。统计结果 `{3: 1}` 表示乘法、加法和 ReLU 组成了一张包含三个算子的图。
若希望 ReLU 使用 PyTorch 原生实现，可在同一变量中设置 `disable_ops=relu`。此时统计结果为 `{2: 1}`，乘法和加法仍在同一张图中。

```bash
TORCH_DVM_FUSION="True disable_ops=relu" python example.py
```

## 架构

| 层 | 位置 | 职责 |
|---|---|---|
| L1 | `include/`、`src/` | 纯 C++：`dvm::Kernel`、codegen、launch。**零 torch 依赖** |
| L2 | `torch/csrc/fusion/` | 设备无关融合核：`SideTable`、`GraphKernel`、`GraphManager`、`OpEmitter`、`TrimPolicy` |
| L3 | `torch/csrc/dispatch/` | ATen CUDA 和 AutocastCUDA 分发覆盖、原生类型转换优化、原始 kernel 捕获和全量守卫 |


## 正确性机制

| 机制 | 覆盖的失败模式 |
|---|---|
| 分派前 flush（命中/未命中注册表都 flush） | Pending 被未覆盖的算子消费 → 静默错数 |
| 复用图输入前检查存储偏移、形状、数据类型和步长 | 同一存储上的不同视图可能读取不同元素 |
| `need_flush_for_writable`（查所有操作数，含只读操作数） | `a.add_(b)` 中 `b` 仍 Pending |
| host-read 算子强制 flush | `.item()` / `.cpu()` 读到 0 |
| Python Event / Stream 同步 API 前 flush | 同步点越过尚未提交的 Pending 计算 |
| capture 期间整体禁用融合 | CUDA Graph replay 重复执行 |
| 死存储消除（weak anchor + storage 引用计数） | 只落地真正活着的值 |
| 无 Store 的退化图直接丢弃 | DVM 无法对空图 codegen |

## 覆盖范围

以下算子可以加入融合图。

`add` `sub` `mul` `div` `maximum` `minimum` `pow(Tensor,Scalar)` `neg` `relu`
`sqrt` `rsqrt` `abs` `exp` `log` `reciprocal` `sigmoid` `tanh` `clamp` `round` `floor`
`ceil` `trunc` `sum` `mean` `native_dropout_backward` `tanh_backward` `eq` `masked_fill` `masked_fill_` `add_`。

守卫会在调用原生 ATen kernel 前提交待执行的计算。高频算子直接使用 ATen 定义的函数签名，避免参数装箱。

将待执行张量的数据指针传给外部 CUDA kernel 前，先调用 `torch_dvm.flush()`。

## 性能

在同一张 NVIDIA A100 PCIe 40 GB 上，使用 PyTorch `2.16.0+cu132` 对比原生 eager 和启用 `torch_dvm` 后的训练性能。
测试使用 PyTorch Hugging Face 套件（`benchmarks/dynamo/huggingface.py`）的默认批大小和 `--training --performance --amp --disable-cudagraphs` 参数。
9 个模型均通过套件的精度检查。

| 模型 | 批大小 | 原生 eager（毫秒/步） | `torch_dvm`（毫秒/步） | 端到端加速比 |
| --- | ---: | ---: | ---: | ---: |
| `GoogleFnet` | 16 | 110.27 | 85.46 | **1.2902×** |
| `T5Small` | 4 | 91.34 | 77.18 | **1.1835×** |
| `T5ForConditionalGeneration` | 4 | 91.19 | 77.51 | **1.1764×** |
| `DistillGPT2` | 16 | 87.95 | 76.08 | **1.1562×** |
| `AlbertForMaskedLM` | 4 | 228.60 | 199.63 | **1.1451×** |
| `DistilBertForMaskedLM` | 128 | 74.74 | 69.01 | **1.0830×** |
| `LayoutLMForMaskedLM` | 16 | 110.05 | 101.94 | **1.0795×** |
| `PLBartForCausalLM` | 8 | 60.38 | 56.17 | **1.0751×** |
| `BertForMaskedLM` | 16 | 69.21 | 66.39 | **1.0425×** |

每轮对原生 eager 和 `torch_dvm` 各测量 30 次单步耗时，分别取中位数。
端到端加速比为前者除以后者，计算时使用未舍入的数值。
表中列出 3 轮加速比的中位数及对应轮次的单步耗时。

## 调试

用 `torch_dvm.Explorer()` 查看一次模型迭代或一段算子链的成图情况。进入 `with` 块时，
它会清零当前进程的融合计数并启用融合。退出时，它会提交待执行的图，并将统计结果写入 `ex.report`。

```python
import torch
import torch_dvm

x = torch.ones(4, 8, device="cuda")
with torch_dvm.Explorer() as ex:
    y = (x * 2).sum(dim=1)

print(ex.report["graph_sizes"])  # {2: 1}
print(ex.report["by_reason"])    # {'Manual': 1}
```

改用 `torch_dvm.Explorer(disable_ops="sum")` 再运行一次，可以看到 `sum` 走原生实现时的变化。

- `graph_sizes` 从 `{2: 1}` 变为 `{1: 1}`。默认情况下，乘法和求和组成一张双算子图。禁用 `sum` 融合后，图中只剩乘法。
- `by_reason` 多出一次 `NonFusibleOp`，对应执行原生 `sum` 前的 flush 请求。两次运行中的 `Manual` 都来自退出 `with` 块时的 flush 请求。

`ex.report["summary"]` 中的 `emit` 和 `flush` 分别给出已提交的算子总数和图数。
如果用 `torch_dvm.enable()` 手动启用融合，可以调用 `torch_dvm.flush()` 提交当前图，调试结束后用 `torch_dvm.disable()` 恢复原生分派。

## 测试

在仓库根目录运行 Eager 融合测试。

```bash
python -m pytest torch/tests -q
```
