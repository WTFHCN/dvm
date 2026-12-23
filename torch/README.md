# torch_dvm · CUDA Operator Fusion for PyTorch Eager Mode

**English** | [简体中文](README.zh.md)

`torch_dvm` provides runtime operator fusion for PyTorch eager programs on NVIDIA GPUs. Model code uses standard
`torch.Tensor` objects and Python control flow. When enabled, the extension groups eligible operators into local
computation graphs through PyTorch's ATen dispatcher. DVM (Device Virtual Machine) compiles each graph to bytecode
using the runtime tensor shapes and executes it on the current CUDA stream.

For example, given contiguous FP32 CUDA tensors of the same shape, `(a * b + c).relu()` can execute the multiply,
add, and ReLU in one GPU kernel, reducing kernel launches and global memory traffic for intermediate results.
Reductions such as `sum` and `mean` can fuse with their elementwise producers. DVM splits execution when data
dependencies require it.

## Installation

### Install a prebuilt wheel

[DVM v2.12.0](https://github.com/mindspore-ai/dvm/releases/tag/v2.12.0) provides wheels for Linux x86_64 and
CPython 3.11. Each wheel includes the DVM CUDA backend. Download the wheel matching your PyTorch build.

| PyTorch build | Download |
| --- | --- |
| `2.15.0+cu132` | [torch_dvm for PyTorch 2.15.0](https://github.com/mindspore-ai/dvm/releases/download/v2.12.0/torch_dvm-2.12.0%2Bpt2.15.0.cu132-cp311-cp311-linux_x86_64.whl) |
| `2.16.0+cu132` | [torch_dvm for PyTorch 2.16.0](https://github.com/mindspore-ai/dvm/releases/download/v2.12.0/torch_dvm-2.12.0%2Bpt2.16.0.cu132-cp311-cp311-linux_x86_64.whl) |

Verify the download against [SHA256SUMS](https://github.com/mindspore-ai/dvm/releases/download/v2.12.0/SHA256SUMS).
For PyTorch 2.16.0, run these commands from the download directory.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu132 'torch==2.16.0+cu132'
python -m pip install ./torch_dvm-2.12.0+pt2.16.0.cu132-cp311-cp311-linux_x86_64.whl
python -m pip check
```

### Build from source

Run `bash build.sh -t` from the repository root to build **cu132** by default. Each
combination of PyTorch, CUDA, Python ABI and platform gets one multi-architecture
wheel in `dist/` with the DVM CUDA backend. Both `torch.version.cuda` in the build
environment and the major and minor version of `nvcc` must match the target.
Use `PYTHON` and `CUDA_HOME` to select the environment.

All CUDA wheels require compute capability 7.0 (`sm_70`) or newer. By default, the wheel includes every native
code (`sm_*`) and PTX (`compute_*`) target in the selected PyTorch build that meets this minimum. Run
`python -c "import torch; print(torch.cuda.get_arch_list())"` in the build environment to see PyTorch's list.
You can cross-compile on a host without a GPU.

| CUDA target | Build command |
| --- | --- |
| cu132 (default) | `bash build.sh -t` |
| cu126 | `bash build.sh -t -c cu126` |
| cu130 | `bash build.sh -t -c cu130` |
| cu134 | `bash build.sh -t -c cu134` |

For example, on Linux x86_64 with CPython 3.11, `torch==2.16.0+cu132` and CUDA Toolkit 13.2, run

```bash
bash build.sh -t
python -m pip install dist/torch_dvm-<version>+pt2.16.0.cu132-cp311-cp311-linux_x86_64.whl
```

With the official PyTorch wheel in this example, `torch_dvm` includes six native targets (`sm_75`, `sm_80`,
`sm_86`, `sm_90`, `sm_100`, and `sm_120`). [PyTorch 2.16.0 wheel configuration](https://github.com/pytorch/pytorch/blob/v2.16.0/.ci/wheel/linux/build_env_setup.py#L84-L87)

Install the wheel path printed by your build. The installed version includes the PyTorch and CUDA
versions, for example `2.12.0+pt2.16.0.cu132`. The wheel pins the PyTorch distribution it was built with.

## Usage

Fusion is off by default. Import `torch_dvm` at the start of your training or inference script and set
`TORCH_DVM_FUSION=True` when launching Python. The extension reads the variable on its first import.

Save this CUDA example as `example.py`.

```python
import torch
import torch_dvm

x = torch.tensor([-2.0, 0.0, 3.0], device="cuda")
y = (x * 2 + 1).relu()
print(y.cpu().tolist())  # [0.0, 1.0, 7.0]
print(torch_dvm.stats()["graph_sizes"])
```

Run the example with fusion enabled.

```bash
TORCH_DVM_FUSION=True python example.py
```

The call to `y.cpu()` triggers the fused computation. The histogram `{3: 1}` means the multiply, add, and ReLU
formed one three-operator graph. To run ReLU with its native PyTorch implementation, set `disable_ops=relu` in
the same variable. The histogram then shows `{2: 1}` for the fused multiply and add.

```bash
TORCH_DVM_FUSION="True disable_ops=relu" python example.py
```

## Architecture

| Layer | Location | Responsibility |
|---|---|---|
| L1 | `include/`, `src/` | Pure C++: `dvm::Kernel`, code generation, and kernel launch. **No torch dependency.** |
| L2 | `torch/csrc/fusion/` | Device-independent fusion core: `SideTable`, `GraphKernel`, `GraphManager`, `OpEmitter`, `TrimPolicy` |
| L3 | `torch/csrc/dispatch/` | ATen CUDA and AutocastCUDA overrides, native cast optimizations, original kernel capture, and coverage guards |

## Correctness Mechanisms

| Mechanism | Failure mode addressed |
|---|---|
| Flush before native dispatch, including operators outside the fusion registry | Uncovered operators consume uncomputed Pending tensors and silently produce incorrect results |
| Check storage offset, shape, dtype and strides before reusing a graph input | Views of the same storage can read different elements |
| `need_flush_for_writable` checks every operand, including read-only operands | `b` is still Pending in `a.add_(b)` |
| Mandatory flush before host-read operators | `.item()` / `.cpu()` reads zeros from uncomputed storage |
| Flush before Python Event / Stream synchronization APIs | Synchronization points precede Pending work that has not yet been submitted |
| Disable fusion during capture | CUDA Graph replay repeats deferred work |
| Dead-store elimination using weak anchors and storage reference counts | Only live values need to be materialized |
| Discard graphs with no stores | DVM cannot generate code for an empty graph |

## Operator Coverage

The following operators can join a fusion graph.

`add` `sub` `mul` `div` `maximum` `minimum` `pow(Tensor,Scalar)` `neg` `relu`
`sqrt` `rsqrt` `abs` `exp` `log` `reciprocal` `sigmoid` `tanh` `clamp` `round` `floor`
`ceil` `trunc` `sum` `mean` `native_dropout_backward` `tanh_backward` `eq` `masked_fill` `masked_fill_` `add_`.

Guards flush pending work before calling the original ATen kernel. Frequent operations
use their ATen signatures directly to avoid boxing arguments.

Call `torch_dvm.flush()` before passing a pending tensor's data pointer to an external CUDA kernel.

## Performance

We compared native eager training with `torch_dvm` on the same NVIDIA A100 PCIe 40 GB GPU
using PyTorch `2.16.0+cu132`. The PyTorch Hugging Face suite (`benchmarks/dynamo/huggingface.py`)
used its default batch sizes with `--training --performance --amp --disable-cudagraphs`.
All nine models passed its accuracy check.

| Model | Batch size | Native eager (ms/step) | `torch_dvm` (ms/step) | End-to-end speedup |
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

In each round, we take the median of 30 step times for each mode.
Speedup is calculated by dividing the native eager median by the `torch_dvm` median, using unrounded values.
The table shows the median speedup across three rounds and the step times from the corresponding round.

## Debugging

Use `torch_dvm.Explorer()` to inspect the graphs formed during a model step or an
operator chain. On entry, it resets the process-wide fusion counters and enables
fusion. On exit, it submits any pending graph and saves the statistics in `ex.report`.

```python
import torch
import torch_dvm

x = torch.ones(4, 8, device="cuda")
with torch_dvm.Explorer() as ex:
    y = (x * 2).sum(dim=1)

print(ex.report["graph_sizes"])  # {2: 1}
print(ex.report["by_reason"])    # {'Manual': 1}
```

Run the example again with `torch_dvm.Explorer(disable_ops="sum")` to see what
changes when `sum` runs natively.

- `graph_sizes` changes from `{2: 1}` to `{1: 1}`. By default, the multiplication
  and sum form one two-operator graph. With `sum` excluded, the graph contains only the multiplication.
- `by_reason` gains one `NonFusibleOp` entry for the flush requested before the
  native `sum`. In both runs, `Manual` counts the flush requested on exit from the `with` block.

The `emit` and `flush` counts in `ex.report["summary"]` give the total number of
operators and graphs submitted, respectively. If you enable fusion manually with
`torch_dvm.enable()`, you can call `torch_dvm.flush()` to submit the current graph
and `torch_dvm.disable()` to restore native dispatch when finished.

## Tests

Run the eager fusion tests from the repository root.

```bash
python -m pytest torch/tests -q
```
