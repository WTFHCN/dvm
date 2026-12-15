<!-- markdownlint-disable MD033 MD041 -->
<!-- The centered header, navigation anchors, and QR image use HTML for layout and sizing. -->

<div align="center">
  <h1>Device Virtual Machine (DVM)</h1>

[![WeChat community](https://img.shields.io/badge/WeChat-64A519?style=flat&logo=wechat&logoColor=07C160)](#akg-sig)
[![Documentation](https://img.shields.io/badge/Document-0088CC?style=flat&logo=readthedocs&logoColor=white)](#documentation)
[![Paper](https://img.shields.io/badge/Paper-red?style=flat&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2603.24239)

  <h3>Microsecond-Scale Compilation &nbsp;·&nbsp; Dynamic Tensor Execution</h3>

  <p><strong>English</strong> | <a href="README.zh.md">简体中文</a></p>

  <p>
    <a href="#quick-start">Quick Start</a>
    &emsp;·&emsp;
    <a href="#documentation">Documentation</a>
    &emsp;·&emsp;
    <a href="include/dvm.h">C++ API</a>
    &emsp;·&emsp;
    <a href="https://arxiv.org/abs/2603.24239">Technical Reports</a>
  </p>
</div>

---

<a id="项目介绍"></a>

## Introduction

DVM (Device Virtual Machine) is currently the industry's only framework for microsecond-scale real-time AI operator
compilation and execution. It compiles and executes handwritten or fused operators in deep neural networks at runtime
based on their concrete shapes. Through real-time compilation, DVM natively supports high-performance operator fusion
and execution in dynamic scenarios, including dynamic shapes and dynamic graphs. DVM also supports conventional
operator optimization scenarios, such as static-shape graph fusion and custom handwritten operators. DVM is currently
used by downstream AI frameworks including [MindSpore](https://gitcode.com/mindspore/mindspore) and
[TorchNPU](https://gitcode.com/Ascend/pytorch) for automatic operator fusion in graph and eager modes.
For most model workloads, this fusion can deliver significant end-to-end performance gains.

DVM supports Huawei Ascend NPU hardware, covering the c220 and c310 chip architectures.
It also supports NVIDIA GPUs with compute capability 7.0 or higher, such as the V100.

---

## Core Design

- **Compilation for runtime shapes:** Generate operators using the shapes available at execution time, enabling
  shape-specific optimization for dynamic workloads.
- **Tile-level bytecode:** The host compiler translates operator graphs into tile-level bytecode, which the device
  virtual machine interprets to execute the computation.
- **Fusion across execution modes:** Support operator fusion for static graphs, dynamic shapes, and eager execution,
  with vector and matrix computation.
- **Python and C++ interfaces:** Express custom operators and fused computations through Python or C++, and integrate
  DVM into the compilation and execution paths of downstream frameworks.

See the [operator development guide](docs/tutorial.md) for the architecture and execution flow.

---

<a id="installation"></a>
<a id="环境配置"></a>

## 🛠️ Installation

### Environment requirements

The following requirements and build steps apply to the Ascend backend:

| Component | Requirement |
| --- | --- |
| Operating system | Linux |
| Hardware | Huawei Ascend A2, A3, or A5 |
| Runtime | CANN 8.5 or later |
| C++ compiler | C++17 support; tested with GCC 7.3.0 and Clang 18.1 |
| Python | Python 3.7 or later. See the [wheel build requirements](packages/dvm_py/pyproject.toml) and [development dependencies](requirements.txt). |

<a id="编译执行"></a>

### Build from source

In an activated Python environment, clone the repository and install its Python dependencies:

```bash
git clone https://github.com/mindspore-ai/dvm.git
cd dvm
python -m pip install -r requirements.txt 'setuptools>=64' wheel 'pybind11>=2.10'
```

Replace the CANN path below with your installation path, then configure and build DVM from the repository root:

```bash
source /path/to/ascend-toolkit/set_env.sh
bash build.sh -b npu -j8
python -m pip install dist/dvm_py-*.whl
python -c "import dvm; print(dvm.__file__)"
```

The default Ascend build writes the `dvm_py` wheel to `dist/`. The wheel includes `libdvm.so`, the Python extension and the public headers.

To compile the host code with Clang, run the following command.

```bash
CXX=clang++ make -j8
```

See the [Contribution Guide](CONTRIBUTING.md) for backend setup and testing.

---

<a id="quick-start"></a>

## 🚀 Quick Start

### Run a Python example

After building DVM, run the [addition example](examples/01_add.py) from the repository root.
Set `DEVICE_ID` to an available device:

```bash
DEVICE_ID=0 python examples/01_add.py
```

### Use the DVM API

The same example defines an addition kernel with `@dvm.kernel` and executes it on NumPy inputs:

```python
import numpy as np
import dvm


@dvm.kernel
def my_add(k, x, y):
    a = k.load(x, dvm.float32)
    b = k.load(y, dvm.float32)
    c = k.add(a, b)
    d = k.store(c)
    return d


x = np.full([32, 32], 0.1, np.float32)
y = np.full([32, 32], 0.3, np.float32)
z = my_add(x, y)
print(z)
```

More examples cover [batch normalization](examples/02_batchnorm.py), [attention](examples/03_attention.py),
and [matrix multiplication with post-fusion](examples/04_matmul_post_fusion.py).

On Ascend950 (C310), a static Mix kernel can fuse a dense FP16 3×3 convolution, channel bias, residual add and ReLU.
The default layout is contiguous NHWC with HWCN weights. Set `nchw=True` for contiguous NCHW input and OIHW weights.
Fixpipe writes FP16 tiles to UB in the requested layout. The Vector epilogue can add a channel bias with
`k.add(conv, bias)` using a `[C]` load for NHWC or a `[1,C,1,1]` load for NCHW. Residuals match the full output shape.

Stride, dilation and groups must be one, with symmetric padding of zero or one. The Ascend build uses Conv2DV2 from
the installed CANN package. Mix supports CANN 9.2 M-mode keys 256, 448 and 466 and the NCHW small-kernel variants
of 256 and 448. Each Cube core can process multiple tiles across spatial positions, channels and batches.
[Runnable Conv2D example](examples/05_conv2d_post_fusion.py)

For C++ applications, include the DVM headers and link `libdvm.a` as shown in the [C++ example](examples/cc/README.md).

### Use DVM fusion in PyTorch

DVM integrates with PyTorch through the standalone `torch_dvm` wheel or through TorchNPU.

- The standalone wheel currently supports only NVIDIA GPUs and automatically fuses supported CUDA operators in eager mode.
  Install a wheel that matches your PyTorch and CUDA versions, add `import torch_dvm` at the start of your training or
  inference script, and set `TORCH_DVM_FUSION=True` when launching it. [Installation and usage examples](torch/README.md)
- On Ascend NPUs, TorchNPU supports DVM fusion in both graph and eager modes. [TorchNPU integration guide](docs/pytorch.md)

---

<a id="documentation"></a>

## 📖 Documentation

- [Operator Development Guide](docs/tutorial.md) — Architecture, C++ API usage, and execution modes (Chinese)
- [TorchNPU Integration](docs/pytorch.md) — Graph-mode fusion, eager fusion, and custom operators (Chinese)
- [Development Notes](docs/development.md) — Operator restrictions and simulator debugging (Chinese)
- [Development Skills](.agents/skills/) — Design and development, debugging, and codebase quality (Chinese)
- [Knowledge Base](.agents/knowledge/README.md) — APIs, fusion rules, optimization methods, and debug output (Chinese)
- [Examples](examples) — Python kernels and C++ integration
- [C++ API](include/dvm.h) · [Python API](python/dvm/_dvm_py.pyi) — Interface definitions
- [Contributing](CONTRIBUTING.md) — Development setup, testing, pull requests, reviews, and [technical governance](CONTRIBUTING.md#technical-governance)
- [Release Notes](RELEASE.md) — Version history

---

## Releases

DVM schedules one stable release per quarter. Maintainers create each `rX.Y` release branch from a selected
`master` commit and backport important fixes to that branch as needed. [Release branches](https://github.com/mindspore-ai/dvm/branches)

Maintainers approve a release once the candidate commit has passed the required CI checks and regression tests for
the affected backends, and all release-blocking defects have been resolved.

Maintainers record the released commit and main changes in the [release notes](RELEASE.md). For each prebuilt wheel
they publish, they list its download link and tested configurations. For the PyTorch versions `torch_dvm` targets,
see the [PyTorch maintenance commitment](CONTRIBUTING.md#pytorch-maintenance-commitment).

---

<a id="contributing"></a>
<a id="贡献"></a>

## 🤝 Join Us

Issues and pull requests are welcome, including bug reports, documentation, tests, new operators, and compilation
or execution optimizations. Start with the [Contribution Guide](CONTRIBUTING.md) for development setup, validation,
and the review workflow. Discuss substantial features in an [issue](https://github.com/mindspore-ai/dvm/issues/new/choose)
before implementation.

<a id="akg-sig"></a>
<a id="special-interest-groupsig"></a>

### AKG SIG

If you are interested in DVM's technical direction, scan the QR code below to join the AKG SIG group and discuss
usage and development with the community.

<img src="docs/figures/AKG_QRCode.png" alt="AKG SIG community QR code" width="220" />

---

<a id="technical-reports"></a>

## 📄 Technical Reports

- DVM: A Bytecode Virtual Machine Approach for Dynamic Tensor Computation [[paper](https://arxiv.org/abs/2603.24239)]

---

<a id="许可证"></a>

## ⚖️ License

[Apache 2.0 License](LICENSE)
