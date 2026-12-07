# 如何在TorchNPU中使用DVM

TorchNPU 已集成 DVM。在昇腾 NPU 上，可以用 Inductor 编译模型、在 Eager 执行时捕获连续算子，也可以直接用 DVM Python 接口编写融合算子。

安装时请先匹配 CANN、PyTorch 和 `torch-npu`。下表列出正式版的配套关系。

| TorchNPU 产品版本 | CANN | 配套 PyTorch |
| --- | --- | --- |
| 26.2.0 | 9.2.0 | 2.7.1、2.9.0、2.10.0、2.11.0、2.12.0、2.13.0、2.14.0 |
| 26.1.1 | 9.1.X | 2.7.1、2.9.0、2.10.0、2.11.0、2.12.0 |
| 26.1.0 | 9.1.0 | 2.7.1、2.9.0、2.10.0、2.11.0、2.12.0 |

例如，TorchNPU 26.2.0 配套 PyTorch 2.13.0 时，安装包为 `torch-npu==2.13.0`，源码标签为 `v26.2.0-pytorch2.13.0`。其他组合的安装包可能带有 `.postN` 后缀。各版本的包名和安装步骤见 [TorchNPU 版本配套表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.md)和[安装指南](https://github.com/Ascend/pytorch/blob/master/README.zh.md)。

## 1. 使用场景与配置

| DVM融合加速特性 | 支持场景 | 使用方法 |
| --- | --- | --- |
| Inductor图融合 | 编译模型或函数，按子图融合算子 | 在 `torch.compile` 的 `options` 中选择 DVM，或设置进程默认后端 `TORCHINDUCTOR_NPU_BACKEND=dvm`（见 2.1 节） |
| Eager无图融合 | 按 Eager 实际执行顺序融合连续算子 | 设置 `TORCH_NPU_LAZY_FUSION=True` |
| 自定义融合 | 指定单个 Kernel 的输入、计算和输出 | 用 `torch_npu._inductor.dvm.kernel` 装饰手写的构图函数 |

### 1.1 配置汇总

以下 Python 配置的默认值以 TorchNPU `master` 为准。使用发行包时，可以在 Python 中通过 `from torch_npu._inductor import dvm` 查看安装版本的 `dvm.config`。[TorchNPU DVM 配置源码](https://github.com/Ascend/pytorch/blob/master/torch_npu/_inductor/dvm/config.py)

| 类型 | 配置项 | 默认值（Python）或示例值（环境变量） | 说明 |
| --- | --- | --- | --- |
| 环境变量 | `TORCHINDUCTOR_NPU_BACKEND` | `dvm` | 指定 NPU Inductor 的进程默认后端，在启动 Python 前设置 |
| 环境变量 | `TORCH_COMPILE_DEBUG` | `1` | 生成`torch_compile_debug`目录和`output_code.py` |
| 环境变量 | `TORCHINDUCTOR_CACHE_DIR` | `/tmp/torchinductor_dvm` | 指定 Inductor 缓存目录。排查代码生成时可使用新的空目录 |
| 环境变量 | `INDUCTOR_ASCEND_CHECK_ACCURACY` | `1` | 在支持在线精度比对的版本中，用同一组输入对比 Inductor 生成的 DVM Kernel 和对应 FX 子图的输出 |
| 环境变量 | `INDUCTOR_DVM_ENABLE_MATMUL_FUSION` | `1` | 开启 MatMul 与后续逐元素计算的模板融合，适用条件见 2.5 节 |
| 环境变量 | `TORCH_NPU_LAZY_FUSION` | `True` | 开启Eager无图融合，需在导入`torch`或`torch_npu`前设置 |
| `dvm.config` | `debug_mode` | `False` | 是否在DVM Kernel执行后进行同步和异常调试检查 |
| `dvm.config` | `dump_fx_test` | `False` | 设为 `True` 时将融合子图的独立 FX 回归用例写入 `./dvm_fx_regression_cases/` |
| `dvm.config` | `vf_fusion` | `2` | Ascend 950（C310）向量函数（VF）融合。设为 `0` 关闭，`1` 对动态 Shape 使用保守规则，`2` 按形状相同的假设扩大候选范围。26.2.0 的 PyTorch 2.13.0 发行包默认为 `0` |
| `dvm.config` | `view_fusion_level` | `1` | 控制 2 或 4 字节元素的非连续输入是否使用 `view_load`。`0` 关闭，`1` 要求末维步长为 1 且末维长度不为 1，`2` 允许普通 Vector Kernel 使用其他步长。Mix 关闭此优化，Spec、Split 和含 Concat 的 Kernel 最高使用级别 `1` |
| `dvm.config` | `disable_post_reduce_fusion` | `False` | 是否禁止Reduce节点与后续节点继续融合 |
| `dvm.config` | `enable_matmul_fusion` | `False` | 是否开启MatMul template融合，由`INDUCTOR_DVM_ENABLE_MATMUL_FUSION`在导入时初始化 |
| `dvm.config` | `bf16_vector_keep_promoted` | `False` | 在非 A5 设备上，设为 `True` 会把经 FP32 提升的 BF16 向量运算结果转回 BF16 |

MatMul 融合和在线精度比对的环境变量应在启动 Python 前设置。Python 侧的融合策略在首次编译前设置。手写 `@dvm.kernel` 时，`vf_fusion` 在装饰器构建 Kernel 时读取，`debug_mode` 在执行时读取。Eager 无图融合使用第 4 节的独立开关。

## 2. Inductor图融合

### 2.1 开启DVM后端

TorchNPU 26.2.0 配套 PyTorch 2.13.0 的发行包及当前 `master` 支持按模型选择 DVM。给 `torch.compile(..., backend="inductor")` 传入 `options={"npu_backend": "dvm"}` 即可，见下一节的完整示例。显式指定的选项优先于进程默认后端。

要让脚本中使用默认配置的 Inductor 编译都选择 DVM，可在启动 Python 前设置环境变量。此写法也适用于仅支持环境变量选择后端的旧版 TorchNPU。

```bash
export TORCHINDUCTOR_NPU_BACKEND=dvm

# 需要查看生成代码时，开启调试并使用新的缓存目录
export TORCH_COMPILE_DEBUG=1
export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
```

### 2.2 静态Shape最小示例

```python
import torch
import torch_npu


class DvmDemo(torch.nn.Module):
    def forward(self, x, y):
        value = x * y
        value = value + x
        return torch.relu(value)


x = torch.randn((128, 128), device="npu", dtype=torch.float32)
y = torch.randn((128, 128), device="npu", dtype=torch.float32)

model = DvmDemo()
compiled_model = torch.compile(
    model, backend="inductor", dynamic=False, options={"npu_backend": "dvm"}
)
out = compiled_model(x, y)
torch.testing.assert_close(out, model(x, y))
print(out.shape, out.device, out.dtype)
```

若已通过环境变量选择 DVM，以上调用可简写为 `torch.compile(model, backend="inductor", dynamic=False)`。

### 2.3 动态Shape与SymInt示例

沿用 2.1 节的 `TORCHINDUCTOR_NPU_BACKEND=dvm`。下面的模型将输入第 0 维标记为动态维度，并用行数 `rows = x.shape[0]` 计算输出，便于观察符号整数（`SymInt`）如何传入 Kernel。

```python
import torch
import torch_npu


class DynamicDvmDemo(torch.nn.Module):
    def forward(self, x, y):
        rows = x.shape[0]  # 动态Shape下为torch.SymInt
        return torch.relu(x + y) / rows


def make_inputs(rows):
    x = torch.randn((rows, 128), device="npu", dtype=torch.float32)
    y = torch.randn((rows, 128), device="npu", dtype=torch.float32)
    torch._dynamo.mark_dynamic(x, 0)
    torch._dynamo.mark_dynamic(y, 0)
    return x, y


model = DynamicDvmDemo().npu()
compiled_model = torch.compile(model, backend="inductor", dynamic=True)

for rows in (32, 48):
    x, y = make_inputs(rows)
    out = compiled_model(x, y)
    expected = model(x, y)
    torch.npu.synchronize()
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)
    print(rows, out.shape)
```

同一个`compiled_model`连续执行`32×128`和`48×128`输入，可以验证动态维度变化时无需为固定Shape重写模型。不同版本生成的变量名可能不同，但`output_code.py`中的DVM主体应呈现如下结构：

```python
@dvm.kernel(ktype='vector', dyn_shape=True)
def dvm_fused_add_div_relu_0_build(k):
    arg0_1 = k.load([-1, -1], dvm.float32)
    arg1_1 = k.load([-1, -1], dvm.float32)
    arg2_1 = k.scalar(dvm.int64)
    add = k.add(arg0_1, arg1_1)
    relu = k.maximum(add, 0)
    div = k.div(relu, arg2_1)
    k.store(div, dvm.float32)
```

这里的`dyn_shape=True`表示该Kernel按动态Shape构建，`k.load`中的`-1`表示运行时维度，`k.scalar(dvm.int64)`对应参与计算的`rows: SymInt`。Wrapper调用`.run(...)`时也会把实际动态维度传给DVM Kernel。

### 2.4 确认DVM代码生成

开启`TORCH_COMPILE_DEBUG=1`后，可以查找生成文件：

```bash
find torch_compile_debug -name output_code.py -print
```

静态Shape示例融合成功时，`output_code.py`会导入DVM并生成`@dvm.kernel`。以下为典型结构，具体函数名会随计算图变化：

```python
from torch_npu._inductor import dvm


@dvm.kernel(ktype='vector', dyn_shape=False)
def dvm_fused_add_mul_relu_0_build(k):
    arg0_1 = k.load([128, 128], dvm.float32)
    arg1_1 = k.load([128, 128], dvm.float32)
    mul = k.mul(arg0_1, arg1_1)
    add = k.add(mul, arg0_1)
    relu = k.maximum(add, 0)
    k.store(relu, dvm.float32)


dvm_fused_add_mul_relu_0 = dvm_fused_add_mul_relu_0_build
```

判断是否进入DVM路径时，重点检查：

- 是否存在`from torch_npu._inductor import dvm`；
- 是否存在`@dvm.kernel(...)`；
- Kernel构建函数中是否出现`k.load`、`k.scalar`、`k.add`、`k.mul`、`k.sum`、`k.matmul`、`k.store`等DVM接口；
- Wrapper调用处是否出现对应DVM Kernel的`.run(...)`。

同一份 `output_code.py` 可以同时包含多种执行路径。在当前 TorchNPU `master` 上，`@dvm.kernel` 和对应的 `.run(...)` 表示该子图交给 DVM。看到 `async_compile.import_fx(...)` 时，该子图会执行重建的 FX Graph。使用 Triton 模板的节点也可能单独生成 Kernel。

### 2.5 MatMul 与逐元素算子融合

TorchNPU 26.2.0 配套 PyTorch 2.13.0 的发行包及当前 `master` 可将 `mm`、`bmm`、`addmm` 或 `baddbmm` 与后续逐元素计算生成为 DVM Mix Kernel。模板默认关闭。在启动 Python 前开启模板，再用 FP16 或 BF16 输入运行示例。

```bash
export TORCHINDUCTOR_NPU_BACKEND=dvm
export INDUCTOR_DVM_ENABLE_MATMUL_FUSION=1
export TORCH_COMPILE_DEBUG=1
```

```python
import torch
import torch_npu


class MatmulEpilogue(torch.nn.Module):
    def forward(self, a, b, residual):
        return (torch.mm(a, b) + residual) * 0.5


a = torch.randn(128, 256, device="npu", dtype=torch.float16) * 0.1
b = torch.randn(256, 128, device="npu", dtype=torch.float16) * 0.1
residual = torch.randn(128, 128, device="npu", dtype=torch.float16)
model = MatmulEpilogue()
compiled_model = torch.compile(model, backend="inductor", dynamic=False)
out = compiled_model(a, b, residual)
torch.testing.assert_close(out, model(a, b, residual), rtol=1e-3, atol=1e-3)
```

融合成功时，`output_code.py`通常会出现`ktype='mix'`和`k.matmul`：

```python
@dvm.kernel(ktype='mix', dyn_shape=False)
def dvm_fused_add_mm_mul_0_build(k):
    a = k.load([128, 256], dvm.float16)
    b = k.load([256, 128], dvm.float16)
    residual = k.load([128, 128], dvm.float16)
    mm = k.matmul(a, b, False, False)
    add = k.add(mm, residual)
    out = k.mul(add, 0.5)
    k.store(out, dvm.float16)
```

最终能否融合取决于 dtype、Shape、布局和后续算子。对需要按矩阵大小控制融合的模型，当前 `master` 还支持设置 `dvm.config.matmul_fusion_rule`。回调按 `(n, m, k)` 接收 `(m, k) @ (k, n)` 的维度，返回 `False` 可排除该形状。

## 3. DVM自定义算子

`dvm.kernel`允许用户直接使用DVM Python接口表达一个Kernel，不需要经过`torch.compile`。`TORCHINDUCTOR_NPU_BACKEND`只负责选择Inductor后端，单独调用自定义DVM Kernel时不要求设置该变量。

### 3.1 动态Shape示例

```python
import torch
import torch_npu
from torch_npu._inductor import dvm


@dvm.kernel(ktype="vector", dyn_shape=True)
def fused_add_sum(k: dvm.Kernel):
    x = k.load([-1, -1, -1], dvm.float32)
    y = k.load([-1, -1, -1], dvm.float32)
    scalar = k.scalar(dvm.float32)
    add = k.add(x, y)
    add_scalar = k.add(add, scalar)
    result = k.sum(add_scalar, [0, 1], True)
    k.store(result)


out_buffer = torch.empty((1, 1, 256), device="npu", dtype=torch.float32)
for rows in (32, 48):
    x = torch.randn((rows, 8, 256), device="npu", dtype=torch.float32) * 0.1
    y = torch.randn((rows, 1, 256), device="npu", dtype=torch.float32) * 0.1
    expected = (x + y + 1.22).sum(dim=(0, 1), keepdim=True)

    out = fused_add_sum(x, y, 1.22)  # 按 store 声明创建输出
    fused_add_sum.run(x, y, 1.22, out_buffer)  # 写入已有输出
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(out_buffer, expected)
```

示例中的`-1`表示该维度在运行时从输入Tensor获取；同时需要将`dyn_shape`设置为`True`。静态Shape Kernel可以使用具体维度并设置`dyn_shape=False`。

### 3.2 接口约定

- Builder中的`k.load`和`k.scalar`声明顺序必须与运行时输入参数顺序一致；
- `k.store`声明输出，其顺序与自动创建的返回值或`.run(...)`末尾传入的输出Tensor顺序一致；
- `ktype="vector"`适用于Elementwise和Reduce组合，`ktype="mix"`适用于MatMul后接Vector计算，`ktype="split"`适用于需要DVM自动切分的复杂计算；
- 常用数据类型包括`dvm.float16`、`dvm.bfloat16`、`dvm.float32`、`dvm.int32`、`dvm.int64`和`dvm.bool_`；
- Builder在装饰器执行时完成DVM构图和`setup()`，调用Kernel时才绑定实际Tensor并执行；
- `dvm.kernel`返回Python可调用的DVM Kernel，但不会自动注册`torch.library`算子Schema或Autograd实现；
- 上述示例只覆盖前向计算。用于训练时，需要根据PyTorch自定义算子机制补充并验证反向实现。

排查异步执行错误时，在运行待检查的 Kernel 前开启同步调试。

```python
from torch_npu._inductor import dvm

dvm.config.debug_mode = True
```

此开关对手写 Kernel 和 Inductor 生成的 `@dvm.kernel` 都生效。执行后会同步设备，同步失败时打印 Kernel 名称、输入摘要、`dump` 和 `das`，然后重新抛出异常。测量性能时使用默认值 `False`。

## 4. Eager无图融合

在 Eager 模式下，TorchNPU 按实际调用顺序把支持的算子追加到待执行的 DVM 图。遇到同步、回退算子等融合边界时，TorchNPU 下发当前图，继续执行模型的 Python 代码。

### 4.1 开启方式和最小示例

将本节示例保存为 `eager_dvm_demo.py`。TorchNPU 加载动态库时读取总开关，因此在启动 Python 前设置环境变量。

```bash
export TORCH_NPU_LAZY_FUSION=True
python eager_dvm_demo.py
```

Eager 无图融合依赖异步 TaskQueue，通常使用默认值 `TASK_QUEUE_ENABLE=1` 即可。设置 `TASK_QUEUE_ENABLE=0`、`ASCEND_LAUNCH_BLOCKING=1` 或 `ASCEND_RT_LAUNCH_BLOCKING=1` 都会关闭队列。与 `torch.npu.NPUGraph` 共同使用时保持默认值 `1`。

```python
import torch
import torch_npu


x = torch.randn((1024, 1024), device="npu", dtype=torch.float32)
y = torch.randn((1024, 1024), device="npu", dtype=torch.float32)

# abs、add、sqrt和mul在运行时被追加到同一个待执行DVM图中。
out = torch.sqrt(torch.abs(x) + torch.abs(y) + 1.0) * 0.5

# 同步会提交待执行的图，用同一组输入在 CPU 上核对结果。
torch.npu.synchronize()
expected = torch.sqrt(torch.abs(x.cpu()) + torch.abs(y.cpu()) + 1.0) * 0.5
torch.testing.assert_close(out.cpu(), expected)
```

`TORCH_NPU_LAZY_FUSION`和其中的算子级配置会被C++静态对象缓存。修改环境变量配置后应启动新的Python进程，不能依赖在同一进程中修改`os.environ`来切换；如果总开关已开启，可以使用下面的Python接口在进程内控制融合区域。

### 4.2 按代码区域控制无图融合

TorchNPU `master` 和 26.3.0-beta.1 的 PyTorch 2.10.0、2.13.0、2.14.0 标签提供 `torch_npu.npu.lazy_fusion`，也可通过 `torch.npu.lazy_fusion` 访问。26.2.0 正式版及上述预发行版的 PyTorch 2.11.0、2.12.0 标签使用 4.1 节的环境变量开关。运行本节和 4.6 节的区域控制示例时，仍需在启动 Python 前设置总开关 `TORCH_NPU_LAZY_FUSION=True`。[区域控制接口源码](https://github.com/Ascend/pytorch/blob/master/torch_npu/npu/lazy_fusion.py)

| 接口 | 作用 |
| --- | --- |
| `lazy_fusion.enabled(enabled=True)` | 在`with`代码块中临时开启融合；传入`False`时临时关闭 |
| `lazy_fusion.disabled()` | 在`with`代码块中临时关闭融合，等价于`enabled(False)` |
| `lazy_fusion.set_enable()` | 开启脚本侧融合开关，持续生效直到再次修改 |
| `lazy_fusion.set_disable()` | 关闭脚本侧融合开关，持续生效直到再次修改 |

例如，全局开启环境变量后，在脚本中按区域开启融合，并在其中临时排除一个算子：

```bash
export TORCH_NPU_LAZY_FUSION=True
python eager_dvm_region.py
```

```python
import torch
import torch_npu
from torch_npu.npu import lazy_fusion


lazy_fusion.set_disable()
x = torch.randn((1024, 1024), device="npu")

with lazy_fusion.enabled():
    value = torch.abs(x) + 1.0
    with lazy_fusion.disabled():
        value = torch.sqrt(value)
    out = value * 0.5 + 1.0

# 退出外层区域后，融合恢复为关闭状态，用同一输入计算 Eager 参考结果。
expected = torch.sqrt(torch.abs(x) + 1.0) * 0.5 + 1.0
torch.testing.assert_close(out, expected)
lazy_fusion.set_enable()
```

上下文支持嵌套，在正常退出或异常退出时恢复进入前的脚本侧状态；即使在上下文内部调用`set_enable()`或`set_disable()`，退出时也会恢复原状态。`enabled()`的参数必须是`bool`；两个`set_*`接口不接受参数，返回`None`，不会自动恢复状态。脚本侧开关默认开启，实际融合仍受总开关、TaskQueue以及算子支持范围等条件约束。

开关是进程级的，不是线程局部状态。开关状态发生变化时会Flush当前待融合图，形成融合边界，但不会等待设备执行完成。应在迭代或代码区域边界切换，切换时不要并发构建融合图。

### 4.3 哪些情况会结束当前融合

融合边界是Eager无图融合行为中最重要的部分：

- 不支持的算子、数据类型、设备、Format、Shape或Stride会结束当前DVM融合段，并回退到原生`op_api/aclnn`；
- `torch.npu.synchronize()`、NPU到CPU拷贝、`item()`等需要等待设备结果的操作会触发当前融合段执行；
- Stream切换、in-place、`out=`、Reduce以及需要保护View/alias语义的场景可能结束当前融合段；
- `matmul`、`mm`、`bmm`、`addmm`和部分BatchNorm入口会先结束旧融合段，再以自己作为新融合段的起点；MatMul结果仍可继续与后续Pointwise算子组成Mix Kernel；
- Python侧融合或dump开关的状态发生变化时，会Flush当前待融合图。

这里的“回退”是逐算子、自动完成的，不要求用户维护fallback名单。一个Eager程序可以交替执行多个DVM融合段和普通aclnn算子。

### 4.4 当前支持的算子

op-plugin在`op_plugin_functions.yaml`中用`dvm`标记可进入无图融合分发的ATen Schema。当前源码的接口范围如下，每个接口内部还会继续检查dtype、布局、Shape和可选参数，不满足条件时自动回退。

| 类别 | 当前接入的主要接口 |
| --- | --- |
| 类型转换 | `_npu_dtype_cast` |
| Unary | `abs`、`neg`、`sqrt`、`exp`/`exp_`、`reciprocal` |
| Binary | `add`的Scalar/Tensor与`add_`的Tensor重载，`sub`/`sub_`的Tensor重载，`mul`、`div`、`pow`、`floor_divide`的Scalar/Tensor及相应in-place重载，以及`floor_divide.out` |
| 比较与选择 | `eq`、`ne`、`gt`、`ge`、`lt`、`le`、`maximum`、`minimum`、`where`及`where.out` |
| 激活与反向 | `sigmoid`、`tanh`/`tanh_`、`relu`/`relu_`、`leaky_relu`/`leaky_relu_`、`silu`，以及`sigmoid_backward`、`tanh_backward`、`gelu_backward`、`silu_backward`；GELU前向当前接入`tanh`近似的`out=`路径 |
| Reduce | `sum`、`sum.dim_IntList` 和带维度及输出参数的 `sum.IntList_out` |
| MatMul | `matmul`、`mm`、`bmm`、`addmm` |
| BatchNorm | `native_batch_norm`、`native_batch_norm_backward`、`batch_norm_stats`、`batch_norm_gather_stats_with_counts`、`batch_norm_elemt`、`batch_norm_backward_elemt` |
| Foreach | `_foreach_sqrt`/`_foreach_sqrt_`、`_foreach_add_`、`_foreach_mul_`、`_foreach_div_`、`_foreach_addcmul_`、`_foreach_addcdiv_`的部分Scalar或ScalarList重载 |
| TorchNPU自定义算子 | `npu_swiglu`前向 |

各版本的精确范围可在 TorchNPU 所引用的 op-plugin 提交中查找带 `dvm` 标记的 Schema。[op-plugin 算子分发表](https://gitcode.com/Ascend/op-plugin/blob/5c4c980237d42f4069a309d01a37cc1f821d8bbf/op_plugin/config/op_plugin_functions.yaml)

### 4.5 确认是否发生融合

要查看 Eager 无图融合实际捕获的算子，在 `TORCH_NPU_LAZY_FUSION` 中追加以空格分隔的调试参数。

```bash
mkdir -p /tmp/dvm_lazy_dump
TORCH_NPU_LAZY_FUSION="True dump_as_text dump_dir=/tmp/dvm_lazy_dump synchronize" \
python eager_dvm_demo.py
```

其中`dump_as_text`、`dump_dir`和`synchronize`是当前源码的内部调试参数，不属于稳定用户接口。执行后会生成：

- `lazy_fusion_<pid>_graph.txt`：按PyTorch调用顺序记录输入、输出和`lazy_fusion_graph_<op...>`；
- `lazy_fusion_<pid>_kernel.txt`：记录DVM切分前后的VGraph以及DAS反汇编。

例如，4.1 节的示例在 Ascend950DT 上生成了 `lazy_fusion_graph_abs_abs_add_add_sqrt_mul`。打开 graph 文本可以看到两次 `abs` 的结果如何进入 `add`，再接标量加法、`sqrt` 和 `mul`。kernel 文本给出切分和下发指令，PyTorch Profiler 中还可以查看 `DvmFlush` 和 `Dvm::<op>` 范围。

排查精度或执行问题时，可以在两个独立进程中分别关闭和开启环境变量，使用相同输入比较输出。支持上述Python接口的版本，也可以在已开启总开关的同一进程中分别使用`disabled()`和`enabled()`运行并比较；应保证两次的输入和模型状态相同。环境变量配置本身在进程内有缓存，修改后仍需重启进程。

### 4.6 按代码区域dump融合算子调试信息

`torch_npu.npu.lazy_fusion`还提供融合算子调试信息dump的脚本侧开关，可只记录选定代码区域或迭代中融合算子的调试信息，包括算子调用关系、DVM融合图和DAS反汇编，输出为文本文件。使用前必须在导入`torch`或`torch_npu`前，在`TORCH_NPU_LAZY_FUSION`中开启`dump_as_text`；仅调用Python接口不能覆盖环境变量中的配置。

| 接口 | 作用 |
| --- | --- |
| `lazy_fusion.dump_enabled(enabled=True)` | 在`with`代码块中临时开启调试信息dump；传入`False`时临时关闭 |
| `lazy_fusion.dump_disabled()` | 在`with`代码块中临时关闭调试信息dump，等价于`dump_enabled(False)` |
| `lazy_fusion.set_dump_enable()` | 开启脚本侧dump开关，持续生效直到再次修改 |
| `lazy_fusion.set_dump_disable()` | 关闭脚本侧dump开关，持续生效直到再次修改 |

脚本侧dump开关默认开启，因此只配置环境变量时仍会记录全部融合算子的调试信息。如需只记录指定迭代，应先在模型运行前关闭脚本侧dump，再开启目标区域。例如，只记录第2次迭代（`step == 1`）：

```bash
export TORCH_NPU_LAZY_FUSION="True dump_as_text dump_dir=/tmp/dvm_lazy_dump"
python eager_dvm_selected_dump.py
```

```python
import torch
import torch_npu
from torch_npu.npu import lazy_fusion


lazy_fusion.set_dump_disable()
x = torch.ones((1024, 1024), device="npu")

for step in range(3):
    with lazy_fusion.dump_enabled(step == 1):
        x = torch.sqrt(x + 1.0) * 0.5

# 等待异步执行完成后，再读取dump文件。
torch.npu.synchronize()
print(x.shape)
```

示例在`/tmp/dvm_lazy_dump`下生成4.5节所述的graph和kernel文本；未设置`dump_dir`时，默认目录为当前工作目录下的`lazy_fusion_dump`。迭代选择由Python条件表达式完成，不需要向接口传入step编号。

dump上下文支持嵌套，并在正常或异常退出时恢复进入前的脚本侧dump状态，包括在上下文内部调用`set_dump_enable()`或`set_dump_disable()`的情况。`dump_enabled()`的参数必须是`bool`；两个`set_dump_*`接口不接受参数，返回`None`，不会自动恢复状态。dump开关独立于融合开关：关闭dump不会关闭融合，也不会使不符合融合条件的算子进入融合。

dump开关也是进程级的，状态变化时会Flush当前待融合图，但不会等待设备执行完成；已入队图保留各自创建时的dump状态。应在迭代或代码区域边界切换，切换时不要并发构建融合图。

### 4.7 内部调试开关

除`True`/`False`主开关外，当前源码还解析以下内部参数。它们适合定位问题，不建议作为业务长期配置：

| 参数示例 | 作用 |
| --- | --- |
| `disable_ops=where,sum` | 在默认启用集合中排除指定算子，适合二分定位 |
| `enable_ops_only=add,mul` | 只允许列表中的算子进入DVM |
| `level=O1` | 只启用较保守的Elementwise、Activation、Where、部分BatchNorm和Foreach集合 |
| `level=O2` | 默认级别；在O1基础上开启MatMul、Sum、`npu_swiglu`、较重的BatchNorm反向和非连续ViewLoad |
| `synchronize` | 每个DVM Launch后同步当前Stream，使异步设备错误更接近真实出错位置 |

## 5. TorchNPU对接设计和实现

### 5.1 编译和绑定关系

以下路径位于 TorchNPU 源码树中。

```text
Ascend/pytorch
├── third_party/dvm/dvm                         # DVM源码子模块
├── third_party/dvm/CMakeLists.txt              # 从子模块构建 libdvm.a
├── CMakeLists.txt                              # 将 libdvm.a 链接进 TorchNPU
├── third_party/op-plugin/op_plugin/config/
│   └── op_plugin_functions.yaml                # Eager无图融合的算子Schema接入表
├── third_party/op-plugin/op_plugin/ops/dvm/
│   ├── lazy_fusion_flags.*                     # TORCH_NPU_LAZY_FUSION解析
│   ├── lazy_fusion_ops.cpp                     # ATen算子检查、DVM构图和fallback
│   └── lazy_fusion_kernel.*                    # 图管理、Tensor关联、Flush、CodeGen和Launch
├── torch_npu/csrc/core/npu/NPUQueue.cpp        # 原生任务入队和队列清空前触发Flush
├── torch_npu/csrc/inductor/dvm/pybind_api.*    # PyTorch Tensor与DVM的PyBind适配
├── torch_npu/npu/lazy_fusion.py                # Eager 融合和 dump 的 Python 区域开关
├── torch_npu/utils/_dynamo.py                  # 解析 torch.compile 选项和默认后端
├── torch_npu/_inductor/__init__.py             # 加载选中的 NPU Inductor 后端
└── torch_npu/_inductor/dvm/
    ├── __init__.py                             # @dvm.kernel 和执行封装
    ├── config.py                               # DVM 配置和默认值
    ├── initialization.py                       # 安装 DVM lowering 和调度规则
    ├── mlir_fusion.py                          # Inductor调度与DVM codegen接入
    ├── graph_build.py                          # 重建的FX Graph转换为DVM kernel源码
    └── op_emitter.py                           # ATen算子到k.*接口的映射
```

从源码构建时，TorchNPU 使用所选版本锁定的 `third_party/dvm/dvm` 子模块提交。可在 TorchNPU 仓库执行 `git submodule status third_party/dvm/dvm third_party/op-plugin` 查看检出的 DVM 和 op-plugin 版本。`THDVM_init` 注册 `torch_npu._C.dvm`，供 Python 侧的 `dvm.kernel` 构建和运行 Kernel。

Eager无图融合不经过`torch_npu._C.dvm`的Python接口，而是由op-plugin分发到`lazy_fusion::<op>`，再由`LazyFusionKernel`直接调用同一个DVM C++库。`op_plugin_functions.yaml`中的`dvm`标记决定哪些ATen Schema具有该分支。

### 5.2 Inductor图融合和自定义算子流程

TorchNPU `master` 通过 `_load_dvm_backend()` 加载 DVM 自己的 lowering 和调度规则。图中的 `traced_graph` 是 DVM 和 MLIR 共用的跟踪机制。DVM 按 Inductor Scheduler 确定的融合边界重建 FX Graph，再把支持的运算生成 `k.*` 调用。生成的 Kernel 和手写 Kernel 共用 TorchNPU 的 PyBind 接口及 DVM runtime。

![DVM在TorchNPU中的对接流程](figures/pytorch_inductor_flow.svg)

### 5.3 Eager无图融合流程

Eager无图融合与前述路径共用DVM C++ runtime，但不经过Dynamo、FX、Inductor调度或Python PyBind Builder。

![DVM Eager无图融合流程](figures/pytorch_eager_flow.svg)

满足DVM约束的连续算子会加入当前待执行融合图，直到遇到融合边界再统一生成和下发Kernel；不支持的算子自动回退到原生ACLNN，并与前后的DVM融合段保持正确执行顺序。返回值仍是普通NPU Tensor，用户不需要改变模型代码。


## 6. 常见问题

### 6.1 设置了DVM后端但没有生成`@dvm.kernel`

1. 确认使用 `torch.compile(..., backend="inductor")`，并检查 `options` 或环境变量选中的 NPU 后端。
2. 在启动 Python 前设置 `TORCH_COMPILE_DEBUG=1`，查看本次运行生成的 `output_code.py`。
3. 使用新的`TORCHINDUCTOR_CACHE_DIR`排除旧缓存；
4. 检查当前子图的算子、数据类型和Shape是否被DVM支持；
5. 查看同一`output_code.py`中是否生成了fallback Kernel。

### 6.2 设置了`TORCH_NPU_LAZY_FUSION`但没有发生无图融合

1. 确认变量在导入`torch`和`torch_npu`前设置，并重新启动Python进程；
2. 确认设备属于当前DVM支持的A2、A3或A5系列；
3. 检查算子是否在4.4节所列的接入范围内；具体dtype、布局和Shape不满足实现要求时会自动回退；
4. 用`dump_as_text`确认进入了哪些DVM算子。未进入DVM的算子会正常回退，不一定产生报错；
5. 注意in-place、`out=`、Reduce、MatMul前边界、CPU读取和同步会缩短融合段，这是设计行为。

### 6.3 如何提交问题

建议同时提供以下信息：

- TorchNPU、PyTorch和CANN版本；
- NPU SoC型号；
- 与问题相关的 Inductor、DVM 和 TaskQueue 配置。
- 最小复现代码；
- `torch_compile_debug`中的FX Graph和`output_code.py`；
- Inductor或DVM自定义算子问题对应的`dump`和`das`输出；
- Eager无图融合问题对应的`lazy_fusion_<pid>_graph.txt`和`lazy_fusion_<pid>_kernel.txt`，以及关闭/开启`TORCH_NPU_LAZY_FUSION`的对比结果。
