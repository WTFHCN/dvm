# FMA、Axpy 与高精度除法接口

本文介绍融合乘加和显式高精度除法的接口、数值语义及使用限制。Kernel 创建、输入输出绑定和执行流程见 [DVM 应用开发指南](../../../docs/tutorial.md)。

## 1. 接口概览

| 运算 | C++ 接口 | Python 构图接口 | 数学表达式 |
| --- | --- | --- | --- |
| 融合乘加 | `k.Fma(a, b, c)` | `k.fma(a, b, c)` | `a * b + c` |
| 融合乘减 | `k.Fms(a, b, c)` | `k.fms(a, b, c)` | `c - a * b` |
| 标量乘加兼容入口 | `k.Axpy(self, other, alpha)` | `k.axpy(self, other, alpha)` | `self + alpha * other` |
| 高精度除法 | `k.Binary<dvm::kHpDiv>(x, y)` | `k.hpdiv(x, y)` | `x / y` |

以下 C++ 示例中，`k` 为 `dvm::Kernel`，张量参数为已经构图的 `dvm::NDObject *`。Python 示例中的 `k` 为 DVM 构图对象。

## 2. FMA 与 FMS

### 2.1 参数与计算语义

FMA/FMS 对乘法和加法执行一次 FP32 舍入，采用 round-to-nearest、ties-to-even。

| 参数 | 支持类型 | 说明 |
| --- | --- | --- |
| `a` | FP32 张量 | 第一个乘数，必须是张量 |
| `b` | FP32 张量或标量 | 第二个乘数 |
| `c` | FP32 张量或标量 | 加数；FMS 计算 `c - a * b` |

标量支持 C++ 的 `float`、`double`、`int32_t`，计算前转换为 FP32。Python 的数值标量由绑定转换为 FP32。标量是构图时确定的立即数，不支持 `ScalarRef`。

形状和类型约束：

- 三个参数都是张量时，要求同形且均为 FP32。
- `b` 或 `c` 为标量时，剩余两个张量按 Binary 的规则广播。
- `b`、`c` 不能同时为标量；FP16/BF16 张量需要由调用方显式转换为 FP32。
- FMA/FMS 当前用于 A5 执行路径。调用方负责满足架构、数据类型和形状约束，构图热路径不额外校验这些前提。

### 2.2 构图示例

```cpp
auto tensor_fma = k.Fma(a, b, c);       // a * b + c
auto scaled_add = k.Fma(a, 0.5f, c);    // a * 0.5 + c
auto scalar_bias = k.Fma(a, b, 1.0f);   // a * b + 1
auto tensor_fms = k.Fms(a, b, c);       // c - a * b
```

```python
tensor_fma = k.fma(a, b, c)
scaled_add = k.fma(a, 0.5, c)
scalar_bias = k.fma(a, b, 1.0)
tensor_fms = k.fms(a, b, c)
```

需要单次舍入语义时使用 FMA/FMS。将原本独立的乘法、加法合并为 FMA 会改变舍入行为，自动融合应由相应优化策略决定。

## 3. Axpy 兼容入口与指令选择

Axpy 的参数顺序为 `(self, other, alpha)`。两个张量要求为 FP32，支持 Binary 广播；C++ 的 `alpha` 使用 `float`。不支持的张量类型返回 `nullptr`，Python 对应返回 `None`。

```cpp
auto y = k.Axpy(c, a, 0.5f);  // c + 0.5 * a
auto z = k.Fma(a, 0.5f, c);   // A5 上与上式相同
```

A5 上，Axpy 兼容入口和自动 Axpy 融合 pass 都使用 FMA 算子表示。其他架构上的 Axpy 保留普通乘法、加法的历史回退行为。

普通 VM 和 VF 融合在发射阶段按参数形式选择指令：

| 形式 | VM 字节码 | 向量 intrinsic |
| --- | --- | --- |
| 标量乘数：`Fma(a, alpha, c)` | `V_AXPY` | `vaxpy` |
| 三张量：`Fma(a, b, c)` | `V_FMA` | `vmadd` |
| 标量加数：`Fma(a, b, scalar_c)` | `V_FMA` | 广播加数后使用 `vmadd` |

FMS 遵循相同选择规则：标量乘数形式使用 `-alpha`，其他形式由乘积取负标志区分。反汇编分别使用 `DumpAxpy`、`DumpFma`；后者同时输出 FMS 的负号。

## 4. 显式高精度除法

### 4.1 支持范围

`kHpDiv` 的张量与标量参数组合、广播方式与 `kDiv` 对应：

```cpp
auto tensor_div = k.Binary<dvm::kHpDiv>(x, y);
auto scalar_div = k.Binary<dvm::kHpDiv>(x, 3.0f);
auto reverse_div = k.Binary<dvm::kHpDiv>(1.0f, y);
```

```python
tensor_div = k.hpdiv(x, y)
scalar_div = k.hpdiv(x, 3.0)
reverse_div = k.hpdiv(1.0, y)
```

A5 的 VM 和 VF 路径使用与 CANN RealDiv 对齐的 FP32 补偿算法 `PRECISION_0ULP_FTZ_TRUE`，遵循该算法的 FTZ 语义。FP16/BF16 参数先提升到 FP32 计算，结果再转换回原类型。其他架构回退到普通除法。

### 4.2 接口选择

| 计算需求 | 接口 | 说明 |
| --- | --- | --- |
| 默认除法 | `Binary<kDiv>` / `k.div` | 按架构和操作数类型选择除法实现 |
| 显式高精度商值 | `Binary<kHpDiv>` / `k.hpdiv` | Tensor 除数及左标量使用补偿除法 |

A5 的 `kDiv` 和 `kHpDiv` 对右侧整数标量统一选择高精度除法，对右侧浮点标量统一使用乘倒数。

对齐框架算子时，应确认参考算子的参数类型和计算方式。ACLNN 的张量除法与浮点标量 Divs 存在差异，后者可以使用 host FP32 倒数再相乘；使用 `hpdiv` 不代表与所有除法入口逐位一致。

## 5. 源码索引

| 内容 | 位置 |
| --- | --- |
| C++ 声明、类型分派与显式实例化 | [include/dvm.h](../../../include/dvm.h)、[src/dvm.cc](../../../src/dvm.cc) |
| Python 绑定与类型声明 | [include/dvm_py.h](../../../include/dvm_py.h)、[python/dvm/_dvm_py.pyi](../../../python/dvm/_dvm_py.pyi) |
| 算子表示与 VM 指令发射 | [src/ops.cc](../../../src/ops.cc) |
| VF 融合代码生成 | [src/vf_fusion.cc](../../../src/vf_fusion.cc) |
| 设备端执行 | [src/vm_aiv_c310.cce](../../../src/vm_aiv_c310.cce) |
