# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Scalar conversion, FMA rounding and mutation in scaled add/sub."""

import pytest
import torch

import torch_dvm
from conftest import CUDA, assert_signed_close, check_fusion, fused, run_eager_and_fused
from tests.mark_utils import arg_mark

pytestmark = CUDA


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("op,dtype,alpha,left,right", [
    ("add", torch.float32, .1, (13, 1), (1, 17)), ("sub", torch.float16, -2, (), (3, 17)),
    ("add_", torch.bfloat16, .1, (8, 17), (17,)), ("sub_", torch.float32, .125, (3, 17), ()),
    ("add", torch.float16, 0, (), ()),
])
def test_tensor_alpha_broadcast_and_alias(op, dtype, alpha, left, right):
    target = torch.randn(left, device="cuda", dtype=dtype)
    rhs = torch.randn(right, device="cuda", dtype=dtype)
    original = target.clone()
    alias = target.detach()
    version = target._version
    expected = getattr(original.clone(), op)(rhs * 2, alpha=alpha)
    with fused():
        pending = rhs * 2
        actual = getattr(target, op)(pending, alpha=alpha)
    assert torch_dvm.stats()["graph_sizes"] == ({1: 1} if op == "sub_" else {2: 1})
    torch.testing.assert_close((actual, pending), (expected, rhs * 2), rtol=0, atol=0)
    if op.endswith("_"):
        assert actual is target and alias._version == version + 1
        torch.testing.assert_close(alias, expected, rtol=0, atol=0)
    else:
        torch.testing.assert_close(target, original, rtol=0, atol=0)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("op,rhs", [
    ("add", "tensor"), ("sub_", "tensor"), ("add_", "python_scalar"), ("sub", "python_scalar"),
    ("add", "aten_scalar"), ("sub", "aten_scalar"), ("add_", "aten_scalar"), ("sub_", "aten_scalar"),
])
def test_scaled_alpha_fuses_without_intermediate_overflow(op, rhs):
    sign = -1 if op.startswith("add") else 1
    initial = torch.tensor([sign * 3e38], device="cuda")
    source = torch.tensor([3e38], device="cuda")

    def run():
        target = initial.clone()
        if rhs == "aten_scalar":
            return getattr(torch.ops.aten, op).Scalar(target, 3e38, 2)
        return getattr(target, op)(source * 1 if rhs == "tensor" else 3e38, alpha=2)

    actual, expected = run_eager_and_fused(run)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.isfinite(actual).all()
    if rhs == "tensor":
        expected_emitted = 1 if op == "sub_" else 2
    else:
        expected_emitted = 0 if op.endswith("_") else 1
    assert torch_dvm.stats()["emitted"] == expected_emitted


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("op,dtype,alpha", [("sub", torch.float16, 1), ("add_", torch.bfloat16, 1.0003)])
def test_scalar_alpha_preserves_opmath_precision(op, dtype, alpha):
    x = torch.tensor([-1. if op.startswith("add") else 1.], device="cuda", dtype=dtype)
    check_fusion(lambda: getattr(torch.ops.aten, op).Scalar(x.clone(), 1.0003, alpha),
                 graphs={} if op.endswith("_") else {1: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("op,dtype,scalar_side", [
    ("add", torch.float16, None), ("sub", torch.bfloat16, "left"),
    ("add", torch.float16, "left"), ("add", torch.float16, "right"),
])
def test_alpha_does_not_round_product_to_low_precision(op, dtype, scalar_side):
    left = torch.tensor([-1.0], device="cuda", dtype=dtype)
    right = torch.tensor([1.0], device="cuda", dtype=dtype)
    if op == "sub":
        left.neg_()
    if scalar_side == "left":
        left = left.cpu()
    if scalar_side == "right":
        right = right.cpu()

    def run():
        # A producer admits Tensor add without changing the exact input value.
        rhs = right * 1 if scalar_side is None else right.reshape(())
        lhs = left.reshape(()) if scalar_side == "left" else left
        return getattr(torch.ops.aten, op).Tensor(lhs, rhs, alpha=1.0003)

    actual, expected = run_eager_and_fused(run)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch_dvm.stats()["emitted"] >= 1
    assert actual.abs().item() > 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("op,alpha", [
    ("add", 0), ("sub", -3), ("add_", 16777217), ("sub_", 2147483647),
    ("add", -2147483648), ("sub", 2147483648),
])
def test_int32_alpha_stays_integer(op, alpha):
    x = torch.tensor([1, -2, 16777217, 2147483647], device="cuda", dtype=torch.int32)
    y = torch.tensor([1, 2, 3, -1], device="cuda", dtype=torch.int32)
    stats = check_fusion(lambda: getattr(x.clone(), op)(y * y, alpha=alpha))
    assert stats["emitted"] == (1 if op == "sub_" else 2)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("op,dtype,alpha", [
    ("add", torch.float32, True), ("sub", torch.float32, 1 + 0j), ("add_", torch.float32, 1e40),
    ("sub_", torch.int32, 1.), ("add", torch.int32, 2147483649), ("sub_", torch.int32, 2147483649),
])
def test_invalid_alpha_uses_native_error_after_flushing(op, dtype, alpha):
    x = torch.ones(17, device="cuda", dtype=dtype)
    y = torch.full_like(x, 2)
    with pytest.raises(RuntimeError) as error:
        getattr(x.clone(), op)(y, alpha=alpha)
    with fused():
        pending = y * y
        with pytest.raises(RuntimeError) as actual_error:
            getattr(x, op)(pending, alpha=alpha)
    assert str(actual_error.value) == str(error.value)
    torch.testing.assert_close(pending, torch.full_like(y, 4), rtol=0, atol=0)
    assert torch_dvm.stats()["emitted"] == 1


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("op,dtype,alpha", [
    ("sub", torch.float32, 0), ("sub", torch.float32, 0.), ("add", torch.float32, -0.),
    ("sub", torch.float32, -(1 << 63)), ("add", torch.float32, (1 << 64) - 1),
    ("sub", torch.float32, (1 << 60) + (1 << 36) + 1), ("add", torch.bfloat16, 0.),
    ("sub", torch.float32, float("inf")), ("add", torch.float16, float("nan")),
])
def test_alpha_scalar_conversion_and_special_values(op, dtype, alpha):
    x = torch.tensor([-0., -0., 2., 0., 0., -0., 1.], device="cuda", dtype=dtype)
    y = torch.tensor([1., -1., 0., 1., float("inf"), float("nan"), -0.], device="cuda", dtype=dtype)
    actual, expected = run_eager_and_fused(lambda: getattr(x * 1, op)(y, alpha=alpha))
    assert_signed_close(actual, expected)
    assert torch_dvm.stats()["graph_sizes"] == {2: 1}


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("op", ["sub", "add_"])
def test_scaled_add_sub_backward(op):
    x = torch.randn(8, 17, device="cuda", requires_grad=True)
    y = torch.randn(17, device="cuda", requires_grad=True)
    upstream = torch.randn_like(x)

    def run():
        out = getattr(x.clone(), op)(y * 2, alpha=.1)
        return out, torch.autograd.grad(out, (x, y), upstream)

    check_fusion(run, rtol=1e-5, atol=1e-6)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_scaled_bf16_add_preserves_nan_from_pending_multiply():
    # Several positive and negative NaN payloads, along with infinities and signed zeros.
    source = torch.tensor([0x7f81, 0x7fc0, 0x7fff, -127, -1, 0x7f80, -128, 0, -32768],
                          device="cuda", dtype=torch.int16).view(torch.bfloat16)
    left = torch.zeros_like(source)

    def run():
        rhs = source * 1
        return rhs, left.add(rhs, alpha=0.25)

    actual, expected = run_eager_and_fused(run)
    assert torch_dvm.stats()["graph_sizes"] == {2: 1}
    for got, want in zip(actual, expected):
        assert_signed_close(got, want)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("op,dtype,scalar", [("add", torch.int32, .5), ("sub", torch.float32, 1 + 2j)])
def test_scaled_scalar_preserves_native_promotion(op, dtype, scalar):
    x = torch.arange(17, device="cuda", dtype=dtype)
    check_fusion(getattr(torch.ops.aten, op).Scalar, x, scalar, 2, graphs={})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("op,cpu_first", [("add", True), ("sub", False), ("sub_", False)])
def test_scaled_zero_dim_tensors_preserve_native_promotion(op, cpu_first):
    gpu = torch.tensor(1., device="cuda", dtype=torch.float32)
    cpu = torch.tensor(1. + 2. ** -30, dtype=torch.float64)

    def run():
        a, b = (cpu, gpu) if cpu_first else (gpu.clone(), cpu)
        return getattr(torch.ops.aten, op).Tensor(a, b, alpha=-1 if op.startswith("add") else 1.00000001)

    check_fusion(run, graphs={})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_scaled_sub_inplace_obeys_tensor_overlap():
    base = torch.arange(24, device="cuda", dtype=torch.float32)
    source, target = base[:-1], base[1:]
    with pytest.raises(RuntimeError) as expected:
        target.sub_(source, alpha=0.25)
    with fused():
        pending = base * 2
        with pytest.raises(RuntimeError) as actual:
            target.sub_(source, alpha=0.25)
    assert str(actual.value) == str(expected.value)
    assert torch_dvm.stats()["emitted"] == 1
    torch.testing.assert_close(pending, base * 2, rtol=0, atol=0)

    def same_tensor():
        value = base.clone()
        return value.sub_(value, alpha=0.25)

    check_fusion(same_tensor, graphs={})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='twocard', essential_mark='essential')
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_scaled_sub_checks_devices():
    with torch.cuda.device(0):
        x = torch.ones(7, device="cuda:0")
        y = torch.ones(7, device="cuda:1")
        check_fusion(lambda: y.sub(2., alpha=0.25), graphs={})
        with pytest.raises(RuntimeError) as native_error:
            x.sub(y, alpha=0.25)
        with fused():
            pending = x * 2
            with pytest.raises(RuntimeError) as fused_error:
                pending.sub(y, alpha=0.25)
        assert str(fused_error.value) == str(native_error.value)
        torch.testing.assert_close(pending, x * 2, rtol=0, atol=0)
        assert torch_dvm.stats()["emitted"] == 1


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_empty_scalar_add():
    empty = torch.empty(0, 3, device="cuda")
    check_fusion(torch.ops.aten.add.Scalar, empty, 2., .25, graphs={})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("op,aten_scalar", [("add_", True), ("sub_", True), ("add_", False)])
def test_disabled_scaled_inplace_materializes_producer(op, aten_scalar):
    x = torch.ones(17, device="cuda")

    def run():
        pending = x * 2
        if aten_scalar:
            return getattr(torch.ops.aten, op).Scalar(pending, .1, .2)
        return getattr(pending, op)(.1, alpha=.2)

    check_fusion(run, graphs={1: 1}, disable_ops=op)
