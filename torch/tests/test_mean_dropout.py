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
"""Compact broadcast reads, accumulation and dropout backward."""

import math

import pytest
import torch

import torch_dvm
from conftest import CUDA, assert_signed_close, check_fusion, fused, run_eager_and_fused
from tests.mark_utils import arg_mark

pytestmark = CUDA
dropout_backward = torch.ops.aten.native_dropout_backward


def divide(input, divisor, direct_scalar):
    if direct_scalar:
        return torch.ops.aten.div.Scalar(input, divisor)
    return input / divisor


def chain(expanded, accumulator, mask, divisor, direct_scalar=False, retain=False):
    delta = divide(expanded, divisor, direct_scalar)
    accumulator.add_(delta)
    output = dropout_backward(accumulator, mask, 1 / .9)
    return (output, accumulator, delta) if retain else (output,)


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=3e-6, equal_nan=True)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("shape,offset,direct_scalar,retain", [
    ((32, 128, 768), 0, False, False), ((17,), 7, True, True), ((4, 5, 128), 7, True, False),
])
def test_broadcast_div_accumulate_dropout(shape, offset, direct_scalar, retain):
    compact_shape = shape[:-1] + (1,)
    backing = torch.randn(math.prod(compact_shape) + offset, device="cuda")
    expanded = backing[offset:].view(compact_shape).expand(shape)
    initial = torch.randn(shape, device="cuda")
    mask = torch.rand_like(initial) > .1

    def run():
        value = initial.clone()
        alias = value.detach()
        version = value._version
        result = chain(expanded, value, mask, shape[-1], direct_scalar, retain)
        assert alias._version == value._version == version + 1
        return result, alias

    stats = check_fusion(run, graphs={3: 1}, rtol=1e-5, atol=3e-6)
    assert stats["stores_skipped"] == int(not retain)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_consecutive_dropout_backwards_keep_only_live_stores():
    x = torch.randn(4, 5, 1, device="cuda").expand(4, 5, 128)
    initial = torch.randn(x.shape, device="cuda")
    mask1, mask2 = torch.rand_like(initial) > .1, torch.rand_like(initial) > .2

    def run():
        first, = chain(x, initial.clone(), mask1, 128)
        return first, dropout_backward(first, mask2, .5)

    stats = check_fusion(run, graphs={4: 1}, rtol=1e-5, atol=3e-6)
    assert stats["stores_skipped"] == 2


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("write_first", [False, True])
def test_compact_storage_write_obeys_read_order(write_first):
    initial = torch.randn(4, 5, 1, device="cuda")
    compact = initial.clone()
    expanded = compact.expand(4, 5, 128)
    expected = (initial * (2 if write_first else 1)).expand_as(expanded) / 128
    with fused():
        if write_first:
            compact.mul_(2)
        actual = expanded / 128
        if not write_first:
            compact.mul_(2)
    assert torch_dvm.stats()["by_reason"].get("WriteAlias", 0) == (0 if write_first else 1)
    close(actual, expected)
    close(compact, initial * 2)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_broadcast_view_of_pending_dense_storage_flushes():
    value = torch.randn(2, 3, 17, device="cuda")
    view = value.as_strided(value.shape, (3, 1, 0))
    expected = (value * 2).as_strided(value.shape, (3, 1, 0)) / 17
    with fused():
        value.mul_(2)
        actual = torch.ops.aten.div.Scalar(view, 17)
    assert torch_dvm.stats()["graph_sizes"] == {1: 1}
    close(actual, expected)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("direct_scalar,divisor", [(False, -3.), (True, .25), (True, 0.),
                                                    (False, float("inf")), (True, float("nan"))])
def test_broadcast_divisor_values(direct_scalar, divisor):
    compact = torch.tensor([0., -0., 1., -2., float("inf"), float("nan")], device="cuda")
    x = compact[:, None].expand(6, 33)
    graphs = {1: 1} if math.isfinite(divisor) and divisor != 0 else {}
    check_fusion(divide, x, divisor, direct_scalar, graphs=graphs, rtol=1e-5, atol=3e-6)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("layout", ["prefix_gap", "multiple_expansions", "nonlast_expansion", "rank11", "empty"])
def test_unsupported_broadcast_layouts_fall_back(layout):
    if layout == "prefix_gap":
        x = torch.randn(4, 10, 1, device="cuda")[:, ::2].expand(4, 5, 128)
    elif layout == "multiple_expansions":
        x = torch.randn(1, 5, 1, device="cuda").expand(4, 5, 128)
    elif layout == "nonlast_expansion":
        x = torch.randn(4, 1, 128, device="cuda").expand(4, 5, 128)
    elif layout == "rank11":
        x = torch.randn((1,) * 11, device="cuda").expand((1,) * 10 + (17,))
    else:
        x = torch.empty(0, 5, 1, device="cuda").expand(0, 5, 128)
    check_fusion(torch.ops.aten.div.Scalar, x, 7, graphs={})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dtype,strided_mask,disable", [
    (torch.float16, False, ""), (torch.float64, False, ""), (torch.float32, True, ""),
    (torch.float32, False, "div"), (torch.float32, False, "native_dropout_backward"),
])
def test_chain_fallbacks(dtype, strided_mask, disable):
    x = torch.randn(4, 5, 1, device="cuda", dtype=dtype).expand(4, 5, 128)
    initial = torch.randn(x.shape, device="cuda", dtype=dtype)
    mask = (torch.rand(4, 128, 5, device="cuda") > .1).transpose(1, 2) if strided_mask else initial > 0
    stats = check_fusion(lambda: chain(x, initial.clone(), mask, 128, direct_scalar=True),
                         rtol=1e-5, atol=3e-6, disable_ops=disable)
    assert 3 not in stats["graph_sizes"]


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("scale,pending", [(1 / .9, False), (0., True), (-2., True), (float("inf"), True)])
def test_dropout_admission_and_special_values(scale, pending):
    grad = torch.tensor([float("nan"), float("inf"), -float("inf"), 0., -0., 1.], device="cuda")
    mask = torch.tensor([False, True, False, True, True, False], device="cuda")
    actual, expected = run_eager_and_fused(lambda: dropout_backward(grad * 2 if pending else grad, mask, scale))
    graphs = {2 if math.isfinite(scale) else 1: 1} if pending else {}
    assert torch_dvm.stats()["graph_sizes"] == graphs
    assert_signed_close(actual, expected, rtol=1e-5, atol=3e-6)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_autograd_mean_and_residual_gradient():
    initial = torch.randn(4, 5, 128, device="cuda")
    full_grad = torch.randn_like(initial)
    mean_grad = torch.randn(4, 5, 1, device="cuda")
    state = torch.cuda.get_rng_state()

    def backward(x):
        value = torch.nn.functional.dropout(x, .1, training=True)
        outputs = (value.square(), value.mean(-1, keepdim=True))
        return torch.autograd.grad(outputs, x, (full_grad, mean_grad))[0]

    expected = backward(initial.clone().requires_grad_())
    actual_input = initial.clone().requires_grad_()
    torch.cuda.set_rng_state(state)
    with fused():
        actual = backward(actual_input)
    close(actual, expected)
