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
"""Graph admission for add/add_, reductions and operators requiring a producer."""

import pytest
import torch

import torch_dvm
from conftest import CUDA, check_fusion, fused
from tests.mark_utils import arg_mark

pytestmark = CUDA


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("inplace,shape,alpha", [(False, (), 1), (True, (8, 17), .25)])
def test_tensor_add_without_producer_is_native(inplace, shape, alpha):
    x = torch.randn(shape, device="cuda")
    other = torch.randn(shape[-1:], device="cuda")
    alias = x.detach()
    version = x._version
    expected = torch.add(x, other, alpha=alpha)
    with fused():
        actual = x.add_(other, alpha=alpha) if inplace else x.add(other, alpha=alpha)
    assert torch_dvm.stats()["emitted"] == 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if inplace:
        assert actual is x and alias._version == version + 1
        torch.testing.assert_close(alias, expected, rtol=0, atol=0)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dtype,producer", [
    (torch.float32, "left"), (torch.float16, "right"), (torch.bfloat16, "both"),
])
def test_tensor_add_consumes_pending_broadcast_inputs(dtype, producer):
    x = torch.randn(8, 17, device="cuda", dtype=dtype)
    bias = torch.randn(17, device="cuda", dtype=dtype)

    def run():
        left = x * 2 if producer in ("left", "both") else x
        right = bias * 2 if producer in ("right", "both") else bias
        return left + right

    check_fusion(run, graphs={3 if producer == "both" else 2: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("op", ["add", "sum", "mean", "tanh"])
def test_read_only_input_is_not_a_producer(op):
    x, y = [torch.randn(8, 17, device="cuda") for _ in range(2)]

    def run():
        product = x * 2
        result = x.add(y) if op == "add" else getattr(x, op)()
        return product, result

    check_fusion(run, graphs={1: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("consume", [
    pytest.param(torch.add, id="add"),
    pytest.param(lambda x, y: y.add_(x), id="add_"),
    pytest.param(lambda x, y: x.sum(0), id="sum"),
    pytest.param(lambda x, y: x.mean(0), id="mean"),
    pytest.param(torch.ops.aten.tanh_backward.default, id="tanh_backward"),
])
def test_recheck_producer_after_graph_trim(consume):
    x = torch.ones(8, 17, device="cuda")
    other = torch.full_like(x, .75)

    def run():
        rhs = other.clone()
        pending = x
        for _ in range(62):
            pending = pending + 1
        return consume(pending, rhs)

    stats = check_fusion(run, graphs={62: 1})
    assert stats["by_reason"]["GraphTooLarge"] == 1


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("retain_rhs,broadcast", [(True, True), (False, False)])
def test_add_inplace_consumes_pending_read_operand(retain_rhs, broadcast):
    target = torch.randn(8, 17, device="cuda")
    source = torch.randn(17 if broadcast else target.shape, device="cuda")
    alias = target.detach()
    version = target._version
    expected_rhs = source * 2
    expected = target + expected_rhs
    with fused():
        rhs = source * 2
        actual = target.add_(rhs)
        if not retain_rhs:
            del rhs
    stats = torch_dvm.stats()
    assert stats["graph_sizes"] == {2: 1} and stats["stores_skipped"] == int(not retain_rhs)
    assert actual is target and alias._version == version + 1
    torch.testing.assert_close(alias, expected, rtol=0, atol=0)
    if retain_rhs:
        torch.testing.assert_close(rhs, expected_rhs, rtol=0, atol=0)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("retain", [True, False])
def test_add_inplace_consumes_deferred_cast(retain):
    source = torch.randn(2048, 1024, device="cuda", dtype=torch.float16)
    target = torch.randn_like(source, dtype=torch.float32)
    expected = target + source.float()
    version = target._version
    with fused():
        wide = source.float()
        alias = wide.detach() if retain else None
        result = target.add_(wide)
        del wide
    stats = torch_dvm.stats()
    assert stats["graph_sizes"] == {2: 1} and stats["stores_skipped"] == int(not retain)
    assert result is target and result._version == version + 1
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    if retain:
        torch.testing.assert_close(alias, source.float(), rtol=0, atol=0)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_cast_add_inplace_preserves_aliased_source():
    initial = torch.randn(2048, 1024, device="cuda")

    def run():
        dst = initial.clone()
        source = dst.view(torch.float16).flatten()[:dst.numel()].view_as(dst)
        wide = source.float()
        return dst.add_(wide), wide

    check_fusion(run, graphs={})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("operation", ["sub_", "mul_", "div_"])
@pytest.mark.parametrize("guards", [True, False])
def test_other_inplace_ops_materialize_pending_rhs(operation, guards):
    x = torch.arange(1, 17, device="cuda", dtype=torch.float32)

    def run():
        target = torch.ones_like(x)
        return getattr(target, operation)(x * 2)

    stats = check_fusion(run, graphs={1: 1}, guards=guards)
    assert stats["by_reason"]["WriteAlias"] == 1


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("destination", ["loaded", "pending", "same_as_rhs"])
def test_add_inplace_keeps_write_boundary_for_graph_storage(destination):
    x, y = [torch.randn(8, 17, device="cuda") for _ in range(2)]

    def run():
        value = x.clone()
        target = value if destination == "loaded" else value * 2
        if destination == "same_as_rhs":
            rhs = target
        else:
            rhs = (value if destination == "loaded" else y) * 2
        target.add_(rhs)
        return target, rhs

    stats = check_fusion(run, graphs={2 if destination == "pending" else 1: 1})
    assert stats["by_reason"]["WriteAlias"] >= 1


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("op,strided,alpha", [("add_", True, 1.), ("sub_", False, .1), ("add", False, .1)])
def test_rejected_add_sub_materializes_pending_rhs(op, strided, alpha):
    initial = torch.randn(8, 34, device="cuda")
    source = torch.randn(8, 17, device="cuda", dtype=torch.float32 if strided else torch.bfloat16)

    def run():
        target = initial.clone()[:, ::2] if strided else initial[:, :17].contiguous()
        return getattr(target, op)(source * 2, alpha=alpha)

    check_fusion(run, graphs={1: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("mutate", ["source", "rhs", "target"])
def test_add_inplace_preserves_reads_before_later_writes(mutate):
    x, y = [torch.randn(8, 17, device="cuda") for _ in range(2)]

    def run():
        source, target = x.clone(), y.clone()
        rhs = source * 2
        target.add_(rhs)
        {"source": source, "rhs": rhs, "target": target}[mutate].mul_(3)
        return source, rhs, target

    check_fusion(run, graphs={2: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_std_backward_splits_at_native_mean_and_preserves_inplace_output():
    x = torch.randn(4, 17, 768, device="cuda")
    grad = torch.randn(4, 17, 1, device="cuda")
    mask = torch.rand_like(grad) < .25

    def run(value):
        value.masked_fill_(mask, 0)
        mean = x.mean(-1, keepdim=True)
        centered = x - mean
        factor = value * (2. / 767.)
        return factor * centered

    expected_value = grad.clone()
    expected = run(expected_value)
    value = grad.clone()
    alias = value.detach()
    version = value._version
    with fused():
        actual = run(value)
    assert torch_dvm.stats()["graph_sizes"] == {1: 1, 3: 1}
    assert alias._version == version + 1
    torch.testing.assert_close(alias, expected_value, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_add_inplace_still_invalidates_saved_autograd_value():
    leaf = torch.randn(8, 17, device="cuda", requires_grad=True)
    target = leaf.clone()
    saved = (target * target).sum()
    source = torch.randn_like(target)
    with fused():
        target.add_(source * 2)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        saved.backward()
