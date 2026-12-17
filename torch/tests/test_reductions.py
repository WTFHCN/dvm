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
"""Sum/mean shapes, accumulator dtype, graph boundaries and native fallbacks."""

import math

import pytest
import torch

import torch_dvm
from conftest import CUDA, check_fusion, fused
from tests.mark_utils import arg_mark

pytestmark = CUDA


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("name,shape,dims,keepdim,dtype,out_dtype", [
    ("sum", (251,), None, False, torch.float16, torch.float32),
    ("mean", (64, 1001), (0,), True, torch.float32, None),
    ("sum", (3, 4, 5), (-1, 0), True, torch.bfloat16, torch.float16),
    ("mean", (3, 4, 5), (), False, torch.float16, torch.bfloat16),
    ("sum", (2, 1, 7), (1,), False, torch.bfloat16, None),
    ("mean", (), (-1,), True, torch.float32, None), ("sum", (), None, False, torch.float32, None),
])
def test_reduction_shape_and_accumulator_dtype(name, shape, dims, keepdim, dtype, out_dtype):
    # Adding 1 to 4096 exposes accumulation in half or bfloat16.
    values = torch.tensor([4096., 1., -4096.], device="cuda", dtype=dtype)
    x = values[torch.arange(math.prod(shape), device="cuda") % 3].reshape(shape)
    check_fusion(lambda: getattr(torch, name)(x * 1, dim=dims, keepdim=keepdim, dtype=out_dtype), graphs={2: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("name", ["sum", "mean"])
def test_cast_before_accumulation_and_nonfinite_values(name):
    x = torch.tensor([[1.0004, -1.], [65520., -65504.], [float("inf"), -float("inf")],
                      [float("nan"), 2.]], device="cuda")
    check_fusion(lambda: getattr(torch, name)(x * 1, dim=1, dtype=torch.float16), graphs={2: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("name,dims", [("sum", None), ("mean", None), ("sum", 0), ("mean", -1)])
def test_standalone_reduction_is_native(name, dims):
    x = torch.randn(8, 17, device="cuda")
    fn = getattr(torch, name)
    check_fusion(lambda: fn(x) if dims is None else fn(x, dim=dims), graphs={})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_reduction_after_explicit_flush():
    x = torch.randn(8, 17, device="cuda")
    with fused():
        product = x * 2
        torch_dvm.flush()
        actual = product.sum(dim=0)
    assert torch_dvm.stats()["graph_sizes"] == {1: 1}
    torch.testing.assert_close(actual, (x * 2).sum(dim=0), rtol=0, atol=0)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_reduction_keeps_live_intermediate_and_fuses_tail():
    x = torch.randn(8, 257, device="cuda")

    def run():
        product = x * 2
        return product, product.sum(-1, keepdim=True) + 3

    stats = check_fusion(run, graphs={3: 1}, rtol=1e-4, atol=1e-4)
    assert stats["stores_skipped"] == 1


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_reduce_broadcast_and_multiple_reductions():
    x = torch.randn(8, 33, 65, device="cuda")

    def run():
        centered = x - x.mean(dim=(0, 2), keepdim=True)
        return centered, (centered * centered).mean(dim=(0, 2)), centered.sum(dim=1)

    check_fusion(run, graphs={4: 1}, rtol=1e-4, atol=1e-4)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("name,shape,dtype,out_dtype", [
    ("sum", (0,), torch.float32, None), ("mean", (2, 3, 0), torch.float32, None),
    ("sum", (3, 5), torch.int32, None), ("mean", (3, 5), torch.int64, torch.float32),
    ("sum", (3, 5), torch.bool, None), ("mean", (3, 5), torch.float64, None),
])
def test_native_reduction_inputs(name, shape, dtype, out_dtype):
    x = torch.ones(shape, device="cuda", dtype=dtype)

    def run():
        value = x.eq(x) if dtype == torch.bool else x * x
        return getattr(torch, name)(value, dim=-1, dtype=out_dtype)

    check_fusion(run, graphs={} if dtype in (torch.int64, torch.float64) else {1: 1})


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("name,kwargs,disabled", [
    ("sum", {"dtype": torch.float64}, False), ("mean", {}, True),
])
def test_rejected_reduction_materializes_producer(name, kwargs, disabled):
    x = torch.randn(3, 5, device="cuda")
    check_fusion(lambda: getattr(torch, name)(x * 2, **kwargs), graphs={1: 1},
                 **({"disable_ops": name} if disabled else {}))


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dims", [(0, -2), (2,), (-3,)])
def test_invalid_dimensions_flush_before_native_error(dims):
    x = torch.randn((3, 5), device="cuda")
    with fused():
        pending = x * 2
        with pytest.raises((RuntimeError, IndexError)):
            pending.sum(dim=dims)
        actual = pending.sum(dim=1)
    torch.testing.assert_close(actual, (x * 2).sum(dim=1))


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_deterministic_reduction_uses_native_kernel():
    x = torch.randn((64, 1001), device="cuda")
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        expected = x.sum(dim=0)
        with fused():
            actual = (x * 1).sum(dim=0)
        assert torch_dvm.stats()["emitted"] == 1
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("rank,graphs", [(10, {2: 1}), (11, {})])
def test_reduction_rank_limit(rank, graphs):
    x = torch.ones((2,) * rank, device="cuda")
    check_fusion(lambda: (x * 1).sum(dim=-1), graphs=graphs)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_many_reduction_branches_trim_and_resume():
    x = torch.ones(8, 33, device="cuda")
    stats = check_fusion(lambda: [(x + i).sum(dim=0) * .5 for i in range(80)])
    assert 160 < stats["emitted"] <= 240
    assert stats["by_reason"]["GraphTooLarge"] > 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_noncontiguous_reduction_and_out_buffer():
    x = torch.randn(3, 5, device="cuda")
    out = torch.empty(3, device="cuda")
    with fused():
        pending = x * 2
        actual = torch.mean(pending.t(), dim=0, out=out)
        actual.add_(1)
    assert actual is out
    torch.testing.assert_close(out, (x * 2).t().mean(0) + 1)
