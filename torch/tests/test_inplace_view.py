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
"""Deferred reads and writes through aliases, offsets and metadata-only detach."""

import pytest
import torch

import torch_dvm
from conftest import CUDA, check_fusion, fused
from tests.mark_utils import arg_mark

pytestmark = CUDA


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_inplace_chain_and_native_copy():
    x, y = [torch.randn(32, device="cuda") for _ in range(2)]

    def run():
        out = x * y
        out.add_(y).relu_().mul_(3)
        observed = out * 2
        out.copy_(y)
        return observed, out

    check_fusion(run)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_views_read_pending_base_with_correct_offset_and_stride():
    x = torch.randn(128, device="cuda")

    def run():
        pending = x * 2
        left = pending[:64] * 2
        right = pending[64:] * 3
        return left, right, pending[1::2] * 4

    check_fusion(run)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("view", [
    pytest.param(lambda x: x.as_strided((2, 3), (6, 2), 1), id="as-strided"),
    pytest.param(lambda x: x.view(-1), id="view"),
    pytest.param(torch.t, id="t"),
    pytest.param(lambda x: x.transpose(0, 1), id="transpose"),
    pytest.param(lambda x: x.view(torch.int32), id="view-dtype"),
])
def test_native_view_flushes_producer_and_preserves_alias(view):
    x = torch.arange(24, device="cuda", dtype=torch.float32).reshape(4, 6)
    expected = view(x * 2)
    with fused():
        base = x * 2
        actual = view(base)
        assert torch_dvm.stats()["graph_sizes"] == {1: 1}
    assert actual.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
    torch.testing.assert_close(actual, expected, check_stride=True)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_view_write_and_resize_after_pending():
    x = torch.arange(32, device="cuda", dtype=torch.float32)

    def run():
        base = x * 2
        base.view(4, 8)[0].mul_(0)
        out = base * 3
        out.resize_(12)
        return out

    check_fusion(run)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_scalar_and_detach_opt_out_preserves_boundary():
    x = torch.randn(17, device="cuda")
    with fused(disable_ops="mul,detach"):
        y = (x + 1).detach()
        assert torch_dvm.stats()["flushes"] == 1
        y = torch.ops.aten.mul.Scalar(y, 2)
        actual = y - 3
    assert torch_dvm.stats()["emitted"] == 2
    torch.testing.assert_close(actual, (x + 1) * 2 - 3)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_detach_keeps_only_surviving_alias_and_chain():
    x = torch.randn(1024, device="cuda")
    expected_alias = x + 1
    expected = expected_alias * 2 - 3
    with fused():
        pending = x + 1
        alias = pending.detach()
        del pending
        assert torch_dvm.stats()["flushes"] == 0
        actual = alias * 2 - 3
    assert torch_dvm.stats()["graph_sizes"] == {3: 1}
    torch.testing.assert_close(alias, expected_alias)
    torch.testing.assert_close(actual, expected)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_detach_stops_gradient_without_flushing():
    x = torch.randn(32, device="cuda", requires_grad=True)
    with fused():
        y = x * 2
        alias = y.detach()
        assert not alias.requires_grad and alias.grad_fn is None
        assert torch_dvm.stats()["flushes"] == 0
        grad, = torch.autograd.grad((y * alias).sum(), x)
    torch.testing.assert_close(grad, 4 * x)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_detached_alias_mutation_resolves_pending_reads():
    x = torch.randn(1024, device="cuda")
    expected_original = x * 2
    expected_read = expected_original * 3
    expected_original.add_(1)
    with fused():
        pending = x * 2
        alias = pending.detach()
        actual_read = pending * 3
        version = pending._version
        alias.add_(1)
        assert pending._version == version + 1 == alias._version
    torch.testing.assert_close(actual_read, expected_read)
    torch.testing.assert_close(pending, expected_original)
    torch.testing.assert_close(alias, expected_original)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_detached_alias_preserves_saved_tensor_version_check():
    x = torch.randn(1024, device="cuda", requires_grad=True)
    with fused():
        y = x * 2
        loss = y.square().sum()
        y.detach().add_(1)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss.backward()
