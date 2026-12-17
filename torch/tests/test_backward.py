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
"""Autograd across captured operators, native kernels and checkpoint recomputation."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import torch_dvm
from conftest import CUDA, check_fusion, fused
from tests.mark_utils import arg_mark

pytestmark = CUDA


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("shape,dim,dtype", [
    ((4, 128), -1, torch.float16), ((2, 3, 7), 1, torch.bfloat16), ((2, 2049), -1, torch.float32),
])
def test_softmax_backward_with_pending_gradient(shape, dim, dtype):
    x = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
    upstream = torch.randn_like(x)
    y = x.softmax(dim)

    def run():
        dx, = torch.autograd.grad(y, x, upstream * 1.25 + .5, retain_graph=True)
        return dx, dx * 1.5 + .25

    stats = check_fusion(run)
    assert stats["emitted"] == 4


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("keep_fp32", [False, True])
def test_softmax_cast_elision_preserves_autograd(keep_fp32):
    scores = torch.randn(64, 64, 1024, device="cuda", dtype=torch.float16)
    scores[0, 0] = -torch.inf
    scores[0, 1, 0] = torch.inf
    scores.requires_grad_()
    upstream = torch.randn_like(scores, dtype=torch.float32)

    def run():
        if keep_fp32:
            wide = scores.float()
            wide.retain_grad()
            probabilities = F.softmax(wide, dim=2)
        else:
            probabilities = F.softmax(scores.float(), dim=2)
        dx, = torch.autograd.grad(probabilities, scores, upstream)
        if keep_fp32:
            return probabilities, dx, wide, wide.grad
        return probabilities, dx

    casts = check_fusion(run)["native_cast"]
    assert casts["softmax_forward"] == casts["softmax_backward"] == int(not keep_fp32)
    torch_dvm.reset_stats()
    assert torch_dvm.stats()["native_cast"] == {"softmax_forward": 0, "softmax_backward": 0, "nll_loss": 0}


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_pending_softmax_cast_alias_and_mutation():
    original = torch.randn(8192, 512, device="cuda", dtype=torch.float16)

    def run():
        source = original.clone()
        wide = source.float()
        result = wide.softmax(-1)
        alias = wide.detach()
        del wide
        source.zero_()
        return result, alias, alias._version, result._version

    assert check_fusion(run)["native_cast"]["softmax_forward"] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_softmax_cast_snapshots_storage_and_supports_double_backward():
    x = torch.randn(4096, 1024, device="cuda", dtype=torch.float16)
    g = torch.randn_like(x, dtype=torch.float32)
    v = torch.randn_like(x)

    def run():
        source = x.clone().requires_grad_()
        wide = source.float()
        source.data = v
        y = wide.softmax(-1)
        del wide
        dx, = torch.autograd.grad(y, source, g, create_graph=True)
        return y, dx, torch.autograd.grad(dx, source, v)[0]

    assert check_fusion(run, enable_ops="softmax")["native_cast"]["softmax_forward"] == 1


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_softmax_cast_with_deterministic_output_allocation():
    x = torch.randn(4096, 1024, device="cuda", dtype=torch.float16, requires_grad=True)
    g = torch.randn_like(x, dtype=torch.float32)
    mode = torch.get_deterministic_debug_mode()
    fill = torch.utils.deterministic.fill_uninitialized_memory

    def run():
        y = x.float().softmax(-1)
        return y, torch.autograd.grad(y, x, g)[0]

    try:
        torch.use_deterministic_algorithms(True)
        torch.utils.deterministic.fill_uninitialized_memory = True
        casts = check_fusion(run)["native_cast"]
        assert casts["softmax_forward"] == casts["softmax_backward"] == 1
    finally:
        torch.set_deterministic_debug_mode(mode)
        torch.utils.deterministic.fill_uninitialized_memory = fill


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("shape,dim,disabled", [
    ((4096, 1024), 0, ""), ((2048, 2049), -1, ""),
    ((128, 128), -1, ""), ((4096, 1024), -1, "softmax"),
])
def test_softmax_cast_fallbacks(shape, dim, disabled):
    x = torch.randn(shape, device="cuda", dtype=torch.float16, requires_grad=True)
    upstream = torch.randn_like(x, dtype=torch.float32)

    def run():
        y = torch.softmax(x.float(), dim)
        return y, torch.autograd.grad(y, x, upstream)[0]

    casts = check_fusion(run, disable_ops=disabled)["native_cast"]
    assert casts["softmax_forward"] == casts["softmax_backward"] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("ignore,all_ignored,hits", [
    (-100, False, 1), (3, False, 1), (-100, True, 1), (4096, False, 0),
])
def test_amp_nll_loss_cast_elision(ignore, all_ignored, hits):
    scores = torch.randn(4096, 4096, device="cuda", dtype=torch.float16, requires_grad=True)
    target = torch.randint(4096, (4096,), device="cuda")
    target[::1 if all_ignored else 7] = ignore

    def run():
        with torch.autocast("cuda"):
            loss = F.nll_loss(scores, target, ignore_index=ignore)
        grad, = torch.autograd.grad(loss, scores, torch.full_like(loss, 0.27316284))
        return loss, grad

    assert check_fusion(run, enable_ops="nll_loss")["native_cast"]["nll_loss"] == hits


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("modify_target", [True, False])
def test_amp_nll_loss_saved_versions(modify_target):
    scores = torch.randn(4096, 4096, device="cuda", dtype=torch.float16, requires_grad=True)
    target = torch.ones(4096, dtype=torch.long, device="cuda")
    with fused():
        with torch.autocast("cuda"):
            loss = F.nll_loss(scores, target)
        assert torch_dvm.stats()["native_cast"]["nll_loss"] == 1
        if modify_target:
            target.add_(1)
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                loss.backward()
        else:
            with torch.no_grad():
                scores.add_(1)
            loss.backward()


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_native_cast_controls():
    scores = torch.zeros(16384, 1024, device="cuda", dtype=torch.float16)
    target = torch.zeros(16384, device="cuda", dtype=torch.long)
    for options, expected in [
        ({"disable_ops": "nll_loss"}, (1, 0)), ({"disable_ops": "softmax"}, (0, 1)),
        ({"disable_ops": "_to_copy"}, (0, 0)), ({"guards": False}, (0, 0)), ({}, (1, 1)),
    ]:
        with fused(**options):
            probabilities = scores[:4096].float().softmax(-1)
            with torch.autocast("cuda"):
                F.nll_loss(scores, target)
        stats = torch_dvm.stats()
        assert not stats["graph_sizes"]
        casts = stats["native_cast"]
        assert (casts["softmax_forward"], casts["nll_loss"]) == expected, options
        assert probabilities[0, 0].item() == 1 / 1024
    torch_dvm.reset_stats()
    assert torch_dvm.stats()["native_cast"]["nll_loss"] == 0


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("fuse_forward", [False, True])
def test_attention_forward_and_backward(fuse_forward):
    """Check query, key and value gradients with dropout and transposed heads."""
    torch.manual_seed(123)
    inputs = [torch.randn(2, 17, 4, 16, device="cuda") for _ in range(3)]
    upstream = torch.randn(2, 4, 17, 16, device="cuda")
    rng = torch.cuda.get_rng_state()

    def attention(tensors):
        query, key, value = [x.transpose(1, 2) for x in tensors]
        scores = (query @ key.transpose(-2, -1)) / math.sqrt(query.size(-1))
        probabilities = F.dropout(scores.softmax(-1), p=0.1, training=True)
        return probabilities @ value

    reference_inputs = [x.clone().requires_grad_() for x in inputs]
    torch.cuda.set_rng_state(rng)
    expected = attention(reference_inputs)
    expected.backward(upstream)

    actual_inputs = [x.clone().requires_grad_() for x in inputs]
    torch.cuda.set_rng_state(rng)
    if fuse_forward:
        with fused():
            actual = attention(actual_inputs)
            actual.backward(upstream)
    else:
        actual = attention(actual_inputs)
        with fused():
            actual.backward(upstream)

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    for actual_input, reference_input in zip(actual_inputs, reference_inputs):
        torch.testing.assert_close(actual_input.grad, reference_input.grad, rtol=1e-4, atol=1e-5)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_masked_attention_backward():
    x = torch.randn(2, 3, 17, 17, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    keep = torch.rand(2, 1, 17, 17, device="cuda") > .3
    upstream = torch.randn_like(x)

    def run():
        y = (x / 8).masked_fill(keep == 0, -10000).softmax(-1)
        return y, torch.autograd.grad(y, x, upstream)[0]

    check_fusion(run)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("checkpointed", [False, True])
def test_layernorm_saved_values_and_scalar_backward(checkpointed):
    torch.manual_seed(17)
    base = [torch.randn(4, 17, 32, device="cuda"),
            torch.randn(32, device="cuda"), torch.randn(32, device="cuda")]
    upstream = torch.randn_like(base[0])

    def norm(x, weight, bias):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return weight * (x - mean) / (std + 1e-6) + bias

    def run():
        values = [t.clone().requires_grad_() for t in base]
        result = checkpoint(norm, *values, use_reentrant=False) if checkpointed else norm(*values)
        grads = torch.autograd.grad(result, values, upstream)
        return result, grads

    check_fusion(run, rtol=1e-4, atol=1e-5)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_neg_and_scalar_division_backward():
    x = torch.randn(5, 37, device="cuda", requires_grad=True)
    weight = torch.randn_like(x)
    gradient = torch.randn(5, device="cuda")

    def run():
        y = (-(x / 8.) * weight).sum(-1)
        return y, torch.autograd.grad(y, x, gradient)[0]

    check_fusion(run, rtol=1e-5, atol=1e-6)


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_fusion_resumes_after_native_exception():
    x = torch.randn(4, 8, device="cuda")
    expected = x * 2 + 1
    with fused():
        with pytest.raises((IndexError, RuntimeError)):
            torch.softmax(x, dim=5)
        torch_dvm.reset_stats()
        actual = x * 2 + 1
    torch.testing.assert_close(actual, expected)
    assert torch_dvm.stats()["emitted"] == 2
