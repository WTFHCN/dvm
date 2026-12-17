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
"""CUDA kernel selection and numerical results for the packed pointwise backend."""

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

# The worker runs this file directly, outside pytest's configured Python path.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from conftest import CUDA, assert_signed_close, fused, torch_dvm
from tests.mark_utils import arg_mark


def profile(run, probe):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as trace:
        torch.sin(probe)
        with fused():
            actual = run()
        torch.cuda.current_stream().synchronize()
    kernels = [e for e in trace.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    probe_kernel, *work = kernels
    assert work and all(e.device_resource_id == probe_kernel.device_resource_id for e in work)
    return actual, [e.name for e in work]


def check_case(case, packed):
    width = {"full": 768, "packed_tail": 68, "odd_width": 769, "ragged_outputs": 259,
             "short_tail": 17, "offset": 256}.get(case, 64)
    opts = {"device": "cuda", "dtype": torch.float16 if case == "half" else torch.float32}
    shape = (32, 7, width)
    x = torch.randn(32 * 7 * width + 1, **opts)[1:].view(shape) if case == "offset" else torch.randn(shape, **opts)
    row = torch.randn((32, 1, width) if case == "middle_broadcast" else (32, 7, 1), **opts)
    std = torch.rand(32, 7, 1, **opts) + .125
    col, beta = torch.randn(width, **opts), torch.randn(width, **opts)
    initial = torch.randn_like(x)
    scalar = torch.randn(1, 1, 1, **opts)
    if case == "full":
        x[0, 0, :5] = torch.tensor([0., -0., float("inf"), -float("inf"), float("nan")], **opts)
        row[0, 0], std[0, 0], col[:5] = 0., -.375, 1.

    def run(acc):
        centered = x - row
        if case == "scalar_store":
            scale = scalar * 1.25
            return scale, centered / scale
        if case == "long_chain":
            for _ in range(10):
                centered = centered * .75 + .001
            return (centered,)
        if case == "inplace":
            return (acc.add_((std * .25) * centered),)
        if case in ("fanout", "register_pressure"):
            b, c, d = x * col, x - std, x * beta
            value = centered * b + c * d
            if case == "register_pressure":
                value = value + (centered + c) * (b + d)
            return (value,)
        if case in ("column_store", "ragged_outputs"):
            shifted, corrected = col * 2., std + .375
            return shifted, corrected, (centered * shifted) / corrected
        weight, den = col * centered, std + .375
        quotient = weight / den
        out = quotient + beta
        if case == "final_only":
            return (out,)
        if case == "five_outputs":
            return centered, weight, den, quotient, out
        return centered, weight, den, out

    expected = run(initial.clone())
    acc = initial.clone()
    alias, version = acc.detach(), acc._version
    actual, kernels = profile(lambda: run(acc), x)
    assert sum("dvm_vm_gpu_packed_code" in k for k in kernels) == int(packed), (case, kernels)
    if packed or case == "long_chain":
        assert len(kernels) == 1, (case, kernels)
    if not packed and case in ("full", "register_pressure", "long_chain"):
        assert any("dvm::gpu::dvm_vm_gpu(" in k for k in kernels), (case, kernels)
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        assert_signed_close(got, want)
    if case == "inplace":
        assert actual[0].data_ptr() == alias.data_ptr() and alias._version == version + 1
        torch.testing.assert_close(alias, expected[0], rtol=0, atol=0)


def check_partial_overlap():
    base = torch.randn(32 * 7 * 256 + 1, device="cuda")
    row, scale = [torch.randn(32, 7, 1, device="cuda") for _ in range(2)]

    def update(buf):
        x, acc = buf[:-1].view(32, 7, 256), buf[1:].view(32, 7, 256)
        return acc.add_((scale * .25) * (x - row))

    expected = update(base.clone())
    actual, kernels = profile(lambda: update(base), row)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(kernels) > 1 or "dvm_vm_gpu_packed_code" not in kernels[0]


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@CUDA
@pytest.mark.parametrize("offset,width", [(0, 65), (1, 64), (2, 66), (3, 67)])
def test_pointwise_view_boundaries(offset, width):
    shape = (3, 5, width)
    n = math.prod(shape)
    x = torch.randn(n + offset, device="cuda")[offset:].view(shape)
    row = torch.randn(3, 5, 1, device="cuda")
    col = torch.randn(width + 1, device="cuda")[1:]
    storage = torch.randn(n + offset + 4, device="cuda")
    expected = storage.clone()
    expected[offset : offset + n].view(shape).add_((x - row) * col)
    target = storage[offset : offset + n].view(shape)
    _, kernels = profile(lambda: target.add_((x - row) * col), x)
    assert torch.equal(storage, expected)
    if os.getenv("DVM_GPU_POINTWISE") != "0":
        assert len(kernels) == 1 and "dvm_vm_gpu_packed_code" in kernels[0]


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@CUDA
def test_transposed_add_regular_vm():
    # The innermost axis stays contiguous, so the tiled transpose program cannot match.
    rhs = torch.randn(8, 4, 256, 512, device="cuda").transpose(0, 1)
    target = torch.randn(rhs.shape, device="cuda")
    expected = target + rhs
    actual, kernels = profile(lambda: target.add_(rhs), target[0, 0, 0])
    assert torch.equal(actual, expected)
    assert len(kernels) == 1 and "dvm::gpu::dvm_vm_gpu(" in kernels[0]


def check_gelu_training(packed):
    x = torch.randn(3, 5, 128, device="cuda", requires_grad=True)
    g = torch.randn_like(x)

    def run():
        h = .5 * x
        t = torch.tanh(math.sqrt(2 / math.pi) * (x + .044715 * torch.pow(x, 3.)))
        u = 1. + t
        y = h * u
        torch_dvm.flush()
        dx, = torch.autograd.grad(y, x, g)
        return h, t, u, y, dx

    expected = run()
    actual, kernels = profile(run, x)
    assert torch_dvm.stats()["graph_sizes"] == {8: 1, 11: 1}
    assert len(kernels) == 2 and all("dvm_vm_gpu" in k for k in kernels)
    # Backward has five live values, exceeding the packed VM's four registers.
    assert ("dvm_vm_gpu_packed_code" in kernels[0]) == packed
    assert "dvm::gpu::dvm_vm_gpu(" in kernels[1]
    for got, want in zip(actual, expected):
        assert torch.equal(got.view(torch.int32), want.view(torch.int32))


def check_scalar_fma(packed):
    x, y = [torch.randn(1024, device="cuda") for _ in range(2)]

    def run():
        scaled = (x * .75).add(y, alpha=.1).sub(x, alpha=.3)
        return scaled, torch.ops.aten.tanh_backward.default(scaled, y)

    expected = run()
    actual, kernels = profile(run, x)
    assert len(kernels) == 1 and "dvm_vm_gpu" in kernels[0]
    assert ("dvm_vm_gpu_packed_code" in kernels[0]) == packed
    for got, want in zip(actual, expected):
        assert torch.equal(got.view(torch.int32), want.view(torch.int32))


def check_transposed_add():
    for dtype, batch, spatial in ((torch.float32, 2, (512, 512)), (torch.float16, 1, (512, 512)),
                                   (torch.float32, 1, (262144,))):
        target = torch.randn(2, 8, *spatial, dtype=dtype, device="cuda")
        source = torch.randn(batch, *spatial, 8, device="cuda")
        rhs = source.movedim(-1, 1)
        same_shape_dense = source.view(rhs.shape)
        expected = target.clone().add_(rhs)
        with torch.no_grad():
            version = target._version
            actual, kernels = profile(lambda: target.add_(rhs), target.flatten()[:32])
        assert actual is target and target._version == version + 1
        assert torch.equal(actual, expected)
        assert len(kernels) == 1 and "dvm_vm_gpu_transposed_binary" in kernels[0], kernels
        source.data.neg_()
        expected.add_(rhs)
        with fused():
            target.add_(rhs)
            dense_read = same_shape_dense * 2
        assert torch.equal(target, expected)
        assert torch.equal(dense_read, same_shape_dense * 2)


def run_cases(setting):
    torch_dvm.disable()
    with torch.cuda.stream(torch.cuda.Stream()):
        check_scalar_fma(setting != "0")
        check_transposed_add()
        if setting == "1":
            return
        check_gelu_training(setting != "0")
        if setting == "0":
            check_case("full", False)
            return
        for case in ("full", "packed_tail", "column_store", "final_only", "five_outputs", "inplace", "scalar_store",
                     "odd_width", "short_tail", "ragged_outputs", "middle_broadcast", "offset"):
            check_case(case, True)
        for case in ("fanout", "register_pressure", "long_chain", "half"):
            check_case(case, False)
        check_partial_overlap()


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@CUDA
@pytest.mark.parametrize("setting", [
    pytest.param(None, id="default"),
    pytest.param("0", id="off"),
    pytest.param("1", id="on"),
])
def test_pointwise_backend(setting):
    # The backend reads this process-wide setting on first use.
    if setting is None and "DVM_GPU_POINTWISE" not in os.environ:
        run_cases(None)
    else:
        env = os.environ.copy()
        if setting is None:
            env.pop("DVM_GPU_POINTWISE", None)
        else:
            env["DVM_GPU_POINTWISE"] = setting
        subprocess.run([sys.executable, __file__], env=env, check=True)


if __name__ == "__main__":
    run_cases(os.environ.get("DVM_GPU_POINTWISE"))
