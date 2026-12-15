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
# ============================================================================

import numpy as np
import pytest

import dvm
from dvm.tester import Tester


CASES = [
    (1, 6, 6, 16, 16, 0, 256),
    (2, 9, 11, 16, 32, 1, 256),
    (1, 19, 21, 17, 31, 1, 256),
    (1, 7, 13, 17, 1, 1, 256),
    (1, 56, 56, 64, 64, 1, 448),
    (4, 64, 64, 128, 128, 1, 448),
    (2, 128, 128, 64, 64, 1, 448),
    (1, 160, 160, 64, 64, 1, 448),
    (1, 224, 224, 64, 64, 1, 448),
]


pytestmark = [
    pytest.mark.platform_ascend950, pytest.mark.level0, pytest.mark.onecard, pytest.mark.essential, pytest.mark.mix,
    pytest.mark.skipif(dvm.Device.arch() != 'AscendC310', reason="C310 native Conv2DV2"),
]


def reference(x, weight, residual, pad, bias=None):
    padded = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0))).astype(np.float32)
    _, ho, wo, _ = residual.shape
    acc = np.zeros(residual.shape, dtype=np.float32)
    for h in range(3):
        for w in range(3):
            acc += padded[:, h:h + ho, w:w + wo] @ weight[h, w].astype(np.float32)
    value = acc.astype(np.float16)
    if bias is not None:
        value += bias
    return np.maximum(value + residual, np.float16(0))


@pytest.mark.parametrize("batch,h,w,ci,co,pad,key", CASES)
def test_conv2d_residual_relu(batch, h, w, ci, co, pad, key):
    rng = np.random.default_rng(42)

    def sample(shape):
        return rng.integers(-4, 5, shape).astype(np.float16) / np.float16(8)

    x = sample((batch, h, w, ci))
    weight = sample((3, 3, ci, co))
    residual = sample((batch, h + 2 * pad - 2, w + 2 * pad - 2, co))
    expected = reference(x, weight, residual, pad)
    kernel = Tester("mix")
    conv = kernel.conv2d(kernel.load(x), kernel.load(weight), padding=pad)
    out = kernel.maximum(kernel.add(conv, kernel.load(residual)), 0.0)
    store = kernel.store(out)
    kernel.run()
    das = kernel.das()
    assert f"Conv2D.NHWC.HWCN key={key}" in das
    assert 'cc_ub_set=1' in das
    np.testing.assert_array_equal(kernel.output(store), expected)


def test_conv2d_rounds_before_residual():
    kernel = Tester("mix")
    x = np.zeros((1, 6, 6, 16), dtype=np.float16)
    x[..., 0] = 1
    x[..., 1] = 2 ** -11
    weight = np.zeros((3, 3, 16, 16), dtype=np.float16)
    weight[1, 1, :2, :] = 1
    residual = -np.ones((1, 4, 4, 16), dtype=np.float16)
    conv = kernel.conv2d(kernel.load(x), kernel.load(weight))
    store = kernel.store(kernel.add(conv, kernel.load(residual)))
    kernel.run()
    # 1 + 2^-11 rounds to 1 in FP16 before the residual subtraction.
    np.testing.assert_array_equal(kernel.output(store), np.zeros_like(residual))


def test_conv2d_rejects_unfused_store():
    kernel = Tester("mix")
    x = kernel.load([1, 6, 6, 16], "float16")
    weight = kernel.load([3, 3, 16, 16], "float16")
    kernel.store(kernel.conv2d(x, weight))
    with pytest.raises(RuntimeError, match="fused pointwise consumer"):
        kernel.codegen()


def test_conv2d_rejects_unsupported_key():
    kernel = Tester("mix")
    x = kernel.load([1, 8, 8, 1], "float16")
    weight = kernel.load([3, 3, 1, 1], "float16")
    kernel.store(kernel.maximum(kernel.conv2d(x, weight, padding=1), 0.0))
    with pytest.raises(RuntimeError, match="unsupported CANN Conv2DV2 tiling key"):
        kernel.codegen()


@pytest.mark.parametrize("nchw", [False, True])
@pytest.mark.parametrize("batch,h,w,ci,co,pad", [
    (1, 3, 3, 16, 33, 0),       # A single output pixel with no broadcast
    (2, 19, 21, 17, 31, 1),     # Partial channel and spatial tiles
    (4, 56, 56, 64, 64, 1),     # AIV split inside a 16-row block
    (32, 7, 7, 64, 128, 0),     # Reuse the channel vector across batches
    (1, 28, 28, 512, 512, 1),   # NCHW AL1 ping-pong (key 466)
    (1, 224, 224, 64, 64, 1),   # Multiple spatial tiles per core
])
def test_conv2d_channel_bias(batch, h, w, ci, co, pad, nchw):
    rng = np.random.default_rng(23)

    def sample(shape):
        return rng.integers(-4, 5, shape).astype(np.float16) / np.float16(8)

    x = sample((batch, h, w, ci))
    weight = sample((3, 3, ci, co))
    bias = sample((co,))
    residual = sample((batch, h + 2 * pad - 2, w + 2 * pad - 2, co))
    expected = reference(x, weight, residual, pad, bias)
    if nchw:
        x = x.transpose(0, 3, 1, 2).copy()
        weight = weight.transpose(3, 2, 0, 1).copy()
        bias = bias.reshape(1, co, 1, 1)
        residual = residual.transpose(0, 3, 1, 2).copy()
        expected = expected.transpose(0, 3, 1, 2)
    elif batch == 1:
        bias = bias.reshape(1, 1, 1, co)

    kernel = Tester("mix")
    conv = kernel.conv2d(kernel.load(x), kernel.load(weight), padding=pad, nchw=nchw)
    value = kernel.add(conv, kernel.load(bias))
    store = kernel.store(kernel.maximum(kernel.add(value, kernel.load(residual)), 0.0))
    kernel.run()
    das = kernel.das()
    assert ("Conv2D.NCHW.OIHW" if nchw else "Conv2D.NHWC.HWCN") in das
    assert "cc_ub_set=1" in das
    np.testing.assert_array_equal(kernel.output(store), expected)


def test_conv2d_rejects_spatial_broadcast():
    kernel = Tester("mix")
    x = kernel.load([1, 6, 6, 16], "float16")
    weight = kernel.load([3, 3, 16, 16], "float16")
    conv = kernel.conv2d(x, weight)
    spatial = kernel.load([1, 4, 4, 1], "float16")
    kernel.store(kernel.add(conv, spatial))
    with pytest.raises(RuntimeError, match="match the output shape or be a channel bias"):
        kernel.codegen()
