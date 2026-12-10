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
]


pytestmark = [
    pytest.mark.platform_ascend950, pytest.mark.level0, pytest.mark.onecard, pytest.mark.essential, pytest.mark.mix,
    pytest.mark.skipif(dvm.Device.arch() != 'AscendC310', reason="C310 native Conv2DV2"),
]


@pytest.fixture(scope="module", autouse=True)
def require_conv2d_build():
    k = Tester("mix")
    x = k.load([1, 6, 6, 16], "float16")
    weight = k.load([3, 3, 16, 16], "float16")
    try:
        k.conv2d(x, weight)
    except RuntimeError as exc:
        if "requires DVM built with" in str(exc):
            pytest.skip(str(exc))
        raise


def reference(x, weight, residual, pad):
    padded = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0))).astype(np.float32)
    _, ho, wo, _ = residual.shape
    acc = np.zeros(residual.shape, dtype=np.float32)
    for h in range(3):
        for w in range(3):
            acc += padded[:, h:h + ho, w:w + wo] @ weight[h, w].astype(np.float32)
    return np.maximum(acc.astype(np.float16) + residual, np.float16(0))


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
    store = kernel.store_expect(out, expected)
    kernel.codegen()
    das = kernel.das()
    assert f"Conv2D.NHWC.HWCN key={key}" in das
    assert 'cc_ub_set=1' in das
    kernel.run()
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
    store = kernel.store_expect(kernel.add(conv, kernel.load(residual)), np.zeros_like(residual))
    kernel.run()
    # 1 + 2^-11 rounds to 1 in FP16 before the residual subtraction.
    np.testing.assert_array_equal(kernel.output(store), np.zeros_like(residual))


def test_conv2d_rejects_unfused_store():
    kernel = Tester("mix")
    x = kernel.load(np.zeros((1, 6, 6, 16), dtype=np.float16))
    weight = kernel.load(np.zeros((3, 3, 16, 16), dtype=np.float16))
    kernel.store(kernel.conv2d(x, weight))
    with pytest.raises(RuntimeError, match="fused pointwise consumer"):
        kernel.codegen()


def test_conv2d_rejects_unsupported_key():
    kernel = Tester("mix")
    x = kernel.load(np.ones((1, 8, 8, 1), dtype=np.float16))
    weight = kernel.load(np.ones((3, 3, 1, 1), dtype=np.float16))
    kernel.store(kernel.maximum(kernel.conv2d(x, weight, padding=1), 0.0))
    with pytest.raises(RuntimeError, match="unsupported CANN Conv2DV2 tiling key"):
        kernel.codegen()


def test_conv2d_rejects_multiple_output_tiles_per_core():
    kernel = Tester("mix")
    x = kernel.load([1, 224, 224, 64], "float16")
    weight = kernel.load([3, 3, 64, 64], "float16")
    kernel.store(kernel.maximum(kernel.conv2d(x, weight, padding=1), 0.0))
    with pytest.raises(RuntimeError, match="one complete output tile per Cube core"):
        kernel.codegen()


def test_conv2d_rejects_broadcast_residual():
    kernel = Tester("mix")
    x = kernel.load(np.zeros((1, 6, 6, 16), dtype=np.float16))
    weight = kernel.load(np.zeros((3, 3, 16, 16), dtype=np.float16))
    conv = kernel.conv2d(x, weight)
    bias = kernel.load(np.zeros((1, 1, 1, 16), dtype=np.float16))
    kernel.store(kernel.add(conv, bias))
    with pytest.raises(RuntimeError, match="match the output shape"):
        kernel.codegen()
