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

"""Fuse NCHW Conv2D, channel bias, a residual add and ReLU in a static C310 Mix kernel."""

import numpy as np
import dvm


CHANNELS = 64
FEATURE_SHAPE = (2, CHANNELS, 224, 224)  # NCHW
WEIGHT_SHAPE = (CHANNELS, CHANNELS, 3, 3)  # OIHW
BIAS_SHAPE = (1, CHANNELS, 1, 1)


@dvm.kernel(ktype="mix", dynamic=False)
def conv2d_add_relu(k, x, weight, bias, residual):
    x = k.load(x, dvm.float16, FEATURE_SHAPE)
    weight = k.load(weight, dvm.float16, WEIGHT_SHAPE)
    conv = k.conv2d(x, weight, padding=1, nchw=True)
    value = k.add(conv, k.load(bias, dvm.float16, BIAS_SHAPE))
    value = k.add(value, k.load(residual, dvm.float16, FEATURE_SHAPE))
    return k.store(k.maximum(value, 0.0))


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    x = rng.integers(-8, 9, FEATURE_SHAPE).astype(np.float16) / np.float16(4)
    residual = rng.integers(-8, 9, FEATURE_SHAPE).astype(np.float16) / np.float16(4)
    bias = rng.integers(-8, 9, BIAS_SHAPE).astype(np.float16) / np.float16(4)

    # Subtract the pixel above from the pixel below, independently in each channel.
    weight = np.zeros(WEIGHT_SHAPE, dtype=np.float16)
    weight[:, :, 0, 1] = -np.eye(CHANNELS, dtype=np.float16)
    weight[:, :, 2, 1] = np.eye(CHANNELS, dtype=np.float16)
    padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (0, 0)))
    expected = np.maximum(padded[:, :, 2:] - padded[:, :, :-2] + bias + residual, np.float16(0))
    out = conv2d_add_relu(x, weight, bias, residual)
    np.testing.assert_array_equal(out, expected)
    print(f"Conv2D + Bias + Add + ReLU passed for {out.shape} ({out.size:,} FP16 values)")
