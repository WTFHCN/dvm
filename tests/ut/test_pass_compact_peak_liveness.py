# Copyright 2024 Huawei Technologies Co., Ltd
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

import pytest
import numpy as np
from dvm.tester import Tester
from tests.mark_utils import arg_mark


def read_peaks(capfd):
    lines = capfd.readouterr().out.splitlines()
    return [int(line.split()[-1]) for line in lines if line.startswith("peak live:")]


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("nodes, expected", [(24, [4, 3]), (25, [4, 4])])
def test_compute_node_limit(capfd, nodes, expected):
    t = Tester()
    data = np.arange(-16, 16, dtype=np.float32).reshape(2, 16)
    x = t.load(data)
    # Sharing a Load with a large component must not affect the DP limit.
    z = x
    for _ in range(33):
        z = t.abs(z)
    t.store_expect(z, np.abs(data), eps=0)

    weights = np.ones((1, 16), dtype=np.float32)
    weight = t.broadcast(t.load(weights), list(data.shape))
    y = t.mul(t.add(t.abs(x), t.mul(x, x)), weight)
    y = t.add(y, y)
    for _ in range(nodes - 6):
        y = t.abs(y)
    t.store_expect(y, 2 * (np.abs(data) + data * data) * weights, eps=0)
    t.set_passes("PrintPeakLive", "CompactPeakLiveness", "PrintPeakLive")
    assert t.run_check()
    assert read_peaks(capfd) == expected


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('ktype', ["vector", "vector:dyn"])
def test_elemwise_1(capfd, ktype):
    t = Tester(ktype)
    a = np.full([128, 32], 2, np.float16)
    x0 = t.load(a)
    x1 = t.exp(x0)
    x2 = t.log(x1)
    x3 = t.add(x2, x0)
    x4 = t.add(x2, x1)
    x5 = t.sqrt(x4)
    x6 = t.exp(x4)
    x7 = t.abs(x4)
    x8 = t.add(x2, x0)
    x9 = t.add(x3, x5)
    x10 = t.sqrt(x3)
    t.store(x6)
    t.store(x7)
    t.store(x8)
    t.store(x9)
    t.store(x10)
    t.set_passes("PrintPeakLive", "CompactPeakLiveness", "PrintPeakLive")
    assert t.run_check()
    before, after = read_peaks(capfd)
    assert after < before


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_elemwise_2(capfd):
    t = Tester()
    a = np.full([128, 32], 23, np.float16)
    x0 = t.load(a)
    x1 = t.log(x0)
    x2 = t.log(x1)
    x3 = t.log(x2)
    x4 = t.add(x2, x3)
    x5 = t.log(x2)
    x6 = t.add(x2, x0)
    x7 = t.log(x1)
    x8 = t.add(x2, x5)
    x9 = t.add(x3, x4)
    x10 = t.log(x6)
    t.store(x7)
    t.store(x8)
    t.store(x9)
    t.store(x10)
    t.set_passes("PrintPeakLive", "CompactPeakLiveness", "PrintPeakLive")
    assert t.run_check()
    before, after = read_peaks(capfd)
    assert after < before


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_select():
    t = Tester()
    a = np.full([128, 32], 23, np.float16)
    a[:, ::2] = 0.5
    x0 = t.load(a)
    x1 = t.log(x0)
    x2 = t.abs(x0)
    x3 = t.add(x1, x2)
    x4 = t.greater(x3, x2)
    x6 = t.cast(x1, "float32")
    x7 = t.cast(x3, "float32")
    x8 = t.add(x6, x7)
    x5 = t.select(x4, x2, x3)
    log_a = np.log(a)
    abs_a = np.abs(a)
    sum_a = log_a + abs_a
    t.store_expect(x5, np.where(sum_a > abs_a, abs_a, sum_a))
    t.store_expect(x8, np.add(log_a, sum_a, dtype=np.float32))
    t.set_passes("CompactPeakLiveness")
    assert t.run_check()
