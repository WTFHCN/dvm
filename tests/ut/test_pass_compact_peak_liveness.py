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


def assert_liveness_compacked(capfd):
    captured, _ = capfd.readouterr()
    lines = captured.split('\n')
    peak_live_before = int(lines[0][11:])
    peak_live_after = int(lines[1][11:])
    assert (peak_live_after < peak_live_before)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("producer", ["cast", "add"])
def test_compact_independent_branches(capfd, producer):
    t = Tester()
    x_data = np.arange(-8, 8, dtype=np.float32)
    weights = np.arange(1, 17, dtype=np.float16 if producer == "cast" else np.float32)
    x = t.load(x_data)
    w = t.load(weights)
    if producer == "cast":
        weight = t.cast(w, "float32")
    else:
        weight = t.add(w, w)
        weights = weights + weights
    value = t.add(t.abs(x), t.mul(x, x))
    t.store_expect(t.mul(value, weight), (np.abs(x_data) + x_data * x_data) * weights, eps=0)
    t.set_passes("PrintPeakLive", "CompactPeakLiveness", "PrintPeakLive")
    assert t.run_check()
    assert_liveness_compacked(capfd)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("nodes, expected", [(23, 6), (24, 6), (25, 7)])
def test_compute_node_limit(capfd, nodes, expected):
    t = Tester()
    data = np.arange(-16, 16, dtype=np.float32).reshape(2, 16)
    weights = np.ones((1, 16), dtype=np.float32)
    x = t.load(data)
    weight = t.broadcast(t.load(weights), list(data.shape))
    y = t.mul(t.add(t.abs(x), t.mul(x, x)), weight)
    # Only the compute nodes count. The two loads and the store are extra.
    y = t.add(y, y)
    for _ in range(nodes - 6):
        y = t.abs(y)
    t.store_expect(y, 2 * (np.abs(data) + data * data) * weights, eps=0)
    t.set_passes("PrintPeakLive", "CompactPeakLiveness", "PrintPeakLive")
    assert t.run_check()
    peaks = [int(line.split()[-1]) for line in capfd.readouterr().out.splitlines() if line.startswith("peak live:")]
    assert peaks == [7, expected]


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("shared_peak", [False, True])
def test_component_peak_budget(shared_peak):
    t = Tester()
    data = np.arange(-4, 4, dtype=np.float32)
    x = t.load(data)
    a = t.abs(x)
    b = t.add(a, x)
    # This branch has two optima (dynamic peak, total): (3, 17) or (4, 16).
    square = t.mul(b, b)
    b_ref = np.abs(data) + data
    t.store_expect(t.abs(square), b_ref * b_ref, eps=0)
    diff = t.sub(b, x)
    t.store_expect(t.add(a, t.add(a, diff)), 3 * np.abs(data), eps=0)
    if shared_peak:
        # A balanced tree forces a peak of four regardless of the first branch.
        left = t.add(t.abs(x), t.abs(x))
        right = t.add(t.abs(x), t.abs(x))
        t.store_expect(t.abs(t.add(left, right)), 4 * np.abs(data), eps=0)
    t.set_passes("CompactPeakLiveness")
    assert t.run_check()
    graph = t.dump()
    assert (graph.index("Sub(") < graph.index("Mul(")) == shared_peak


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_cast_with_two_consumers():
    t = Tester()
    weights = np.arange(-8, 8, dtype=np.float16)
    x_data = np.arange(16, dtype=np.float32)
    x = t.load(x_data)
    weight = t.cast(t.load(weights), "float32")
    t.store_expect(t.add(weight, x), weights + x_data, eps=0)
    t.store_expect(t.mul(weight, weight), np.square(weights), eps=0)
    t.set_passes("CompactPeakLiveness")
    assert t.run_check()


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
    assert (t.run_check())
    assert_liveness_compacked(capfd)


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
    assert (t.run_check())
    assert_liveness_compacked(capfd)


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
    assert (t.run_check())
