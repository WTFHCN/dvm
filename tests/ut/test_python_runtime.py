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

import dvm
import numpy as np
import pytest
from dvm.tester import Tester
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("ktype", ["split", "split:unify_ws", "vector"])
def test_dynamic_jit_call_cleanup(ktype, monkeypatch):
    reset = dvm.PyKernel.reset
    resets = []

    def track_reset(kernel):
        reset(kernel)
        resets.append(kernel)

    monkeypatch.setattr(dvm.PyKernel, "reset", track_reset)

    @dvm.kernel(ktype)
    def add_and_sum(k, a):
        x = k.load(a, dvm.float32)
        y = k.add(x, 1.0)
        return k.store(y), k.store(k.sum(y, [0], True))

    a = np.ones((4, 32), dtype=np.float32)
    first, first_sum = add_and_sum(a)
    np.testing.assert_array_equal(first, a + 1)
    np.testing.assert_array_equal(first_sum, (a + 1).sum(axis=0, keepdims=True))

    b = np.full((8, 64), 3.0, dtype=np.float32)
    second, second_sum = add_and_sum(b)
    np.testing.assert_array_equal(second, b + 1)
    np.testing.assert_array_equal(second_sum, (b + 1).sum(axis=0, keepdims=True))
    np.testing.assert_array_equal(first, a + 1)
    np.testing.assert_array_equal(first_sum, (a + 1).sum(axis=0, keepdims=True))
    assert resets == [add_and_sum, add_and_sum]


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_dynamic_jit_cleanup_on_python_exception(monkeypatch):
    reset = dvm.PyKernel.reset
    resets = []

    def track_reset(kernel):
        reset(kernel)
        resets.append(kernel)

    monkeypatch.setattr(dvm.PyKernel, "reset", track_reset)

    @dvm.kernel
    def add(k, a):
        return k.store(k.add(k.load(a, dvm.float32), 1.0))

    def fail_before_launch():
        raise RuntimeError("test callback failed")

    a = np.ones((4, 32), dtype=np.float32)
    with monkeypatch.context() as m:
        m.setattr(add, "run", fail_before_launch)
        with pytest.raises(RuntimeError, match="test callback failed"):
            add(a)
    np.testing.assert_array_equal(add(a), a + 1)
    assert resets == [add, add]


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_kernel_runtime_memory_ownership():
    a = np.ones((4, 32), dtype=np.float32)
    existing = Tester("vector")
    x = existing.load(a)
    out = existing.store(existing.add(x, 2.0))
    existing.run()

    @dvm.kernel
    def add(k, v):
        return k.store(k.add(k.load(v, dvm.float32), 1.0))

    np.testing.assert_array_equal(add(a), a + 1)
    del add
    np.testing.assert_array_equal(existing.output(out), a + 2)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_static_io_refresh_with_registered_output():
    a = np.ones((4, 32), dtype=np.float32)
    kernel = Tester("vector")
    x = kernel.load(a)
    out = kernel.store(kernel.add(x, 1.0))
    host_out = np.zeros_like(a)
    kernel.set_output(out, host_out)
    kernel.clear_store_memory(out)
    kernel.run()
    np.testing.assert_array_equal(kernel.output(out), a + 1)

    kernel.release_io()
    b = np.full_like(a, 3.0)
    kernel.input(x, b)
    kernel.run()
    np.testing.assert_array_equal(kernel.output(out), b + 1)
    np.testing.assert_array_equal(host_out, b + 1)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_io_handle_alias():
    a = np.ones((4, 32), dtype=np.float32)
    kernel = Tester("vector")
    x = kernel.load([4, 32], "float32")
    alias = kernel.cast(x, "float32")
    out = kernel.store(kernel.add(alias, 1.0))
    kernel.input(alias, a)
    kernel.run()
    np.testing.assert_array_equal(kernel.output(out), a + 1)
