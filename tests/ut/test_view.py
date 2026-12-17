# Copyright 2025 Huawei Technologies Co., Ltd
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
import dvm
from dvm.tester import Tester
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_view_bytecode_reservation():
    t = Tester('vector', use_pass_opt=True)
    for channels in range(1024, 864, -32):
        data = np.random.normal(0, 0.2, (4, channels, 7, 7)).astype(np.float32)
        stride = [channels * 49, 49, 7, 1]
        x = t.view_load([4, 32, 7, 7], stride, data)
        expected = np.zeros_like(data)
        expected[:, :32] = data[:, :32]
        t.view_store_expect(x, stride, expected)
    assert t.run_check()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("in_shape, slice_shape, tile_depth, tile_tail", [
    ([30, 1000], [20, 500], 0, 0),
    ([30, 500], [20, 200], 1, 7),  # tile 1 with tail
    ([30, 4000], [20, 3000], 2, 3),  # tile 2
    ([43, 1000], [40, 500], 1, 40),  # tile 1 not tail
])
def test_slice_2d(in_shape, slice_shape, tile_depth, tile_tail):
    t = Tester()
    a = np.random.normal(0, 1, in_shape).astype(np.float32)
    x = t.view_load(slice_shape, [in_shape[1], 1], a)
    y = t.add(x, 0.1)
    t.store_expect(y, a[0:slice_shape[0], 0:slice_shape[1]] + 0.1)
    if tile_depth == 1:
        t.tile(1, 1, tile_tail)
    elif tile_depth == 2:
        t.tile(1, 1, slice_shape[0])
        t.tile(0, 0, tile_tail)
    else:
        pass
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("in_shape, slice_shape, tile_depth, tile_tail", [
    ([24, 20, 100], [20, 10, 60], 1, 10),  # tile 1
    ([24, 20, 1000], [20, 10, 600], 2, 5),  # tile 2
    ([24, 20, 1000], [20, 10, 600], 3, 3),  # tile 3
    ([24, 20, 1000], [20, 20, 600], 3, 3),  # tile continuous
    ([24, 20, 64], [20, 15, 64], 1, 20),  # loop continuous
    ([24, 15, 64], [20, 15, 64], 1, 20),  #
    ([200, 20, 100], [200, 20, 30], 1, 11),  # tail fold
    ([200, 20, 60], [200, 10, 30], 0, 0),  # fold prop
    ([200, 20, 20], [200, 10, 20], 0, 0),  # align prop
])
def test_slice_3d(in_shape, slice_shape, tile_depth, tile_tail):
    t = Tester()
    a = np.random.normal(0, 1, in_shape).astype(np.float32)
    x = t.view_load(slice_shape, [in_shape[1] * in_shape[2], in_shape[2], 1], a)
    y = t.add(x, 0.1)
    t.store_expect(y, a[0:slice_shape[0], 0:slice_shape[1], 0:slice_shape[2]] + 0.1)
    if tile_depth == 1:
        t.tile(2, 2, tile_tail)
    elif tile_depth == 2:
        t.tile(2, 2, slice_shape[0])
        t.tile(1, 1, tile_tail)
    elif tile_depth == 3:
        t.tile(2, 2, slice_shape[0])
        t.tile(1, 1, slice_shape[1])
        t.tile(0, 0, tile_tail)
    else:
        pass
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_slice_loop_2d():
    t = Tester()
    in_shape = [4, 4, 5, 3, 16]
    slice_shape = [3, 2, 3, 2, 12]
    a = np.random.normal(0, 1, in_shape).astype(np.float32)
    x = t.view_load(slice_shape, [16 * 3 * 5 * 4, 16 * 3 * 5, 16 * 3, 16, 1], a)
    y = t.add(x, 0.1)
    t.store_expect(y, a[0:slice_shape[0], 0:slice_shape[1], 0:slice_shape[2], 0:slice_shape[3], 0:slice_shape[4]] + 0.1)
    t.tile(4, 4, 3)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_slice_loop_3d():
    t = Tester()
    in_shape = [4, 4, 4, 5, 6, 16]
    s_shape = [3, 2, 3, 4, 5, 12]
    a = np.random.normal(0, 1, in_shape).astype(np.float32)
    x = t.view_load(s_shape, [16 * 6 * 5 * 4 * 4, 16 * 6 * 5 * 4, 16 * 6 * 5, 16 * 6, 16, 1], a)
    y = t.add(x, 0.1)
    t.store_expect(y, a[0:s_shape[0], 0:s_shape[1], 0:s_shape[2], 0:s_shape[3], 0:s_shape[4], 0:s_shape[5]] + 0.1)
    t.tile(5, 5, 3)
    assert (t.run_check())

@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_slice_dim_fold():
    t = Tester()
    in_shape = [4, 2, 64, 96]
    s_shape = [4, 2, 64, 64]
    a = np.random.normal(0, 1, in_shape).astype(np.float32)
    x = t.view_load(s_shape, [12288, 6144, 96, 1], a)
    y = t.add(x, 0.1)
    t.store_expect(y, a[:, :, :, 0:64] + 0.1)
    t.tile(3, 3, 4)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_slice_dim_x():
    t = Tester()
    a = np.random.normal(0, 1, [100, 2048]).astype(np.float32)
    x = t.view_load([100, 200], [2048, 10], a)
    y = t.add(x, 0.1)
    t.store_expect(y, a[:, 0:2000:10] + 0.1)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_slice_dim_x_fp16_ws_reserve():
    t = Tester()
    a = np.random.normal(0, 1, [4096, 20000]).astype(np.float16)
    x = t.view_load([4096, 10000], [20000, 2], a)
    y = t.add(x, 0.1)
    t.store_expect(y, a[:, 0:20000:2] + 0.1)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_slice_dim_x_lead_1():
    t = Tester()
    a = np.random.normal(0, 1, [100, 2048, 1]).astype(np.float16)
    x = t.view_load([100, 199, 1], [2048, 10, 1], a)
    y = t.add(x, 0.1)
    t.store_expect(y, a[:, 0:1990:10, :] + 0.1)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("stride_elem", [2, 3, 4, 5, 6, 7, 8])
def test_slice_dim_x_stride(stride_elem):
    t = Tester()
    shape = [8, 64]
    in_shape = [shape[0], shape[1] * stride_elem]
    row = ((np.arange(in_shape[0], dtype=np.float32) % 251) * 0.01).astype(np.float16)
    col = ((np.arange(in_shape[1], dtype=np.float32) % 257) * 0.001).astype(np.float16)
    a = (row[:, None] + col[None, :]).astype(np.float16, copy=False)
    x = t.view_load(shape, [in_shape[1], stride_elem], a)
    y = t.add(x, 0.5)
    t.store_expect(y, a[:, 0:shape[1] * stride_elem:stride_elem] + 0.5)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b', 'platform_gpu'],
          level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("shape, dim0, dim1", [
    ([8, 30, 512], 0, 1),
    ([8, 6, 20, 64], 1, 2),
    ([8, 6, 20, 64], 0, 2),
    ([1024, 512], 0, 1),
])
def test_transpose(shape, dim0, dim1):
    t = Tester()
    a = np.random.normal(0, 1, shape).astype(np.float32)
    stride = [1] * len(shape)
    for i in range(len(shape) - 1, 0, -1):
        stride[i - 1] = stride[i] * shape[i]
    shape[dim0], shape[dim1] = shape[dim1], shape[dim0]
    stride[dim0], stride[dim1] = stride[dim1], stride[dim0]
    x = t.view_load(shape, stride, a)
    y = t.add(x, 0.1)
    t.store_expect(y, np.swapaxes(a, dim0, dim1) + 0.1)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("shape, new_shape", [
    ([1, 10, 64], [40, 10, 64]),
    ([1, 1, 64], [40, 10, 64]),
    ([1, 3, 1, 64], [5, 3, 10, 64]),
    ([8, 1, 1, 1], [8, 3, 10, 64]), # lead broadcast
])
def test_broadcast(shape, new_shape):
    t = Tester()
    a = np.random.normal(0, 1, shape).astype(np.float32)
    stride = [1] * len(shape)
    cur_stride = 1
    for i in range(len(shape) - 1, -1, -1):
        stride[i] = 0 if shape[i] != new_shape[i] else cur_stride
        cur_stride *= shape[i]
    x = t.view_load(new_shape, stride, a)
    y = t.add(x, 0.1)
    t.store_expect(y, np.broadcast_to(a, new_shape) + 0.1)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_broadcast_tiling():
    t = Tester()
    shape, sshape, bshape = [1, 10, 1, 20, 8, 32], [1, 6, 1, 18, 7, 32], [4, 6, 8, 18, 7, 32]
    a = np.random.normal(0, 1, shape).astype(np.float32)
    b = np.random.normal(0, 1, bshape).astype(np.float32)
    stride = [1] * len(shape)
    for i in range(len(shape) - 1, 0, -1):
        stride[i - 1] = stride[i] * shape[i]
    x = t.view_load(sshape, stride, a)
    y = t.load(b)
    z = t.add(x, y)
    t.store_expect(z, a[:, :6, :, :18, :7, :] + b)
    t.tile(5, 5, 4)
    t.tile(4, 4, 6)
    t.tile(3, 3, 8)
    t.tile(2, 2, 9)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_view_lead_tiled():
    t = Tester()
    a = np.random.normal(0, 0.1, [32, 1, 1, 1]).astype(np.float32)
    b = np.random.normal(0, 0.1, [16, 10, 1, 4000]).astype(np.float32)
    x0 = t.view_load([16, 1, 1, 1], [2, 1, 1, 1], a)
    x1 = t.load(b)
    x2 = t.add(x0, x1)
    t.store_expect(x2, a[::2, :, :, :] + b)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("shape, split_dim, split_num, split_idx", [
    ([40, 100, 64], 1, 5, 3),
    ([40, 1000], 1, 5, 0),
])
def test_split(shape, split_dim, split_num, split_idx):
    t = Tester()
    a = np.random.normal(0, 1, shape).astype(np.float32)
    new_shape = [1] * len(shape)
    split_size = int(shape[split_dim] // split_num)
    for i in range(len(shape) - 1, -1, -1):
        new_shape[i] = shape[i] if i != split_dim else split_size
    stride = [1] * len(shape)
    for i in range(len(shape) - 1, 0, -1):
        stride[i - 1] = shape[i] * stride[i]
    offset = split_idx * split_size * stride[split_dim]
    x = t.view_load(new_shape, stride, a, offset)
    y = t.add(x, 0.1)
    t.store_expect(y, np.split(a, split_num, split_dim)[split_idx] + 0.1)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("slice_shape, in_shape, broadcast_shape", [
    ([3, 30, 100], [3, 60, 200], [4, 3, 30, 100]),  # ext broadcast
    ([4, 1, 512], [6, 2, 512], [4, 8, 512]),  # inner broadcat
])
def test_view_load_broadcast_3d(slice_shape, in_shape, broadcast_shape):
    t = Tester()
    a = np.random.normal(0, 1, in_shape).astype(np.float32)
    x0 = t.view_load(slice_shape, [in_shape[1] * in_shape[2], in_shape[2], 1], a)
    x1 = t.add(x0, 0.1)
    b = np.random.normal(0, 1, broadcast_shape).astype(np.float32)
    x2 = t.add(x1, t.load(b))
    t.store_expect(x2, a[:slice_shape[0], :slice_shape[1], :slice_shape[2]] + 0.1 + b)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_view_load_broadcast_data_cache():
    t = Tester()
    a = np.random.normal(0, 1, [4, 512]).astype(np.float32)
    x0 = t.view_load([4, 5, 500, 512], [512, 0, 0, 1], a)
    t.store_expect(x0, a[:, None, None, :])
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_view_load_x_broadcast_data_cache():
    t = Tester()
    a = np.random.normal(0, 1, [4, 512]).astype(np.float32)
    x0 = t.view_load([4, 5, 500, 128], [512, 0, 0, 4], a)
    t.store_expect(x0, a[:, None, None, :512:4])
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("out_shape, slice_shape, tile_depth, tile_tail", [
    ([30, 1000], [20, 500], 0, 0),
    ([30, 500], [20, 200], 1, 7),  # tile 1 with tail
    ([30, 4000], [20, 3000], 2, 3),  # tile 2
    ([43, 1000], [40, 500], 1, 40),  # tile 1 not tail
])
def test_view_store_2d(out_shape, slice_shape, tile_depth, tile_tail):
    t = Tester()
    a = np.random.normal(0, 1, slice_shape).astype(np.float32)
    x = t.load(a)
    y = t.add(x, 0.1)
    e = np.full(out_shape, 0.0, np.float32)
    e[:slice_shape[0], :slice_shape[1]] = a + 0.1
    t.view_store_expect(y, [out_shape[1], 1], e)
    if tile_depth == 1:
        t.tile(1, 1, tile_tail)
    elif tile_depth == 2:
        t.tile(1, 1, slice_shape[0])
        t.tile(0, 0, tile_tail)
    else:
        pass
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("out_shape, slice_shape, tile_depth, tile_tail", [
    ([24, 20, 100], [20, 10, 60], 1, 10),  # tile 1
    ([24, 20, 1000], [20, 10, 600], 2, 5),  # tile 2
    ([24, 20, 1000], [20, 10, 600], 3, 3),  # tile 3
    ([24, 20, 1000], [20, 20, 600], 3, 3),  # tile continuous
    ([24, 20, 64], [20, 15, 64], 1, 20),  # loop continuous
    ([24, 15, 64], [20, 15, 64], 1, 20),  #
    ([200, 20, 100], [200, 20, 30], 1, 11),  # tail fold
    ([200, 20, 60], [200, 10, 30], 0, 0),  # fold prop
    ([200, 20, 20], [200, 10, 20], 0, 0),  # align prop
])
def test_view_store_3d(out_shape, slice_shape, tile_depth, tile_tail):
    t = Tester()
    a = np.random.normal(0, 1, slice_shape).astype(np.float32)
    x = t.load(a)
    y = t.add(x, 0.1)
    e = np.full(out_shape, 0.0, np.float32)
    e[:slice_shape[0], :slice_shape[1], :slice_shape[2]] = a + 0.1
    t.view_store_expect(y, [out_shape[1] * out_shape[2], out_shape[2], 1], e)
    if tile_depth == 1:
        t.tile(2, 2, tile_tail)
    elif tile_depth == 2:
        t.tile(2, 2, slice_shape[0])
        t.tile(1, 1, tile_tail)
    elif tile_depth == 3:
        t.tile(2, 2, slice_shape[0])
        t.tile(1, 1, slice_shape[1])
        t.tile(0, 0, tile_tail)
    else:
        pass
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_view_store_loop_2d():
    t = Tester()
    out_shape = [4, 4, 5, 3, 16]
    slice_shape = [3, 2, 3, 2, 12]
    a = np.random.normal(0, 1, slice_shape).astype(np.float32)
    x = t.load(a)
    y = t.add(x, 0.1)
    e = np.full(out_shape, 0.0, np.float32)
    e[:slice_shape[0], :slice_shape[1], :slice_shape[2], :slice_shape[3], :slice_shape[4]] = a + 0.1
    t.view_store_expect(y, [16 * 3 * 5 * 4, 16 * 3 * 5, 16 * 3, 16, 1], e)
    t.tile(4, 4, 3)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_view_store_loop_3d():
    t = Tester()
    out_shape = [4, 4, 4, 5, 6, 16]
    slice_shape = [3, 2, 3, 4, 5, 12]
    a = np.random.normal(0, 1, slice_shape).astype(np.float32)
    x = t.load(a)
    y = t.add(x, 0.1)
    e = np.full(out_shape, 0.0, np.float32)
    e[:slice_shape[0], :slice_shape[1], :slice_shape[2], :slice_shape[3], :slice_shape[4], :slice_shape[5]] = a + 0.1
    t.view_store_expect(y, [16 * 6 * 5 * 4 * 4, 16 * 6 * 5 * 4, 16 * 6 * 5, 16 * 6, 16, 1], e)
    t.tile(5, 5, 3)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_view_store_dim_fold():
    t = Tester()
    out_shape = [4, 2, 64, 96]
    s_shape = [4, 2, 64, 64]
    a = np.random.normal(0, 1, s_shape).astype(np.float32)
    x = t.load(a)
    y = t.add(x, 0.1)
    e = np.full(out_shape, 0.0, np.float32)
    e[:, :, :, :64] = a + 0.1
    t.view_store_expect(y, [12288, 6144, 96, 1], e)
    t.tile(3, 3, 4)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("slice_shape, out_shape, broadcast_shape", [
    ([3, 30, 100], [3, 60, 200], [4, 3, 30, 100]),  # ext broadcast
    ([4, 1, 512], [6, 2, 512], [4, 8, 512]),  # inner broadcat
])
def test_view_store_broadcast_3d(slice_shape, out_shape, broadcast_shape):
    t = Tester()
    a = np.random.normal(0, 1, slice_shape).astype(np.float32)
    x0 = t.add(t.load(a), 0.1)
    e = np.full(out_shape, 0.0, np.float32)
    e[:slice_shape[0], :slice_shape[1], :slice_shape[2]] = a + 0.1
    t.view_store_expect(x0, [out_shape[1] * out_shape[2], out_shape[2], 1], e)
    b = np.random.normal(0, 1, broadcast_shape).astype(np.float32)
    x2 = t.add(x0, t.load(b))
    t.store_expect(x2, a + 0.1 + b)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_view_store_x(dtype):
    t = Tester()
    a = np.random.normal(0, 1, [400, 600]).astype(dtype)
    x = t.load(a)
    y = t.add(x, 0.1)
    e = np.full([400, 2000], 0.0, dtype)
    e[:, :1800:3] = a + 0.1
    t.view_store_expect(y, [2000, 3], e)
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_view_store_x_transpose():
    t = Tester()
    a = np.random.normal(0, 1, [2000, 4000]).astype(np.float32)
    x = t.load(a)
    t.view_store_expect(x, [1, 2000], np.swapaxes(a, 0, 1))
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("in_shape, dims, out_shape, tile_depth, out_stride", [
    ([100, 1000], (0,), [100, 1200], 1, [1200, 1]),
    ([10, 16, 1000], (1,), [10, 18, 1100], 2, [18 * 1100, 1100, 1]),
    ([20, 8, 1000], (0,), [20, 10, 1200], 2, [10 * 1200, 1200, 1]),
    ([10, 8, 12, 1000], (0, 2), [10, 10, 16, 1000], 3, [10 * 16 * 1000, 16 * 1000, 1000, 1]),
])
def test_view_store_atomic_sum(in_shape, dims, out_shape, tile_depth, out_stride):
    t = Tester()
    a = np.random.normal(-0.5, 0.5, in_shape).astype(np.float32)
    x0 = t.load(a)
    x1 = t.sum(x0, dims, True)
    res = np.sum(a, dims, keepdims=True)
    e = np.full(out_shape, 0.0, np.float32)
    rank_size = len(out_shape)
    res_shape = res.shape
    if rank_size == 1:
        e[:res_shape[0]] = res
    elif rank_size == 2:
        e[:res_shape[0], :res_shape[1]] = res
    elif rank_size == 3:
        e[:res_shape[0], :res_shape[1], :res_shape[2]] = res
    else:
        assert(rank_size == 4)
        e[:res_shape[0], :res_shape[1], :res_shape[2], :res_shape[3]] = res
    t.view_store_expect(x1, out_stride, e)
    for i in range(tile_depth):
        idx = rank_size - i - 1
        t.tile(idx, idx, in_shape[i])
    assert (t.run_check())


@arg_mark(plat_marks=['platform_ascend910b', 'platform_gpu'],
          level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_view_load_x_mixed_gather_workspace(dtype):
    rows, width = 65, 17
    t = Tester('vector', use_pass_opt=True)
    rng = np.random.default_rng(42)
    result, expected = None, None
    # Exercise every custom mask and overwrite a longer mask with a shorter one.
    for stride in [2, 3, 5, 6, 8, 4, 7, 3]:
        data = rng.uniform(-1, 1, size=(rows, 4, width * stride)).astype(dtype)
        x = t.view_load([4, rows, width], [width * stride, 4 * width * stride, stride], data)
        x = t.cast(x, 'float32')
        ref = data[..., ::stride].transpose(1, 0, 2).astype(np.float32)
        result = x if result is None else t.add(result, x)
        expected = ref if expected is None else expected + ref
    t.store_expect(result, expected, 0)
    assert t.run_check()
