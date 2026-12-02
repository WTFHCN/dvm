# Copyright 2024-2025 Huawei Technologies Co., Ltd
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

import os
import shlex
import sys
import subprocess
import csv
import inspect
import time
import numpy as np
from . import DataType
from . import PyKernel as Kernel, Device

_DTYPE_NAME_MAP = {
    "bool": DataType.bool,
    "float16": DataType.float16,
    "bfloat16": DataType.bfloat16,
    "float32": DataType.float32,
    "int32": DataType.int32,
    "int64": DataType.int64,
}


def _normalize_dtype(dtype):
    if isinstance(dtype, DataType):
        return dtype
    if isinstance(dtype, str):
        mapped = _DTYPE_NAME_MAP.get(dtype)
        if mapped is None:
            raise ValueError(f"Unsupported dtype string: {dtype}")
        return mapped
    return dtype


class PerformanceResult:
    def __init__(self, results):
        self.min = results[0]
        self.max = results[1]
        self.mean = results[2]

    def __repr__(self):
        return "fun_min_max_avg(us): {}  {}  {}  {}".format(
            sys._getframe(1).f_code.co_name,
            round(self.min, 2),
            round(self.max, 2),
            round(self.mean, 2),
        )

    def __str__(self):
        return (
            f"Kernel Time Summary: {sys._getframe(1).f_code.co_name}\n"
            f"{'min (us)':<15} {'max (us)':<15} {'mean (us)':<15}\n"
            f"{self.min:<15.4f} {self.max:<15.4f} {self.mean:<15.4f}\n"
        )


class Tester(Kernel):
    __test__ = False

    def __init__(self, ker_type="", use_pass_opt=False, run_mode="dev"):
        dev_conf = os.getenv("DEVICE_ID")
        dev_id = int(dev_conf) if dev_conf else 0
        Kernel.__init__(self, ker_type, run_mode, dev_id)
        self.is_dyn = "dyn" in ker_type
        self.is_codegen = False
        self.expects = []  # [(op, expect, eps)]
        self.passes = None if use_pass_opt else []

    @staticmethod
    def fast_random_normal(loc, scale, shape):
        row_random = np.random.normal(loc, scale, (shape[-1],)).astype(np.float32)
        return np.broadcast_to(row_random, shape).copy()

    @staticmethod
    def bf16_random_normal(loc, scale, shape):
        x = np.random.normal(loc, scale, shape).astype(np.float32)
        x_int = x.view(np.uint32)
        x_bf16_int = x_int & 0xFFFF0000
        x_bf32 = x_bf16_int.view(np.float32)
        return x_bf32

    def _prepare_array_input(self, array, dtype):
        if dtype is None:
            dtype_id = _normalize_dtype(str(array.dtype))
        else:
            dtype_id = _normalize_dtype(dtype)
        if dtype_id == DataType.bfloat16:
            array = Kernel.convert_to_bf16(self, array)
        shape = list(array.shape)
        return array, dtype_id, shape

    def load(self, shape_arr, dtype=None):
        if not isinstance(shape_arr, np.ndarray):
            # dynamic shape scenario
            return Kernel.load(self, shape_arr, _normalize_dtype(dtype))
        shape_arr, dtype_id, shape = self._prepare_array_input(shape_arr, dtype)
        op = Kernel.load(self, shape, dtype_id)
        self.input(op, shape_arr)
        return op

    def view_load(self, shape, stride, arr_dtype, offset = 0, real_dtype=None):
        if not isinstance(arr_dtype, np.ndarray):
            # dynamic shape scenario
            return Kernel.view_load(self, shape, stride, _normalize_dtype(arr_dtype))
        dtype_id = _normalize_dtype(str(arr_dtype.dtype))
        real_dtype_id = _normalize_dtype(real_dtype) if real_dtype is not None else None
        if real_dtype_id is not None:
            assert real_dtype_id == DataType.bfloat16
            arr_dtype = Kernel.convert_to_bf16(self, arr_dtype)
            dtype_id = real_dtype_id
        op = Kernel.view_load(self, shape, stride, dtype_id)
        self.input(op, arr_dtype, offset)
        return op

    def global_access(self, shape_arr, dtype=None):
        dtype = DataType.int32 if dtype is None else dtype
        if not isinstance(shape_arr, np.ndarray):
            return Kernel.global_access(self, shape_arr, _normalize_dtype(dtype))
        shape_arr, dtype_id, shape = self._prepare_array_input(shape_arr, dtype)
        op = Kernel.global_access(self, shape, dtype_id)
        self.input(op, shape_arr)
        return op

    def gather_load(self, data_arr, index_op, axis=0, dtype=None, gather_mode=0):
        if not isinstance(data_arr, np.ndarray):
            return Kernel.gather_load(self, data_arr, index_op, _normalize_dtype(dtype), axis, gather_mode)
        data_arr, dtype_id, shape = self._prepare_array_input(data_arr, dtype)
        op = Kernel.gather_load(self, shape, index_op, dtype_id, axis, gather_mode)
        self.input(op, data_arr)
        return op

    def slice_load(self, shape_arr, start, size, dtype=None):
        if not isinstance(shape_arr, np.ndarray):
            # dynamic shape scenario
            return Kernel.slice_load(
                self, shape_arr, start, size, _normalize_dtype(dtype)
            )
        shape_arr, dtype_id, shape = self._prepare_array_input(shape_arr, dtype)
        op = Kernel.slice_load(self, shape, start, size, dtype_id)
        self.input(op, shape_arr)
        return op

    def stridedslice_load(self, shape_arr, start, end, step, dtype=None):
        if dtype is not None:
            dtype_id = _normalize_dtype(dtype)
            if isinstance(shape_arr, np.ndarray) and dtype_id == DataType.bfloat16:
                shape_arr = Kernel.convert_to_bf16(self, shape_arr)
            return Kernel.stridedslice_load(self, shape_arr, start, end, step, dtype_id)
        shape_arr, dtype_id, shape = self._prepare_array_input(shape_arr, None)
        op = Kernel.stridedslice_load(self, shape, start, end, step, dtype_id)
        self.input(op, shape_arr)
        return op

    def cast(self, x, dtype):
        return Kernel.cast(self, x, _normalize_dtype(dtype))

    def full(self, scalar, shape, dtype=None):
        dtype_id = _normalize_dtype(dtype)
        return Kernel.full(self, scalar, shape, dtype_id)

    def one_hot(self, indices, depth, axis, on_value, off_value, dtype):
        return Kernel.one_hot(
            self,
            indices,
            depth,
            axis,
            on_value,
            off_value,
            _normalize_dtype(dtype),
        )

    def store_expect(self, x, e, eps=None):
        op = Kernel.store(self, x)
        self.expects.append([op, e, eps])
        return op

    def view_store_expect(self, x, stride, e, eps=None):
        op = Kernel.view_store(self, x, stride)
        self.expects.append([op, e, eps])
        self.set_output(op, np.ascontiguousarray(np.zeros_like(e)))
        return op

    def dump_verbose(self):
        print("******* before tiling *******")
        print(self.dump_r())
        print("******* after tiling *******")
        print(self.dump())
        print("********* bytecode *********")
        print(self.das())

    def codegen(self, verbose=False):
        if self.is_codegen:
            return
        Kernel.codegen(self, self.passes)
        if verbose:
            self.dump_verbose()
        if not self.is_dyn:
            self.is_codegen = True

    def run(self, verbose=False):
        self.codegen()
        Kernel.run(self)
        if verbose:
            self.dump_verbose()

    def bare_run(self):
        Kernel.run(self)

    def check(self, store, expect, eps=None, verbose=False):
        def _print_result_diff(out, expect, eps):
            error_cnt = 0
            max_error = 32
            out = out.flatten()
            if isinstance(expect, np.ndarray):
                expect = expect.flatten()
            error_ranges = []  # [(start, end),]
            print("******* first {} error data *******".format(max_error))
            print("idx: expect output")
            start, end = -1, -1
            for i in range(out.shape[0]):
                exp = expect[i] if isinstance(expect, np.ndarray) else expect
                if not np.isclose(out[i], exp, rtol=eps, atol=eps):
                    if error_cnt < max_error:
                        print("{}: {}  {}".format(i, exp, out[i]))
                    error_cnt += 1
                    if start == -1:
                        start = i
                    end = i
                elif start >= 0:
                    error_ranges.append([start, end])
                    start, end = -1, -1
            if start >= 0:
                error_ranges.append([start, out.shape[0] - 1])
            print("********* error data ranges **********")
            for i in error_ranges:
                print("[{}, {}]: {}".format(i[0], i[1], i[1] - i[0] + 1))

        out = self.output(store)
        if store.dtype() == DataType.bfloat16:
            out = Kernel.convert_from_bf16(self, out)
        if inspect.isfunction(expect):
            if not expect(out):
                print("********** OUTPUT **********")
                print(out)
                return False
        else:
            if eps == None:
                if out.dtype == np.float32:
                    eps = 1e-5
                elif out.dtype == np.float16:
                    eps = 1e-3
                else:
                    eps = 0
            if not np.allclose(out, expect, rtol=eps, atol=eps, equal_nan=True):
                if verbose:
                    _print_result_diff(out, expect, eps)
                return False
        return True

    def run_check(self, verbose=False):
        self.run(verbose)
        for op, expect, eps in self.expects:
            if not self.check(op, expect, eps, verbose):
                return False
        return True

    def run_perf(self):
        self.codegen()
        perf = self.perf()
        return PerformanceResult(perf)

    def dry_run(self, core_id=0, is_cube=False):
        self.codegen()
        Kernel.dry_run(self, core_id, is_cube)

    def run_msprof(self, path, test_num=10, metric="ArithmeticUtilization"):
        self.codegen()
        existing_files = self._msprof_csv_files(path)
        self.msprof(path, test_num, metric)
        return self._export_msprof(path, existing_files)

    def start_msprof(self, path, metric="ArithmeticUtilization"):
        self.codegen()
        self._msprof_existing_files = self._msprof_csv_files(path)
        self.msprof_start(path, metric)
        self._msprof_path = path

    def stop_msprof(self):
        self.msprof_stop()
        return self._export_msprof(self._msprof_path, self._msprof_existing_files)

    @staticmethod
    def _msprof_csv_files(path):
        result = set()
        if not os.path.isdir(path):
            return result
        for root, _, files in os.walk(path):
            for file_name in files:
                if file_name.startswith("op_statistic") and file_name.lower().endswith(".csv"):
                    result.add(os.path.abspath(os.path.join(root, file_name)))
        return result

    def _export_msprof(self, path, existing_files):
        if not os.path.isdir(path):
            print(f"Invalid directory: {path}")
            return
        subprocess.run(
            ["msprof", f"--export=on", f"--output={path}"],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        output_lines = []
        for root, _, files in os.walk(path):
            for file_name in files:
                if file_name.startswith("op_statistic") and file_name.lower().endswith(
                    ".csv"
                ):
                    file_path = os.path.abspath(os.path.join(root, file_name))
                    if file_path in existing_files:
                        continue
                    with open(file_path, "r", encoding="utf-8", newline="") as f:
                        reader = list(csv.reader(f))
                    col_widths = [
                        max(len(cell) for cell in col) for col in zip(*reader)
                    ]
                    table = "\n".join(
                        " | ".join(
                            cell.ljust(width) for cell, width in zip(row, col_widths)
                        )
                        for row in reader
                    )
                    output_lines.append(f"\n===== {file_path} =====\n{table}")
        return "\n\n".join(output_lines)

    def set_passes(self, *pass_names):
        self.passes = []
        for pass_name in pass_names:
            self.passes.append(pass_name)

    def reset(self):
        Kernel.reset(self)
        self.is_codegen = False
        self.expects = []

    @staticmethod
    def reg_custom(namespace, host_code, dev_code):
        root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        custom_dir = os.path.join(os.getcwd(), "custom")
        if not os.path.exists(custom_dir):
            os.mkdir(custom_dir)
        timestamp = str(int(time.time() * 1000))
        # compile host so
        src_dir = os.path.join(root, "src")
        inc_dir = os.path.join(root, "include")
        cc_path = os.path.join(custom_dir, f"ops_{namespace}_{timestamp}.cc")
        so_path = os.path.join(custom_dir, f"ops_{namespace}_{timestamp}.so")
        with open(cc_path, "w") as f:
            f.write(host_code)
        cxx = shlex.split(os.environ.get("CXX", "g++"))
        cmds = cxx + ["--std=c++17", "-shared", "-fPIC", f"-I{src_dir}", f"-I{inc_dir}", cc_path, "-o", so_path]
        r = subprocess.run(cmds, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"reg_custom fail: {r.stderr}")
        # compile device binary
        cce_path = os.path.join(custom_dir, f"bin_{namespace}_{timestamp}.cce")
        bin_path = os.path.join(custom_dir, f"bin_{namespace}_{timestamp}.o")
        with open(cce_path, "w") as f:
            f.write(f'extern "C" __global__ [aicore] void dvm_custom_{namespace}(uint64_t x) {{ pipe_barrier(PIPE_ALL); }}')
            f.write(dev_code)
        cmds = ["ccec", "-c", "-O2", "--std=c++17", "-Wno-int-to-pointer-cast", "--cce-aicore-only", "--cce-auto-sync=off" ]
        if Device.arch() == "AscendC220":
            cmds += [
                 "-mllvm", "-cce-aicore-function-stack-size=16000",
                 "-mllvm", "-cce-aicore-record-overflow=false",
                 "-mllvm", "-cce-aicore-addr-transform",
                 "-mllvm", "-cce-aicore-jump-expand=true",
                 "-mllvm", "-cce-aicore-mask-opt=false",
                 "--cce-aicore-arch=dav-c220-vec"]
        else:
            cmds += [
                 "--cce-simd-vf-fusion=true",
                 "-mllvm", "-cce-aicore-stack-size=0x8000",
                 "-mllvm", "-cce-aicore-function-stack-size=0x8000",
                 "-mllvm", "-cce-aicore-addr-transform",
                 "-mllvm", "-cce-aicore-or-combine=false",
                 "-mllvm", "-instcombine-code-sinking=false",
                 "-mllvm", "-cce-aicore-jump-expand=true",
                 "-mllvm", "-cce-aicore-mask-opt=false",
                 "-mllvm", "-cce-aicore-dcci-insert-for-scalar=false",
                 "--cce-aicore-arch=dav-c310-vec"]
        cmds += [cce_path, "-o", bin_path]
        r = subprocess.run(cmds, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"reg_custom fail: {r.stderr}")
        # final register
        Kernel.reg_custom(namespace, so_path, bin_path)
