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

"""Generate the C++ tiling layout from the installed Conv2DV2 descriptor."""
import ctypes
import os
import platform
import sys
from pathlib import Path

from asc_op_compile_base.asc_op_compiler import get_op_tiling as tiling

root = Path(os.environ["ASCEND_OPP_PATH"])
library = root / "built-in/op_impl/ai_core/tbe/op_host/lib/linux" / platform.machine() / "libophost_nn.so"
registry = ctypes.CDLL(str(library))
registry.TbeLoadSoAndSaveToRegistry(os.fsencode(library))
descriptor = tiling.get_tiling_def("Conv2DV2")
dependencies = tiling.get_struct_tiling_info(descriptor, {})
layout = tiling.get_dynamic_tiling_struct(descriptor, dependencies)
Path(sys.argv[1]).write_text("#pragma once\n" + layout + "\nstatic_assert(sizeof(Conv2DTilingData) == 384);\n")
