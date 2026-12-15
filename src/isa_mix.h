/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once
#include <stdint.h>

#define V_INTRA_UB_MIX_FORWARD_ID 4
#define V_INTRA_UB_MIX_BACKWARD_ID 5
#define V_INTRA_BLOCK_AIV_OFFSET 16

// Supported CANN 9.2 Conv2DV2 M-mode tilings.
struct vConv2DTiling {
  static constexpr uint64_t M_MODE = 256;
  static constexpr uint64_t M_MODE_L0_PINGPONG = 448;
  static constexpr uint64_t M_MODE_AL1_PINGPONG = 466;
  static constexpr uint64_t SMALL_KERNEL = 1ul << 24;
  uint64_t key;
  uint64_t nchw;
  uint64_t data[48];
};
