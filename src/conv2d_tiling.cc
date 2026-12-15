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
#include "conv2d_tiling.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "base/context_builder/op_tiling_context_builder.h"
#include "base/context_builder/op_tiling_parse_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "exe_graph/runtime/runtime_tensor.h"
#include "platform/platform_info.h"
#include "conv_tiling.h"

namespace dvm {
namespace {
struct ConvRegistry {
  ConvRegistry() {
    auto root = std::getenv("ASCEND_OPP_PATH");
    if (!root) return;
#if defined(__aarch64__)
    constexpr auto arch = "aarch64";
#else
    constexpr auto arch = "x86_64";
#endif
    auto path = std::string(root) + "/built-in/op_impl/ai_core/tbe/op_host/lib/linux/" + arch + "/libophost_nn.so";
    ready = registry.AddSoToRegistry(gert::OppSoDesc({ge::AscendString(path.c_str())}, "DVM")) == ge::GRAPH_SUCCESS;
  }
  gert::OpImplSpaceRegistryV2 registry;
  bool ready{false};
};

gert::Tensor Fp16Tensor(std::initializer_list<int64_t> shape, ge::Format format) {
  return {{shape, shape}, {format, format, {}}, ge::DT_FLOAT16};
}

// Distribute complete L0 results in the same linear order as VisitMix on the AIVs.
const char *SetMixGrid(Conv2DTilingData &t, const int64_t *x, const int64_t *y, bool nchw, vCubeOp &cube) {
  const int h = nchw ? 2 : 1;
  const int c = nchw ? 1 : 3;
  if (t.hin != static_cast<uint64_t>(x[h]) || t.win != static_cast<uint64_t>(x[h + 1]) ||
      t.hout != static_cast<uint64_t>(y[h]) || t.wout != static_cast<uint64_t>(y[h + 1]) || t.cin != x[c] ||
      t.cout != y[c] || t.innerBatch != 1 || t.groupDim != 1 || t.woDim != 1) {
    return "Conv2DV2 tiling extents differ from the Mix tensor shapes";
  }

  constexpr uint64_t block = 16;
  const auto rows = t.hout * t.wout;
  const auto channels = t.cout;
  const auto tile_m = std::min<uint64_t>({RoundUp(t.singleCoreHo, block), t.hoL0, t.hoL1});
  const auto tile_n = std::min({t.singleCoreCo, t.nL0, t.nBL1});
  if (!tile_m || !tile_n || tile_m % block || tile_n % block || tile_m > UINT16_MAX || tile_n > UINT16_MAX) {
    return "Conv2DV2 returned an invalid Mix tile";
  }
  t.singleCoreBatch = 1;
  t.singleCoreHo = tile_m;
  t.singleCoreCo = tile_n;
  t.hoDim = CeilDiv<uint64_t>(rows, tile_m);
  t.nDim = CeilDiv<uint64_t>(channels, tile_n);
  t.batch = t.batchDim = x[0];
  cube.m0 = nchw ? tile_n : tile_m;
  cube.n0 = nchw ? tile_m : tile_n;
  cube.m_loop = nchw ? t.nDim : t.hoDim;
  cube.n_loop = nchw ? t.hoDim : t.nDim;
  if (cube.m_loop > (1u << V_MM_POS_M_BITS) || cube.n_loop > (1u << V_MM_POS_N_BITS) ||
      t.batch > (1u << V_MM_POS_C_BITS) || rows * channels > UINT32_MAX / t.batch) {
    return "Conv2D output exceeds Mix shard limits";
  }
  cube.group_num = uint64_t(t.batch) * t.hoDim * t.nDim;
  return nullptr;
}
}  // namespace

const char *GetConv2DTiling(const int64_t *x, const int64_t *y, int64_t pad, bool nchw, vCubeOp &cube,
                            vConv2DTiling &encoded) {
  static ConvRegistry registry;
  if (!registry.ready) return "unable to load the CANN OPP NN host registry for Conv2DV2";
  const auto *impl = registry.registry.GetOpImpl("Conv2DV2");
  if (!impl || !impl->tiling || !impl->tiling_parse || !impl->compile_info_creator || !impl->compile_info_deleter)
    return "Conv2DV2 tiling is unavailable in the installed OPP";
  auto &platform = fe::PlatformInfoManager::Instance();
  fe::PlatFormInfos info;
  fe::OptionalInfos opt;
  auto soc = aclrtGetSocName();
  if (!soc || platform.InitializePlatformInfo() || platform.GetPlatformInfos(soc, info, opt))
    return "unable to read the current device platform for Conv2DV2";
  info.SetCoreNumByCoreType("AiCore");
  std::unique_ptr<void, decltype(impl->compile_info_deleter)> compiled(impl->compile_info_creator(),
                                                                       impl->compile_info_deleter);
  const auto format = nchw ? ge::FORMAT_NCHW : ge::FORMAT_NHWC;
  const auto filter_format = nchw ? ge::FORMAT_NCHW : ge::FORMAT_HWCN;
  gert::OpTilingParseContextBuilder parse_builder;
  parse_builder.OpType("Conv2DV2")
    .OpName("dvm_conv2d")
    .IOInstanceNum({1, 1, 0, 0}, {1})
    .CompiledJson("{}")
    .CompiledInfo(compiled.get())
    .PlatformInfo(&info)
    .InputTensorDesc(0, ge::DT_FLOAT16, format, format)
    .InputTensorDesc(1, ge::DT_FLOAT16, filter_format, filter_format)
    .OutputTensorDesc(0, ge::DT_FLOAT16, format, format);
  auto parse = parse_builder.Build();
  if (!compiled || !parse.GetContext() ||
      impl->tiling_parse(reinterpret_cast<gert::KernelContext *>(parse.GetContext())))
    return "Conv2DV2 rejected the compile information";
  auto weight = nchw ? Fp16Tensor({y[1], x[1], 3, 3}, filter_format) : Fp16Tensor({3, 3, x[3], y[3]}, filter_format);
  const std::vector<int64_t> unit_steps(4, 1);
  encoded.nchw = nchw;
  // A weight transform on AIV would compete with the epilogue. If CANN
  // selects an unsupported plan, request a smaller batch for tile selection
  // only. SetMixGrid always schedules every image of the original tensor.
  for (int64_t batch = x[0]; batch > 0; batch /= 2) {
    auto input = Fp16Tensor({batch, x[1], x[2], x[3]}, format);
    auto output = Fp16Tensor({batch, y[1], y[2], y[3]}, format);
    auto workspace = gert::ContinuousVector::Create<size_t>(4);
    gert::OpTilingContextBuilder builder;
    builder.OpType("Conv2DV2")
      .OpName("dvm_conv2d")
      .IOInstanceNum({1, 1, 0, 0}, {1})
      .InputTensors({&input, &weight})
      .OutputTensors({&output})
      .AppendAttr(unit_steps)                                // strides
      .AppendAttr(std::vector<int64_t>(4, pad))              // pads
      .AppendAttr(unit_steps)                                // dilations
      .AppendAttr(int64_t{1})                                // groups
      .AppendAttr(ge::AscendString(nchw ? "NCHW" : "NHWC"))  // data_format
      .AppendAttr(int64_t{0})                                // offset_x
      .AppendAttr(ge::AscendString("SPECIFIC"))              // pad_mode
      .AppendAttr(false)                                     // enable_hf32
      .PlatformInfo(&info)
      .CompileInfo(compiled.get())
      .TilingDataSize(sizeof(Conv2DTilingData))
      .Workspace(reinterpret_cast<gert::ContinuousVector *>(workspace.get()));
    auto holder = builder.Build();
    auto ctx = holder.GetContext();
    if (!ctx || impl->tiling(ctx)) return "Conv2DV2 host tiling failed";
    const auto *raw = ctx->GetRawTilingData();
    static_assert(sizeof(Conv2DTilingData) == sizeof(encoded.data));
    if (!raw || raw->GetDataSize() != sizeof(Conv2DTilingData)) return "incompatible Conv2DV2 tiling layout";
    encoded.key = ctx->GetTilingKey();
    // Both standard and small-kernel NCHW tilings expose the same M-mode tile dimensions.
    const auto key = nchw ? encoded.key & ~vConv2DTiling::SMALL_KERNEL : encoded.key;
    if (key != vConv2DTiling::M_MODE && key != vConv2DTiling::M_MODE_L0_PINGPONG &&
        encoded.key != vConv2DTiling::M_MODE_AL1_PINGPONG) {
      continue;
    }
    Conv2DTilingData native;
    std::memcpy(&native, raw->GetData(), sizeof(native));
    if (native.batch != batch) return "Conv2DV2 tiling batch mismatch";
    if (auto error = SetMixGrid(native, x, y, nchw, cube)) return error;
    std::memcpy(encoded.data, &native, sizeof(native));
    return nullptr;
  }
  return "unsupported CANN Conv2DV2 tiling key";
}
}  // namespace dvm
