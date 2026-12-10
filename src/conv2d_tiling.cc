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

const char *SetMixGrid(const Conv2DTilingData &t, const int64_t *input, const int64_t *output, uint32_t blocks,
                       vCubeOp &cube) {
  if (t.hin != static_cast<uint64_t>(input[1]) || t.win != static_cast<uint64_t>(input[2]) ||
      t.hout != static_cast<uint64_t>(output[1]) || t.wout != static_cast<uint64_t>(output[2]) || t.batch != input[0] ||
      t.cin != input[3] || t.cout != output[3]) {
    return "Conv2DV2 tiling extents differ from the Mix tensor shapes";
  }
  if (!t.hoDim || !t.nDim) return "Conv2DV2 returned an empty Cube grid";

  // Conv2DV2 partitions aligned spatial positions and output channels across the Cube cores.
  constexpr uint64_t block = 16;
  const uint64_t rows = output[1] * output[2];
  const uint64_t channels = output[3];
  const auto row_stride = CeilDiv<uint64_t>(RoundUp(rows, block), t.hoDim);
  const auto channel_stride = RoundUp(CeilDiv<uint64_t>(RoundUp(channels, block), t.nDim), block);
  const auto tile_rows = t.singleCoreHo;
  const auto tile_channels = t.singleCoreCo;
  if ((t.hoDim > 1 && row_stride != tile_rows) || (t.nDim > 1 && channel_stride != tile_channels)) {
    return "Conv2DV2 core start positions differ from the Mix tile grid";
  }

  const bool fits_l0_l1 =
    tile_rows <= t.hoL0 && tile_rows <= t.hoL1 && tile_channels <= t.nL0 && tile_channels <= t.nBL1;
  const bool grid_matches_blocks = t.singleCoreBatch == 1 && t.batchDim == output[0] && t.woDim == 1 &&
                                   t.groupDim == 1 && uint64_t(t.batchDim) * t.nDim * t.hoDim == blocks;
  if (!fits_l0_l1 || !grid_matches_blocks || !tile_rows || !tile_channels || tile_rows > UINT16_MAX ||
      tile_channels > UINT16_MAX || tile_channels % block || CeilDiv<uint64_t>(rows, tile_rows) != t.hoDim ||
      CeilDiv<uint64_t>(channels, tile_channels) != t.nDim) {
    return "Conv2D Mix requires one complete output tile per Cube core";
  }
  cube.group_num = blocks;
  cube.m0 = tile_rows;
  cube.n0 = tile_channels;
  cube.m_loop = t.hoDim;
  cube.n_loop = t.nDim;
  return nullptr;
}
}  // namespace

const char *GetConv2DTiling(const int64_t *x, const int64_t *y, int64_t pad, vCubeOp &cube, vConv2DTiling &encoded) {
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
  gert::OpTilingParseContextBuilder parse_builder;
  parse_builder.OpType("Conv2DV2")
    .OpName("dvm_conv2d")
    .IOInstanceNum({1, 1, 0, 0}, {1})
    .CompiledJson("{}")
    .CompiledInfo(compiled.get())
    .PlatformInfo(&info)
    .InputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
    .InputTensorDesc(1, ge::DT_FLOAT16, ge::FORMAT_HWCN, ge::FORMAT_HWCN)
    .OutputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC);
  auto parse = parse_builder.Build();
  if (!compiled || !parse.GetContext() ||
      impl->tiling_parse(reinterpret_cast<gert::KernelContext *>(parse.GetContext())))
    return "Conv2DV2 rejected the compile information";
  auto input = Fp16Tensor({x[0], x[1], x[2], x[3]}, ge::FORMAT_NHWC);
  auto weight = Fp16Tensor({3, 3, x[3], y[3]}, ge::FORMAT_HWCN);
  auto output = Fp16Tensor({y[0], y[1], y[2], y[3]}, ge::FORMAT_NHWC);
  const std::vector<int64_t> unit_steps(4, 1);
  auto workspace = gert::ContinuousVector::Create<size_t>(4);
  gert::OpTilingContextBuilder builder;
  builder.OpType("Conv2DV2")
    .OpName("dvm_conv2d")
    .IOInstanceNum({1, 1, 0, 0}, {1})
    .InputTensors({&input, &weight})
    .OutputTensors({&output})
    .AppendAttr(unit_steps)                    // strides
    .AppendAttr(std::vector<int64_t>(4, pad))  // pads
    .AppendAttr(unit_steps)                    // dilations
    .AppendAttr(int64_t{1})                    // groups
    .AppendAttr(ge::AscendString("NHWC"))      // data_format
    .AppendAttr(int64_t{0})                    // offset_x
    .AppendAttr(ge::AscendString("SPECIFIC"))  // pad_mode
    .AppendAttr(false)                         // enable_hf32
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
  if (encoded.key != vConv2DTiling::M_MODE && encoded.key != vConv2DTiling::M_MODE_L0_PINGPONG) {
    return "unsupported CANN Conv2DV2 tiling key";
  }
  Conv2DTilingData native;
  std::memcpy(&native, raw->GetData(), sizeof(native));
  if (auto error = SetMixGrid(native, x, y, ctx->GetSimdNumBlocks(), cube)) return error;
  std::memcpy(encoded.data, &native, sizeof(native));
  return nullptr;
}
}  // namespace dvm
