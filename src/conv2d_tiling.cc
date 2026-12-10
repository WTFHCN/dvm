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
#include <memory>
#include <string>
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
}  // namespace

const char *GetConv2DTiling(const int64_t *x, const int64_t *y, int64_t pad, vConv2DTiling *tiling,
                            Conv2DGrid *grid) {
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
  parse_builder.OpType("Conv2DV2").OpName("dvm_conv2d").IOInstanceNum({1, 1, 0, 0}, {1})
      .CompiledJson("{}").CompiledInfo(compiled.get()).PlatformInfo(&info)
      .InputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
      .InputTensorDesc(1, ge::DT_FLOAT16, ge::FORMAT_HWCN, ge::FORMAT_HWCN)
      .OutputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_NHWC, ge::FORMAT_NHWC);
  auto parse = parse_builder.Build();
  if (!compiled || !parse.GetContext() || impl->tiling_parse(reinterpret_cast<gert::KernelContext *>(parse.GetContext())))
    return "Conv2DV2 rejected the compile information";
  std::initializer_list<int64_t> xs{x[0], x[1], x[2], x[3]}, ws{3, 3, x[3], y[3]}, ys{y[0], y[1], y[2], y[3]};
  gert::Tensor input({xs, xs}, {ge::FORMAT_NHWC, ge::FORMAT_NHWC, {}}, ge::DT_FLOAT16);
  gert::Tensor weight({ws, ws}, {ge::FORMAT_HWCN, ge::FORMAT_HWCN, {}}, ge::DT_FLOAT16);
  gert::Tensor output({ys, ys}, {ge::FORMAT_NHWC, ge::FORMAT_NHWC, {}}, ge::DT_FLOAT16);
  auto workspace = gert::ContinuousVector::Create<size_t>(4);
  gert::OpTilingContextBuilder builder;
  builder.OpType("Conv2DV2").OpName("dvm_conv2d").IOInstanceNum({1, 1, 0, 0}, {1})
      .InputTensors({&input, &weight}).OutputTensors({&output})
      .AppendAttr(std::vector<int64_t>{1, 1, 1, 1}).AppendAttr(std::vector<int64_t>(4, pad))
      .AppendAttr(std::vector<int64_t>{1, 1, 1, 1}).AppendAttr(int64_t{1}).AppendAttr(ge::AscendString("NHWC"))
      .AppendAttr(int64_t{0}).AppendAttr(ge::AscendString("SPECIFIC")).AppendAttr(false)
      .PlatformInfo(&info).CompileInfo(compiled.get()).TilingDataSize(sizeof(Conv2DTilingData))
      .Workspace(reinterpret_cast<gert::ContinuousVector *>(workspace.get()));
  auto holder = builder.Build();
  auto ctx = holder.GetContext();
  if (!ctx || impl->tiling(ctx)) return "Conv2DV2 host tiling failed";
  auto raw = ctx->GetRawTilingData();
  static_assert(sizeof(Conv2DTilingData) == sizeof(tiling->data));
  if (!raw || raw->GetDataSize() != sizeof(Conv2DTilingData)) return "incompatible Conv2DV2 tiling layout";
  tiling->key = ctx->GetTilingKey();
  if (tiling->key != vConv2DTiling::M_MODE && tiling->key != vConv2DTiling::M_MODE_L0_PINGPONG) {
    return "unsupported CANN Conv2DV2 tiling key";
  }
  Conv2DTilingData t;
  std::memcpy(&t, raw->GetData(), sizeof(t));
  auto blocks = ctx->GetSimdNumBlocks();
  auto m = static_cast<uint64_t>(y[1] * y[2]);
  if (t.hin != static_cast<uint64_t>(x[1]) || t.win != static_cast<uint64_t>(x[2]) ||
      t.hout != static_cast<uint64_t>(y[1]) || t.wout != static_cast<uint64_t>(y[2]) ||
      t.batch != x[0] || t.cin != x[3] || t.cout != y[3]) {
    return "Conv2DV2 tiling extents differ from the Mix tensor shapes";
  }
  if (!t.hoDim || !t.nDim) return "Conv2DV2 returned an empty Cube grid";
  // Conv2dBase indexes flattened output positions before channel groups in NHWC M-mode.
  // Match its per-core start positions before enabling the two-AIV handshake.
  auto ceil_div = [](uint64_t n, uint64_t d) { return (n + d - 1) / d; };
  uint64_t rows = ceil_div(ceil_div(m, 16) * 16, t.hoDim);
  uint64_t channels = ceil_div(ceil_div(ceil_div(y[3], 16) * 16, t.nDim), 16) * 16;
  if ((t.hoDim > 1 && rows != t.singleCoreHo) || (t.nDim > 1 && channels != t.singleCoreCo)) {
    return "Conv2DV2 core start positions differ from the Mix tile grid";
  }
  if (!t.singleCoreHo || !t.singleCoreCo || t.singleCoreHo > UINT16_MAX || t.singleCoreCo > UINT16_MAX ||
      t.singleCoreCo % 16 || t.batchDim != y[0] || t.woDim != 1 || t.groupDim != 1 ||
      t.singleCoreBatch != 1 || (m + t.singleCoreHo - 1) / t.singleCoreHo != t.hoDim ||
      (y[3] + t.singleCoreCo - 1) / t.singleCoreCo != t.nDim ||
      t.hoL0 < t.singleCoreHo || t.nL0 < t.singleCoreCo || t.hoL1 < t.singleCoreHo || t.nBL1 < t.singleCoreCo ||
      uint64_t(t.batchDim) * t.nDim * t.hoDim != blocks)
    return "Conv2D Mix requires one complete output tile per Cube core";
  *grid = {blocks, static_cast<uint32_t>(t.singleCoreHo), t.singleCoreCo, t.hoDim, t.nDim};
  std::memcpy(tiling->data, &t, sizeof(t));
  return nullptr;
}
}  // namespace dvm
