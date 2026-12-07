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

#include "vf_fusion.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <queue>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "pass.h"
#include "system.h"
#include "utils.h"

namespace dvm::pass {

constexpr int kSameShapeMode = 2;

constexpr char kVfCodegenVersion[] = "c310-vf-v27";

using NodeSet = std::unordered_set<NDObject *>;

NodeIndex IndexObjects(const std::vector<NDObject *> &objects) {
  NodeIndex indices;
  indices.reserve(objects.size());
  for (size_t i = 0; i < objects.size(); ++i) {
    indices.emplace(objects[i], i);
  }
  return indices;
}

std::vector<NDObject *> GetInputList(NDObject *obj) {
  std::vector<NDObject *> inputs;
  obj->ForInput([&inputs](NDObject *input) { inputs.push_back(input); });
  return inputs;
}

const char *UnaryIntrinsic(int op);
const char *BinaryIntrinsic(int op);
const char *BinaryScalarIntrinsic(int op);
const char *CompareScalarIntrinsic(int op);

bool IsSupportedUnary(const UnaryOp *op) { return *UnaryIntrinsic(op->GetOpType()) != '\0'; }

bool IsSupportedBinary(const BinaryOp *op) {
  return op->GetOpType() == BinaryOp::kAxpy || *BinaryIntrinsic(op->GetOpType()) != '\0';
}

bool IsSupportedBinaryScalar(const BinaryScalarOp *op) {
  return !op->IsScalarRef() && *BinaryScalarIntrinsic(op->GetOpType()) != '\0';
}

bool IsSupportedCompareScalar(const CompareScalarOp *op) {
  return !op->IsScalarRef() && *CompareScalarIntrinsic(op->GetCmpType()) != '\0';
}

bool IsSupportedBroadcastScalar(const BroadcastScalarOp *op) { return !op->IsScalarRef(); }

bool IsCapabilityNode(NDObject *op, bool is_dynamic) {
  if (op->type_id_ == kInt64 || (op->lhs_ && op->lhs_->type_id_ == kInt64)) {
    return false;
  }
  const auto type = op->GetObjectType();
  if (!is_dynamic || g_system.vf_fusion_ == kSameShapeMode) {
    switch (type) {
      case kUnary:
        return IsSupportedUnary(static_cast<UnaryOp *>(op));
      case kBinary:
        return IsSupportedBinary(static_cast<BinaryOp *>(op));
      case kBinaryS:
        return IsSupportedBinaryScalar(static_cast<BinaryScalarOp *>(op));
      case kCompareS:
        return IsSupportedCompareScalar(static_cast<CompareScalarOp *>(op));
      case kBroadcastS:
        return IsSupportedBroadcastScalar(static_cast<BroadcastScalarOp *>(op));
      case kCast:
      case kCompare:
      case kFma:
      case kSelect:
        return true;
      default:
        return false;
    }
  } else {
    switch (type) {
      case kUnary:
        return IsSupportedUnary(static_cast<UnaryOp *>(op));
      case kBinaryS:
        return IsSupportedBinaryScalar(static_cast<BinaryScalarOp *>(op));
      case kCast:
        return true;
      case kCompareS:
        return IsSupportedCompareScalar(static_cast<CompareScalarOp *>(op));
      case kBroadcastS:
        return IsSupportedBroadcastScalar(static_cast<BroadcastScalarOp *>(op));
      default:
        return false;
    }
  }
}

// One Vec scope uses the widest element in the partition for its lane count.
size_t MaxDataTypeByteSize(const VfPartition &partition) {
  size_t max_size = 0;
  auto update = [&max_size](const std::vector<NDObject *> &nodes) {
    for (auto *node : nodes) {
      max_size = std::max<size_t>(max_size, ITEM_SIZE[node->type_id_]);
    }
  };
  update(partition.inputs);
  update(partition.nodes);
  update(partition.outputs);
  return max_size;
}

const char *LoadDistribution(DataType type, size_t max_type_size) {
  const size_t type_size = ITEM_SIZE[type];
  if (type_size == max_type_size) {
    return "NORM";
  }
  if (type_size == sizeof(uint8_t) && max_type_size == sizeof(uint16_t)) {
    return "UNPK_B8";
  }
  if (type_size == sizeof(uint8_t) && max_type_size == sizeof(uint32_t)) {
    return "UNPK4_B8";
  }
  if (type_size == sizeof(uint16_t) && max_type_size == sizeof(uint32_t)) {
    return "UNPK_B16";
  }
  return "NORM";
}

const char *StoreDistribution(DataType type, size_t max_type_size) {
  const size_t type_size = ITEM_SIZE[type];
  if (type_size == max_type_size) {
    return max_type_size == sizeof(uint8_t) ? "dist_b8" : max_type_size == sizeof(uint16_t) ? "dist_b16" : "dist_b32";
  }
  if (type_size == sizeof(uint8_t) && max_type_size == sizeof(uint16_t)) {
    return "PK_B16";
  }
  if (type_size == sizeof(uint8_t) && max_type_size == sizeof(uint32_t)) {
    return "PK4_B32";
  }
  if (type_size == sizeof(uint16_t) && max_type_size == sizeof(uint32_t)) {
    return "PK_B32";
  }
  return "NORM";
}

std::optional<std::vector<NDObject *>> StableKahnOrder(BasicBlock &bb, const std::vector<NDObject *> &objects,
                                                       const NodeIndex &list_indices) {
  std::vector<size_t> indegree(objects.size());
  std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>> ready;
  for (size_t i = 0; i < objects.size(); ++i) {
    objects[i]->ForInput([&](NDObject *input) {
      indegree[i] += list_indices.count(input);
    });
    if (!indegree[i]) {
      ready.push(i);
    }
  }

  std::vector<NDObject *> order;
  order.reserve(objects.size());
  while (!ready.empty()) {
    auto *obj = objects[ready.top()];
    ready.pop();
    order.push_back(obj);
    for (auto *user : bb.GetUsers(obj)) {
      auto it = list_indices.find(user);
      if (it == list_indices.end()) {
        continue;
      }
      auto &degree = indegree[it->second];
      if (degree == 0) {
        return std::nullopt;
      }
      if (--degree == 0) {
        ready.push(it->second);
      }
    }
  }
  return order;
}

VfGraphContext::VfGraphContext(BasicBlock &block) : bb(block) {
  const auto objects = bb.ToVector<false>();
  list_indices = IndexObjects(objects);
  auto order = StableKahnOrder(bb, objects, list_indices);
  if (!order.has_value()) {
    return;
  }
  topological_order = std::move(*order);
  topological_indices = IndexObjects(topological_order);
  valid = true;
}

// A capability partition may be non-contiguous in the physical object list:
// Normalize can leave an unsupported helper between two supported nodes.  The
// Custom only depends on the partition's external inputs, so it can be placed
// anywhere after all of them and before the first external user of any
// partition output.  This keeps the list execution order valid without
// needlessly rejecting an otherwise acyclic capability partition.
NDObject *FindSafeInsertionPoint(BasicBlock &bb, const VfPartition &partition, const NodeIndex &indices) {
  bool has_input = false;
  size_t latest_input = 0;
  for (auto *input : partition.inputs) {
    const auto input_it = indices.find(input);
    if (input_it == indices.end()) {
      return nullptr;
    }
    has_input = true;
    latest_input = std::max(latest_input, input_it->second);
  }

  NodeSet members(partition.nodes.begin(), partition.nodes.end());
  NDObject *insertion_point = nullptr;
  size_t earliest_external_user = std::numeric_limits<size_t>::max();
  for (auto *output : partition.outputs) {
    for (auto *user : bb.GetUsers(output)) {
      if (members.count(user) != 0) {
        continue;
      }
      const auto user_it = indices.find(user);
      if (user_it == indices.end()) {
        return nullptr;
      }
      if (user_it->second < earliest_external_user) {
        earliest_external_user = user_it->second;
        insertion_point = user;
      }
    }
  }
  if (has_input && latest_input >= earliest_external_user) {
    return nullptr;
  }
  return insertion_point;
}

NDObject *FindSafeInsertionPoint(BasicBlock &bb, const VfPartition &partition) {
  // Rewrites mutate the list, so only proposal evaluation can use cached indices.
  return FindSafeInsertionPoint(bb, partition, IndexObjects(bb.ToVector<false>()));
}

struct WorkingPartition {
  bool alive{true};
  std::vector<NDObject *> nodes;
  size_t representative;
};

bool IsUpcast(const NDObject *node) {
  return node->GetObjectType() == kCast && ITEM_SIZE[node->lhs_->type_id_] < ITEM_SIZE[node->type_id_];
}

bool IsDowncast(const NDObject *node) {
  return node->GetObjectType() == kCast && ITEM_SIZE[node->lhs_->type_id_] > ITEM_SIZE[node->type_id_];
}

bool HasCastBoundaryBetween(const VfGraphContext &graph, const WorkingPartition &partition, size_t other_partition,
                            const NodeIndex &assignment) {
  const auto belongs_to_other = [&](NDObject *node) {
    const auto found = assignment.find(node);
    return found != assignment.end() && found->second == other_partition;
  };
  for (auto *node : partition.nodes) {
    const bool is_upcast = IsUpcast(node);
    const bool is_downcast = IsDowncast(node);
    bool has_boundary = false;
    node->ForInput([&](NDObject *input) {
      has_boundary = has_boundary || (belongs_to_other(input) && (is_upcast || IsDowncast(input)));
    });
    if (has_boundary) {
      return true;
    }
    for (auto *user : graph.bb.GetUsers(node)) {
      if (belongs_to_other(user) && (is_downcast || IsUpcast(user))) {
        return true;
      }
    }
  }
  return false;
}

void SortByIndex(std::vector<NDObject *> &objects, const NodeIndex &indices) {
  std::sort(objects.begin(), objects.end(),
            [&](NDObject *lhs, NDObject *rhs) { return indices.at(lhs) < indices.at(rhs); });
}

// A vector iteration reads either a full row, a row reused by every outer
// index (gamma/beta), or a single value per row (mean/rstd).
static bool IsVfRowBroadcast(const DimArray &src, const DimArray &dst) {
  if (dst.empty() || src.size() > dst.size()) {
    return false;
  }
  const size_t inner = dst.lead_dim();
  bool same_outer = true;
  bool scalar_outer = true;
  for (size_t d = 0; d < dst.size(); ++d) {
    const auto dim = d < src.size() ? src[d] : 1;
    if (dim != 1 && dim != dst[d]) {
      return false;
    }
    if (d > inner) {
      same_outer &= dim == dst[d];
      scalar_outer &= dim == 1;
    }
  }
  return same_outer || scalar_outer;
}

VfPartition BuildPartition(const VfGraphContext &graph, std::vector<NDObject *> nodes) {
  // Proposals and split slices are already unique and in topological order.
  VfPartition partition;
  partition.nodes = std::move(nodes);
  if (partition.nodes.empty()) {
    return partition;
  }
  partition.first_index = graph.topological_indices.at(partition.nodes.front());
  partition.last_index = graph.topological_indices.at(partition.nodes.back());

  NodeSet members(partition.nodes.begin(), partition.nodes.end());
  auto is_member = [&](NDObject *user) { return members.count(user) != 0; };
  NodeSet seen_inputs;
  for (auto *node : partition.nodes) {
    if (node->GetObjectType() != kBroadcastS) {
      node->ForInput([&](NDObject *input) {
        if (members.count(input) == 0 && seen_inputs.insert(input).second) {
          partition.inputs.push_back(input);
        }
      });
    }
    if (!graph.bb.AllUsers(node, is_member)) {
      partition.outputs.push_back(node);
    }
  }
  SortByIndex(partition.inputs, graph.topological_indices);
  // Fold at the consumer boundary so computations on compact rows keep their
  // own domain. Dynamic graphs can resolve the layout only after Normalize.
  size_t fields = partition.inputs.size() + partition.outputs.size() + 1 + VfPayloadLayout::kInputStrides;
  for (size_t i = 0; i < partition.inputs.size() && fields < kMaxPayloadWords * kPayloadSlotsPerWord; ++i) {
    auto *input = partition.inputs[i];
    if (input->GetObjectType() != kBroadcastTo ||
        (!graph.bb.is_dynamic_ && !IsVfRowBroadcast(input->lhs_->nd_.dims(), input->nd_.dims()))) {
      continue;
    }
    if (graph.bb.AllUsers(input, is_member)) {
      partition.broadcast_inputs |= 1u << i;
      ++fields;
    }
  }
  return partition;
}

size_t VfInstructionCost(const NDObject *node) {
  switch (node->GetObjectType()) {
    case kCompare:
    case kCompareS:
    case kSelect:
      return 2;
    case kCast:
      return node->lhs_->type_id_ == kInt32 && node->type_id_ == kFloat16 ? 2 : 1;
    default:
      return 1;
  }
}

VfPartitionMetrics VfSplitPolicy::Measure(const VfPartition &partition) const {
  VfPartitionMetrics metrics;
  metrics.node_count = partition.nodes.size();
  metrics.io_count = partition.inputs.size() + partition.outputs.size();
  for (auto *node : partition.nodes) {
    metrics.instruction_cost += VfInstructionCost(node);
  }
  return metrics;
}

bool VfSplitPolicy::FitsResourceLimits(const VfPartitionMetrics &metrics) const {
  return metrics.node_count <= MaxSegmentNodes() && metrics.instruction_cost <= VfFusionLimits::kMaxInstructionCost &&
         metrics.io_count <= VfFusionLimits::kMaxIO;
}

bool VfSplitPolicy::CanAttemptSplit(const VfPartitionMetrics &metrics) const {
  return graph_.valid && metrics.node_count >= 2 * MinSegmentNodes();
}

bool VfSplitPolicy::HasValidInterface(const VfPartition &partition) const {
  return !partition.inputs.empty() && !partition.outputs.empty();
}

bool VfSplitPolicy::HasSafePlacement(const VfPartition &partition) const {
  if (!graph_.valid) {
    return false;
  }
  for (auto *node : partition.nodes) {
    if (graph_.topological_indices.count(node) == 0) {
      return false;
    }
  }
  return FindSafeInsertionPoint(graph_.bb, partition, graph_.list_indices) != nullptr;
}

VfPartitionDisposition VfSplitPolicy::Classify(const VfPartition &partition) const {
  const auto metrics = Measure(partition);
  if (CanFuse(partition, metrics)) {
    return VfPartitionDisposition::kFuse;
  }
  // Interface and placement failures are not necessarily inherited by a
  // subsegment, so let the splitter evaluate every sufficiently large graph.
  return CanAttemptSplit(metrics) ? VfPartitionDisposition::kSplit : VfPartitionDisposition::kSkip;
}

bool VfSplitPolicy::CanFuse(const VfPartition &partition, const VfPartitionMetrics &metrics) const {
  return (metrics.node_count >= MinSegmentNodes() || partition.broadcast_inputs) && FitsResourceLimits(metrics) &&
         HasValidInterface(partition) && HasSafePlacement(partition);
}

std::string DataTypeCpp(DataType type) {
  switch (type) {
    case kBool:
      return "int8_t";
    case kFloat16:
      return "half";
    case kBFloat16:
      return "bfloat16_t";
    case kFloat32:
      return "float";
    case kInt32:
      return "int32_t";
    default:
      return "void";
  }
}

std::string VectorTypeCpp(DataType type) {
  switch (type) {
    case kBool:
      return "vector_s8";
    case kFloat16:
      return "vector_f16";
    case kBFloat16:
      return "vector_bf16";
    case kFloat32:
      return "vector_f32";
    case kInt32:
      return "vector_s32";
    default:
      return "void";
  }
}

struct VfIntrinsic {
  int op_type;
  const char *name;
};

template <size_t N>
const char *FindIntrinsic(const std::array<VfIntrinsic, N> &intrinsics, int op_type) {
  const auto it = std::find_if(intrinsics.begin(), intrinsics.end(),
                               [op_type](const VfIntrinsic &intrinsic) { return intrinsic.op_type == op_type; });
  return it == intrinsics.end() ? "" : it->name;
}

// Keep normalized DVM op kinds next to their CCE spellings.  Adding another
// unary, binary, or compare instruction only needs one entry here plus its
// normal capability admission.
constexpr std::array<VfIntrinsic, 4> kUnaryIntrinsics = {{
  {kSqrt, "vsqrt"},
  {kAbs, "vabs"},
  {kLog, "vln"},
  {kExp, "vexp"},
}};
constexpr std::array<VfIntrinsic, 7> kBinaryIntrinsics = {{
  {kAdd, "vadd"},
  {kSub, "vsub"},
  {kMul, "vmul"},
  {kDiv, "vdiv"},
  {kHpDiv, "HpDiv"},
  {kMaximum, "vmax"},
  {kMinimum, "vmin"},
}};
constexpr std::array<VfIntrinsic, 6> kCompareIntrinsics = {{
  {kEqual, "vcmp_eq"},
  {kNotEqual, "vcmp_ne"},
  {kGreater, "vcmp_gt"},
  {kGreaterEqual, "vcmp_ge"},
  {kLess, "vcmp_lt"},
  {kLessEqual, "vcmp_le"},
}};
constexpr std::array<VfIntrinsic, 8> kBinaryScalarIntrinsics = {{
  {kAdds, "vadds"},
  {kMuls, "vmuls"},
  {kDivs, "vdiv"},
  {ksDiv, "vdiv"},
  {kHpDivs, "HpDiv"},
  {ksHpDiv, "HpDiv"},
  {kMaximums, "vmaxs"},
  {kMinimums, "vmins"},
}};
constexpr std::array<VfIntrinsic, 6> kCompareScalarIntrinsics = {{
  {kEquals, "vcmps_eq"},
  {kNotEquals, "vcmps_ne"},
  {kGreaters, "vcmps_gt"},
  {kGreaterEquals, "vcmps_ge"},
  {kLesss, "vcmps_lt"},
  {kLessEquals, "vcmps_le"},
}};

const char *UnaryIntrinsic(int op) { return FindIntrinsic(kUnaryIntrinsics, op); }

const char *BinaryIntrinsic(int op) { return FindIntrinsic(kBinaryIntrinsics, op); }

const char *CompareIntrinsic(int op) { return FindIntrinsic(kCompareIntrinsics, op); }

const char *BinaryScalarIntrinsic(int op) { return FindIntrinsic(kBinaryScalarIntrinsics, op); }

const char *CompareScalarIntrinsic(int op) { return FindIntrinsic(kCompareScalarIntrinsics, op); }

bool IsScalarDivision(int op) { return op == kDivs || op == ksDiv || op == kHpDivs || op == ksHpDiv; }

bool HasHpDiv(const VfPartition &partition) {
  return std::any_of(partition.nodes.begin(), partition.nodes.end(), [](NDObject *node) {
    return node->type_id_ == kFloat32 &&
           ((node->GetObjectType() == kBinary && static_cast<BinaryOp *>(node)->GetOpType() == kHpDiv) ||
            (node->GetObjectType() == kBinaryS &&
             (static_cast<BinaryScalarOp *>(node)->GetOpType() == kHpDivs ||
              static_cast<BinaryScalarOp *>(node)->GetOpType() == ksHpDiv)));
  });
}

std::string FloatLiteral(float value) {
  if (std::isinf(value)) {
    return std::signbit(value) ? "(-__builtin_inff())" : "__builtin_inff()";
  }
  if (std::isnan(value)) {
    return "__builtin_nanf(\"\")";
  }
  std::ostringstream stream;
  stream << std::showpoint << std::setprecision(std::numeric_limits<float>::max_digits10) << value << 'f';
  return stream.str();
}

std::string ScalarLiteral(scode_t scalar, DataType type) {
  switch (type) {
    case kFloat16:
      return "static_cast<half>(" + FloatLiteral(static_cast<float>(Float16(static_cast<uint16_t>(scalar)))) + ")";
    case kBFloat16:
      return "static_cast<bfloat16_t>(" + FloatLiteral(static_cast<float>(BFloat16(static_cast<uint16_t>(scalar)))) +
             ")";
    case kFloat32: {
      float value;
      std::memcpy(&value, &scalar, sizeof(value));
      return FloatLiteral(value);
    }
    case kInt32:
      return "static_cast<int32_t>(" + std::to_string(static_cast<int32_t>(scalar)) + ")";
    case kBool:
      return "static_cast<int8_t>(" + std::to_string(scalar != 0) + ")";
    default:
      return "0";
  }
}

std::string BroadcastScalarLiteral(scode_t scalar, DataType type) {
  switch (type) {
    case kFloat16:
      return FloatLiteral(static_cast<float>(Float16(static_cast<uint16_t>(scalar))));
    case kBFloat16:
      return FloatLiteral(static_cast<float>(BFloat16(static_cast<uint16_t>(scalar))));
    default:
      return ScalarLiteral(scalar, type);
  }
}

uint64_t Fnv1aAppend(uint64_t hash, const std::string &text) {
  for (unsigned char c : text) {
    hash ^= c;
    hash *= 1099511628211ull;
  }
  return hash;
}

void AppendNodeAttributes(std::ostringstream &stream, NDObject *node) {
  // Every node property that affects CCE lowering belongs in this key.  That
  // keeps structurally different JIT kernels out of the same cache entry.
  if (node->GetObjectType() == kUnary) {
    stream << static_cast<UnaryOp *>(node)->GetOpType();
  } else if (node->GetObjectType() == kBinary) {
    const auto *binary = static_cast<BinaryOp *>(node);
    stream << binary->GetOpType();
    if (binary->GetOpType() == BinaryOp::kAxpy) {
      const auto *fma = static_cast<const AxpyOp *>(binary);
      stream << ':' << fma->GetScalar() << ':' << fma->IsScalarFactor() << ':' << fma->NegateProduct();
    }
  } else if (node->GetObjectType() == kFma) {
    stream << static_cast<FmaOp *>(node)->NegateProduct();
  } else if (node->GetObjectType() == kCompare) {
    stream << static_cast<CompareOp *>(node)->GetCmpType();
  } else if (node->GetObjectType() == kBinaryS) {
    const auto *binary = static_cast<BinaryScalarOp *>(node);
    stream << binary->GetOpType() << ':' << binary->GetScalar();
  } else if (node->GetObjectType() == kCompareS) {
    const auto *compare = static_cast<CompareScalarOp *>(node);
    stream << compare->GetCmpType() << ':' << compare->GetScalar();
  } else if (node->GetObjectType() == kBroadcastS) {
    stream << static_cast<BroadcastScalarOp *>(node)->GetScalar();
  } else if (node->GetObjectType() == kCast) {
    stream << node->lhs_->type_id_ << '>' << node->type_id_;
  }
}

void AppendNodeDescriptor(std::ostringstream &stream, NDObject *node,
                          const std::unordered_map<NDObject *, size_t> &input_ids,
                          const std::unordered_map<NDObject *, size_t> &node_ids) {
  stream << node->GetObjectType() << ':' << node->type_id_ << ':';
  AppendNodeAttributes(stream, node);
  stream << '(';
  node->ForInput([&](NDObject *input) {
    if (auto it = input_ids.find(input); it != input_ids.end()) {
      stream << 'i' << it->second;
    } else {
      stream << 'n' << node_ids.at(input);
    }
    stream << ',';
  });
  stream << ")|";
}

std::string DescriptorKey(const VfPartition &partition) {
  std::unordered_map<NDObject *, size_t> input_ids;
  std::unordered_map<NDObject *, size_t> node_ids;
  for (size_t i = 0; i < partition.inputs.size(); ++i) {
    input_ids.emplace(partition.inputs[i], i);
  }
  for (size_t i = 0; i < partition.nodes.size(); ++i) {
    node_ids.emplace(partition.nodes[i], i);
  }

  std::ostringstream oss;
  // Bump this whenever emitted host/device source or its ABI changes so a
  // persistent DVM_VF_JIT_CACHE_DIR never reuses an incompatible artifact.
  oss << kVfCodegenVersion << '|' << partition.broadcast_inputs << '|';
  for (auto *input : partition.inputs) {
    oss << input->type_id_ << ',';
  }
  for (auto *node : partition.nodes) {
    AppendNodeDescriptor(oss, node, input_ids, node_ids);
  }
  oss << "out:";
  for (auto *output : partition.outputs) {
    oss << node_ids.at(output) << ':' << output->type_id_ << ',';
  }
  return oss.str();
}

std::string HashNamespace(const VfPartition &partition) {
  auto hash = Fnv1aAppend(1469598103934665603ull, DescriptorKey(partition));
  std::ostringstream oss;
  oss << "vf_" << std::hex << std::setw(16) << std::setfill('0') << hash;
  return oss.str();
}

std::string EntryName(const std::string &nspace) { return nspace + "_entry"; }

struct VfCompileUnit {
  std::string nspace;
  const VfPartition *partition;
};

std::vector<VfCompileUnit> BuildCompileUnits(const std::vector<VfPartition> &partitions) {
  std::vector<VfCompileUnit> units;
  std::unordered_set<std::string> seen;
  units.reserve(partitions.size());
  seen.reserve(partitions.size());
  for (const auto &partition : partitions) {
    auto nspace = HashNamespace(partition);
    if (seen.insert(nspace).second) {
      units.push_back({std::move(nspace), &partition});
    }
  }
  std::sort(units.begin(), units.end(),
            [](const VfCompileUnit &lhs, const VfCompileUnit &rhs) { return lhs.nspace < rhs.nspace; });
  return units;
}

std::string HashBundleNamespace(const std::vector<VfCompileUnit> &units) {
  auto hash = Fnv1aAppend(1469598103934665603ull, std::string(kVfCodegenVersion) + "|bundle|");
  for (const auto &unit : units) {
    hash = Fnv1aAppend(hash, unit.nspace + '|');
  }
  std::ostringstream oss;
  oss << "vf_bundle_" << std::hex << std::setw(16) << std::setfill('0') << hash;
  return oss.str();
}

std::string RunCommand(const std::vector<std::string> &command, const char *error_message) {
  std::string output;
  int fd[2];
  if (pipe(fd) != 0) {
    const std::string message = std::string(error_message) + ": " + std::strerror(errno);
    DvmException(message.c_str());
    return {};
  }
  const auto pid = fork();
  if (pid == 0) {
    close(fd[0]);
    dup2(fd[1], STDOUT_FILENO);
    dup2(fd[1], STDERR_FILENO);
    close(fd[1]);
    unsetenv("LD_PRELOAD");
    std::vector<char *> argv;
    argv.reserve(command.size() + 1);
    for (const auto &arg : command) {
      argv.push_back(const_cast<char *>(arg.c_str()));
    }
    argv.push_back(nullptr);
    execvp(argv[0], argv.data());
    _exit(127);
  }
  if (pid < 0) {
    close(fd[0]);
    close(fd[1]);
    const std::string message = std::string(error_message) + ": " + std::strerror(errno);
    DvmException(message.c_str());
    return {};
  }
  close(fd[1]);
  std::array<char, 4096> buffer{};
  ssize_t size;
  while ((size = read(fd[0], buffer.data(), buffer.size())) > 0) {
    output.append(buffer.data(), static_cast<size_t>(size));
  }
  close(fd[0]);
  int status = 0;
  if (waitpid(pid, &status, 0) == -1) {
    const std::string message = std::string(error_message) + ": " + std::strerror(errno);
    DvmException(message.c_str());
    return {};
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    const std::string message = std::string(error_message) + ": " + output;
    DvmException(message.c_str());
    return {};
  }
  return output;
}

std::filesystem::path FindCacheRoot() {
  if (const char *cache = std::getenv("DVM_VF_JIT_CACHE_DIR"); cache != nullptr && *cache != '\0') {
    return cache;
  }
  return std::filesystem::current_path() / "vf_fusion";
}

std::string PayloadFieldExpr(size_t field) {
  std::ostringstream oss;
  oss << "((pc[" << field / kPayloadSlotsPerWord << "] >> "
      << (kPayloadSlotsPerWord - 1 - field % kPayloadSlotsPerWord) * kPayloadSlotBits << ") & 0x" << std::hex
      << kPayloadSlotMask << "u)";
  return oss.str();
}

// The device source emitter consumes this immutable program description.  The
// graph-specific discovery (input order, node operands, payload ABI and vector
// layout) is therefore kept out of the generated-source string builder.
VfProgram::VfProgram(const VfPartition &partition, std::string nspace)
    : partition(partition),
      nspace(std::move(nspace)),
      payload(partition),
      max_type_size(MaxDataTypeByteSize(partition)),
      block_element_type(max_type_size == sizeof(uint8_t)    ? "uint8_t"
                         : max_type_size == sizeof(uint16_t) ? "uint16_t"
                                                             : "uint32_t"),
      mask_suffix(max_type_size == sizeof(uint8_t)    ? "b8"
                  : max_type_size == sizeof(uint16_t) ? "b16"
                                                      : "b32"),
      mask_name(std::string("mask_") + mask_suffix) {
  instructions.reserve(partition.nodes.size());
  for (auto *node : partition.nodes) {
    instructions.push_back({node, GetInputList(node)});
  }
}

const char *VfProgram::BlockElementType() const { return block_element_type; }

VfFusionOp::VfFusionOp(const VfPartition &partition, uint64_t func_id)
    : CustomOp(partition.inputs.front(), partition.inputs.size() > 1 ? partition.inputs[1] : nullptr,
               partition.outputs.front()->type_id_),
      input_count_(partition.inputs.size()),
      output_count_(partition.outputs.size()),
      broadcast_inputs_(partition.broadcast_inputs),
      payload_(partition),
      xout_data_(this, output_count_ - 1) {
  ASSERT(input_count_ > 0 && output_count_ > 0);
  ASSERT(input_count_ + output_count_ <= VfFusionLimits::kMaxIO);
  if (!partition.nodes.empty() &&
      std::all_of(partition.nodes.begin(), partition.nodes.end(),
                  [](const NDObject *node) { return node->SharedNdd() && node->InplaceProp(); })) {
    SetFlag(OBJ_FLAG_CUSTOM_ELEMWISE);
  }
  func_id_ = func_id;
  shape_ = *partition.outputs.front()->shape_ref_;
  if (input_count_ > 2) {
    xhs_data_.in_num = static_cast<int>(input_count_ - 2);
    xhs_data_.free_mask = 0;
    for (size_t i = 0; i < input_count_ - 2; ++i) {
      xhs_data_.data[i] = partition.inputs[i + 2];
    }
    SetXhs(&xhs_data_);
  }
  for (size_t i = 1; i < output_count_; ++i) {
    const auto type = partition.outputs[i]->type_id_;
    xout_types_[i - 1] = type;
    auto *output = xout_data_.data[i - 1];
    output->type_id_ = type;
    output->shape_ref_ = &shape_;
    output->nd_ = nd_;
  }
  if (output_count_ > 1) {
    SetXOut(&xout_data_);
  }

  for (size_t i = 0; i < output_count_; ++i) {
    const auto out_size = ITEM_SIZE[partition.outputs[i]->type_id_];
    for (size_t j = 0; j < input_count_; ++j) {
      if (ITEM_SIZE[partition.inputs[j]->type_id_] >= out_size) {
        reuse_data_[i].input_mask |= 1u << j;
      }
    }
  }
  SetReuseTable(reuse_data_);
}

NDObject *&VfFusionOp::Input(size_t i) { return i == 0 ? lhs_ : i == 1 ? rhs_ : xhs_data_.data[i - 2]; }

NDObject *VfFusionOp::Clone(CloneHelper &h) {
  VfPartition partition;
  partition.broadcast_inputs = broadcast_inputs_;
  partition.inputs.reserve(input_count_);
  size_t slot = 0;
  for (size_t i = 0; i < input_count_; ++i) {
    auto *original = (broadcast_inputs_ & (1u << i)) ? folded_inputs_[slot++] : nullptr;
    partition.inputs.push_back(h.GetClone(original ? original : Input(i)));
  }
  }

  partition.outputs.reserve(output_count_);
  for (size_t i = 0; i < output_count_; ++i) {
    partition.outputs.push_back(Output(i));
  }

  auto *clone = new VfFusionOp(partition, func_id_);
  clone->SetFlag(flags_ & OBJ_FLAG_CUSTOM_ELEMWISE);
  for (int i = 0; i < xout_data_.out_num; ++i) {
    h.SetClone(xout_data_.data[i], clone->xout_data_.data[i]);
  }
  return clone;
}

void VfFusionOp::Normalize(std::vector<NDObject *> &) {
  ForEachBroadcastInput([&](size_t i, NDObject *&broadcast) {
    if (broadcast) {
      Input(i) = broadcast;
      broadcast = nullptr;
    }
  });
  ndd_.Reset(lhs_->nd_.dims());
  shape_.Resize(ndd_.size());
  for (size_t i = 0; i < ndd_.size(); ++i) {
    shape_[i] = ndd_.dims[ndd_.size() - 1 - i];
  }
  for (int i = 0; i < xout_data_.out_num; ++i) {
    auto *output = xout_data_.data[i];
    output->type_id_ = xout_types_[i];
    output->shape_ref_ = &shape_;
    output->nd_ = nd_;
  }
}

bool VfFusionOp::FoldBroadcastInputs() {
  bool changed = false;
  ForEachBroadcastInput([&](size_t i, NDObject *&original) {
    auto *&input = Input(i);
    if (!original && input->GetObjectType() == kBroadcastTo &&
        input->nd_.dims() == nd_.dims() && IsVfRowBroadcast(input->lhs_->nd_.dims(), nd_.dims())) {
      original = input;
      original->SetFlag(OBJ_FLAG_VF_FOLDED_BROADCAST);
      input = original->lhs_;
      changed = true;
    }
  });
  return changed;
}

void FoldVfBroadcastInputs(std::vector<NDObject *> &objects) {
  bool changed = false;
  for (auto *op : objects) {
    if (op->GetObjectType() == kCustom) {
      if (auto *vf = dynamic_cast<VfFusionOp *>(op)) {
        changed |= vf->FoldBroadcastInputs();
      }
    }
  }
  if (!changed) return;
  // Later graph rewrites can leave another consumer of a candidate broadcast.
  for (auto *op : objects) {
    op->ForInput([](NDObject *input) { input->flags_ &= ~OBJ_FLAG_VF_FOLDED_BROADCAST; });
  }
  objects.erase(std::remove_if(objects.begin(), objects.end(), [](NDObject *op) {
    if (!op->CheckFlag(OBJ_FLAG_VF_FOLDED_BROADCAST)) return false;
    op->flags_ &= ~OBJ_FLAG_VF_FOLDED_BROADCAST;
    return true;
  }), objects.end());
}

void VfFusionOp::FoldProp(PropRange &range) {
  ForEachBroadcastInput([&](size_t i, NDObject *original) {
    if (original) {
      BroadReduceFoldProp<PropRange::BROADCAST>(Input(i)->nd_.dims(), ndd_.dims, range);
    }
  });
}

void VfFusionOp::TileCollect(TileInfo &info) {
  info.code_reserve += payload_.extra_code_bytes;
  ForEachBroadcastInput([&](size_t i, NDObject *original) {
    if (original) {
      BroadReduceTileCollect<PropRange::BROADCAST>(Input(i)->nd_.dims(), ndd_.dims, info);
    }
  });
}

uint64_t VfFusionOp::EmitEx(uint64_t *payload) {
  std::array<uint64_t, kMaxPayloadWords * kPayloadSlotsPerWord> values{};
  size_t field = 0;
  for (size_t i = 0; i < input_count_; ++i) {
    values[field++] = Input(i)->xbuf_;
  }
  for (size_t i = 0; i < output_count_; ++i) {
    values[field++] = Output(i)->xbuf_;
  }
  values[field++] = nd_.stride_back();
  if (broadcast_inputs_) {
    const auto width = nd_.lead_stride();
    const size_t layout = field;
    field += VfPayloadLayout::kInputStrides;
    bool all_dense = true;
    uint32_t scalar_inputs = 0;
    int64_t group = nd_.stride_back() / width;
    int64_t group_stride = group;
    ForEachBroadcastInput([&](size_t i, NDObject *original) {
      const auto &src = Input(i)->nd_;
      if (!original || src.dims() == nd_.dims()) {
        values[field++] = width;
        return;
      }
      all_dense = false;
      if (src[nd_.lead_idx()] != 1) {
        values[field++] = 0;  // reuse the same vector in every row
      } else {
        scalar_inputs |= 1u << i;
        values[field++] = src.lead_dim() != 1;
        // Row scalars share the output's outer shape; their first live
        // dimension may be padded in UB between two groups of rows.
        if (src.lead_dim() > 1 && src.lead_dim() < group && src.lead_stride() != src.lead_dim()) {
          group = src.lead_dim();
          group_stride = src.lead_stride();
        }
      }
    });
    values[layout + VfPayloadLayout::kWidth] = all_dense ? nd_.stride_back() : width;
    values[layout + VfPayloadLayout::kScalarInputs] = scalar_inputs;
    values[layout + VfPayloadLayout::kRowsPerGroup] = all_dense ? 1 : group;
    values[layout + VfPayloadLayout::kGroupStride] = group_stride;
  }
  ASSERT(field == payload_.field_count);
  for (size_t i = 0; i < payload_.word_count; ++i) {
    payload[i] = 0;
  }
  for (size_t i = 0; i < field; ++i) {
    payload[i / kPayloadSlotsPerWord] |= (values[i] & kPayloadSlotMask)
                                         << ((kPayloadSlotsPerWord - 1 - i % kPayloadSlotsPerWord) * kPayloadSlotBits);
  }
  return payload_.word_count;
}

// This owns only node-to-intrinsic lowering.  Generic unary/binary/compare
// additions use the tables above; a special normalized node adds one focused
// Emit* method here without touching the vec-scope plumbing.
VfCceInstructionEmitter::VfCceInstructionEmitter(std::ostringstream &source, const VfProgram &program,
                                                 const VfValueNames &values)
    : source_(source), program_(program), values_(values) {}

void VfCceInstructionEmitter::Emit(size_t index, const VfInstruction &instruction) const {
  switch (instruction.node->GetObjectType()) {
    case kUnary:
      EmitUnary(instruction);
      break;
    case kBinary:
      EmitBinary(instruction);
      break;
    case kBinaryS:
      EmitBinaryScalar(index, instruction);
      break;
    case kCast:
      EmitCast(index, instruction);
      break;
    case kCompare:
      EmitCompare(index, instruction);
      break;
    case kCompareS:
      EmitCompareScalar(index, instruction);
      break;
    case kBroadcastS:
      break;
    case kFma:
      EmitFma(instruction);
      break;
    case kSelect:
      EmitSelect(index, instruction);
      break;
    default:
      break;
  }
}

const std::string &VfCceInstructionEmitter::Value(NDObject *node) const { return values_.at(node); }

void VfCceInstructionEmitter::EmitUnary(const VfInstruction &instruction) const {
  source_ << "      " << UnaryIntrinsic(static_cast<UnaryOp *>(instruction.node)->GetOpType()) << '('
          << Value(instruction.node) << ", " << Value(instruction.inputs[0]) << ", " << program_.mask_name
          << ", MODE_ZEROING);\n";
}

void VfCceInstructionEmitter::EmitBinary(const VfInstruction &instruction) const {
  const auto *binary = static_cast<BinaryOp *>(instruction.node);
  if (binary->GetOpType() == BinaryOp::kAxpy) {
    EmitFma(instruction);
    return;
  }
  source_ << "      " << BinaryIntrinsic(binary->GetOpType()) << '('
          << Value(instruction.node) << ", " << Value(instruction.inputs[0]) << ", " << Value(instruction.inputs[1])
          << ", " << program_.mask_name << ", MODE_ZEROING);\n";
}

void VfCceInstructionEmitter::EmitBinaryScalar(size_t index, const VfInstruction &instruction) const {
  const auto *binary = static_cast<BinaryScalarOp *>(instruction.node);
  const int op_type = binary->GetOpType();
  auto lhs = Value(instruction.inputs[0]);
  std::string rhs;
  const char *intrinsic;
  if (IsScalarDivision(op_type)) {
    intrinsic = BinaryScalarIntrinsic(op_type);
    rhs = "vscalar" + std::to_string(index);
    if (op_type == ksDiv || op_type == ksHpDiv) {
      std::swap(lhs, rhs);
    }
  } else {
    intrinsic = BinaryScalarIntrinsic(op_type);
    rhs = ScalarLiteral(binary->GetScalar(), binary->type_id_);
  }
  source_ << "      " << intrinsic << '(' << Value(instruction.node) << ", " << lhs << ", " << rhs << ", "
          << program_.mask_name << ", MODE_ZEROING);\n";
}

void VfCceInstructionEmitter::EmitCast(size_t index, const VfInstruction &instruction) const {
  const auto source_type = instruction.inputs[0]->type_id_;
  const auto target_type = instruction.node->type_id_;
  if (source_type == kInt32 && target_type == kFloat16) {
    source_ << "      vcvt(cast_tmp" << index << ", " << Value(instruction.inputs[0]) << ", " << program_.mask_name
            << ", VfRound<ROUND::A>());\n";
    source_ << "      vcvt(" << Value(instruction.node) << ", cast_tmp" << index << ", " << program_.mask_name
            << ", VfRound<ROUND::A>(), RS_ENABLE, PART_EVEN);\n";
    return;
  }
  source_ << "      vcvt(" << Value(instruction.node) << ", " << Value(instruction.inputs[0]) << ", "
          << program_.mask_name;
  if (source_type == kFloat32 && target_type == kFloat16) {
    source_ << ", VfRound<ROUND::R>(), RS_ENABLE, PART_EVEN";
  } else if (source_type == kFloat32 && target_type == kBFloat16) {
    source_ << ", VfRound<ROUND::R>(), RS_ENABLE, PART_EVEN";
  } else if (source_type == kFloat32 && target_type == kInt32) {
    source_ << ", VfRound<ROUND::A>(), RS_ENABLE";
  } else if (source_type == kFloat16 && target_type == kBool) {
    source_ << ", VfRound<ROUND::A>(), RS_ENABLE, PART_EVEN";
  } else if (source_type == kFloat16 && target_type == kInt32) {
    source_ << ", VfRound<ROUND::Z>(), PART_EVEN";
  } else if (source_type == kBFloat16 && target_type == kInt32) {
    source_ << ", VfRound<ROUND::A>(), RS_ENABLE, PART_EVEN";
  } else if (source_type == kInt32 && target_type == kFloat32) {
    source_ << ", VfRound<ROUND::A>()";
  } else {
    source_ << ", PART_EVEN";
  }
  source_ << ");\n";
}

void VfCceInstructionEmitter::EmitCompareResult(size_t index, const VfInstruction &instruction, const char *intrinsic,
                                                const std::string &rhs) const {
  const int type = instruction.node->type_id_;
  source_ << "      " << intrinsic << "(pred" << index << ", " << Value(instruction.inputs[0]) << ", " << rhs << ", "
          << program_.mask_name << ");\n";
  source_ << "      vsel(" << Value(instruction.node) << ", one_" << type << ", zero_" << type << ", pred" << index
          << ");\n";
}

void VfCceInstructionEmitter::EmitCompare(size_t index, const VfInstruction &instruction) const {
  const auto *compare = static_cast<CompareOp *>(instruction.node);
  EmitCompareResult(index, instruction, CompareIntrinsic(compare->GetCmpType()), Value(instruction.inputs[1]));
}

void VfCceInstructionEmitter::EmitCompareScalar(size_t index, const VfInstruction &instruction) const {
  const auto *compare = static_cast<CompareScalarOp *>(instruction.node);
  EmitCompareResult(index, instruction, CompareScalarIntrinsic(compare->GetCmpType()),
                    ScalarLiteral(compare->GetScalar(), instruction.node->type_id_));
}

void VfCceInstructionEmitter::EmitFma(const VfInstruction &instruction) const {
  if (instruction.node->GetObjectType() == kBinary) {
    const auto *fma = static_cast<AxpyOp *>(instruction.node);
    if (fma->IsScalarFactor()) {
      const auto scalar = fma->GetScalar() ^ (fma->NegateProduct() ? 0x80000000u : 0u);
      source_ << "      " << Value(instruction.node) << " = " << Value(instruction.inputs[1]) << ";\n";
      source_ << "      vaxpy(" << Value(instruction.node) << ", " << Value(instruction.inputs[0]) << ", "
              << ScalarLiteral(scalar, kFloat32) << ", " << program_.mask_name << ", MODE_ZEROING);\n";
      return;
    }
  }
  auto rhs = Value(instruction.inputs[1]);
  std::string addend;
  bool negate_product;
  if (instruction.node->GetObjectType() == kFma) {
    addend = Value(instruction.inputs[2]);
    negate_product = static_cast<FmaOp *>(instruction.node)->NegateProduct();
  } else {
    const auto *fma = static_cast<AxpyOp *>(instruction.node);
    // Keep the scalar in its own register; vmadd takes three vector operands.
    source_ << "      { vector_f32 fma_scalar; vbr(fma_scalar, "
            << ScalarLiteral(fma->GetScalar(), kFloat32) << ");\n";
    addend = "fma_scalar";
    negate_product = fma->NegateProduct();
  }
  const auto &result = Value(instruction.node);
  source_ << "      " << result << " = " << Value(instruction.inputs[0]) << ";\n";
  if (negate_product) {
    source_ << "      vneg(" << result << ", " << result << ", " << program_.mask_name << ", MODE_ZEROING);\n";
  }
  source_ << "      vmadd(" << result << ", " << rhs << ", " << addend << ", "
          << program_.mask_name << ", MODE_ZEROING);\n";
  if (instruction.node->GetObjectType() != kFma) source_ << "      }\n";
}

void VfCceInstructionEmitter::EmitSelect(size_t index, const VfInstruction &instruction) const {
  // ForInput order is lhs, rhs, then xhs condition.
  source_ << "      { vector_bool select_pred" << index << "; vcmps_ne(select_pred" << index << ", "
          << Value(instruction.inputs[2]) << ", (" << DataTypeCpp(instruction.inputs[2]->type_id_) << ")0, "
          << program_.mask_name << "); vsel(" << Value(instruction.node) << ", " << Value(instruction.inputs[0]) << ", "
          << Value(instruction.inputs[1]) << ", select_pred" << index << "); }\n";
}

VfCceSourceEmitter::VfCceSourceEmitter(const VfProgram &program, std::string registration_namespace)
    : program_(program), registration_namespace_(std::move(registration_namespace)) {
  BuildProgramState();
}

void VfCceSourceEmitter::BuildProgramState() {
  for (size_t i = 0; i < program_.partition.inputs.size(); ++i) {
    values_.emplace(program_.partition.inputs[i], "vin" + std::to_string(i));
  }
  for (size_t i = 0; i < program_.instructions.size(); ++i) {
    const auto &instruction = program_.instructions[i];
    values_.emplace(instruction.node, "v" + std::to_string(i));
    if (instruction.node->GetObjectType() == kCompare || instruction.node->GetObjectType() == kCompareS) {
      compare_types_[instruction.node->type_id_] = true;
    }
  }
}

static constexpr char kHpDivSource[] = R"(
#include "reg_compute/kernel_reg_compute_vec_binary_intf.h"
static constexpr AscendC::Reg::DivSpecificMode kHpDivMode = {
    AscendC::Reg::MaskMergeMode::ZEROING, true, AscendC::DivAlgo::PRECISION_0ULP_FTZ_TRUE};
template <typename MergeMode>
__aicore_inline__ void HpDiv(vector_f32 &dst, vector_f32 &src0, vector_f32 &src1, vector_bool &mask, MergeMode) {
  AscendC::Reg::RegTensor<float> dstReg;
  AscendC::Reg::RegTensor<float> src0Reg;
  AscendC::Reg::RegTensor<float> src1Reg;
  src0Reg.reg[0] = src0;
  src1Reg.reg[0] = src1;
  AscendC::Reg::Div<float, &kHpDivMode, AscendC::Reg::RegTensor<float>>(dstReg, src0Reg, src1Reg, mask);
  dst = dstReg.reg[0];
}
)";

std::string BuildVfPreamble(const std::string &registration_namespace, bool use_hpdiv) {
  std::ostringstream source;
  source << "#define __aicore_inline__ static[aicore] __attribute__((always_inline))\n";
  source << "#include <stdint.h>\n#include <type_traits>\n\n";
  // CCEC's standalone JIT preamble does not provide vm_aiv.h's helper.
  source << "#ifndef BlockNum\n#define BlockNum(x) (CCE_VL / sizeof(x))\n#endif\n\n";
  source << "template <ROUND R> __aicore_inline__ auto VfRound() { return std::integral_constant<ROUND, R>(); }\n\n";
  source << "extern \"C\" __global__ [aicore] void dvm_custom_" << registration_namespace
         << "(uint64_t) { pipe_barrier(PIPE_ALL); }\n\n";
  if (use_hpdiv) {
    source << kHpDivSource;
  }
  return source.str();
}

std::string VfCceSourceEmitter::Emit(bool include_preamble) {
  if (include_preamble) {
    source_ << BuildVfPreamble(registration_namespace_, HasHpDiv(program_.partition));
  }
  EmitEntryPoint();
  return source_.str();
}

void VfCceSourceEmitter::EmitEntryPoint() {
  const auto mask = program_.partition.broadcast_inputs;
  if (mask) {
    source_ << "template <unsigned ScalarInputs> __aicore_inline__ void " << program_.nspace
            << "_rows(__gm__ uint64_t *__restrict__ pc) {\n";
  } else {
    source_ << "extern \"C\" [aicore] void " << EntryName(program_.nspace)
            << "(__gm__ uint64_t *__restrict__ pc, uint64_t, uint64_t) {\n";
  }
  EmitPayloadBindings();
  source_ << "  __VEC_SCOPE__ {\n";
  EmitDeclarations();
  EmitBroadcastConstants();
  EmitChunkLoop();
  source_ << "  }\n}\n";
  if (mask) {
    const auto mask_field = program_.partition.inputs.size() + program_.partition.outputs.size() + 1 +
                            VfPayloadLayout::kScalarInputs;
    source_ << "extern \"C\" [aicore] void " << EntryName(program_.nspace)
            << "(__gm__ uint64_t *__restrict__ pc, uint64_t, uint64_t) {\n"
            << "  switch (" << program_.payload.DecodeField(mask_field) << ") {\n";
    // Dispatch once on the scalar core. The payload limit admits at most four
    // broadcast operands, so each SIMD loop has a fixed set of BRC loads.
    for (auto subset = mask; subset; subset = (subset - 1) & mask) {
      source_ << "    case " << subset << ": " << program_.nspace << "_rows<" << subset << ">(pc); break;\n";
    }
    source_ << "    default: " << program_.nspace << "_rows<0>(pc); break;\n  }\n}\n";
  }
}

void VfCceSourceEmitter::EmitPayloadBindings() {
  size_t field = 0;
  for (size_t i = 0; i < program_.partition.inputs.size(); ++i, ++field) {
    const auto type = program_.partition.inputs[i]->type_id_;
    source_ << "  __ubuf__ " << DataTypeCpp(type) << " *in" << i << " = (__ubuf__ " << DataTypeCpp(type) << " *)"
            << program_.payload.DecodeField(field) << ";\n";
  }
  for (size_t i = 0; i < program_.partition.outputs.size(); ++i, ++field) {
    const auto type = program_.partition.outputs[i]->type_id_;
    source_ << "  __ubuf__ " << DataTypeCpp(type) << " *out" << i << " = (__ubuf__ " << DataTypeCpp(type) << " *)"
            << program_.payload.DecodeField(field) << ";\n";
  }
  source_ << "  uint32_t count = static_cast<uint32_t>(" << program_.payload.DecodeField(field++) << ");\n";
  if (program_.partition.broadcast_inputs) {
    source_ << "  uint32_t width = " << program_.payload.DecodeField(field++) << ";\n";
    ++field;  // scalar input mask, consumed by the entry point
    source_ << "  uint16_t rows = " << program_.payload.DecodeField(field++) << ";\n";
    source_ << "  uint32_t groupStride = " << program_.payload.DecodeField(field++) << ";\n";
    source_ << "  uint16_t groups = count / (rows * width);\n";
    for (size_t i = 0; i < program_.partition.inputs.size(); ++i) {
      if (program_.partition.broadcast_inputs & (1u << i)) {
        source_ << "  uint32_t stride" << i << " = " << program_.payload.DecodeField(field++) << ";\n";
      }
    }
  }
}

void VfCceSourceEmitter::EmitDeclarations() {
  for (size_t i = 0; i < program_.partition.inputs.size(); ++i) {
    source_ << "    " << VectorTypeCpp(program_.partition.inputs[i]->type_id_) << " vin" << i << ";\n";
  }
  for (size_t i = 0; i < program_.instructions.size(); ++i) {
    const auto &instruction = program_.instructions[i];
    source_ << "    " << VectorTypeCpp(instruction.node->type_id_) << " v" << i << ";\n";
    if (instruction.node->GetObjectType() == kBinaryS &&
        IsScalarDivision(static_cast<BinaryScalarOp *>(instruction.node)->GetOpType())) {
      source_ << "    " << VectorTypeCpp(instruction.node->type_id_) << " vscalar" << i << ";\n";
    }
    if (instruction.node->GetObjectType() == kCast && instruction.inputs[0]->type_id_ == kInt32 &&
        instruction.node->type_id_ == kFloat16) {
      source_ << "    vector_f32 cast_tmp" << i << ";\n";
    }
    if (instruction.node->GetObjectType() == kCompare || instruction.node->GetObjectType() == kCompareS) {
      source_ << "    vector_bool pred" << i << ";\n";
    }
  }
  for (int type = kBool; type < kDataTypeEnd; ++type) {
    if (compare_types_[type]) {
      const auto data_type = static_cast<DataType>(type);
      source_ << "    " << VectorTypeCpp(data_type) << " zero_" << type << ";\n";
      source_ << "    " << VectorTypeCpp(data_type) << " one_" << type << ";\n";
    }
  }
  const char *dist_suffix = program_.max_type_size == sizeof(uint8_t)    ? "B8"
                            : program_.max_type_size == sizeof(uint16_t) ? "B16"
                                                                         : "B32";
  source_ << "    constexpr auto dist_" << program_.mask_suffix
          << " = std::integral_constant<DistVST, DistVST::DIST_NORM_" << dist_suffix << ">();\n";
  source_ << "    constexpr uint32_t sregLower = BlockNum(" << program_.BlockElementType() << ");\n";
}

void VfCceSourceEmitter::EmitBroadcastConstants() {
  for (size_t i = 0; i < program_.instructions.size(); ++i) {
    const auto &instruction = program_.instructions[i];
    if (instruction.node->GetObjectType() == kBroadcastS) {
      const auto *broadcast = static_cast<BroadcastScalarOp *>(instruction.node);
      source_ << "    vbr(v" << i << ", "
              << BroadcastScalarLiteral(broadcast->GetScalar(), instruction.node->type_id_) << ");\n";
      continue;
    }
    if (instruction.node->GetObjectType() != kBinaryS) {
      continue;
    }
    const auto *binary = static_cast<BinaryScalarOp *>(instruction.node);
    if (IsScalarDivision(binary->GetOpType())) {
      source_ << "    vbr(vscalar" << i << ", " << ScalarLiteral(binary->GetScalar(), instruction.node->type_id_)
              << ");\n";
    }
  }
  for (int type = kBool; type < kDataTypeEnd; ++type) {
    if (compare_types_[type]) {
      const auto data_type = static_cast<DataType>(type);
      source_ << "    vbr(zero_" << type << ", (" << DataTypeCpp(data_type) << ")0);\n";
      source_ << "    vbr(one_" << type << ", (" << DataTypeCpp(data_type) << ")1);\n";
    }
  }
}

void VfCceSourceEmitter::EmitChunkLoop() {
  const auto mask = program_.partition.broadcast_inputs;
  const char *width = mask ? "width" : "count";
  source_ << "    uint16_t repeat = static_cast<uint16_t>((" << width << " + sregLower - 1) / sregLower);\n";
  if (mask) {
    source_ << "    for (uint16_t g = 0; g < groups; ++g) {\n";
    source_ << "    for (uint16_t r = 0; r < rows; ++r) {\n";
    source_ << "      uint32_t row = g * rows + r;\n";
    for (size_t i = 0; i < program_.partition.inputs.size(); ++i) {
      if (mask & (1u << i)) {
        auto type = program_.partition.inputs[i]->type_id_;
        source_ << "      if constexpr (ScalarInputs & " << (1u << i) << ") vlds(vin" << i << ", in" << i
                << ", (g * groupStride + r) * stride" << i << ", BRC_B" << ITEM_SIZE[type] * 8 << ");\n";
      }
    }
  }
  source_ << "    uint32_t remaining = " << width << ";\n";
  source_ << "    for (uint16_t i = 0; i < repeat; ++i) {\n";
  source_ << "      uint32_t offset = " << (mask ? "row * width + " : "") << "i * sregLower;\n";
  source_ << "      vector_bool " << program_.mask_name << " = plt_" << program_.mask_suffix
          << "(remaining, POST_UPDATE);\n";
  EmitLoads();
  EmitInstructions();
  EmitStores();
  source_ << "    }\n";
  if (mask) {
    source_ << "    }\n    }\n";
  }
}

void VfCceSourceEmitter::EmitLoads() {
  for (size_t i = 0; i < program_.partition.inputs.size(); ++i) {
    const bool broadcast = program_.partition.broadcast_inputs & (1u << i);
    source_ << "      ";
    if (broadcast) {
      source_ << "if constexpr (!(ScalarInputs & " << (1u << i) << ")) ";
    }
    source_ << "vlds(vin" << i << ", in" << i << ", ";
    if (broadcast) {
      source_ << "row * stride" << i << " + i * sregLower";
    } else {
      source_ << "offset";
    }
    source_ << ", " << LoadDistribution(program_.partition.inputs[i]->type_id_, program_.max_type_size) << ");\n";
  }
}

void VfCceSourceEmitter::EmitInstructions() {
  VfCceInstructionEmitter instruction_emitter(source_, program_, values_);
  for (size_t i = 0; i < program_.instructions.size(); ++i) {
    instruction_emitter.Emit(i, program_.instructions[i]);
  }
}

void VfCceSourceEmitter::EmitStores() {
  for (size_t i = 0; i < program_.partition.outputs.size(); ++i) {
    auto *output = program_.partition.outputs[i];
    source_ << "      vsts(" << values_.at(output) << ", out" << i << ", offset"
            << ", " << StoreDistribution(output->type_id_, program_.max_type_size) << ", " << program_.mask_name
            << ");\n";
  }
}

std::string BuildVfBundleCceSource(const std::vector<VfCompileUnit> &units, const std::string &bundle_namespace,
                                   bool use_hpdiv) {
  std::string source = BuildVfPreamble(bundle_namespace, use_hpdiv);
  for (const auto &unit : units) {
    const VfProgram program(*unit.partition, unit.nspace);
    source += VfCceSourceEmitter(program, bundle_namespace).Emit(false);
  }
  return source;
}

VfFusionCompiler::FunctionMap ResolveFunctions(const std::vector<VfCompileUnit> &units,
                                               const std::string &registration_namespace) {
  VfFusionCompiler::FunctionMap functions;
  for (const auto &unit : units) {
    const auto full_name = registration_namespace + "/" + EntryName(unit.nspace);
    functions.emplace(unit.nspace, g_system.GetCustomFunc(full_name));
  }
  return functions;
}

void CompileVfSource(const std::string &source_path, const std::string &binary_path, bool use_ascendc) {
  std::vector<std::string> command = {
    "ccec",
    "-c",
    "-O2",
    "--std=c++17",
    "-Wno-int-to-pointer-cast",
    "--cce-aicore-only",
    "--cce-auto-sync=off",
    "--cce-simd-vf-fusion=true",
    "-mllvm",
    "-cce-aicore-stack-size=0x8000",
    "-mllvm",
    "-cce-aicore-function-stack-size=0x8000",
    "-mllvm",
    "-cce-aicore-addr-transform",
    "-mllvm",
    "-cce-aicore-or-combine=false",
    "-mllvm",
    "-instcombine-code-sinking=false",
    "-mllvm",
    "-cce-aicore-jump-expand=true",
    "-mllvm",
    "-cce-aicore-mask-opt=false",
    "-mllvm",
    "-cce-aicore-dcci-insert-for-scalar=false",
    "--cce-aicore-arch=dav-c310-vec",
    source_path,
    "-o",
    binary_path,
  };
  if (use_ascendc) {
    const char *ascend_home = std::getenv("ASCEND_HOME_PATH");
    if (ascend_home == nullptr) {
      DvmException("ASCEND_HOME_PATH must be set for high-precision C310 division");
    }
    const std::string home(ascend_home);
    const auto source_arg = std::find(command.begin(), command.end(), source_path);
    command.insert(source_arg, {"-I" + home + "/asc", "-I" + home + "/asc/include",
                                "-I" + home + "/asc/include/basic_api", "-I" + home + "/asc/impl/basic_api"});
  }
  RunCommand(command, "device VF JIT compile failed");
}

VfFusionCompiler::FunctionMap VfFusionCompiler::CompileAndRegister(const std::vector<VfPartition> &partitions) {
  if (partitions.empty()) {
    return {};
  }

  const auto units = BuildCompileUnits(partitions);
  const bool is_bundle = partitions.size() > 1;
  const auto registration_namespace = is_bundle ? HashBundleNamespace(units) : units.front().nspace;
  const auto cache_root = FindCacheRoot();
  const std::string cache_key = registration_namespace + "|" + cache_root.string();
  static std::mutex mutex;
  static std::unordered_set<std::string> cache;
  std::lock_guard<std::mutex> lock(mutex);

  if (cache.count(cache_key) != 0) {
    return ResolveFunctions(units, registration_namespace);
  }

  std::error_code fs_error;
  std::filesystem::create_directories(cache_root, fs_error);
  if (fs_error) {
    DvmException("cannot create VF JIT cache directory");
  }

  struct TempDirGuard {
    std::filesystem::path dir;
    ~TempDirGuard() {
      if (!dir.empty()) {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
      }
    }
  };

  std::string tmp_dir_template = (cache_root / ("." + registration_namespace + ".XXXXXX")).string();
  char *tmp_dir_cstr = mkdtemp(tmp_dir_template.data());
  if (tmp_dir_cstr == nullptr) {
    DvmException("cannot create VF JIT temporary directory");
  }
  TempDirGuard tmp_dir_guard{std::filesystem::path(tmp_dir_cstr)};

  const auto tmp_prefix = tmp_dir_guard.dir / registration_namespace;
  const auto tmp_cce_path = tmp_prefix.string() + ".cce";
  const auto tmp_bin_path = tmp_prefix.string() + ".o";
  const bool use_hpdiv = std::any_of(partitions.begin(), partitions.end(), HasHpDiv);
  const auto source = is_bundle ? BuildVfBundleCceSource(units, registration_namespace, use_hpdiv)
                                : BuildVfCceSource(*units.front().partition, units.front().nspace);
  if (!WriteFile(tmp_cce_path, source)) {
    DvmException("cannot write VF JIT source files");
  }
  CompileVfSource(tmp_cce_path, tmp_bin_path, use_hpdiv);
  g_system.RegCustom(registration_namespace, tmp_bin_path);

  const auto prefix = cache_root / registration_namespace;
  const auto cce_path = prefix.string() + ".cce";
  const auto bin_path = prefix.string() + ".o";
  std::filesystem::rename(tmp_cce_path, cce_path, fs_error);
  fs_error.clear();
  std::filesystem::rename(tmp_bin_path, bin_path, fs_error);

  cache.insert(cache_key);
  return ResolveFunctions(units, registration_namespace);
}

std::string VfFusionCompiler::NamespaceFor(const VfPartition &partition) { return HashNamespace(partition); }

bool VfFusionCompiler::WriteFile(const std::string &path, const std::string &contents) {
  std::ofstream stream(path, std::ios::trunc);
  if (!stream.is_open()) {
    return false;
  }
  stream << contents;
  return stream.good();
}

bool ValidateCustomMetadata(NDObject *custom, const VfPartition &partition) {
  if (custom == nullptr || custom->GetObjectType() != kCustom || partition.outputs.empty() ||
      custom->type_id_ != partition.outputs.front()->type_id_) {
    return false;
  }
  size_t index = 0;
  bool inputs_match = true;
  custom->ForInput([&](NDObject *input) {
    inputs_match = inputs_match && index < partition.inputs.size() && input == partition.inputs[index];
    ++index;
  });
  if (!inputs_match || index != partition.inputs.size()) {
    return false;
  }
  auto *custom_op = static_cast<CustomOp *>(custom);
  const size_t expected_extra_outputs = partition.outputs.size() - 1;
  if (expected_extra_outputs == 0) {
    return custom_op->xout_ == nullptr;
  }
  if (custom_op->xout_ == nullptr || custom_op->xout_->out_num != static_cast<int>(expected_extra_outputs)) {
    return false;
  }
  for (size_t i = 0; i < expected_extra_outputs; ++i) {
    auto *ext_output = custom_op->xout_->data[i];
    auto *old_output = partition.outputs[i + 1];
    if (ext_output == nullptr || ext_output->GetObjectType() != kExtOut || ext_output->lhs_ != custom ||
        ext_output->type_id_ != old_output->type_id_) {
      return false;
    }
  }
  return true;
}

void DeleteUnownedCustom(NDObject *custom) {
  if (custom == nullptr) {
    return;
  }
  if (custom->GetObjectType() == kCustom) {
    auto *custom_op = static_cast<CustomOp *>(custom);
    if (custom_op->xout_ != nullptr) {
      for (int i = 0; i < custom_op->xout_->out_num; ++i) {
        delete custom_op->xout_->data[i];
      }
    }
  }
  delete custom;
}

bool RewritePartition(BasicBlock &bb, const VfPartition &partition, uint64_t func_id, bool is_dynamic) {
  NDObject *custom = nullptr;
  try {
    custom = new VfFusionOp(partition, func_id);
    std::vector<NDObject *> generated_ops;
    if (!is_dynamic) {
      custom->Normalize(generated_ops);
    }
    if (!generated_ops.empty() || !ValidateCustomMetadata(custom, partition)) {
      DeleteUnownedCustom(custom);
      return false;
    }
  } catch (const std::exception &) {
    DeleteUnownedCustom(custom);
    return false;
  }

  auto *custom_op = static_cast<CustomOp *>(custom);
  std::vector<NDObject *> replacements = {custom};
  if (custom_op->xout_ != nullptr) {
    for (int i = 0; i < custom_op->xout_->out_num; ++i) {
      replacements.push_back(custom_op->xout_->data[i]);
    }
  }
  if (replacements.size() != partition.outputs.size()) {
    DeleteUnownedCustom(custom);
    return false;
  }

  auto *insertion_point = FindSafeInsertionPoint(bb, partition);
  if (insertion_point == nullptr) {
    DeleteUnownedCustom(custom);
    return false;
  }
  for (size_t i = 0; i < replacements.size(); ++i) {
    bb.Insert(insertion_point, replacements[i], partition.outputs[i]);
  }
  }

  NodeSet members(partition.nodes.begin(), partition.nodes.end());
  for (size_t output_index = 0; output_index < partition.outputs.size(); ++output_index) {
    auto *old = partition.outputs[output_index];
    auto *replacement = replacements[output_index];
    bb.ReplaceUsesIf(old, replacement, [&](NDObject *user) { return !members.count(user); });
  }
  for (auto it = partition.nodes.rbegin(); it != partition.nodes.rend(); ++it) {
    bb.Erase(*it);
  }
  return true;
}

VfPayloadLayout::VfPayloadLayout(const VfPartition &partition)
    : field_count(partition.inputs.size() + partition.outputs.size() + 1 +
                  (partition.broadcast_inputs ? kInputStrides + __builtin_popcount(partition.broadcast_inputs) : 0)),
      word_count((field_count + kPayloadSlotsPerWord - 1) / kPayloadSlotsPerWord),
      extra_code_bytes(word_count > 2 ? (word_count - 2) * sizeof(uint64_t) : 0) {}

std::string VfPayloadLayout::DecodeField(size_t field) const { return PayloadFieldExpr(field); }

std::string BuildVfCceSource(const VfPartition &partition, const std::string &nspace) {
  const VfProgram program(partition, nspace);
  return VfCceSourceEmitter(program, nspace).Emit(true);
}

std::vector<VfPartition> ProposePartitions(const VfGraphContext &graph) {
  if (!graph.valid) {
    return {};
  }

  std::optional<DagReachability> reachability;
  std::unordered_map<NDObject *, size_t> assignment;
  std::vector<WorkingPartition> partitions;
  for (auto it = graph.topological_order.rbegin(); it != graph.topological_order.rend(); ++it) {
    auto *node = *it;
    if (!IsCapabilityNode(node, graph.bb.is_dynamic_)) {
      continue;
    }
    const size_t base = partitions.size();
    const size_t keep = graph.topological_indices.at(node);
    partitions.push_back({true, {node}, keep});
    assignment[node] = base;

    std::vector<size_t> merge_candidates;
    for (auto *user : graph.bb.GetUsers(node)) {
      auto user_partition = assignment.find(user);
      if (user_partition != assignment.end()) {
        merge_candidates.push_back(user_partition->second);
      }
    }
    std::sort(merge_candidates.begin(), merge_candidates.end(), [&](size_t lhs, size_t rhs) {
      return partitions[lhs].representative < partitions[rhs].representative;
    });
    merge_candidates.erase(std::unique(merge_candidates.begin(), merge_candidates.end()), merge_candidates.end());
    if (!merge_candidates.empty() && !reachability.has_value()) {
      // Include unsupported nodes: paths through them can forbid a contraction.
      std::vector<std::vector<size_t>> successors(graph.topological_order.size());
      for (size_t i = 0; i < graph.topological_order.size(); ++i) {
        for (auto *user : graph.bb.GetUsers(graph.topological_order[i])) {
          const auto found = graph.topological_indices.find(user);
          if (found != graph.topological_indices.end()) {
            successors[i].push_back(found->second);
          }
        }
      }
      reachability.emplace(successors);
    }
    for (size_t other : merge_candidates) {
      const size_t smaller = partitions[base].nodes.size() <= partitions[other].nodes.size() ? base : other;
      const size_t larger = smaller == base ? other : base;
      if (HasCastBoundaryBetween(graph, partitions[smaller], larger, assignment)) {
        continue;
      }
      const size_t drop = partitions[other].representative;
      if (reachability->WouldCreateCycle(keep, drop)) {
        continue;
      }
      reachability->Contract(keep, drop);
      partitions[base].nodes.insert(partitions[base].nodes.end(), partitions[other].nodes.begin(),
                                    partitions[other].nodes.end());
      for (auto *merged_node : partitions[other].nodes) {
        assignment[merged_node] = base;
      }
      partitions[other].alive = false;
    }
  }

  std::vector<VfPartition> result;
  for (auto &partition : partitions) {
    if (partition.alive) {
      SortByIndex(partition.nodes, graph.topological_indices);
      result.push_back(BuildPartition(graph, std::move(partition.nodes)));
    }
  }
  std::sort(result.begin(), result.end(),
            [](const VfPartition &lhs, const VfPartition &rhs) { return lhs.first_index < rhs.first_index; });
  return result;
}

std::vector<VfPartition> SplitPartition(const VfGraphContext &graph, const VfPartition &partition,
                                        const VfSplitPolicy &policy) {
  if (!graph.valid) {
    return {};
  }

  const size_t node_count = partition.nodes.size();
  struct SplitState {
    bool valid{false};
    size_t parts{0};
    size_t max_cost{0};
    size_t boundary_values{0};
    size_t square_cost{0};
    size_t previous{0};
    VfPartition tail;
  };
  std::vector<SplitState> best(node_count + 1);
  best[0].valid = true;
  // Prefer fewer regions, a lower worst-segment cost, fewer values which stay
  // live across boundaries, and finally a more balanced cost distribution.
  const auto score = [](const SplitState &value) {
    return std::tuple(value.parts, value.max_cost, value.boundary_values, value.square_cost);
  };

  for (size_t end = policy.MinSegmentNodes(); end <= node_count; ++end) {
    const size_t max_nodes = std::min(end, policy.MaxSegmentNodes());
    for (size_t length = policy.MinSegmentNodes(); length <= max_nodes; ++length) {
      const size_t begin = end - length;
      if (!best[begin].valid) {
        continue;
      }
      // Region count is the first score component; this prefix cannot improve it.
      if (best[end].valid && best[begin].parts + 1 > best[end].parts) {
        continue;
      }
      // A proposal is convex: no dependency path can leave and re-enter it.
      // A contiguous slice of its topologically ordered members is also convex.
      std::vector<NDObject *> nodes(partition.nodes.begin() + begin, partition.nodes.begin() + end);
      auto candidate = BuildPartition(graph, std::move(nodes));
      const auto metrics = policy.Measure(candidate);
      const size_t cost = metrics.instruction_cost;
      SplitState state;
      state.valid = true;
      state.parts = best[begin].parts + 1;
      state.max_cost = std::max(best[begin].max_cost, cost);
      state.boundary_values = best[begin].boundary_values + (end == node_count ? 0 : candidate.outputs.size());
      state.square_cost = best[begin].square_cost + cost * cost;
      state.previous = begin;
      if ((!best[end].valid || score(state) < score(best[end])) && policy.CanFuse(candidate, metrics)) {
        state.tail = std::move(candidate);
        best[end] = std::move(state);
      }
    }
  }
  if (!best[node_count].valid || best[node_count].parts < 2) {
    return {};
  }

  std::vector<VfPartition> result;
  result.reserve(best[node_count].parts);
  for (size_t end = node_count; end != 0; end = best[end].previous) {
    result.push_back(std::move(best[end].tail));
  }
  std::reverse(result.begin(), result.end());
  return result;
}

std::vector<const VfPartition *> ConsumerFirstOrder(const std::vector<VfPartition> &partitions) {
  NodeIndex producers;
  for (size_t i = 0; i < partitions.size(); ++i) {
    for (auto *output : partitions[i].outputs) {
      producers.emplace(output, i);
    }
  }
  std::vector<size_t> consumer_counts(partitions.size());
  for (const auto &partition : partitions) {
    for (auto *input : partition.inputs) {
      if (const auto producer = producers.find(input); producer != producers.end()) {
        ++consumer_counts[producer->second];
      }
    }
  }

  // Break ties in the previous reverse-list order.
  std::priority_queue<size_t> ready;
  for (size_t i = 0; i < partitions.size(); ++i) {
    if (consumer_counts[i] == 0) {
      ready.push(i);
    }
  }
  std::vector<const VfPartition *> order;
  order.reserve(partitions.size());
  while (!ready.empty()) {
    const size_t consumer = ready.top();
    ready.pop();
    order.push_back(&partitions[consumer]);
    for (auto *input : partitions[consumer].inputs) {
      if (const auto producer = producers.find(input);
          producer != producers.end() && --consumer_counts[producer->second] == 0) {
        ready.push(producer->second);
      }
    }
  }
  if (order.size() != partitions.size()) {
    return {};
  }
  return order;
}

void VfFusion(BasicBlock &bb) {
  if (!g_system.vf_fusion_) {
    return;
  }

  const VfGraphContext graph(bb);
  auto proposals = ProposePartitions(graph);
  if (proposals.empty()) {
    return;
  }
  const VfSplitPolicy policy(graph);
  std::vector<VfPartition> partitions;
  partitions.reserve(proposals.size());
  for (auto &partition : proposals) {
    switch (policy.Classify(partition)) {
      case VfPartitionDisposition::kFuse:
        partitions.push_back(std::move(partition));
        break;
      case VfPartitionDisposition::kSplit: {
        auto splits = SplitPartition(graph, partition, policy);
        partitions.insert(partitions.end(), std::make_move_iterator(splits.begin()),
                          std::make_move_iterator(splits.end()));
        break;
      }
      case VfPartitionDisposition::kSkip:
        break;
    }
  }
  if (partitions.empty()) {
    return;
  }
  std::sort(partitions.begin(), partitions.end(),
            [](const VfPartition &lhs, const VfPartition &rhs) { return lhs.first_index < rhs.first_index; });

  VfFusionCompiler::FunctionMap functions;
  try {
    VfFusionCompiler compiler;
    functions = compiler.CompileAndRegister(partitions);
  } catch (...) {
    return;
  }

  // first_index does not order interleaved partitions. Rewrite consumers first
  // so producer replacements only update inputs of already-created Customs.
  for (const auto *partition : ConsumerFirstOrder(partitions)) {
    const auto function = functions.find(VfFusionCompiler::NamespaceFor(*partition));
    if (function == functions.end()) {
      continue;
    }
    RewritePartition(bb, *partition, function->second, bb.is_dynamic_);
  }
}

}  // namespace dvm::pass
