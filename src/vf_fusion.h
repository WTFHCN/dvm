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

#ifndef _DVM_VF_FUSION_H_
#define _DVM_VF_FUSION_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ops.h"

namespace dvm {
namespace pass {
class BasicBlock;

// Keep partition admission and splitting on the same limits.
struct VfFusionLimits {
  static constexpr size_t kMinOps = 2;
  // Keep one C310 VF region small enough that vector tiling does not grow at
  // the expense of block parallelism.  Instruction cost additionally counts
  // lowering sequences which emit more than one vector instruction.
  static constexpr size_t kMaxOps = 12;
  static constexpr size_t kMaxInstructionCost = 16;
  static constexpr size_t kMaxIO = 14;
};

constexpr uint64_t kPayloadSlotBits = 20;
constexpr uint64_t kPayloadSlotMask = (1ull << kPayloadSlotBits) - 1;
constexpr size_t kPayloadSlotsPerWord = 3;
constexpr size_t kMaxPayloadWords = (VfFusionLimits::kMaxIO + 1 + kPayloadSlotsPerWord - 1) / kPayloadSlotsPerWord;
constexpr int kMaxVfExtraInputs = static_cast<int>(VfFusionLimits::kMaxIO - 3);
constexpr int kMaxVfExtraOutputs = static_cast<int>(VfFusionLimits::kMaxIO - 2);

struct VfPartition {
  std::vector<NDObject *> nodes;
  std::vector<NDObject *> inputs;
  std::vector<NDObject *> outputs;
  uint32_t broadcast_inputs{0};
  size_t first_index{0};
  size_t last_index{0};
};

// Shared host/device V_CUSTOM payload ABI.  Keep the layout inspectable
// without exposing the source-emitter implementation.
struct VfPayloadLayout {
  // Row layout follows the ordinary input/output addresses and element count.
  enum RowField : size_t { kWidth, kScalarInputs, kRowsPerGroup, kGroupStride, kInputStrides };
  static constexpr size_t kMaxFields = kMaxPayloadWords * kPayloadSlotsPerWord;
  // Each broadcast needs an address and a stride. Reserve one output and the element count.
  static constexpr size_t kMaxBroadcasts = (kMaxFields - kInputStrides - 2) / 2;
  static size_t RowOffset(const VfPartition &p) { return p.inputs.size() + p.outputs.size() + 1; }

  explicit VfPayloadLayout(const VfPartition &partition);
  template <typename Visitor>
  void ForEachBroadcast(Visitor visit) const {
    size_t slot = 0;
    for (auto mask = broadcast_inputs; mask; mask &= mask - 1) {
      visit(static_cast<size_t>(__builtin_ctz(mask)), slot++);
    }
  }

  std::string DecodeField(size_t field) const;

  const uint32_t broadcast_inputs;
  const size_t row_offset;
  const size_t field_count;
  const size_t word_count;
  const size_t extra_code_bytes;
};

// Pure CCE source-generation seam for VF instruction lowering.  Host-side
// CustomOp construction and registration remain implementation details of
// VfFusion.
std::string BuildVfCceSource(const VfPartition &partition, const std::string &nspace);

using NodeIndex = std::unordered_map<NDObject *, size_t>;

struct VfGraphContext {
  explicit VfGraphContext(BasicBlock &block);

  BasicBlock &bb;
  bool valid{false};
  std::vector<NDObject *> topological_order;
  NodeIndex topological_indices;
  NodeIndex list_indices;
};

struct VfPartitionMetrics {
  size_t node_count{0};
  size_t instruction_cost{0};
  size_t io_count{0};
};

enum class VfPartitionDisposition { kSkip, kFuse, kSplit };

// Keep segment admission in one policy.  The splitter only enumerates,
// scores, and backtracks candidates accepted by this class.
class VfSplitPolicy {
 public:
  explicit VfSplitPolicy(const VfGraphContext &graph) : graph_(graph) {}

  VfPartitionDisposition Classify(const VfPartition &partition) const;
  VfPartitionMetrics Measure(const VfPartition &partition) const;
  bool CanFuse(const VfPartition &partition, const VfPartitionMetrics &metrics) const;
  static constexpr size_t MinSegmentNodes() { return VfFusionLimits::kMinOps; }
  static constexpr size_t MaxSegmentNodes() { return VfFusionLimits::kMaxOps; }

 private:
  bool FitsResourceLimits(const VfPartitionMetrics &metrics) const;
  bool CanAttemptSplit(const VfPartitionMetrics &metrics) const;
  bool HasValidInterface(const VfPartition &partition) const;
  bool HasSafePlacement(const VfPartition &partition) const;

  const VfGraphContext &graph_;
};

struct VfInstruction {
  NDObject *node;
  std::vector<NDObject *> inputs;
};

struct VfProgram {
  VfProgram(const VfPartition &partition, std::string nspace);

  const char *BlockElementType() const;

  const VfPartition &partition;
  const std::string nspace;
  const VfPayloadLayout payload;
  const size_t max_type_size;
  const char *const block_element_type;
  const char *const mask_suffix;
  const std::string mask_name;
  std::vector<VfInstruction> instructions;
};

template <int N>
struct VfXOutN : CustomOp::XOut {
  VfXOutN(NDObject *input, size_t count) {
    ASSERT(count <= static_cast<size_t>(N));
    out_num = static_cast<int>(count);
    for (int i = 0; i < out_num; ++i) {
      data_ext[i] = new ExtOutOp(input);
    }
  }

  ExtOutOp *data_ext[N]{};
};

class VfFusionOp final : public CustomOp {
 public:
  VfFusionOp(const VfPartition &partition, uint64_t func_id);

  void Normalize(std::vector<NDObject *> &) override;
  void FoldProp(PropRange &range) override;
  void TileCollect(TileInfo &info) override;
  uint64_t EmitEx(uint64_t *payload) override;
  NDObject *Clone(CloneHelper &h) override;
  void FoldBroadcastInputs(std::unordered_set<NDObject *> &folded);

 private:
  NDObject *&Input(size_t i);
  void EncodeRows(uint64_t *fields);
  const size_t input_count_;
  const size_t output_count_;
  const VfPayloadLayout payload_;
  // Re-normalization and cloning both need the original graph edges.
  std::array<NDObject *, VfPayloadLayout::kMaxBroadcasts> folded_inputs_{};
  XhsN<kMaxVfExtraInputs> xhs_data_;
  VfXOutN<kMaxVfExtraOutputs> xout_data_;
  std::array<DataType, kMaxVfExtraOutputs> xout_types_{};
  ReuseEntry reuse_data_[kMaxVfExtraOutputs + 1]{};
};

using VfValueNames = std::unordered_map<NDObject *, std::string>;

class VfCceInstructionEmitter {
 public:
  VfCceInstructionEmitter(std::ostringstream &source, const VfProgram &program, const VfValueNames &values);

  void Emit(size_t index, const VfInstruction &instruction) const;

 private:
  const std::string &Value(NDObject *node) const;
  void EmitUnary(const VfInstruction &instruction) const;
  void EmitBinary(const VfInstruction &instruction) const;
  void EmitBinaryScalar(size_t index, const VfInstruction &instruction) const;
  void EmitCast(size_t index, const VfInstruction &instruction) const;
  void EmitCompareResult(size_t index, const VfInstruction &instruction, const char *intrinsic,
                         const std::string &rhs) const;
  void EmitCompare(size_t index, const VfInstruction &instruction) const;
  void EmitCompareScalar(size_t index, const VfInstruction &instruction) const;
  void EmitFma(const VfInstruction &instruction) const;
  void EmitSelect(size_t index, const VfInstruction &instruction) const;

  std::ostringstream &source_;
  const VfProgram &program_;
  const VfValueNames &values_;
};

class VfCceSourceEmitter {
 public:
  VfCceSourceEmitter(const VfProgram &program, std::string registration_namespace);

  std::string Emit(bool include_preamble);

 private:
  void BuildProgramState();
  void EmitEntryPoint();
  void EmitPayloadBindings();
  void EmitDeclarations();
  void EmitBroadcastConstants();
  void EmitRowLoop();
  void EmitChunkLoop();
  void EmitLoads();
  void EmitInstructions();
  void EmitStores();

  const VfProgram &program_;
  const std::string registration_namespace_;
  std::ostringstream source_;
  VfValueNames values_;
  std::array<bool, kDataTypeEnd> compare_types_{};
};

class VfFusionCompiler {
 public:
  using FunctionMap = std::unordered_map<std::string, uint64_t>;

  FunctionMap CompileAndRegister(const std::vector<VfPartition> &partitions);
  static std::string NamespaceFor(const VfPartition &partition);

 private:
  static bool WriteFile(const std::string &path, const std::string &contents);
};

// C310 pointwise and input broadcast fusion. It is a no-op unless Config::SetVfFusion() was
// called before codegen.
void VfFusion(BasicBlock &bb);

}  // namespace pass
}  // namespace dvm

#endif  // _DVM_VF_FUSION_H_
