/**
 * Copyright 2024-2025 Huawei Technologies Co., Ltd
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

#include <algorithm>
#include <queue>
#include <cstdint>
#include <limits>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include "pass.h"
#include "kernel.h"

namespace dvm::pass {

namespace {
inline std::vector<NDObject *> GetPreds(NDObject *obj) {
  std::vector<NDObject *> res;
  obj->ForInput([&res](NDObject *op) { res.push_back(op); });
  return res;
}

constexpr int STATIC_LIVE = 2;
constexpr int DYN_LIVE = 1;

// Custom writes all outputs together. Stored outputs are already in the static baseline.
int DynamicXOutCount(const NDObject *op, const std::vector<uint8_t> &lives) {
  if (!op->CheckFlag(OBJ_FLAG_XOUT)) return 0;
  const auto *xout = static_cast<const CustomOp *>(op)->xout_;
  int count = 0;
  for (int i = 0; i < xout->out_num; ++i) {
    if (lives[xout->data[i]->index_] != STATIC_LIVE) ++count;
  }
  return count;
}

// Extra buffers at one instruction, relative to the live logical values.
// Only first uses in the reverse scan can donate their storage.
struct BufferCost {
  int extra{0};
  uint32_t result_reuse{0};
  uint32_t workspace_reuse{0};

  int Adjustment(uint32_t last_use) const {
    int reuse = (last_use & result_reuse) != 0;
    // The result and workspace cannot reuse the same input.
    if (workspace_reuse && __builtin_popcount(last_use & workspace_reuse) > reuse) ++reuse;
    return extra - reuse;
  }
};

BufferCost GetBufferCost(const NDObject *op, const std::vector<uint8_t> &lives, uint32_t lhs, uint32_t rhs) {
  BufferCost cost;
#ifndef DVM_ARCH_GPU
  // Analyze visits lhs before rhs and only the first visit can end an input's lifetime.
  if (op->lhs_ == op->rhs_) rhs = 0;
  if (lives[op->index_] == DYN_LIVE) {
    if (lhs && LhsInplaceCheck(op)) cost.result_reuse |= lhs;
    if (rhs && RhsInplaceCheck(op)) cost.result_reuse |= rhs;
  }
  // Broadcast workspace is selected later by TileCollect. Count only declared workspace here.
  if (op->CheckFlag(OBJ_FLAG_WORKSPACE)) {
    cost.extra = static_cast<const FlexOp *>(op)->ws_num_;
    if (op->CheckFlag(OBJ_FLAG_FLEX_INPL_WS)) cost.workspace_reuse = lhs | rhs;
  }
#endif
  cost.extra += DynamicXOutCount(op, lives);
  return cost;
}

// last_use uses two slot bits here and group-local value bits in the DP.
template <typename MarkInput>
int StepPressure(NDObject *op, const std::vector<uint8_t> &lives, int &current, MarkInput mark) {
  uint32_t last_use = 0;
  op->ForInput([&](NDObject *input) {
    if (!mark(input)) return;
    ++current;
    if (input == op->lhs_) last_use |= 1u;
    if (input == op->rhs_) last_use |= 2u;
  });
  int pressure = current + GetBufferCost(op, lives, 1u, 2u).Adjustment(last_use);
  if (lives[op->index_] == DYN_LIVE) --current;
  return pressure;
}

int LivenessAnalyze(BasicBlock &bb, std::vector<uint8_t> &lives) {
  lives.assign(bb.capacity(), 0);
  // Match VectorKernel::StaticAppend, which reserves a slot for each Load and Store.
  int fixed = 0;
  for (NDObject *obj = bb.Begin(); obj != bb.End(); obj = bb.Next(obj)) {
    if (obj->IsLoad()) {
      lives[obj->index_] = STATIC_LIVE;
      ++fixed;
    } else if (obj->IsStore()) {
      lives[obj->lhs_->index_] = STATIC_LIVE;
      ++fixed;
    }
  }
  int current = 0;
  int peak = fixed;
  for (auto obj = bb.ReverseBegin(); obj != bb.ReverseEnd(); obj = bb.Prev(obj)) {
    if (!lives[obj->index_]) continue;
    int step = StepPressure(obj, lives, current, [&](NDObject *input) {
      auto &live = lives[input->index_];
      if (live) return false;
      live = DYN_LIVE;
      return true;
    });
    peak = std::max(peak, fixed + step);
  }
  return peak;
}

// The bitmask limit applies to each connected component, not the entire block.
constexpr size_t kMaxPeakDpNodes = 24;
using ComputeGroup = std::vector<NDObject *>;

std::vector<ComputeGroup> SplitComputeGroups(const std::vector<NDObject *> &order, std::vector<int> &local_id) {
  // Join compute edges before assigning bits. A shared Load does not connect two branches.
  std::vector<int> parent(local_id.size());
  auto find = [&parent](int i) {
    while (i != parent[i]) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  };
  for (auto op : order) {
    if (!op->IsSimd()) continue;
    parent[op->index_] = op->index_;
    op->ForInput([&](NDObject *input) {
      if (input->IsSimd()) parent[find(input->index_)] = op->index_;
    });
  }

  // Preserve the input topological order within each group, even with holes in index_ after fusion.
  std::vector<ComputeGroup> groups;
  std::vector<int> group_id(parent.size(), -1);
  for (auto op : order) {
    if (!op->IsSimd()) continue;
    auto &id = group_id[find(op->index_)];
    if (id < 0) {
      id = static_cast<int>(groups.size());
      groups.emplace_back();
    }
    local_id[op->index_] = static_cast<int>(groups[id].size());
    groups[id].push_back(op);
  }
  return groups;
}

class PeakLivenessDP {
 public:
  PeakLivenessDP(ComputeGroup &group, const std::vector<int> &local_id, const std::vector<uint8_t> &lives)
      : group_(group) {
    nodes_.reserve(group.size());
    for (auto op : group) {
      uint32_t bit = 1u << nodes_.size();
      Node node{op, lives[op->index_] != 0};
      op->ForInput([&](NDObject *input) {
        if (!input->IsSimd()) return;
        int id = local_id[input->index_];
        nodes_[id].users |= bit;
        if (node.active && lives[input->index_] == DYN_LIVE) node.inputs |= 1u << id;
      });
      auto input_bit = [&](NDObject *input) -> uint32_t {
        if (!input || lives[input->index_] != DYN_LIVE) return 0;
        return 1u << local_id[input->index_];
      };
      bool dynamic = lives[op->index_] == DYN_LIVE;
      if (node.active) node.cost = GetBufferCost(op, lives, input_bit(op->lhs_), input_bit(op->rhs_));
      // The cheapest possible step ends every input's lifetime here.
      int required = __builtin_popcount(node.inputs) + dynamic + node.cost.Adjustment(node.inputs);
      lower_bound_ = std::max(lower_bound_, required);
      nodes_.push_back(node);
    }
  }

  int Schedule(int lower_bound) {
    lower_bound_ = std::max(lower_bound_, lower_bound);
    uint32_t remaining = (1u << group_.size()) - 1;
    const int peak = Solve(remaining, 0);
    size_t end = group_.size();
    while (remaining) {
      auto i = memo_.at(remaining).last;
      group_[--end] = nodes_[i].op;
      remaining ^= 1u << i;
    }
    return std::max(lower_bound_, peak);
  }

 private:
  struct Node {
    NDObject *op;
    bool active;
    uint32_t users{0};
    uint32_t inputs{0};  // Dynamic inputs only.
    BufferCost cost;
  };
  struct Cost {
    int peak{std::numeric_limits<int>::max()};
    int last{-1};
  };

  // Schedule sinks backwards. The already scheduled suffix determines which
  // values cross the cut, so the remaining subset alone identifies the state.
  int Solve(uint32_t remaining, uint32_t live) {
    if (!remaining) return 0;
    auto &best = memo_[remaining];
    if (best.last >= 0) return best.peak;
    // Prefer the original order when multiple sinks yield the same cost.
    for (int i = static_cast<int>(nodes_.size()) - 1; i >= 0; --i) {
      auto bit = 1u << i;
      const auto &node = nodes_[i];
      if (!(remaining & bit) || (remaining & node.users)) continue;
      auto during = live | node.inputs;
      // Inputs not needed by the scheduled suffix have their last use here.
      auto last_use = node.inputs & ~live;
      int pressure = node.active ? __builtin_popcount(during) + node.cost.Adjustment(last_use) : 0;
      if (pressure >= best.peak) continue;
      const int peak = std::max(pressure, Solve(remaining ^ bit, during & ~bit));
      if (peak < best.peak) {
        best = {peak, i};
        // A smaller component peak cannot reduce the block peak further.
        if (peak <= lower_bound_) break;
      }
    }
    return best.peak;
  }

  ComputeGroup &group_;
  int lower_bound_{0};
  std::vector<Node> nodes_;
  std::unordered_map<uint32_t, Cost> memo_;
};

// A fixed large-group schedule contributes its actual dynamic peak to the global limit.
int GroupPeak(const ComputeGroup &group, const std::vector<int> &local_id, const std::vector<uint8_t> &lives) {
  std::vector<bool> seen(group.size());
  int current = 0;
  int peak = 0;
  for (auto it = group.rbegin(); it != group.rend(); ++it) {
    auto op = *it;
    if (!lives[op->index_]) continue;
    int step = StepPressure(op, lives, current, [&](NDObject *input) {
      if (lives[input->index_] != DYN_LIVE) return false;
      int id = local_id[input->index_];
      if (seen[id]) return false;
      seen[id] = true;
      return true;
    });
    peak = std::max(peak, step);
  }
  return peak;
}

int ScheduleLargeGroup(BasicBlock &bb, ComputeGroup &group, const std::vector<int> &local_id,
                       const std::vector<uint8_t> &lives) {
  // Loads are ready up front. Each compute input slot contributes one edge, including duplicates.
  struct Priority {
    int height{0};
    int pending{0};
    int64_t score{0};
  };
  std::vector<Priority> priorities(group.size());
  auto priority = [&](NDObject *op) -> Priority & { return priorities[local_id[op->index_]]; };
  for (auto it = group.rbegin(); it != group.rend(); ++it) {
    auto op = *it;
    auto &p = priority(op);
    for (auto user : bb.GetUsers(op)) {
      int height = user->IsSimd() ? priority(user).height : 0;
      p.height = std::max(p.height, height + 1);
    }
    p.score = -p.height;
    op->ForInput([&](NDObject *input) {
      if (input->IsSimd()) ++p.pending;
      if (lives[input->index_] == DYN_LIVE) p.score += 1000;
    });
  }
  auto compare = [&](NDObject *a, NDObject *b) { return priority(a).score < priority(b).score; };
  std::priority_queue<NDObject *, std::vector<NDObject *>, decltype(compare)> ready(compare);
  for (auto op : group) {
    if (!priority(op).pending) ready.push(op);
  }
  ComputeGroup candidate;
  candidate.reserve(group.size());
  while (!ready.empty()) {
    auto op = ready.top();
    ready.pop();
    candidate.push_back(op);
    for (auto user : bb.GetUsers(op)) {
      if (user->IsSimd() && --priority(user).pending == 0) ready.push(user);
    }
  }
  int original = GroupPeak(group, local_id, lives);
  int peak = GroupPeak(candidate, local_id, lives);
  if (peak < original) group.swap(candidate);
  return std::min(original, peak);
}

}  // namespace

void ObjectList::Build(const std::vector<NDObject *> &objects, bool reindex) {
  // build linked list from objects
  NDObject *last_object = &sentinel_;
  int index = 0;
  for (auto object : objects) {
    SetNext(last_object, object);
    SetPrev(object, last_object);
    last_object = object;
    if (reindex) {
      last_object->index_ = index;
      ++index;
    }
  }
  SetNext(last_object, &sentinel_);
  SetPrev(&sentinel_, last_object);
  if (reindex) {
    size_ = capacity_ = objects.size();
  }
}

BasicBlock::BasicBlock(const std::vector<NDObject *> &objects, GraphTracker *tracker, bool is_dynamic)
    : is_dynamic_(is_dynamic), tracker_(tracker) {
  // build linked list from objects
  ObjectList::Build(objects, true);
  for (auto obj : objects) {
    SetHead(obj, -1);
  }
  edges_.reserve(objects.size() * 2);
  for (auto obj : objects) {
    obj->ForInput([this, obj](NDObject *pred) { this->AddUser(pred, obj); });
  }
}

template <bool if_update_index>
std::vector<NDObject *> BasicBlock::ToVector() {
  std::vector<NDObject *> res;
  res.reserve(size());
  int i = 0;
  for (NDObject *iter = Begin(); iter != End(); iter = Next(iter)) {
    if constexpr (if_update_index) {
      iter->index_ = i++;
    }
    res.push_back(iter);
  }
  return res;
}

// ToVector is defined in this translation unit.  Keep the non-reindexing
// specialization available to pass implementations in other translation
// units as well.
template std::vector<NDObject *> BasicBlock::ToVector<false>();

void BasicBlock::Export(std::vector<NDObject *> &objects) {
  objects.clear();
  objects.reserve(size());
  int i = 0;
  for (NDObject *iter = Begin(); iter != End(); iter = Next(iter)) {
    iter->index_ = i++;
    ObjectList::Prev(iter)->insn_ = nullptr;
    iter->tail_insn_ = nullptr;
    objects.push_back(iter);
  }
  ObjectList::Prev(End())->insn_ = nullptr;
}

NDObject *BasicBlock::Insert(NDObject *pos, NDObject *object) {
  if (pos == object) {
    return object;
  }
  ObjectList::Insert(pos, object);
  SetHead(object, -1);
  for (auto pred : GetPreds(object)) {
    AddUser(pred, object);
  }
  // object should be deleted by owner
  news_.push_back(object);
  return object;
}

void BasicBlock::Erase(NDObject *object) {
  ObjectList::Erase(object);
  SetHead(object, -1);
  for (auto pred : GetPreds(object)) {
    RemoveEdge(pred, object);
  }
  dels_.push_back(object);
}

void BasicBlock::RemoveEdge(NDObject *pred, NDObject *user) {
  auto idx = GetHead(pred);
  auto last = idx;
  while (idx != -1) {
    if (edges_[idx].user == user) {
      if (idx == GetHead(pred)) {
        SetHead(pred, edges_[idx].next);
      } else {
        edges_[last].next = edges_[idx].next;
      }
      return;
    }
    last = idx;
    idx = edges_[idx].next;
  }
}

NDObject *BasicBlock::Move(NDObject *pos, NDObject *obj) {
  if (pos == obj || Prev(pos) == obj) {
    return obj;
  }
  ObjectList::Erase(obj);
  ObjectList::Insert(pos, obj);
  return obj;
}

void BasicBlock::UpdateInput(NDObject *obj, NDObject *old, NDObject *update) {
  auto Rebind = [this, old, update, obj](NDObject *&slot) {
    if (tracker_) {
      tracker_->Record(&slot);
    }
    slot = update;
    RemoveEdge(old, obj);
    AddUser(update, obj);
  };
  if (obj->GetObjectType() == kConcat) {
    for (auto &s : static_cast<ConcatOp *>(obj)->slices_) {
      if (s.input == old) {
        s.input = update;
      }
    }
  }
  if (obj->lhs_ == old) {
    Rebind(obj->lhs_);
    if (obj->SharedNdd()) {
      auto old_ndd = obj->nd_.data;
      auto new_ndd = update->nd_.data;
      if (old_ndd != new_ndd) {
        std::vector<NDObject *> stack = {obj};
        while (!stack.empty()) {
          auto top = stack.back();
          stack.pop_back();
          top->nd_.data = new_ndd;
          auto users = GetUsers(top);
          for (auto op : users) {
            if (op->nd_.data == old_ndd) {
              stack.push_back(op);
            }
          }
        }
      }
    }
    return;
  } else if (obj->rhs_ == old) {
    Rebind(obj->rhs_);
    return;
  } else {
    // ops with extended inputs (xhs_)
    ASSERT(obj->flags_ & OBJ_FLAG_XHS);
    auto xhs = static_cast<FlexOp *>(obj)->xhs_;
    if (xhs != nullptr) {
      for (int i = 0; i < xhs->in_num; ++i) {
        if (xhs->data[i] == old) {
          Rebind(xhs->data[i]);
          return;
        }
      }
    }
  }
  RemoveEdge(old, obj);
  AddUser(update, obj);
}

void ReorderStore(BasicBlock &block) {
  for (NDObject *iter = block.Begin(); iter != block.End();) {
    if (iter->IsStore()) {
      auto obj = iter->lhs_;
      auto store = iter;
      iter = block.Next(iter);
      // If store is in right position, Move will do nothing
      block.Move(block.Next(obj), store);
    } else {
      iter = block.Next(iter);
    }
  }
}

void ReorderLoad(BasicBlock &block) {
#ifdef DVM_ARCH_GPU
  std::unordered_set<NDObject *> moved;
  for (NDObject *op = block.Begin(); op != block.End(); op = block.Next(op)) {
    if (!op->IsSimd()) {
      continue;
    }
    op->ForInput([&block, &moved, op](NDObject *in) {
      if (in->IsLoad() && moved.insert(in).second) {
        block.Move(op, in);
      }
    });
  }
#else
  uint32_t idx = 0;
  std::unordered_map<NDObject *, std::pair<uint32_t, uint32_t>> user_idx;
  // Get order of Load by usage
  for (NDObject *iter = block.Begin(); iter != block.End(); iter = block.Next(iter)) {
    iter->ForInput([&user_idx, idx](NDObject *in) {
      if (in->IsLoad()) {
        auto it = user_idx.find(in);
        if (it == user_idx.end()) {
          user_idx[in] = {idx, idx};
        } else {
          it->second.second = idx;
        }
      }
    });
    idx++;
  }
  using LoadOrder = std::pair<NDObject *, uint32_t>;
  std::vector<LoadOrder> loads;
  loads.reserve(user_idx.size());
  for (const auto &kv : user_idx) {
    loads.push_back({kv.first, kv.second.first << 16 | kv.second.second});
  }
  std::sort(loads.begin(), loads.end(), [](const LoadOrder &a, const LoadOrder &b) { return a.second > b.second; });
  for (auto &load : loads) {
    block.Move(block.Begin(), load.first);
  }
#endif
}

namespace {
class RmPadStore final : public NDStore {
 public:
  RmPadStore(NDStore *store) : NDStore(store->addr_.gm, store->lhs_), store_(store) {
    rm_pad_ = new RemovePadOp(store->lhs_);
  }
  ~RmPadStore() override { delete rm_pad_; }
  void Normalize(std::vector<NDObject *> &run_ops) override {
    lhs_ = rm_pad_->lhs_;
    if (NeedRemovePad(lhs_)) {
      rm_pad_->Normalize(run_ops);
      run_ops.push_back(rm_pad_);
      lhs_ = rm_pad_;
    }
    NDStore::Normalize(run_ops);
  }
  uint64_t Emit(VectorKernel &k) override {
    auto size = NDStore::Emit(k);
    store_->addr_.Update(addr_);
    return size;
  }
  bool NeedRemovePad(NDObject *input) {
    constexpr uint64_t kMinSizeLimit = 2048;
    if (auto &dims = input->nd_.dims(); !dims.empty()) {
      for (size_t i = 0; i < dims.size() - 1; ++i) {
        if (dims[i] != 1) {
          uint64_t lead_size = dims[i] * ITEM_SIZE[type_id_];
          if (lead_size % SIMD_BLOCK_SIZE && lead_size < SIMD_REPEAT_SIZE) {
            uint64_t total_size = lead_size;
            for (size_t j = i + 1; j < dims.size(); ++j) {
              total_size *= dims[j];
            }
            if (total_size > g_system.CoreNum() * kMinSizeLimit) {
              return true;
            }
          }
          break;
        }
      }
    }
    return false;
  }
  NDStore *store_;
  RemovePadOp *rm_pad_;
};
} // namespace

void InsertRemovePad(BasicBlock &block) {
  if (block.is_dynamic_) {
    bool fold_reject = false;
    for (auto op = block.Begin(); op != block.End(); op = block.Next(op)) {
      auto obj_type = op->GetObjectType();
      if (obj_type == kConcat || obj_type == kSplitOp) {
        return;
      }
      if (obj_type == kBroadcastTo || obj_type == kReduce) {
        fold_reject = true;
      }
    }
    if (fold_reject) {
      for (auto op = block.Begin(); op != block.End(); op = block.Next(op)) {
        if (op->GetObjectType() != kStore) continue;
        auto input = op->lhs_;
        if (uint64_t item_size = ITEM_SIZE[input->type_id_]; item_size != 2 && item_size != 4) {
          continue;
        }
        if (input->obj_id_ == kReduce) {
          if (!g_system.deterministic_) {
            input->SetFlag(OBJ_FLAG_REDUCE_RMPAD_EN);
          }
        } else if (input->obj_id_ != kElementAny) {
          auto store = new RmPadStore(static_cast<NDStore *>(op));
          block.Insert(op, store);
          block.Erase(op);
          op = store;
        }
      }
    }
    return;
  }
  size_t max_depth = 1;
  auto min_type_id = kDataTypeEnd;
  for (NDObject *op = block.Begin(); op != block.End(); op = block.Next(op)) {
    auto obj_type = op->GetObjectType();
    if (obj_type == kConcat || obj_type == kSplitOp) {
      return;
    }
    max_depth = std::max(max_depth, op->nd_.size());
    min_type_id = std::min(min_type_id, op->type_id_);
  }
  TileInfo info;
  info.Reset(max_depth, true);
  for (NDObject *op = block.Begin(); op != block.End(); op = block.Next(op)) {
    if (auto ndd = op->Ndd(); ndd != nullptr && ndd->dims.size() != max_depth) {
      ndd->dims.resize(max_depth, 1);
    }
    op->TileCollect(info);
  }
  for (NDObject *iter = block.Begin(); iter != block.End(); iter = block.Next(iter)) {
    if (iter->GetObjectType() == kStore) {
      auto obj_id = iter->lhs_->obj_id_;
      if (obj_id == kElementAny || static_cast<int>(iter->nd_.size()) == info.lead_depth) {
        continue;
      }
      if (obj_id == kReduce && g_system.deterministic_) {
        continue;
      }
      uint64_t item_size = ITEM_SIZE[iter->lhs_->type_id_];
      if (item_size != 2 && item_size != 4) {
        continue;
      }
      uint64_t iter_size = ITEM_SIZE[min_type_id];
      for (int i = 0; i < info.lead_depth; i++) {
        iter_size *= iter->nd_[i];
      }
      const uint64_t store_threshold = g_system.CoreNum() * iter_size;
      if (static_cast<uint64_t>(iter->Size()) <= store_threshold) {  // Below this threshold, the store can be split without requiring repeat.
        continue;
      }
      if (iter_size % SIMD_BLOCK_SIZE && iter_size < SIMD_REPEAT_SIZE) {
        if (obj_id == kReduce) {
          iter->lhs_->SetFlag(OBJ_FLAG_REDUCE_RMPAD_EN);
        } else {
          auto remove_pad = new RemovePadOp(iter->lhs_);
          remove_pad->nd_ = iter->lhs_->nd_;
          if (auto tracker = block.Tracker()) {
            tracker->Record(&iter->lhs_);
          }
          iter->lhs_ = remove_pad;
          block.Insert(iter, remove_pad);
        }
      }
    }
  }
}

void PrintPeakLive(BasicBlock &bb) {
  std::vector<uint8_t> lives;
  std::cout << "peak live: " << LivenessAnalyze(bb, lives) << std::endl;
}

void CompactPeakLiveness(BasicBlock &bb) {
  std::vector<uint8_t> lives;
  const auto original = LivenessAnalyze(bb, lives);
  if (std::find(lives.begin(), lives.end(), DYN_LIVE) == lives.end()) return;
  const auto original_order = bb.ToVector<false>();
  std::vector<int> local_id(bb.capacity(), -1);
  auto groups = SplitComputeGroups(original_order, local_id);
  int peak = 0;
  for (auto &group : groups) {
    if (group.size() > kMaxPeakDpNodes) {
      peak = std::max(peak, ScheduleLargeGroup(bb, group, local_id, lives));
    } else if (group.size() == 1 && lives[group.front()->index_]) {
      // A single stored result can still require workspace.
      peak = std::max(peak, GetBufferCost(group.front(), lives, 0, 0).extra);
    }
  }
  // Each component can restore its order and release its memo table immediately.
  for (auto &group : groups) {
    if (group.size() > 1 && group.size() <= kMaxPeakDpNodes) {
      peak = PeakLivenessDP(group, local_id, lives).Schedule(peak);
    }
  }

  std::vector<NDObject *> order;
  order.reserve(original_order.size());
  for (auto op : original_order) {
    if (op->IsLoad()) order.push_back(op);
  }
  for (const auto &group : groups) order.insert(order.end(), group.begin(), group.end());
  for (auto op : original_order) {
    if (op->IsStore()) order.push_back(op);
  }
  bb.Build(order, false);
  if (LivenessAnalyze(bb, lives) >= original) {
    bb.Build(original_order, false);
  }
}

void EliminateReshape(BasicBlock &bb) {
  for (NDObject *it = bb.Begin(); it != bb.End(); it = bb.Next(it)) {
    auto op = it;
    if (op->GetObjectType() != kReshape) continue;
    auto lhs = op->lhs_;
    auto small = &lhs->nd_.dims();
    auto big = &op->nd_.dims();
    if (small->size() > big->size()) {
      std::swap(small, big);
    }
    for (size_t i = 0; i < small->size(); ++i) {
      if (small->operator[](i) != big->operator[](i)) continue;
    }
    for (size_t i = small->size(); i < big->size(); ++i) {
      if (big->operator[](i) != 1) continue;
    }
    if (lhs->IsLoad()) {
      for (auto succ : bb.GetUsers(op)) {
        if (succ->IsStore()) {
          auto copy = new CopyOp(lhs);
          std::vector<NDObject *> stuff_ops;
          copy->Normalize(stuff_ops);
          ASSERT(stuff_ops.empty());
          bb.Insert(op, copy);
          lhs = copy;
          break;
        }
      }
    }
    for (auto succ : bb.GetUsers(op)) {
      bb.UpdateInput(succ, op, lhs);
    }
    bb.Erase(op);
  }
}

void VectorDoubleBuffer(BasicBlock &bb) {
  constexpr int LOAD_SPAN = 6;
  constexpr int STORE_SPAN = 3;
  constexpr int MIN_DB_SPAN = 2;
  constexpr int64_t MIN_DB_SIZE = 1024 * 1024;
  static const std::unordered_map<int, int> long_simd_spans = {
    {kReduce, 3}, {kBroadcastTo, 2}, {kOneHot, 3}, {kCustom, 4}};
  auto get_simd_span = [](NDObject *op) -> int {
    auto it = long_simd_spans.find(op->obj_id_);
    return it != long_simd_spans.end() ? it->second : 1;
  };
  struct LoadInfo {
    NDObject *load;
    NDObject *start_ref_op;
    int start_ref;
    int end_ref;
  };
  std::vector<LoadInfo> loads;
  std::vector<NDObject *> stores;
  size_t load_num = 0;
  for (auto op = bb.Begin(); op != bb.End(); op = bb.Next(op)) {
    if (op->IsLoad()) {
      load_num++;
    } else if (op->IsStore()) {
      auto id = op->lhs_->obj_id_;
      if (id != kReduce && id != kRemovePad && (bb.is_dynamic_ || op->nd_.dims().prod() > MIN_DB_SIZE)) {
        stores.push_back(op);
      }
    }
  }
  loads.reserve(load_num);
  int cur_tm = 0;
  for (auto op = bb.Begin(); op != bb.End(); op = bb.Next(op)) {
    if (op->IsSimd()) {
      int end_tm = cur_tm + get_simd_span(op);
      op->ForInput([&bb, &loads, cur_tm, end_tm, op](NDObject *in) {
        if (in->IsLoad()) {
          auto it = std::find_if(loads.begin(), loads.end(), [in](LoadInfo &i) { return i.load == in; });
          if (it != loads.end()) {
            it->end_ref = end_tm;
          } else if (bb.is_dynamic_ || in->nd_.dims().prod() > MIN_DB_SIZE) {
            loads.emplace_back(LoadInfo{in, op, cur_tm, end_tm});
          }
        }
      });
      cur_tm = end_tm;
    }
  }
  auto &stuff_ops = stores;
  int total_tm = cur_tm;
  while (true) {
    int end_ref = 0;
    LoadInfo *info = nullptr;
    for (auto &i : loads) {
      if (i.end_ref > end_ref) {
        end_ref = i.end_ref;
      }
      auto span = end_ref - i.start_ref;
      if (span > MIN_DB_SPAN && span + LOAD_SPAN > total_tm) {
        info = &i;
        break;
      }
    }
    if (info == nullptr) {
      break;
    }
    auto load = info->load;
    auto copy = new CopyOp(load);
    copy->Normalize(stuff_ops);
    for (auto succ : bb.GetUsers(load)) {
      bb.UpdateInput(succ, load, copy);
    }
    bb.Insert(info->start_ref_op, copy);
    auto end_tm = info->start_ref + 1;
    info->end_ref = end_tm;
    for (auto &i : loads) {
      if (i.start_ref > end_tm) {
        i.start_ref++;
      }
      if (i.end_ref > end_tm) {
        i.end_ref++;
      }
    }
    total_tm++;
  }
  for (auto store : stores) {
    auto input = store->lhs_;
    if (int span = get_simd_span(input); span > MIN_DB_SPAN && span + STORE_SPAN > total_tm) {
      auto copy = new CopyOp(input);
      copy->Normalize(stuff_ops);
      bb.UpdateInput(store, input, copy);
      bb.Insert(bb.Next(input), copy);
      total_tm++;
    }
  }
}

void DeadCodeEliminate(BasicBlock &bb) {
  for (auto obj = bb.Begin(); obj != bb.End(); obj = bb.Next(obj)) {
    obj->reuse_dep_ = obj->IsStore() ? 1 : 0;
  }
  for (auto obj = bb.ReverseBegin(); obj != bb.ReverseEnd(); obj = bb.Prev(obj)) {
    if (obj->reuse_dep_) {
      obj->ForInput([](NDObject *in) { in->reuse_dep_ = 1; });
    } else if (obj->GetObjectType() == kSplitOp && static_cast<SplitOp *>(obj)->slice_idx_ == 0) {
      auto main = static_cast<SplitOpM *>(obj);
      for (auto sib : main->siblings_) {
        if (sib->reuse_dep_) {
          main->reuse_dep_ = 1;
          break;
        }
      }
    }
  }
  for (auto obj = bb.Begin(); obj != bb.End();) {
    auto next = bb.Next(obj);
    if (obj->reuse_dep_ == 0) {
      bb.Erase(obj);
    }
    obj = next;
  }
}

namespace {
struct VisitState {
  uint32_t cnt{0};
  std::vector<uint64_t> mask;
  std::vector<uint32_t> visit;
  std::unordered_map<NDObject *, uint64_t> view_index;
  std::vector<NDObject *> joins;
  std::vector<std::pair<NDObject *, uint64_t>> stack;
  std::unordered_set<NDObject *> join_seen;
  std::vector<NDObject *> objects;
};

void CollectJoins(NDObject *root, VisitState &st) {
  st.cnt++;
  st.stack.clear();
  st.join_seen.clear();
  st.joins.clear();
  auto visit = [&](NDObject *obj, uint64_t mask) {
    auto &seen = st.visit[obj->index_];
    if (seen != st.cnt) {
      seen = st.cnt;
      st.mask[obj->index_] = mask;
      st.stack.push_back({obj, mask});
      return;
    }
    auto merged = st.mask[obj->index_] | mask;
    if (merged != st.mask[obj->index_]) {
      st.mask[obj->index_] = merged;
      st.stack.push_back({obj, merged});
      if ((!obj->IsLoad() || obj->GetObjectType() == kViewLoad) && st.join_seen.insert(obj).second) st.joins.push_back(obj);
    }
  };
  visit(root, 0);
  while (!st.stack.empty()) {
    auto [top, top_mask] = st.stack.back();
    st.stack.pop_back();
    auto mask = top_mask;
    if (top->IsViewOp()) {
      NDObject *key = top;
      if (top->GetObjectType() == kSplitOp && static_cast<SplitOp *>(top)->slice_idx_ != 0)
        key = static_cast<SplitOp *>(top)->main_;
      mask |= st.view_index.try_emplace(key, 1ULL << st.view_index.size()).first->second;
    }
    top->ForInput([&](NDObject *in) { visit(in, mask); });
  }
}

struct DiamondCloneHelper final : public CloneHelper {
  std::unordered_map<NDObject *, NDObject *> map_;
  BasicBlock *bb_{nullptr};
  NDObject *pos_{nullptr};
  explicit DiamondCloneHelper(BasicBlock *bb, NDObject *pos) : bb_(bb), pos_(pos) {}
  NDObject *Insert(NDObject *clone) {
    std::vector<NDObject *> stuff_ops;
    clone->Normalize(stuff_ops);
    ASSERT(stuff_ops.empty());
    bb_->Insert(pos_, clone);
    return clone;
  }
  NDObject *GetClone(NDObject *op) override {
    auto it = map_.find(op);
    if (it != map_.end()) return it->second;
    if (op->IsLoad()) {
      auto input = static_cast<NDAccess *>(op);
      while (input->CheckFlag(OBJ_FLAG_LOAD_BIND)) input = input->LoadBind();
      auto bind = Insert(input->CloneBind());
      bb_->AddUser(input, bind);
      return bind;
    }
    if (op->GetObjectType() == kSplitOp) {
      auto sib = static_cast<SplitOp *>(op);
      auto main = sib->main_;
      if (!map_.count(main)) {
        auto mc = new SplitOpM(GetClone(main->lhs_), main->split_axis_ref_, main->split_size_,
                               main->siblings_.size());
        bb_->Insert(pos_, mc);
        map_[main] = mc;
        for (size_t j = 1; j < main->siblings_.size(); ++j) {
          auto cj = mc->AddSibling();
          bb_->Insert(pos_, cj);
          map_[main->siblings_[j]] = cj;
        }
        std::vector<NDObject *> stuff_ops;
        mc->Normalize(stuff_ops);
        ASSERT(stuff_ops.empty());
      }
      return map_[op];
    }
    map_[op] = Insert(op->CloneUpdate(*this));
    return map_[op];
  }
  IntArrayRef *GetClone(IntArrayRef *shape) override { return shape; }
  ScalarRef *GetClone(ScalarRef *scalar) override { return scalar; }
  void SetClone(NDObject *op, NDObject *clone) override { map_[op] = clone; }
};

bool RepairFork(BasicBlock &bb, NDObject *fork) {
  std::vector<NDObject *> uniq;
  std::unordered_set<NDObject *> seen;
  for (auto u : bb.GetUsers(fork)) {
    auto rep = u->GetObjectType() == kSplitOp ? static_cast<NDObject *>(static_cast<SplitOp *>(u)->main_) : u;
    if (seen.insert(rep).second) uniq.push_back(rep);
  }
  bool split_only = false;
  if (uniq.size() < 2) {
    if (uniq.size() == 1 && uniq[0]->GetObjectType() == kSplitOp) {
      auto main = static_cast<SplitOp *>(uniq[0])->main_;
      split_only = std::count_if(main->siblings_.begin(), main->siblings_.end(),
                                 [&](SplitOp *s) { return s->lhs_ == fork; }) >= 2;
    }
    if (!split_only) return false;
  }

  for (size_t u = split_only ? 0 : 1; u < uniq.size(); ++u) {
    auto user = uniq[u];
    if (user->IsStore()) continue;
    DiamondCloneHelper helper(&bb, fork);
    auto fork_clone = helper.GetClone(fork);
    if (user->GetObjectType() == kSplitOp) {
      for (auto sib : static_cast<SplitOp *>(user)->main_->siblings_)
        if (sib->lhs_ == fork) { bb.UpdateInput(sib, fork, fork_clone); break; }
    } else {
      bb.UpdateInput(user, fork, fork_clone);
    }
    return true;
  }
  return false;
}

bool RepairOneRound(BasicBlock &bb, VisitState &st) {
  st.objects.clear();
  int idx = 0;
  for (NDObject *iter = bb.Begin(); iter != bb.End(); iter = bb.Next(iter)) {
    iter->index_ = idx++;
    st.objects.push_back(iter);
  }
  st.mask.assign(st.objects.size(), 0);
  st.visit.assign(st.objects.size(), 0);
  st.view_index.clear();
  for (auto store : st.objects) {
    if (!store->IsStore() || !bb.GetUserNum(store->lhs_)) continue;
    CollectJoins(store->lhs_, st);
    for (auto fork : st.joins) {
      if (RepairFork(bb, fork)) return true;
    }
  }
  return false;
}

}  // namespace

void EliminateDiamondView(BasicBlock &bb) {
  int view_cnt = 0;
  for (NDObject *iter = bb.Begin(); iter != bb.End(); iter = bb.Next(iter)) {
    if (iter->IsViewOp() && (iter->obj_id_ != kSplitOp || static_cast<SplitOp *>(iter)->slice_idx_ == 0)) {
      view_cnt++;
    }
  }
  if (view_cnt < 2) return;
  VisitState st;
  for (int i = 0; i < 8; ++i) {
    if (!RepairOneRound(bb, st)) return;
  }
}

void AxpyFusion(BasicBlock &bb) {
  if (g_system.Arch() != kAiCore_C310) {
    return;
  }
  auto match = [&bb](NDObject *obj) -> BinaryScalarOp * {
    if (obj->GetObjectType() != kBinaryS || obj->type_id_ != kFloat32 || bb.GetUserNum(obj) != 1) {
      return nullptr;
    }
    auto mul = static_cast<BinaryScalarOp *>(obj);
    return mul->GetOpType() == kMuls && !mul->IsScalarRef() && mul->lhs_->type_id_ == kFloat32 ? mul : nullptr;
  };
  std::unordered_map<IntArrayRef *, IntArrayRef *> shapes;
  for (auto obj = bb.Begin(); obj != bb.End();) {
    auto next = bb.Next(obj);
    if (auto shape = shapes.find(obj->shape_ref_); shape != shapes.end()) {
      obj->shape_ref_ = shape->second;
    }
    if (obj->GetObjectType() == kBinary && obj->type_id_ == kFloat32 &&
        static_cast<BinaryOp *>(obj)->GetOpType() == kAdd) {
      auto self = obj->lhs_;
      auto mul = match(obj->rhs_);
      if (mul == nullptr) {
        self = obj->rhs_;
        mul = match(obj->lhs_);
      }
      if (mul != nullptr && self->type_id_ == kFloat32) {
        auto fused = new AxpyOp(mul->lhs_, self, mul->GetScalar(), vFma::kScalarFactor, false);
        if (bb.is_dynamic_) {
          shapes[obj->shape_ref_] = fused->shape_ref_;
        } else {
          std::vector<NDObject *> stuff;
          fused->Normalize(stuff);
          ASSERT(stuff.empty());
        }
        bb.Insert(obj, fused);
        for (auto user : bb.GetUsers(obj)) {
          bb.UpdateInput(user, obj, fused);
        }
        bb.Erase(obj);
        bb.Erase(mul);
      }
    }
    obj = next;
  }
}

#ifdef DVM_ARCH_GPU
class PassOptimizerGpu : public PassOptimizer {
 public:
  void RunPass(BasicBlock &bb, bool dyn_shape) override {
    DeadCodeEliminate(bb);
    if (!dyn_shape) {
      EliminateReshape(bb);
    }
    EliminateDiamondView(bb);
    CompactPeakLiveness(bb);
    ReorderLoad(bb);
    ReorderStore(bb);
  }
};
PassOptimizer *CreateOptimizer(AiCoreArch arch) {
  (void)arch;
  return new PassOptimizerGpu();
}
#else
class PassOptimizerC220 : public PassOptimizer {
 public:
  void RunPass(BasicBlock &bb, bool dyn_shape) override {
    DeadCodeEliminate(bb);
    if (!dyn_shape) {
      EliminateReshape(bb);
    }
    EliminateDiamondView(bb);
    CompactPeakLiveness(bb);
    ReorderLoad(bb);
    ReorderStore(bb);
    InsertRemovePad(bb);
    VectorDoubleBuffer(bb);
  }
};

class PassOptimizerC310 : public PassOptimizer {
 public:
  void RunPass(BasicBlock &bb, bool dyn_shape) override {
    DeadCodeEliminate(bb);
    if (!dyn_shape) {
      EliminateReshape(bb);
    }
    EliminateDiamondView(bb);
    AxpyFusion(bb);
    VfFusion(bb);
    CompactPeakLiveness(bb);
    ReorderLoad(bb);
    ReorderStore(bb);
    VectorDoubleBuffer(bb);
  }
};

PassOptimizer *CreateOptimizer(AiCoreArch arch) {
  if (arch == kAiCore_C220) {
    return new PassOptimizerC220();
  }
  return new PassOptimizerC310();
}
#endif // DVM_ARCH_GPU
}  // namespace dvm::pass
