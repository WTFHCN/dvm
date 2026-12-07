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

#ifndef _DVM_PASS_H_
#define _DVM_PASS_H_

#include <algorithm>
#include <functional>
#include <vector>
#include "ops.h"

namespace dvm::pass {
template <typename Iter>
struct BlockRange {
  Iter first, last;
  Iter begin() const { return first; }
  Iter end() const { return last; }
};
struct CloneAlias {
  NDObject *origin;
  NDObject *replacement;
  bool operator<(const CloneAlias &other) const { return std::less<NDObject *>{}(origin, other.origin); }
};
using CloneAliases = std::vector<CloneAlias>;

class ObjectList {
 public:
  ObjectList() : sentinel_(kDataTypeEnd) {}
  void Build(const std::vector<NDObject *> &objects, bool reindex);

  void Insert(NDObject *pos, NDObject *obj) {
    auto prev = Prev(pos);
    SetPrev(obj, prev);
    SetNext(obj, pos);
    SetPrev(pos, obj);
    SetNext(prev, obj);
    size_++;
  }

  // Erasing the cached successor invalidates the traversal.
  template <bool reverse, bool compute_only = false>
  class Iterator {
   public:
    Iterator(NDObject *op, NDObject *end) : end_(end) { Advance(op); }
    NDObject *operator*() const { return current_; }
    Iterator &operator++() {
      Advance(next_);
      return *this;
    }
    bool operator!=(const Iterator &other) const { return current_ != other.current_; }

   private:
    static NDObject *Step(NDObject *op) { return reverse ? Prev(op) : Next(op); }
    void Advance(NDObject *op) {
      if constexpr (compute_only) {
        while (op != end_ && !op->IsSimd()) {
          op = Step(op);
        }
      }
      current_ = op;
      next_ = Step(op);
    }
    NDObject *end_;
    NDObject *current_;
    NDObject *next_;
  };

  Iterator<false> begin() { return {Begin(), End()}; }
  Iterator<false> end() { return {End(), End()}; }
  BlockRange<Iterator<true>> Reverse() { return {{Prev(End()), End()}, {End(), End()}}; }
  BlockRange<Iterator<false, true>> ComputeOps() { return {{Begin(), End()}, {End(), End()}}; }

  void Erase(NDObject *obj) {
    auto prev = Prev(obj);
    auto next = Next(obj);
    SetNext(prev, next);
    SetPrev(next, prev);
    size_--;
  }

  NDObject *Begin() { return Next(&sentinel_); }
  NDObject *End() { return &sentinel_; }
  NDObject *ReverseBegin() { return Prev(&sentinel_); }
  NDObject *ReverseEnd() { return &sentinel_; }

  static NDObject *Next(NDObject *obj) { return reinterpret_cast<NDObject *>(obj->insn_); }
  static NDObject *Prev(NDObject *obj) { return reinterpret_cast<NDObject *>(obj->tail_insn_); }
  static void SetNext(NDObject *obj, NDObject *next) { obj->insn_ = reinterpret_cast<uint64_t *>(next); }
  static void SetPrev(NDObject *obj, NDObject *prev) { obj->tail_insn_ = reinterpret_cast<uint64_t *>(prev); }

 protected:
  NDLoadDummy sentinel_;
  size_t size_;
  size_t capacity_;
};

inline size_t GetInputsNum(NDObject *obj) {
  size_t count = 0;
  obj->ForInput([&count](NDObject *) {
    ++count;
  });
  return count;
}

class BasicBlock : public ObjectList {
 public:
  struct Edge {
    int64_t next;
    NDObject *user;
  };

  struct UserIterator {
    const Edge *edges;
    int index;
    NDObject *operator*() const { return edges[index].user; }
    UserIterator &operator++() {
      index = edges[index].next;
      return *this;
    }
    bool operator!=(const UserIterator &other) const { return index != other.index; }
  };

  struct UserRange {
    UserIterator first, last;
    UserIterator begin() const { return first; }
    UserIterator end() const { return last; }
  };

  BasicBlock(const std::vector<NDObject *> &objects, GraphTracker *tracker = nullptr, bool is_dynamic = false,
             CloneAliases *aliases = nullptr);

  inline size_t size() const { return size_; }
  inline size_t capacity() const { return capacity_; }

  // For a replacement producer, pass the value it represents in a static graph clone.
  NDObject *Insert(NDObject *pos, NDObject *object, NDObject *origin = nullptr);
  void Erase(NDObject *object);
  void RemoveEdge(NDObject *pred, NDObject *user);
  NDObject *Move(NDObject *pos, NDObject *object);
  // Update all occurrences of old in this user. Both values must be in the block.
  void UpdateInput(NDObject *obj, NDObject *old, NDObject *update);

  void PushFront(NDObject *ptr) { Insert(Begin(), ptr); }
  void PushBack(NDObject *ptr) { Insert(End(), ptr); }

  template <bool if_update_index = true>
  std::vector<NDObject *> ToVector();

  void Export(std::vector<NDObject *> &objects);

  // Each input slot contributes a use, even when a user repeats an operand.
  // This view borrows the edge storage. Use ReplaceUsesIf when editing the graph.
  UserRange GetUsers(NDObject *object) const {
    return {{edges_.data(), GetHead(object)}, {edges_.data(), -1}};
  }

  size_t GetUserNum(NDObject *object) const {
    size_t num = 0;
    for (auto idx = GetHead(object); idx != -1; idx = edges_[idx].next) {
      num++;
    }
    return num;
  }

  template <typename Predicate>
  bool AllUsers(NDObject *object, Predicate matches) const {
    for (auto idx = GetHead(object); idx != -1; idx = edges_[idx].next) {
      if (!matches(edges_[idx].user)) return false;
    }
    return true;
  }

  bool IsMultiUsers(NDObject *object) const {
    auto idx = GetHead(object);
    return idx != -1 && edges_[idx].next != -1;
  }

  inline void AddUser(NDObject *obj, NDObject *new_user) {
    edges_.push_back({GetHead(obj), new_user});
    SetHead(obj, static_cast<int>(edges_.size() - 1));
  }

  // Both nodes must be in the block. Keep a newly inserted wrapper's input intact.
  // The predicate may inspect the user but must not mutate the block.
  template <typename Pred>
  void ReplaceUsesIf(NDObject *old, NDObject *replacement, Pred select) {
    if (old == replacement) {
      return;
    }
    int prev = -1;
    for (int i = GetHead(old); i != -1;) {
      auto &edge = edges_[i];
      int next = edge.next;
      auto *user = edge.user;
      if (user != replacement && select(user) && Rebind(user, old, replacement)) {
        UnlinkEdge(old, prev, next);
        edge.next = GetHead(replacement);
        SetHead(replacement, i);
      } else {
        prev = i;
      }
      i = next;
    }
  }
  void ReplaceAllUses(NDObject *old, NDObject *replacement) {
    ReplaceUsesIf(old, replacement, [](NDObject *) { return true; });
  }

  GraphTracker *Tracker() { return tracker_; }
  void RecordCloneAlias(NDObject *origin, NDObject *alias) {
    if (clone_aliases_) clone_aliases_->push_back({origin, alias});
  }

  std::vector<NDObject *> dels_;
  std::vector<NDObject *> news_;
  bool is_dynamic_{false};

 protected:
  static int GetHead(NDObject *obj) { return obj->xbuf_; }
  static void SetHead(NDObject *obj, int head) { obj->xbuf_ = head; }

  void AddInputs(NDObject *user) {
    user->ForInput([this, user](NDObject *input) {
      AddUser(input, user);
    });
  }
  void DelInputs(NDObject *user) {
    user->ForInput([this, user](NDObject *input) {
      RemoveEdge(input, user);
    });
  }
  void UnlinkEdge(NDObject *op, int prev, int next) {
    if (prev == -1) {
      SetHead(op, next);
    } else {
      edges_[prev].next = next;
    }
  }
  bool Rebind(NDObject *user, NDObject *old, NDObject *replacement);

  std::vector<Edge> edges_;
  GraphTracker *tracker_;
  CloneAliases *clone_aliases_;
};

// ------ Introducing Pass--------

/// @brief Reorder Store, to reduce maximum num of live variables
/// @details Check the variable used by Store, if the Store operator is
/// the only consumer of the variable, move the Store operator
/// @example
/// vkernel.graph() {
///   %0 = Load()
///   %1 = Load()
///   %2 = Binary(%0, %1)
///   %3 = Binary(%0, %1)
///   %4 = Store(%3)
///   %5 = Store(%2)
/// }
/// ---------->
/// vkernel.graph() {
///   %0 = Load()
///   %1 = Load()
///   %2 = Binary(%0, %1)
///   %5 = Store(%2)
///   %3 = Binary(%0, %1)
///   %4 = Store(%3)
/// }
/// ----------
void ReorderStore(BasicBlock &block);

/// @brief Reorder Load, to bring the that were used earlier forward
/// @example
/// vkernel.graph() {
///   %0 = Load()
///   %1 = Load()
///   %2 = Unary(%1)
///   %3 = Binary(%0, %2)
///   %4 = Load()
///   %5 = Binary(%3, %4)
///   %6 = Store(%5)
/// }
/// ---------->
/// vkernel.graph() {
///   %1 = Load()
///   %0 = Load()
///   %4 = Load()
///   %2 = Unary(%1)
///   %3 = Binary(%0, %2)
///   %5 = Binary(%3, %4)
///   %6 = Store(%5)
/// }
/// ----------
void ReorderLoad(BasicBlock &block);

// For debug
void PrintPeakLive(BasicBlock &bb);

/// @brief Reorder objects, to minimum peak live variables
/// @details there are two methods now.
/// The heuristic version is quick but sometimes give suboptimal results.
/// The DP version is slow but give optimal results.
/// Currently we use the heuristic method.
void CompactPeakLiveness(BasicBlock &bb);

/// @brief Eliminate Reshape Objects if possible
/// @example
/// vkernel.graph() {
///   %0::(4,8) = Load()
///   %1::(8,4) = Load()
///   %2::(4,8) = Reshape(%1)
///   %3::(4,8) = Binary(%0, %2)
///   %4::(4,8) = Store(%3)
/// }
/// ---------->
/// vkernel.graph() {
///   %0::(8,4) = Load()
///   %1::(8,4) = Load()
///   %2::(8,4) = Binary(%0, %1)
///   %3::(8,4) = Store(%2)
/// }
/// ----------
void EliminateReshape(BasicBlock &bb);

void AxpyFusion(BasicBlock &bb);

/// @brief Fuse supported C310 pointwise subgraphs and their input broadcasts into a JIT Custom op.
/// The pass is gated by the default-off Config VF fusion switch.
void VfFusion(BasicBlock &bb);

// Resolve candidate VF input broadcasts against the normalized iteration domain.
void FoldVfBroadcastInputs(std::vector<NDObject *> &objects);

/// @brief Optimize memory transfer operations, especially from UB (Unified Buffer) to GM (Global Memory), by
/// reorganizing non-continuous memory segments within the UB into a continuous memory layout. This significantly speeds
/// up the data transfer process to the GM.
void InsertRemovePad(BasicBlock &block);

void VectorDoubleBuffer(BasicBlock &block);

void DeadCodeEliminate(BasicBlock &bb);

void EliminateDiamondView(BasicBlock &bb);

using Pass = void (*)(BasicBlock &);

class PassOptimizer {
 public:
  PassOptimizer() = default;
  virtual ~PassOptimizer() {}
  void Run(std::vector<NDObject *> &objects, std::vector<NDObject *> &mng, GraphTracker *tracker,
           CloneAliases *aliases = nullptr) {
    auto bb = BasicBlock(objects, tracker, false, aliases);
    RunPass(bb, false);
    bb.Export(objects);
    mng.insert(mng.end(), bb.news_.begin(), bb.news_.end());
    if (aliases) std::sort(aliases->begin(), aliases->end());
  }
  void RunD(std::vector<NDObject *> &objects, std::vector<NDObject *> &mng, GraphTracker *tracker) {
    auto bb = BasicBlock(objects, tracker, true);
    RunPass(bb, true);
    bb.Export(objects);
    if (!bb.dels_.empty()) {
      mng.insert(mng.end(), bb.dels_.begin(), bb.dels_.end());
    }
  }
  virtual void RunPass(BasicBlock &bb, bool dyn_shape) = 0;
};

PassOptimizer *CreateOptimizer(AiCoreArch arch);
}  // namespace dvm::pass

#endif  // _DVM_PASS_H_
