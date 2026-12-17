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
#include "fusion/core/graph.h"

#include <c10/core/StreamGuard.h>
#include <c10/util/ScopeExit.h>

#include <atomic>
#include <chrono>
#include <sstream>
#include <unordered_set>
#include <utility>

#include "adapter/adapter.h"

namespace dvm_torch {

namespace {

std::atomic<bool> pending_stores{false};

}  // namespace

bool GraphManager::HasPending() { return pending_stores.load(std::memory_order_acquire); }

void Stats::Reset() {
  emitted = 0;
  flushes = 0;
  codegen_us = 0;
  launch_us = 0;
  bails = 0;
  stores_skipped = 0;
  by_reason.fill(0);
  graph_size_histogram.clear();
}

std::string Stats::ToString() const {
  std::ostringstream os;
  os << "emit=" << emitted << " flush=" << flushes << " bail=" << bails
     << " stores_skipped=" << stores_skipped
     << " codegen=" << codegen_us << "us launch=" << launch_us << "us sizes={";
  bool first = true;
  for (const auto &kv : graph_size_histogram) {
    if (!first) {
      os << ", ";
    }
    first = false;
    os << kv.first << "op*" << kv.second;
  }
  os << "}";
  return os.str();
}

GraphKernel::GraphKernel() { kernel_.Reset(dvm::kEager, dvm::kUnifyWS); }

GraphKernel::~GraphKernel() = default;

void GraphKernel::AppendSignature(const std::string &op) {
  has_state_ = true;
  if (!signature_.empty()) {
    signature_.push_back(';');
  }
  signature_ += op;
}

dvm::IntArrayRef *GraphKernel::HoldShape(at::IntArrayRef shape) {
  has_state_ = true;
  if (used_shapes_ == shapes_.size()) shapes_.emplace_back();
  auto &slot = shapes_[used_shapes_++];
  slot.values.assign(shape.begin(), shape.end());
  slot.ref = dvm::IntArrayRef(slot.values.data(), slot.values.size());
  return &slot.ref;
}

dvm::NDObject *GraphKernel::LoadStorage(const at::Tensor &t, TensorEntry &e) {
  has_state_ = true;
  const auto dtype = ToDvmDtype(t.scalar_type());
  auto shape_ref = HoldShape(t.sizes());
  auto strides = t.is_contiguous() ? nullptr : HoldShape(t.strides());
  e.strides = strides;
  e.addr = t.data_ptr();
  e.value = strides ? kernel_.Load(e.addr, shape_ref, strides, dtype) : kernel_.Load(e.addr, shape_ref, dtype);
  e.has_memory_load = true;
  e.needs_store = false;
  e.offset = t.storage_offset();
  e.shape.assign(t.sizes().begin(), t.sizes().end());
  e.dtype = t.scalar_type();
  e.anchor.emplace(t.getIntrusivePtr());
  e.keep_alive = t.storage();
  return e.value;
}

dvm::NDObject *GraphKernel::Read(const at::Tensor &t) {
  if (const TensorEntry *exact = table_.FindExact(t)) {
    if (exact->value != nullptr) {
      return exact->value;
    }
  }
  // Storage is known but this is a view, or the value was already stored back:
  // reload from global memory so the graph sees what is actually there.
  TensorEntry &e = table_.Upsert(t);
  return LoadStorage(t, e);
}

GraphKernel::BoolPredicate GraphKernel::ResolveBoolPredicate(dvm::NDObject *value) const {
  const auto it = bool_predicates_.find(value);
  return it == bool_predicates_.end() ? BoolPredicate{value, false} : it->second;
}

void GraphKernel::RecordBoolPredicate(dvm::NDObject *result, dvm::NDObject *input, bool inverted) {
  auto predicate = ResolveBoolPredicate(input);
  predicate.inverted ^= inverted;
  bool_predicates_[result] = predicate;
}

dvm::NDObject *GraphKernel::ReduceSum(dvm::NDObject *input, at::IntArrayRef dims, bool keepdim) {
  ++reduction_ops_;
  return kernel_.Reduce<dvm::kSum>(input, HoldShape(dims), keepdim);
}

dvm::NDObject *GraphKernel::Broadcast(dvm::NDObject *input, at::IntArrayRef shape) {
  return kernel_.Broadcast(input, HoldShape(shape));
}

void GraphKernel::RecordStore(const at::Tensor &t, dvm::NDObject *value, bool inplace) {
  has_state_ = true;
  TensorEntry &e = table_.Upsert(t);
  e.value = value;
  e.needs_store = true;
  // Preserve earlier memory loads even when this storage now has a produced value.
  e.offset = t.storage_offset();
  e.shape.assign(t.sizes().begin(), t.sizes().end());
  e.strides = nullptr;
  e.dtype = t.scalar_type();
  e.addr = t.data_ptr();
  e.anchor.emplace(t.getIntrusivePtr());
  // Pin the storage: without it the allocator may hand this address to a later
  // tensor in the same graph, corrupting the load map. TrimPolicy bounds how
  // many can accumulate before a flush.
  e.keep_alive = t.storage();
  pending_stores_.push_back(PendingStore{SideTable::StorageOf(t), value, inplace});
  pending_stores.store(true, std::memory_order_release);
  ++emitted_ops_;
  trim_.OnEmit();
}

void GraphKernel::Write(const at::Tensor &out, dvm::NDObject *value) {
  RecordStore(out, value, false);
}

void GraphKernel::WriteInplace(const at::Tensor &self, dvm::NDObject *value) {
  RecordStore(self, value, true);
}

bool GraphKernel::Flush(c10::Stream stream, Stats *stats) {
  if (in_flush_) {
    // Re-entrant flush from the allocator: leave the graph alone.
    return false;
  }
  if (Empty()) {
    if (has_state_) {
      Reset();
    }
    return false;
  }
  // Workspace allocation and launch must both use the producing device and stream.
  c10::OptionalStreamGuard stream_guard;
  if (stream != GetAdapter().CurrentStream()) stream_guard.reset_stream(stream);
  in_flush_ = true;
  // Release the guard and the workspace however we leave this function: a
  // DvmException during codegen would otherwise wedge the graph permanently.
  struct FlushGuard : dvm::WsAllocator {
    explicit FlushGuard(GraphKernel *graph) : self(graph) {}
    GraphKernel *self;
    void *ws{nullptr};
    void *Alloc(size_t size) override {
      // kUnifyWS requests one allocation for all split kernels.
      TORCH_CHECK(ws == nullptr, "torch_dvm: multiple unified workspace allocations");
      ws = size != 0 ? GetAdapter().WsAlloc(size) : nullptr;
      return ws;
    }
    ~FlushGuard() {
      self->in_flush_ = false;
      if (ws != nullptr) {
        GetAdapter().WsFree(ws);
      }
    }
  } guard{this};

  const size_t graph_ops = pending_stores_.size();

  // One store per storage. A value whose owner is already gone is a dead store
  // and need not reach global memory; live aliases still require the last value.
  std::unordered_set<c10::StorageImpl *> emitted;
  size_t stores_issued = 0;
  for (auto it = pending_stores_.rbegin(); it != pending_stores_.rend(); ++it) {
    if (!emitted.insert(it->storage).second) {
      // An earlier store of the same storage was superseded by this one.
      continue;
    }
    TensorEntry *entry = table_.GetByStorage(it->storage);
    if (entry == nullptr) {
      continue;
    }
    // Dead-store elimination. The anchor is the TensorImpl that produced the
    // value; when it is gone we still have to write if any other tensor shares
    // the storage -- a live view reads through the same buffer.
    if (entry->anchor.has_value() && entry->anchor->expired() &&
        entry->keep_alive.use_count() <= 1) {
      ++stats->stores_skipped;
      continue;
    }
    // Two-argument Store is the contiguous form; the three-argument overload
    // takes a *stride*, not a shape, and lands in NDViewStore.
    dvm::NDObject *st = kernel_.Store(entry->addr, it->value);
    kernel_.SetStoreInplace(st);
    ++stores_issued;
  }

  if (stores_issued == 0) {
    // Every value was transient and DVM cannot codegen a graph with no store.
    // Nothing observable escapes, so dropping the graph is correct.
    Reset();
    return true;
  }

  auto t0 = std::chrono::steady_clock::now();
  kernel_.Normalize();
  kernel_.CodeGen(nullptr, 0, &guard);
  auto t1 = std::chrono::steady_clock::now();
  int ret = kernel_.Launch(stream.native_handle());
  auto t2 = std::chrono::steady_clock::now();

  stats->codegen_us += static_cast<size_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
  stats->launch_us += static_cast<size_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count());
  ++stats->flushes;
  stats->emitted += emitted_ops_;
  stats->graph_size_histogram[graph_ops] += 1;
  if (ret != 0) {
    GetAdapter().CheckLastError();
  }

  Reset();
  return ret == 0;
}

void GraphKernel::Reset() {
  bool_predicates_.clear();
  pending_stores.store(false, std::memory_order_release);
  kernel_.Reset(dvm::kEager, dvm::kUnifyWS);
  pending_stores_.clear();
  used_shapes_ = 0;
  table_.Clear();
  signature_.clear();
  has_state_ = false;
  in_flush_ = false;
  emitted_ops_ = 0;
  reduction_ops_ = 0;
  trim_.Reset();
}

GraphManager &GraphManager::Instance() {
  static GraphManager gm;
  return gm;
}

GraphManager::~GraphManager() {
  // Never let a process exit with a half-built graph and a dangling kernel.
  try {
    Flush(FlushReason::kProcessExit);
  } catch (...) {
  }
}

GraphManager::ScopedLock GraphManager::Lock() { return ScopedLock(mu_); }

GraphKernel *GraphManager::Get(c10::Stream stream) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (pending_cast_) {
    Flush(FlushReason::kNonFusibleOp);
  }
  if (current_ != nullptr &&
      (stream != current_stream_ || owner_ != std::this_thread::get_id())) {
    Flush(FlushReason::kStreamSwitch);
  }
  // Rebind unconditionally: the branch above leaves current_ non-null, so
  // relying on the null check alone would keep launching on the old stream.
  if (current_ == nullptr) {
    current_ = new GraphKernel();
  }
  current_stream_ = stream;
  owner_ = std::this_thread::get_id();
  return current_;
}

void GraphManager::DeferCast(DeferredCast cast) {
  if (HasPending()) {
    Flush(FlushReason::kNonFusibleOp);
  }
  owner_ = std::this_thread::get_id();
  pending_cast_ = std::move(cast);
  pending_stores.store(true, std::memory_order_release);
}

DeferredCast *GraphManager::MatchCast(const at::Tensor &t, bool backward) {
  if (!pending_cast_ || owner_ != std::this_thread::get_id()) return nullptr;
  auto &cast = *pending_cast_;
  const auto &value = cast.intermediate;
  if (cast.result.defined() || cast.probabilities.defined() != backward ||
      cast.stream != GetAdapter().CurrentStream() || !value.is_alias_of(t) ||
      value.storage_offset() != t.storage_offset() || value.sizes() != t.sizes()) {
    return nullptr;
  }
  return &cast;
}

GraphKernel *GraphManager::PromoteCast() {
  // Keep HasPending() true until the replacement graph is materialised.
  auto stream = pending_cast_->stream;
  pending_cast_.reset();
  return Get(stream);
}

void GraphManager::Discard() {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  pending_cast_.reset();
  if (current_ != nullptr) {
    delete current_;
    current_ = nullptr;
  }
  pending_stores.store(false, std::memory_order_release);
}

void GraphManager::Flush(FlushReason reason) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (in_capture_ || no_flush_depth_ > 0) {
    return;
  }
  if (pending_cast_) {
    // Readers on other threads must still take the lock until the copy is submitted.
    auto clear = c10::make_scope_exit([] { pending_stores.store(false, std::memory_order_release); });
    std::exchange(pending_cast_, std::nullopt)->Run();
  } else if (current_ != nullptr) {
    current_->Flush(*current_stream_, &stats_);
  } else {
    return;
  }
  stats_.by_reason[static_cast<size_t>(reason)] += 1;
}

bool GraphManager::NeedFlushForInputs(at::TensorList inputs, size_t writable_prefix,
                                      bool reuse_produced_writes) const {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  return current_ != nullptr &&
         current_->NeedFlushForInputs(inputs, writable_prefix, reuse_produced_writes);
}

std::map<FlushReason, size_t> GraphManager::ReasonTotals() const {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  std::map<FlushReason, size_t> out;
  const auto &arr = stats_.by_reason;
  for (size_t i = 0; i < arr.size(); ++i) {
    if (arr[i] != 0) {
      out[static_cast<FlushReason>(i)] = arr[i];
    }
  }
  return out;
}

void GraphManager::SetEnabled(bool on) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  Flags f = GetFlags();
  f.enabled = on;
  if (on && f.mode == FusionMode::kOff) {
    f.mode = FusionMode::kOverride;
  }
  if (!on) {
    f.mode = FusionMode::kOff;
  }
  SetFlags(f);
}

GraphManager::NoFlushScope::NoFlushScope() {
  GraphManager &gm = GraphManager::Instance();
  std::lock_guard<std::recursive_mutex> lock(gm.mu_);
  previous_ = gm.no_flush_depth_ > 0;
  ++gm.no_flush_depth_;
}

GraphManager::NoFlushScope::~NoFlushScope() {
  GraphManager &gm = GraphManager::Instance();
  std::lock_guard<std::recursive_mutex> lock(gm.mu_);
  if (!previous_) {
    gm.no_flush_depth_ = 0;
  } else {
    --gm.no_flush_depth_;
  }
}

extern "C" __attribute__((visibility("default"))) void dvm_torch_flush_if_pending(void) {
  GraphManager::Instance().Flush(FlushReason::kEventRecord);
}

}  // namespace dvm_torch
