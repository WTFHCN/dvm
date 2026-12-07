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
#include <array>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <utility>
#include "kernel.h"
#include "schedule.h"
#include "xkernel.h"
#include "msprof.h"

namespace dvm {
class IdleCleanWrap : public CodeWrap {
 public:
  ~IdleCleanWrap() override { Clear(); }

  void CodeGen(const std::vector<NDObject *> &cleans) {
    Clear();
    for (auto op : cleans) {
      auto store = static_cast<NDAccess *>(op);
      auto k = new VKernelD();
      KernelBuilder b(k);
      auto broadcast = b.Broadcast(0, store->shape_ref_, store->type_id_);
      auto out = static_cast<NDAccess *>(b.Store(store->addr_.gm, broadcast));
      k->CodeGen();
      auto &addr = store->addr_;
      addr.Update(&addr.data);
      k->code_.BindOpFast(out->addr_, addr);
      kernels_.push_back(k);
    }
  }

  void Clear() {
    if (!kernels_.empty()) {
      for (auto k : kernels_) {
        delete k;
      }
      kernels_.clear();
    }
  }

  int LaunchWrap(void *workspace, void *stream) override {
    for (auto k : kernels_) {
      k->code_.RelocBinds(nullptr);
      k->code_.Launch(nullptr, stream);
    }
    return 0;
  }

  void DasWrap(std::ostringstream &oss) override {
    for (auto k : kernels_) {
      k->code_.DisAssemble(oss);
    }
    oss << "\nvmain.idle() {}";
  }

  void CollectWrap(std::vector<Code *> &codes) override {
    for (auto k : kernels_) {
      k->code_.Collect(codes);
    }
  }

 private:
  std::vector<VKernelD *> kernels_;
};

class IdleCodeWrap : public CodeWrap {
 public:
  int LaunchWrap(void *workspace, void *stream) override { return 0; }
  void DasWrap(std::ostringstream &oss) override {
    oss << "vmain.idle() {}";
  }
};


VKernel::~VKernel() {
  delete idle_clean_wrap_;
  delete msprof_;
}

void VKernel::UpdateIdle(const std::vector<NDObject *> &cleans) {
  static IdleCodeWrap idle_code_wrap;
  if (cleans.empty()) {
    code_.InsertWrap(&idle_code_wrap);
  } else {
    if (idle_clean_wrap_ == nullptr) {
      idle_clean_wrap_ = new IdleCleanWrap();
    }
    idle_clean_wrap_->CodeGen(cleans);
    code_.InsertWrap(idle_clean_wrap_);
  }
}

void VKernel::Normalize() { pre_ws_size_ = CodeGen(); }

void VKernel::CodeGenR(const RelocEntry *relocs, size_t reloc_size, WsAllocator *ws_alloc) {
  auto reloc = relocs;
  for (size_t i = 0; i < reloc_size; ++i, ++reloc) {
    static_cast<NDAccess *>(reloc->io)->addr_.Reloc(reloc->addr);
  }
  if (g_system.enable_profile_) {
    if (msprof_ == nullptr) {
      msprof_ = new MsprofHelper();
      auto &info = msprof_->info_;
      info.op_name = op_name_ ? op_name_ : "UnnamedDvmOp";
      info.op_fullname = op_fullname_ ? op_fullname_ : "UnnamedDvmOp";
      info.block_dim =code_.block_dim_;
      for (size_t i = 0; i < reloc_size; ++i) {
        auto op = relocs[i].io;
        if (op->IsLoad()) {
          info.AppendInput(op);
        } else {
          info.AppendOutput(op);
        }
      }
      msprof_->InitReportNode();
    } else if (IsDynamic()) {
      msprof_->UpdateReportNode(code_.block_dim_);
    }
  }
  if (ws_alloc) {
    pre_ws_mem_ = ws_alloc->Alloc(pre_ws_size_);
  }
}

int VKernel::Launch(void *stream) {
  code_.RelocBinds(pre_ws_mem_);
  if (likely(!g_system.enable_profile_ || msprof_ == nullptr)) {
    return code_.Launch(pre_ws_mem_, stream);
  } else {
    struct _MsprofLaunchGuard : public CodeLaunchGuard {
      _MsprofLaunchGuard(Code &code, MsprofHelper *helper) : CodeLaunchGuard(code), helper_(helper) {}


      int CodeLaunch(Code *code, void *workspace, void *stream) {
        helper_->Update(code->target_);
        int ret = code->DoLaunch(workspace, stream);
        helper_->ReportTask();
        return ret;
      }
      MsprofHelper *helper_;
    };
    _MsprofLaunchGuard guard(code_, msprof_);
    return code_.Launch(pre_ws_mem_, stream);
  }
}

void VKernel::Clone(VKernel *base, CloneHelper &helper) { DvmException("unsupport clone kernel"); }

struct XbufPool {
  using Node = std::pair<uint64_t, NDObject *>;
  enum { BUILTIN_POOL_SIZE = 16 };

  XbufPool(uint32_t size) {
    if (likely(size <= BUILTIN_POOL_SIZE)) {
      pool_ = builtin_pool_;
      size_mask_ = BUILTIN_POOL_SIZE - 1;
    } else {
      size = 1u << (32 - __builtin_clz(size - 1));
      pool_ = new Node[size];
      size_mask_ = size - 1;
    }
  }
  ~XbufPool() {
    if (size_mask_ > BUILTIN_POOL_SIZE) {
      delete[] pool_;
    }
  }
  void Push(uint64_t xbuf, NDObject *user) {
    auto &node = pool_[(prod_++) & size_mask_];
    node.first = xbuf;
    node.second = user;
  }
  Node &Pop() { return pool_[(cons_++) & size_mask_]; }
  Node &Front() const { return pool_[cons_ & size_mask_]; }
  bool Empty() const { return prod_ == cons_; }

  Node *pool_;
  uint32_t size_mask_;
  uint32_t prod_{0};
  uint32_t cons_{0};
  Node builtin_pool_[BUILTIN_POOL_SIZE];
};

#ifdef DVM_ARCH_GPU
namespace gpu {
struct AccessPlan {
  enum { MAX_RANGE = 3 };
  vPwAccess::AccType type;
  uint64_t ranges[MAX_RANGE];

  bool Aligned(const NDAccess &access, uint32_t elements) const {
    if (type == vPwAccess::kAccBroadcastAll) return true;
    if (ranges[0] % elements) return false;
    return type == vPwAccess::kAccBroadcastX || !(access.flags_ & OBJ_FLAG_EAGER) || access.addr_.data % (elements * ITEM_SIZE[access.type_id_]) == 0;
  }
};

bool GetIndex(const DimArray &shape, const DimArray &domain, AccessPlan &plan) {
  size_t i = 0;
  while (i < shape.size() && shape[i] == 1 && domain[i] == 1)  {
    i++;
  }
  if (i == shape.size()) {
    plan.type = vPwAccess::kAccBroadcastAll;
    return true;
  }
  bool broadcast_x = shape[i] == 1;
  bool in_broadcast = broadcast_x;
  size_t ridx = 0;
  plan.ranges[ridx] = domain[i++];
  for (; i < domain.size(); ++i) {
    if ((in_broadcast && shape[i] == 1) || (!in_broadcast && shape[i] == domain[i])) {
      plan.ranges[ridx] *= domain[i];
    } else if (++ridx < 2 || (ridx == 2 && in_broadcast)) {
      in_broadcast = !in_broadcast;
      plan.ranges[ridx] = domain[i];
    } else {
      return false;
    }
  }
  if (ridx == 0) {
    plan.type = broadcast_x ? vPwAccess::kAccBroadcastAll : vPwAccess::kAccDense;
    return true;
  }
  if (ridx == 1) {
    plan.type = broadcast_x ? vPwAccess::kAccBroadcastX : vPwAccess::kAccBroadcastY;
  } else {
    plan.type = vPwAccess::kAccBroadcastM;
  }
  return true;
}

static const uint32_t kPwUnaryIds[kUnaryTypeEnd] = {
  V_PW_SQRT, V_PW_ABS,   V_PW_LOG,   V_PW_EXP,  0,          V_PW_ISFINITE,
  0,         V_PW_ROUND, V_PW_FLOOR, V_PW_CEIL, V_PW_TRUNC, V_PW_TANH, V_PW_SIGMOID,
};

static const uint32_t kPwBinaryIds[kBinaryTypeEnd] = {
  0, 0, 0, 0, 0, 0, V_PW_ADD, V_PW_SUB, V_PW_MUL, V_PW_DIV, V_PW_POW, V_PW_MAX, V_PW_MIN,
};

static const uint32_t kPwBinarySIds[kBinarySOpEnd] = {
  0, 0, 0, 0, 0, 0, V_PW_ADDS, V_PW_MULS, V_PW_DIVS, V_PW_SDIV, V_PW_MAXS, V_PW_MINS,
};

static constexpr uint64_t kPwUnaryMask[] = {(1ull << kSqrt) | (1ull << kAbs) | (1ull << kLog) | (1ull << kExp) |
                                              (1ull << kIsFinite) | (1ull << kRound) | (1ull << kFloor) |
                                              (1ull << kCeil) | (1ull << kTrunc) | (1ull << kTanh) | (1ull << kSigmoid),
                                            (1ull << kSqrt) | (1ull << kAbs) | (1ull << kLog) | (1ull << kExp) |
                                              (1ull << kIsFinite) | (1ull << kTanh) | (1ull << kSigmoid),
                                            (1ull << kTanh) | (1ull << kSigmoid)};

static constexpr uint64_t kPwBinaryMask[] = {
  (1ull << kAdd) | (1ull << kSub) | (1ull << kMul) | (1ull << kDiv) | (1ull << kPow) | (1ull << kMaximum) |
    (1ull << kMinimum) | (1ull << BinaryOp::kAxpy),
  (1ull << kAdd) | (1ull << kSub) | (1ull << kMul) | (1ull << kDiv) | (1ull << kMaximum) | (1ull << kMinimum),
  (1ull << kAdd) | (1ull << kSub) | (1ull << kMul) | (1ull << kMaximum) | (1ull << kMinimum)};

static constexpr uint64_t kPwBinarySMask[] = {
  (1ull << kAdds) | (1ull << kMuls) | (1ull << kDivs) | (1ull << ksDiv) | (1ull << kMaximums) | (1ull << kMinimums),
  (1ull << kAdds) | (1ull << kMuls) | (1ull << kDivs) | (1ull << ksDiv) | (1ull << kMaximums) | (1ull << kMinimums),
  (1ull << kAdds) | (1ull << kMuls) | (1ull << kMaximums) | (1ull << kMinimums)};

// The dense operand may be updated in place. A transposed read must never overlap the store.
// An FP16 dense operand is widened before arithmetic and rounded on store.
static bool BuildTransposed(VectorKernel &kernel) {
  auto &code = kernel.code_;
  const auto &io = kernel.static_ops_;
  if (code.wrap_ || kernel.load_num_ != 2 || io.size() != 3 ||
      (io[0]->obj_id_ != kViewLoad && io[1]->obj_id_ != kViewLoad)) return false;

  const auto &ops = kernel.objects_;
  if (ops.empty() || ops.back()->obj_id_ != kStore) return false;
  auto store = static_cast<NDStore *>(ops.back());
  const bool half = store->type_id_ == kFloat16;
  if ((!half && store->type_id_ != kFloat32) || (half && store->lhs_->obj_id_ != kCast)) return false;
  auto binary = half ? store->lhs_->lhs_ : store->lhs_;
  if (binary->obj_id_ != kBinary || binary->type_id_ != kFloat32) return false;
  const auto type = static_cast<BinaryOp *>(binary)->GetOpType();
  if (type != kAdd && type != kSub && type != kMul && type != kDiv) return false;

  auto lhs = binary->lhs_, rhs = binary->rhs_;
  if (lhs->obj_id_ == kViewLoad || lhs->obj_id_ == kBroadcastTo) {
    if (type != kAdd && type != kMul) return false;
    std::swap(lhs, rhs);
  }
  if (half && (lhs->obj_id_ != kCast || lhs->type_id_ != kFloat32)) return false;
  auto input = half ? lhs->lhs_ : lhs;
  auto source = rhs->obj_id_ == kBroadcastTo ? rhs->lhs_ : rhs;
  if (input->obj_id_ != kLoad || input->type_id_ != store->type_id_ ||
      source->obj_id_ != kViewLoad || source->type_id_ != kFloat32) return false;
  // Two loads, a binary op and a store, with optional FP16 casts and broadcast.
  if (ops.size() != 4u + 2u * half + (source != rhs)) return false;

  auto dense = static_cast<NDLoad *>(input);
  auto view = static_cast<NDViewLoad *>(source);
  if (!dense->addr_.gm || !view->addr_.gm || !store->addr_.gm || dense->stride_ || store->stride_ ||
      dense->offset_bytes_ || view->offset_bytes_ || store->offset_bytes_ ||
      ((dense->flags_ | view->flags_ | store->flags_) & OBJ_FLAG_PERSISTENT_MASK & ~OBJ_FLAG_EAGER)) return false;
  const auto &domain = *store->shape_ref_;
  TransposeLayout layout;
  if (dense->shape_ref_->size != domain.size || view->shape_ref_->size != domain.size ||
      !layout.Match(domain.size, view->shape_ref_->data, view->src_stride_ref_->data, domain.data) ||
      !std::equal(domain.data, domain.data + domain.size, dense->shape_ref_->data)) return false;

  const size_t item_size = ITEM_SIZE[store->type_id_];
  const auto dst = store->addr_.data, left = dense->addr_.data, right = view->addr_.data;
  const auto bytes = layout.elements * item_size;
  auto overlaps = [dst, bytes](uint64_t address, size_t size) {
    return dst <= address ? address - dst < bytes : dst - address < size;
  };
  if ((dst | left) % (TransposeLayout::kLanes * item_size) || right % alignof(float) ||
      (dst != left && overlaps(left, bytes)) || overlaps(right, view->Size())) return false;

  code.Alloc(sizeof(vTransposeProgram));
  auto &program = code.GetTranspose();
  program = {dst, left, right, layout.rows, layout.columns, GetBinaryInsnID(static_cast<BinaryType>(type), kFloat32),
             half, layout.broadcast};
  store->addr_.Update(&program.destination);
  dense->addr_.Update(&program.dense);
  view->addr_.Update(&program.source);
  code.data_size_ = sizeof(program);
  code.target_ = Code::kTargetVec;
  code.vm_type_ = Code::kVmTranspose;
  code.threads_ = TransposeLayout::kThreads;
  code.shared_bytes_ = 0;
  code.block_dim_ = layout.elements / (layout.rows * TransposeLayout::kColumns);
  return true;
}

class PointwiseBuilder {
 public:
  PointwiseBuilder() = default;
  uint32_t Build(const std::vector<NDObject *> &objects, NDObject *dom, vPwProgram &program, uint32_t lane_elems) {
    auto &domain = dom->nd_.dims();
    uint32_t insn_num = 0;
    AssignSlots(objects);
    const auto elements = dom->nd_.dims().prod();
    program.elements = static_cast<uint32_t>(elements);
    uint64_t *pc = program.code;
    for (auto op : objects) {
      if (op->flags_ & OBJ_FLAG_DEAD || NeedSkip(op)) continue;
      switch (op->obj_id_) {
        case kBroadcastS:
          pc += EmitBroadcastS(pc, op, static_cast<BroadcastScalarOp *>(op)->GetScalar());
          break;
        case kLoad: {
          AccessPlan plan;
          GetIndex(op->nd_.dims(), domain, plan);
          pc += EmitAccess(pc, false, static_cast<uint32_t>(op->xbuf_), plan, static_cast<NDAccess *>(op), lane_elems);
          break;
        }
        case kStore: {
          AccessPlan plan;
          GetIndex(op->nd_.dims(), domain, plan);
          pc += EmitAccess(pc, true, Resolve(op->lhs_), plan, static_cast<NDAccess *>(op), lane_elems);
          break;
        }
        case kUnary:
          pc += EmitUnary(pc, op, kPwUnaryIds[static_cast<UnaryOp *>(op)->GetOpType()], Resolve(op->lhs_));
          break;
        case kBinaryS: {
          auto *bs = static_cast<BinaryScalarOp *>(op);
          pc += EmitBinaryS(pc, op, kPwBinarySIds[bs->GetOpType()], Resolve(op->lhs_), bs->GetScalar());
          break;
        }
        case kBinary: {
          uint32_t lhs = Resolve(op->lhs_);
          uint32_t rhs = Resolve(op->rhs_);
          auto *binary = static_cast<BinaryOp *>(op);
          if (binary->GetOpType() == BinaryOp::kAxpy) {
            auto *axpy = static_cast<AxpyOp *>(op);
            pc += EmitAxpy(pc, op, lhs, rhs, axpy->GetScalar(), axpy->IsScalarFactor(), axpy->NegateProduct());
          } else {
            pc += EmitBinary(pc, op, kPwBinaryIds[binary->GetOpType()], lhs, rhs);
          }
          break;
        }
        case kPower: {
          uint32_t lhs = Resolve(op->lhs_);
          uint32_t rhs = Resolve(op->rhs_);
          pc += EmitBinary(pc, op, V_PW_POW, lhs, rhs);
          break;
        }
        case kFma: {
          auto *fma = static_cast<FmaOp *>(op);
          uint32_t lhs = Resolve(fma->lhs_);
          uint32_t rhs = Resolve(fma->rhs_);
          uint32_t xhs = Resolve(fma->Addend());
          pc += EmitFma(pc, op, lhs, rhs, xhs, fma->NegateProduct());
          break;
        }
        default:
          ASSERT(false);
      }
      insn_num++;
    }
    program.insn_num = insn_num;
    return pc - program.code;
  }

  static bool NeedSkip(NDObject *op) { return (1ull << op->obj_id_) & (1ull << kLoadDummy | 1ull << kBroadcastTo); }

 private:
  void AssignSlots(const std::vector<NDObject *> &objects) {
    std::array<bool, kPointwiseRegs> regs{};
    auto use = [this, &regs](NDObject *obj) {
      obj = ResolveObj(obj);
      if (obj->xbuf_ == kPointwiseRegs) {
        for (uint32_t i = 0; i < kPointwiseRegs; ++i) {
          if (!regs[i]) {
            regs[i] = true;
            obj->xbuf_ = i;
            break;
          }
        }
      }
    };
    auto define = [&regs](NDObject *obj) {
      auto slot = static_cast<uint32_t>(obj->xbuf_);
      ASSERT(slot < kPointwiseRegs);
      regs[slot] = false;
    };
    for (auto op : objects) {
      op->xbuf_ = kPointwiseRegs;
    }
    for (auto it = objects.rbegin(); it != objects.rend(); ++it) {
      auto op = *it;
      if (op->flags_ & OBJ_FLAG_DEAD || NeedSkip(op)) continue;
      if (op->lhs_ == nullptr || op->obj_id_ == kBroadcastS) {
        define(op);
      } else if (op->rhs_ == nullptr) {
        if (op->obj_id_ != kStore) {
          define(op);
        }
        use(op->lhs_);
      } else {
        define(op);
        use(op->lhs_);
        use(op->rhs_);
        if (op->flags_ & OBJ_FLAG_XHS) {
          use(static_cast<FmaOp *>(op)->Addend());
        }
      }
    }
  }

  NDObject *ResolveObj(NDObject *op) {
    while (op->obj_id_ == kBroadcastTo) op = op->lhs_;
    return op;
  }

  uint32_t Resolve(NDObject *op) { return static_cast<uint32_t>(ResolveObj(op)->xbuf_); }

  uint32_t EmitAccess(uint64_t *pc, bool is_store, uint32_t slot, const AccessPlan &plan, NDAccess *access,
                      uint32_t lane_elems) {
    uint32_t id = is_store ? V_PW_STORE : V_PW_LOAD;
    if (!plan.Aligned(*access, lane_elems)) {
      id = is_store ? V_PW_STORE_UNALIGN : V_PW_LOAD_UNALIGN;
    }
    vPwAccess op{};
    op.slot = slot;
    op.acc_type = plan.type;
    if (plan.type == vPwAccess::kAccBroadcastX) {
      op.br0 = plan.ranges[0];
    } else if (plan.type == vPwAccess::kAccBroadcastY) {
      op.br0 = plan.ranges[0];
    } else if (plan.type == vPwAccess::kAccBroadcastM) {
      op.br0 = plan.ranges[0];
      op.br1 = plan.ranges[1];
    }
    op.gm = access->addr_.data;
    access->addr_.Update(pc + 1);
    return vPwAccess::Encode(pc, id, op);
  }

  uint32_t EmitBroadcastS(uint64_t *pc, NDObject *op, scode_t bits) {
    vPwBroadcastS insn;
    insn.out_slot = static_cast<uint32_t>(op->xbuf_);
    insn.value = bits;
    return vPwBroadcastS::Encode(pc, V_PW_BROADCASTS, insn);
  }

  uint32_t EmitUnary(uint64_t *pc, NDObject *op, uint32_t id, uint32_t in) {
    vPwUnary insn;
    insn.in_slot = in;
    insn.out_slot = static_cast<uint32_t>(op->xbuf_);
    return vPwUnary::Encode(pc, id, insn);
  }

  uint32_t EmitBinary(uint64_t *pc, NDObject *op, uint32_t id, uint32_t lhs, uint32_t rhs) {
    vPwBinary insn;
    insn.lhs_slot = lhs;
    insn.rhs_slot = rhs;
    insn.out_slot = static_cast<uint32_t>(op->xbuf_);
    return vPwBinary::Encode(pc, id, insn);
  }

  uint32_t EmitBinaryS(uint64_t *pc, NDObject *op, uint32_t id, uint32_t lhs, scode_t bits) {
    vPwBinaryS insn;
    insn.lhs_slot = lhs;
    insn.out_slot = static_cast<uint32_t>(op->xbuf_);
    insn.value = bits;
    return vPwBinaryS::Encode(pc, id, insn);
  }

  uint32_t EmitFma(uint64_t *pc, NDObject *op, uint32_t lhs, uint32_t rhs, uint32_t xhs, bool negate) {
    vPwTernary insn;
    insn.lhs_slot = lhs;
    insn.rhs_slot = rhs;
    insn.xhs_slot = xhs;
    insn.out_slot = static_cast<uint32_t>(op->xbuf_);
    insn.negate_product = negate;
    return vPwTernary::Encode(pc, V_PW_FMA, insn);
  }

  uint32_t EmitAxpy(uint64_t *pc, NDObject *op, uint32_t lhs, uint32_t rhs, scode_t bits, bool scalar_factor,
                    bool negate) {
    vPwAxpy insn{};
    insn.lhs_slot = lhs;
    insn.rhs_slot = rhs;
    insn.out_slot = static_cast<uint32_t>(op->xbuf_);
    insn.scalar = bits;
    insn.scalar_factor = scalar_factor;
    insn.negate_product = negate;
    return vPwAxpy::Encode(pc, V_PW_AXPY, insn);
  }
};
}  // namespace gpu

bool VectorKernel::TryEmitGpuProgram(int64_t live_peak) {
  using namespace gpu;
  if (BuildTransposed(*this)) {
    tile_num_ = code_.block_dim_;
    return true;
  }

  constexpr uint32_t kSettingOff = 0;
  constexpr uint32_t kSettingOn = 1;
  constexpr uint32_t kSettingAuto = 2;
  static const uint32_t setting = [] {
    const char *env = std::getenv("DVM_GPU_POINTWISE");
    return env == nullptr ? 1 : std::stoull(env);
  }();
  static_assert(kObjectBulk < 64);
  constexpr uint64_t kPointwiseOpMask = 1ull << kLoad | 1ull << kStore | 1ull << kLoadDummy | 1ull << kBroadcastTo |
                                        1ull << kBroadcastS | 1ull << kUnary | 1ull << kBinary | 1ull << kBinaryS |
                                        1ull << kFma | 1ull << kPower;
  if (setting == kSettingOff || live_peak > kPointwiseRegs || max_type_ != min_type_) {
    return false;
  }
  const DataType dtype = dom_->type_id_;
  uint8_t pw_dtype;
  if (dtype == kFloat32) {
    pw_dtype = vPwProgram::DTYPE_FP32;
  } else if (dtype == kFloat16) {
    pw_dtype = vPwProgram::DTYPE_FP16;
  } else if (dtype == kBFloat16) {
    pw_dtype = vPwProgram::DTYPE_BF16;
  } else {
    return false;
  }
  size_t skip_num = 0;
  for (auto op : objects_) {
    if ((op->flags_ & OBJ_FLAG_DEAD) || PointwiseBuilder::NeedSkip(op)) {
      skip_num++;
      continue;
    }
    if (op->type_id_ != dtype || ((kPointwiseOpMask >> op->obj_id_) & 1ull) == 0) return false;
    switch (op->obj_id_) {
      case kUnary:
        if (!(kPwUnaryMask[pw_dtype] & (1ull << static_cast<UnaryOp *>(op)->GetOpType()))) return false;
        break;
      case kBinary:
        if (!(kPwBinaryMask[pw_dtype] & (1ull << static_cast<BinaryOp *>(op)->GetOpType()))) return false;
        break;
      case kBinaryS: {
        auto *b = static_cast<BinaryScalarOp *>(op);
        if (b->IsScalarRef() || !(kPwBinarySMask[pw_dtype] & (1ull << b->GetOpType()))) return false;
        break;
      }
      case kFma:
      case kPower:
        if (dtype != kFloat32) return false;
        break;
      default:
        break;
    }
  }
  if (objects_.size() - skip_num > kPointwiseMaxInsns) {
    return false;
  }
  const auto &dom_nd = dom_->nd_.dims();
  const auto elements = dom_nd.prod();
  ASSERT(elements <= UINT32_MAX);
  const uint32_t elems_per_lane = dtype == kFloat32 ? 1u : 2u;
  uint32_t max_lane;
  if (dtype == kFloat32) {
    max_lane = elements % 8 == 0 ? 8 : kPointwiseDefaultLanes;
  } else {
    max_lane = elements % 16 == 0 ? 8 : kPointwiseDefaultLanes;
  }
  uint32_t mem_ops = 0;
  for (auto op : static_ops_) {
    if ((op->flags_ & OBJ_FLAG_DEAD) || PointwiseBuilder::NeedSkip(op)) continue;
    auto acc = static_cast<NDAccess *>(op);
    if ((acc->flags_ & OBJ_FLAG_LOAD_BIND) || acc->stride_ || acc->offset_bytes_) {
      return false;
    }
    mem_ops++;
    gpu::AccessPlan plan;
    if (!GetIndex(acc->nd_.dims(), dom_nd, plan)) {
      return false;
    }
    while (max_lane > kPointwiseDefaultLanes && !plan.Aligned(*acc, max_lane * elems_per_lane)) {
      max_lane /= 2;
    }
  }
  uint32_t lanes, threads;
  if (setting == kSettingOn) {
    lanes = gpu::kPointwiseDefaultLanes;
    threads = gpu::kPointwiseDefaultThreads;
  } else if (setting == kSettingAuto) {
    uint32_t ops_num = static_cast<uint32_t>(objects_.size());
    uint32_t thread_lanes =
      gpu::SelectPwThreadLanes(elements, ops_num, mem_ops, max_lane, elems_per_lane);
    lanes = thread_lanes & 0xffull;
    threads = thread_lanes >> 16;
  } else {
    lanes = std::min(setting & 0xffu, max_lane);
    threads = setting >> 8;
  }
  code_.Alloc(sizeof(gpu::vPwProgram));
  code_.target_ = Code::kTargetVec;
  auto &program = code_.GetPointwise();
  program.dtype = pw_dtype;
  program.lanes = lanes;
  uint32_t used_words = gpu::PointwiseBuilder().Build(objects_, dom_, program, lanes * elems_per_lane);
  code_.data_size_ = gpu::vPwProgram::HEAD_SIZE + used_words * sizeof(uint64_t);
  code_.vm_type_ = Code::kVmPointwise;
  code_.threads_ = threads;
  code_.shared_bytes_ = 0;
  code_.block_dim_ = CeilDiv<uint32_t>(program.elements, threads * lanes * elems_per_lane);
  tile_num_ = code_.block_dim_;
  return true;
}

class CodeGenHelper {
 public:
  static_assert(kObjectBulk < 64);
  // Barrier elision requires the same thread to own each element on both sides.
  // Casts cross scalar/packed mappings and BroadcastS writes one element per thread.
  static constexpr uint64_t kThreadWiseMask = 1ull << kUnary | 1ull << kBinary | 1ull << kBinaryS |
                                              1ull << kCompare | 1ull << kCompareS | 1ull << kSelect | 1ull << kPower;
  static constexpr uint64_t kSyncMask = -1;

  CodeGenHelper(VectorKernel &kernel, uint32_t xbuf_size, uint32_t pool_size)
      : xbuf_size_(xbuf_size), free_xbuf_(pool_size), kernel_(kernel) {}

  uint8_t *Generate(uint8_t *code_begin, uint64_t code_reserve) {
    ASSERT((xbuf_size_ & 31u) == 0);
    uint64_t *code_ptr = reinterpret_cast<uint64_t *>(code_begin);
    static_xbuf_ = gpu::kGpuXbufReserved;
    uint64_t lead_align = kernel_.LeadAlign();
    ASSERT(kernel_.comm_op_ == nullptr);
    for (auto op : kernel_.objects_) {
      auto flags = op->flags_;
      if (flags & OBJ_FLAG_DEAD) {
        continue;
      }
      sync_mask_ = (kThreadWiseMask >> op->obj_id_) & 1 ? kThreadWiseMask : 0;
      if (!op->IsStore()) {
        op->xbuf_ = AllocOutXBuf(op);
        if (flags & (OBJ_FLAG_WORKSPACE | OBJ_FLAG_XHS)) {
          auto flex = static_cast<FlexOp *>(op);
          if (flex->ws_num_ > 0) {
            ASSERT(flex->ws_num_ <= 2);
            flex->wss_[0] = AllocXBuf(flex);
            if (flex->ws_num_ > 1) {
              flex->wss_[1] = AllocXBuf(flex);
              FreeXBuf(flex->wss_[1], flex, flex);
            }
            FreeXBuf(flex->wss_[0], flex, flex);
          }
          if (auto xhs = flex->xhs_; xhs && xhs->free_mask) {
            for (int i = 0; i < xhs->in_num; ++i) {
              if (xhs->free_mask & (1u << i)) {
                auto def = xhs->data[i];
                FreeXBuf(def->xbuf_, def, flex);
              }
            }
          }
        }
      }
      if (flags & OBJ_FLAG_FREE_LHS) {
        FreeXBuf(op->lhs_->xbuf_, op->lhs_, op);
      }
      if (flags & OBJ_FLAG_FREE_RHS) {
        FreeXBuf(op->rhs_->xbuf_, op->rhs_, op);
      }
      op->tail_insn_ = op->insn_ = code_ptr;
      if (auto ndd = op->Ndd()) {
        ndd->UpdateStride(lead_align);
      }
      code_ptr += op->Emit(kernel_);
      SyncThread(op);
    }
    *code_ptr++ = 0;
    kernel_.code_.threads_ = g_system.default_threads_;
    kernel_.code_.shared_bytes_ = RoundUp<uint32_t>(static_xbuf_, 256);
    return reinterpret_cast<uint8_t *>(code_ptr);
  }

 private:
  bool NeedSync(NDObject *op) { return op->index_ >= last_sync_index_ && !((sync_mask_ >> op->obj_id_) & 1); }
  void SyncThread(NDObject *op) {
    bool sync = sync_mask_ == kSyncMask;
    if (!sync) {
      if (auto lhs = op->lhs_; lhs && !(sync = NeedSync(lhs))) {
        if (auto rhs = op->rhs_; rhs && !(sync = NeedSync(rhs))) {
          if (op->flags_ & OBJ_FLAG_XHS) {
            auto xhs = static_cast<FlexOp *>(op)->xhs_;
            for (int i = 0; i < xhs->in_num; ++i) {
              if (sync = NeedSync(xhs->data[i]); sync) {
                break;
              }
            }
          }
        }
      }
    }
    if (sync) {
      *(op->insn_) |= 0x1ul << V_HEAD_BAR_FLAG_OFFSET;
      last_sync_index_ = op->index_;
    }
  }
  static constexpr uint64_t kItemSizeMask = 0xfull;
  uint64_t AllocXBuf(NDObject *op) {
    if (!free_xbuf_.Empty()) {
      auto &node = free_xbuf_.Pop();
      if (sync_mask_ != kSyncMask &&
          (NeedSync(node.second) || ITEM_SIZE[op->type_id_] != (node.first & kItemSizeMask))) {
        sync_mask_ = kSyncMask;
      }
      return node.first & ~kItemSizeMask;
    }
    ASSERT(static_xbuf_ + xbuf_size_ <= kernel_.local_mem_size_);
    uint64_t xbuf = static_xbuf_;
    static_xbuf_ += xbuf_size_;
    return xbuf;
  }
  uint64_t AllocOutXBuf(NDObject *op) {
    if (op->CheckFlag(OBJ_FLAG_STC_ALLOC)) {
      ASSERT(static_xbuf_ + xbuf_size_ <= kernel_.local_mem_size_);
      uint64_t xbuf = static_xbuf_;
      static_xbuf_ += xbuf_size_;
      return xbuf;
    }
    return AllocXBuf(op);
  }
  void FreeXBuf(uint64_t xbuf, NDObject *def, NDObject *user) {
    ASSERT((xbuf & kItemSizeMask) == 0);
    free_xbuf_.Push(xbuf | ITEM_SIZE[def->type_id_], user);
  }

  uint64_t static_xbuf_;
  uint32_t xbuf_size_;
  int last_sync_index_{0};
  uint64_t sync_mask_;
  XbufPool free_xbuf_;
  VectorKernel &kernel_;
};
#else
class CodeGenHelper {
 public:
  struct EventManager {
    enum { MAX_EVENT_NUM = 8 };
    int hold_idx[MAX_EVENT_NUM]{0};
    int hold_event{-1};
    int sync_idx{-1};
  };

  CodeGenHelper(VectorKernel &kernel, uint32_t xbuf_size, uint32_t pool_size)
      : xbuf_size_(xbuf_size), free_xbuf_(pool_size), kernel_(kernel) {}
  uint8_t *Generate(uint8_t *code_begin, uint64_t code_reserve) {
    forward_event_num_ = g_system.EventNum() - kernel_.tile_info_.event_reserve;
    uint64_t *code_ptr = reinterpret_cast<uint64_t *>(code_begin);
    static_xbuf_ = code_reserve;
    dyn_xbuf_ = kernel_.local_mem_size_;
    static_remain_ = kernel_.static_ops_.size();
    if (auto comm = kernel_.comm_op_) {
      for (size_t i = 0; i < kernel_.load_num_; ++i) {
        if (auto op = kernel_.static_ops_[i]; op->obj_id_ == kMultiLoad) {
          op->xbuf_ = static_xbuf_;
          static_xbuf_ += xbuf_size_ + xbuf_size_;
          static_remain_--;
          static_cast<NDMultiLoad *>(op)->xbuf_size_ = xbuf_size_;
        }
      }
      for (int i = 0; i < comm->XbufReserve(); ++i) {
        comm->xbufs_.push_back(static_xbuf_);
        static_xbuf_ += xbuf_size_;
      }
      comm->SetXbufSize(xbuf_size_);
    }
    uint64_t lead_align = kernel_.LeadAlign();
    for (auto op : kernel_.objects_) {
      if (op->flags_ & OBJ_FLAG_DEAD) {
        continue;
      }
      if (auto ndd = op->Ndd()) {
        ndd->UpdateStride(lead_align);
      }
      op->tail_insn_ = op->insn_ = code_ptr;
      switch (op->CgTmpl()) {
        case kGenSimd0: {
          auto anti_dep = AllocOutXBuf(op);
          code_ptr += op->Emit(kernel_);
          if (anti_dep) {
            SimdBarrier(anti_dep, op);
          }
          break;
        }
        case kGenSimd1: {
          auto anti_dep = AllocOutXBuf(op);
          if (op->flags_ & OBJ_FLAG_FREE_LHS) {
            free_xbuf_.Push(op->lhs_->xbuf_, op);
          }
          code_ptr += op->Emit(kernel_);
          if (anti_dep) {
            SimdBarrier(anti_dep, op);
          }
          SimdSync(op->lhs_, op);
          break;
        }
        case kGenSimd2: {
          auto anti_dep = AllocOutXBuf(op);
          if (op->flags_ & OBJ_FLAG_FREE_LHS) {
            free_xbuf_.Push(op->lhs_->xbuf_, op);
          }
          if (op->flags_ & OBJ_FLAG_FREE_RHS) {
            free_xbuf_.Push(op->rhs_->xbuf_, op);
          }
          code_ptr += op->Emit(kernel_);
          if (anti_dep) {
            SimdBarrier(anti_dep, op);
          }
          if (op->rhs_->index_ > op->lhs_->index_) {
            SimdSync(op->rhs_, op);
            SimdSync(op->lhs_, op);
          } else {
            SimdSync(op->lhs_, op);
            SimdSync(op->rhs_, op);
          }
          break;
        }
        case kGenFlex: {
          code_ptr += GenFlexOpCommon(static_cast<FlexOp *>(op));
          if (op->rhs_ == nullptr) {
            ASSERT(op->lhs_);
            SimdSync(op->lhs_, op);
          } else if (op->rhs_->index_ > op->lhs_->index_) {
            SimdSync(op->rhs_, op);
            SimdSync(op->lhs_, op);
          } else {
            SimdSync(op->lhs_, op);
            SimdSync(op->rhs_, op);
          }
          break;
        };
        case kGenSimd3: {
          auto flex = static_cast<FlexOp *>(op);
          code_ptr += GenFlexOpCommon(flex);
          if (flex->xhs_->free_mask & 1u) {
            free_xbuf_.Push(flex->xhs_->data[0]->xbuf_, op);
          }
          NDObject *inputs[3] = {flex->lhs_, flex->rhs_, flex->xhs_->data[0]};
          if (inputs[0]->index_ < inputs[1]->index_) {
            std::swap(inputs[0], inputs[1]);
          }
          if (inputs[0]->index_ < inputs[2]->index_) {
            std::swap(inputs[0], inputs[2]);
          }
          if (inputs[1]->index_ < inputs[2]->index_) {
            std::swap(inputs[1], inputs[2]);
          }
          for (size_t i = 0; i < 3; i++) {
            SimdSync(inputs[i], op);
          }
          break;
        };
        case kGenLoad: {
          AllocStaticXBuf(op);
          code_ptr += op->Emit(kernel_);
#ifdef DEBUG
          auto head = *(op->tail_insn_);
          ASSERT((head & 1ul << V_HEAD_SIMD_FLAG_OFFSET) == 0);
          *code_ptr++ = op->Size();
          auto new_head_size = ((head >> V_M_HEAD_SIZE_OFFSET) & V_M_HEAD_SIZE_MASK) + 1;
          vClrBitRange(head, V_M_HEAD_SIZE_OFFSET, 4);
          *(op->tail_insn_) = head | new_head_size << V_M_HEAD_SIZE_OFFSET;
#endif
          break;
        }
        case kGenStore: {
          code_ptr += op->Emit(kernel_);
          StoreSync(op->lhs_, op);
#ifdef DEBUG
          auto head = *(op->tail_insn_);
          ASSERT((head & 1ul << V_HEAD_SIMD_FLAG_OFFSET) == 0);
          *code_ptr++ = op->Size();
          auto new_head_size = ((head >> V_M_HEAD_SIZE_OFFSET) & V_M_HEAD_SIZE_MASK) + 1;
          vClrBitRange(head, V_M_HEAD_SIZE_OFFSET, 4);
          *(op->tail_insn_) = head | new_head_size << V_M_HEAD_SIZE_OFFSET;
#endif
          break;
        }
        case kGenComm: {
          if (op->obj_id_ == kMultiLoad) {
            code_ptr += op->Emit(kernel_);
          } else {
            AllocOutXBuf(op);
            if (op->flags_ & OBJ_FLAG_FREE_LHS) {
              free_xbuf_.Push(op->lhs_->xbuf_, op);
            }
            auto code_size = op->Emit(kernel_);
            code_ptr += code_size;
            SimdSync(op->lhs_, op);
          }
          break;
        }
        case kGenCustom: {
          code_ptr += CustomOpGen(static_cast<CustomOp *>(op));
          break;
        }
        case kGenExtOut: {
          if (op->flags_ & OBJ_FLAG_FREE_LHS) {
            free_xbuf_.Push(op->lhs_->xbuf_, op);
          }
          if (op->CheckFlag(OBJ_FLAG_STC_ALLOC)) {
            code_ptr += op->Emit(kernel_);
          }
          break;
        }
        default:
          ASSERT(0);
          break;
      }  // end switch
    }    // end for op
    *code_ptr++ = 0;
    BackwardSync();
    return reinterpret_cast<uint8_t *>(code_ptr);
  }

 private:
  void BackwardSync() {
    auto &objects = kernel_.objects_;
    uint64_t max_event = g_system.EventNum() - kernel_.tile_info_.event_reserve - 1;
    uint64_t cur_event = 0;
    int sync_idx = 0;
    for (size_t i = 0; i < kernel_.load_num_; ++i) {
      auto load = kernel_.static_ops_[i];
      if (load->flags_ & OBJ_FLAG_DEAD) {
        continue;
      }
      auto simd = objects[load->last_ref_];
      if (simd->index_ > sync_idx) {
        uint64_t event;
        if (cur_event <= max_event) {
          event = cur_event++;
          *(load->insn_) |= 1ul << V_M_HEAD_WAIT_FLAG_OFFSET | event << V_M_HEAD_WAIT_EVENT_OFFSET;
        } else {
          event = max_event;
          auto from_sync = objects[sync_idx]->tail_insn_;
          *from_sync &= ~(0x1ul << V_HEAD_BACK_SET_OFFSET);
        }
        *(simd->tail_insn_) |= 1ul << V_HEAD_BACK_SET_OFFSET | event << V_HEAD_B_SET_EVENT_OFFSET;
        sync_idx = simd->index_;
      }
    }
    cur_event = 0;
    sync_idx = objects.size();
    for (size_t i = kernel_.static_ops_.size(); i > kernel_.load_num_; --i) {
      auto store = kernel_.static_ops_[i - 1];
      auto simd = objects[store->first_def_];
      if (simd->index_ < sync_idx) {
        uint64_t event;
        if (cur_event <= max_event) {
          event = cur_event++;
          *(store->tail_insn_) |= 1ul << V_M_HEAD_SET_FLAG_OFFSET | event << V_M_HEAD_SET_EVENT_OFFSET;
        } else {
          event = max_event;
          auto to_sync = objects[sync_idx]->insn_;
          *to_sync &= ~(0x1ul << V_HEAD_BACK_WAIT_OFFSET);
        }
        *(simd->insn_) |= 1ul << V_HEAD_BACK_WAIT_OFFSET | event << V_HEAD_B_WAIT_EVENT_OFFSET;
        sync_idx = simd->index_;
      }
    }
  }

  int GenFlexOpCommonImpl(FlexOp *op, NDObject *anti) {
    int anti_num = 0;
    NDObject *anti_ops[FlexOp::kWsMax + 1];
    if (anti) anti_ops[anti_num++] = anti;
    ASSERT(op->ws_num_ <= 2);
    if (op->ws_num_ > 0) {
      if (op->flags_ & OBJ_FLAG_FLEX_REUSE_WS) {
        auto reuse = op->wss_[0] == 0 ? op->lhs_ : op->rhs_;
        op->wss_[0] = reuse->xbuf_;
        if (op->reuse_dep_) {
          anti_ops[anti_num++] = kernel_.objects_[op->reuse_dep_];
        }
      } else {
        auto anti = AllocDynXBuf(op->wss_[0]);
        if (anti) anti_ops[anti_num++] = anti;
      }
      if (op->ws_num_ > 1) {
        auto anti = AllocDynXBuf(op->wss_[1]);
        if (anti) anti_ops[anti_num++] = anti;
        free_xbuf_.Push(op->wss_[1], op);
      }
      free_xbuf_.Push(op->wss_[0], op);
    }
    if (op->flags_ & OBJ_FLAG_FREE_LHS) {
      free_xbuf_.Push(op->lhs_->xbuf_, op);
    }
    if (op->flags_ & OBJ_FLAG_FREE_RHS) {
      free_xbuf_.Push(op->rhs_->xbuf_, op);
    }
    int size = op->Emit(kernel_);
    for (int i = 0; i < anti_num; ++i) {
      SimdBarrier(anti_ops[i], op);
    }
    return size;
  }

  int GenFlexOpCommon(FlexOp *op) {
    return GenFlexOpCommonImpl(op, AllocOutXBuf(op));
  }

  int CustomOpGen(CustomOp *op) {
    uint32_t dead_mask = 0;
    NDObject *last_anti = nullptr;
    if (auto xout = op->xout_; xout != nullptr) {
      for (int i = 0; i < xout->out_num; ++i) {
        auto anti = AllocCustomBuf(op, i + 1);
        if (anti && (!last_anti || anti->index_ > last_anti->index_)) {
          last_anti = anti;
        }
        if (xout->data[i]->CheckFlag(OBJ_FLAG_DEAD)) {
          dead_mask |= 1u << i;
        }
      }
    }
    int size = GenFlexOpCommonImpl(op, AllocCustomBuf(op, 0));
    if (last_anti) {
      SimdBarrier(last_anti, op);
    }
    if (dead_mask) {
      while (dead_mask) {
        auto idx = 31 - __builtin_clz(dead_mask);
        dead_mask &= ~(1ul << idx);
        free_xbuf_.Push(op->xout_->data[idx]->xbuf_, op);
      }
    }
    if (op->rhs_ == nullptr) {
      ASSERT(op->lhs_);
      SimdSync(op->lhs_, op);
    } else if (op->xhs_ == nullptr) {
      if (op->rhs_->index_ > op->lhs_->index_) {
        SimdSync(op->rhs_, op);
        SimdSync(op->lhs_, op);
      } else {
        SimdSync(op->lhs_, op);
        SimdSync(op->rhs_, op);
      }
    } else {
      auto *xhs = op->xhs_;
      const int n = xhs->in_num;
      for (int i = 0; i < n; ++i) {
        if (xhs->free_mask & (1u << i)) {
          free_xbuf_.Push(xhs->data[i]->xbuf_, op);
        }
      }
      NDObject *last_load_input = nullptr;
      NDObject *last_vec_input = nullptr;
      auto record_last_input = [&](NDObject *input) {
        if (input->IsSimd()) {
          if (last_vec_input == nullptr || last_vec_input->index_ < input->index_) {
            last_vec_input = input;
          }
        } else if (last_load_input == nullptr || last_load_input->index_ < input->index_) {
          last_load_input = input;
        }
      };
      record_last_input(op->lhs_);
      record_last_input(op->rhs_);
      for (int i = 0; i < n; ++i) {
        record_last_input(xhs->data[i]);
      }
      if (last_vec_input != nullptr) {
        SimdBarrier(last_vec_input, op);
      }
      if (last_load_input != nullptr) {
        SimdSync(last_load_input, op);
      }
    }
    return size;
  }

  NDObject *AllocDynXBuf(uint64_t &xbuf) {
    if (!free_xbuf_.Empty()) {
      if (free_xbuf_.Front().second->index_ < vector_vector_sync) {
        // roughly reuse for simplify: ignore inputs barrier to be inserted
        xbuf = free_xbuf_.Pop().first;
        return nullptr;
      }
      if (static_xbuf_ + (static_remain_ + 1) * xbuf_size_ > dyn_xbuf_) {
        auto &op = free_xbuf_.Pop();
        xbuf = op.first;
        return op.second;
      }
    }
    ASSERT(static_xbuf_ + xbuf_size_ <= dyn_xbuf_);
    dyn_xbuf_ -= xbuf_size_;
    xbuf = dyn_xbuf_;
    return nullptr;
  }

  void AllocStaticXBuf(NDObject *op) {
    op->xbuf_ = static_xbuf_;
    static_xbuf_ += op->NeedFullXbuf() ? kernel_.tile_size_ * ITEM_SIZE[op->type_id_]
                                       : op->nd_.stride_back() * ITEM_SIZE[op->type_id_];
    static_remain_--;
    ASSERT(static_xbuf_ <= dyn_xbuf_);
  }

  NDObject *AllocOutXBuf(NDObject *obj) {
    if (obj->flags_ & OBJ_FLAG_STC_ALLOC) {
      AllocStaticXBuf(obj);
      return nullptr;
    }
    if (obj->flags_ & OBJ_FLAG_REUSE_LHS) {
      obj->xbuf_ = obj->lhs_->xbuf_;
      return obj->reuse_dep_ ? kernel_.objects_[obj->reuse_dep_] : nullptr;
    }
    if (obj->flags_ & OBJ_FLAG_REUSE_RHS) {
      obj->xbuf_ = obj->rhs_->xbuf_;
      return obj->reuse_dep_ ? kernel_.objects_[obj->reuse_dep_] : nullptr;
    }
    return AllocDynXBuf(obj->xbuf_);
  }

  NDObject *AllocCustomBuf(CustomOp *op, size_t output_index) {
    auto out = op->Output(output_index);
    auto input = op->ReuseInput(output_index);
    if (!input || out->CheckFlag(OBJ_FLAG_STC_ALLOC)) {
      return AllocOutXBuf(out);
    }
    out->xbuf_ = input->xbuf_;
    return out->reuse_dep_ ? kernel_.objects_[out->reuse_dep_] : nullptr;
  }

  inline void SimdBarrier(NDObject *from, NDObject *to) {
    if (from->index_ >= vector_vector_sync) {
      *(to->insn_) |= 0x1ul << V_HEAD_BAR_FLAG_OFFSET;
      vector_vector_sync = to->index_;
    }
  }

  void SimdSync(NDObject *from, NDObject *to) {
    if (from->IsSimd()) {
      SimdBarrier(from, to);
      return;
    }
    int from_pipe_idx = from->index_;
    if (from_pipe_idx <= lv_event_.sync_idx) return;
    auto from_insn = from->tail_insn_;
    auto to_insn = to->insn_;
    uint64_t event;
    if (AllocForwardEvent(lv_event_, from_pipe_idx, to->index_, event)) {
      *to_insn |= 0x1ul << V_HEAD_WAIT_FLAG_OFFSET | event << V_HEAD_WAIT_EVENT_OFFSET;
    } else {
      auto from_sync = kernel_.objects_[lv_event_.sync_idx]->tail_insn_;
      *from_sync &= ~(0x1ul << V_M_HEAD_SET_FLAG_OFFSET);
    }
    *from_insn |= 0x1ul << V_M_HEAD_SET_FLAG_OFFSET | event << V_M_HEAD_SET_EVENT_OFFSET;
    lv_event_.sync_idx = from_pipe_idx;
  }

  inline void StoreSync(NDObject *from, NDObject *to) {
    int from_pipe_idx = from->index_;
    if (from_pipe_idx <= vs_event_.sync_idx) return;
    auto from_insn = from->tail_insn_;
    auto to_insn = to->insn_;
    uint64_t event;
    if (AllocForwardEvent(vs_event_, from_pipe_idx, to->index_, event)) {
      *to_insn |= 0x1ul << V_M_HEAD_WAIT_FLAG_OFFSET | event << V_M_HEAD_WAIT_EVENT_OFFSET;
    } else {
      auto from_sync = kernel_.objects_[vs_event_.sync_idx]->tail_insn_;
      *from_sync &= ~(0x1ul << V_HEAD_SET_FLAG_OFFSET);
    }
    *from_insn |= 0x1ul << V_HEAD_SET_FLAG_OFFSET | event << V_HEAD_SET_EVENT_OFFSET;
    vs_event_.sync_idx = from_pipe_idx;
  }

  inline bool AllocForwardEvent(EventManager &m, int from_idx, int to_idx, uint64_t &event) {
    int total = forward_event_num_;
    for (int i = 1; i <= total; ++i) {
      if (int next = (m.hold_event + i) % total; from_idx >= m.hold_idx[next]) {
        event = static_cast<uint64_t>(next);
        m.hold_idx[next] = to_idx;
        m.hold_event = next;
        return true;
      }
    }
    event = static_cast<uint64_t>(m.hold_event);
    return false;
  }

  uint64_t static_xbuf_;
  uint64_t dyn_xbuf_;
  uint64_t static_remain_;
  uint32_t xbuf_size_;
  XbufPool free_xbuf_;

  int vector_vector_sync = 0;
  int forward_event_num_;
  EventManager lv_event_;
  EventManager vs_event_;

  VectorKernel &kernel_;
};
#endif // DVM_ARCH_GPU

void VectorKernel::BuildDomain() {
  if (g_system.vf_fusion_ && g_system.Arch() == kAiCore_C310) {
    pass::FoldVfBroadcastInputs(objects_);
  }
  uint32_t one_bits = 0;
  auto select_dom = [this, &one_bits](NDObject *cand) -> bool {
    auto &dom_nd = dom_->nd_;
    auto &cand_nd = cand->nd_;
    if (cand_nd.size() != dom_nd.size()) {
      return cand_nd.size() > dom_nd.size();
    }
    uint32_t bits = one_bits;
    while (bits) {
      size_t idx = 31 - __builtin_clz(bits);
      uint32_t unmask = 1u << idx;
      bits &= ~unmask;
      if (cand_nd[idx] == 1) continue;
      for (size_t n_idx = 0; n_idx < idx; ++n_idx) {
        if (cand_nd[n_idx] == 1) {
          if ((one_bits & (1u << n_idx)) == 0) {
            return false;
          }
        } else {
          unmask |= 1u << n_idx;
        }
      }
      one_bits &= ~unmask;
      return true;
    }
    return false;
  };
  dom_ = *objects_.rbegin();
  for (size_t i = 0; i < dom_->nd_.size(); ++i) {
    if (dom_->nd_[i] == 1) {
      one_bits |= 1u << i;
    }
  }
  for (auto it = objects_.rbegin(); it != objects_.rend(); ++it) {
    auto op = *it;
    if (op->MetaFlags() & (ObjectMeta::kLhsDom | ObjectMeta::kDom)) {
      auto cand = op->MetaFlags() & ObjectMeta::kLhsDom ? op->lhs_ : op;
      if (dom_ != cand && select_dom(cand)) {
        dom_ = cand;
      }
    }
  }
  auto nd_size = std::max(dom_->nd_.size(), 1ul);
  int op_index = 0;
  for (auto op : objects_) {
    // Make rank of all ops equal by broadcast to (..., 1, 1, .., 1)
    if (auto ndd = op->Ndd(); ndd != nullptr && ndd->dims.size() < nd_size) {
      ndd->dims.resize(nd_size, 1);
    }
    op->Clear(op_index++);
  }
  block_align_ = SIMD_BLOCK_SIZE / ITEM_SIZE[min_type_];
  visit_ = nullptr;
}

void VectorKernel::PrepareTiling() {
  tile_num_ = 1;
  auto &nd = dom_->nd_;
  tile_info_.Reset(shard_ ? shard_->base + 1 : nd.size());
  for (auto op : objects_) {
    op->TileCollect(tile_info_);
  }
  local_mem_size_ = g_system.LocalMemSize() - g_system.UbWorkspaceSize() - tile_info_.ext_ws;
  // Budget for possible SIMT fallback. Emit records the actual launch requirement.
  flags_ &= ~K_FLAG_SIMT;
  if (g_system.Arch() == AiCoreArch::kAiCore_C310 && (tile_info_.flags & ObjectMeta::kSimt)) {
    local_mem_size_ -= g_system.SimtWorkspace();
  }
  align_space_ = 1;
  for (int i = 0; i < tile_info_.lead_depth; ++i) {
    align_space_ *= nd[i];
  }
  tile_size_ = RoundUp<int64_t>(align_space_, block_align_);
  for (size_t i = tile_info_.lead_depth; i < nd.size(); ++i) {
    tile_size_ *= nd[i];
  }
}

class ShapeTilingHelper {
 public:
  static constexpr int64_t kMcMaxTileNum = 128;
  ShapeTilingHelper(int64_t size_limit, int64_t core_limit, int64_t tile_size, VectorKernel::TileRegion &range)
      : size_limit_(size_limit), core_limit_(core_limit), tile_size_(tile_size), range_(range) {}
  int64_t GetDivision(int64_t val, int64_t min) {
    int64_t div = min;
    int64_t factor = val / div;
    while (div <= factor) {
      if (div * factor == val) {
        return div;
      }
      div++;
      factor = val / div;
    }
    while (div <= val) {
      div = val / (val / div);
      if (val % div == 0) {
        return div;
      }
      div++;
    }
    ASSERT(0);
    return -1;
  }

  bool BodyTiling(int start, const PropRange &range) {
    auto cost_measure = [this](int64_t factor, int64_t tile_num) -> int64_t {
      return CeilDiv(tile_num, core_limit_) * (factor + 2);
    };
    // ceil(a/b) <= c --> b >= ceil(a/(c+1))+1
    // floor(a/b) = ceil((a-1)/b)  <= c-1 --> b >= ceil((a-1)/(c-1 + 1))+1
    // floor(a/b) <= c --> b >= floor(a/c)
    // floor(tile_size_/tile_num) <= tile_size_limit_ --> tile_num >= floor(tile_size_/tile_size_limit_)
    // (tile_size / space) * floor(space /tile_num) <= tile_size_limit_) --> tile_num >= floor(space/max_factor)
    // EQUAL TO:
    //  int64_t tile_num = (space + max_factor - 1) / max_factor;
    //  while (tile_num < space && ((space + tile_num - 1) / tile_num) > max_factor) {
    //    tile_num++;
    //  }
    int64_t space = range.space;
    int64_t init_tile_num = 1;
    if (tile_size_ > size_limit_) {
      int64_t min_tile_size = tile_size_ / space;
      int64_t max_factor = size_limit_ / min_tile_size;
      if (max_factor <= 1) {
        tile_size_ = min_tile_size;
        tile_num_ *= space;
        range_.Add(start, space, space, 1);
        return true;
      }
      init_tile_num = std::max(CeilDiv(space, max_factor), CeilDiv(size_limit_, tile_size_));
    } else if (range.affine == PropRange::NO_TILING) {
      return false;
    }
    int64_t num, tile;
    if (tile_num_ > 1) {  // avoid tile range pad
      num = GetDivision(space, init_tile_num);
      tile = space / num;
      if (num < space && range.affine < PropRange::REDUCE) {
        int64_t tile_num_base = tile_num_;
        int64_t cost = cost_measure(tile, num * tile_num_base);
        int64_t div_tile = num;
        while (div_tile < space) {
          div_tile = GetDivision(space, div_tile + 1);
          int64_t factor = space / div_tile;
          int64_t div_cost = cost_measure(factor, div_tile * tile_num_base);
          if (div_cost >= cost) break;
          cost = div_cost;
          num = div_tile;
          tile = factor;
        }
      }
      if (tile_size_ < size_limit_ && num > kMcMaxTileNum) {
        return false;
      }
    } else {
      int64_t factor = CeilDiv(space, init_tile_num);
      num = init_tile_num;
      tile = factor;
      int64_t best_cost = cost_measure(factor, init_tile_num);
      int64_t start_num = init_tile_num + 1;
      while (factor > 1) {
        int64_t align_tile = RoundUp(start_num, core_limit_);
        start_num = align_tile + core_limit_;
        int64_t align_factor = CeilDiv(space, align_tile);
        if (align_factor >= factor) continue;
        factor = align_factor;
        int64_t t_num = CeilDiv(space, factor);
        int64_t cost = cost_measure(factor, t_num);
        if (cost < best_cost) {
          best_cost = cost;
          num = t_num;
          tile = factor;
        }
        if (align_tile > core_limit_ * 4) break;
      }
    }
    if (num > 1) {
      tile_size_ = tile_size_ / space * tile;
      tile_num_ *= num;
      range_.Add(start, space, num, tile);
      if (tile == 1) {
        return true;
      }
    }
    return false;
  }

  bool LeadTiling(int64_t block_size, int64_t space, int affine) {
    auto cost_measure = [this](int64_t block_num, int64_t tile_num_inner) -> int64_t {
      int64_t core_tile = CeilDiv(tile_num_inner * tile_num_, core_limit_);
      return core_tile * (CeilDiv(block_num, 8L) + 2);
    };
    int64_t num, tile;
    if (tile_num_ > 1) {  // avoid tile range pad
      num = GetDivision(space, CeilDiv(tile_size_, size_limit_));
      tile = space / num;
      if (num < space && affine < PropRange::REDUCE) {
        int64_t best_cost = cost_measure(CeilDiv(tile, block_size), num);
        int64_t div_tile = num;
        while (div_tile < space) {
          div_tile = GetDivision(space, div_tile + 1);
          int64_t factor = space / div_tile;
          int64_t cost = cost_measure(CeilDiv(factor, block_size), div_tile);
          if (cost >= best_cost) break;
          best_cost = cost;
          num = div_tile;
          tile = factor;
        }
      }
      if (tile_size_ < size_limit_ && num > kMcMaxTileNum) {
        return false;
      }
    } else {
      constexpr int64_t min_factor = 512L;
      int64_t align_width = space > min_factor ? block_size : space;
      auto factor = RoundDown(std::min(space, size_limit_), align_width);
      auto tile_num = CeilDiv(space, factor);
      auto best_cost = cost_measure(factor / block_size, tile_num);
      num = tile_num;
      tile = factor;
      auto align_num = RoundUp(tile_num + 1, core_limit_);
      while (align_num < core_limit_ * 5) {
        auto factor_min = CeilDiv(space, align_num);
        if (auto align_factor = RoundUp(factor_min, align_width); align_factor < factor) {
          if (align_factor < min_factor) break;
          factor = align_factor;
          tile_num = CeilDiv(space, factor);
          auto cost = cost_measure(factor / block_size, tile_num);
          if (cost < best_cost) {
            best_cost = cost;
            num = tile_num;
            tile = factor;
          }
        }
        align_num = RoundUp(align_num + core_limit_, core_limit_);
      }
    }
    if (num > 1) {
      tile_size_ = RoundUp<int64_t>(tile, block_size);
      tile_num_ *= num;
      range_.Add(0, space, num, tile);
    }
    return false;
  }

  int64_t size_limit_;
  int64_t core_limit_;
  int64_t tile_size_;
  int64_t tile_num_{1};
  VectorKernel::TileRegion &range_;
};

void VectorKernel::ShapeTiling(int64_t size_limit, int64_t core_limit, TileUpdate &update) {
  TileRegion &range = tile_region_;
  range.Reset();
  int align_depth = tile_info_.lead_depth;
  PropRange fold;
  fold.base = DimSpace().size() - 1;
  ShapeTilingHelper helper(size_limit, core_limit, tile_size_, range);
  bool running = true;
  while (running) {
    if (fold.base + 1 > align_depth) {
      fold.affine = PropRange::ELEMWISE;
      if (shard_ && fold.base > shard_->base) {
        int partial_end = shard_->base + ShardParam::PARTIAL_SIZE;
        fold.depth = fold.base >= partial_end ? fold.base - partial_end + 2 : 1;
        fold.space = DimSpace()[fold.base + 1 - fold.depth];
      } else {
        fold.depth = fold.base + 1;
        for (auto op : objects_) {
          op->FoldProp(fold);
        }
        fold.space = dom_->nd_[fold.base];
        for (int i = 1; i < fold.depth; ++i) {
          fold.space *= dom_->nd_[fold.base - i];
        }
      }
      int start = fold.base + 1 - fold.depth;
      ASSERT(start > 0);
      if (start < align_depth) {  // fold crosses into lead region, clamp to lead boundary
        start = align_depth;
      }
      if (fold.space > 1) {
        running = helper.BodyTiling(start, fold);
      }
      fold.base = start - 1;
    } else {
      running = helper.LeadTiling(block_align_, align_space_, tile_info_.lead_affine);
    }
  }
  update.tile_size = helper.tile_size_;
  update.tile_num = helper.tile_num_;
  if (range.depth == 1) {
    int64_t full_space = range.last_num * range.last_tile;
    int64_t real_space = range.spaces[0];
    if (full_space != real_space) {
      range.tail_size = real_space + range.last_tile - full_space;
      range.tail_dim = range.starts[0];
    }
  }
}

void DumpRefHelper::Dump(NDObject *op) {
  int idx = idx_++;
  idx_map_[op] = idx;
  auto dump_var = [this](NDObject *obj) {
    if (obj == nullptr) {
      oss_ << "%?[]";
      return;
    }
    oss_ << "%" << idx_map_[obj];
    if (obj->shape_ref_) {
      oss_ << *obj->shape_ref_;
    }
    oss_ << "<" << DTYPE_NAMES[obj->type_id_] << ">";
  };
  dump_var(op);
  oss_ << " = ";
  op->Dump(true, oss_);
  oss_ << "(";
  if (op->lhs_) {
    dump_var(GetInput(op->lhs_));
    if (op->rhs_) {
      oss_ << ", ";
      dump_var(GetInput(op->rhs_));
      if (op->flags_ & OBJ_FLAG_XHS) {
        auto xhs = static_cast<FlexOp *>(op)->xhs_;
        for (int i = 0; i < xhs->in_num; ++i) {
          oss_ << ", ";
          dump_var(GetInput(xhs->data[i]));
        }
      } else if (op->IsCube()) {
        auto cube = static_cast<CubeOp *>(op);
        if (cube->bias_) {
          oss_ << ", ";
          dump_var(GetInput(cube->bias_));
        }
      }
    }
  }
  oss_ << ")";
}

NDObject *DumpRefHelper::GetInput(NDObject *input) {
  while (input && idx_map_.count(input) == 0) {
    input = input->lhs_;
  }
  return input;
}

void DumpRefHelper::DumpGraph(const std::string &indent, const std::string &name, const std::vector<NDObject *> &build_ops) {
  oss_ << indent << "rgraph." << name << "() {" << std::endl;
  std::string body_indent = indent + "  ";
  for (auto op : build_ops) {
    oss_ << body_indent;
    Dump(op);
    oss_ << std::endl;
  }
  oss_ << indent << "}";
}

void VKernel::Append(NDObject *obj) {}
uint64_t VKernel::CodeGen() { return 0; }

void VKernel::Inspect(Inspector &sp) {
  if (!g_system.IsInitialized() && code_.block_dim_) {
    sp.Warn("LaunchNone") << "DVM is not fully initialized.\n";
  }
}

std::string &VKernel::DisAssemble() {
  std::ostringstream oss;
  code_.DisAssemble(oss);
  dump_str_ = oss.str();
  return dump_str_;
}

void VectorKernel::ApplyTiling(const TileUpdate &update) {
  TileRegion &tr = tile_region_;
  TileParam tp;
  bool lead_fold = tile_info_.lead_depth > 1;
  if (tr.depth) {
    tp.end = DimSpace().size() - 1;
    if (tr.depth > 1) {
      tp.tile = 1;
      tp.tail = 0;
      for (int i = 0; i < tr.depth - 1; ++i) {
        tp.start = tr.starts[i];
        tp.num = tr.spaces[i];
        TileProp(tp);
        tp.end = tp.start - 1;
      }
    } else {
      tp.tail = tr.tail_size;
    }
    tp.start = tr.starts[tr.depth - 1];
    tp.num = tr.last_num;
    tp.tile = tr.last_tile;
    TileProp(tp);
    lead_fold = lead_fold && tp.start > 1;
  }
  if (lead_fold) {
    tp.start = 0;
    tp.end = tile_info_.lead_depth - 1;
    tp.num = 1;
    tp.tile = align_space_;
    tp.tail = 0;
    TileProp(tp);
  }
  tile_size_ = update.tile_size;
  tile_num_ = update.tile_num;
}

void VectorKernel::AlignSimd(int64_t tile_size_limit) {
  int64_t lead_dim = DimSpace()[0];
  int64_t block_sw = block_align_;
  int64_t block_lead = RoundUp(lead_dim, block_sw);
  int64_t tile_outer = tile_size_ / block_lead;
  int64_t lead_limit = tile_size_limit / tile_outer;
  int64_t simd_width = std::min(static_cast<int64_t>(ITEM_SIMD_WIDTH_MAX[max_type_]), block_lead);
  while (simd_width > block_sw && RoundUp(lead_dim, simd_width) > lead_limit) {
    simd_width -= block_sw;
  }
  lead_align_ = simd_width;
  tile_size_ = RoundUp(lead_dim, simd_width) * tile_outer;
}

uint8_t *VectorKernel::DoCodeGen(uint64_t core_limit, uint8_t *code_ptr, uint64_t code_reserve) {
  int64_t live_peak = Analyze();
  int64_t tile_size_limit = TileSizeLimit(live_peak);
  TileUpdate update;
  ShapeTiling(tile_size_limit, core_limit, update);
  ApplyTiling(update);
  // simd_width
  if (tile_info_.flags & ObjectMeta::kSimdDim) {
    AlignSimd(tile_size_limit);
  }
  // codegen
  code_.block_dim_ = core_limit;
  CodeGenHelper helper(*this, tile_size_ * ITEM_SIZE[max_type_], live_peak);
  auto code_end = helper.Generate(code_ptr, code_reserve);
  ASSERT(static_cast<uint64_t>(code_end - code_ptr) + SIMD_BLOCK_SIZE <= code_reserve);
  return code_end;
}

uint8_t *VectorKernel::DoTileGen(int64_t live_peak, uint8_t *code_ptr, uint64_t code_reserve) {
  CodeGenHelper helper(*this, tile_size_ * ITEM_SIZE[max_type_], live_peak);
  auto code_end = helper.Generate(code_ptr, code_reserve);
  ASSERT(static_cast<uint64_t>(code_end - code_ptr) + SIMD_BLOCK_SIZE <= code_reserve);
  return code_end;
}

void VectorKernel::Dump(std::ostringstream &oss, const std::string &indent, bool rgraph) {
  auto dump_op = [&oss](NDObject *op) {
    oss << "%" << op->index_ << op->nd_ << "<" << DTYPE_NAMES[op->type_id_] << ">";
  };
  oss << indent << "vgraph(tile_num=" << tile_num_ << ") {" << std::endl;
  std::string body_indent = indent + "  ";
  for (size_t i = 0; i < objects_.size(); ++i) {
    auto op = objects_[i];
    oss << body_indent;
    dump_op(op);
    oss << " = ";
    op->Dump(true, oss);
    oss << "(";
    if (op->lhs_) {
      dump_op(op->lhs_);
      if (op->rhs_) {
        oss << ", ";
        dump_op(op->rhs_);
        if (op->flags_ & OBJ_FLAG_XHS) {
          auto xhs = static_cast<FlexOp *>(op)->xhs_;
          for (int i = 0; i < xhs->in_num; ++i) {
            oss << ", ";
            dump_op(xhs->data[i]);
          }
        }
      }
    }
    oss << ") // nd_stride=" << op->nd_.data->strides;
    if (!op->IsSimd()) {
      auto acc = static_cast<NDAccess *>(op);
      if (acc->stride_) {
        oss << ", view_stride=" << *acc->stride_ << ", view_offset=" << acc->offset_bytes_;
      }
    }
    oss << "\n";
  }
  oss << indent << "}";
}

// lead_dim_ is used only in codegen phase. so we reuse it for liveness analyze
#define OP_GEN_S(op) \
  do {               \
    op->xbuf_ = 2;   \
  } while (0)
#define OP_GEN_D(op) \
  do {               \
    op->xbuf_ = 1;   \
  } while (0)
#define OP_KILL(op) \
  do {              \
    op->xbuf_ = 0;  \
  } while (0)
#define OP_LIVE(op) (op->xbuf_)
#define OP_LIVE_D(op) (op->xbuf_ == 1)
#define OP_LIVE_S(op) (op->xbuf_ == 2)

static inline bool RhsInplaceCheck(NDObject *obj) { return obj->MetaFlags() & ObjectMeta::kRhsReuse; }

static inline bool LhsInplaceCheck(NDObject *obj) {
  if (obj->obj_id_ == kCast) {
    return (obj->type_id_ <= obj->lhs_->type_id_);
  }
  return obj->MetaFlags() & ObjectMeta::kLhsReuse;
}

#ifdef DVM_ARCH_GPU
// Pre-tiling estimates the same peak without changing the codegen flags.
static int64_t AnalyzeGpu(const std::vector<NDObject *> &objects, int *max_type = nullptr) {
  const bool record = max_type == nullptr;
  int cur_live = 0, peak_live = 0, static_use = 0;
  auto last_use = [&](NDObject *in) {
    if (OP_LIVE(in)) return false;
    // A reduction may carry its accumulator across tiles. Keep only the
    // output live across the loop, its per-tile workspace stays reusable.
    if (in->obj_id_ == kReduce && in->CheckFlag(OBJ_FLAG_WORKSPACE)) {
      OP_GEN_S(in);
      if (record) in->flags_ |= OBJ_FLAG_STC_ALLOC;
      ++static_use;
      return false;
    }
    OP_GEN_D(in);
    ++cur_live;
    return true;
  };
  for (auto it = objects.rbegin(); it != objects.rend(); ++it) {
    auto op = *it;
    if (!OP_LIVE(op) && !op->IsStore()) {
      if (record) op->flags_ |= OBJ_FLAG_DEAD;
      continue;
    }
    if (max_type && op->type_id_ > *max_type) *max_type = op->type_id_;
    if (op->lhs_ && last_use(op->lhs_) && record) op->flags_ |= OBJ_FLAG_FREE_LHS;
    if (op->rhs_ && last_use(op->rhs_) && record) op->flags_ |= OBJ_FLAG_FREE_RHS;
    if (op->flags_ & OBJ_FLAG_XHS) {
      auto xhs = static_cast<FlexOp *>(op)->xhs_;
      if (record) xhs->free_mask = 0;
      for (int i = 0; i < xhs->in_num; ++i) {
        if (last_use(xhs->data[i]) && record) xhs->free_mask |= (1u << i);
      }
    }
    int ws = op->flags_ & OBJ_FLAG_WORKSPACE ? static_cast<FlexOp *>(op)->ws_num_ : 0;
    peak_live = std::max(peak_live, cur_live + ws);
    if (OP_LIVE_D(op)) --cur_live;
    OP_KILL(op);
  }
  return peak_live + static_use;
}
#else
static int CountCustomOutputs(CustomOp *custom) {
  int live_outputs = 0;
  for (size_t i = 1; i < custom->OutputCount(); ++i) {
    if (!custom->Output(i)->CheckFlag(OBJ_FLAG_STC_ALLOC)) {
      ++live_outputs;
    }
  }
  return live_outputs;
}

template <bool record>
static int AnalyzeCustomOutputs(CustomOp *custom, uint64_t *free_inputs) {
  int live_outputs = 0;
  auto reuse_table = custom->ReuseTable();
  auto select_reuse_input = [custom](uint64_t candidates) {
    std::pair<uint64_t, int> best{std::numeric_limits<uint64_t>::max(), -1};
    while (candidates) {
      const int index = __builtin_ctzll(candidates);
      best = std::min(best, {ITEM_SIZE[custom->Input(index)->type_id_], index});
      candidates &= candidates - 1;
    }
    return best.second;
  };
  for (size_t i = 0; i < custom->OutputCount(); ++i) {
    auto out = custom->Output(i);
    if (i > 0 && !out->CheckFlag(OBJ_FLAG_STC_ALLOC)) {
      ++live_outputs;
    }
    int input = -1;
    if (!out->CheckFlag(OBJ_FLAG_DEAD) && !out->CheckFlag(OBJ_FLAG_STC_ALLOC)) {
      input = select_reuse_input(reuse_table[i].input_mask & *free_inputs);
    }
    if (input >= 0) {
      *free_inputs &= ~(1ull << input);
      --live_outputs;
    }
    if constexpr (record) {
      custom->SetReuseSelected(i, input);
      if (input >= 0) {
        out->reuse_dep_ = 0;
        custom->Input(input)->reuse_dep_ = out->index_;
      }
    }
    if (i > 0) {
      OP_KILL(out);
    }
  }
  return live_outputs;
}

#endif

int64_t VectorKernel::Analyze() {
#ifdef DVM_ARCH_GPU
  return AnalyzeGpu(objects_);
#else
  constexpr int REUSE_REJECT = -1;
  constexpr int REUSE_READY = 0;
  constexpr int REUSE_SUCC = 1;

  auto LivenessEnd = [this](NDObject *op, NDObject *end) {
    // TODO: check if other comm op can also spare 1 xbuf(like AllReduce)
    if (end->IsSimd()) {
      if (!OP_LIVE(end)) {
        OP_GEN_D(end);
        return true;
      }
      if (end->reuse_dep_) {
        objects_[end->reuse_dep_]->reuse_dep_ = op->index_;
        end->reuse_dep_ = 0;
      }
    } else if (!OP_LIVE(end)) {
      ASSERT(end->IsLoad());
      OP_GEN_S(end);
      end->last_ref_ = op->index_;
    }
    return false;
  };
  for (size_t i = load_num_; i < static_ops_.size(); ++i) {
    auto store = static_ops_[i];
    store->first_def_ = store->lhs_->index_;
    store->lhs_->flags_ |= OBJ_FLAG_STC_ALLOC;
    OP_GEN_S(store->lhs_);
  }
  int cur_live = 0;
  int live_peak = 0;
  for (auto it = objects_.rbegin(); it != objects_.rend(); ++it) {
    auto op = *it;
    if (op->IsSimd()) {
      if (!OP_LIVE(op)) {
        op->flags_ |= OBJ_FLAG_DEAD;
        continue;
      }
      int reuse_flag = OP_LIVE_D(op) ? REUSE_READY : REUSE_REJECT;
      if (!(op->flags_ & (OBJ_FLAG_WORKSPACE | OBJ_FLAG_XHS | OBJ_FLAG_XOUT | OBJ_FLAG_X_REUSE))) {
        if (auto kill = op->lhs_; kill && LivenessEnd(op, kill)) {
          if (reuse_flag == REUSE_READY && LhsInplaceCheck(op)) {
            op->flags_ |= OBJ_FLAG_REUSE_LHS;
            reuse_flag = REUSE_SUCC;
            op->reuse_dep_ = 0;
            kill->reuse_dep_ = op->index_;
          } else {
            op->flags_ |= OBJ_FLAG_FREE_LHS;
            cur_live++;
          }
        }
        if (auto kill = op->rhs_; kill && LivenessEnd(op, kill)) {
          if (reuse_flag == REUSE_READY && RhsInplaceCheck(op)) {
            op->flags_ |= OBJ_FLAG_REUSE_RHS;
            reuse_flag = REUSE_SUCC;
            op->reuse_dep_ = 0;
            kill->reuse_dep_ = op->index_;
          } else {
            op->flags_ |= OBJ_FLAG_FREE_RHS;
            cur_live++;
          }
        }
        if (cur_live > live_peak) {
          live_peak = cur_live;
        }
      } else {
        auto flex = static_cast<FlexOp *>(op);
        int ws_num = flex->ws_num_;
        if (auto kill = op->lhs_; kill && LivenessEnd(op, kill)) {
          if (reuse_flag == REUSE_READY && LhsInplaceCheck(op)) {
            op->flags_ |= OBJ_FLAG_REUSE_LHS;
            reuse_flag = REUSE_SUCC;
            op->reuse_dep_ = 0;
            kill->reuse_dep_ = op->index_;
          } else {
            if (op->flags_ & OBJ_FLAG_FLEX_INPL_WS) {
              op->flags_ |= OBJ_FLAG_FLEX_REUSE_WS;
              op->reuse_dep_ = 0;
              op->lhs_->reuse_dep_ = op->index_;
              flex->wss_[0] = 0;
              ws_num--;
            } else {
              op->flags_ |= OBJ_FLAG_FREE_LHS;
            }
            cur_live++;
          }
        }
        if (auto kill = op->rhs_; kill && LivenessEnd(op, kill)) {
          if (reuse_flag == REUSE_READY && RhsInplaceCheck(op)) {
            op->flags_ |= OBJ_FLAG_REUSE_RHS;
            reuse_flag = REUSE_SUCC;
            op->reuse_dep_ = 0;
            kill->reuse_dep_ = op->index_;
          } else {
            if ((op->flags_ & (OBJ_FLAG_FLEX_INPL_WS | OBJ_FLAG_FLEX_REUSE_WS)) == OBJ_FLAG_FLEX_INPL_WS) {
              op->flags_ |= OBJ_FLAG_FLEX_REUSE_WS;
              op->reuse_dep_ = 0;
              op->lhs_->reuse_dep_ = op->index_;
              flex->wss_[0] = 1;
              ws_num--;
            } else {
              op->flags_ |= OBJ_FLAG_FREE_RHS;
            }
            cur_live++;
          }
        }
        if (op->flags_ & OBJ_FLAG_XHS) {
          auto xhs = flex->xhs_;
          xhs->free_mask = 0;
          for (int i = 0; i < xhs->in_num; ++i) {
            if (LivenessEnd(op, xhs->data[i])) {
              cur_live++;
              xhs->free_mask |= 1u << i;
            }
          }
        }
        int flex_live = cur_live;
        if (op->obj_id_ == kCustom) {
          auto custom = static_cast<CustomOp *>(op);
          if (custom->ReuseTable()) {
            uint64_t free_inputs = op->flags_ & (OBJ_FLAG_FREE_LHS | OBJ_FLAG_FREE_RHS);
            if (flex->xhs_) {
              free_inputs |= static_cast<uint64_t>(flex->xhs_->free_mask) << 2;
            }
            flex_live += AnalyzeCustomOutputs<true>(custom, &free_inputs);
            op->flags_ = (op->flags_ & ~(OBJ_FLAG_FREE_LHS | OBJ_FLAG_FREE_RHS)) |
                         (free_inputs & (OBJ_FLAG_FREE_LHS | OBJ_FLAG_FREE_RHS));
            if (flex->xhs_) {
              flex->xhs_->free_mask = static_cast<uint32_t>(free_inputs >> 2);
            }
          } else {
            flex_live += CountCustomOutputs(custom);
          }
        }
        if (flex_live + ws_num > live_peak) {
          live_peak = flex_live + ws_num;
        }
      }  // end flexop
      if (reuse_flag == REUSE_READY) {
        cur_live--;
      }
      OP_KILL(op);
    } else if (op->IsLoad()) {
      if (!OP_LIVE(op)) {
        op->flags_ |= OBJ_FLAG_DEAD;
      }
    }
  }
  return live_peak;
#endif // DVM_ARCH_GPU
}

int64_t VectorKernel::TileSizeLimit(int64_t live_peak) {
#ifdef DVM_ARCH_GPU
  const int64_t xbuf_mem_size = static_cast<int64_t>(local_mem_size_) - gpu::kGpuXbufReserved;
  int64_t peak_size = ITEM_SIZE[max_type_] * live_peak;
  return xbuf_mem_size / peak_size;
#else
  live_peak += static_ops_.size();
  if (comm_op_) {
    live_peak += comm_op_->XbufReserve();
    if (comm_op_->obj_id_ == kReduceScatter && static_cast<ReduceScatterOp *>(comm_op_)->multi_load_) {
      live_peak += 1;
    }
  }
  int64_t peak_size = ITEM_SIZE[max_type_] * live_peak;
  if (max_type_ != min_type_ && !comm_op_) {
    for (auto op : static_ops_) {
      peak_size -= ITEM_SIZE[max_type_] - ITEM_SIZE[op->type_id_];
    }
  }
  const int64_t xbuf_mem_size = local_mem_size_ - ReserveCodeSize();
  int64_t init_size_limit = xbuf_mem_size / peak_size;
  if (tile_size_ < init_size_limit * static_cast<int64_t>(g_system.CoreNum())) {
    return init_size_limit;
  }
  auto lead_pointwise = [](const DimArray &dims, int depth) -> bool {
    for (int i = 0; i < depth; ++i) {
      if (dims[i] > 1) return true;
    }
    return false;
  };
  int64_t align_space = RoundUp<int64_t>(align_space_, block_align_);
  int tile_depth = tile_info_.lead_depth;
  if (init_size_limit <= align_space) {
    ASSERT(static_cast<uint64_t>(init_size_limit) > block_align_);
    peak_size *= init_size_limit;
    for (size_t i = 0; i < static_ops_.size(); ++i) {
      auto op = static_ops_[i];
      if ((i < load_num_ || !op->lhs_->NeedFullXbuf()) && !lead_pointwise(op->nd_.dims(), tile_depth)) {
        peak_size -= (init_size_limit - block_align_) * ITEM_SIZE[op->type_id_];
      }
    }
    return xbuf_mem_size * init_size_limit / peak_size;
  }
  int64_t tile_space = align_space;
  for (auto &dims = dom_->nd_.dims(); static_cast<size_t>(tile_depth) < dims.size(); ++tile_depth) {
    auto new_space = tile_space * dims[tile_depth];
    if (new_space > init_size_limit) {
      break;
    }
    tile_space = new_space;
  }
  peak_size *= tile_space;
  for (size_t i = 0; i < static_ops_.size(); ++i) {
    if (auto op = static_ops_[i]; i < load_num_ || !op->lhs_->NeedFullXbuf()) {
      int depth = tile_info_.lead_depth;
      auto &dims = op->nd_.dims();
      int64_t space;
      if (lead_pointwise(dims, depth)) {
        space = align_space;
      } else {
        space = depth < tile_depth ? RoundUp<int64_t>(dims[depth++], block_align_) : block_align_;
      }
      for (; depth < tile_depth; ++depth) {
        space *= dims[depth];
      }
      peak_size -= (tile_space - space) * ITEM_SIZE[op->type_id_];
    }
  }
  return xbuf_mem_size * tile_space / peak_size;
#endif // DVM_ARCH_GPU
}

int64_t VectorKernel::PreTileSizeLimit(const std::vector<NDObject *> &objects) {
  for (auto op : objects) {
    OP_KILL(op);
  }
#ifdef DVM_ARCH_GPU
  int max_type = 0;
  int64_t peak_live = AnalyzeGpu(objects, &max_type);
  int64_t xbuf_mem_size = g_system.LocalMemSize() - g_system.UbWorkspaceSize() - gpu::kGpuXbufReserved;
  return peak_live ? xbuf_mem_size / (ITEM_SIZE[max_type] * peak_live) : xbuf_mem_size;
#else
  constexpr int REUSE_REJECT = -1;
  constexpr int REUSE_READY = 0;
  constexpr int REUSE_SUCC = 1;

  auto LivenessEnd = [](NDObject *op, NDObject *end) {
    if (end->IsSimd() && !OP_LIVE(end)) {
      OP_GEN_D(end);
      return true;
    }
    return false;
  };
  int max_type = 0;
  int64_t peak_size = 0;
  int cur_live = 0;
  int live_peak = 0;
  for (auto it = objects.rbegin(); it != objects.rend(); ++it) {
    auto op = *it;
    if (op->type_id_ > max_type) {
      max_type = op->type_id_;
    }
    if (!op->IsSimd()) {
      if (op->IsStore()) {
        OP_GEN_S(op->lhs_);
      }
      peak_size += ITEM_SIZE[op->type_id_];
      continue;
    }
    if (!OP_LIVE(op)) {
      continue;
    }
    int reuse_flag = OP_LIVE_D(op) ? REUSE_READY : REUSE_REJECT;
    if (!(op->flags_ & (OBJ_FLAG_WORKSPACE | OBJ_FLAG_XHS | OBJ_FLAG_XOUT | OBJ_FLAG_X_REUSE))) {
      if (auto kill = op->lhs_; kill && LivenessEnd(op, kill)) {
        if (reuse_flag == REUSE_READY && LhsInplaceCheck(op)) {
          reuse_flag = REUSE_SUCC;
        } else {
          cur_live++;
        }
      }
      if (auto kill = op->rhs_; kill && LivenessEnd(op, kill)) {
        if (reuse_flag == REUSE_READY && RhsInplaceCheck(op)) {
          reuse_flag = REUSE_SUCC;
        } else {
          cur_live++;
        }
      }
      if (cur_live > live_peak) {
        live_peak = cur_live;
      }
    } else {
      auto flex = static_cast<FlexOp *>(op);
      int ws_num = flex->ws_num_;
      uint64_t free_inputs = 0;
      if (auto kill = op->lhs_; kill && LivenessEnd(op, kill)) {
        if (reuse_flag == REUSE_READY && LhsInplaceCheck(op)) {
          reuse_flag = REUSE_SUCC;
        } else {
          if (op->flags_ & OBJ_FLAG_FLEX_INPL_WS) {
            ws_num--;
          } else {
            free_inputs |= OBJ_FLAG_FREE_LHS;
          }
          cur_live++;
        }
      }
      if (auto kill = op->rhs_; kill && LivenessEnd(op, kill)) {
        if (reuse_flag == REUSE_READY && RhsInplaceCheck(op)) {
          reuse_flag = REUSE_SUCC;
        } else {
          if ((op->flags_ & (OBJ_FLAG_FLEX_INPL_WS | OBJ_FLAG_FLEX_REUSE_WS)) == OBJ_FLAG_FLEX_INPL_WS) {
            ws_num--;
          } else {
            free_inputs |= OBJ_FLAG_FREE_RHS;
          }
          cur_live++;
        }
      }
      if (op->flags_ & OBJ_FLAG_XHS) {
        auto xhs = flex->xhs_;
        for (int i = 0; i < xhs->in_num; ++i) {
          if (LivenessEnd(op, xhs->data[i])) {
            cur_live++;
            free_inputs |= 1ull << (i + 2);
          }
        }
      }
      int flex_live = cur_live;
      if (op->obj_id_ == kCustom) {
        auto custom = static_cast<CustomOp *>(op);
        if (custom->ReuseTable()) {
          flex_live += AnalyzeCustomOutputs<false>(custom, &free_inputs);
        } else {
          flex_live += CountCustomOutputs(custom);
        }
      }
      if (flex_live + ws_num > live_peak) {
        live_peak = flex_live + ws_num;
      }
    }  // end flexop
    if (reuse_flag == REUSE_READY) {
      cur_live--;
    }
    OP_KILL(op);
  }
  int64_t code_reserved = (objects.size() * V_INSN_SIZE_MAX + 1023ul) & ~511ul;  // 512B align
  int64_t xbuf_mem_size = g_system.LocalMemSize() - g_system.UbWorkspaceSize() - code_reserved;
  return live_peak ? xbuf_mem_size / (peak_size + ITEM_SIZE[max_type] * live_peak) : xbuf_mem_size;
#endif
}

void VKernelS::StaticInit(const std::vector<NDObject *> &objects) {
  max_type_ = min_type_ = objects.front()->type_id_;
  for (auto op : objects) {
    StaticAppend(op);
    if (op->IsComm()) {
      ASSERT(comm_op_ == nullptr);
      comm_op_ = static_cast<CommOp *>(op);
      if (comm_op_->max_type_ > max_type_) {
        max_type_ = comm_op_->max_type_;
      }
    }
  }
}

void VKernelS::SchInit(const std::vector<NDObject *> &objects) {
  ASSERT(sch_gen_ == nullptr);
  if (flags_ & KernelFlag::kSpeculate) return;
  if (flags_ & KernelFlag::kOptFractalTrans) {
    sch_gen_ = new FractalSchGen(this);
  } else {
    sch_gen_ = BuildViewSch(this, objects);
  }
}

namespace {
inline void SetPdHead(NDObject *op, NDObject *head) { op->insn_ = reinterpret_cast<uint64_t *>(head); }
inline NDObject *GetPdHead(NDObject *op) { return reinterpret_cast<NDObject *>(op->insn_); }
inline bool IsBroker(NDObject *op) { return op->obj_id_ == kReshape; }

void MarkLiveOps(const std::vector<NDObject *> &ops) {
  for (auto op : ops) {
    op->reuse_dep_ = op->IsStore();
  }
  for (auto it = ops.rbegin(); it != ops.rend(); ++it) {
    if (auto op = *it; op->reuse_dep_) {
      op->ForInput([](NDObject *in) { in->reuse_dep_ = 1; });
    }
  }
}

bool ResolveBrokerDiamond(std::vector<NDObject *> &objects, int prop_num) {
  struct _Redirector final : public CloneHelper {
    NDObject *GetClone(NDObject *op) override {
      auto it = map_.find(op);
      if (it != map_.end()) {
        return it->second;
      }
      auto clone = op->IsLoad() ? static_cast<NDAccess *>(op)->CloneBind() : op->Clone(*this);
      map_[op] = clone;
      pending_.push_back(clone);
      return clone;
    }
    IntArrayRef *GetClone(IntArrayRef *shape) override { return shape; }
    ScalarRef *GetClone(ScalarRef *scalar) override { return scalar; }
    void SetClone(NDObject *op, NDObject *clone) override { map_[op] = clone; }

    void Run(NDObject *broker, std::vector<NDObject *> &ops) {
      auto clone = GetClone(broker->lhs_);
      size_t pos = static_cast<size_t>(broker->index_);
      ASSERT(pos < ops.size() && ops[pos] == broker);
      ops.insert(ops.begin() + pos, pending_.begin(), pending_.end());
      broker->lhs_ = clone;
    }
    std::unordered_map<NDObject *, NDObject *> map_;
    std::vector<NDObject *> pending_;
  };

  ASSERT(prop_num <= 64);
  struct Region {
    uint64_t desc{0};
    NDObject *out_head{nullptr};
    NDObject *out_tail{nullptr};
  };
  auto set_next = [](NDObject *out, NDObject *next) { out->insn_ = reinterpret_cast<uint64_t *>(next); };
  auto get_next = [](NDObject *out) { return reinterpret_cast<NDObject *>(out->insn_); };
  std::vector<Region> regions(prop_num);
  for (auto op : objects) {
    if (IsBroker(op)) {
      if (op->lhs_->prop_id_ == op->prop_id_) {
        _Redirector().Run(op, objects);
        return true;
      }
      auto &region = regions[op->lhs_->prop_id_];
      set_next(op, nullptr);
      if (region.out_head == nullptr) {
        region.out_head = op;
      } else {
        set_next(region.out_tail, op);
      }
      region.out_tail = op;
    }
  }
  for (int i = 0; i < prop_num; ++i) {
    regions[i].desc = uint64_t{1} << i;
  }
  for (int pass = 0; pass < prop_num; ++pass) {
    bool changed = false;
    for (int src = 0; src < prop_num; ++src) {
      for (auto out = regions[src].out_head; out != nullptr; out = get_next(out)) {
        auto dst = out->prop_id_;
        auto reach = regions[src].desc | regions[dst].desc;
        if (reach != regions[src].desc) {
          regions[src].desc = reach;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  NDObject *cycle_broker = nullptr;
  for (int src = 0; src < prop_num; ++src) {
    for (auto out = regions[src].out_head; out != nullptr; out = get_next(out)) {
      if ((regions[out->prop_id_].desc & (1ull << src)) &&
          (cycle_broker == nullptr || out->index_ < cycle_broker->index_)) {
        cycle_broker = out;
      }
    }
  }
  if (cycle_broker) {
    _Redirector().Run(cycle_broker, objects);
    return true;
  }
  for (int r = 0; r < prop_num; ++r) {
    if (regions[r].out_head == regions[r].out_tail) continue;
    auto head = regions[r].out_head;
    auto desc = regions[head->prop_id_].desc;
    for (auto x = get_next(head); x != nullptr; x = get_next(x)) {
      if (desc & regions[x->prop_id_].desc) {
        _Redirector().Run(x, objects);
        return true;
      }
      desc |= regions[x->prop_id_].desc;
    }
  }
  return false;
}
}  // namespace

void VKernelS::BrokerInit() {
  broker_num_ = 0;
  for (auto op : build_ops_) {
    SetPdHead(op, nullptr);
    op->prop_id_ = 0;
    if (IsBroker(op)) {
      broker_num_++;
    }
  }
  if (broker_num_ == 0) {
    return;
  }
RETRY:
  int idx = build_ops_.size() - 1;
  for (auto it = build_ops_.rbegin(); it != build_ops_.rend(); ++it) {
    auto op = *it;
    op->index_ = idx--;
    auto head = GetPdHead(op);
    if (head == nullptr) {
      head = op;
      SetPdHead(op, head);
    }
    if (!IsBroker(op)) {
      op->ForInput([head, op](NDObject *input) {
        auto input_head = GetPdHead(input);
        if (input_head == nullptr) {
          SetPdHead(input, head);
        } else {
          auto root = GetPdHead(head);
          auto input_root = GetPdHead(input_head);
          if (root->index_ > input_root->index_) {
            SetPdHead(input_root, root);
          } else if (root->index_ < input_root->index_) {
            SetPdHead(root, input_root);
          }
        }
      });
    }
  }
  int prop_id = 0;
  for (auto it = build_ops_.rbegin(); it != build_ops_.rend(); ++it) {
    auto op = *it;
    if (GetPdHead(op) == op) {
      op->prop_id_ = prop_id++;
    } else {
      op->prop_id_ = GetPdHead(op)->prop_id_;
    }
  }
  if (ResolveBrokerDiamond(build_ops_, prop_id)) {
    broker_num_ = 0;
    for (auto op : build_ops_) {
      SetPdHead(op, nullptr);
      op->prop_id_ = 0;
      if (IsBroker(op)) {
        broker_num_++;
      }
    }
    goto RETRY;
  }
  // A redirected branch can still supply shapes to the fallback kernel.
  // Keep it in build_ops_, but only let reshapes reachable from stores drive propagation.
  MarkLiveOps(build_ops_);
  last_broker_ = nullptr;
  for (auto op : build_ops_) {
    if (IsBroker(op) && op->reuse_dep_) {
      auto broker = static_cast<ReshapeOp *>(op);
      broker->prev_broker_ = last_broker_;
      last_broker_ = broker;
    }
  }
}

class DomainUnifier {
 public:
  DomainUnifier(std::vector<NDObject *> &objects, bool no_stuff = false) : objects_(objects) {
    if (no_stuff) {
      return;
    }
    // TODO: move to stuff ops..
    for (auto it = objects.rbegin(); it != objects.rend(); ++it) {
      auto op = *it;
      op->ForInput([op](NDObject *in) {
        if (in->prop_id_ == -1) in->prop_id_ = op->prop_id_;
      });
    }
  }

  bool Process(ReshapeOp *op, bool forward_only = false) {
    ReshapeOp::ChangeRange range;
    DimArray update;
    auto gen_update = [&update](const DimArray &src, int begin, int size) {
      update.resize(size);
      for (int i = 0; i < size; ++i) {
        update[i] = src[begin + i];
      }
    };
    while (op->VisitChangeRange(range)) {
      if (!forward_only) {
        visited_mask_ = 0;
        if (auto prop = op->lhs_->prop_id_; AffineCheck(prop, range.begin, range.in_size, range.size, op->nd_.dims())) {
          gen_update(op->nd_.data->dims, range.begin, range.size);
          visited_mask_ = 0;
          ReshapeRange(prop, range.begin, range.in_size, update);
          range.begin += range.size;
          continue;
        }
      }
      visited_mask_ = 0;
      if (auto prop = op->prop_id_; AffineCheck(prop, range.begin, range.size, range.in_size, op->lhs_->nd_.dims())) {
        gen_update(op->lhs_->nd_.data->dims, range.begin, range.in_size);
        visited_mask_ = 0;
        ReshapeRange(prop, range.begin, range.size, update);
        range.begin += range.in_size;
      } else {
        return false;
      }
    }
    size_t in_size = op->lhs_->nd_.size();
    size_t out_size = op->nd_.size();
    if (in_size > out_size) {
      ExpandDim(op->prop_id_, in_size);
    } else if (in_size < out_size) {
      ExpandDim(op->lhs_->prop_id_, out_size);
    }
    op->SetFlag(OBJ_FLAG_BROKER_AFFINED);
    return true;
  }

 private:
  int BrokerRemap(NDObject *op, int dim) {
    return IsBroker(op) && op->CheckFlag(OBJ_FLAG_BROKER_AFFINED) ? dim : -1;
  }
  bool IsVisited(int prop) const { return (visited_mask_ >> prop) & 0x1ul; }
  void SetVisited(int prop) { visited_mask_ |= 1ul << prop; }
  bool DimRangeEqual(const DimArray &dim, const DimArray &base, int begin, int size) {
    if (dim.size() < static_cast<size_t>(begin + size)) return false;
    for (int i = begin; i < begin + size; ++i) {
      if (dim[i] != base[i]) return false;
    }
    return true;
  }

  bool AffineCheck(int prop, int range_begin, int range_size, int out_size, const DimArray &nd) {
    SetVisited(prop);
    PropRange range;
    range.base = range_begin + range_size - 1;
    range.depth = range_size;
    range.affine = PropRange::ELEMWISE;
    for (auto op : objects_) {
      if (op->prop_id_ != prop) {
        if (IsBroker(op) && op->lhs_->prop_id_ == prop) {
          if (op->CheckFlag(OBJ_FLAG_BROKER_AFFINED)) {
            if (!IsVisited(op->prop_id_) && !AffineCheck(op->prop_id_, range_begin, range_size, out_size, nd)) {
              return false;
            }
          } else {
            if (IsVisited(op->prop_id_) && !DimRangeEqual(op->nd_.dims(), nd, range_begin, range_size)) {
              return false;
            }
          }
        }
        continue;
      }
      if (auto ndd = op->Ndd(); ndd != nullptr) {
        int dim_size = ndd->dims.size();
        if (range_begin >= dim_size) {
          continue;
        }
        if ((op->obj_id_ == kLoad && op->CheckFlag(OBJ_FLAG_LOAD_FROM_CUBE)) ||
            (op->obj_id_ == kPermute && !op->CheckFlag(OBJ_FLAG_BROKER_AFFINED))) {
          return false;
        }
        if (range_size > 0) {
          if (out_size > 0) {
            op->FoldProp(range);
            if (range.depth != range_size) {
              return false;
            }
          } else {
            for (auto d = range_begin; d < std::min(range_begin + range_size, dim_size); ++d) {
              if (ndd->dims[d] != 1) return false;
            }
          }
        }
      }
      if (IsBroker(op)) {
        if (op->CheckFlag(OBJ_FLAG_BROKER_AFFINED)) {
          if (!IsVisited(op->lhs_->prop_id_) && !AffineCheck(op->lhs_->prop_id_, range_begin, range_size, out_size, nd)) {
            return false;
          }
        } else {
          if (IsVisited(op->lhs_->prop_id_) && !DimRangeEqual(op->lhs_->nd_.dims(), nd, range_begin, range_size)) {
            return false;
          }
        }
      }
    }
    return true;
  }

  void ReshapeRange(int prop, int range_begin, int range_size, const DimArray &update) {
    SetVisited(prop);
    for (auto op : objects_) {
      if (op->prop_id_ != prop) {
        auto rmap = BrokerRemap(op, range_begin);
        if (rmap >= 0 && op->lhs_->prop_id_ == prop && !IsVisited(op->prop_id_)) {
          ReshapeRange(op->prop_id_, rmap, range_size, update);
        }
        continue;
      }
      if (auto ndd = op->Ndd(); ndd != nullptr) {
        auto &dims = ndd->dims;
        int dim_size = static_cast<int>(dims.size());
        int dim_end = range_begin + range_size;
        if (dim_end <= dim_size) {
          int update_size = static_cast<int>(update.size());
          bool strict_elemwise = false;
          for (int i = range_begin; i < dim_end; ++i) {
            if (dims[i] != 1) {
              strict_elemwise = true;
              break;
            }
          }
          if (int delta = update_size - range_size; delta != 0) {
            dims.resize(dim_size + delta);
            if (delta > 0) {
              for (int i = dim_size - 1; i >= dim_end; --i) {
                dims[i + delta] = dims[i];
              }
            } else {
              for (int i = dim_end; i < dim_size; ++i) {
                dims[i + delta] = dims[i];
              }
            }
          }
          for (int i = 0; i < update_size; ++i) {
            dims[range_begin + i] = strict_elemwise ? update[i] : 1;
          }
        }
      }
      if (auto rmap = BrokerRemap(op, range_begin); rmap >= 0 && !IsVisited(op->lhs_->prop_id_)) {
        ReshapeRange(op->lhs_->prop_id_, rmap, range_size, update);
      }
      op->DimChanged();
    }
  }

  void ExpandDim(int prop, size_t expand_size) {
    SetVisited(prop);
    for (auto op : objects_) {
      if (op->prop_id_ != prop) {
        if (IsBroker(op) && op->CheckFlag(OBJ_FLAG_BROKER_AFFINED) && op->lhs_->prop_id_ == prop && !IsVisited(op->prop_id_)) {
          ExpandDim(op->prop_id_, expand_size);
        }
        continue;
      }
      if (auto ndd = op->Ndd(); ndd != nullptr) {
        auto &dims = ndd->dims;
        if (auto size = dims.size(); size < expand_size) {
          dims.resize(expand_size);
          for (auto i = size; i < expand_size; ++i) {
            dims[i]= 1;
          }
        }
        if (IsBroker(op) && op->CheckFlag(OBJ_FLAG_BROKER_AFFINED) && !IsVisited(op->lhs_->prop_id_)) {
          ExpandDim(op->lhs_->prop_id_, expand_size);
        }
        op->DimChanged();
      }
    }
  }

 private:
  std::vector<NDObject *> &objects_;
  uint64_t visited_mask_;
};

bool VKernelS::BrokerAffine() {
  if (last_broker_) {
    DomainUnifier unifier(objects_);
    for (auto op = last_broker_; op; op = op->prev_broker_) {
      ASSERT(op->prop_id_ != op->lhs_->prop_id_);
      if (!unifier.Process(op)) return false;
    }
  }
  return true;
}

class SplitVector : public VectorKernel {
 public:
  SplitVector() : VectorKernel(KernelType::kVector, 0) {}
  ~SplitVector() override {
    for (auto op : build_ops_) {
      delete op;
    }
    delete sch_gen_;
  }
  uint64_t CodeGen() override {
    max_type_ = comm_op_ ? comm_op_->max_type_ : objects_.front()->type_id_;
    min_type_ = objects_.front()->type_id_;
    for (auto op : objects_) {
      StaticAppend(op);
    }
    BuildDomain();
    ASSERT(sch_gen_ == nullptr);
    if (sch_gen_ = BuildViewSch(this, objects_); sch_gen_ != nullptr) {
      if (auto ret = sch_gen_->CodeGen(); ret != -1) return ret;
    }
    return DoCodeGen(g_system.CoreNum());
  }
  std::vector<NDObject *> build_ops_;
  SchGenHelper *sch_gen_{nullptr};
};

uint64_t VKernelS::BrokerCodeGen(VKernel **hold_kernel) {
  auto set_sstore = [](NDObject *op, NDStore *st) { op->tail_insn_ = reinterpret_cast<uint64_t *>(st); };
  auto get_sstore = [](NDObject *op) { return reinterpret_cast<NDStore *>(op->tail_insn_); };
  StagesKernel *stage = new StagesKernel(0);
  GraphTracker tracker;
  std::vector<StagesKernel::Stage *> children;
  children.resize(broker_num_ * 2, nullptr);
  uint64_t append_mask = 0;
  for (auto op : objects_) {
    set_sstore(op, nullptr);
    auto s = children[op->prop_id_];
    if (s == nullptr) {
      s = new StagesKernel::Stage(new SplitVector());
      children[op->prop_id_] = s;
    }
    auto k = static_cast<SplitVector *>(s->kernel);
    if (IsBroker(op)) {
      auto store = get_sstore(op->lhs_);
      if (store == nullptr) {
        int prop_id = op->lhs_->prop_id_;
        auto input_s = children[prop_id];
        if (uint64_t prop_mask = 0x1ull << prop_id; !(append_mask & prop_mask)) {
          append_mask |= prop_mask;
          stage->AppendStage(input_s);
        }
        auto input_k = static_cast<SplitVector *>(input_s->kernel);
        auto input = op->lhs_;
        if (input->IsLoad()) {
          input = new CopyOp(input);
          input->Normalize(input_k->objects_);
          input_k->objects_.push_back(input);
          input_k->build_ops_.push_back(input);
        }
        store = new NDStore(input);
        set_sstore(op->lhs_, store);
        store->Normalize(input_k->objects_);
        input_s->StageStore(store);
        input_k->objects_.push_back(store);
        input_k->build_ops_.push_back(store);
      }
      auto load = new NDLoad(nullptr, op->shape_ref_, op->type_id_);
      load->Normalize(k->objects_);
      k->objects_.push_back(load);
      k->build_ops_.push_back(load);
      s->StageLoad(load, store);
      tracker.Record(&op->lhs_);
      op->lhs_ = load;
    }
    k->objects_.push_back(op);
  }
  for (size_t i = 0; i < children.size(); ++i) {
    auto s = children[i];
    if (s == nullptr) {
      break;
    }
    if (!((append_mask >> i) & 0x1ull)) {
      stage->AppendStage(s);
    }
  }
  auto ws_size = stage->CodeGen();
  tracker.RecoverClear();
  code_ = std::move(stage->code_);
  *hold_kernel = stage;
  return ws_size;
}

void VectorKernel::InOutReusePlan(const DimArray *dom) {
#ifdef DVM_ARCH_GPU
  // Pointwise skips tiling, so tile masks cannot distinguish broadcast loads from dense loads.
  if (dom == nullptr && code_.vm_type_ == Code::kVmPointwise) {
    dom = &DimSpace();
  }
#endif
  for (size_t i = 0; i < objects_.size(); ++i) {
    auto op = objects_[i];
    if (!op->InplaceProp()) {
      op->io_reuse_mask_ = 0;
    } else if (op->obj_id_ == ObjectType::kLoad) {
      bool flatten = dom != nullptr
                       ? *dom == op->nd_.dims()
                       : static_cast<NDLoad *>(op)->ndd_.pointwise_tile_mask == dom_->nd_.data->pointwise_tile_mask;
      op->io_reuse_mask_ = i < 64 && flatten ? 1ull << i : 0;
    } else {
      uint64_t mask = 0;
      op->ForInput([&mask](NDObject *in) { mask |= in->io_reuse_mask_; });
      op->io_reuse_mask_ = mask;
    }
  }
}

void VectorKernel::CollectIdle(std::vector<NDObject *> &cleans) {
  for (auto op : objects_) {
    if (op->IsStore()) {
      auto shape = op->shape_ref_->data;
      auto size = op->shape_ref_->size;
      bool zero = false;
      for (size_t i = 0; i < size; ++i) {
        if (auto dim = *shape++; dim == 0) {
          zero = true;
          break;
        }
      }
      if (!zero) {
        cleans.push_back(op);
      }
    }
  }
}

void VectorKernel::ProcessIdle() {
  std::vector<NDObject *> cleans;
  CollectIdle(cleans);
  UpdateIdle(cleans);
}

VKernelS::~VKernelS() {
  delete stage_kernel_;
  delete sch_gen_;
  for (auto op : build_ops_) {
    delete op;
  }
  for (auto op : adopt_ops_) {
    delete op;
  }
}

uint64_t VKernelS::CodeGen() {
  auto broker_succ = NormBuild();
  if (!broker_succ) {
    delete stage_kernel_;
    return BrokerCodeGen(&stage_kernel_);
  }
  PrepareTiling();
  if (unlikely(!tile_size_)) {
    ProcessIdle();
    return 0;
  }
  if (sch_gen_) {
    if (auto ret = sch_gen_->CodeGen(); ret != -1) {
      return ret;
    }
  }
  int64_t live_peak = Analyze();
  uint64_t core_limit = g_system.CoreNum();
  int64_t tile_size_limit = TileSizeLimit(live_peak);
  if (likely(tiles_.empty())) {
    if (TryEmitGpuProgram(live_peak)) {
      return 0;
    }
    TileUpdate update;
    ShapeTiling(tile_size_limit, core_limit, update);
    if (TryDupTiling(update, tile_size_limit)) {
      return 0;
    }
    ApplyTiling(update);
  } else {
    ManualTiling();
  }
  // simd_width
  if (tile_info_.flags & ObjectMeta::kSimdDim) {
    AlignSimd(tile_size_limit);
  }
  return TileGen(live_peak, core_limit);
}

VectorKernel::~VectorKernel() { delete dup_gen_; }

bool VectorKernel::TryDupTilingImpl(const TileUpdate &update, int64_t tile_size_limit) {
  if (static_ops_.size() > 64) {
    return false;
  }
  const auto &region = tile_region_;
  const int split_dim = region.starts[region.depth - 1];
  for (auto op : static_ops_) {
    const auto acc = static_cast<NDAccess *>(op);
    if (!acc->IsSupportView() || (acc->IsStore() && acc->nd_[split_dim] == 1)) {
      return false;
    }
  }
  const int64_t section_size = split_dim == 0
                                 ? RoundDown(tile_size_limit, static_cast<int64_t>(block_align_))
                                 : tile_size_limit / (update.tile_size / region.last_tile);
  const int64_t space = region.spaces[region.depth - 1];
  int64_t tail_size = space % section_size;
  int64_t body_size = space - tail_size;
  if (body_size == 0 || tail_size == 0) {
    return false;
  }
  if (tail_size == 1) {
    body_size = space / 2;
    tail_size = space - body_size;
  }
  if (dup_gen_ == nullptr) {
    dup_gen_ = new DupTilingSchGen(this);
  }
  if (int end = region.starts[region.depth - 2] - 1; end > split_dim) {
    TileParam tp;
    tp.start = split_dim;
    tp.end = end;
    tp.num = 1;
    tp.tile = space;
    tp.tail = 0;
    TileProp(tp);
  }
  dup_gen_->DupCodeGen(split_dim, body_size, tail_size);
  return true;
}

void VKernelS::Append(NDObject *obj) { build_ops_.push_back(obj); }

bool VKernelS::NormBuild() {
  if (IsDynamic()) {
    Clear();
    if (static_ops_.empty()) {
      Optimize<true>(build_ops_, adopt_ops_);
      BrokerInit();
      StaticInit(build_ops_);
      SchInit(build_ops_);
    }
    if (!Normalize(false) || !BrokerAffine()) {
      return false;
    }
  } else {
    if (!Normalize(true)) {
      return false;
    }
    Optimize<false>(objects_, adopt_ops_, &clone_aliases_);
    StaticInit(objects_);
    SchInit(objects_);
  }
  BuildDomain();
  return true;
}

static void BindCloneAliases(NDObject *op, NDObject *clone, CloneHelper &helper, const pass::CloneAliases &aliases) {
  // A later pass can replace an earlier result, e.g. Mul -> Custom -> Copy.
  auto it = std::lower_bound(aliases.begin(), aliases.end(), pass::CloneAlias{op, nullptr});
  for (; it != aliases.end() && it->origin == op; ++it) {
    helper.SetClone(it->replacement, clone);
    BindCloneAliases(it->replacement, clone, helper, aliases);
  }
}

NDObject *VKernelS::CloneBuildOp(NDObject *op, CloneHelper &helper) const {
  auto *clone = op->CloneUpdate(helper);
  BindCloneAliases(op, clone, helper, clone_aliases_);
  return clone;
}

void VKernelS::Clone(VKernel *base, CloneHelper &helper) {
  auto k = static_cast<VKernelS *>(base);
  tiles_ = k->tiles_;
  for (auto op : k->build_ops_) {
    Append(k->CloneBuildOp(op, helper));
  }
}

void VKernelS::Dump(std::ostringstream &oss, const std::string &indent, bool rgraph) {
  if (rgraph) {
    DumpRefHelper helper(oss);
    helper.DumpGraph(indent, "vec", build_ops_);
    return;
  }
  VectorKernel::Dump(oss, indent, rgraph);
}

void VKernelS::Inspect(Inspector &sp) {
  VectorKernel::Inspect(sp);
  for (auto op : build_ops_) {
    op->Inspect(sp);
  }
}

void VKernelS::ManualTiling() {
  auto &dims = DimSpace();
  TileParam tp;
  tile_region_.Reset();
  for (auto &t : tiles_) {
    EXCEPTION_IF(static_cast<size_t>(t.end) >= dims.size(), "tile axis exceeds the normalized kernel rank");
    int64_t space = dims[t.start];
    for (int i = t.start + 1; i <= t.end; ++i) {
      space *= dims[i];
    }
    tp.start = t.start;
    tp.end = t.end;
    EXCEPTION_IF(space <= 0, "tile requires a nonempty axis range");
    tp.tile = t.factor ? t.factor : 1 + (space - 1) / t.num;
    tp.tail = space % tp.tile;
    tp.num = space / tp.tile + (tp.tail != 0);
    EXCEPTION_IF(t.num && tp.num != t.num, "tile count does not cover the axis range");
    EXCEPTION_IF(&t != &tiles_.back() && tp.tile != 1, "outer tile ranges require factor 1");
    // A multi-range TileRegion has no per-range tail lengths.
    EXCEPTION_IF(tp.tail && tiles_.size() > 1, "multiple manual tile ranges require exact division");
    TileProp(tp);
    if (t.start > 0) {
      tile_size_ = tile_size_ / space * tp.tile;
      tile_num_ *= tp.num;
    } else {
      tile_size_ = RoundUp<int64_t>(tp.tile, LeadAlign());
      align_space_ = tile_size_;
      tile_num_ *= tp.num;
    }
    tile_region_.Add(t.start, space, tp.num, tp.tile);
    if (tp.tail && tiles_.size() == 1) {
      tile_region_.tail_size = tp.tail;
      tile_region_.tail_dim = t.start;
    }
  }
}

_SpecVector::~_SpecVector() {
  if (fall_kernel_) {
    delete fall_kernel_;
  }
}

void _SpecVector::Append(NDObject *obj) {
  if (obj->IsSimd()) {
    obj->ForInput([this](NDObject *&in) {
      if (in->obj_id_ == ObjectType::kReduce) {
        auto red = static_cast<ReduceOp *>(in);
        if (red->insn_ == nullptr) {
          post_reduces_.push_back(red);
          if (!red->KeepDims()) {
            in = new ReshapeOp(red, red->shape_ref_);
            VKernelS::Append(in);
            in->index_ = stage_ids_.size();
            stage_ids_.push_back(last_stage_);
          }
          red->insn_ = reinterpret_cast<uint64_t *>(in);
        } else if (!red->KeepDims()) {
          in = reinterpret_cast<NDObject *>(red->insn_);
        }
      } else if (in->IsLoad() && stage_ids_[in->index_] < 0) {
        stage_ids_[in->index_] = last_stage_;
      }
    });
  }
  VKernelS::Append(obj);
  obj->index_ = stage_ids_.size();
  int sid;
  if (obj->IsStore()) {
    sid = stage_ids_[obj->lhs_->index_];
  } else if (obj->IsLoad()) {
    sid = -1;
  } else {
    sid = last_stage_;
    if (obj->obj_id_ == ObjectType::kReduce) {
      obj->insn_ = nullptr;
    }
  }
  stage_ids_.push_back(sid);
}

void _SpecVector::Clone(VKernel *base, CloneHelper &helper) {
  auto k = static_cast<_SpecVector *>(base);
  for (size_t i = 0; i < k->build_ops_.size(); ++i) {
    auto op = k->build_ops_[i];
    if (op->IsSimd() && k->stage_ids_[i] != last_stage_) {
      ASSERT(k->stage_ids_[i] == last_stage_ + 1);
      Next();
    }
    Append(k->CloneBuildOp(op, helper));
  }
}

void _SpecVector::Dump(std::ostringstream &oss, const std::string &indent, bool rgraph) {
  if (use_fall_) {
    fall_kernel_->Dump(oss, indent, rgraph);
  } else {
    VKernelS::Dump(oss, indent, rgraph);
  }
}

static bool ReduceTileInfer(const NDObject *red, const NDSpaceData *dom, int64_t tile_limit) {
  auto &in_nd = red->lhs_->nd_.dims();
  auto &nd = red->nd_.dims();
  bool pointwise = false;
  for (int i = nd.size() - 1; i >= 0; --i) {
    if (in_nd[i] != nd[i]) {
      return dom->stride(i) > tile_limit || !pointwise;
    }
    if (nd[i] > 1) {
      pointwise = true;
    }
  }
  return false;
}

template <bool dyn_shape>
uint64_t SpecVector<dyn_shape>::CodeGen() {
  auto reduce_fall_check = [this](int64_t tile_size_limit) -> bool {
    if (!post_reduces_.empty()) {
      auto ndd = dom_->nd_.data;
      const_cast<NDSpaceData *>(ndd)->UpdateStride(lead_align_);
      for (auto op : post_reduces_) {
        if (ReduceTileInfer(op, ndd, tile_size_limit)) {
          return true;
        }
      }
    }
    return false;
  };
  for (auto red : post_reduces_) {
    red->UnsetCum();
  }
  if (!fall_kernel_) BuildFallKernel(dyn_shape);
  if (!NormBuild()) return FallCodeGen();
  PrepareTiling();
  int64_t live_peak = Analyze();
  int64_t tile_size_limit = TileSizeLimit(live_peak);
  if (reduce_fall_check(tile_size_limit)) {
    if (auto ret = SpecReduceCodeGen(this, sch_gen_, live_peak); ret != -1) {
      use_fall_ = false;
      return ret;
    }
    return FallCodeGen();
  }
    }
    return FallCodeGen();
  }
  use_fall_ = false;
  if (unlikely(!tile_size_)) {
    ProcessIdle();
    return 0;
  }
  uint64_t core_limit = g_system.CoreNum();
  TileUpdate update;
  ShapeTiling(tile_size_limit, core_limit, update);
  ApplyTiling(update);
  if (tile_info_.flags & ObjectMeta::kSimdDim) {
    AlignSimd(tile_size_limit);
  }
  return TileGen(live_peak, core_limit);
}

template <typename T>
class RemapKernel : public T {
 public:
  void Remap(NDAccess *op, NDAccess *orig) {
    remap_.emplace_back(op, orig);
  }
  uint64_t CodeGen() override {
    auto ws_size = T::CodeGen();
    for (auto &r : remap_) {
      r.second->addr_.Update(&r.second->addr_.data);
      this->code_.BindOpFast(r.first->addr_, r.second->addr_);
    }
    return ws_size;
  }
  void SetDynamic() { this->flags_ = KernelFlag::kDynamic; }
 protected:
  std::vector<std::pair<NDAccess *, NDAccess *>> remap_;
};

#define INIT_SSTORE(op) do { (op)->insn_ = nullptr; } while (0)
#define SET_SSTORE(op, st) do { (op)->insn_ = reinterpret_cast<uint64_t *>(st); } while (0)
#define GET_SSTORE(op) reinterpret_cast<NDStore *>((op)->insn_)

class SpecStageLoad : public NDLoad {
 public:
  explicit SpecStageLoad(NDStore *store) : NDLoad(nullptr, store->shape_ref_, store->type_id_), store_(store) {}
  void Normalize(std::vector<NDObject *> &ops) override {
    // A producer stage may replace the stored value during its own optimization.
    shape_ref_ = store_->lhs_->shape_ref_;
    NDLoad::Normalize(ops);
  }

 private:
  NDStore *store_;
};

void _SpecVector::BuildFallKernel(bool dyn_shape) {
  struct _CloneHelper : public CloneHelper {
    IntArrayRef *GetClone(IntArrayRef *shape) override { return shape; }
    ScalarRef *GetClone(ScalarRef *scalar) override { return scalar; }
    NDObject *GetClone(NDObject *op) override { return clones_[op->index_]; }
    void SetClone(NDObject *op, NDObject *clone) {}
    std::vector<NDObject *> clones_;
  };
  {
    std::vector<int> uf(build_ops_.size());
    for (size_t i = 0; i < uf.size(); ++i) uf[i] = i;
    auto Find = [&uf](int i) -> int {
      while (uf[i] != i) { uf[i] = uf[uf[i]]; i = uf[i]; }
      return i;
    };
    MarkLiveOps(build_ops_);
    for (size_t i = 0; i < build_ops_.size(); ++i) {
      auto op = build_ops_[i];
      if (!op->reuse_dep_) {
        stage_ids_[i] = -1;
      }
      op->ForInput([&](NDObject *in) {
        auto in_idx = in->index_;
        while (static_cast<size_t>(in_idx) >= stage_ids_.size() || in != build_ops_[in_idx]) {
          in = in->lhs_;
          in_idx = in->index_;
        }
        if (stage_ids_[in_idx] == stage_ids_[i]) {
          int a = Find(i), b = Find(in->index_);
          if (a != b) uf[a] = b;
        }
      });
    }
    std::vector<int> comp_id(build_ops_.size(), -1);
    int new_sid = 0;
    for (int s = 0; s <= last_stage_; ++s) {
      std::vector<int> roots;
      for (size_t i = 0; i < build_ops_.size(); ++i) {
        if (stage_ids_[i] != s) continue;
        int root = Find(i);
        int cid = 0;
        for (; cid < (int)roots.size(); ++cid)
          if (roots[cid] == root) break;
        if (cid == (int)roots.size()) roots.push_back(root);
        comp_id[i] = new_sid + cid;
      }
      new_sid += roots.size();
    }
    for (size_t i = 0; i < build_ops_.size(); ++i) {
      if (comp_id[i] >= 0) stage_ids_[i] = comp_id[i];
    }
    last_stage_ = new_sid - 1;
  }
  auto stage_kernel = new RemapKernel<StagesKernel>();
  if (dyn_shape) {
    stage_kernel->SetDynamic();
    for (int i = 0; i <= last_stage_; ++i) {
      stage_kernel->AddStage(new VKernelD());
    }
  } else {
    for (int i = 0; i <= last_stage_; ++i) {
      stage_kernel->AddStage(new VKernelS());
    }
  }
  _CloneHelper  helper;
  helper.clones_.resize(build_ops_.size());
  for (size_t i = 0; i < build_ops_.size(); ++i) {
    auto out_sid = stage_ids_[i];
    if (out_sid == -1) continue; // load only
    auto src_op = build_ops_[i];
    src_op->index_ = i;
    if (src_op->obj_id_ == ObjectType::kStore) {
      if (auto sstore = GET_SSTORE(helper.GetClone(src_op->lhs_))) {
        stage_kernel->Remap(static_cast<NDAccess *>(sstore), static_cast<NDAccess *>(src_op));
        helper.clones_.push_back(sstore);
        auto stage = stage_kernel->StageAt(out_sid);
        for (auto &ss : stage->sstores_) {
          if (ss.store == sstore) {
            ss.is_out = true;
            break;
          }
        }
        continue;
      }
    }
    auto clone_op = src_op->Clone(helper);
    INIT_SSTORE(clone_op);
    clone_op->index_ = i;
    helper.clones_[i] = clone_op;
    if (!clone_op->IsSimd()) {
      stage_kernel->Remap(static_cast<NDAccess *>(clone_op), static_cast<NDAccess *>(src_op));
      if (clone_op->obj_id_ == ObjectType::kStore) {
        SET_SSTORE(clone_op->lhs_, clone_op);
      }
    }
    clone_op->ForInput([this, out_sid, stage_kernel, &helper](NDObject *&in) {
      auto in_sid = stage_ids_[in->index_];
      if (in_sid == out_sid) {
        return;
      }
      auto out_stage = stage_kernel->StageAt(out_sid);
      NDAccess *load;
      if (in->IsLoad()) {
        load = static_cast<NDAccess *>(in->Clone(helper));
        stage_kernel->Remap(load, static_cast<NDAccess *>(build_ops_[in->index_]));
      } else {
        auto store = GET_SSTORE(in);
        if (store == nullptr) {
          store = new NDStore(in);
          SET_SSTORE(in, store);
          auto in_stage = stage_kernel->StageAt(in_sid);
          in_stage->kernel->Append(store);
          in_stage->StageStore(store);
        }
        load = new SpecStageLoad(store);
        out_stage->StageLoad(load, store);
      }
      out_stage->kernel->Append(load);
      in = load;
    });
    stage_kernel->StageAt(out_sid)->kernel->Append(clone_op);
  }
  fall_kernel_ = stage_kernel;
}

template <bool dyn_shape>
uint64_t SpecVector<dyn_shape>::FallCodeGen() {
  for (auto red : post_reduces_) {
    red->SetCum();
  }
  use_fall_ = true;
  auto ws_size = fall_kernel_->CodeGen();
  code_ = std::move(fall_kernel_->code_);
  return ws_size;
}

template class SpecVector<false>;
template class SpecVector<true>;

struct SpecVecStage : public StagesKernel::Stage {
  SpecVecStage(uint32_t flags, SpecVecContext &ctx) : StagesKernel::Stage(&spec_k_), spec_k_(flags, ctx) {}
  ~SpecVecStage() override { kernel = nullptr; }
  SpecVecBase spec_k_;
};

SpecVecContext::~SpecVecContext() {
  if (stage_k_) {
    stage_k_->Reset();
    delete stage_k_;
  }
  for (auto s : stage_pool_) {
    delete s;
  }
  for (auto op : spec_ops_) {
    delete op;
  }
}

uint64_t SpecVecBase::CodeGen() {
  auto tile_size_limit = LazyTileLimit();
  uint64_t core_limit = g_system.CoreNum();
  TileUpdate update;
  ShapeTiling(tile_size_limit, core_limit, update);
  ApplyTiling(update);
  if (tile_info_.flags & ObjectMeta::kSimdDim) {
    AlignSimd(tile_size_limit);
  }
  return TileGen(live_peak_, core_limit);
}

bool SpecVecBase::SpecBuild() {
  if (fall_opt_ & FALL_CUSTOM_SPLIT) {
    fall_opt_ &= ~FALL_CUSTOM_SPLIT;
    if (CustomSpec()) {
      SplitBuild();
      return false;
    }
  }
  if (fall_opt_ & FALL_RESHAPE) {
    fall_opt_ &= ~FALL_RESHAPE;
    if (ReshapeSpec()) {
      SplitBuild();
      return false;
    }
  }
  if (fall_opt_ & FALL_PERMUTE) {
    fall_opt_ &= ~FALL_PERMUTE;
    if (PermuteSpec()) {
      SplitBuild();
      return false;
    }
  }
  // TODO: Optimize
  BuildDomain();
  PrepareTiling();
  tile_limit_ = -1;
  if (fall_opt_ & FALL_REDUCE) {
    fall_opt_ &= ~FALL_REDUCE;
    if (ReduceSpec()) {
      SplitBuild();
      return false;
    }
  }
  if (fall_opt_ & FALL_BROADCAST) {
    fall_opt_ &= ~FALL_BROADCAST;
    if (BroadcastSpec()) {
      SplitBuild();
      return false;
    }
  }
  return true;
}

void SpecVecBase::SplitPlan(size_t cut_begin) {
  auto &stack = ctx_.spec_ops_;
  size_t cut_end = stack.size();
  for (size_t c = cut_end; c > cut_begin; --c) {
    auto cut_op = stack[c - 1];
    auto meta = GetMeta(cut_op);
    if (meta->aid != -1) {
      meta->UnCut();
      continue;
    }
    auto aid = ctx_.AssignArea();
    stack.push_back(cut_op);
    meta->aid = aid;
    while (stack.size() > cut_end) {
      auto top = stack.back();
      stack.pop_back();
      top->ForInput([this, aid, &stack](NDObject *in) {
        auto in_meta = GetMeta(in);
        if (in_meta->aid == -1) {
          stack.push_back(in);
          in_meta->aid = aid;
        } else if (auto in_aid = ctx_.RootArea(in_meta->aid); in_aid != aid) {
          ctx_.MergeArea(aid, in_aid);
        }
      });
    }
  }
  int cut_area_end = ctx_.area_size_;
  for (size_t store_idx = load_num_; store_idx < static_ops_.size(); ++store_idx) {
    auto store = static_ops_[store_idx];
    auto meta = GetMeta(store);
    ASSERT(meta->aid == -1);
    if (auto input = GetMeta(store->lhs_); input->IsCut()) {
      meta->aid = input->aid;
      continue;
    }
    auto aid = ctx_.AssignArea();
    stack.push_back(store);
    meta->aid = aid;
    while (stack.size() > cut_end) {
      auto top = stack.back();
      stack.pop_back();
      top->ForInput([this, aid, cut_area_end, &stack](NDObject *in) {
        auto in_meta = GetMeta(in);
        if (in_meta->aid == -1) {
          stack.push_back(in);
          in_meta->aid = aid;
        } else if (auto in_aid = ctx_.RootArea(in_meta->aid); in_aid != aid) {
          auto &area = ctx_.areas_[aid];
          if (in_aid >= cut_area_end) {
            ctx_.MergeArea(aid, in_aid);
            area.MergeMask() |= ctx_.areas_[in_aid].MergeMask();
            area.UnMergeMask() |= ctx_.areas_[in_aid].UnMergeMask();
          } else if (in_meta->IsCut()) {
            area.UnMergeMask() |= 1ul << in_aid;
          } else {
            area.MergeMask() |= 1ul << in_aid;
          }
        }
      });
    }
  }
  for (int aid = cut_area_end; aid < ctx_.area_size_; ++aid) {
    if (auto &area = ctx_.areas_[aid]; area.parent == aid) {
      uint32_t merge_mask = area.MergeMask();
      auto unmerge_mask = area.UnMergeMask();
      int rid = aid;
      while (merge_mask) {
        auto cut_aid = 31 - __builtin_clz(merge_mask);
        merge_mask &= ~(1ul << cut_aid);
        auto cut_rid = ctx_.RootArea(cut_aid);
        if (cut_rid == rid) continue;
        if (unmerge_mask & static_cast<uint32_t>((1ull << cut_rid) | ctx_.areas_[cut_rid].child_mask)) continue;
        if (cut_rid < rid) {
          ctx_.MergeArea(cut_rid, rid);
          rid = cut_rid;
        } else {
          ctx_.MergeArea(rid, cut_rid);
        }
      }
      area.ClearMask();
    }
  }
}

bool SpecVecBase::BroadcastSpec() {
  constexpr int64_t MIN_TILE_NUM = 8192;
  constexpr int64_t MIN_IO_NUM = 3;
  ctx_.ResetSpec();
  size_t broadcast_begin = ctx_.spec_ops_.size();
  for (auto op : objects_) {
    InitMeta(op);
    if (op->obj_id_ == ObjectType::kBroadcastTo) {
      auto in = op->lhs_;
      if (in->obj_id_ != ObjectType::kBroadcastTo && in->IsLoad() && !GetMeta(in)->IsCut()) {
        ctx_.spec_ops_.push_back(op);
        GetMeta(in)->SetCut();
      }
    }
  }
  if (ctx_.spec_ops_.size() == broadcast_begin || LazyTileLimit() * MIN_TILE_NUM < tile_size_) {
    return false;
  }
  size_t cut_begin = ctx_.spec_ops_.size();
  for (size_t i = broadcast_begin; i < cut_begin; ++i) {
    ctx_.spec_ops_.push_back(ctx_.spec_ops_[i]->lhs_);
  }
  SplitPlan(cut_begin);
  for (auto op : static_ops_) {
    if (auto aid = GetMeta(op)->aid; aid >= 0) {
      ctx_.areas_[ctx_.RootArea(aid)].u32 += 1;
    }
  }
  bool split = false;
  for (size_t i = broadcast_begin; i < cut_begin; ++i) {
    auto op = ctx_.spec_ops_[i];
    auto aid = ctx_.RootArea(GetMeta(op)->aid);
    auto cut_aid = ctx_.RootArea(GetMeta(op->lhs_)->aid);
    if (cut_aid != aid) {
      if (ctx_.areas_[cut_aid].u32 < MIN_IO_NUM) {
        ctx_.MergeArea(cut_aid, aid);
      } else {
        split = true;
      }
    }
  }
  ctx_.spec_ops_.resize(broadcast_begin);
  return split;
}

bool SpecVecBase::ReduceSpec() {
  ctx_.ResetSpec();
  const_cast<NDSpaceData *>(dom_->nd_.data)->UpdateStride(lead_align_);
  size_t cut_begin = ctx_.spec_ops_.size();
  for (auto op : objects_) {
    InitMeta(op);
    if (op->IsSimd() && op->obj_id_ != ObjectType::kReduce) {
      op->ForInput([this](NDObject *in) {
        if (in->obj_id_ == ObjectType::kReduce && !GetMeta(in)->IsCut() && ReduceTileInfer(in, dom_->nd_.data, LazyTileLimit())) {
          ctx_.spec_ops_.push_back(in);
          GetMeta(in)->SetCut();
        }
      });
    }
  }
  if (ctx_.spec_ops_.size() == cut_begin) {
    return false;
  }
  SplitPlan(cut_begin);
  for (auto i = cut_begin; i < ctx_.spec_ops_.size(); ++i) {
    if (auto meta = GetMeta(ctx_.spec_ops_[i]); !meta->IsCut()) {
      ctx_.areas_[ctx_.RootArea(meta->aid)].ext_opt = FALL_REDUCE;
    }
  }
  ctx_.spec_ops_.resize(cut_begin);
  return true;
}

bool SpecVecBase::CustomSpec() {
  ctx_.ResetSpec();
  auto &spec_ops = ctx_.spec_ops_;
  size_t custom_begin = spec_ops.size();
  for (auto op : objects_) {
    InitMeta(op);
  }
  for (size_t i = 0; i < load_num_; ++i) {
    auto op = static_ops_[i];
    if (op->CheckFlag(OBJ_FLAG_LOAD_BIND)) {
      auto store = static_cast<NDAccess *>(op)->LoadBind();
      if (!GetMeta(store)->IsCut()) {
        spec_ops.push_back(store);
        GetMeta(store)->SetCut();
      }
    }
  }
  size_t cut_begin = spec_ops.size();
  if (cut_begin == custom_begin) {
    return false;
  }
  for (size_t i = custom_begin; i < cut_begin; ++i) {
    spec_ops.push_back(spec_ops[i]->lhs_);
  }
  SplitPlan(cut_begin);
  for (size_t i = 0; i < load_num_; ++i) {
    auto op = static_ops_[i];
    if (op->CheckFlag(OBJ_FLAG_LOAD_BIND)) {
      auto load = static_cast<NDAccess *>(op);
      auto store = load->LoadBind();
      auto store_aid = ctx_.RootArea(GetMeta(store)->aid);
      auto load_aid = ctx_.RootArea(GetMeta(load)->aid);
      if (store_aid == load_aid) {
        ctx_.areas_[store_aid].ext_opt = FALL_CUSTOM_SPLIT;
      } else {
        ctx_.tracker_.Record(reinterpret_cast<NDObject **>(&load->addr_.gm));
      }
    }
  }
  spec_ops.resize(custom_begin);
  return true;
}

bool SpecVecBase::ReshapeSpec() {
  ctx_.ResetSpec();
  auto &spec_ops = ctx_.spec_ops_;
  size_t reshape_begin = spec_ops.size();
  for (auto op : objects_) {
    InitMeta(op);
    if (auto input = op->lhs_;
        op->obj_id_ == ObjectType::kReshape && !GetMeta(input)->IsCut() && !(input->nd_.dims() == op->nd_.dims())) {
      spec_ops.push_back(op);
      GetMeta(input)->SetCut();
    }
  }
  size_t cut_begin = spec_ops.size();
  if (cut_begin == reshape_begin) {
    return false;
  }
  for (size_t i = reshape_begin; i < cut_begin; ++i) {
    spec_ops.push_back(spec_ops[i]->lhs_);
  }
  SplitPlan(cut_begin);
  uint64_t side_mask = 0;
  for (auto op : objects_) {
    op->prop_id_ = ctx_.RootArea(GetMeta(op)->aid);
    if (op->obj_id_ != ObjectType::kReshape) {
      op->ForInput([&side_mask, op](NDObject *in) {
        if (in->prop_id_ != op->prop_id_) {
          side_mask |= 1ull << in->prop_id_;
        }
      });
    }
  }
  DomainUnifier affine(objects_, true);
  auto &areas = ctx_.areas_;
  bool fail_touch = false;
  uint64_t fail_affine = 0;
  for (size_t i = reshape_begin; i < cut_begin; ++i) {
    auto op = static_cast<ReshapeOp *>(spec_ops[i]);
    auto lhs_prop = op->lhs_->prop_id_;
    if (op->prop_id_ == lhs_prop) {
      areas[op->prop_id_].u32 = 1;
      fail_touch = true;
    } else if (((side_mask >> lhs_prop) & 1ull) || !affine.Process(op, areas[lhs_prop].u32)) {
      fail_affine |= 1ull << op->prop_id_;
    }
  }
  if (fail_affine) {
    for (size_t i = reshape_begin; i < cut_begin; ++i) {
      auto op = spec_ops[i];
      auto aid = ctx_.RootArea(GetMeta(op)->aid);
      if (op->lhs_->nd_.dims() == op->nd_.dims() && !((fail_affine >> op->prop_id_) & 1ull)) {
        if (auto in_aid = ctx_.RootArea(GetMeta(op->lhs_)->aid); in_aid != aid) {
          ctx_.MergeArea(in_aid, aid);
        }
      } else {
        ctx_.areas_[aid].ext_opt = FALL_RESHAPE;
      }
    }
    spec_ops.resize(reshape_begin);
    return true;
  }
  spec_ops.resize(reshape_begin);
  return fail_touch ? ReshapeSpec() : false;
}

template <int64_t fill>
void PermuteDimArray(DimArray &dims, const DimArray &perm) {
  size_t P = perm.size();
  size_t N = dims.size();
  if (N < P) {
    dims.resize(P);
    for (size_t k = N; k < P; ++k) dims[k] = fill;
  }
  DimArray old_dims = dims;
  for (size_t k = 0; k < P; ++k) {
    dims[k] = old_dims[perm[k]];
  }
}

bool SpecVecBase::PermPropCheck(int prop) {
  constexpr uint64_t black_mask = 1ull << kGatherLoad | 1ull << kLoad | 1ull << kStore | 1ull << kPermute;
  for (auto obj : objects_) {
    if (obj->prop_id_ != prop) continue;
    if ((1ull << obj->obj_id_) & black_mask) {
      return false;
    }
  }
  return true;
}

void SpecVecBase::PermPropUpdate(int prop, const DimArray &perm) {
  for (auto obj : objects_) {
    if (obj->prop_id_ != prop) continue;
    if (auto ndd = obj->Ndd(); ndd != nullptr) {
      PermuteDimArray<1>(ndd->dims, perm);
    }
    if (obj->obj_id_ == ObjectType::kViewLoad) {
      PermuteDimArray<0>(static_cast<NDViewLoad *>(obj)->Stride(), perm);
    } else if (obj->obj_id_ == ObjectType::kViewStore) {
      PermuteDimArray<0>(static_cast<NDViewStore *>(obj)->Stride(), perm);
    } else {
      obj->DimChanged();
    }
  }
}

bool SpecVecBase::PermuteSpec() {
  ctx_.ResetSpec();
  auto &spec_ops = ctx_.spec_ops_;
  size_t permute_begin = spec_ops.size();
  for (auto op : objects_) {
    InitMeta(op);
    if (op->obj_id_ == ObjectType::kPermute && !op->CheckFlag(OBJ_FLAG_BROKER_AFFINED) && !GetMeta(op->lhs_)->IsCut()) {
      spec_ops.push_back(op);
      GetMeta(op->lhs_)->SetCut();
    }
  }
  size_t cut_begin = spec_ops.size();
  if (cut_begin == permute_begin) return false;
  for (size_t i = permute_begin; i < cut_begin; ++i) {
    spec_ops.push_back(spec_ops[i]->lhs_);
  }
  SplitPlan(cut_begin);
  uint64_t side_mask = 0;
  for (auto op : objects_) {
    op->prop_id_ = ctx_.RootArea(GetMeta(op)->aid);
    if (op->obj_id_ != ObjectType::kPermute) {
      op->ForInput([&side_mask, op](NDObject *in) {
        if (in->prop_id_ != op->prop_id_) {
          side_mask |= 1ull << op->prop_id_;
        }
      });
    }
  }
  bool fail = false;
  for (size_t i = permute_begin; i < cut_begin; ++i) {
    auto perm_op = static_cast<PermuteOp *>(spec_ops[i]);
    int out_prop = perm_op->prop_id_;
    int in_prop = perm_op->lhs_->prop_id_;
    bool fall_back = (out_prop == in_prop) || ((side_mask >> out_prop) & 1ull);
    if (!fall_back) {
      auto &perm = perm_op->GetNddPerm();
      if (PermPropCheck(in_prop)) {
        PermPropUpdate(in_prop, perm);
        perm_op->SetFlag(OBJ_FLAG_BROKER_AFFINED);
      } else if (PermPropCheck(out_prop)) {
        DimArray inv_perm;
        inv_perm.resize(perm.size());
        for (size_t k = 0; k < perm.size(); ++k) {
          inv_perm[perm[k]] = k;
        }
        PermPropUpdate(out_prop, inv_perm);
        perm_op->SetFlag(OBJ_FLAG_BROKER_AFFINED);
      } else {
        fall_back = true;
      }
    }
    if (fall_back) {
      auto aid = ctx_.RootArea(GetMeta(perm_op)->aid);
      ctx_.areas_[aid].ext_opt = FALL_PERMUTE;
      fail = true;
    }
  }
  spec_ops.resize(permute_begin);
  return fail;
}

namespace {
struct _SpecSwapLoad : public NDLoad {
  _SpecSwapLoad(NDAccess *store)
      : NDLoad(store->addr_.gm, store->shape_ref_, store->type_id_), store_(store) {}
  void Normalize(std::vector<NDObject *> &run_ops) override {
    ndd_.Reset(store_->nd_.dims());
  }
  void Dump(bool verbose, std::ostringstream &oss) override { oss << "SwapLoad"; }
  NDAccess *store_;
};

struct _SpecSwapViewLoad : public NDViewLoad {
  _SpecSwapViewLoad(NDAccess *store)
      : NDViewLoad(store->addr_.gm, store->shape_ref_, &stride_data_, store->type_id_), store_(store) {
    auto shape = store->shape_ref_;
    stride_data_.Resize(shape->size);
    int64_t stride = 1;
    for (int i = shape->size - 1; i >= 0; --i) {
      stride_data_[i] = stride;
      stride *= shape->data[i];
    }
  }
  void Dump(bool verbose, std::ostringstream &oss) override { oss << "SwapViewLoad"; }
  NDAccess *store_;
  ShapeWithRef stride_data_;
};

struct _ReloadCloner : public CloneHelper {
  IntArrayRef *GetClone(IntArrayRef *shape) override { return shape; }
  ScalarRef *GetClone(ScalarRef *scalar) override { return scalar; }
  NDObject *GetClone(NDObject *op) override { return op; }
  void SetClone(NDObject *op, NDObject *clone) override {}
};
}

void SpecVecBase::SplitBuild() {
  if (ctx_.stage_k_ == nullptr) {
    ctx_.stage_k_ = new StagesKernel();
  } else if (ctx_.stage_size_ == 0) {
    ctx_.stage_k_->Reset();
  }
  size_t stage_begin = ctx_.stage_size_;
  for (int aid = 0; aid < ctx_.area_size_; ++aid) {
    if (auto &area = ctx_.areas_[aid]; area.parent == aid) {
      SpecVecStage *stage;
      if (auto stage_size = ctx_.stage_size_++; stage_size < ctx_.stage_pool_.size()) {
        stage = ctx_.stage_pool_[stage_size];
        stage->Reset();
      } else {
        stage = new SpecVecStage(flags_, ctx_);
        ctx_.stage_pool_.push_back(stage);
      }
      stage->spec_k_.Reset();
      stage->spec_k_.fall_opt_ = fall_opt_ | area.ext_opt;
      area.stage = stage;
    }
  }
  for (size_t i = 0; i < load_num_; ++i) {
    auto load = static_cast<NDAccess *>(static_ops_[i]);
    auto stage = ctx_.areas_[ctx_.RootArea(GetMeta(load)->aid)].stage;
    if (load->CheckFlag(OBJ_FLAG_STAGE_IO)) {
      stage->StageLoad(load, load->obj_id_ == ObjectType::kViewLoad ? static_cast<_SpecSwapViewLoad *>(load)->store_
                                                                    : static_cast<_SpecSwapLoad *>(load)->store_);
    } else if (load->CheckFlag(OBJ_FLAG_LOAD_BIND)) {
      auto store = static_cast<NDAccess *>(load->addr_.gm);
      stage->StageLoad(load, store);
    }
  }
  for (size_t i = load_num_; i < static_ops_.size(); ++i) {
    auto store = static_ops_[i];
    auto out_aid = ctx_.RootArea(GetMeta(store)->aid);
    ASSERT(ctx_.RootArea(GetMeta(store->lhs_)->aid) == out_aid);
    auto stage = ctx_.areas_[out_aid].stage;
    if (store->obj_id_ == ObjectType::kStore) {
      GetMeta(store->lhs_)->store = static_cast<uint16_t>(stage->sstores_.size());
    }
    stage->StageStore(static_cast<NDAccess *>(store), !(store->flags_ & (OBJ_FLAG_STAGE_IO | OBJ_FLAG_STORE_TEMP)));
  }
  for (auto op : objects_) {
    auto out_aid = ctx_.RootArea(GetMeta(op)->aid);
    auto stage = ctx_.areas_[out_aid].stage;
    if (op->IsSimd()) {
        op->ForInput([this, out_aid, stage, op](NDObject *&in) {
        if (auto in_aid = ctx_.RootArea(GetMeta(in)->aid); in_aid != out_aid) {
          if (auto recent = GetMeta(in)->recent_load; recent < OpMeta::IO_END) {
            auto load = static_cast<NDAccess *>(ctx_.spec_ops_[recent]);
            if (GetMeta(load)->aid == out_aid) {
              in = load;
              return;
            }
          }
          if (in->IsLoad()) {
            _ReloadCloner cloner;
            auto clone = in->Clone(cloner);
            if (op->obj_id_ != kReshape) {
              GetMeta(in)->recent_load = ctx_.spec_ops_.size();
            }
            ctx_.spec_ops_.push_back(clone);
            clone->Normalize(stage->spec_k_.objects_);
            stage->spec_k_.SplitAppend(clone);
            stage->StageLoad(static_cast<NDAccess *>(clone), static_cast<NDAccess *>(in));
            GetMeta(clone)->aid = out_aid;
            ctx_.tracker_.Record(&in);
            in = clone;
          } else {
            auto in_stage = ctx_.areas_[in_aid].stage;
            auto store_idx = GetMeta(in)->store;
            auto store = store_idx < OpMeta::IO_END ? in_stage->sstores_[store_idx].store : nullptr;
            if (store == nullptr) {
              store = new NDStore(in);
              store->SetFlag(OBJ_FLAG_STAGE_IO);
              GetMeta(in)->store = static_cast<uint16_t>(in_stage->sstores_.size());
              ctx_.spec_ops_.push_back(store);
              store->Normalize(in_stage->spec_k_.objects_);
              in_stage->spec_k_.SplitAppend(store);
              in_stage->StageStore(store);
            }
            NDAccess *load;
            if (op->obj_id_ != kPermute) {
              load = new _SpecSwapLoad(store);
              if (op->obj_id_ != kReshape) {
                GetMeta(in)->recent_load = ctx_.spec_ops_.size();
              }
            } else {
              load = new _SpecSwapViewLoad(store);
            }
            load->SetFlag(OBJ_FLAG_STAGE_IO);
            ctx_.spec_ops_.push_back(load);
            load->Normalize(stage->spec_k_.objects_);
            stage->spec_k_.SplitAppend(load);
            stage->StageLoad(load, store);
            ctx_.tracker_.Record(&in);
            GetMeta(load)->aid = out_aid;
            in = load;
          }
        }
      });
    }
    if (op->SharedNdd() && op->nd_.data != op->lhs_->nd_.data) {
      ctx_.tracker_.Record((NDObject **)(&op->nd_.data));
      op->nd_.data = op->lhs_->nd_.data;
    }
    stage->spec_k_.SplitAppend(op);
  }
  auto stage_end = ctx_.stage_size_;
  for (size_t i = stage_begin; i < stage_end; ++i) {
    auto s = ctx_.stage_pool_[i];
    if (s->spec_k_.SpecBuild()) {
      ctx_.stage_k_->AppendStage(s);
    }
  }
}

void SpecVecBase::Dump(std::ostringstream &oss, const std::string &indent, bool rgraph) {
  if (!tile_num_) {
    tile_num_ = 1;
    VKernelS::Dump(oss, indent, rgraph);
    tile_num_ = 0;
  } else {
    VKernelS::Dump(oss, indent, rgraph);
  }
}

void SpecVecKernel::Append(NDObject *obj) {
  if (obj->obj_id_ == ObjectType::kReshape) {
    fall_opt_init_ |= FALL_RESHAPE;
    auto lhs = obj->lhs_;
    if (lhs->obj_id_ == ObjectType::kReshape) {
      obj->lhs_ = lhs->lhs_;
    } else if (lhs->IsLoad()) {
      // TODO: support load split
      obj->lhs_ = new CopyOp(lhs);
      VKernelS::Append(obj->lhs_);
    }
  } else if (obj->obj_id_ == ObjectType::kPermute) {
    if (auto lhs = obj->lhs_; lhs->IsLoad() && lhs->obj_id_ != ObjectType::kViewLoad) {
      obj->lhs_ = new CopyOp(lhs);
      VKernelS::Append(obj->lhs_);
    }
    fall_opt_init_ |= FALL_PERMUTE;
  } else if (obj->obj_id_ == ObjectType::kReduce) {
    obj->insn_ = nullptr;
  } else if (obj->rhs_ != nullptr || obj->obj_id_ == ObjectType::kBroadcastTo) {
    fall_opt_init_ |= FALL_BROADCAST;
  }
  if (obj->IsSimd()) {
    obj->ForInput([this](NDObject *&in) {
      if (in->obj_id_ == ObjectType::kReduce) {
        fall_opt_init_ |= FALL_REDUCE;
        if (auto red = static_cast<ReduceOp *>(in); !red->KeepDims()) {
          if (red->insn_ == nullptr) {
            in = new ReshapeOp(red, red->shape_ref_);
            VKernelS::Append(in);
            red->insn_ = reinterpret_cast<uint64_t *>(in);
            fall_opt_init_ |= FALL_RESHAPE;
          } else {
            in = reinterpret_cast<NDObject *>(red->insn_);
          }
        }
      }
    });
  }
  VKernelS::Append(obj);
}

void SpecVecKernel::SpecInit() {
  // dead code elim
  for (auto op : build_ops_) {
    op->reuse_dep_ = op->IsStore() ?  1 : 0;
  }
  for (auto it = build_ops_.rbegin(); it != build_ops_.rend(); ++it) {
    if (auto op = *it; op->reuse_dep_) {
      op->ForInput([](NDObject *in) { in->reuse_dep_ = 1;});
    }
  }
  size_t index = 0;
  for (auto op : build_ops_) {
    if (!op->reuse_dep_) {
      if (!op->IsSimd()) {
        auto &addr = static_cast<NDAccess *>(op)->addr_;
        addr.Update(&addr.data);
      }
      context_.spec_ops_.push_back(op);
      context_.spec_begin_++;
    } else {
      build_ops_[index++] = op;
    }
  }
  build_ops_.resize(index);
  StaticInit(build_ops_);
  if ((fall_opt_init_ & FALL_BROADCAST) && static_ops_.size() < 4) {
    fall_opt_init_ &= ~FALL_BROADCAST;
  }
  for (size_t i = 0; i < load_num_; ++i) {
    if (static_ops_[i]->CheckFlag(OBJ_FLAG_LOAD_BIND)) {
      fall_opt_init_ |= FALL_CUSTOM_SPLIT;
    }
  }
}

uint64_t SpecVecKernel::CodeGen() {
  if (static_ops_.empty()) {
    SpecInit();
  }
  context_.Reset();
  Clear();
  fall_opt_ = fall_opt_init_;
  for (auto op : build_ops_) {
    op->Normalize(objects_);
    objects_.push_back(op);
  }
  if (SpecBuild()) {
    return SpecVecBase::CodeGen();
  }
  auto ws = context_.stage_k_->CodeGen();
  code_ = std::move(context_.stage_k_->code_);
  return ws;
}

void SpecVecKernel::Dump(std::ostringstream &oss, const std::string &indent, bool rgraph) {
  if (rgraph) {
    DumpRefHelper helper(oss);
    helper.DumpGraph(indent, "spec", build_ops_);
    return;
  }
  if (context_.stage_size_) {
    context_.stage_k_->Dump(oss, indent, rgraph);
  } else {
    SpecVecBase::Dump(oss, indent, rgraph);
  }
}

void SpecVecKernel::Clone(VKernel *base, CloneHelper &helper) {
  context_.tracker_.Recover();
  static_cast<SpecVecKernel*>(base)->fall_opt_init_ = fall_opt_init_;
  VKernelS::Clone(base, helper);
}
}  // namespace dvm
