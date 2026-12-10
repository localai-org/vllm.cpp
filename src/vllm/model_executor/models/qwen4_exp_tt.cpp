// Qwen4-EXP on Tenstorrent: the W0 op-coverage refusal.
//
// See qwen4_exp_tt.h for the contract and .agents/specs/tenstorrent-qwen4-exp.md
// for the survey, the memory verdict and the wave plan. This TU holds no
// device code: it asks `vt::OpRegistered` what the backend has and refuses by
// name when something is missing. That is deliberately all W0 does -- there is
// no forward here to fake.
#include "vllm/model_executor/models/qwen4_exp_tt.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "vt/op_provider.h"

namespace vllm {

std::vector<Qwen4ExpTTOpNeed> Qwen4ExpTTRequiredOps(const Qwen4ExpParams& p) {
  std::vector<Qwen4ExpTTOpNeed> ops;
  const auto add = [&ops](vt::OpId op, const char* phase) {
    for (const Qwen4ExpTTOpNeed& e : ops) {
      if (e.op == op) return;  // the FIRST occurrence is where it is first needed
    }
    ops.push_back(Qwen4ExpTTOpNeed{op, phase});
  };

  // ─── the step prologue (qwen4_exp_forward.cpp:494, :512) ──────────────────
  add(vt::OpId::kEmbedding, "step prologue: token embedding");
  add(vt::OpId::kIndexSelect, "step prologue: hyper-connection widen");

  // ─── one pass over the layers, in the forward's own order ──────────────────
  // qwen4_exp_forward.cpp:556-786: PLE first in a PLE layer, then the attention
  // hyper-connection mix, then the mixer (GDN or QSA), then both write-backs.
  // `add` keeps the first occurrence, so this yields the exact order in which
  // the step first needs each op, not merely a set.
  const int64_t L = static_cast<int64_t>(p.layer_types.size());
  for (int64_t il = 0; il < L; ++il) {
    const bool ple = std::find(p.ple.layer_ids_zero_based.begin(),
                               p.ple.layer_ids_zero_based.end(),
                               il) != p.ple.layer_ids_zero_based.end();
    if (ple) {
      // qwen4_exp_ple_block.cpp, in call order.
      add(vt::OpId::kRmsNormGroup, "PLE block: grouped RMSNorm (:518)");
      add(vt::OpId::kBatchedMatmul, "PLE block: per-stream unflatten (:549)");
      add(vt::OpId::kQwen4ExpPleGate, "PLE block: score/value gate (:560)");
      // kMulScalar (:587) is implemented on Tenstorrent (W1), so it is no
      // longer a refusal reason.
      add(vt::OpId::kQwen4ExpPleConv, "PLE block: short convolution (:609)");
      add(vt::OpId::kAdd, "PLE block: residual add (qwen4_exp_forward.cpp:599)");
    }

    add(vt::OpId::kQwen4ExpGatedResidual,
        "layer: attention hyper-connection mix (qwen4_exp_forward.cpp:630)");

    if (p.layer_types[static_cast<size_t>(il)] ==
        Qwen4ExpLayerKind::kLinearAttention) {
      // The shared GDN block (qwen3_5.cpp::GdnBlockPaged). The TT GDN row is
      // DONE, so these are expected registered; the list keeps them so the
      // refusal names a regression rather than assuming the row's state.
      add(vt::OpId::kCausalConv1dFwd, "GDN block: causal conv (qwen3_5.cpp:5711)");
      add(vt::OpId::kCausalConv1dUpdate, "GDN block: conv state (:5751)");
      add(vt::OpId::kL2Norm, "GDN block: q/k L2 norm (:5820)");
      add(vt::OpId::kGdnPrefill, "GDN block: chunked prefill (:5955)");
      add(vt::OpId::kGdnDecode, "GDN block: decode (:5905)");
      add(vt::OpId::kGdnPostConv, "GDN block: post-conv split (:5801)");
      add(vt::OpId::kGdnStateGather, "GDN block: state gather (:5709)");
      add(vt::OpId::kGdnStateScatter, "GDN block: state scatter (:5718)");
      add(vt::OpId::kRmsNormGated, "GDN block: gated norm (:6037)");
      // kVHeadPermute (:3928) is implemented on Tenstorrent (W1). It always
      // runs on the released config (48 value heads against 16 key heads),
      // so it was the one non-GDN op in this group.
    } else {
      add(vt::OpId::kMatmulBT, "QSA block: projections (qwen4_exp_qsa_block.cpp:593)");
      add(vt::OpId::kRmsNorm, "QSA block: q/k norm (:632)");
      add(vt::OpId::kRopeFromCache, "QSA block: RoPE (:457)");
      add(vt::OpId::kQwen4ExpQsaCompress, "QSA block: KV compress (:306)");
      add(vt::OpId::kDsaIndexerLogits, "QSA block: indexer logits (:391)");
      add(vt::OpId::kDsaTopkSelect, "QSA block: top-k select (:403)");
      add(vt::OpId::kQwen4ExpQsaGatherAttention, "QSA block: sparse attention (:484)");
      add(vt::OpId::kReshapeAndCache, "QSA block: cache write (:492)");
      add(vt::OpId::kIndexCopy, "QSA block: cache index copy (:616)");
      // kAttnGateSplit (:718) is implemented on Tenstorrent (W1).
      add(vt::OpId::kSigmoidGateBf16, "QSA block: output gate (:819)");
    }

    add(vt::OpId::kQwen4ExpGatedResidualWriteBack,
        "layer: attention write-back (qwen4_exp_forward.cpp:681)");

    // The MoE block, through the shared seam (qwen4_exp_forward.cpp:770).
    add(vt::OpId::kMoeSiluMul, "MoE block: expert SwiGLU");
    add(vt::OpId::kMoeCombine, "MoE block: expert combine");
    add(vt::OpId::kSigmoidBiasTopK, "MoE block: router top-k");
    add(vt::OpId::kQwen4ExpGatedResidualWriteBack,
        "layer: MLP write-back (qwen4_exp_forward.cpp:782)");
  }

  add(vt::OpId::kQwen4ExpGatedResidual,
      "model mixer: terminal collapse (qwen4_exp_forward.cpp:812)");
  return ops;
}

const Qwen4ExpTTOpNeed* Qwen4ExpFirstMissingTTOp(
    const std::vector<Qwen4ExpTTOpNeed>& needs,
    const std::function<bool(vt::OpId)>& registered) {
  for (const Qwen4ExpTTOpNeed& n : needs) {
    if (!registered(n.op)) return &n;
  }
  return nullptr;
}

void Qwen4ExpRefuseUnlandedTenstorrent(vt::DeviceType type,
                                       const Qwen4ExpParams& p) {
  if (type != vt::DeviceType::kTENSTORRENT) return;
  const std::vector<Qwen4ExpTTOpNeed> needs = Qwen4ExpTTRequiredOps(p);
  const auto registered = [type](vt::OpId op) {
    return vt::OpRegistered(op, type);
  };
  const Qwen4ExpTTOpNeed* first = Qwen4ExpFirstMissingTTOp(needs, registered);
  if (first == nullptr) return;  // every op is there; a later wave owns the forward

  std::string msg =
      "Qwen4ExpForConditionalGeneration: the Tenstorrent arm is not landed. "
      "The first op this forward needs that the Tenstorrent backend does not "
      "register is '" +
      std::string(vt::OpName(first->op)) + "' (" + first->phase + ").";
  if (!vt::OpRegistered(vt::OpId::kMatmul, type)) {
    msg +=
        " No Tenstorrent kernels are linked in this build, so that is the "
        "first op of the whole list, not a Qwen4-specific gap.";
  }
  msg +=
      " Row BACKEND-TENSTORRENT-QWEN4-EXP; the survey and wave plan are in "
      ".agents/specs/tenstorrent-qwen4-exp.md.";
  throw std::runtime_error(msg);
}

}  // namespace vllm
