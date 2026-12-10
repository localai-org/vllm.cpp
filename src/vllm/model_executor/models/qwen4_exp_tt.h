// Qwen4-EXP on Tenstorrent: the op-coverage refusal and the ordered op list.
//
// W0 of BACKEND-TENSTORRENT-QWEN4-EXP. There is no Tenstorrent forward for this
// architecture yet, so the production entry point refuses a Tenstorrent queue BY
// NAME instead of falling through to an op lookup. The ordered list below is
// the forward's own order, and it is the single place that decides which op a
// refusal names first.
//
// The algorithm record is .agents/specs/qwen4-exp-flash-next.md; the TT port
// scope, survey and wave plan are .agents/specs/tenstorrent-qwen4-exp.md.
#pragma once

#include <functional>
#include <vector>

#include "vllm/model_executor/models/qwen4_exp.h"
#include "vt/ops.h"

namespace vllm {

// One Tenstorrent op the production forward needs, with the phase that reaches
// it. `phase` is a static string; the list is rebuilt per call and never stored.
struct Qwen4ExpTTOpNeed {
  vt::OpId op;
  const char* phase;
};

// The ops the production forward path needs AND the Tenstorrent backend still
// lacks, in the order it reaches them, with the PLE / QSA / GDN groups present
// only when the config has such a layer. An op that lands on TT (W1 and later)
// leaves the list, so the first entry is the next op a device step would miss.
// The path is the Qwen4 translation units plus the shared seams they enter (the
// GDN block, the MoE block, `dense_attn::WriteKvCache`), so a seam op is listed
// here too. Duplicate ops keep their FIRST occurrence, because that is where
// the forward first needs them.
std::vector<Qwen4ExpTTOpNeed> Qwen4ExpTTRequiredOps(const Qwen4ExpParams& p);

// The first entry whose op `registered` reports absent, or nullptr when every
// op is registered. A pure function so the ordering is testable without a
// device; `registered` is the only device-dependent input.
const Qwen4ExpTTOpNeed* Qwen4ExpFirstMissingTTOp(
    const std::vector<Qwen4ExpTTOpNeed>& needs,
    const std::function<bool(vt::OpId)>& registered);

// No-op for every device but Tenstorrent. On a Tenstorrent queue it throws a
// message naming the first missing op, the row and the spec. It never runs a
// forward and never falls back to host code.
void Qwen4ExpRefuseUnlandedTenstorrent(vt::DeviceType type,
                                      const Qwen4ExpParams& p);

}  // namespace vllm
