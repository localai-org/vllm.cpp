// kDsaSparseSdpa — the CPU reference of the packed-row sparse SDPA consumer
// (nemochonk-nano-tt-w9-device-fp8, stage 2; stage 3 adds the DECODE id).
// The TT kernel hands the same packed bytes to the pin's
// `transformer::sparse_sdpa` (the op the stage-1 probe EXECUTED on the P150);
// this kernel is what a CPU queue — and the host-provider rig's
// priority-100 forwarders — resolve instead, so both arms drive one seam.
// Stage 3 registers the SAME body under kDsaSparseSdpaDecode: the decode arm
// executes the same vendor entry at the fork's decode shape (sparse_mqa.py
// :14-16, triton_sparse_mqa_fp8_fwd — S decode queries against T staged
// rows), so one numeric model serves both op identities and the parity gate
// stays the stage-2 one. The fork decode kernel's own arithmetic (per-128
// factored dots on the raw bytes, _compute_fp8_tile) is association-only
// different on exact power-of-two scales; the pin op — and therefore this
// reference — is the contract the card runs.
//
// The reference runs the fork consumer's own math on the DECODED operands
// (sparse_mqa.py:1-11, the same recipe vllm::NemoChonkForward's fp8_ds_mla
// consumer runs), because that is the contract the stage-1 device probe
// validated: the op gathers, masks sentinels, applies the per-128 scales
// exactly (PCC 1.000000 DSA-native, the q0 uniform-average discriminator
// 0/16384), and its residual device divergence is the softmax/accumulate
// numeric profile the queued device window gates. The one rounding point the
// reference models beyond the fork's PREFILL bf16 workspace is the op's OWN
// output dtype: the pin returns BF16 rows (sparse_sdpa.hpp @ 9cca6a3e893), so
// the store is one F32ToBF16 — the same store the fork's bf16 kernel makes at
// its output.
//
// Decode contract (fp8_kv.h ComposePackedScaledFp8Row): latent[d] =
// F8E4M3ToF32(byte) * scales[d/128] over the leading v_dim columns (the V
// half; the pad latent decodes to zero through its 1.0 slots), tail[d] =
// BF16ToF32 over the trailing K_DIM - v_dim columns (the K half, already
// carried wider). The fork-mapped composition zero-fills q's latent half, so
// the full-width dot q . [latent | tail] equals the fork's q_k . K exactly
// (zero terms contribute nothing and f32 addition with exact zeros preserves
// every partial sum).

#include "vt/fp8_kv.h"
#include "vt/ops.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace vt::cpu {
namespace {

void DsaSparseSdpaKernel(Queue&, Tensor& out, const Tensor& q_states,
                         const Tensor& kv_rows, const Tensor& indices,
                         const DsaSparseSdpaArgs& args) {
  const int64_t heads = q_states.shape[0];
  const int64_t seq = q_states.shape[1];
  const int64_t k_dim = q_states.shape[2];
  const int64_t row_bytes = kv_rows.shape[1];
  const int64_t topk = indices.shape[1];
  const int64_t v_dim = args.v_dim;
  const int64_t n_scales = v_dim / 128;
  const int64_t tail_wide = k_dim - v_dim;
  const uint8_t* rows = static_cast<const uint8_t*>(kv_rows.data);
  const int32_t* idx = indices.Ptr<int32_t>();
  uint16_t* out_bits = out.Ptr<uint16_t>();

  // Per-query scratch: the selected rows decoded once (the fork consumer's
  // k_sel/v_sel buffers, nemochonk_forward.cpp:716-740), the scores, and the
  // max-subtracted softmax denominators — the fork consumer's own recipe.
  std::vector<float> k_sel(static_cast<size_t>(topk * tail_wide));
  std::vector<float> v_sel(static_cast<size_t>(topk * v_dim));
  std::vector<float> scores(static_cast<size_t>(topk));
  for (int64_t h = 0; h < heads; ++h) {
    for (int64_t t = 0; t < seq; ++t) {
      const uint16_t* q_row =
          q_states.Ptr<uint16_t>() + static_cast<size_t>((h * seq + t) * k_dim);
      int64_t n_sel = 0;
      for (int64_t j = 0; j < topk; ++j) {
        const int32_t s = idx[static_cast<size_t>(t * topk + j)];
        if (s < 0) break;  // the sentinel tail (validated contiguous upstream)
        const uint8_t* row = rows + static_cast<size_t>(s) * row_bytes;
        const float* scales = reinterpret_cast<const float*>(row + v_dim);
        const uint16_t* tail =
            reinterpret_cast<const uint16_t*>(row + v_dim + n_scales * 4);
        float* kd = k_sel.data() + static_cast<size_t>(n_sel) * tail_wide;
        float* vd = v_sel.data() + static_cast<size_t>(n_sel) * v_dim;
        for (int64_t d = 0; d < tail_wide; ++d) kd[d] = BF16ToF32(tail[d]);
        for (int64_t d = 0; d < v_dim; ++d) {
          vd[d] = F8E4M3ToF32(row[d]) * scales[d / 128];
        }
        ++n_sel;
      }
      // The MQA score: each query head scores the SHARED K with its own q,
      // exactly the fork consumer's loop (nemochonk_forward.cpp:745-756). The
      // dot walks the full K_DIM — the latent terms are q's exact zeros — so
      // the sum equals q_k . K with the fork's sequential accumulation order.
      float best = -std::numeric_limits<float>::infinity();
      for (int64_t j = 0; j < n_sel; ++j) {
        const float* kd = k_sel.data() + static_cast<size_t>(j) * tail_wide;
        float dot = 0.0F;
        for (int64_t d = 0; d < k_dim; ++d) {
          const float kv =
              d < v_dim
                  ? v_sel[static_cast<size_t>(j) * v_dim + d] * 0.0F  // latent: q is 0 there
                  : kd[d - v_dim];
          dot += BF16ToF32(q_row[d]) * kv;
        }
        const float score = dot * args.scale;
        scores[static_cast<size_t>(j)] = score;
        best = std::max(best, score);
      }
      float denom = 0.0F;
      for (int64_t j = 0; j < n_sel; ++j) {
        const float e = std::exp(scores[static_cast<size_t>(j)] - best);
        scores[static_cast<size_t>(j)] = e;
        denom += e;
      }
      // The weighted V sum per output column, f32 accumulated in visit order,
      // then the op's ONE bf16 store.
      uint16_t* dst = out_bits + static_cast<size_t>((h * seq + t) * v_dim);
      for (int64_t d = 0; d < v_dim; ++d) {
        float acc = 0.0F;
        for (int64_t j = 0; j < n_sel; ++j) {
          acc += (scores[static_cast<size_t>(j)] / denom) *
                 v_sel[static_cast<size_t>(j) * v_dim + d];
        }
        dst[d] = F32ToBF16(acc);
      }
    }
  }
}

struct Registrar {
  Registrar() {
    RegisterOp(OpId::kDsaSparseSdpa, DeviceType::kCPU,
               reinterpret_cast<void*>(static_cast<DsaSparseSdpaFn>(&DsaSparseSdpaKernel)));
    // Stage 3: the decode arm — the same kernel body, the decode-shape
    // contract lives at the wrapper (ops.cpp DsaSparseSdpaDecode).
    RegisterOp(OpId::kDsaSparseSdpaDecode, DeviceType::kCPU,
               reinterpret_cast<void*>(static_cast<DsaSparseSdpaFn>(&DsaSparseSdpaKernel)));
  }
} registrar;

}  // namespace
}  // namespace vt::cpu
