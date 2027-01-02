// vllm.cpp ORIGINAL - NemoChonk (Mistral 5 Nano) W4: the Tenstorrent forward
// arm of the registered factory.
//
// Owning row NEW-CANDIDATE-PORTS, issue ISSUE-LOCAL-01MAK08TZ29YB9WWFA6PJFCCQP.
// Spec: .agents/specs/nemochonk-nano-tt-w4-forward.md. Upstream reference:
// Mistral's vLLM fork at 16916ca8 (model.py:783-823 the trunk, :447-684 the
// block, gdp.py:1526-1573 the mixer, mlp.py:103-109 the dense FFN, moe.py:277
// and :431-452 the latent MoE).
//
// WHAT THIS IS. The device arm the registry dispatches to on a TENSTORRENT
// queue (nemochonk_registry.cpp, the ForwardKolibri1ForCausalLM dispatch
// shape). It mirrors the CPU row NemoChonkForward
// (nemochonk_forward.cpp:534-638) STAGE FOR STAGE: same stage order, same
// wide-residual read/write, same DSA serving (since the W8 FP8 arms both
// arms serve the FP8-flagged sublayers; the FP8-flagged dims without an FP8
// row format are refused BY NAME at each arm's own VT_CHECK), same readout.
//
// STAGING TABLE (the W3 recipe, extended to the whole model):
//   DEVICE where a registration exists and W1-W3 proved it: embed
//   (kEmbedding), every projection and w1/w2/up/down/lm_head (kMatmulBT - the
//   CPU Linear's [N,K]-row-major orientation IS the BT orientation, so one
//   proven GEMM entry serves them all), the q/k/v convs (kCausalConv1dFwd),
//   the recurrence (kGdpDeltaRule), the FFN activations (kClampSquareRelu -
//   this wave is the op's FIRST production callers: dense FFN, routed
//   experts, shared expert), the router selection (kSigmoidBiasTopK), the
//   whole-row norms (kRmsNorm), the routed+shared add (kAdd), the
//   routed-scale multiply (kMulScalar).
//   HOST where no registration exists, each named: the wide-residual
//   read/write scalars (no TT sigmoid registration), the decay/beta
//   derivation (f32, the GDN op-input convention, ops.h:4189), the o_norm
//   group RMS (64-wide groups at the pinned shapes; kRmsNormGatedGroup has no
//   TT registration and kRmsNorm reduces the whole row - the W3 Owed
//   carrier), and the router post-processing (renormalize the unbiased
//   sigmoid scores, the W1 arm's recipe).
//
// DTYPE CONTRACT. Mirrors the CPU arm: model dtype at the boundaries and at
// the CPU arm's rounding points (the RoundVec sites - nemochonk_forward.cpp
// :561, :575, :583, :615, :636 and after every Linear at :101), f32 recurrence
// state and f32 host-staged stages. The device tensors are f32 on the wire;
// the model-dtype rounding happens on the host copies at exactly the CPU
// store points, so at kF32 (the gated arm) the mirror is exact and at kBF16
// every value crossing a stage boundary is bf16-rounded on both arms. The one
// recorded adaptation: the MoE experts' round_clamped=true (the CPU rounds the
// clamped value BEFORE squaring at bf16, moe.py:198-199) has no device form -
// kClampSquareRelu rounds once on store - invisible at kF32, an adaptation at
// kBF16, named here rather than silent.
#pragma once

#include <cstdint>
#include <vector>

#include "vllm/model_executor/models/nemochonk_forward.h"
#include "vllm/model_executor/models/nemochonk_mtp.h"
#include "vt/device.h"

namespace vllm {

// The Tenstorrent arm: [tokens, vocab] f32 logits, NemoChonkForward's
// contract. A `*` sublayer refuses by name exactly as the CPU arm does.
// `decode_query_count` (W9 stage 3) names the step's DECODE queries — the
// last tokens of the forward, what the registry derives from
// attn_meta.num_computed_tokens_cpu (upstream's "tokens computed before this
// step" field); the FP8 KV branch serves them through the fork's decode arm
// (sparse_mqa.py:14-16, the packed rows consumed directly at S <= T), the
// prefill queries keep the stage-2 batched consumer. 0 — every existing
// direct caller — is the pure prefill, byte-identical to stage 2. The CPU arm
// has no counterpart parameter: its one consumer serves every query (the
// fork's prefill design IS the CPU arm's parity definition).
std::vector<float> ForwardNemoChonkTT(const NemoChonkConfig& config,
                                      const NemoChonkHostWeights& weights,
                                      const std::vector<int32_t>& token_ids,
                                      vt::Queue& queue,
                                      int64_t decode_query_count = 0);

// The TT arm's MTP DRAFT forward - the DENSE PREFILL form of
// NemoChonkMtpForward (the same contract, [T, H] post-mtp_norm hidden): the
// TT ops the trunk arm serves, composed stage for stage with the fork's mtp.py
// - embed (the TARGET's table) + megatron norm_e/norm_h (kRmsNorm), the Eagle
// projection (kMatmulBT over the plain operand concat; the fork's TP
// half-sharding is single-device not-implemented on both arms), the ONE
// decoder layer as the W7 DSA composition (kLayerNorm/kMatmulBT/
// kDsaIndexerLogits/kDsaTopkSelect/kReshapeAndCache/kQwen4ExpQsaGatherAttention
// over the DRAFT's own indexer + MQA weights, qkv and indexer on the SAME
// normed stream - the one-stream polarity the draft layer's fused-add residual
// gives) + the extracted MoeTT latent MoE, and the final norm. No mixer, no
// wide residual, no positions (the fork deletes them). The draft's
// fp8_kv_cache=true is refused by name (the W7 Owed FP8-KV arm; the pinned
// draft carries false).
std::vector<float> ForwardNemoChonkMtpTT(const NemoChonkConfig& config,
                                         const NemoChonkHostWeights& target,
                                         const NemoChonkMtpWeights& mtp,
                                         const std::vector<int32_t>& input_ids,
                                         const std::vector<float>& eagle_hidden,
                                         vt::Queue& queue);

}  // namespace vllm
