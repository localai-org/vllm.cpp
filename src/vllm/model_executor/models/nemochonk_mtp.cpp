// vllm.cpp ORIGINAL - NemoChonk (Mistral 5 Nano) W8: the MTP draft model.
//
// Owning row NEW-CANDIDATE-PORTS, spec
// .agents/specs/nemochonk-nano-tt-w8-mtp.md. Upstream reference: Mistral's
// vLLM fork (.agents/oracles/mistral5-vllm-fork.md) at 16916ca8 -
// vllm/models/mistral/mistral_large5/nvidia/mtp.py (the whole head:
// MistralLarge5MTPInputProjection :104-117, MistralLarge5MTPDecoderLayer
// :120-192, MistralLarge5MTPModel :195-297) and the speculator contract the
// propose loop reuses (include/vllm/v1/worker/gpu/spec_decode/mtp/
// speculator.h + autoregressive/prepare_{prefill,decode}_inputs.h).
//
// The weight LOADING half lives in nemochonk_weights.cpp beside the reader
// helpers it shares (the qwen3_5 split: *_weights.cpp loads, this file runs).
// What lives here: the draft forward (the Eagle projection, the one decoder
// layer over the draft's own KV layer, the final norm), the shared lm_head,
// the greedy depth-K propose, and the verify half through the tree's standard
// RejectionSampler.
//
// THE DRAFT LAYER'S ONE-STREAM POLARITY. The trunk's DSA mixer reads qkv off
// the PRE-norm stream and the indexer off the normed one (the wide-residual
// read pair). The draft layer has NO wide residual - one stream - so qkv and
// the indexer read the SAME normed stream (mtp.py:179: `attn_out =
// self.self_attn(normed_attn)`; sparse_mqa.py's forward defaults
// normed_hidden_states to the input it was given). The fused-add-residual
// norm pair starts a fresh residual on the first call (mtp.py:172-175:
// residual = hidden_states), the MoE shortcut reads that same pre-attention
// residual through shortcut_moe_pre_norm, and the final norm fuses
// `x + residual` (mtp.py:291-294).
#include "vllm/model_executor/models/nemochonk_mtp.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "vllm/model_executor/models/deepseek_v4_dsa.h"  // DsaIndexerWeightFold / TopkSelect
#include "vllm/model_executor/models/nemochonk_weights.h"  // NemoChonkFreeLayerExperts
#include "vllm/v1/spec_decode/rejection_sampler.h"
#include "vllm/v1/worker/gpu/spec_decode/autoregressive/prepare_decode_inputs.h"
#include "vllm/v1/worker/gpu/spec_decode/autoregressive/prepare_prefill_inputs.h"
#include "vt/dtype.h"
#include "vt/ops.h"

namespace vllm {
namespace {

// The shared numeric helpers, re-wrapped for host vectors: the PUBLIC
// mechanisms (NemoChonkLinear, NemoChonkBf16Round, NemoChonkRmsNorm,
// NemoChonkLayerNorm, NemoChonkMoeForward, NemoChonkSharedExpert) are the
// bodies; these wrappers add only the vector plumbing nemochonk_forward.cpp
// keeps file-local.

// The activation store the CPU arm makes: bf16 rounding in kBF16 (the
// upstream store), identity in kF32.
void MtpRoundVec(std::vector<float>* v, NemoChonkDType dtype) {
  if (dtype == NemoChonkDType::kF32) return;
  for (float& x : *v) x = NemoChonkBf16Round(x);
}

// out[M,N] = x[M,K] @ w[N,K]^T, rounded at the store (the vector form of the
// public NemoChonkLinear).
std::vector<float> MtpLinear(const std::vector<float>& x, const std::vector<float>& w, int64_t m,
                             int64_t k, int64_t n, NemoChonkDType dtype) {
  std::vector<float> out(static_cast<size_t>(m * n));
  NemoChonkLinear(x.data(), w.data(), out.data(), m, k, n);
  MtpRoundVec(&out, dtype);
  return out;
}

constexpr int64_t kIndexerRowBytes = 132;  // 128 E4M3 + one F32 scale

int32_t ArgmaxRow(const std::vector<float>& logits, int64_t row, int64_t vocab) {
  const size_t base = static_cast<size_t>(row * vocab);
  size_t best = base;
  for (size_t i = base + 1; i < base + static_cast<size_t>(vocab); ++i) {
    if (logits[i] > logits[best]) best = i;
  }
  return static_cast<int32_t>(best - base);
}

// One biased LayerNorm (the indexer's two) through the shared mechanism.
void DraftLayerNorm(const std::vector<float>& x, const std::vector<float>& weight,
                    const std::vector<float>& bias, int64_t rows, int64_t cols, double eps,
                    NemoChonkDType dtype, std::vector<float>* out) {
  out->resize(static_cast<size_t>(rows * cols));
  NemoChonkLayerNorm(x.data(), weight.data(), bias.data(), out->data(), rows, cols, eps, dtype);
  MtpRoundVec(out, dtype);
}

// The draft indexer's per-call stage: q/wproj for the CURRENT rows, the K rows
// written into the draft's index cache at their slots, and the score +
// selection over the cached window. Mirrors NemoChonkDsaIndexer
// (nemochonk_forward.cpp:488-583) with the K cache made explicit: a decode
// step scores its ONE query against the cached rows, which a batched
// [T, T] scorer cannot express.
void DraftIndexerStep(const NemoChonkConfig& config, const NemoChonkDsaWeights& w,
                      const std::vector<float>& x_normed, const std::vector<int32_t>& positions,
                      int64_t tokens, NemoChonkDType dtype, NemoChonkMtpDraftKv* kv,
                      std::vector<int64_t>* selection) {
  const int64_t hidden = config.dim;
  const int64_t ih = config.mtp.dsa.n_heads;
  const int64_t id = config.mtp.dsa.head_dim;
  const int64_t topk = config.mtp.dsa.topk;
  VT_CHECK(!config.mtp.dsa.fp8_kv_cache,
           "NemoChonk MTP draft: fp8_kv_cache is refused by name on the draft "
           "layer - the pinned draft carries false and the draft FP8-KV arm is "
           "the W7 Owed item");

  // indexer.py:657-662 through the draft's own indexer weights.
  std::vector<float> q_in;
  DraftLayerNorm(x_normed, w.q_input_norm, w.q_input_norm_bias, tokens, hidden, config.mtp.dsa.norm_eps,
                 dtype, &q_in);
  std::vector<float> q = MtpLinear(q_in, w.wq_b, tokens, hidden, ih * id, dtype);
  const std::vector<float> kw = MtpLinear(x_normed, w.index_wk, tokens, hidden, id, dtype);
  std::vector<float> k(static_cast<size_t>(tokens * id));
  NemoChonkLayerNorm(kw.data(), w.k_norm.data(), w.k_norm_bias.data(), k.data(), tokens, id,
                     config.mtp.dsa.norm_eps, dtype);
  const std::vector<float> wproj = MtpLinear(x_normed, w.weights_proj, tokens, hidden, ih, dtype);

  // The K rows land in the cache FIRST: the score window [0, pos] includes
  // the current rows, so they must be in the cache before scoring.
  int64_t num_keys = 0;
  for (int64_t t = 0; t < tokens; ++t) {
    const int64_t slot = positions[static_cast<size_t>(t)];
    VT_CHECK(slot >= 0 && slot < kv->max_len,
             "NemoChonk MTP draft: position out of the draft KV range");
    VT_CHECK(slot == kv->length,
             "NemoChonk MTP draft: rows must be written in slot order (slot " +
                 std::to_string(slot) + " into a cache of length " +
                 std::to_string(kv->length) + ")");
    if (kv->fp8_indexer) {
      VT_CHECK(id == 128,
               "NemoChonk MTP draft: the FP8 indexer rows pin index head_dim "
               "128 (the same 132-byte row the trunk's cache stores)");
      vt::WriteIndexerKRow(k.data() + t * id, id,
                           static_cast<float>(config.mtp.dsa.fp8_indexer_k_amax_floor),
                           &kv->index_k_rows[static_cast<size_t>(slot * kIndexerRowBytes)]);
      kv->index_k_scale[static_cast<size_t>(slot)] = vt::ReadIndexerKRowScale(
          &kv->index_k_rows[static_cast<size_t>(slot * kIndexerRowBytes)], id);
    } else {
      std::memcpy(&kv->index_k[static_cast<size_t>(slot * id)], k.data() + t * id,
                  sizeof(float) * static_cast<size_t>(id));
    }
    kv->length = slot + 1;
    num_keys = std::max(num_keys, slot + 1);
  }

  // The score, through the REGISTERED op the trunk's FP8 arm drives (the same
  // seam; the non-FP8 arm is the host reference both arms share). One matrix
  // [tokens, num_keys]; the per-query causal window is [0, pos + 1).
  std::vector<int64_t> win_start(static_cast<size_t>(tokens), 0);
  std::vector<int64_t> win_end(static_cast<size_t>(tokens));
  for (int64_t t = 0; t < tokens; ++t) {
    win_end[static_cast<size_t>(t)] =
        static_cast<int64_t>(positions[static_cast<size_t>(t)]) + 1;
  }
  std::vector<float> logits(static_cast<size_t>(tokens * num_keys), 0.0F);
  if (kv->fp8_indexer) {
    // The FP8 arm: per-(t, h) UE8M0-quantized q (the decoded-equivalent
    // contract the trunk's arm records) over the cached 132-byte rows.
    const float q_floor = static_cast<float>(config.mtp.dsa.fp8_indexer_q_amax_floor);
    std::vector<float> q_quant(static_cast<size_t>(tokens * ih * id));
    std::vector<float> q_scale(static_cast<size_t>(tokens * ih));
    std::vector<uint8_t> scratch(static_cast<size_t>(id));
    for (int64_t t = 0; t < tokens; ++t) {
      for (int64_t h = 0; h < ih; ++h) {
        const size_t base = static_cast<size_t>((t * ih + h) * id);
        vt::QuantE4m3Ue8m0Groups(q.data() + base, id, id, q_floor, scratch.data(),
                                 &q_scale[static_cast<size_t>(t * ih + h)]);
        for (int64_t d = 0; d < id; ++d) {
          q_quant[base + static_cast<size_t>(d)] =
              vt::F8E4M3ToF32(scratch[base + static_cast<size_t>(d)]);
        }
      }
    }
    std::vector<float> wproj_f32 = wproj;  // the op folds the raw weights in f32
    vt::Queue queue{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
    vt::Tensor t_lg = NemoChonkMtpHostTensor(logits.data(), vt::DType::kF32, {tokens, num_keys});
    vt::Tensor t_q = NemoChonkMtpHostTensor(q_quant.data(), vt::DType::kF32, {tokens, ih, id});
    vt::Tensor t_k = NemoChonkMtpHostTensor(kv->index_k_rows.data(), vt::DType::kI8, {num_keys, id});
    t_k.stride[0] = kIndexerRowBytes;  // the cache-row stride
    vt::Tensor t_w = NemoChonkMtpHostTensor(wproj_f32.data(), vt::DType::kF32, {tokens, ih});
    std::vector<int32_t> ws(win_start.begin(), win_start.end());
    std::vector<int32_t> we(win_end.begin(), win_end.end());
    vt::Tensor t_ws = NemoChonkMtpHostTensor(ws.data(), vt::DType::kI32, {tokens});
    vt::Tensor t_we = NemoChonkMtpHostTensor(we.data(), vt::DType::kI32, {tokens});
    vt::Tensor t_qs = NemoChonkMtpHostTensor(q_scale.data(), vt::DType::kF32, {tokens, ih});
    vt::Tensor t_ks = NemoChonkMtpHostTensor(kv->index_k_scale.data(), vt::DType::kF32, {num_keys});
    vt::DsaIndexerLogitsArgs args;
    args.softmax_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(id)));
    args.n_head_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(ih)));
    args.q_scale = &t_qs;
    args.k_scale = &t_ks;
    vt::DsaIndexerLogits(queue, t_lg, t_q, t_k, t_w, t_ws, t_we, args);
  } else {
    const std::vector<float> folded =
        deepseek_v4::DsaIndexerWeightFold(wproj, tokens, ih, id);
    // The scorer's contract is an exact [num_keys, D] key matrix; the cache is
    // sized to max_len, so the live window copies out (a decode step scores a
    // prefix of the cache).
    std::vector<float> window(kv->index_k.begin(),
                              kv->index_k.begin() + static_cast<long>(num_keys * id));
    logits = deepseek_v4::DsaIndexerLogits(q, window, folded, win_start, win_end, tokens,
                                           num_keys, ih, id);
  }
  *selection = deepseek_v4::DsaTopkSelect(logits, win_start, win_end, tokens, num_keys, topk);
}

// The draft layer's sparse-MQA consumer: qkv on the SAME normed stream the
// indexer read, the K/V rows written at their slots, the selected gather, the
// softmax-weighted V sum, wo. The trunk's consumer body
// (nemochonk_forward.cpp:632-716) with the rows gathered from the cache.
std::vector<float> DraftAttentionStep(const NemoChonkConfig& config,
                                      const NemoChonkDsaWeights& w,
                                      const std::vector<float>& x_normed,
                                      const std::vector<int32_t>& positions, int64_t tokens,
                                      NemoChonkDType dtype, NemoChonkMtpDraftKv* kv,
                                      const std::vector<int64_t>& selection) {
  const int64_t hidden = config.dim;
  const int64_t heads = config.n_heads;
  const int64_t hd = config.head_dim;
  const int64_t topk = config.mtp.dsa.topk;

  const std::vector<float> qkv = MtpLinear(x_normed, w.wq, tokens, hidden, heads * hd, dtype);
  std::vector<float> key = MtpLinear(x_normed, w.wk, tokens, hidden, hd, dtype);
  std::vector<float> value = MtpLinear(x_normed, w.wv, tokens, hidden, hd, dtype);
  for (int64_t t = 0; t < tokens; ++t) {
    const int64_t slot = positions[static_cast<size_t>(t)];
    std::memcpy(&kv->k[static_cast<size_t>(slot * hd)], key.data() + t * hd,
                sizeof(float) * static_cast<size_t>(hd));
    std::memcpy(&kv->v[static_cast<size_t>(slot * hd)], value.data() + t * hd,
                sizeof(float) * static_cast<size_t>(hd));
  }

  const float scale = 1.0F / std::sqrt(static_cast<float>(hd));  // sparse_mqa.py:737,:757
  std::vector<float> attn(static_cast<size_t>(tokens * heads * hd), 0.0F);
  std::vector<float> scores(static_cast<size_t>(topk));
  std::vector<float> k_sel, v_sel;
  std::vector<int64_t> sel;
  sel.reserve(static_cast<size_t>(topk));
  for (int64_t t = 0; t < tokens; ++t) {
    sel.clear();
    for (int64_t j = 0; j < topk; ++j) {
      const int64_t s = selection[static_cast<size_t>(t * topk + j)];
      if (s < 0) continue;
      VT_CHECK(s <= positions[static_cast<size_t>(t)],
               "NemoChonk MTP draft: the indexer selected key " + std::to_string(s) +
                   " for query at slot " + std::to_string(positions[static_cast<size_t>(t)]) +
                   ", which is not causal");
      sel.push_back(s);
    }
    VT_CHECK(!sel.empty(),
             "NemoChonk MTP draft: the query selected no keys at all - a "
             "token that attends to nothing produces a NaN softmax");
    const size_t n_sel = sel.size();
    k_sel.resize(n_sel * static_cast<size_t>(hd));
    v_sel.resize(n_sel * static_cast<size_t>(hd));
    for (size_t j = 0; j < n_sel; ++j) {
      const int64_t s = sel[j];
      std::memcpy(&k_sel[j * static_cast<size_t>(hd)], &kv->k[static_cast<size_t>(s * hd)],
                  sizeof(float) * static_cast<size_t>(hd));
      std::memcpy(&v_sel[j * static_cast<size_t>(hd)], &kv->v[static_cast<size_t>(s * hd)],
                  sizeof(float) * static_cast<size_t>(hd));
    }
    // The per-head softmax over the selected set (the trunk consumer's loop,
    // nemochonk_forward.cpp:687-713 - the same summation order).
    for (int64_t h = 0; h < heads; ++h) {
      const float* q_head = &qkv[static_cast<size_t>((t * heads + h) * hd)];
      float best = -std::numeric_limits<float>::infinity();
      for (int64_t j = 0; j < static_cast<int64_t>(n_sel); ++j) {
        const float* k_row = &k_sel[static_cast<size_t>(j) * static_cast<size_t>(hd)];
        float dot = 0.0F;
        for (int64_t d = 0; d < hd; ++d) dot += q_head[d] * k_row[d];
        scores[static_cast<size_t>(j)] = dot * scale;
        best = std::max(best, scores[static_cast<size_t>(j)]);
      }
      float denom = 0.0F;
      for (int64_t j = 0; j < static_cast<int64_t>(n_sel); ++j) {
        const float e = std::exp(scores[static_cast<size_t>(j)] - best);
        scores[static_cast<size_t>(j)] = e;
        denom += e;
      }
      float* out_row = &attn[static_cast<size_t>((t * heads + h) * hd)];
      for (int64_t j = 0; j < static_cast<int64_t>(n_sel); ++j) {
        const float* v_row = &v_sel[static_cast<size_t>(j) * static_cast<size_t>(hd)];
        const float p = scores[static_cast<size_t>(j)] / denom;
        for (int64_t d = 0; d < hd; ++d) out_row[d] += p * v_row[d];
      }
    }
  }
  MtpRoundVec(&attn, dtype);  // the attn_output store upstream makes
  return MtpLinear(attn, w.wo, tokens, heads * hd, hidden, dtype);
}

}  // namespace

// The host-tensor view the FP8 indexer score drives the REGISTERED op through,
// and the verify half wraps its expanded logits in to drive the registered
// RejectionSampler over a CPU queue (the same bridge nemochonk_forward.cpp:54-67
// builds; a second copy because that one is file-local, and this is the op's
// calling convention, not a numeric path).
vt::Tensor NemoChonkMtpHostTensor(void* data, vt::DType dtype,
                                  const std::vector<int64_t>& shape) {
  vt::Tensor t;
  t.data = data;
  t.dtype = dtype;
  t.device = vt::Device{vt::DeviceType::kCPU, 0};
  t.rank = static_cast<int>(shape.size());
  int64_t stride = 1;
  for (int i = t.rank - 1; i >= 0; --i) {
    t.shape[i] = shape[static_cast<size_t>(i)];
    t.stride[i] = stride;
    stride *= shape[static_cast<size_t>(i)];
  }
  return t;
}

void NemoChonkMtpDraftKvReset(NemoChonkMtpDraftKv* kv, const NemoChonkConfig& config,
                              int64_t max_len) {
  VT_CHECK(kv != nullptr && max_len > 0, "NemoChonk MTP draft: a KV store needs a length");
  kv->max_len = max_len;
  kv->head_dim = config.head_dim;
  kv->index_head_dim = config.mtp.dsa.head_dim;
  kv->fp8_indexer = config.mtp.dsa.fp8_indexer;
  kv->k.assign(static_cast<size_t>(max_len * config.head_dim), 0.0F);
  kv->v.assign(static_cast<size_t>(max_len * config.head_dim), 0.0F);
  if (kv->fp8_indexer) {
    kv->index_k.clear();
    kv->index_k.assign(static_cast<size_t>(max_len * config.mtp.dsa.head_dim), 0.0F);
    kv->index_k_rows.assign(static_cast<size_t>(max_len * kIndexerRowBytes), 0u);
    kv->index_k_scale.assign(static_cast<size_t>(max_len), 0.0F);
  } else {
    kv->index_k_rows.clear();
    kv->index_k_scale.clear();
    kv->index_k.assign(static_cast<size_t>(max_len * config.mtp.dsa.head_dim), 0.0F);
  }
  kv->length = 0;
}

void NemoChonkMtpDraftKvRollback(int64_t length, NemoChonkMtpDraftKv* kv) {
  VT_CHECK(kv != nullptr, "NemoChonk MTP draft: null KV store");
  VT_CHECK(length >= 0 && length <= kv->length,
           "NemoChonk MTP draft: the rollback length " + std::to_string(length) +
               " is not a prefix of the cache's " + std::to_string(kv->length) + " rows");
  kv->length = length;  // the rows past it are dead; the next propose rewrites
}

void NemoChonkValidateMtpWeights(const NemoChonkConfig& config, const NemoChonkMtpWeights& mtp,
                                 const NemoChonkHostWeights& target) {
  VT_CHECK(mtp.materialized,
           "NemoChonk MTP draft: the draft weights are not materialized (the "
           "loader never ran). Refused by name rather than computing on zeros "
           "- row NEW-CANDIDATE-PORTS.");
  VT_CHECK(target.materialized,
           "NemoChonk MTP draft: the target weights are not materialized - "
           "the draft shares the target's embed_tokens and lm_head");
  const int64_t hidden = config.dim;
  const auto need = [&](const std::vector<float>& v, int64_t rows, int64_t cols, const char* what) {
    VT_CHECK(static_cast<int64_t>(v.size()) == rows * cols,
             std::string("NemoChonk MTP draft: ") + what + " is not [" +
                 std::to_string(rows) + ", " + std::to_string(cols) + "]");
  };
  need(mtp.eagle_linear, hidden, 2 * hidden, "mtp_linear (the Eagle projection)");
  need(mtp.norm, hidden, 1, "mtp_norm");
  const bool megatron = config.mtp.norm_strategy == "megatron";
  if (megatron) {
    need(mtp.norm_e, hidden, 1, "mtp_norm_e");
    need(mtp.norm_h, hidden, 1, "mtp_norm_h");
  }
  need(mtp.layer_attn_norm, hidden, 1, "the draft layer's attention_norm");
  need(mtp.layer_ffn_norm, hidden, 1, "the draft layer's ffn_norm");
  need(mtp.layer_shortcut_norm, hidden, 1, "the draft layer's shortcut_moe_pre_norm");
  const NemoChonkDsaWeights& d = mtp.layer_dsa;
  need(d.q_input_norm, hidden, 1, "the draft indexer's q_input_norm");
  need(d.q_input_norm_bias, hidden, 1, "the draft indexer's q_input_norm bias");
  need(d.k_norm, config.mtp.dsa.head_dim, 1, "the draft indexer's k_norm");
  need(d.k_norm_bias, config.mtp.dsa.head_dim, 1, "the draft indexer's k_norm bias");
  need(d.wq_b, config.mtp.dsa.n_heads * config.mtp.dsa.head_dim, hidden,
       "the draft indexer's wq_b");
  need(d.index_wk, config.mtp.dsa.head_dim, hidden, "the draft indexer's wk");
  need(d.weights_proj, config.mtp.dsa.n_heads, hidden, "the draft indexer's weights_proj");
  need(d.wq, config.n_heads * config.head_dim, hidden, "the draft layer's wq");
  need(d.wk, config.head_dim, hidden, "the draft layer's wk");
  need(d.wv, config.head_dim, hidden, "the draft layer's wv");
  need(d.wo, hidden, config.n_heads * config.head_dim, "the draft layer's wo");
  const NemoChonkMoEWeights& moe = mtp.layer_moe;
  need(moe.gate, config.moe.num_experts, hidden, "the draft MoE's gate");
  need(moe.down, config.moe.expert_latent_dim, hidden, "the draft MoE's down proj");
  need(moe.norm, config.moe.expert_latent_dim, 1, "the draft MoE's routed_expert_norm");
  need(moe.up, hidden, config.moe.expert_latent_dim, "the draft MoE's up proj");
  need(moe.shared_w1, config.moe.expert_hidden_dim * config.moe.num_shared_experts, hidden,
       "the draft MoE's shared_w1");
  need(moe.shared_w2, hidden, config.moe.expert_hidden_dim * config.moe.num_shared_experts,
       "the draft MoE's shared_w2");
  VT_CHECK(static_cast<int64_t>(moe.experts.size()) == config.moe.num_experts,
           "NemoChonk MTP draft: the draft MoE's routed experts are not "
           "materialized (a deferred load must call load_mtp_experts first)");
  need(target.embed, config.vocab_size, hidden, "the target's embed_tokens");
  need(target.output, config.vocab_size, hidden, "the target's lm_head (output)");
}

std::vector<float> NemoChonkMtpForwardStep(const NemoChonkConfig& config,
                                           const NemoChonkMtpWeights& mtp,
                                           const NemoChonkHostWeights& target,
                                           const std::vector<int32_t>& input_ids,
                                           const std::vector<int32_t>& positions,
                                           const std::vector<float>& eagle_hidden,
                                           NemoChonkMtpDraftKv* kv) {
  NemoChonkValidateMtpWeights(config, mtp, target);
  const int64_t tokens = static_cast<int64_t>(input_ids.size());
  VT_CHECK(tokens > 0, "NemoChonk MTP draft: empty token batch");
  VT_CHECK(static_cast<int64_t>(positions.size()) == tokens,
           "NemoChonk MTP draft: positions must name every token");
  VT_CHECK(static_cast<int64_t>(eagle_hidden.size()) == tokens * config.dim,
           "NemoChonk MTP draft: the Eagle hidden input must carry one row per "
           "token");
  const int64_t hidden = config.dim;
  const int64_t vocab = config.vocab_size;
  const NemoChonkDType dtype = target.dtype;

  // mtp.py:276-283: embed the input ids (the TARGET's table), the megatron
  // norm_e on the embeddings and norm_h on the hidden half; positions are
  // DELETED - the head carries no positional state of its own (mtp.py:275).
  std::vector<float> embedded(static_cast<size_t>(tokens * hidden));
  for (int64_t t = 0; t < tokens; ++t) {
    const int64_t id = input_ids[static_cast<size_t>(t)];
    VT_CHECK(id >= 0 && id < vocab, "NemoChonk MTP draft: token id out of range");
    std::memcpy(embedded.data() + t * hidden, target.embed.data() + id * hidden,
                sizeof(float) * static_cast<size_t>(hidden));
  }
  std::vector<float> normed_e = embedded;
  std::vector<float> normed_h = eagle_hidden;
  if (config.mtp.norm_strategy == "megatron") {
    NemoChonkRmsNorm(embedded.data(), mtp.norm_e.data(), normed_e.data(), tokens, hidden,
                     config.norm_eps);
    NemoChonkRmsNorm(eagle_hidden.data(), mtp.norm_h.data(), normed_h.data(), tokens, hidden,
                     config.norm_eps);
    MtpRoundVec(&normed_e, dtype);
    MtpRoundVec(&normed_h, dtype);
  }

  // mtp.py:104-117 + :235-243: concat the two halves and project [H, 2H] -> H,
  // bias-free. On a single device the concat is a plain operand concat; the
  // fork's TP half-sharding (_shard_eagle_inputs, mtp.py:82-101) is recorded
  // NOT-IMPLEMENTED - vllm.cpp's NemoChonk arms are single-device.
  // The per-ROW concat: row t is [normed_e[t] | normed_h[t]] (a flat block
  // memcpy would lay the two halves out as two token blocks, scrambling the
  // rows the projection reads).
  std::vector<float> concat(static_cast<size_t>(tokens * 2 * hidden));
  for (int64_t t = 0; t < tokens; ++t) {
    std::memcpy(concat.data() + static_cast<size_t>(t * 2 * hidden),
                normed_e.data() + static_cast<size_t>(t * hidden),
                sizeof(float) * static_cast<size_t>(hidden));
    std::memcpy(concat.data() + static_cast<size_t>(t * 2 * hidden + hidden),
                normed_h.data() + static_cast<size_t>(t * hidden),
                sizeof(float) * static_cast<size_t>(hidden));
  }
  std::vector<float> x = MtpLinear(concat, mtp.eagle_linear, tokens, 2 * hidden, hidden, dtype);

  // mtp.py:167-192, the ONE decoder layer (n_layers is 1; a second layer's
  // tensor is refused at load). First call: residual = x, a fresh residual.
  std::vector<float> residual = x;
  std::vector<float> normed_attn(static_cast<size_t>(tokens * hidden));
  NemoChonkRmsNorm(x.data(), mtp.layer_attn_norm.data(), normed_attn.data(), tokens, hidden,
                   config.norm_eps);
  MtpRoundVec(&normed_attn, dtype);

  // The indexer reads the SAME normed stream the qkv projection reads
  // (mtp.py:179 passes one argument; sparse_mqa.py defaults the indexer input
  // to it), and its K rows land in the draft's index cache.
  std::vector<int64_t> selection;
  DraftIndexerStep(config, mtp.layer_dsa, normed_attn, positions, tokens, dtype, kv, &selection);
  const std::vector<float> attn_out = DraftAttentionStep(config, mtp.layer_dsa, normed_attn,
                                                         positions, tokens, dtype, kv,
                                                         selection);

  // post_attention_layernorm's fused add: residual = attn_out + residual, and
  // the FFN reads the RMSNorm of that sum (mtp.py:181).
  std::vector<float> r2(static_cast<size_t>(tokens * hidden));
  for (size_t i = 0; i < r2.size(); ++i) r2[i] = attn_out[i] + residual[i];
  MtpRoundVec(&r2, dtype);
  std::vector<float> normed_ffn(static_cast<size_t>(tokens * hidden));
  NemoChonkRmsNorm(r2.data(), mtp.layer_ffn_norm.data(), normed_ffn.data(), tokens, hidden,
                   config.norm_eps);
  MtpRoundVec(&normed_ffn, dtype);

  // mtp.py:183-190 with latent_moe_shortcut: the router and the routed-latent
  // down projection read shortcut_moe_pre_norm(shortcut_in) where shortcut_in
  // is the PRE-attention residual (mtp.py:177 - captured before the fused add
  // updates it), and the shared experts read the FFN-normed stream. The
  // routed + shared compose is the trunk's NemoChonkMoeForward /
  // NemoChonkSharedExpert pair over a block view of the draft's MoE store.
  std::vector<float> routed_in(static_cast<size_t>(tokens * hidden));
  NemoChonkRmsNorm(residual.data(), mtp.layer_shortcut_norm.data(), routed_in.data(), tokens,
                   hidden, config.norm_eps);
  MtpRoundVec(&routed_in, dtype);
  NemoChonkBlockWeights view;
  view.moe = mtp.layer_moe;
  const bool streaming = mtp.load_mtp_experts != nullptr;
  if (streaming) {
    mtp.load_mtp_experts(const_cast<NemoChonkMoEWeights&>(mtp.layer_moe));
  }
  std::vector<float> routed = NemoChonkMoeForward(config, view, routed_in, tokens, dtype);
  if (streaming) {
    NemoChonkFreeLayerExperts(&const_cast<NemoChonkMoEWeights&>(mtp.layer_moe));
  }
  std::vector<float> shared = NemoChonkSharedExpert(config, view.moe, normed_ffn, tokens, dtype);
  std::vector<float> ffn_out(routed.size());
  for (size_t i = 0; i < ffn_out.size(); ++i) ffn_out[i] = routed[i] + shared[i];
  MtpRoundVec(&ffn_out, dtype);

  // mtp.py:291-294: the final norm fuses x + residual (residual is r2 here -
  // one layer ran, so the fused form is live).
  std::vector<float> fused(static_cast<size_t>(tokens * hidden));
  for (size_t i = 0; i < fused.size(); ++i) fused[i] = ffn_out[i] + r2[i];
  MtpRoundVec(&fused, dtype);
  std::vector<float> out(static_cast<size_t>(tokens * hidden));
  NemoChonkRmsNorm(fused.data(), mtp.norm.data(), out.data(), tokens, hidden, config.norm_eps);
  MtpRoundVec(&out, dtype);
  return out;
}

std::vector<float> NemoChonkMtpForward(const NemoChonkConfig& config,
                                       const NemoChonkMtpWeights& mtp,
                                       const NemoChonkHostWeights& target,
                                       const std::vector<int32_t>& input_ids,
                                       const std::vector<float>& eagle_hidden) {
  // The DENSE prefill form: a fresh KV over slots [0, T). The rows a query at
  // slot t attends are exactly the rows already written - the paged==dense
  // anchor the KV form is gated against.
  NemoChonkMtpDraftKv kv;
  NemoChonkMtpDraftKvReset(&kv, config, static_cast<int64_t>(input_ids.size()));
  std::vector<int32_t> positions(input_ids.size());
  for (size_t i = 0; i < positions.size(); ++i) {
    positions[i] = static_cast<int32_t>(i);
  }
  return NemoChonkMtpForwardStep(config, mtp, target, input_ids, positions, eagle_hidden, &kv);
}

std::vector<float> NemoChonkMtpLogits(const NemoChonkConfig& config,
                                      const NemoChonkHostWeights& target,
                                      const std::vector<float>& hidden) {
  const int64_t tokens = static_cast<int64_t>(hidden.size()) / config.dim;
  VT_CHECK(tokens > 0 && hidden.size() == static_cast<size_t>(tokens * config.dim),
           "NemoChonk MTP draft: the hidden states are not [T, hidden]");
  // The shared lm_head (the target's `output`); soft_cap is None at the pin
  // (softmax_tanh_gating null), so the plain matmul is the fork's logits path.
  return MtpLinear(hidden, target.output, tokens, config.dim, config.vocab_size,
                   NemoChonkDType::kF32);
}

NemoChonkMtpProposal NemoChonkMtpProposeDrafts(const NemoChonkConfig& config,
                                               const NemoChonkMtpWeights& mtp,
                                               const NemoChonkHostWeights& target,
                                               const std::vector<int32_t>& verify_ids,
                                               const std::vector<float>& target_hidden,
                                               int32_t last_sampled, int num_sampled,
                                               int num_rejected, int depth,
                                               NemoChonkMtpDraftKv* draft_kv) {
  VT_CHECK(depth >= 1, "NemoChonk MTP propose: depth must be >= 1");
  VT_CHECK(!verify_ids.empty(), "NemoChonk MTP propose: an empty verify batch");
  const int64_t T = static_cast<int64_t>(verify_ids.size());
  VT_CHECK(static_cast<int64_t>(target_hidden.size()) == T * config.dim,
           "NemoChonk MTP propose: the target hidden must carry one row per "
           "verify token");
  VT_CHECK(num_sampled >= 1 && num_rejected >= 0,
           "NemoChonk MTP propose: the sampler counts are out of range");
  const int64_t hidden = config.dim;
  const int64_t max_model_len = config.max_position_embeddings;

  // The prefill's shift-splice, through the contract's own kernel
  // (prepare_prefill_inputs): the verify span shifts left one and the
  // just-sampled token is spliced into the freed last slot, at the TARGET's
  // positions unchanged. One request; the batch form rides the runner wave.
  std::vector<int64_t> verify_positions(static_cast<size_t>(T));
  for (int64_t i = 0; i < T; ++i) verify_positions[static_cast<size_t>(i)] = i;
  const v1::SpecPrefillInputs spi = v1::prepare_prefill_inputs(
      verify_ids, verify_positions, /*target_query_start_loc=*/{0, static_cast<int32_t>(T)},
      /*target_seq_lens=*/{static_cast<int32_t>(T)}, /*idx_mapping=*/{0},
      /*last_sampled=*/{last_sampled}, /*next_prefill_tokens=*/{last_sampled},
      /*num_sampled=*/{num_sampled}, /*num_rejected=*/{num_rejected}, /*max_num_reqs=*/1);
  const int64_t query_len = T - num_rejected;
  VT_CHECK(query_len >= 1, "NemoChonk MTP propose: the spliced span is empty");

  // The one paged draft prefill (the speculator's :332-370), over the spliced
  // span's live rows. The draft KV is REWRITTEN from slot 0: the spliced span
  // covers the whole accepted prefix, and a row's projections are a pure
  // function of (token, position, Eagle hidden), so the rewrite is
  // byte-identical to the rows a rollback kept - and the dead rows a rejected
  // depth left are overwritten rather than read.
  NemoChonkMtpDraftKvRollback(0, draft_kv);
  std::vector<int32_t> ids(spi.input_ids.begin(), spi.input_ids.begin() + query_len);
  std::vector<int32_t> pos(static_cast<size_t>(query_len));
  for (int64_t i = 0; i < query_len; ++i) {
    pos[static_cast<size_t>(i)] = static_cast<int32_t>(spi.positions[static_cast<size_t>(i)]);
  }
  std::vector<float> eh(target_hidden.begin(),
                        target_hidden.begin() + query_len * static_cast<size_t>(hidden));
  std::vector<float> prefill_hidden =
      NemoChonkMtpForwardStep(config, mtp, target, ids, pos, eh, draft_kv);
  const std::vector<float> prefill_logits = NemoChonkMtpLogits(config, target, prefill_hidden);

  NemoChonkMtpProposal result;
  // The greedy draft pick over the sampled row (the last_token_index),
  // spec_decode/speculator.py:276-280's host form. The soft-cap is None at
  // the pin, so this argmax IS the fork's draft sample.
  const int32_t step0 =
      ArgmaxRow(prefill_logits, query_len - 1, config.vocab_size);
  result.draft_tokens.push_back(step0);
  if (depth == 1) {
    // The k=1 EARLY EXIT (autoregressive/speculator.py:238-240): one forward,
    // one argmax, no decode state and no second gather.
    return result;
  }

  // The decode entry state (:242-251), through the contract's own kernel.
  v1::SpecDecodeInputs inputs =
      v1::prepare_decode_inputs({step0}, {static_cast<int32_t>(T)}, {num_rejected},
                            {pos[static_cast<size_t>(query_len - 1)]},
                            static_cast<int>(max_model_len));

  // :367-371 - the drafter's own hidden at the SAMPLED row becomes the next
  // forward's hidden input. The host gather: one row copy.
  std::vector<float> carry(prefill_hidden.end() - static_cast<long>(hidden), prefill_hidden.end());

  std::vector<int32_t> drafts(static_cast<size_t>(depth), 0);
  drafts[0] = step0;
  for (int step = 1; step < depth; ++step) {
    // :434-441 - one draft decode forward over ONE token, at the slot the
    // contract advanced to, reading the draft's own KV layer.
    std::vector<float> decode_hidden = NemoChonkMtpForwardStep(
        config, mtp, target, inputs.input_ids, inputs.positions, carry, draft_kv);
    result.num_draft_decode_forwards += 1;  // counted AFTER the forward returns
    const std::vector<float> logits = NemoChonkMtpLogits(config, target, decode_hidden);
    const int32_t drafted = ArgmaxRow(logits, 0, config.vocab_size);
    // :460-471 - record the step and feed it forward.
    const bool more = v1::update_draft_inputs({drafted}, step, depth, drafts, inputs,
                                              static_cast<int>(max_model_len));
    carry = std::move(decode_hidden);
    if (!more) break;
  }
  result.draft_tokens = std::move(drafts);
  return result;
}

NemoChonkMtpVerifyResult NemoChonkMtpVerify(
    const NemoChonkConfig& config, const NemoChonkHostWeights& target,
    const std::vector<int32_t>& prefix_ids, const std::vector<int32_t>& draft_tokens,
    const std::vector<float>& verify_logits, const std::vector<float>& verify_hidden) {
  // The accept walk over the VERIFY step's own forward outputs - the same
  // forward the caller ran (the registry loop passes its registered forward's
  // logits + hidden tap). This function OWNS the slicing and the sampler; the
  // caller never re-derives an accept decision.
  (void)target;  // the shared lm_head already ran; the rows are expanded
  const int64_t P = static_cast<int64_t>(prefix_ids.size());
  const int64_t k = static_cast<int64_t>(draft_tokens.size());
  VT_CHECK(P >= 1, "NemoChonk MTP verify: an empty prefix");
  const int64_t vocab = config.vocab_size;
  const int64_t batch = P + k;
  VT_CHECK(verify_logits.size() == static_cast<size_t>(batch * vocab),
           "NemoChonk MTP verify: the verify logits are not [batch, vocab]");
  VT_CHECK(verify_hidden.size() == static_cast<size_t>(batch * config.dim),
           "NemoChonk MTP verify: the verify hidden is not [batch, hidden]");

  // The EXPANDED verify rows the sampler reads: rows [P-1, P+k) - the last
  // prefix row (the sampler never compares it) plus the k draft positions.
  std::vector<float> expanded(static_cast<size_t>((k + 1) * vocab));
  for (int64_t r = 0; r <= k; ++r) {
    std::memcpy(expanded.data() + static_cast<size_t>(r * vocab),
                verify_logits.data() + static_cast<size_t>((P - 1 + r) * vocab),
                sizeof(float) * static_cast<size_t>(vocab));
  }

  // draft_sampled[r][i+1] holds the i-th draft id; row 0 holds the previous
  // token and is never compared (rejection_sampler.h's contract).
  std::vector<int32_t> draft_sampled(static_cast<size_t>(k + 1));
  draft_sampled[0] = prefix_ids[static_cast<size_t>(P - 1)];
  for (int64_t i = 0; i < k; ++i) {
    draft_sampled[static_cast<size_t>(i + 1)] = draft_tokens[static_cast<size_t>(i)];
  }
  const std::vector<int32_t> cu_num_logits = {0, static_cast<int32_t>(k + 1)};

  vt::Queue queue{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
  vt::Tensor logits_tensor =
      NemoChonkMtpHostTensor(expanded.data(), vt::DType::kF32, {k + 1, vocab});
  const v1::RejectionSampler sampler(static_cast<int>(k));
  NemoChonkMtpVerifyResult out;
  out.sampler = sampler.forward(queue, logits_tensor, draft_sampled, cu_num_logits);
  out.verify_logits = std::move(expanded);
  out.verify_hidden = verify_hidden;
  return out;
}

}  // namespace vllm
