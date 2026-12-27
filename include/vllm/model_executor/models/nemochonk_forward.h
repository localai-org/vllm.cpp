// vllm.cpp ORIGINAL - NemoChonk (Mistral 5 Nano) W1: the text-only CPU
// reference forward and its independently gateable mechanisms.
//
// Owning row NEW-CANDIDATE-PORTS, issue ISSUE-LOCAL-01MA3MHP2TKAS0MR48QRSSS2Q1.
// Upstream reference: Mistral's vLLM fork (.agents/oracles/mistral5-vllm-fork.md)
// at 16916ca8 - vllm/models/mistral/mistral_large5/nvidia/{model,wide_residual,
// mlp,moe,gdp}.py - plus the vendored FLA gated delta rule the GDP runs through.
// Spec: .agents/specs/nemochonk-nano-w1-cpu-text-forward.md.
//
// WHAT THIS IS. The host (CPU) arm: a real forward over plain f32 buffers so
// every mechanism is gateable before any GPU or the real checkpoint is
// involved. It reads the W0 NemoChonkConfig. It is NOT the weight loader
// (nemochonk_weights.h), NOT paged/decode, NOT MTP or the vision tower
// (refused by name), and it makes no speed claim. DSA (`*`) mixers are served
// since the W7 wave (the indexer + sparse MQA, nemochonk_forward.h's DSA
// section); the TT arm refuses them until its stage-2 gates.
//
// DTYPE POLARITY. vLLM resolves ONE model dtype and every layer inherits it;
// the released checkpoint is bf16. `NemoChonkDType` carries that explicitly.
// In kBF16 the activation of each op is rounded to bf16 (the upstream store)
// while every accumulation stays f32 (FLA loads bf16 to f32; RMSNormGated
// computes in f32). kF32 is the exactness reference the gate compares against
// a double transcription - a bf16 store absorbs reduction-order defects.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "vllm/model_executor/models/nemochonk.h"

namespace vllm {

// The activation/memory dtype of the host reference. The weights are held f32
// with bf16 rounding applied at load; this controls the ACTIVATION store.
enum class NemoChonkDType : uint8_t { kF32, kBF16 };

// One wide-residual connection. `write_logit`/`retention_logit` are empty for a
// READ-ONLY reader (the shortcut reader and the final readout).
struct NemoChonkWideResidual {
  std::vector<float> read_logit;       // [num_streams]
  std::vector<float> write_logit;      // [num_streams]
  std::vector<float> retention_logit;  // [num_streams]
};

struct NemoChonkExpertWeights {
  std::vector<float> w1;  // [expert_hidden, latent]
  std::vector<float> w2;  // [latent, expert_hidden]
};

struct NemoChonkMoEWeights {
  std::vector<float> gate;         // [num_experts, hidden]
  // [num_experts]. A config whose `moe.use_load_balancing_bias` is false has
  // no such parameter in the fork (moe.py:314-318): the forward does not
  // require the weight, and the router reads none of what the loader filled.
  std::vector<float> router_bias;
  std::vector<NemoChonkExpertWeights> experts;
  std::vector<float> down;       // [latent, hidden]
  std::vector<float> norm;       // [latent]
  std::vector<float> up;         // [hidden, latent]
  std::vector<float> shared_w1;  // [shared_hidden, hidden]
  std::vector<float> shared_w2;  // [hidden, shared_hidden]
};

struct NemoChonkGdpWeights {
  std::vector<float> wq;       // [q_heads*qk_dim, hidden]
  std::vector<float> wk;       // [q_heads*householder*qk_dim, hidden]
  std::vector<float> wv;       // [v_heads*householder*v_dim, hidden]
  std::vector<float> wo_gate;  // [v_heads*v_dim, hidden]
  std::vector<float> wo;       // [hidden, v_heads*v_dim]
  std::vector<float> q_conv;   // [q_heads*qk_dim, conv_kernel]
  std::vector<float> k_conv;   // [q_heads*householder*qk_dim, conv_kernel]
  std::vector<float> v_conv;   // [v_heads*householder*v_dim, conv_kernel]
  std::vector<float> w_decay;  // [v_heads, hidden]
  std::vector<float> w_beta;   // [v_heads*householder, hidden]
  std::vector<float> a_log;    // [v_heads] f32 upstream
  std::vector<float> dt_bias;  // [v_heads] f32 upstream
  std::vector<float> o_norm;   // [v_heads*v_dim]
};

struct NemoChonkDsaWeights {
  // The indexer (indexer.py:570-632): two biased LayerNorms, the q projection
  // into index_n_heads x index_head_dim heads, the merged wk_weights_proj the
  // checkpoint splits into `indexer.wk.weight` [index_head_dim, hidden] and
  // `weights_proj.weight` [index_n_heads, hidden]. F32 upstream: wq_b.qscale_weight.
  std::vector<float> q_input_norm;       // [hidden] (indexer.q_input_norm.weight)
  std::vector<float> q_input_norm_bias;  // [hidden]
  std::vector<float> k_norm;             // [index_head_dim] (indexer.k_norm.weight)
  std::vector<float> k_norm_bias;        // [index_head_dim]
  std::vector<float> wq_b;           // [index_n_heads*index_head_dim, hidden]
  std::vector<float> index_wk;       // [index_head_dim, hidden]
  std::vector<float> weights_proj;   // [index_n_heads, hidden]
  // The sparse MQA consumer (sparse_mqa.py:718-813): qkv_proj on the pre-norm
  // stream - 16 query heads x 256, ONE shared KV head x 256 at the pin - and
  // o_proj. F32 upstream: wq/wk/wv/wo .qscale_weight sidecars.
  std::vector<float> wq;  // [n_heads*head_dim, hidden]
  std::vector<float> wk;  // [head_dim, hidden] (one shared KV head)
  std::vector<float> wv;  // [head_dim, hidden] (v_head_dim == head_dim here)
  std::vector<float> wo;  // [hidden, n_heads*head_dim]
};

// One MIXER block: a GDP or DSA mixer plus its optional FFN (- dense / E MoE).
struct NemoChonkBlockWeights {
  std::vector<float> attn_norm;  // [hidden]
  NemoChonkWideResidual attn_conn;
  NemoChonkWideResidual shortcut_reader;  // read-only; MoE only
  std::vector<float> shortcut_norm;       // [hidden]; MoE only
  NemoChonkGdpWeights gdp;                // M mixer
  NemoChonkDsaWeights dsa;                // * mixer (the W7 wave)
  std::vector<float> ffn_norm;            // [hidden]
  NemoChonkWideResidual ffn_conn;
  std::vector<float> dense_w1;  // [dense_hidden, hidden]
  std::vector<float> dense_w2;  // [hidden, dense_hidden]
  NemoChonkMoEWeights moe;
};

// The load's census accounting (the W5 real-checkpoint lift): every checkpoint
// tensor lands in exactly one bucket, either LOADED into the host weights or
// SKIPPED in a refused class and counted per the W0 census class
// (`ClassifyNemoChonkTensor`). `loaded + Skipped() == the checkpoint's tensor
// count` is enforced by the reader, so nothing is unaccounted and the skip set
// is assertable against the W0 census table.
struct NemoChonkLoadCensus {
  int64_t loaded = 0;
  // The W6 deferred ledger (issue ISSUE-LOCAL-01MASV05W0Y4ZMSQPRD3NG4ZNZ):
  // tensors whose packed bytes were verified but NOT materialized at load -
  // the routed experts of a deferred (TT-queued owned-shard) load, which
  // `load_layer_experts` materializes per layer from the shard mmap on call.
  // A deferred tensor is a W0 census class like the others; `loaded +
  // Deferred() + Skipped() == the checkpoint's tensor count` is the same
  // zero-unaccounted invariant, and the counted classes keep their W5 counts.
  std::map<NemoChonkTensorClass, int64_t> deferred;
  // Skipped (not read) tensors by W0 census class: MTP - including the draft's
  // own attention.indexer.* tensors - and the vision tower. The DSA-block
  // tensors joined the loaded/deferred buckets in the W7 un-skip. A class
  // outside the owed set here is a defect, not a skip; the reader refuses
  // those tensors by name instead.
  std::map<NemoChonkTensorClass, int64_t> skipped;

  int64_t Skipped() const;
  int64_t Deferred() const;
};

struct NemoChonkHostWeights {
  NemoChonkDType dtype = NemoChonkDType::kBF16;
  std::vector<float> embed;                   // [vocab, hidden]
  std::vector<float> final_norm;              // [hidden]
  NemoChonkWideResidual readout;              // read-only
  std::vector<float> output;                  // [vocab, hidden] (untied)
  std::vector<NemoChonkBlockWeights> blocks;  // one per mixer block
  // The load's census accounting; zero-unaccounted is the reader's invariant.
  NemoChonkLoadCensus accounting;
  // The W6 deferred routed-expert residency (the Qwen3.5 load_layer_experts
  // shape, qwen3_5_weights.h): when set, the loader DEFERRED the routed
  // experts (a TT-queued owned-shard load) and this materializes ONE block's
  // experts to f32 from the packed shard mmap bytes on call - the packed bytes
  // never leave the mmap region, so at most one block's ~13 GB coexists on the
  // host instead of all 28 MoE blocks (~361 GB). The TT forward calls it
  // immediately before the block's expert GEMMs and frees after. Null on the
  // eager path (the CPU arm's materialization policy is unchanged). The
  // closure owns the mmap'd shards as its keepalive. `mutable`: residency is a
  // logically const op, like the lazy device-upload handles above.
  mutable std::function<void(int64_t /*block*/, NemoChonkMoEWeights& /*moe*/)>
      load_layer_experts;
  // False until a loader (or a test) fills every tensor. The forward refuses by
  // name on false rather than computing on zeros. True on the deferred path
  // too: every tensor the forward reads without the closure is filled; the
  // deferred experts are the closure's contract, validated per layer on call.
  bool materialized = false;
};

// ─── independently gateable mechanisms ─────────────────────────────────────
// Each mirrors one upstream function and is public so the gate can compare it
// against an independent reference: a mechanism can be missing while the
// argmax is unchanged, so a tokens-only comparison cannot see a dropped one.

// moe.py:195-199 / mlp.py:38-56. `round_clamped` mirrors the MoE's
// `clamped.to(input.dtype)` before the square; the dense FFN squares in f32.
void NemoChonkClampedRelu2(std::vector<float>* x, double clamp_scale, NemoChonkDType dtype,
                           bool round_clamped);

// moe.py:105-192. logits [tokens, experts], bias [experts]. An EMPTY bias is
// the fork's `router_biases is None` (moe.py:314-318): selection is then on the
// plain `sigmoid(logits)` scores and `bias_space` decides nothing
// (moe.py:181-185). With a bias, selection is by `sigmoid(logits)+bias` in
// score space (or `logits+bias` in logit space). The weights are the
// renormalized UNbiased sigmoid scores times routed_scale either way.
void NemoChonkRouter(const std::vector<float>& logits, int64_t tokens, int64_t experts,
                     const std::vector<float>& bias, int64_t top_k, double routed_scale,
                     const std::string& bias_space, std::vector<int32_t>* ids,
                     std::vector<float>* weights);

// wide_residual.py:441-444. streams [tokens, streams*hidden] -> [tokens, hidden].
void NemoChonkWideRead(const std::vector<float>& streams, int64_t tokens, int64_t hidden,
                       const std::vector<float>& read_logit, std::vector<float>* out);

// wide_residual.py:473-484 (and the fused kernel :176-202).
// streams'[s] = streams[s]*retention[s] + update*write[s],
// write[s] = 2*sigmoid(write_logit[s]),
// retention[s] = 1 - max_forget*sigmoid(-retention_logit[s]).
void NemoChonkWideWrite(const std::vector<float>& streams, const std::vector<float>& update,
                        int64_t tokens, int64_t hidden, const NemoChonkWideResidual& connection,
                        double max_forget, NemoChonkDType dtype, std::vector<float>* out);

// wide_residual.py:441-444 at the model end (no write).
void NemoChonkWideReadout(const std::vector<float>& streams, int64_t tokens, int64_t hidden,
                          const std::vector<float>& read_logit, std::vector<float>* out);

// mlp.py:38-109: the dense FFN, w2 @ relu(clamp*tanh((w1 @ x)/clamp))^2.
std::vector<float> NemoChonkDenseFfn(const NemoChonkConfig& config,
                                     const NemoChonkBlockWeights& block,
                                     const std::vector<float>& x, int64_t tokens,
                                     NemoChonkDType dtype);

// The full-dimension shared expert (moe.py:277-453): w2 @ relu2(w1 @ x).
std::vector<float> NemoChonkSharedExpert(const NemoChonkConfig& config,
                                         const NemoChonkMoEWeights& weights,
                                         const std::vector<float>& x, int64_t tokens,
                                         NemoChonkDType dtype);

// moe.py:277-453: the routed latent path - router over `shortcut`, down to the
// latent, the per-expert clamped squared-ReLU, the combine, the latent RMSNorm
// and the up projection (in that order).
std::vector<float> NemoChonkMoeForward(const NemoChonkConfig& config,
                                       const NemoChonkBlockWeights& block,
                                       const std::vector<float>& shortcut, int64_t tokens,
                                       NemoChonkDType dtype);

// One GDP mixer (gdp.py:687-808, :1526-1573): the projections, the causal
// conv + SiLU, the softplus log decay (clamped to `gdp.decay.lower_bound` when
// set), sigmoid beta, the Householder recurrence, the gated o_norm and `wo`.
std::vector<float> NemoChonkGdpForward(const NemoChonkConfig& config,
                                       const NemoChonkGdpWeights& weights,
                                       const std::vector<float>& x, int64_t tokens,
                                       NemoChonkDType dtype);

// The gated delta rule over ONE sequence, with `householder` steps per token.
//   q    [tokens, heads, key_dim]
//   k    [tokens, heads, householder, key_dim]
//   v    [tokens, heads, householder, value_dim]
//   g    [tokens, heads]              log decays (already softplus'd)
//   beta [tokens, heads, householder]
//   state [heads, value_dim, key_dim] in and out
//   out  [tokens, heads, value_dim]
// Decay applies on the FIRST step only and q is read on the LAST step only
// (gdp.py:122-147); q and k are L2-normalized with eps 1e-6 and q is scaled by
// key_dim**-0.5 (fused_recurrent.py:131-135,646). The rank-1 update is the one
// src/vt/cpu/cpu_ops.cpp::KdaHeadTokenStep already implements.
void NemoChonkGdpRecurrence(const std::vector<float>& q, const std::vector<float>& k,
                            const std::vector<float>& v, const std::vector<float>& g,
                            const std::vector<float>& beta, int64_t tokens, int64_t heads,
                            int64_t householder, int64_t key_dim, int64_t value_dim,
                            std::vector<float>* state, std::vector<float>* out);

// Refuse one DSA (`*`) sublayer BY NAME. The message names the sublayer, the
// mechanism, the row and the issue. The CPU arm NO LONGER calls this (the W7
// wave serves DSA there); the TT arm refuses with it until its DSA composition
// gates (the W7 stage-2 device window).
[[noreturn]] void NemoChonkRefuseDsa(int64_t sublayer_index);

// Checks every weight the forward will touch against the config-derived shape
// and throws naming the first missing/mis-sized field. The forward calls it
// before computing (the materialized contract).
void NemoChonkValidateWeights(const NemoChonkConfig& config, const NemoChonkHostWeights& weights);

// The text forward for one sequence. Returns [tokens, vocab] f32 logits.
// The CPU row serves DSA (`*`) sublayers (the W7 wave); the TT row refuses
// them BY NAME until its stage-2 gates.
std::vector<float> NemoChonkForward(const NemoChonkConfig& config,
                                    const NemoChonkHostWeights& weights,
                                    const std::vector<int32_t>& token_ids);

// ─── DSA mixer mechanisms (the W7 wave) ───────────────────────────────────

// One biased LayerNorm (torch nn.LayerNorm: mean-subtracted, BIASED variance,
// weight AND bias) - the indexer's q_input_norm (3072, eps=1e-6) and k_norm
// (128, eps=1e-6), indexer.py:608,:624. Rounded per the activation store.
void NemoChonkLayerNorm(const float* x, const float* weight, const float* bias, float* out,
                        int64_t rows, int64_t cols, double eps, NemoChonkDType dtype);

// The DSA indexer through its selection (indexer.py:657-693, the NON-FP8 branch
// this wave mirrors): q_input_norm -> wq_b -> [tokens, index_heads, index_dim]
// q; wk -> index-k -> k_norm; weights_proj -> per-head weights folded by
// index_head_dim**-0.5 * index_n_heads**-0.5 (indexer.py:692, the fork's
// weights_scale); then `deepseek_v4::DsaIndexerLogits` - whose baked per-head
// ReLU IS the fork's score (paged_mqa_logits.cpp:121-123 `dot =
// std::max(dot, 0.0f)`) - over the causal window [0, t+1), and
// `deepseek_v4::DsaTopkSelect` at `dsa.topk` (2048 at the pin; the fork's CPU
// 512 is a harness limit, never a model constant).
//   logits    [tokens, tokens] f32, -inf outside the window
//   selection [tokens, topk] int64, ascending, -1 padded
void NemoChonkDsaIndexer(const NemoChonkConfig& config, const NemoChonkDsaWeights& weights,
                         const std::vector<float>& x_normed, int64_t tokens, NemoChonkDType dtype,
                         std::vector<float>* logits, std::vector<int64_t>* selection);

// One DSA mixer (sparse_mqa.py:718-815 + model.py:526-529): qkv_proj on the
// PRE-NORM stream (16 heads x 256 q, ONE shared 256 K and V at the pin), the
// indexer on the NORMED stream, then per query token a softmax at
// head_dim**-0.5 over ONLY the selected positions' K rows and the
// softmax-weighted sum of their V halves (the topk_indices_buffer contract,
// sparse_mqa.py:1-11 - ascending, -1 padded, no sink), then o_proj. NoPE on
// both arms (rope_head_dim 0). `x` is the pre-norm stream, `x_normed` the
// block's RMSNorm output the indexer reads.
std::vector<float> NemoChonkDsaForward(const NemoChonkConfig& config,
                                       const NemoChonkDsaWeights& weights,
                                       const std::vector<float>& x,
                                       const std::vector<float>& x_normed, int64_t tokens,
                                       NemoChonkDType dtype);

// ─── shared numeric helpers the components and the gate both use ───────────
float NemoChonkBf16Round(float x);
void NemoChonkRmsNorm(const float* x, const float* weight, float* out, int64_t rows, int64_t cols,
                      double eps);
// out[M,N] = x[M,K] @ w[N,K]^T (torch Linear orientation, w row-major [N,K]).
void NemoChonkLinear(const float* x, const float* w, float* out, int64_t m, int64_t k, int64_t n);

}  // namespace vllm
