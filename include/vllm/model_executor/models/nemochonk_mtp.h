// vllm.cpp ORIGINAL - NemoChonk (Mistral 5 Nano) W8: the MTP draft head.
//
// Owning row NEW-CANDIDATE-PORTS, spec
// .agents/specs/nemochonk-nano-tt-w8-mtp.md. Upstream reference: Mistral's
// vLLM fork (.agents/oracles/mistral5-vllm-fork.md) at 16916ca8 -
// vllm/models/mistral/mistral_large5/nvidia/mtp.py (the whole head) and
// vllm/model_executor/models/mistral_large5/nvidia/model.py:847-860 (the
// target-side depth cost).
//
// WHAT THIS IS. The draft head on the host (CPU) arm: the Eagle input
// projection, the ONE decoder layer (a fused-add-residual SparseMQA + latent
// MoE block - a W7 DSA-sublayer shape joined to a W5 MoE inventory, minus the
// mixer and the wide residual), the megatron/eagle norm polarity, the draft's
// own KV + index-key layer, the greedy depth-K propose, and the verify half's
// acceptance through the tree's standard RejectionSampler. The draft shares the
// target's embed_tokens and lm_head (the fork's `has_own_embed_tokens = false`,
// mtp.py:305-306; the checkpoint carries neither tensor - the committed census).
//
// THE SHIFT. The draft consumes token t_{i+1} at position p_i: the Eagle input
// pair is (embed(next token), target hidden after the current token). The
// prefill reuses the verify batch's slot mapping unchanged (the speculator
// contract, spec_decode/mtp/speculator.h); the decode steps advance one
// position per depth through prepare_decode_inputs / update_draft_inputs.
#ifndef VLLM_MODEL_EXECUTOR_MODELS_NEMOCHONK_MTP_H_
#define VLLM_MODEL_EXECUTOR_MODELS_NEMOCHONK_MTP_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "vllm/model_executor/models/nemochonk.h"
#include "vllm/model_executor/models/nemochonk_forward.h"
#include "vllm/v1/spec_decode/rejection_sampler.h"
#include "vt/dtype.h"
#include "vt/tensor.h"

namespace vllm {

class SafetensorsFile;

// ─── the draft weights (the census's 33 kMtpOther tensors) ──────────────────

// The checkpoint's MTP inventory under its own names: `mtp_linear` (the Eagle
// projection [H, 2H] -> H at TOP level), `mtp_norm_e` / `mtp_norm_h`
// (megatron), `mtp_norm` (final), and `mtp_layers.0.*` - the one decoder
// layer's SparseMQA + own indexer + norms + latent-MoE inventory. The 2,048
// `kMtpExpert` tensors are `layer_moe`'s routed experts; they ride the same
// eager/deferred policy the trunk blocks carry (the W6 ledger).
//
// `embed_tokens` / `lm_head` are REFERENCES to the target's loaded weights
// (nothing to read) - `NemoChonkMtpForward` takes the target weights for
// exactly that.
struct NemoChonkMtpWeights {
  // `mtp_linear.weight` [hidden, 2*hidden]; the F32 qscale sidecar is consumed
  // by LinearToF32 (the W7 carrier).
  std::vector<float> eagle_linear;
  // megatron only; empty on an eagle-strategy config (the fork builds no
  // norms there, mtp.py:226-234).
  std::vector<float> norm_e;  // `mtp_norm_e.weight`
  std::vector<float> norm_h;  // `mtp_norm_h.weight`
  std::vector<float> norm;    // `mtp_norm.weight`, the final RMSNorm
  // The ONE decoder layer. `mtp.n_layers` is 1 on every config the fork maps
  // (the checkpoint carries `mtp_layers.0.*` alone); a second layer's tensor
  // is refused by name.
  NemoChonkDsaWeights layer_dsa;  // wq/wk/wv/wo + the draft's OWN indexer (8)
  std::vector<float> layer_attn_norm;      // `mtp_layers.0.attention_norm.weight`
  std::vector<float> layer_ffn_norm;       // `mtp_layers.0.ffn_norm.weight`
  std::vector<float> layer_shortcut_norm;  // `...shortcut_moe_pre_norm.weight`
  NemoChonkMoEWeights layer_moe;  // gate, router_biases, routed-latent, shared
  // The routed experts' residency, the trunk's `load_layer_experts` contract:
  // null on the eager path (the experts materialized at load), and on a
  // deferred load the closure that materializes the draft's routed experts
  // from the packed shard-mmap bytes on call. `mutable`: residency is a
  // logically const op.
  mutable std::function<void(NemoChonkMoEWeights&)> load_mtp_experts;
  // False until the loader fills every tensor the forward reads; the forward
  // refuses by name on false (the same contract as the target's).
  bool materialized = false;
};

// Load the MTP names out of already-opened shards. The caller (the
// nemochonk_weights.cpp reader loop) dispatches `mtp_*` names here; this entry
// refuses unknown MTP names and unconfirmed dtypes by name.
NemoChonkMtpWeights LoadNemoChonkMtpSafetensors(
    const NemoChonkConfig& config, const std::vector<SafetensorsFile>& shards,
    const std::shared_ptr<const std::vector<SafetensorsFile>>& shards_owner);

// The deferred closure's body: the draft layer's routed experts, from the
// packed shard-mmap bytes to f32 (the same packed bytes through the same
// Mxfp4ToF32 the trunk's per-block materialization runs, so the produced bytes
// are byte-identical to the eager load's).
void NemoChonkLoadMtpExperts(const NemoChonkConfig& config,
                             const std::vector<SafetensorsFile>& shards,
                             NemoChonkMoEWeights* moe);

// ─── the draft's own KV layer ───────────────────────────────────────────────

// The draft layer's caches, keyed by SLOT (the sequence position for the one
// request the host draft serves; the same slot mapping the verify batch names,
// reused unchanged by the prefill per the speculator contract):
//   * the MQA consumer's K/V rows (1 KV head, head_dim = config.head_dim; the
//     draft's fp8_kv_cache is false at the pin, so the rows are plain f32),
//   * the indexer's K rows - the 132-byte E4M3 cache rows the fork's index
//     cache stores when the draft's fp8_indexer is true, plain f32 otherwise.
// The prefill writes rows for its whole span; each decode step writes its one
// position's rows; queries attend [0 .. position].
struct NemoChonkMtpDraftKv {
  int64_t max_len = 0;
  int64_t head_dim = 0;        // config.head_dim (the MQA consumer)
  int64_t index_head_dim = 0;  // config.mtp.dsa.head_dim (the indexer)
  bool fp8_indexer = false;
  std::vector<float> k;         // [max_len, head_dim]
  std::vector<float> v;         // [max_len, head_dim]
  std::vector<float> index_k;   // [max_len, index_head_dim] (non-FP8 arm)
  std::vector<uint8_t> index_k_rows;  // [max_len, 132] (FP8 arm)
  std::vector<float> index_k_scale;   // [max_len] (FP8 arm)
  int64_t length = 0;           // rows written so far (high-water mark)
};

// Size and zero the store. `max_len` bounds every slot any step will write.
void NemoChonkMtpDraftKvReset(NemoChonkMtpDraftKv* kv, const NemoChonkConfig& config,
                              int64_t max_len);

// ─── the draft forward ──────────────────────────────────────────────────────

// One draft forward over ONE call's tokens for the single request the host
// draft serves, through the draft's own KV layer:
//   input_ids      [T] the call's tokens (the whole shifted-spliced verify span
//                  on the prefill call; one drafted token on a decode step)
//   positions      [T] the slot each token's KV / index-key rows are written at
//   eagle_hidden   [T, H] the Eagle pair's hidden half per row: the target's
//                  post-final-norm hidden on the prefill call, the draft's own
//                  carried hidden on the decode steps
// Returns [T, H] - the post-`mtp_norm` hidden states; the caller applies the
// shared lm_head through NemoChonkMtpLogits (the fork's forward returns hidden
// states, mtp.py:296-297).
std::vector<float> NemoChonkMtpForwardStep(const NemoChonkConfig& config,
                                           const NemoChonkMtpWeights& mtp,
                                           const NemoChonkHostWeights& target,
                                           const std::vector<int32_t>& input_ids,
                                           const std::vector<int32_t>& positions,
                                           const std::vector<float>& eagle_hidden,
                                           NemoChonkMtpDraftKv* kv);

// The DENSE prefill form: a fresh KV over slots [0, T), which reproduces the
// dense causal attention a no-cache forward would run (the rows a query
// attends are exactly the rows already written). This is the form the
// token-exact draft-layer gate compares against the double transcription, and
// the paged==dense anchor for the KV form.
std::vector<float> NemoChonkMtpForward(const NemoChonkConfig& config,
                                       const NemoChonkMtpWeights& mtp,
                                       const NemoChonkHostWeights& target,
                                       const std::vector<int32_t>& input_ids,
                                       const std::vector<float>& eagle_hidden);

// The shared lm_head over draft hidden states: [T, H] -> [T, vocab] f32 logits
// (the target's `output` matrix; soft-cap is None at the pin, so the plain
// matmul is the fork's logits path).
std::vector<float> NemoChonkMtpLogits(const NemoChonkConfig& config,
                                      const NemoChonkHostWeights& target,
                                      const std::vector<float>& hidden);

// Shape checks for every tensor the forward reads; throws naming the first
// missing/mis-sized field. The forwards call it before computing (the
// materialized contract).
void NemoChonkValidateMtpWeights(const NemoChonkConfig& config,
                                 const NemoChonkMtpWeights& mtp,
                                 const NemoChonkHostWeights& target);

// ─── the greedy depth-K propose (the speculator contract) ───────────────────

// One propose at depth `depth` for the single request the host draft serves,
// mirroring MtpProposeDrafts (spec_decode/mtp/speculator.h): the ONE draft
// prefill that reuses the verify batch's slot mapping unchanged, the k==1
// early exit after it, and otherwise the k-1 single-token decode steps over
// the draft's own KV layer, each a greedy argmax. `depth` is a PARAMETER the
// caller owns - no depth policy lives here.
//
//   prefix_ids    the accepted sequence so far (the verify batch's tokens, the
//                 request's flat input_ids)
//   target_hidden [T, H] the target's post-final-norm hidden at those T rows
//                 (the same forward that verified the previous step)
//   draft_kv      the draft's own KV layer; the propose writes it and the
//                 caller rewinds it on rejection (NemoChonkMtpDraftKvRollback)
struct NemoChonkMtpProposal {
  // [depth] the drafted tokens, draft order.
  std::vector<int32_t> draft_tokens;
  // == depth - 1: the decode forwards that RAN (the speculator's per-call
  // witness; the padded-propose mutation fails the delivered-array check the
  // gate makes on it).
  int64_t num_draft_decode_forwards = 0;
};
NemoChonkMtpProposal NemoChonkMtpProposeDrafts(const NemoChonkConfig& config,
                                               const NemoChonkMtpWeights& mtp,
                                               const NemoChonkHostWeights& target,
                                               const std::vector<int32_t>& verify_ids,
                                               const std::vector<float>& target_hidden,
                                               int32_t last_sampled, int num_sampled,
                                               int num_rejected, int depth,
                                               NemoChonkMtpDraftKv* draft_kv);

// Rewind the draft KV to `length` rows - the rejected depths' rows are dead
// (the accepted prefix's rows stay). The host form of the draft cache
// rewind; the accepted prefix is rebuilt by the next propose.
void NemoChonkMtpDraftKvRollback(int64_t length, NemoChonkMtpDraftKv* kv);

// ─── the registered-model reachability seam (nemochonk_registry.cpp) ────────

// A contiguous host tensor view over caller-owned storage (the op-bridge
// shape nemochonk_forward.cpp's FP8 indexer path builds); the verify half
// wraps its expanded logits in one to drive the registered RejectionSampler
// over a CPU queue.
vt::Tensor NemoChonkMtpHostTensor(void* data, vt::DType dtype,
                                  const std::vector<int64_t>& shape);

// The per-run counters the decode loop reports: the recorded throughput axis
// (wall-clock per arm) and the per-depth propose/accept counters. The engine
// runner's spec counters are the serve half's (Owed); these are the loop's own.
struct NemoChonkMtpDecodeCounters {
  int64_t target_forwards = 0;                     // registered forwards issued
  std::vector<int64_t> drafts_proposed_by_depth;   // [depth] proposes per depth
  std::vector<int64_t> drafts_accepted_by_depth;   // accepted AT each depth
  double verify_seconds = 0.0;                     // the target-forward time
  double propose_seconds = 0.0;                    // the draft time
};

struct NemoChonkMtpDecodeResult {
  std::vector<int32_t> tokens;  // the emitted ids
  int64_t emitted = 0;          // == tokens.size(); the loop's progress
  NemoChonkMtpDecodeCounters counters;
};

class LoadedModel;

// Attach the draft head loaded from the SAME shards the target load read (the
// qwen3_5 AttachMtp shape; a load without the attach is byte-identical to
// W5-W8). Refuses a double attach.
void AttachNemoChonkMtpDraft(LoadedModel& model, const NemoChonkConfig& config,
                             const std::vector<SafetensorsFile>& shards,
                             std::shared_ptr<const std::vector<SafetensorsFile>> shards_owner);

// The greedy MTP decode loop over the REGISTERED model: every target forward
// rides ModelRegistry::Forward (the hidden tap rides ModelForwardInput's
// SPEC-MTP I5d-pre carrier), the propose rides the host draft, the accept
// rides the standard RejectionSampler. `depth` 0 is the greedy BASELINE the
// MTP arms are gated against (one registered forward per token, no propose).
// The engine serve half (the runner's spec loop over paged KV + GDN state) is
// Owed - this loop is the CPU-arm reachability seam the gates drive.
NemoChonkMtpDecodeResult NemoChonkMtpDecode(LoadedModel& model, const HfConfig& hf,
                                            vt::Queue& queue, const std::vector<int32_t>& prompt,
                                            int new_tokens, int depth);

// ─── the verify half (the standard rejection-sampling path) ─────────────────

// One verify step: the target forward over [prefix + drafts], then the greedy
// accept walk through v1::RejectionSampler (the tree's standard path - the
// accept-iff-equal rule, the stop-at-first-mismatch, the exactly-one-extra
// token). Returns the sampler's own output for the one request: the accepted
// draft tokens followed by the bonus/replacement token, and the per-request
// num_sampled / num_rejected the rollback consumes. The returned logits are
// the EXPANDED verify rows the sampler read ([1 + k, vocab]), so the gate can
// re-derive every accept decision.
struct NemoChonkMtpVerifyResult {
  v1::RejectionSamplerOutput sampler;
  std::vector<float> verify_logits;  // [1 + k, vocab] f32
  std::vector<float> verify_hidden;  // [prefix + k, hidden] f32 - the hidden
                                     // tap the NEXT propose's Eagle input reads
};
NemoChonkMtpVerifyResult NemoChonkMtpVerify(
    const NemoChonkConfig& config, const NemoChonkHostWeights& target,
    const std::vector<int32_t>& prefix_ids, const std::vector<int32_t>& draft_tokens,
    const std::vector<float>& verify_logits, const std::vector<float>& verify_hidden);

}  // namespace vllm

#endif  // VLLM_MODEL_EXECUTOR_MODELS_NEMOCHONK_MTP_H_
