// vllm.cpp ORIGINAL - NemoChonk (Mistral 5 Nano) W4: the Tenstorrent forward
// arm. See nemochonk_tt_forward.h for the contract, the staging table and the
// dtype policy; this file mirrors NemoChonkForward
// (nemochonk_forward.cpp:534-638) stage for stage, and every device op is a
// landed W1-W3 registration reached through the public vt:: seam (no new OpId,
// no change to src/vt/).
//
// The arm stages host-vector in / device-op / host-vector out per stage - the
// W3 composition driver's recipe at model scale. It makes no residency or
// performance claim: the reachability gate is correctness (token-exact greedy
// decode vs the CPU arm), and the staged carriers (host o_norm, host
// decay/beta, host wide-residual scalars) are the recorded default, not a
// defect.
#include "vllm/model_executor/models/nemochonk_tt_forward.h"
#include "vllm/model_executor/models/nemochonk_weights.h"  // the W6 deferred residency ops

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "vt/backend.h"
#include "vt/ops.h"
#include "vt/tensor.h"

namespace vllm {
namespace {

using vt::Device;
using vt::DType;
using vt::Queue;
using vt::Tensor;

// The CPU arm's rounding helper (nemochonk_forward.cpp:40). Static there, so
// mirrored here; NemoChonkBf16Round is the exported primitive.
void RoundVec(std::vector<float>* v, NemoChonkDType dtype) {
  if (dtype == NemoChonkDType::kF32) return;
  for (float& x : *v) x = NemoChonkBf16Round(x);
}

inline float Sigmoid(float x) { return 1.0F / (1.0F + std::exp(-x)); }
inline float Silu(float x) { return x * Sigmoid(x); }
// torch F.softplus(x, beta=1, threshold=20): linear above the threshold.
inline float Softplus(float x) {
  return x > 20.0F ? x : std::log1p(std::exp(x));
}

// ─── device staging ─────────────────────────────────────────────────────────

// One device buffer holding a copied host vector, f32 on the wire (the dtype
// policy is in the header: the model dtype's rounding points live on the host
// copies at the CPU store sites, not in the device wire dtype).
class DevBuffer {
 public:
  DevBuffer(vt::Backend& backend, Queue& q, const std::vector<float>& host,
            std::initializer_list<int64_t> shape)
      : backend_(backend), mem_(backend.Alloc(host.size() * sizeof(float))) {
    backend_.Copy(q, mem_, host.data(), host.size() * sizeof(float));
    tensor_ = Tensor::Contiguous(mem_, DType::kF32, q.device, shape);
  }
  // An integer (i32) variant for the conv/recurrence index tensors.
  DevBuffer(vt::Backend& backend, Queue& q, const std::vector<int32_t>& host,
            std::initializer_list<int64_t> shape)
      : backend_(backend), mem_(backend.Alloc(host.size() * sizeof(int32_t))) {
    backend_.Copy(q, mem_, host.data(), host.size() * sizeof(int32_t));
    tensor_ = Tensor::Contiguous(mem_, DType::kI32, q.device, shape);
  }
  ~DevBuffer() { backend_.Free(mem_); }
  DevBuffer(const DevBuffer&) = delete;
  DevBuffer& operator=(const DevBuffer&) = delete;
  // Non-const: several ops mutate their INPUT tensors in place (the conv
  // state writeback), so every operand hands out Tensor&.
  Tensor& tensor() { return tensor_; }
  void Download(Queue& q, std::vector<float>* host) const {
    backend_.Copy(q, host->data(), mem_, host->size() * sizeof(float));
  }
  void Download(Queue& q, std::vector<int32_t>* host) const {
    backend_.Copy(q, host->data(), mem_, host->size() * sizeof(int32_t));
  }

 private:
  vt::Backend& backend_;
  void* mem_;
  Tensor tensor_;
};

// One device output buffer: allocated (contents undefined until the op writes
// it), downloaded once. Every helper synchronizes before its download, the
// W1 kSigmoidBiasTopK arm's pattern.
class DevOut {
 public:
  DevOut(vt::Backend& backend, Queue& q, size_t floats,
         std::initializer_list<int64_t> shape)
      : backend_(backend), mem_(backend.Alloc(floats * sizeof(float))),
        host_(floats, 0.0F) {
    tensor_ = Tensor::Contiguous(mem_, DType::kF32, q.device, shape);
  }
  ~DevOut() { backend_.Free(mem_); }
  DevOut(const DevOut&) = delete;
  DevOut& operator=(const DevOut&) = delete;
  Tensor& tensor() { return tensor_; }
  std::vector<float>& host() { return host_; }
  void SyncDownload(Queue& q) {
    backend_.Synchronize(q);
    backend_.Copy(q, host_.data(), mem_, host_.size() * sizeof(float));
  }

 private:
  vt::Backend& backend_;
  void* mem_;
  Tensor tensor_;
  std::vector<float> host_;
};

// ─── device stages (one wrapper per landed registration) ────────────────────

// kEmbedding: out[t,:] = table[ids[t],:]. The stream replication that follows
// is a data movement with no registration - host-staged in the caller.
std::vector<float> EmbeddingTT(vt::Backend& be, Queue& q,
                               const std::vector<float>& table, int64_t vocab,
                               int64_t hidden,
                               const std::vector<int32_t>& ids) {
  DevBuffer t_table(be, q, table, {vocab, hidden});
  DevBuffer t_ids(be, q, ids, {static_cast<int64_t>(ids.size())});
  DevOut out(be, q, static_cast<size_t>(ids.size() * hidden), {static_cast<int64_t>(ids.size()), hidden});
  vt::Embedding(q, out.tensor(), t_table.tensor(), t_ids.tensor());
  out.SyncDownload(q);
  return std::move(out.host());
}

// kMatmulBT: out[M,N] = x[M,K] @ w[N,K]^T - the CPU NemoChonkLinear
// orientation. Rounds to the model dtype at the CPU Linear's rounding point
// (nemochonk_forward.cpp:101). `stage_dtype` is the DTYPE THE CPU STAGE ROUNDS
// TO: kF32 for the stages the CPU arm runs at kF32 (the decay/beta
// projections and the router logits), the model dtype elsewhere.
std::vector<float> LinearTT(vt::Backend& be, Queue& q, const std::vector<float>& x,
                            int64_t m, const std::vector<float>& w, int64_t k,
                            int64_t n, NemoChonkDType stage_dtype) {
  DevBuffer t_x(be, q, x, {m, k});
  DevBuffer t_w(be, q, w, {n, k});
  DevOut out(be, q, static_cast<size_t>(m * n), {m, n});
  vt::MatmulBT(q, out.tensor(), t_x.tensor(), t_w.tensor());
  out.SyncDownload(q);
  std::vector<float> result = std::move(out.host());
  RoundVec(&result, stage_dtype);
  return result;
}

// kCausalConv1dFwd over ONE sequence, fresh conv state, no bias - the mixer's
// conv has none (CausalConvSilu, nemochonk_forward.cpp:69), the W3 S2 shape.
// Rounded to the model dtype where the CPU rounds each silu store.
std::vector<float> ConvSiluTT(vt::Backend& be, Queue& q,
                              const std::vector<float>& x, int64_t tokens,
                              const std::vector<float>& w, int64_t channels,
                              int64_t kernel, NemoChonkDType dtype) {
  const std::vector<float> state(static_cast<size_t>(channels * (kernel - 1)), 0.0F);
  const std::vector<int32_t> qsl{0, static_cast<int32_t>(tokens)};
  const std::vector<int32_t> his{0};
  DevBuffer t_x(be, q, x, {tokens, channels});
  DevBuffer t_w(be, q, w, {channels, kernel});
  DevBuffer t_s(be, q, state, {1, channels, kernel - 1});
  DevBuffer t_q(be, q, qsl, {static_cast<int64_t>(qsl.size())});
  DevBuffer t_h(be, q, his, {1});
  DevOut out(be, q, static_cast<size_t>(tokens * channels), {tokens, channels});
  vt::CausalConv1dArgs args;
  args.silu_activation = true;
  vt::CausalConv1dFwd(q, out.tensor(), t_x.tensor(), t_w.tensor(), /*bias=*/nullptr,
                      t_s.tensor(), t_q.tensor(), t_h.tensor(), args);
  out.SyncDownload(q);
  std::vector<float> result = std::move(out.host());
  RoundVec(&result, dtype);
  return result;
}

// kGdpDeltaRule over ONE sequence, fed the conv outputs RAW - the op
// host-normalizes q/k (the recorded W2 pin adaptation, exactly what the
// fork's prefill does, gdp.py:190-201). Fresh f32 state; the state IS f32 on
// the CPU arm too, so this stage is a pure device mirror. g/beta are the f32
// op inputs the host derivation produced (ops.h:4189 convention).
std::vector<float> GdpDeltaRuleTT(vt::Backend& be, Queue& q,
                                  const std::vector<float>& q_conv,
                                  const std::vector<float>& k_conv,
                                  const std::vector<float>& v_conv,
                                  const std::vector<float>& g,
                                  const std::vector<float>& beta, int64_t tokens,
                                  int64_t heads, int64_t householder,
                                  int64_t qk_dim, int64_t v_dim,
                                  float scale) {
  const std::vector<float> state(static_cast<size_t>(heads * v_dim * qk_dim), 0.0F);
  const std::vector<int32_t> qsl{0, static_cast<int32_t>(tokens)};
  DevBuffer t_q(be, q, q_conv, {tokens, heads, qk_dim});
  DevBuffer t_k(be, q, k_conv, {tokens, heads, householder, qk_dim});
  DevBuffer t_v(be, q, v_conv, {tokens, heads, householder, v_dim});
  DevBuffer t_g(be, q, g, {tokens, heads});
  DevBuffer t_b(be, q, beta, {tokens, heads, householder});
  DevBuffer t_s(be, q, state, {1, heads, v_dim, qk_dim});
  DevBuffer t_x(be, q, qsl, {static_cast<int64_t>(qsl.size())});
  DevOut out(be, q, static_cast<size_t>(tokens * heads * v_dim),
             {tokens, heads, v_dim});
  vt::GdnArgs args;
  args.scale = scale;
  vt::GdpDeltaRule(q, out.tensor(), t_q.tensor(), t_k.tensor(), t_v.tensor(),
                   t_g.tensor(), t_b.tensor(), t_s.tensor(), t_x.tensor(), args);
  out.SyncDownload(q);
  return std::move(out.host());
}

// kClampSquareRelu over a [rows, cols] activation: out =
// relu(clamp*tanh(x/clamp))^2 in f32, rounded on store. The op's single
// store-rounding carries both of the CPU arm's round_clamped arms at kF32
// (where they are the identity); the experts' pre-square bf16 rounding is the
// header's recorded adaptation.
std::vector<float> ClampSquareReluTT(vt::Backend& be, Queue& q,
                                     const std::vector<float>& x, int64_t rows,
                                     int64_t cols, float clamp,
                                     NemoChonkDType dtype) {
  DevBuffer t_x(be, q, x, {rows, cols});
  DevOut out(be, q, static_cast<size_t>(rows * cols), {rows, cols});
  vt::ClampSquareRelu(q, out.tensor(), t_x.tensor(), clamp);
  out.SyncDownload(q);
  std::vector<float> result = std::move(out.host());
  RoundVec(&result, dtype);
  return result;
}

// kRmsNorm, the whole-row form - serves the trunk norms, the final norm and
// the MoE latent norm (it does NOT serve the mixer's 64-wide o_norm groups;
// that stays host, see O_normHost below).
std::vector<float> RmsNormTT(vt::Backend& be, Queue& q, const std::vector<float>& x,
                             int64_t rows, const std::vector<float>& weight,
                             double eps, NemoChonkDType dtype) {
  const int64_t cols = static_cast<int64_t>(weight.size());
  DevBuffer t_x(be, q, x, {rows, cols});
  DevBuffer t_w(be, q, weight, {cols});
  DevOut out(be, q, static_cast<size_t>(rows * cols), {rows, cols});
  vt::RmsNormArgs args;
  args.eps = static_cast<float>(eps);
  args.gemma = false;
  vt::RmsNorm(q, out.tensor(), t_x.tensor(), t_w.tensor(), args);
  out.SyncDownload(q);
  std::vector<float> result = std::move(out.host());
  RoundVec(&result, dtype);
  return result;
}

// kAdd: the routed + shared expert combine (the CPU arm's update loop,
// nemochonk_forward.cpp:623-624). No rounding after - the wide write rounds.
std::vector<float> AddTT(vt::Backend& be, Queue& q, const std::vector<float>& a,
                         const std::vector<float>& b, int64_t rows,
                         int64_t cols) {
  DevBuffer t_a(be, q, a, {rows, cols});
  DevBuffer t_b(be, q, b, {rows, cols});
  DevOut out(be, q, static_cast<size_t>(rows * cols), {rows, cols});
  vt::Add(q, out.tensor(), t_a.tensor(), t_b.tensor());
  out.SyncDownload(q);
  return std::move(out.host());
}

// kMulScalar: the routed_scale 3.16 multiply on the renormalized router
// weights (the W1 arm's routed-scale carrier). A f32 multiply either way, so
// the result is bit-identical to the CPU arm's (weight / sum) * scale.
std::vector<float> MulScalarTT(vt::Backend& be, Queue& q,
                               const std::vector<float>& x, int64_t rows,
                               int64_t cols, double scalar) {
  DevBuffer t_x(be, q, x, {rows, cols});
  DevOut out(be, q, static_cast<size_t>(rows * cols), {rows, cols});
  vt::MulScalar(q, out.tensor(), t_x.tensor(), scalar);
  out.SyncDownload(q);
  return std::move(out.host());
}

// kSigmoidBiasTopK: the SELECTION. The op adds `bias` to its "logits" input
// and top-k's the sum (weights returned from the unbiased input are discarded
// here - the host post-processing recomputes them from the ids). Feeding the
// op the SIGMOID SCORES as its logit input makes the selected key
// scores+identity-bias exactly NemoChonkRouter's score-space key; a config in
// logit space feeds the raw logits; a config with no bias feeds scores with a
// zero bias (the op requires an [E] bias tensor). The selection rounds the
// keys to bf16 on the substrate (the recorded W1 constraint); an exact-tie
// swap is that arm's recorded envelope, not a new one.
std::vector<int32_t> RouterSelectTT(vt::Backend& be, Queue& q,
                                    const std::vector<float>& keys,
                                    const std::vector<float>& bias, int64_t tokens,
                                    int64_t experts, int64_t top_k) {
  DevBuffer t_keys(be, q, keys, {tokens, experts});
  DevBuffer t_bias(be, q, bias, {experts});
  DevOut weights(be, q, static_cast<size_t>(tokens * top_k), {tokens, top_k});
  std::vector<int32_t> ids(static_cast<size_t>(tokens * top_k), 0);
  DevBuffer t_ids(be, q, ids, {tokens, top_k});
  vt::SigmoidBiasTopK(q, weights.tensor(), t_ids.tensor(), t_keys.tensor(),
                      t_bias.tensor(), static_cast<int>(top_k));
  be.Synchronize(q);
  t_ids.Download(q, &ids);
  return ids;
}

// ─── host stages (each names why no registration serves it) ─────────────────

// The o_norm group RMS (the CPU arm's RmsNormGroups, nemochonk_forward.cpp
// :47-64, at group_size = v_head_dim): norm_before_gate = false =>
// norm(core * silu(gate)) (layernorm.py:374-389). HOST because
// kRmsNormGatedGroup has no TT registration and kRmsNorm reduces the whole
// row - the W3 Owed carrier. The o_norm weight is PER HEAD ([heads*v_dim]);
// the group's head index is r % heads, the indexing the W3 stage table
// isolated at T > 1.
void O_normHost(const std::vector<float>& core, const std::vector<float>& gate,
                const std::vector<float>& weight, int64_t tokens, int64_t heads,
                int64_t v_dim, double eps, NemoChonkDType dtype,
                std::vector<float>* out) {
  const int64_t rows = tokens * heads;
  out->assign(static_cast<size_t>(rows * v_dim), 0.0F);
  for (int64_t r = 0; r < rows; ++r) {
    float ss = 0.0F;
    for (int64_t d = 0; d < v_dim; ++d) {
      const float value = core[static_cast<size_t>(r * v_dim + d)] *
                          Silu(gate[static_cast<size_t>(r * v_dim + d)]);
      ss += value * value;
      (*out)[static_cast<size_t>(r * v_dim + d)] = value;
    }
    const float rstd =
        1.0F / std::sqrt(ss / static_cast<float>(v_dim) + static_cast<float>(eps));
    const size_t wbase = static_cast<size_t>((r % heads) * v_dim);
    for (int64_t d = 0; d < v_dim; ++d) {
      float& cell = (*out)[static_cast<size_t>(r * v_dim + d)];
      cell = dtype == NemoChonkDType::kF32
                 ? cell * rstd * weight[wbase + static_cast<size_t>(d)]
                 : NemoChonkBf16Round(cell * rstd * weight[wbase + static_cast<size_t>(d)]);
    }
  }
}

}  // namespace

// ─── the mixer (nemochonk_forward.cpp:187-247, the W3 recipe) ───────────────

namespace {

std::vector<float> GdpTT(vt::Backend& be, Queue& q, const NemoChonkConfig& c,
                         const NemoChonkGdpWeights& w,
                         const std::vector<float>& x, int64_t tokens,
                         NemoChonkDType dtype) {
  const int64_t hidden = c.dim;
  const int64_t heads = c.gdp.n_v_heads;
  const int64_t qk_dim = c.gdp.qk_head_dim;
  const int64_t v_dim = c.gdp.v_head_dim;
  const int64_t householder = c.gdp.num_householder;
  const int64_t kernel = c.gdp.conv_kernel_size;
  const int64_t q_width = c.gdp.n_qk_heads * qk_dim;
  const int64_t k_width = c.gdp.n_qk_heads * householder * qk_dim;
  const int64_t v_width = heads * householder * v_dim;
  const int64_t gate_width = heads * v_dim;

  // S1: the projections (kMatmulBT), rounded at the CPU Linear's point.
  const std::vector<float> q_raw = LinearTT(be, q, x, tokens, w.wq, hidden, q_width, dtype);
  const std::vector<float> k_raw = LinearTT(be, q, x, tokens, w.wk, hidden, k_width, dtype);
  const std::vector<float> v_raw = LinearTT(be, q, x, tokens, w.wv, hidden, v_width, dtype);
  const std::vector<float> gate = LinearTT(be, q, x, tokens, w.wo_gate, hidden, gate_width, dtype);

  // S2: the causal conv + SiLU drives (kCausalConv1dFwd, fresh state).
  const std::vector<float> q_conv = ConvSiluTT(be, q, q_raw, tokens, w.q_conv, q_width, kernel, dtype);
  const std::vector<float> k_conv = ConvSiluTT(be, q, k_raw, tokens, w.k_conv, k_width, kernel, dtype);
  const std::vector<float> v_conv = ConvSiluTT(be, q, v_raw, tokens, w.v_conv, v_width, kernel, dtype);

  // S3: decay/beta HOST (f32, the GDN op-input convention, ops.h:4189). The
  // two projections run on device (kMatmulBT) at kF32 - f32 because the CPU
  // Linear for them runs at NemoChonkDType::kF32
  // (nemochonk_forward.cpp:214-217), NOT the model dtype.
  const std::vector<float> decay_raw = LinearTT(be, q, x, tokens, w.w_decay, hidden, heads, NemoChonkDType::kF32);
  const std::vector<float> beta_raw = LinearTT(be, q, x, tokens, w.w_beta, hidden, heads * householder, NemoChonkDType::kF32);
  std::vector<float> g(static_cast<size_t>(tokens * heads));
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t h = 0; h < heads; ++h) {
      const float decay = decay_raw[static_cast<size_t>(t * heads + h)];
      float log_decay = -std::exp(w.a_log[static_cast<size_t>(h)]) *
                        Softplus(decay + w.dt_bias[static_cast<size_t>(h)]);  // gdp.py:678
      // gdp.py:679-680: clamp_min(lower_bound) when the config sets one (null
      // on the pinned file).
      if (c.gdp.decay_lower_bound) {
        log_decay = std::max(log_decay, static_cast<float>(*c.gdp.decay_lower_bound));
      }
      g[static_cast<size_t>(t * heads + h)] = log_decay;
    }
  }
  std::vector<float> beta(static_cast<size_t>(tokens * heads * householder));
  for (size_t i = 0; i < beta.size(); ++i) beta[i] = Sigmoid(beta_raw[i]);

  // S4: the recurrence on device, fed the conv outputs RAW.
  const float scale = 1.0F / std::sqrt(static_cast<float>(qk_dim));  // fused_recurrent.py:646
  const std::vector<float> core = GdpDeltaRuleTT(be, q, q_conv, k_conv, v_conv, g, beta,
                                                 tokens, heads, householder, qk_dim,
                                                 v_dim, scale);

  // S5: the o_norm, HOST (the staging table's named carrier).
  std::vector<float> normed;
  O_normHost(core, gate, w.o_norm, tokens, heads, v_dim, c.norm_eps, dtype, &normed);

  // S6: wo (kMatmulBT).
  return LinearTT(be, q, normed, tokens, w.wo, gate_width, hidden, dtype);
}

}  // namespace

// ─── the decoder (nemochonk_forward.cpp:534-638, stage for stage) ───────────

std::vector<float> ForwardNemoChonkTT(const NemoChonkConfig& config,
                                      const NemoChonkHostWeights& weights,
                                      const std::vector<int32_t>& token_ids,
                                      vt::Queue& queue) {
  VT_CHECK(weights.materialized,
           "NemoChonkForCausalLM forward: the weights are not materialized "
           "(the loader never ran). Refused by name rather than computing on "
           "zeros - row NEW-CANDIDATE-PORTS.");
  NemoChonkValidateWeights(config, weights);
  vt::Backend* backend = vt::TryGetBackend(queue.device);
  VT_CHECK(backend != nullptr, "NemoChonk TT forward: the queue's device has "
                               "no registered backend");
  vt::Backend& be = *backend;

  const int64_t tokens = static_cast<int64_t>(token_ids.size());
  VT_CHECK(tokens > 0, "NemoChonk forward: empty token batch");
  const int64_t hidden = config.dim;
  const int64_t streams = config.residual.num_residuals;
  const int64_t vocab = config.vocab_size;
  const NemoChonkDType dtype = weights.dtype;
  const double max_forget = config.residual.max_forget;

  // Embedding (kEmbedding gather), repeated into all streams host-side
  // (model.py:798; the replication is a data movement with no registration).
  std::vector<float> embedded = EmbeddingTT(be, queue, weights.embed, vocab, hidden, token_ids);
  std::vector<float> residual(static_cast<size_t>(tokens * streams * hidden));
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t s = 0; s < streams; ++s) {
      std::memcpy(residual.data() + (t * streams + s) * hidden,
                  embedded.data() + t * hidden, sizeof(float) * static_cast<size_t>(hidden));
    }
  }
  RoundVec(&residual, dtype);  // nemochonk_forward.cpp:561

  for (int64_t b = 0; b < config.schedule.num_blocks; ++b) {
    const NemoChonkBlockWeights& bw = weights.blocks[static_cast<size_t>(b)];
    const bool gdp = config.schedule.mixer_types[static_cast<size_t>(b)] == "linear_attention";
    const std::string& ffn = config.schedule.ffn_types[static_cast<size_t>(b)];

    if (!gdp) {
      // The DSA refusal BEFORE the block's own weights are read - the reader
      // now LOADS DSA weights (the W7 census un-skip; the CPU arm serves
      // them), but the TT arm's forward does not serve DSA until its stage-2
      // wave, so the refusal keeps the unread state honest here. The sublayer scan is the CPU arm's
      // (nemochonk_forward.cpp), the SAME refusal call, so a `*` refuses
      // identically on both arms.
      int64_t sublayer = -1;
      int64_t seen = 0;
      for (size_t i = 0; i < config.schedule.block_of_sublayer.size(); ++i) {
        if (config.schedule.block_of_sublayer[i] == b) {
          if (seen++ == 0) sublayer = static_cast<int64_t>(i);
        }
      }
      NemoChonkRefuseDsa(sublayer);
    }

    std::vector<float> mixer_input;
    NemoChonkWideRead(residual, tokens, hidden, bw.attn_conn.read_logit, &mixer_input);
    const std::vector<float> mixer_norm =
        RmsNormTT(be, queue, mixer_input, tokens, bw.attn_norm, config.norm_eps, dtype);

    std::vector<float> shortcut;
    if (ffn == "moe") {
      NemoChonkWideRead(residual, tokens, hidden, bw.shortcut_reader.read_logit, &shortcut);
      shortcut = RmsNormTT(be, queue, shortcut, tokens, bw.shortcut_norm,
                           config.norm_eps, dtype);  // nemochonk_forward.cpp:583
    }

    const std::vector<float> mixer_out = GdpTT(be, queue, config, bw.gdp, mixer_norm, tokens, dtype);

    std::vector<float> written;
    NemoChonkWideWrite(residual, mixer_out, tokens, hidden, bw.attn_conn, max_forget, dtype,
                       &written);
    residual = std::move(written);

    if (ffn == "none") continue;

    std::vector<float> ffn_input;
    NemoChonkWideRead(residual, tokens, hidden, bw.ffn_conn.read_logit, &ffn_input);
    const std::vector<float> ffn_norm =
        RmsNormTT(be, queue, ffn_input, tokens, bw.ffn_norm, config.norm_eps, dtype);

    std::vector<float> update;
    if (ffn == "dense") {
      // The dense FFN (mlp.py:103-109): w1 -> kClampSquareRelu -> w2 - one of
      // the op's FIRST production callers (the W1 Owed wiring).
      const std::vector<float> h = LinearTT(be, queue, ffn_norm, tokens, bw.dense_w1, hidden,
                                            config.hidden_dim, dtype);
      const std::vector<float> act =
          ClampSquareReluTT(be, queue, h, tokens, config.hidden_dim,
                            static_cast<float>(config.squared_relu_tanh_clamp_scale), dtype);
      update = LinearTT(be, queue, act, tokens, bw.dense_w2, config.hidden_dim, hidden, dtype);
    } else {
      // The latent MoE (moe.py:277, :431-452). The routed loop is
      // host-orchestrated at this scale (per-expert kMatmulBT pairs; the
      // pinned 512-expert scale needs a grouped carrier no NemoChonk arm
      // claims - the spec's Owed).
      const int64_t experts = config.moe.num_experts;
      const int64_t top_k = config.moe.num_experts_per_tok;
      const int64_t latent = config.moe.expert_latent_dim;
      const int64_t inter = config.moe.expert_hidden_dim;

      // Router logits at kF32 (the CPU stage runs at NemoChonkDType::kF32,
      // nemochonk_forward.cpp:142) - no model-dtype rounding.
      const std::vector<float> logits =
          LinearTT(be, queue, shortcut, tokens, bw.moe.gate, hidden, experts, NemoChonkDType::kF32);
      // The selection keys: sigmoid scores in score space (the pinned and
      // tiny configs), raw logits in logit space, scores with a zero bias
      // when the config carries no bias (moe.py:314-318's None).
      std::vector<float> scores(static_cast<size_t>(tokens * experts));
      for (size_t i = 0; i < scores.size(); ++i) scores[i] = Sigmoid(logits[i]);
      const bool score_space = bw.moe.router_bias.empty() ||
                               config.moe.router_bias_space == "score";
      const std::vector<float>& keys = score_space ? scores : logits;
      const std::vector<float> zero_bias(static_cast<size_t>(experts), 0.0F);
      const std::vector<float>& bias = bw.moe.router_bias.empty() ? zero_bias : bw.moe.router_bias;
      const std::vector<int32_t> ids =
          RouterSelectTT(be, queue, keys, bias, tokens, experts, top_k);

      // The weight post-processing, host then device: sigmoid of the
      // UNBIASED logit at each id, renormalize, and the routed_scale
      // multiply on device (kMulScalar). Bit-identical to the CPU arm's
      // (weight / sum) * routed_scale at f32.
      std::vector<float> weights_out(static_cast<size_t>(tokens * top_k));
      for (int64_t t = 0; t < tokens; ++t) {
        float sum = 0.0F;
        for (int64_t j = 0; j < top_k; ++j) {
          const int64_t e = ids[static_cast<size_t>(t * top_k + j)];
          const float s = scores[static_cast<size_t>(t * experts + e)];
          weights_out[static_cast<size_t>(t * top_k + j)] = s;
          sum += s;
        }
        VT_CHECK(sum > 0.0F, "NemoChonk router: the selected scores sum to zero");
        for (int64_t j = 0; j < top_k; ++j) {
          weights_out[static_cast<size_t>(t * top_k + j)] /= sum;
        }
      }
      weights_out = MulScalarTT(be, queue, weights_out, tokens, top_k, config.moe.routed_scale);

      // Routed down projection, then the per-expert clamped squared-ReLU MLPs.
      const std::vector<float> routed_x =
          LinearTT(be, queue, shortcut, tokens, bw.moe.down, hidden, latent, dtype);
      // The W6 deferred residency interleave (the Qwen3.5 per-layer shape,
      // qwen3_5.cpp:9506-9518): materialize this block's routed experts to f32
      // from the packed shard mmap immediately before its expert GEMMs, free
      // after, so at most one block's ~13 GB coexists on the host instead of
      // all MoE blocks (~361 GB). The dequant is the eager branch's own - the
      // same packed bytes through Mxfp4ToF32 - so the device residents are
      // byte-identical to the W5 eager load and the token-exact synthetic
      // gate cannot move unless this plumbing is wrong. `bw` is a const view;
      // the materialization is a residency op (the qwen3_5 const_cast shape).
      const bool streaming = weights.load_layer_experts != nullptr;
      if (streaming) {
        weights.load_layer_experts(b, const_cast<NemoChonkMoEWeights&>(bw.moe));
      }
      std::vector<float> routed(static_cast<size_t>(tokens * latent), 0.0F);
      std::vector<float> row, h, expert_out;
      for (int64_t t = 0; t < tokens; ++t) {
        row.assign(routed_x.begin() + t * latent, routed_x.begin() + (t + 1) * latent);
        for (int64_t j = 0; j < top_k; ++j) {
          const int64_t e = ids[static_cast<size_t>(t * top_k + j)];
          const float weight = weights_out[static_cast<size_t>(t * top_k + j)];
          const NemoChonkExpertWeights& ew = bw.moe.experts[static_cast<size_t>(e)];
          h = LinearTT(be, queue, row, 1, ew.w1, latent, inter, dtype);
          h = ClampSquareReluTT(be, queue, h, 1, inter,
                                static_cast<float>(config.squared_relu_tanh_clamp_scale), dtype);
          expert_out = LinearTT(be, queue, h, 1, ew.w2, inter, latent, dtype);
          for (int64_t d = 0; d < latent; ++d) {
            routed[static_cast<size_t>(t * latent + d)] +=
                weight * expert_out[static_cast<size_t>(d)];
          }
        }
      }
      // The after-GEMM half of the interleave: the block's expert copies are
      // dead the moment the routed loop ends (the latent norm, up projection
      // and shared expert below read only eagerly-loaded weights), so free
      // them here rather than carrying them to the next block.
      if (streaming) {
        NemoChonkFreeLayerExperts(&const_cast<NemoChonkMoEWeights&>(bw.moe));
      }
      // The latent RMSNorm (whole-row: kRmsNorm's job) and the up projection;
      // no rounding after the norm - the next Linear rounds, exactly the CPU
      // arm (nemochonk_forward.cpp:180-182).
      const std::vector<float> normed =
          RmsNormTT(be, queue, routed, tokens, bw.moe.norm, config.norm_eps, NemoChonkDType::kF32);
      std::vector<float> routed_up = LinearTT(be, queue, normed, tokens, bw.moe.up, latent, hidden, dtype);

      // The shared expert (moe.py:431-452's shared term): w1 ->
      // kClampSquareRelu -> w2 - another of the op's FIRST production callers.
      const int64_t shared_hidden =
          config.moe.expert_hidden_dim * config.moe.num_shared_experts;
      const std::vector<float> shared_h = LinearTT(be, queue, ffn_norm, tokens, bw.moe.shared_w1,
                                                   hidden, shared_hidden, dtype);
      const std::vector<float> shared_act =
          ClampSquareReluTT(be, queue, shared_h, tokens, shared_hidden,
                            static_cast<float>(config.squared_relu_tanh_clamp_scale), dtype);
      const std::vector<float> shared = LinearTT(be, queue, shared_act, tokens, bw.moe.shared_w2,
                                                 shared_hidden, hidden, dtype);

      // routed + shared on device (kAdd); no rounding after - the wide write
      // rounds, exactly the CPU arm (nemochonk_forward.cpp:623-624).
      update = AddTT(be, queue, routed_up, shared, tokens, hidden);
    }
    NemoChonkWideWrite(residual, update, tokens, hidden, bw.ffn_conn, max_forget, dtype, &written);
    residual = std::move(written);
  }

  // Final readout + norm + untied lm_head (model.py:750-768, :831).
  std::vector<float> final_hidden;
  NemoChonkWideReadout(residual, tokens, hidden, weights.readout.read_logit, &final_hidden);
  const std::vector<float> normed =
      RmsNormTT(be, queue, final_hidden, tokens, weights.final_norm, config.norm_eps, dtype);
  // The lm_head at kF32 - f32 because the CPU arm's final Linear runs at
  // NemoChonkDType::kF32 and does not round (nemochonk_forward.cpp:637).
  return LinearTT(be, queue, normed, tokens, weights.output, hidden, vocab, NemoChonkDType::kF32);
}

}  // namespace vllm
