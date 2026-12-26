// vllm.cpp ORIGINAL - NemoChonk (Mistral 5 Nano) W1 text-only CPU forward.
// Owning row NEW-CANDIDATE-PORTS, issue ISSUE-LOCAL-01MA3MHP2TKAS0MR48QRSSS2Q1.
// Spec: .agents/specs/nemochonk-nano-w1-cpu-text-forward.md.
//
// Every mechanism is a separate function below, mirroring one upstream function
// in Mistral's vLLM fork at 16916ca8 (path:line in each comment). The forward is
// the block walk of model.py:306-685 over the W0 schedule.
#include "vllm/model_executor/models/nemochonk_forward.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "vt/dtype.h"  // VT_CHECK, F32ToBF16/ BF16ToF32

namespace vllm {
namespace {

constexpr float kL2NormEps = 1e-6F;  // fused_recurrent.py:133-135, l2norm.py:140

inline float Sigmoid(float x) {
  return 1.0F / (1.0F + std::exp(-x));
}
inline float Silu(float x) {
  return x * Sigmoid(x);
}
// torch F.softplus(x, beta=1, threshold=20): linear above the threshold.
inline float Softplus(float x) {
  return x > 20.0F ? x : std::log1p(std::exp(x));
}

inline float RoundStore(float x, NemoChonkDType dtype) {
  return dtype == NemoChonkDType::kBF16 ? NemoChonkBf16Round(x) : x;
}

void RoundVec(std::vector<float>* v, NemoChonkDType dtype) {
  if (dtype == NemoChonkDType::kF32) return;
  for (float& x : *v) x = NemoChonkBf16Round(x);
}

// Per-group RMSNorm with an affine weight - the RMSNormGated body
// (layernorm.py:374-389) for group_size != null, norm_before_gate = false.
void RmsNormGroups(const std::vector<float>& x, const std::vector<float>& weight, int64_t rows,
                   int64_t group_size, double eps, NemoChonkDType dtype, std::vector<float>* out) {
  const int64_t cols = static_cast<int64_t>(weight.size());
  const int64_t groups = cols / group_size;
  out->assign(static_cast<size_t>(rows * cols), 0.0F);
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t g = 0; g < groups; ++g) {
      const int64_t base = r * cols + g * group_size;
      float ss = 0.0F;
      for (int64_t d = 0; d < group_size; ++d) ss += x[base + d] * x[base + d];
      const float rstd =
          1.0F / std::sqrt(ss / static_cast<float>(group_size) + static_cast<float>(eps));
      for (int64_t d = 0; d < group_size; ++d) {
        (*out)[base + d] = RoundStore(x[base + d] * rstd * weight[g * group_size + d], dtype);
      }
    }
  }
}

// The causal depthwise convolution (causal_conv1d.py CPU reference: F.conv1d
// over [state | x], which is a correlation with the taps in file order:
// y[t] = sum_j w[j] * x[t - (K-1) + j]) followed by SiLU. Fresh state.
void CausalConvSilu(const std::vector<float>& x, const std::vector<float>& w, int64_t tokens,
                    int64_t channels, int64_t kernel, NemoChonkDType dtype,
                    std::vector<float>* out) {
  out->assign(static_cast<size_t>(tokens * channels), 0.0F);
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t c = 0; c < channels; ++c) {
      float acc = 0.0F;
      for (int64_t j = 0; j < kernel; ++j) {
        const int64_t src = t - (kernel - 1) + j;
        if (src >= 0) acc += w[c * kernel + j] * x[src * channels + c];
      }
      (*out)[t * channels + c] = RoundStore(Silu(acc), dtype);
    }
  }
}

// The clamped squared-ReLU body shared by the dense FFN and the experts.
void ClampedRelu2InPlace(std::vector<float>* x, double clamp_scale, NemoChonkDType dtype,
                         bool round_clamped) {
  const float scale = static_cast<float>(clamp_scale);
  for (float& value : *x) {
    float clamped = scale * std::tanh(value / scale);
    if (round_clamped) clamped = RoundStore(clamped, dtype);
    const float relu = clamped > 0.0F ? clamped : 0.0F;
    value = RoundStore(relu * relu, dtype);
  }
}

std::vector<float> Linear(const std::vector<float>& x, const std::vector<float>& w, int64_t m,
                          int64_t k, int64_t n, NemoChonkDType dtype) {
  std::vector<float> out(static_cast<size_t>(m * n));
  NemoChonkLinear(x.data(), w.data(), out.data(), m, k, n);
  RoundVec(&out, dtype);
  return out;
}

}  // namespace

std::vector<float> NemoChonkDenseFfn(const NemoChonkConfig& c, const NemoChonkBlockWeights& b,
                                    const std::vector<float>& x, int64_t tokens,
                                    NemoChonkDType dtype) {
  const int64_t hidden = c.dim;
  const int64_t inter = c.hidden_dim;
  std::vector<float> h = Linear(x, b.dense_w1, tokens, hidden, inter, dtype);
  ClampedRelu2InPlace(&h, c.squared_relu_tanh_clamp_scale, dtype,
                      /*round_clamped=*/false);
  return Linear(h, b.dense_w2, tokens, inter, hidden, dtype);
}

std::vector<float> NemoChonkSharedExpert(const NemoChonkConfig& c, const NemoChonkMoEWeights& w,
                                         const std::vector<float>& x, int64_t tokens,
                                         NemoChonkDType dtype) {
  const int64_t hidden = c.dim;
  const int64_t inter = c.moe.expert_hidden_dim * c.moe.num_shared_experts;
  std::vector<float> h = Linear(x, w.shared_w1, tokens, hidden, inter, dtype);
  ClampedRelu2InPlace(&h, c.squared_relu_tanh_clamp_scale, dtype,
                      /*round_clamped=*/false);
  return Linear(h, w.shared_w2, tokens, inter, hidden, dtype);
}

// moe.py:277-453. `ffn_input` is the post-attention normed tensor the shared
// expert reads; `shortcut` is the normed PRE-attention residual the router and
// routed down-projection read.
std::vector<float> NemoChonkMoeForward(const NemoChonkConfig& c, const NemoChonkBlockWeights& b,
                                       const std::vector<float>& shortcut, int64_t tokens,
                                       NemoChonkDType dtype) {
  const int64_t hidden = c.dim;
  const int64_t latent = c.moe.expert_latent_dim;
  const int64_t inter = c.moe.expert_hidden_dim;
  const int64_t experts = c.moe.num_experts;
  const int64_t top_k = c.moe.num_experts_per_tok;

  const std::vector<float> logits =
      Linear(shortcut, b.moe.gate, tokens, hidden, experts, NemoChonkDType::kF32);
  std::vector<int32_t> ids;
  std::vector<float> weights;
  // moe.py:314-318: `router_biases` is None when the config's
  // `use_load_balancing_bias` is false, whatever the checkpoint carries. An
  // empty bias is that None.
  const std::vector<float> no_bias;
  NemoChonkRouter(logits, tokens, experts,
                  c.moe.use_load_balancing_bias ? b.moe.router_bias : no_bias, top_k,
                  c.moe.routed_scale, c.moe.router_bias_space, &ids, &weights);

  const std::vector<float> routed_x = Linear(shortcut, b.moe.down, tokens, hidden, latent, dtype);

  std::vector<float> routed(static_cast<size_t>(tokens * latent), 0.0F);
  std::vector<float> expert_out;
  for (int64_t t = 0; t < tokens; ++t) {
    std::vector<float> row(routed_x.begin() + t * latent, routed_x.begin() + (t + 1) * latent);
    for (int64_t j = 0; j < top_k; ++j) {
      const int64_t e = ids[static_cast<size_t>(t * top_k + j)];
      const float weight = weights[static_cast<size_t>(t * top_k + j)];
      const NemoChonkExpertWeights& ew = b.moe.experts[static_cast<size_t>(e)];
      std::vector<float> h = Linear(row, ew.w1, 1, latent, inter, dtype);
      ClampedRelu2InPlace(&h, c.squared_relu_tanh_clamp_scale, dtype,
                          /*round_clamped=*/true);  // moe.py:198-199
      expert_out = Linear(h, ew.w2, 1, inter, latent, dtype);
      for (int64_t d = 0; d < latent; ++d) {
        routed[static_cast<size_t>(t * latent + d)] += weight * expert_out[static_cast<size_t>(d)];
      }
    }
  }

  // Mistral's vLLM fork applies the latent RMSNorm unconditionally and then
  // the up projection (nvidia/moe.py:450-451, `MistralLatentMoE::forward`).
  // The fork has no arm that skips the norm. The config remap at
  // configs/mistral.py:524-529 refuses a config whose
  // `moe.expert_latent_rms_norm` is not true. The parser mirrors that
  // refusal, so the norm below runs for every config that the parser
  // accepts.
  std::vector<float> normed(static_cast<size_t>(tokens * latent), 0.0F);
  NemoChonkRmsNorm(routed.data(), b.moe.norm.data(), normed.data(), tokens, latent, c.norm_eps);
  const std::vector<float> up = Linear(normed, b.moe.up, tokens, latent, hidden, dtype);
  return up;
}

// gdp.py:687-808, :1526-1573. One GDP mixer over a sequence.
std::vector<float> NemoChonkGdpForward(const NemoChonkConfig& c, const NemoChonkGdpWeights& w,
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
  VT_CHECK(c.gdp.n_qk_heads == heads,
           "NemoChonk GDP: n_qk_heads must equal n_v_heads (params.json "
           "validates it)");

  const std::vector<float> q_raw = Linear(x, w.wq, tokens, hidden, q_width, dtype);
  const std::vector<float> k_raw = Linear(x, w.wk, tokens, hidden, k_width, dtype);
  const std::vector<float> v_raw = Linear(x, w.wv, tokens, hidden, v_width, dtype);
  const std::vector<float> gate = Linear(x, w.wo_gate, tokens, hidden, gate_width, dtype);

  std::vector<float> q_conv, k_conv, v_conv;
  CausalConvSilu(q_raw, w.q_conv, tokens, q_width, kernel, dtype, &q_conv);
  CausalConvSilu(k_raw, w.k_conv, tokens, k_width, kernel, dtype, &k_conv);
  CausalConvSilu(v_raw, w.v_conv, tokens, v_width, kernel, dtype, &v_conv);

  const std::vector<float> decay_raw =
      Linear(x, w.w_decay, tokens, hidden, heads, NemoChonkDType::kF32);
  const std::vector<float> beta_raw =
      Linear(x, w.w_beta, tokens, hidden, heads * householder, NemoChonkDType::kF32);

  std::vector<float> g(static_cast<size_t>(tokens * heads));
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t h = 0; h < heads; ++h) {
      const float decay = decay_raw[static_cast<size_t>(t * heads + h)];
      float log_decay = -std::exp(w.a_log[static_cast<size_t>(h)]) *
                        Softplus(decay + w.dt_bias[static_cast<size_t>(h)]);  // gdp.py:678
      // gdp.py:679-680: `log_decay.clamp_min(lower_bound)` when the config sets
      // one (mistral.py:572 maps gdp.decay.lower_bound; null on the pinned file).
      if (c.gdp.decay_lower_bound) {
        log_decay = std::max(log_decay, static_cast<float>(*c.gdp.decay_lower_bound));
      }
      g[static_cast<size_t>(t * heads + h)] = log_decay;
    }
  }
  std::vector<float> beta(static_cast<size_t>(tokens * heads * householder));
  for (size_t i = 0; i < beta.size(); ++i) beta[i] = Sigmoid(beta_raw[i]);

  std::vector<float> state(static_cast<size_t>(heads * v_dim * qk_dim), 0.0F);
  std::vector<float> core;
  NemoChonkGdpRecurrence(q_conv, k_conv, v_conv, g, beta, tokens, heads, householder, qk_dim, v_dim,
                         &state, &core);

  // o_norm: norm_before_gate = false => norm(core * silu(gate)) (layernorm.py:374-389).
  std::vector<float> gated(core.size());
  for (size_t i = 0; i < core.size(); ++i) gated[i] = core[i] * Silu(gate[i]);
  std::vector<float> normed;
  RmsNormGroups(gated, w.o_norm, tokens, v_dim, c.norm_eps, dtype, &normed);
  return Linear(normed, w.wo, tokens, gate_width, hidden, dtype);
}

// ─── shared numeric helpers ────────────────────────────────────────────────

float NemoChonkBf16Round(float x) {
  return vt::BF16ToF32(vt::F32ToBF16(x));
}

void NemoChonkRmsNorm(const float* x, const float* weight, float* out, int64_t rows, int64_t cols,
                      double eps) {
  for (int64_t r = 0; r < rows; ++r) {
    const float* row = x + r * cols;
    float ss = 0.0F;
    for (int64_t c = 0; c < cols; ++c) ss += row[c] * row[c];
    const float rstd = 1.0F / std::sqrt(ss / static_cast<float>(cols) + static_cast<float>(eps));
    float* dst = out + r * cols;
    for (int64_t c = 0; c < cols; ++c) dst[c] = row[c] * rstd * weight[c];
  }
}

void NemoChonkLinear(const float* x, const float* w, float* out, int64_t m, int64_t k, int64_t n) {
  for (int64_t mi = 0; mi < m; ++mi) {
    const float* xrow = x + mi * k;
    float* orow = out + mi * n;
    for (int64_t ni = 0; ni < n; ++ni) {
      const float* wrow = w + ni * k;
      float acc = 0.0F;
      for (int64_t ki = 0; ki < k; ++ki) acc += xrow[ki] * wrow[ki];
      orow[ni] = acc;
    }
  }
}

// ─── mechanisms ────────────────────────────────────────────────────────────

void NemoChonkClampedRelu2(std::vector<float>* x, double clamp_scale, NemoChonkDType dtype,
                           bool round_clamped) {
  ClampedRelu2InPlace(x, clamp_scale, dtype, round_clamped);
}

void NemoChonkRouter(const std::vector<float>& logits, int64_t tokens, int64_t experts,
                     const std::vector<float>& bias, int64_t top_k, double routed_scale,
                     const std::string& bias_space, std::vector<int32_t>* ids,
                     std::vector<float>* weights) {
  // An empty `bias` is the fork's `router_biases is None` (moe.py:314-318).
  VT_CHECK(bias.empty() || bias.size() == static_cast<size_t>(experts),
           "NemoChonk router: bias size does not match the expert count");
  VT_CHECK(top_k > 0 && top_k <= experts, "NemoChonk router: top_k out of range");
  ids->assign(static_cast<size_t>(tokens * top_k), 0);
  weights->assign(static_cast<size_t>(tokens * top_k), 0.0F);
  std::vector<float> scores(static_cast<size_t>(experts));
  std::vector<float> keys(static_cast<size_t>(experts));
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t e = 0; e < experts; ++e) {
      const float logit = logits[static_cast<size_t>(t * experts + e)];
      scores[static_cast<size_t>(e)] = Sigmoid(logit);
      // moe.py:181-185: with no bias the selection keys are the plain scores.
      keys[static_cast<size_t>(e)] =
          bias.empty() ? scores[static_cast<size_t>(e)]
                       : (bias_space == "score"
                              ? scores[static_cast<size_t>(e)] + bias[static_cast<size_t>(e)]
                              : logit + bias[static_cast<size_t>(e)]);
    }
    for (int64_t j = 0; j < top_k; ++j) {
      int64_t best = -1;
      for (int64_t e = 0; e < experts; ++e) {
        bool taken = false;
        for (int64_t p = 0; p < j; ++p) {
          taken = taken || (*ids)[static_cast<size_t>(t * top_k + p)] == e;
        }
        if (taken) continue;
        if (best < 0 || keys[static_cast<size_t>(e)] > keys[static_cast<size_t>(best)]) {
          best = e;
        }
      }
      (*ids)[static_cast<size_t>(t * top_k + j)] = static_cast<int32_t>(best);
    }
    float sum = 0.0F;
    for (int64_t j = 0; j < top_k; ++j) {
      const int64_t e = (*ids)[static_cast<size_t>(t * top_k + j)];
      const float score = scores[static_cast<size_t>(e)];
      (*weights)[static_cast<size_t>(t * top_k + j)] = score;
      sum += score;
    }
    VT_CHECK(sum > 0.0F, "NemoChonk router: the selected scores sum to zero");
    for (int64_t j = 0; j < top_k; ++j) {
      (*weights)[static_cast<size_t>(t * top_k + j)] =
          (*weights)[static_cast<size_t>(t * top_k + j)] / sum * static_cast<float>(routed_scale);
    }
  }
}

void NemoChonkWideRead(const std::vector<float>& streams, int64_t tokens, int64_t hidden,
                       const std::vector<float>& read_logit, std::vector<float>* out) {
  const int64_t streams_n = static_cast<int64_t>(read_logit.size());
  out->assign(static_cast<size_t>(tokens * hidden), 0.0F);
  std::vector<float> factor(static_cast<size_t>(streams_n));
  for (int64_t s = 0; s < streams_n; ++s)
    factor[static_cast<size_t>(s)] = Sigmoid(read_logit[static_cast<size_t>(s)]);
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t s = 0; s < streams_n; ++s) {
      const float f = factor[static_cast<size_t>(s)];
      const float* src = streams.data() + (t * streams_n + s) * hidden;
      float* dst = out->data() + t * hidden;
      for (int64_t h = 0; h < hidden; ++h) dst[h] += f * src[h];
    }
  }
}

void NemoChonkWideWrite(const std::vector<float>& streams, const std::vector<float>& update,
                        int64_t tokens, int64_t hidden, const NemoChonkWideResidual& connection,
                        double max_forget, NemoChonkDType dtype, std::vector<float>* out) {
  const int64_t streams_n = static_cast<int64_t>(connection.read_logit.size());
  VT_CHECK(static_cast<int64_t>(connection.write_logit.size()) == streams_n &&
               static_cast<int64_t>(connection.retention_logit.size()) == streams_n,
           "NemoChonk wide residual: write/retention logits do not match the "
           "stream count");
  out->assign(static_cast<size_t>(tokens * streams_n * hidden), 0.0F);
  for (int64_t s = 0; s < streams_n; ++s) {
    const float write = 2.0F * Sigmoid(connection.write_logit[static_cast<size_t>(s)]);
    const float retention = 1.0F - static_cast<float>(max_forget) *
                                       Sigmoid(-connection.retention_logit[static_cast<size_t>(s)]);
    for (int64_t t = 0; t < tokens; ++t) {
      const float* src = streams.data() + (t * streams_n + s) * hidden;
      const float* upd = update.data() + t * hidden;
      float* dst = out->data() + (t * streams_n + s) * hidden;
      for (int64_t h = 0; h < hidden; ++h) {
        dst[h] = RoundStore(src[h] * retention + upd[h] * write, dtype);
      }
    }
  }
}

void NemoChonkWideReadout(const std::vector<float>& streams, int64_t tokens, int64_t hidden,
                          const std::vector<float>& read_logit, std::vector<float>* out) {
  NemoChonkWideRead(streams, tokens, hidden, read_logit, out);
}

void NemoChonkGdpRecurrence(const std::vector<float>& q, const std::vector<float>& k,
                            const std::vector<float>& v, const std::vector<float>& g,
                            const std::vector<float>& beta, int64_t tokens, int64_t heads,
                            int64_t householder, int64_t key_dim, int64_t value_dim,
                            std::vector<float>* state, std::vector<float>* out) {
  VT_CHECK(state->size() == static_cast<size_t>(heads * value_dim * key_dim),
           "NemoChonk GDP: state is not [heads, value_dim, key_dim]");
  const float scale = 1.0F / std::sqrt(static_cast<float>(key_dim));
  out->assign(static_cast<size_t>(tokens * heads * value_dim), 0.0F);
  std::vector<float> qn(static_cast<size_t>(key_dim));
  std::vector<float> kn(static_cast<size_t>(key_dim));
  std::vector<float> delta(static_cast<size_t>(value_dim));
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t h = 0; h < heads; ++h) {
      float* s = state->data() + (h * value_dim) * key_dim;
      const float* qv = q.data() + (t * heads + h) * key_dim;
      float qsq = 0.0F;
      for (int64_t d = 0; d < key_dim; ++d) qsq += qv[d] * qv[d];
      const float qn_scale = scale / std::sqrt(qsq + kL2NormEps);
      const float decay = std::exp(g[static_cast<size_t>(t * heads + h)]);
      for (int64_t step = 0; step < householder; ++step) {
        const int64_t kbase = ((t * heads + h) * householder + step) * key_dim;
        float ksq = 0.0F;
        for (int64_t d = 0; d < key_dim; ++d) ksq += k[kbase + d] * k[kbase + d];
        const float kn_scale = 1.0F / std::sqrt(ksq + kL2NormEps);
        for (int64_t d = 0; d < key_dim; ++d) kn[static_cast<size_t>(d)] = k[kbase + d] * kn_scale;
        for (int64_t d = 0; d < key_dim; ++d) qn[static_cast<size_t>(d)] = qv[d] * qn_scale;
        const int64_t vbase = ((t * heads + h) * householder + step) * value_dim;
        const float b = beta[static_cast<size_t>((t * heads + h) * householder + step)];
        for (int64_t vi = 0; vi < value_dim; ++vi) {
          float* srow = s + vi * key_dim;
          // Decay applies on the FIRST step only (gdp.py:139-140).
          if (step == 0) {
            for (int64_t d = 0; d < key_dim; ++d) srow[d] *= decay;
          }
          float dot = 0.0F;
          for (int64_t d = 0; d < key_dim; ++d) dot += srow[d] * kn[static_cast<size_t>(d)];
          delta[static_cast<size_t>(vi)] = (v[static_cast<size_t>(vbase + vi)] - dot) * b;
        }
        for (int64_t vi = 0; vi < value_dim; ++vi) {
          float* srow = s + vi * key_dim;
          const float dv = delta[static_cast<size_t>(vi)];
          for (int64_t d = 0; d < key_dim; ++d) srow[d] += dv * kn[static_cast<size_t>(d)];
        }
      }
      // q reads the state on the LAST step only (gdp.py:137-138); the loop above
      // has already applied all updates, so reading now is the last-step read.
      for (int64_t vi = 0; vi < value_dim; ++vi) {
        const float* srow = s + vi * key_dim;
        float acc = 0.0F;
        for (int64_t d = 0; d < key_dim; ++d) acc += srow[d] * qn[static_cast<size_t>(d)];
        (*out)[static_cast<size_t>((t * heads + h) * value_dim + vi)] = acc;
      }
    }
  }
}

void NemoChonkRefuseDsa(int64_t sublayer_index) {
  VT_CHECK(false, "NemoChonk (Mistral 5 Nano): sublayer " + std::to_string(sublayer_index) +
                      " is DSA (sparse MQA attention + indexer), which W1 does not "
                      "implement. Refused by name; owed to row NEW-CANDIDATE-PORTS "
                      "(issue ISSUE-LOCAL-01MA3MHP2TKAS0MR48QRSSS2Q1).");
}

// ─── weight validation ─────────────────────────────────────────────────────

void NemoChonkValidateWeights(const NemoChonkConfig& config, const NemoChonkHostWeights& weights) {
  const int64_t hidden = config.dim;
  const int64_t streams = config.residual.num_residuals;
  const int64_t vocab = config.vocab_size;
  auto need = [](const std::vector<float>& v, int64_t n, const char* what) {
    VT_CHECK(static_cast<int64_t>(v.size()) == n, std::string("NemoChonk weights: '") + what +
                                                      "' has " + std::to_string(v.size()) +
                                                      " values, expected " + std::to_string(n));
  };
  auto need_logits = [&](const NemoChonkWideResidual& r, bool write, const char* what) {
    need(r.read_logit, streams, (std::string(what) + ".read_logit").c_str());
    if (write) {
      need(r.write_logit, streams, (std::string(what) + ".write_logit").c_str());
      need(r.retention_logit, streams, (std::string(what) + ".retention_logit").c_str());
    }
  };
  need(weights.embed, vocab * hidden, "tok_embeddings");
  need(weights.output, vocab * hidden, "output");
  need(weights.final_norm, hidden, "norm");
  need_logits(weights.readout, false, "wide_residual_readout");
  VT_CHECK(static_cast<int64_t>(weights.blocks.size()) == config.schedule.num_blocks,
           "NemoChonk weights: block count does not match the schedule");
  for (int64_t b = 0; b < config.schedule.num_blocks; ++b) {
    const NemoChonkBlockWeights& bw = weights.blocks[static_cast<size_t>(b)];
    const bool dsa = config.schedule.mixer_types[static_cast<size_t>(b)] != "linear_attention";
    if (dsa) {
      // A DSA block is skip-accounted WHOLE by the reader (the W5 census:
      // every tensor classified, counted, not read), so its host store is
      // legitimately empty and the forward refuses it BY NAME before reading
      // any of it (the loop body below). Nothing to shape-check here.
      continue;
    }
    need(bw.attn_norm, hidden, "attention_norm");
    need_logits(bw.attn_conn, true, "attention_connection");
    {
      const int64_t heads = config.gdp.n_v_heads;
      const int64_t qk = config.gdp.qk_head_dim;
      const int64_t vd = config.gdp.v_head_dim;
      const int64_t hh = config.gdp.num_householder;
      need(bw.gdp.wq, config.gdp.n_qk_heads * qk * hidden, "attention.wq");
      need(bw.gdp.wk, config.gdp.n_qk_heads * hh * qk * hidden, "attention.wk");
      need(bw.gdp.wv, heads * hh * vd * hidden, "attention.wv");
      need(bw.gdp.wo_gate, heads * vd * hidden, "attention.wo_gate");
      need(bw.gdp.wo, hidden * heads * vd, "attention.wo");
      need(bw.gdp.q_conv, config.gdp.n_qk_heads * qk * config.gdp.conv_kernel_size,
           "attention.q_conv1d");
      need(bw.gdp.k_conv, config.gdp.n_qk_heads * hh * qk * config.gdp.conv_kernel_size,
           "attention.k_conv1d");
      need(bw.gdp.v_conv, heads * hh * vd * config.gdp.conv_kernel_size, "attention.v_conv1d");
      need(bw.gdp.w_decay, heads * hidden, "attention.w_decay");
      need(bw.gdp.w_beta, heads * hh * hidden, "attention.w_beta");
      need(bw.gdp.a_log, heads, "attention.decay.A_log");
      need(bw.gdp.dt_bias, heads, "attention.decay.dt_bias");
      need(bw.gdp.o_norm, heads * vd, "attention.o_norm");
    }
    const std::string& ffn = config.schedule.ffn_types[static_cast<size_t>(b)];
    if (ffn == "none") continue;
    need(bw.ffn_norm, hidden, "ffn_norm");
    need_logits(bw.ffn_conn, true, "ffn_connection");
    if (ffn == "dense") {
      need(bw.dense_w1, config.hidden_dim * hidden, "ffn.ffn.w1");
      need(bw.dense_w2, hidden * config.hidden_dim, "ffn.ffn.w2");
    } else {
      need_logits(bw.shortcut_reader, false, "shortcut_moe_reader");
      need(bw.shortcut_norm, hidden, "shortcut_moe_pre_norm");
      need(bw.moe.gate, config.moe.num_experts * hidden, "gate");
      // moe.py:314-318: the `router_biases` parameter exists only when the
      // config's `use_load_balancing_bias` is true.
      if (config.moe.use_load_balancing_bias) {
        need(bw.moe.router_bias, config.moe.num_experts, "router_biases");
      }
      // The W6 deferred contract (issue ISSUE-LOCAL-01MASV05W0Y4ZMSQPRD3NG4ZNZ):
      // when the load deferred the routed experts they are the closure's -
      // empty here BY CONTRACT, materialized (and shape-checked,
      // NemoChonkLoadLayerExperts) per layer on call. Everything the reader
      // fills without the closure keeps its shape check either way, so a
      // deferred load missing, say, the router still refuses here.
      if (weights.load_layer_experts == nullptr) {
        VT_CHECK(static_cast<int64_t>(bw.moe.experts.size()) == config.moe.num_experts,
                 "NemoChonk weights: expert count does not match the config");
        for (const NemoChonkExpertWeights& e : bw.moe.experts) {
          need(e.w1, config.moe.expert_hidden_dim * config.moe.expert_latent_dim, "experts.w1");
          need(e.w2, config.moe.expert_latent_dim * config.moe.expert_hidden_dim, "experts.w2");
        }
      }
      need(bw.moe.down, config.moe.expert_latent_dim * hidden, "routed_expert_down_proj");
      need(bw.moe.norm, config.moe.expert_latent_dim, "routed_expert_norm");
      need(bw.moe.up, hidden * config.moe.expert_latent_dim, "routed_expert_up_proj");
      need(bw.moe.shared_w1, config.moe.expert_hidden_dim * config.moe.num_shared_experts * hidden,
           "shared_experts.w1");
      need(bw.moe.shared_w2, hidden * config.moe.expert_hidden_dim * config.moe.num_shared_experts,
           "shared_experts.w2");
    }
  }
}

// ─── the decoder ──────────────────────────────────────────────────────────

std::vector<float> NemoChonkForward(const NemoChonkConfig& config,
                                    const NemoChonkHostWeights& weights,
                                    const std::vector<int32_t>& token_ids) {
  VT_CHECK(weights.materialized,
           "NemoChonkForCausalLM forward: the weights are not materialized "
           "(the loader never ran). Refused by name rather than computing on "
           "zeros - row NEW-CANDIDATE-PORTS.");
  NemoChonkValidateWeights(config, weights);

  const int64_t tokens = static_cast<int64_t>(token_ids.size());
  VT_CHECK(tokens > 0, "NemoChonk forward: empty token batch");
  const int64_t hidden = config.dim;
  const int64_t streams = config.residual.num_residuals;
  const int64_t vocab = config.vocab_size;
  const NemoChonkDType dtype = weights.dtype;
  const double max_forget = config.residual.max_forget;

  // Embedding repeated into all streams (model.py:798).
  std::vector<float> residual(static_cast<size_t>(tokens * streams * hidden));
  for (int64_t t = 0; t < tokens; ++t) {
    const int64_t id = token_ids[static_cast<size_t>(t)];
    VT_CHECK(id >= 0 && id < vocab, "NemoChonk forward: token id out of range");
    for (int64_t s = 0; s < streams; ++s) {
      std::memcpy(residual.data() + (t * streams + s) * hidden, weights.embed.data() + id * hidden,
                  sizeof(float) * static_cast<size_t>(hidden));
    }
  }
  RoundVec(&residual, dtype);

  for (int64_t b = 0; b < config.schedule.num_blocks; ++b) {
    const NemoChonkBlockWeights& bw = weights.blocks[static_cast<size_t>(b)];
    const bool gdp = config.schedule.mixer_types[static_cast<size_t>(b)] == "linear_attention";
    const std::string& ffn = config.schedule.ffn_types[static_cast<size_t>(b)];

    if (!gdp) {
      // The DSA refusal fires BEFORE this block's own weights are read: the
      // reader skip-accounts a DSA block whole (the W5 census), so on a real
      // checkpoint the block's host store is empty and a read before the
      // refusal would be a read of nothing. On synthetic full weights the
      // order is immaterial - the refusal condition and message are the
      // same either way (the same NemoChonkRefuseDsa, the same sublayer).
      int64_t sublayer = -1;
      int64_t seen = 0;
      for (size_t i = 0; i < config.schedule.block_of_sublayer.size(); ++i) {
        if (config.schedule.block_of_sublayer[i] == b) {
          if (seen++ == 0) sublayer = static_cast<int64_t>(i);
        }
      }
      NemoChonkRefuseDsa(sublayer);
    }

    // The pre-attention streams feed BOTH the attention read and, for a MoE
    // block, the shortcut read (model.py:415-445).
    std::vector<float> mixer_input;
    NemoChonkWideRead(residual, tokens, hidden, bw.attn_conn.read_logit, &mixer_input);
    std::vector<float> mixer_norm(static_cast<size_t>(tokens * hidden));
    NemoChonkRmsNorm(mixer_input.data(), bw.attn_norm.data(), mixer_norm.data(), tokens, hidden,
                     config.norm_eps);
    RoundVec(&mixer_norm, dtype);

    std::vector<float> shortcut;
    if (ffn == "moe") {
      NemoChonkWideRead(residual, tokens, hidden, bw.shortcut_reader.read_logit, &shortcut);
      std::vector<float> normed(static_cast<size_t>(tokens * hidden));
      NemoChonkRmsNorm(shortcut.data(), bw.shortcut_norm.data(), normed.data(), tokens, hidden,
                       config.norm_eps);
      RoundVec(&normed, dtype);
      shortcut = std::move(normed);
    }

    std::vector<float> mixer_out = NemoChonkGdpForward(config, bw.gdp, mixer_norm, tokens, dtype);

    // Not `&residual`: NemoChonkWideWrite zeroes its output before it reads the
    // streams, so writing in place would drop the retention term.
    std::vector<float> written;
    NemoChonkWideWrite(residual, mixer_out, tokens, hidden, bw.attn_conn, max_forget, dtype,
                       &written);
    residual = std::move(written);

    if (ffn == "none") continue;

    std::vector<float> ffn_input;
    NemoChonkWideRead(residual, tokens, hidden, bw.ffn_conn.read_logit, &ffn_input);
    std::vector<float> ffn_norm(static_cast<size_t>(tokens * hidden));
    NemoChonkRmsNorm(ffn_input.data(), bw.ffn_norm.data(), ffn_norm.data(), tokens, hidden,
                     config.norm_eps);
    RoundVec(&ffn_norm, dtype);

    std::vector<float> update;
    if (ffn == "dense") {
      update = NemoChonkDenseFfn(config, bw, ffn_norm, tokens, dtype);
    } else {
      std::vector<float> routed = NemoChonkMoeForward(config, bw, shortcut, tokens, dtype);
      std::vector<float> shared = NemoChonkSharedExpert(config, bw.moe, ffn_norm, tokens, dtype);
      update.resize(routed.size());
      for (size_t i = 0; i < routed.size(); ++i) update[i] = routed[i] + shared[i];
    }
    NemoChonkWideWrite(residual, update, tokens, hidden, bw.ffn_conn, max_forget, dtype, &written);
    residual = std::move(written);
  }

  // Final readout + norm + untied lm_head (model.py:750-768, :831).
  std::vector<float> final_hidden;
  NemoChonkWideReadout(residual, tokens, hidden, weights.readout.read_logit, &final_hidden);
  std::vector<float> normed(static_cast<size_t>(tokens * hidden));
  NemoChonkRmsNorm(final_hidden.data(), weights.final_norm.data(), normed.data(), tokens, hidden,
                   config.norm_eps);
  RoundVec(&normed, dtype);
  return Linear(normed, weights.output, tokens, hidden, vocab, NemoChonkDType::kF32);
}

}  // namespace vllm
