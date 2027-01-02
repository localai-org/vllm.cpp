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

#include "vllm/model_executor/models/deepseek_v4_dsa.h"  // DsaIndexerLogits/TopkSelect (the W7 indexer seam)
#include "vllm/model_executor/models/nemochonk_weights.h"  // NemoChonkFreeLayerExperts (the W6 streaming interleave)
#include "vt/device.h"  // the CPU queue the FP8 indexer arm scores through
#include "vt/dtype.h"  // VT_CHECK, F32ToBF16/ BF16ToF32
#include "vt/fp8_kv.h"  // the E4M3 codec + the UE8M0 group quant + the FP8 row formats
#include "vt/ops.h"    // DsaIndexerLogits (the op the FP8 score routes through)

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

// A contiguous host tensor view over caller-owned storage, the shape the op
// wrappers validate against. The CPU forward is host-vector code; this is the
// bridge that lets the FP8 indexer score route through the REGISTERED op (the
// same seam the TT arm drives on device queues) instead of a parallel scorer.
vt::Tensor HostTensor(void* data, vt::DType dtype, const std::vector<int64_t>& shape) {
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

// W2StripeK32 (the official nemochonk-engine's expert_down behavior, issue
// ISSUE-LOCAL-01MB7RQE19QJS8PV841FCXVNHD): after the clamped squared-ReLU gate
// every h[j] is >= +0.0f, so a stripe of 32 consecutive intermediate rows whose
// gate outputs are all exactly zero contributes exactly zero to every down
// output, and the down stage may skip those W2 reads. The gathered accumulation
// keeps the dense ascending-j order with the exact-zero terms removed: the
// running accumulator starts at the literal 0.0F and can therefore never be
// -0.0f (only -0.0f + -0.0f yields -0.0f in round-to-nearest), so dropping
// each zero product is an exact add-identity and the result is BIT-IDENTICAL
// to the dense GEMV - including the all-stripes-inactive case, where the dense
// loop also produces +0.0f. The tail stripe clamps to `inter`, so a non-multiple
// width is handled, not assumed away. `*w2_rows_read` accumulates the W2 rows
// actually read (active stripes x 32, tail-clamped) when non-null.
constexpr int64_t kW2StripeRows = 32;

std::vector<float> ExpertDownStriped(const std::vector<float>& h, const std::vector<float>& w2,
                                     int64_t latent, int64_t inter, NemoChonkDType dtype,
                                     int64_t* w2_rows_read) {
  const int64_t stripes = (inter + kW2StripeRows - 1) / kW2StripeRows;
  std::vector<uint8_t> stripe_active(static_cast<size_t>(stripes), 0);
  int64_t active_rows = 0;
  for (int64_t s = 0; s < stripes; ++s) {
    const int64_t j0 = s * kW2StripeRows;
    const int64_t j1 = std::min(j0 + kW2StripeRows, inter);
    bool any = false;
    for (int64_t j = j0; j < j1; ++j) {
      if (h[static_cast<size_t>(j)] != 0.0F) {
        any = true;
        break;
      }
    }
    stripe_active[static_cast<size_t>(s)] = any ? 1 : 0;
    if (any) active_rows += j1 - j0;
  }
  std::vector<float> out(static_cast<size_t>(latent), 0.0F);
  for (int64_t d = 0; d < latent; ++d) {
    const float* wrow = w2.data() + static_cast<size_t>(d * inter);
    float acc = 0.0F;
    for (int64_t s = 0; s < stripes; ++s) {
      if (stripe_active[static_cast<size_t>(s)] == 0) continue;
      const int64_t j0 = s * kW2StripeRows;
      const int64_t j1 = std::min(j0 + kW2StripeRows, inter);
      for (int64_t j = j0; j < j1; ++j) acc += h[static_cast<size_t>(j)] * wrow[j];
    }
    out[static_cast<size_t>(d)] = acc;
  }
  RoundVec(&out, dtype);
  if (w2_rows_read != nullptr) *w2_rows_read += active_rows;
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
                                       NemoChonkDType dtype, int64_t* w2_rows_read) {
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
      // W2StripeK32: the prefill (tokens > 1) down stage skips the stripes the
      // gate left exactly zero; the tokens == 1 (decode) call stays dense
      // until the KV-cache spec lands (the issue's scope split).
      if (tokens > 1) {
        expert_out = ExpertDownStriped(h, ew.w2, latent, inter, dtype, w2_rows_read);
      } else {
        expert_out = Linear(h, ew.w2, 1, inter, latent, dtype);
      }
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

// One DSA mixer (sparse_mqa.py:718-815; model.py:526-529 dispatch).
void NemoChonkLayerNorm(const float* x, const float* weight, const float* bias, float* out,
                        int64_t rows, int64_t cols, double eps, NemoChonkDType dtype) {
  for (int64_t r = 0; r < rows; ++r) {
    const float* row = x + r * cols;
    float mean = 0.0F;
    for (int64_t c = 0; c < cols; ++c) mean += row[c];
    mean /= static_cast<float>(cols);
    float var = 0.0F;
    for (int64_t c = 0; c < cols; ++c) {
      const float d = row[c] - mean;
      var += d * d;
    }
    var /= static_cast<float>(cols);
    const float rstd = 1.0F / std::sqrt(var + static_cast<float>(eps));
    float* dst = out + r * cols;
    for (int64_t c = 0; c < cols; ++c) {
      dst[c] = RoundStore((row[c] - mean) * rstd * weight[c] + bias[c], dtype);
    }
  }
}

void NemoChonkDsaIndexer(const NemoChonkConfig& config, const NemoChonkDsaWeights& w,
                         const std::vector<float>& x_normed, int64_t tokens, NemoChonkDType dtype,
                         std::vector<float>* logits, std::vector<int64_t>* selection) {
  const int64_t hidden = config.dim;
  const int64_t ih = config.dsa.n_heads;
  const int64_t id = config.dsa.head_dim;
  const int64_t topk = config.dsa.topk;
  VT_CHECK(topk > 0, "NemoChonk DSA indexer: dsa.topk must be positive");

  // indexer.py:657-660: q_input_norm -> wq_b -> view(-1, n_heads, head_dim).
  std::vector<float> q_in(static_cast<size_t>(tokens * hidden));
  NemoChonkLayerNorm(x_normed.data(), w.q_input_norm.data(), w.q_input_norm_bias.data(),
                     q_in.data(), tokens, hidden, config.dsa.norm_eps, dtype);
  const std::vector<float> q = Linear(q_in, w.wq_b, tokens, hidden, ih * id, dtype);

  // indexer.py:661-662: wk_weights_proj split into index-k [head_dim] and
  // per-head weights [n_heads]; :685 the k LayerNorm; :692 the weights fold.
  const std::vector<float> kw = Linear(x_normed, w.index_wk, tokens, hidden, id, dtype);
  const std::vector<float> wproj = Linear(x_normed, w.weights_proj, tokens, hidden, ih, dtype);
  std::vector<float> k(static_cast<size_t>(tokens * id));
  NemoChonkLayerNorm(kw.data(), w.k_norm.data(), w.k_norm_bias.data(), k.data(), tokens, id,
                     config.dsa.norm_eps, dtype);
  const std::vector<float> folded = deepseek_v4::DsaIndexerWeightFold(wproj, tokens, ih, id);

  // The causal prefill window [0, t+1); the indexer scores ONLY in-window keys
  // (-inf outside), so the selection needs no second mask.
  std::vector<int64_t> win_start(static_cast<size_t>(tokens), 0);
  std::vector<int64_t> win_end(static_cast<size_t>(tokens));
  for (int64_t t = 0; t < tokens; ++t) win_end[static_cast<size_t>(t)] = t + 1;

  // indexer.py:695-704, the FP8 INDEXER arm (fp8_indexer=true): per-(token,
  // head) E4M3 Q with the UE8M0 scale the op folds through q_scale, the
  // LayerNormed K E4M3-encoded into the 132-byte cache rows, and the score
  // through the op's k_scale term. THE FORK'S CPU REFERENCE IS THIS PATH:
  // forward_cpu asserts the FP8 q_quant and runs the paged FP8 kernel
  // (sparse_attn_indexer.py:1649-1652). The score stays on the REGISTERED op
  // (a CPU queue drives the same seam the TT arm drives on device), and the
  // selection stays the host reference both arms share.
  if (config.dsa.fp8_indexer) {
    VT_CHECK(id == 128, "NemoChonk DSA indexer: the FP8 indexer rows pin "
                            "index head_dim 128 — the fork's kernel reads ONE F32 "
                            "scale per cached token (indexer.py:459-464 row = 128 "
                            "E4M3 + one scale; paged_mqa_logits.cpp:108-110)");
    const float q_floor = static_cast<float>(config.dsa.fp8_indexer_q_amax_floor);
    const float k_floor = static_cast<float>(config.dsa.fp8_indexer_k_amax_floor);
    constexpr int64_t kRowBytes = 132;  // head_dim 128 + one F32 scale
    std::vector<float> q_quant(static_cast<size_t>(tokens * ih * id));
    std::vector<float> q_scale(static_cast<size_t>(tokens * ih));
    std::vector<uint8_t> k_rows(kRowBytes * static_cast<size_t>(tokens), 0u);
    std::vector<float> k_scale(static_cast<size_t>(tokens));
    std::vector<uint8_t> scratch(static_cast<size_t>(id));
    for (int64_t t = 0; t < tokens; ++t) {
      for (int64_t h = 0; h < ih; ++h) {
        const size_t base = static_cast<size_t>((t * ih + h) * id);
        // The group IS the head here (quant_block_size 128 on a 128-wide
        // head — indexer.py:573,:695-700), one UE8M0 scale per (t, h).
        vt::QuantE4m3Ue8m0Groups(q.data() + base, id, id, q_floor, scratch.data(),
                                 &q_scale[static_cast<size_t>(t * ih + h)]);
        for (int64_t d = 0; d < id; ++d) {
          q_quant[base + static_cast<size_t>(d)] =
              vt::F8E4M3ToF32(scratch[static_cast<size_t>(d)]);
        }
      }
      vt::WriteIndexerKRow(k.data() + t * id, id, k_floor,
                           &k_rows[kRowBytes * static_cast<size_t>(t)]);
      k_scale[static_cast<size_t>(t)] =
          vt::ReadIndexerKRowScale(&k_rows[kRowBytes * static_cast<size_t>(t)], id);
    }

    logits->assign(static_cast<size_t>(tokens * tokens), 0.0F);
    std::vector<int32_t> win_start_i32(win_start.begin(), win_start.end());
    std::vector<int32_t> win_end_i32(win_end.begin(), win_end.end());
    vt::Queue queue{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
    vt::Tensor t_lg = HostTensor(logits->data(), vt::DType::kF32, {tokens, tokens});
    vt::Tensor t_q =
        HostTensor(q_quant.data(), vt::DType::kF32, {tokens, ih, id});
    vt::Tensor t_k = HostTensor(k_rows.data(), vt::DType::kI8, {tokens, id});
    t_k.stride[0] = kRowBytes;  // the cache-row stride: 128 E4M3 + the F32 tail
    vt::Tensor t_w = HostTensor(const_cast<float*>(wproj.data()), vt::DType::kF32,
                                {tokens, ih});
    vt::Tensor t_ws =
        HostTensor(win_start_i32.data(), vt::DType::kI32, {tokens});
    vt::Tensor t_we = HostTensor(win_end_i32.data(), vt::DType::kI32, {tokens});
    vt::Tensor t_qs = HostTensor(q_scale.data(), vt::DType::kF32, {tokens, ih});
    vt::Tensor t_ks = HostTensor(k_scale.data(), vt::DType::kF32, {tokens});
    vt::DsaIndexerLogitsArgs args;
    args.softmax_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(id)));
    args.n_head_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(ih)));
    args.q_scale = &t_qs;
    args.k_scale = &t_ks;
    vt::DsaIndexerLogits(queue, t_lg, t_q, t_k, t_w, t_ws, t_we, args);
  } else {
    *logits = deepseek_v4::DsaIndexerLogits(q, k, folded, win_start, win_end, tokens, tokens, ih, id);
  }
  *selection = deepseek_v4::DsaTopkSelect(*logits, win_start, win_end, tokens, tokens, topk);
}

std::vector<float> NemoChonkDsaForward(const NemoChonkConfig& config,
                                       const NemoChonkDsaWeights& w,
                                       const std::vector<float>& x,
                                       const std::vector<float>& x_normed, int64_t tokens,
                                       NemoChonkDType dtype) {
  const int64_t hidden = config.dim;
  const int64_t heads = config.n_heads;
  const int64_t hd = config.head_dim;
  VT_CHECK(static_cast<int64_t>(x.size()) == tokens * hidden &&
               static_cast<int64_t>(x_normed.size()) == tokens * hidden,
           "NemoChonk DSA mixer: stream size does not match the token count");

  // sparse_mqa.py:740-749: qkv_proj on the PRE-NORM stream (`hidden_states`),
  // split into q [heads*head_dim], k [head_dim] and v [head_dim] - ONE shared
  // KV head (MQA). NoPE at rope_head_dim 0: no rope on either arm.
  const std::vector<float> qkv = Linear(x, w.wq, tokens, hidden, heads * hd, dtype);
  const std::vector<float> key = Linear(x, w.wk, tokens, hidden, hd, dtype);
  const std::vector<float> value = Linear(x, w.wv, tokens, hidden, hd, dtype);

  // fp8_kv_cache=true: the 528-byte [K e4m3 | V e4m3 | the F32 scales] rows the
  // fork's fp8_ds_mla cache stores (sparse_mqa_fp8_cache.py:1-13,31-57 — 528
  // for the 256-wide head). Written per 128-group with power-of-two scales;
  // the rows are the ONLY thing the consumer reads, and — since the W9 TT
  // byte path — the TT arm consumes THE SAME QUANTIZATION as packed
  // SCALED_FP8 rows, so this cache write carries the two pin-window
  // obligations the stage-1 probe measured:
  //   1. the scale floor LIFTS to 2^-23 (vt::Fp8DsMlaEffectiveScaleFloor):
  //      at the fork's default 0.0, 225/512 swept groups land below the pin
  //      window floor and the pin kernel flushes them to SILENT ZEROS — the
  //      lift makes the arms' dequantized values identical, which is what the
  //      token gate holds on;
  //   2. block max |x| <= 57344 = 448·2^7, refused by name: a larger scale
  //      saturates the pin kernel to garbage, and the fork's own ±448 byte
  //      clamp does NOT bound the scale (stage-1 swept table).
  const bool fp8_kv = config.dsa.fp8_kv_cache;
  VT_CHECK(!fp8_kv || hd % 128 == 0,
           "NemoChonk DSA mixer: the fp8_ds_mla rows quantize whole 128-wide "
           "groups (sparse_mqa_fp8_cache.py:12-13); head_dim must be a multiple");
  const float kv_scale_floor = static_cast<float>(vt::Fp8DsMlaEffectiveScaleFloor(
      config.dsa.fp8_kv_cache_scale_floor));
  const int64_t kv_row_bytes = fp8_kv ? vt::Fp8DsMlaForkRowBytes(hd) : 0;
  std::vector<uint8_t> kv_rows(fp8_kv ? kv_row_bytes * static_cast<size_t>(tokens) : 0);
  for (int64_t t = 0; fp8_kv && t < tokens; ++t) {
    const float* k_row = &key[static_cast<size_t>(t * hd)];
    const float* v_row = &value[static_cast<size_t>(t * hd)];
    for (int64_t d = 0; d < hd; ++d) {
      VT_CHECK(std::fabs(k_row[d]) <= vt::kFp8DsMlaPinBlockMax &&
                   std::fabs(v_row[d]) <= vt::kFp8DsMlaPinBlockMax,
               "NemoChonk DSA mixer (FP8 KV cache): token " + std::to_string(t) +
                   " carries |x| > 57344 = 448·2^7 — the pin's SCALED_FP8 scale "
                   "window tops at 2^7 and the pin kernel saturates a larger "
                   "scale to garbage (sparse_sdpa.hpp:57-62 @ 9cca6a3e893); the "
                   "row is refused by name because the fork's ±448 byte clamp "
                   "does not bound the scale");
    }
    vt::WriteFp8DsMlaRow(k_row, v_row, hd, kv_scale_floor,
                         &kv_rows[kv_row_bytes * static_cast<size_t>(t)]);
    VT_CHECK(vt::Fp8DsMlaForkRowScalesInWindow(
                 &kv_rows[kv_row_bytes * static_cast<size_t>(t)], hd),
             "NemoChonk DSA mixer (FP8 KV cache): token " + std::to_string(t) +
                 " quantized to a scale outside the pin window {0} ∪ [2^-23, "
                 "2^7] — the cache-write floor did not lift (the pin kernel "
                 "would flush it to a silent zero)");
  }

  // sparse_mqa.py:803-810: the indexer reads the NORMED stream and fills the
  // topk_indices_buffer ([tokens, topk] ascending, -1 padded).
  std::vector<float> logits;
  std::vector<int64_t> selection;
  NemoChonkDsaIndexer(config, w, x_normed, tokens, dtype, &logits, &selection);
  const int64_t topk = config.dsa.topk;
  const float scale = 1.0F / std::sqrt(static_cast<float>(hd));  // sparse_mqa.py:737,:757

  // The consumer (sparse_mqa.py:1-11): scores use the K half of each SELECTED
  // row; the output is the softmax-weighted sum of the V halves. Softmax over
  // ONLY the selected set, no sink (sparse_mqa.py:617 passes attn_sink None).
  std::vector<float> attn(static_cast<size_t>(tokens * heads * hd), 0.0F);
  std::vector<float> scores(static_cast<size_t>(topk));
  std::vector<float> k_sel, v_sel;  // the rows query t attends, per query
  std::vector<int64_t> sel;
  sel.reserve(static_cast<size_t>(topk));
  for (int64_t t = 0; t < tokens; ++t) {
    sel.clear();
    for (int64_t j = 0; j < topk; ++j) {
      const int64_t s = selection[static_cast<size_t>(t * topk + j)];
      if (s < 0) continue;
      VT_CHECK(s <= t, "NemoChonk DSA mixer: the indexer selected key " +
                           std::to_string(s) + " for query " + std::to_string(t) +
                           ", which is not causal");
      sel.push_back(s);
    }
    VT_CHECK(!sel.empty(), "NemoChonk DSA mixer: query " + std::to_string(t) +
                               " selected no keys at all - a token that attends to nothing "
                               "produces a NaN softmax");
    // The rows this query attends, as the f32 the score loop reads. The FP8
    // cache arm dequantizes the selected rows ONCE per query through the bf16
    // workspace the fork's PREFILL consumer uses (sparse_mqa.py:14-22 —
    // dequantize_rows into bf16, then the bf16 kernel; the power-of-two scales
    // make the dequantization itself exact and the bf16 store is the rounding
    // point the bf16 kernel reads). The non-FP8 arm copies the projections
    // verbatim — one math loop below for both arms, byte-identical on the W7
    // path.
    const size_t n_sel = sel.size();
    k_sel.resize(n_sel * static_cast<size_t>(hd));
    v_sel.resize(n_sel * static_cast<size_t>(hd));
    std::vector<uint16_t> ws_k, ws_v;
    for (size_t j = 0; j < n_sel; ++j) {
      const int64_t s = sel[j];
      float* kd = &k_sel[j * static_cast<size_t>(hd)];
      float* vd = &v_sel[j * static_cast<size_t>(hd)];
      if (fp8_kv) {
        ws_k.resize(n_sel * static_cast<size_t>(hd));
        ws_v.resize(n_sel * static_cast<size_t>(hd));
        vt::DequantFp8DsMlaRow(&kv_rows[kv_row_bytes * static_cast<size_t>(s)], hd,
                               ws_k.data() + j * static_cast<size_t>(hd),
                               ws_v.data() + j * static_cast<size_t>(hd));
        for (int64_t d = 0; d < hd; ++d) {
          kd[d] = vt::BF16ToF32(ws_k[j * static_cast<size_t>(hd) + static_cast<size_t>(d)]);
          vd[d] = vt::BF16ToF32(ws_v[j * static_cast<size_t>(hd) + static_cast<size_t>(d)]);
        }
      } else {
        std::memcpy(kd, &key[static_cast<size_t>(s * hd)],
                    static_cast<size_t>(hd) * sizeof(float));
        std::memcpy(vd, &value[static_cast<size_t>(s * hd)],
                    static_cast<size_t>(hd) * sizeof(float));
      }
    }
    // The attention scores are the MQA q/k dots at head_dim**-0.5 - a DIFFERENT
    // quantity from the indexer logits, whose only job was the selection. Each
    // query head scores the SHARED K with its own q: the softmax is per head
    // over the same selected set.
    for (int64_t h = 0; h < heads; ++h) {
      const float* q_head = &qkv[static_cast<size_t>((t * heads + h) * hd)];
      float best = -std::numeric_limits<float>::infinity();
      for (int64_t j = 0; j < static_cast<int64_t>(sel.size()); ++j) {
        const float* k_row = &k_sel[static_cast<size_t>(j) * static_cast<size_t>(hd)];
        float dot = 0.0F;
        for (int64_t d = 0; d < hd; ++d) {
          dot += q_head[d] * k_row[d];
        }
        scores[static_cast<size_t>(j)] = dot * scale;
        best = std::max(best, scores[static_cast<size_t>(j)]);
      }
      float denom = 0.0F;
      for (int64_t j = 0; j < static_cast<int64_t>(sel.size()); ++j) {
        const float e = std::exp(scores[static_cast<size_t>(j)] - best);
        scores[static_cast<size_t>(j)] = e;
        denom += e;
      }
      float* out_row = &attn[static_cast<size_t>((t * heads + h) * hd)];
      for (int64_t j = 0; j < static_cast<int64_t>(sel.size()); ++j) {
        const float* v_row = &v_sel[static_cast<size_t>(j) * static_cast<size_t>(hd)];
        const float p = scores[static_cast<size_t>(j)] / denom;
        for (int64_t d = 0; d < hd; ++d) {
          out_row[d] += p * v_row[d];
        }
      }
    }
  }
  RoundVec(&attn, dtype);  // the attn_output store upstream makes
  return Linear(attn, w.wo, tokens, heads * hd, hidden, dtype);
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
      // The W7 un-skip: a DSA block's 16 attention tensors load through the
      // reader (the census moves out of `skipped`), so its host store is
      // shape-checked like any other block's. ValidateWeights refuses an
      // unfilled DSA store by naming the first missing field - the loader's
      // contract, not the mechanism refusal (which only the TT arm still
      // carries).
      need(bw.dsa.q_input_norm, hidden, "attention.indexer.q_input_norm.weight");
      need(bw.dsa.q_input_norm_bias, hidden, "attention.indexer.q_input_norm.bias");
      need(bw.dsa.k_norm, config.dsa.head_dim, "attention.indexer.k_norm.weight");
      need(bw.dsa.k_norm_bias, config.dsa.head_dim, "attention.indexer.k_norm.bias");
      need(bw.dsa.wq_b, config.dsa.n_heads * config.dsa.head_dim * hidden,
           "attention.indexer.wq_b.weight");
      need(bw.dsa.index_wk, config.dsa.head_dim * hidden, "attention.indexer.wk.weight");
      need(bw.dsa.weights_proj, config.dsa.n_heads * hidden,
           "attention.indexer.weights_proj.weight");
      need(bw.dsa.wq, config.n_heads * config.head_dim * hidden, "attention.wq (DSA)");
      need(bw.dsa.wk, config.head_dim * hidden, "attention.wk (DSA)");
      need(bw.dsa.wv, config.head_dim * hidden, "attention.wv (DSA)");
      need(bw.dsa.wo, hidden * config.n_heads * config.head_dim, "attention.wo (DSA)");
    }
    need(bw.attn_norm, hidden, "attention_norm");
    need_logits(bw.attn_conn, true, "attention_connection");
    if (!dsa) {
      // A GDP mixer's store; a DSA block's gdp store is legitimately empty
      // (the mixer dispatch is exclusive).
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

namespace {

// The shared decoder body: returns [tokens, hidden] post-final-norm hidden
// states (the tap NemoChonkForwardHidden publishes and the logits form reads).
std::vector<float> NemoChonkForwardBody(const NemoChonkConfig& config,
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
  const NemoChonkDType dtype = weights.dtype;
  const double max_forget = config.residual.max_forget;

  // Embedding repeated into all streams (model.py:798).
  std::vector<float> residual(static_cast<size_t>(tokens * streams * hidden));
  for (int64_t t = 0; t < tokens; ++t) {
    const int64_t id = token_ids[static_cast<size_t>(t)];
    VT_CHECK(id >= 0 && id < config.vocab_size,
             "NemoChonk forward: token id out of range");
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

    // model.py:526-529: the GDP mixer takes the normed stream; everything else
    // is the DSA sparse MQA, whose qkv reads the PRE-norm stream and whose
    // indexer reads the normed one (the W7 wave: the CPU row's refusal is
    // lifted; the TT row still refuses in nemochonk_tt_forward.cpp).
    std::vector<float> mixer_out =
        gdp ? NemoChonkGdpForward(config, bw.gdp, mixer_norm, tokens, dtype)
            : NemoChonkDsaForward(config, bw.dsa, mixer_input, mixer_norm, tokens, dtype);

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
      // The W6 deferred residency interleave, the TT arm's shape
      // (nemochonk_tt_forward.cpp:556-584): a deferred load materializes this
      // block's routed experts immediately before its expert GEMMs and frees
      // them after, so at most one block's ~13 GB coexists on the host. The
      // eager policy (the closure null) is byte-identical to W5/W6. The CPU
      // arm needs this now that it serves DSA blocks: on a deferred model the
      // first MoE block after a lifted DSA mixer would otherwise read an
      // empty expert store.
      const bool streaming = weights.load_layer_experts != nullptr;
      if (streaming) {
        weights.load_layer_experts(b, const_cast<NemoChonkMoEWeights&>(bw.moe));
      }
      std::vector<float> routed = NemoChonkMoeForward(config, bw, shortcut, tokens, dtype);
      if (streaming) {
        NemoChonkFreeLayerExperts(&const_cast<NemoChonkMoEWeights&>(bw.moe));
      }
      std::vector<float> shared = NemoChonkSharedExpert(config, bw.moe, ffn_norm, tokens, dtype);
      update.resize(routed.size());
      for (size_t i = 0; i < routed.size(); ++i) update[i] = routed[i] + shared[i];
    }
    NemoChonkWideWrite(residual, update, tokens, hidden, bw.ffn_conn, max_forget, dtype, &written);
    residual = std::move(written);
  }

  // Final readout + norm (model.py:750-768, :831) - the tap.
  std::vector<float> final_hidden;
  NemoChonkWideReadout(residual, tokens, hidden, weights.readout.read_logit, &final_hidden);
  std::vector<float> normed(static_cast<size_t>(tokens * hidden));
  NemoChonkRmsNorm(final_hidden.data(), weights.final_norm.data(), normed.data(), tokens, hidden,
                   config.norm_eps);
  RoundVec(&normed, dtype);
  return normed;
}

}  // namespace

std::vector<float> NemoChonkForwardHidden(const NemoChonkConfig& config,
                                          const NemoChonkHostWeights& weights,
                                          const std::vector<int32_t>& token_ids) {
  return NemoChonkForwardBody(config, weights, token_ids);
}

std::vector<float> NemoChonkForward(const NemoChonkConfig& config,
                                    const NemoChonkHostWeights& weights,
                                    const std::vector<int32_t>& token_ids) {
  const std::vector<float> hidden = NemoChonkForwardBody(config, weights, token_ids);
  const int64_t tokens = static_cast<int64_t>(token_ids.size());
  return Linear(hidden, weights.output, tokens, config.dim, config.vocab_size,
                NemoChonkDType::kF32);
}

// ─── the GDP speculative-state brick (the W8 MTP wave) ─────────────────────

namespace {

// The conv-state tap widths, in the order the brick concatenates them.
int64_t GdpQWidth(const NemoChonkConfig& c) { return c.gdp.n_qk_heads * c.gdp.qk_head_dim; }
int64_t GdpKWidth(const NemoChonkConfig& c) {
  return c.gdp.n_qk_heads * c.gdp.num_householder * c.gdp.qk_head_dim;
}
int64_t GdpVWidth(const NemoChonkConfig& c) {
  return c.gdp.n_v_heads * c.gdp.num_householder * c.gdp.v_head_dim;
}

}  // namespace

NemoChonkGdpStateShape NemoChonkGdpStateShapeOf(const NemoChonkConfig& c, int64_t num_spec) {
  // gdp.py::state_shape @ 16916ca8: `conv_len = kernel - 1 + num_spec`, the
  // conv_dim the three raw projections share, and the recurrent
  // [v_heads, v_head_dim, qk_head_dim].
  VT_CHECK(num_spec >= 0, "NemoChonk GDP state shape: num_spec must be >= 0");
  NemoChonkGdpStateShape shape;
  shape.conv_rows = GdpQWidth(c) + GdpKWidth(c) + GdpVWidth(c);
  shape.conv_cols = c.gdp.conv_kernel_size - 1 + num_spec;
  shape.recurrent_elems = c.gdp.n_v_heads * c.gdp.v_head_dim * c.gdp.qk_head_dim;
  return shape;
}

void NemoChonkGdpStateStep(const NemoChonkConfig& c, const NemoChonkGdpWeights& w,
                           const std::vector<float>& x, NemoChonkDType dtype,
                           NemoChonkGdpLayerState* state, std::vector<float>* out) {
  const int64_t hidden = c.dim;
  const int64_t heads = c.gdp.n_v_heads;
  const int64_t qk_dim = c.gdp.qk_head_dim;
  const int64_t v_dim = c.gdp.v_head_dim;
  const int64_t householder = c.gdp.num_householder;
  const int64_t kernel = c.gdp.conv_kernel_size;
  const int64_t q_width = GdpQWidth(c);
  const int64_t k_width = GdpKWidth(c);
  const int64_t v_width = GdpVWidth(c);
  const int64_t gate_width = heads * v_dim;
  VT_CHECK(static_cast<int64_t>(x.size()) == hidden,
           "NemoChonk GDP state step: x is not one [hidden] row");
  const int64_t channels = state->conv_rows;
  const int64_t conv_len = state->conv_cols;
  VT_CHECK(channels == q_width + k_width + v_width,
           "NemoChonk GDP state step: conv_rows " + std::to_string(channels) +
               " is not the conv_dim " + std::to_string(q_width + k_width + v_width));
  VT_CHECK(conv_len >= kernel,
           "NemoChonk GDP state step: the conv window is shorter than the kernel");
  VT_CHECK(static_cast<int64_t>(state->conv.size()) == channels * conv_len,
           "NemoChonk GDP state step: the conv window is not [conv_rows, conv_cols]");
  VT_CHECK(static_cast<int64_t>(state->recurrent.size()) == heads * v_dim * qk_dim,
           "NemoChonk GDP state step: the recurrent slot is not [heads, v_dim, qk_dim]");

  // The raw projections (gdp.py's in_proj split; the batch form's
  // nemochonk_forward.cpp:228-231). One token, so the Linear stores round the
  // same values the batch form's whole-sequence Linear call rounds.
  const std::vector<float> q_raw = Linear(x, w.wq, 1, hidden, q_width, dtype);
  const std::vector<float> k_raw = Linear(x, w.wk, 1, hidden, k_width, dtype);
  const std::vector<float> v_raw = Linear(x, w.wv, 1, hidden, v_width, dtype);
  const std::vector<float> gate = Linear(x, w.wo_gate, 1, hidden, gate_width, dtype);

  // The conv window advance: shift every channel's row left by one and append
  // this token's raw tap at the end; the output reads the last `kernel`
  // columns. The taps are the RAW projections - the state the fork's conv
  // cache carries (causal_conv1d's conv_state), not the activated outputs.
  float* conv = state->conv.data();
  for (int64_t ch = 0; ch < channels; ++ch) {
    float* row = conv + ch * conv_len;
    std::memmove(row, row + 1, sizeof(float) * static_cast<size_t>(conv_len - 1));
  }
  // Each channel's new tap lands at THAT channel's row end (a flat memcpy
  // here would run across the channel rows and scramble the windows).
  for (int64_t i = 0; i < q_width; ++i) {
    conv[static_cast<size_t>(i * conv_len + (conv_len - 1))] = q_raw[static_cast<size_t>(i)];
  }
  for (int64_t i = 0; i < k_width; ++i) {
    conv[static_cast<size_t>((q_width + i) * conv_len + (conv_len - 1))] =
        k_raw[static_cast<size_t>(i)];
  }
  for (int64_t i = 0; i < v_width; ++i) {
    conv[static_cast<size_t>((q_width + k_width + i) * conv_len + (conv_len - 1))] =
        v_raw[static_cast<size_t>(i)];
  }

  // The conv + SiLU over the last `kernel` columns, per section (the batch
  // form's CausalConvSilu at nemochonk_forward.cpp:93-107, one token of it).
  std::vector<float> q_conv(static_cast<size_t>(q_width));
  std::vector<float> k_conv(static_cast<size_t>(k_width));
  std::vector<float> v_conv(static_cast<size_t>(v_width));
  auto conv_silu = [&](const float* taps, const std::vector<float>& cw, int64_t width,
                       std::vector<float>* dst) {
    for (int64_t ch = 0; ch < width; ++ch) {
      const float* crow = taps + ch * conv_len;
      float acc = 0.0F;
      for (int64_t j = 0; j < kernel; ++j) {
        acc += cw[static_cast<size_t>(ch * kernel + j)] *
               crow[conv_len - kernel + j];
      }
      (*dst)[static_cast<size_t>(ch)] = RoundStore(Silu(acc), dtype);
    }
  };
  conv_silu(conv, w.q_conv, q_width, &q_conv);
  conv_silu(conv + q_width * conv_len, w.k_conv, k_width, &k_conv);
  conv_silu(conv + (q_width + k_width) * conv_len, w.v_conv, v_width, &v_conv);

  // The decay and beta (the batch form's nemochonk_forward.cpp:238-258).
  const std::vector<float> decay_raw = Linear(x, w.w_decay, 1, hidden, heads, NemoChonkDType::kF32);
  const std::vector<float> beta_raw =
      Linear(x, w.w_beta, 1, hidden, heads * householder, NemoChonkDType::kF32);
  std::vector<float> g(static_cast<size_t>(heads));
  for (int64_t h = 0; h < heads; ++h) {
    const float decay = decay_raw[static_cast<size_t>(h)];
    float log_decay = -std::exp(w.a_log[static_cast<size_t>(h)]) *
                      Softplus(decay + w.dt_bias[static_cast<size_t>(h)]);  // gdp.py:678
    if (c.gdp.decay_lower_bound) {
      log_decay = std::max(log_decay, static_cast<float>(*c.gdp.decay_lower_bound));
    }
    g[static_cast<size_t>(h)] = log_decay;
  }
  std::vector<float> beta(static_cast<size_t>(heads * householder));
  for (size_t i = 0; i < beta.size(); ++i) beta[i] = Sigmoid(beta_raw[i]);

  // The Householder recurrence through the persistent slot (tokens = 1: decay
  // applies on the first step and q reads on the last, exactly as the batch
  // loop's per-token body runs).
  std::vector<float> core;
  NemoChonkGdpRecurrence(q_conv, k_conv, v_conv, g, beta, /*tokens=*/1, heads, householder, qk_dim,
                         v_dim, &state->recurrent, &core);

  // o_norm (norm_before_gate = false) then wo (the batch form's :265-270).
  std::vector<float> gated(core.size());
  for (size_t i = 0; i < core.size(); ++i) gated[i] = core[i] * Silu(gate[i]);
  std::vector<float> normed;
  RmsNormGroups(gated, w.o_norm, 1, v_dim, c.norm_eps, dtype, &normed);
  *out = Linear(normed, w.wo, 1, gate_width, hidden, dtype);
}

void NemoChonkGdpStateCopy(const NemoChonkGdpLayerState& src, NemoChonkGdpLayerState* dst) {
  // gated_delta_net_state_copy_func: BOTH states, by value - the conv window
  // (with its geometry: a slot without conv_rows/conv_cols cannot step) and
  // the recurrent slot. The depth-slot snapshot the engine wave composes.
  VT_CHECK(dst != nullptr, "NemoChonk GDP state copy: null destination");
  dst->conv_rows = src.conv_rows;
  dst->conv_cols = src.conv_cols;
  dst->conv = src.conv;
  dst->recurrent = src.recurrent;
}

void NemoChonkGdpStateRollback(const NemoChonkConfig& c, int64_t num_rejected,
                               NemoChonkGdpLayerState* state) {
  VT_CHECK(state != nullptr, "NemoChonk GDP state rollback: null state");
  const int64_t channels = state->conv_rows;
  const int64_t conv_len = state->conv_cols;
  VT_CHECK(channels > 0 && conv_len > 0 &&
               static_cast<int64_t>(state->conv.size()) == channels * conv_len,
           "NemoChonk GDP state rollback: the state carries no conv window");
  VT_CHECK(num_rejected >= 0,
           "NemoChonk GDP state rollback: num_rejected must be >= 0");
  // The extra columns beyond kernel - 1 exist for exactly this
  // (gdp.py:958-960): a rollback shifts the window right, so the last
  // kernel-1 columns hold again the taps the accepted prefix left. Deeper
  // than the window, the vacated columns are don't-care; they are refilled
  // with the row's oldest survivor so the state stays a pure function of the
  // accepted sequence.
  if (num_rejected == 0) return;
  // The speculative capacity is the columns beyond the kernel - 1 base
  // window: rolling back more taps than the state kept is a caller bug.
  const int64_t capacity = conv_len - (c.gdp.conv_kernel_size - 1);
  VT_CHECK(num_rejected <= capacity,
           "NemoChonk GDP state rollback: num_rejected " + std::to_string(num_rejected) +
               " exceeds the conv window's speculative columns " + std::to_string(capacity));
  float* conv = state->conv.data();
  for (int64_t ch = 0; ch < channels; ++ch) {
    float* row = conv + ch * conv_len;
    std::memmove(row + num_rejected, row,
                 sizeof(float) * static_cast<size_t>(conv_len - num_rejected));
    for (int64_t i = 0; i < num_rejected; ++i) row[i] = row[num_rejected];
  }
}

}  // namespace vllm
