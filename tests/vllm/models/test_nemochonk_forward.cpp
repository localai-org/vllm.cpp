// NemoChonk (Mistral 5 Nano) W1 gate: the CPU text forward's mechanisms -
// wide residual, clamped squared-ReLU, the score-space router, the GDP
// (Householder gated-delta) recurrence - the DSA refusal, the whole tiny model
// forward, the weight name map against the W0 census fixture, and the
// materialized contract.
//
// Every reference here is an INDEPENDENT transcription of the upstream formula
// in double, never a second call of the code under test and never a helper both
// arms share. Upstream: Mistral's vLLM fork at 16916ca8
// (vllm/models/mistral/mistral_large5/nvidia/{wide_residual,mlp,moe,gdp}.py,
// vllm/third_party/flash_linear_attention/ops/fused_recurrent.py).
// Row NEW-CANDIDATE-PORTS, issue ISSUE-LOCAL-01MA3MHP2TKAS0MR48QRSSS2Q1.
#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "vllm/model_executor/models/nemochonk.h"
#include "vllm/model_executor/models/nemochonk_forward.h"
#include "vllm/model_executor/models/nemochonk_weights.h"

namespace {

using nlohmann::json;
using vllm::NemoChonkBlockWeights;
using vllm::NemoChonkConfig;
using vllm::NemoChonkDType;
using vllm::NemoChonkHostWeights;
using vllm::NemoChonkWideResidual;

constexpr double kTol = 1e-5;

// Deterministic pseudo-random fill: small, signed, no zeros-only tensors.
std::vector<float> Fill(size_t n, int seed) {
  std::vector<float> v(n);
  uint32_t state = 2166136261u + static_cast<uint32_t>(seed) * 2654435761u;
  for (size_t i = 0; i < n; ++i) {
    state = state * 1664525u + 1013904223u;
    v[i] = static_cast<float>((static_cast<int32_t>(state >> 8) % 2001) - 1000) / 1200.0f;
  }
  return v;
}

vllm::NemoChonkWideResidual Connection(int streams, int seed) {
  vllm::NemoChonkWideResidual c;
  c.read_logit = Fill(static_cast<size_t>(streams), seed);
  c.write_logit = Fill(static_cast<size_t>(streams), seed + 1);
  c.retention_logit = Fill(static_cast<size_t>(streams), seed + 2);
  return c;
}

// The tiny params.json, parsed through the W0 parser so the schedule is real.
NemoChonkConfig TinyConfig(const std::string& pattern) {
  std::string sharing;
  for (size_t i = 0; i < pattern.size(); ++i) {
    if (i != 0) sharing += ",";
    sharing += pattern[i] == '*' ? "full" : "off";
  }
  const json params = {
      {"dim", 8},
      {"n_layers", static_cast<int64_t>(pattern.size())},
      {"head_dim", 8},
      {"hidden_dim", 16},
      {"n_heads", 2},
      {"n_kv_heads", 1},
      {"vocab_size", 12},
      {"max_position_embeddings", 16},
      {"rope_theta", 10000.0},
      {"norm_eps", 1e-5},
      {"tied_embeddings", false},
      {"nope", "nope"},
      {"ffn_type", "squared_relu"},
      {"layer_naming_convention", "megatron"},
      {"squared_relu_tanh_clamp_scale", 16.0},
      {"hybrid_layer_pattern", pattern},
      {"dsa",
       {{"topk", 8},
        {"n_heads", 2},
        {"head_dim", 4},
        {"rope_head_dim", 0},
        {"norm_eps", 1e-6},
        {"match_nope", true},
        {"ssmax_scaling", false},
        {"sharing", sharing},
        {"fp8_indexer", true},
        {"fp8_kv_cache", true}}},
      {"moe",
       {{"num_experts", 2},
        {"num_experts_per_tok", 1},
        {"expert_hidden_dim", 6},
        {"num_shared_experts", 1},
        {"expert_latent_dim", 4},
        {"routed_scale", 3.16},
        {"expert_latent_rms_norm", true},
        {"shortcut_moe_pos1", true},
        {"use_load_balancing_bias", true},
        {"experts_fake_quant", "mxfp4"},
        {"renorm_strategy", "NORMALIZED_SIGMOID"},
        {"router_bias_space", "score"}}},
      {"gdp",
       {{"n_qk_heads", 2},
        {"n_v_heads", 2},
        {"qk_head_dim", 4},
        {"v_head_dim", 3},
        {"conv_kernel_size", 4},
        {"num_householder", 3},
        {"output_gate", "mamba2"},
        {"decay", {{"activation", "softplus"}, {"lower_bound", nullptr}}}}},
      {"residual",
       {{"wide_residual",
         {{"num_residuals", 2},
          {"write_init_scale", 0.01},
          {"retention", {{"init", 0.999}, {"max_forget", 0.1}}}}}}},
      {"mtp",
       {{"n_layers", 1},
        {"depth", 3},
        {"is_moe", true},
        {"dsa",
         {{"topk", 8},
          {"n_heads", 2},
          {"head_dim", 4},
          {"rope_head_dim", 0},
          {"norm_eps", 1e-6},
          {"match_nope", true},
          {"fp8_indexer", true},
          {"fp8_kv_cache", false}}}}},
      {"vision_encoder",
       {{"hidden_size", 8},
        {"intermediate_size", 16},
        {"num_hidden_layers", 1},
        {"num_attention_heads", 2},
        {"patch_size", 4},
        {"image_size", 8},
        {"spatial_merge_size", 1}}},
      {"quantization",
       {{"qformat_weight", "fp8_e4m3"},
        {"qscheme_weight", "BLOCK"},
        {"block_size_in", 32},
        {"block_size_out", 1},
        {"use_ue8m0_for_qscales", true}}},
  };
  return vllm::ParseNemoChonkParamsJson(params);
}

NemoChonkHostWeights TinyWeights(const NemoChonkConfig& c) {
  NemoChonkHostWeights w;
  w.dtype = NemoChonkDType::kF32;
  const int64_t hidden = c.dim;
  const int64_t vocab = c.vocab_size;
  const int64_t streams = c.residual.num_residuals;
  w.embed = Fill(static_cast<size_t>(vocab * hidden), 1);
  w.output = Fill(static_cast<size_t>(vocab * hidden), 2);
  w.final_norm = Fill(static_cast<size_t>(hidden), 3);
  w.readout.read_logit = Fill(static_cast<size_t>(streams), 4);
  w.blocks.resize(static_cast<size_t>(c.schedule.num_blocks));

  const int64_t heads = c.gdp.n_v_heads;
  const int64_t qk = c.gdp.qk_head_dim;
  const int64_t vd = c.gdp.v_head_dim;
  const int64_t hh = c.gdp.num_householder;
  const int64_t kernel = c.gdp.conv_kernel_size;
  const int64_t q_width = c.gdp.n_qk_heads * qk;
  const int64_t k_width = c.gdp.n_qk_heads * hh * qk;
  const int64_t v_width = heads * hh * vd;
  const int64_t gate_width = heads * vd;
  const int64_t latent = c.moe.expert_latent_dim;
  const int64_t expert_hidden = c.moe.expert_hidden_dim;
  const int64_t shared_hidden = expert_hidden * c.moe.num_shared_experts;

  int seed = 10;
  for (int64_t b = 0; b < c.schedule.num_blocks; ++b) {
    NemoChonkBlockWeights& bw = w.blocks[static_cast<size_t>(b)];
    bw.attn_norm = Fill(static_cast<size_t>(hidden), seed++);
    bw.attn_conn = Connection(static_cast<int>(streams), seed);
    seed += 3;
    if (c.schedule.mixer_types[static_cast<size_t>(b)] == "linear_attention") {
      bw.gdp.wq = Fill(static_cast<size_t>(q_width * hidden), seed++);
      bw.gdp.wk = Fill(static_cast<size_t>(k_width * hidden), seed++);
      bw.gdp.wv = Fill(static_cast<size_t>(v_width * hidden), seed++);
      bw.gdp.wo_gate = Fill(static_cast<size_t>(gate_width * hidden), seed++);
      bw.gdp.wo = Fill(static_cast<size_t>(hidden * gate_width), seed++);
      bw.gdp.q_conv = Fill(static_cast<size_t>(q_width * kernel), seed++);
      bw.gdp.k_conv = Fill(static_cast<size_t>(k_width * kernel), seed++);
      bw.gdp.v_conv = Fill(static_cast<size_t>(v_width * kernel), seed++);
      bw.gdp.w_decay = Fill(static_cast<size_t>(heads * hidden), seed++);
      bw.gdp.w_beta = Fill(static_cast<size_t>(heads * hh * hidden), seed++);
      bw.gdp.a_log = Fill(static_cast<size_t>(heads), seed++);
      bw.gdp.dt_bias = Fill(static_cast<size_t>(heads), seed++);
      bw.gdp.o_norm = Fill(static_cast<size_t>(gate_width), seed++);
    }
    const std::string& ffn = c.schedule.ffn_types[static_cast<size_t>(b)];
    if (ffn == "none") continue;
    bw.ffn_norm = Fill(static_cast<size_t>(hidden), seed++);
    bw.ffn_conn = Connection(static_cast<int>(streams), seed);
    seed += 3;
    if (ffn == "dense") {
      bw.dense_w1 = Fill(static_cast<size_t>(c.hidden_dim * hidden), seed++);
      bw.dense_w2 = Fill(static_cast<size_t>(hidden * c.hidden_dim), seed++);
    } else {
      bw.shortcut_reader.read_logit = Fill(static_cast<size_t>(streams), seed++);
      bw.shortcut_norm = Fill(static_cast<size_t>(hidden), seed++);
      bw.moe.gate = Fill(static_cast<size_t>(c.moe.num_experts * hidden), seed++);
      bw.moe.router_bias = Fill(static_cast<size_t>(c.moe.num_experts), seed++);
      bw.moe.experts.resize(static_cast<size_t>(c.moe.num_experts));
      for (auto& e : bw.moe.experts) {
        e.w1 = Fill(static_cast<size_t>(expert_hidden * latent), seed++);
        e.w2 = Fill(static_cast<size_t>(latent * expert_hidden), seed++);
      }
      bw.moe.down = Fill(static_cast<size_t>(latent * hidden), seed++);
      bw.moe.norm = Fill(static_cast<size_t>(latent), seed++);
      bw.moe.up = Fill(static_cast<size_t>(hidden * latent), seed++);
      bw.moe.shared_w1 = Fill(static_cast<size_t>(shared_hidden * hidden), seed++);
      bw.moe.shared_w2 = Fill(static_cast<size_t>(hidden * shared_hidden), seed++);
    }
  }
  w.materialized = true;
  return w;
}

// ─── independent references (double), transcribed from upstream ──────────────

double RefSigmoid(double x) {
  return 1.0 / (1.0 + std::exp(-x));
}

std::vector<double> RefWideWrite(const std::vector<double>& streams,
                                 const std::vector<double>& update, int tokens, int hidden,
                                 const NemoChonkWideResidual& conn, double max_forget) {
  const int s_n = static_cast<int>(conn.read_logit.size());
  std::vector<double> out(streams.size());
  for (int s = 0; s < s_n; ++s) {
    const double write = 2.0 * RefSigmoid(conn.write_logit[static_cast<size_t>(s)]);
    const double retention =
        1.0 - max_forget * RefSigmoid(-conn.retention_logit[static_cast<size_t>(s)]);
    for (int t = 0; t < tokens; ++t) {
      for (int h = 0; h < hidden; ++h) {
        const size_t i = (static_cast<size_t>(t) * s_n + s) * hidden + h;
        out[i] = streams[i] * retention + update[static_cast<size_t>(t * hidden + h)] * write;
      }
    }
  }
  return out;
}

std::vector<double> RefWideRead(const std::vector<double>& streams, int tokens, int hidden,
                                const std::vector<float>& read_logit) {
  const int s_n = static_cast<int>(read_logit.size());
  std::vector<double> out(static_cast<size_t>(tokens * hidden), 0.0);
  for (int t = 0; t < tokens; ++t) {
    for (int s = 0; s < s_n; ++s) {
      const double f = RefSigmoid(read_logit[static_cast<size_t>(s)]);
      for (int h = 0; h < hidden; ++h) {
        out[static_cast<size_t>(t * hidden + h)] +=
            f * streams[(static_cast<size_t>(t) * s_n + s) * hidden + h];
      }
    }
  }
  return out;
}

// fused_recurrent.py:131-151: l2norm(q), l2norm(k), q*=scale, decay, delta,
// update, read. g is already the log decay.
std::vector<double> RefGdp(const std::vector<double>& q, const std::vector<double>& k,
                           const std::vector<double>& v, const std::vector<double>& g,
                           const std::vector<double>& beta, int tokens, int heads, int hh, int dk,
                           int dv, std::vector<double>* state, std::vector<double>* out) {
  const double scale = 1.0 / std::sqrt(static_cast<double>(dk));
  out->assign(static_cast<size_t>(tokens * heads * dv), 0.0);
  for (int t = 0; t < tokens; ++t) {
    for (int h = 0; h < heads; ++h) {
      double* s = state->data() + static_cast<size_t>(h * dv * dk);
      double qn[64];
      double kn[64];
      double qsq = 0.0;
      for (int d = 0; d < dk; ++d) {
        const double qv = q[(static_cast<size_t>(t * heads + h)) * dk + d];
        qsq += qv * qv;
      }
      for (int d = 0; d < dk; ++d) {
        qn[d] = q[(static_cast<size_t>(t * heads + h)) * dk + d] * scale / std::sqrt(qsq + 1e-6);
      }
      for (int step = 0; step < hh; ++step) {
        const size_t kbase = ((static_cast<size_t>(t) * heads + h) * hh + step) * dk;
        double ksq = 0.0;
        for (int d = 0; d < dk; ++d) ksq += k[kbase + d] * k[kbase + d];
        for (int d = 0; d < dk; ++d) kn[d] = k[kbase + d] / std::sqrt(ksq + 1e-6);
        const size_t vbase = ((static_cast<size_t>(t) * heads + h) * hh + step) * dv;
        const double b = beta[(static_cast<size_t>(t) * heads + h) * hh + step];
        const double decay = std::exp(g[static_cast<size_t>(t * heads + h)]);
        for (int vi = 0; vi < dv; ++vi) {
          double* srow = s + static_cast<size_t>(vi * dk);
          if (step == 0) {
            for (int d = 0; d < dk; ++d) srow[d] *= decay;
          }
          double dot = 0.0;
          for (int d = 0; d < dk; ++d) dot += srow[d] * kn[d];
          const double delta = (v[vbase + vi] - dot) * b;
          for (int d = 0; d < dk; ++d) srow[d] += delta * kn[d];
        }
      }
      for (int vi = 0; vi < dv; ++vi) {
        double acc = 0.0;
        for (int d = 0; d < dk; ++d) acc += s[static_cast<size_t>(vi * dk + d)] * qn[d];
        (*out)[static_cast<size_t>((t * heads + h) * dv + vi)] = acc;
      }
    }
  }
  return *out;
}

bool Contains(const std::string& s, const std::string& sub) {
  return s.find(sub) != std::string::npos;
}

std::string FixturePath(const char* name) {
  return std::string(NEMOCHONK_FIXTURE_DIR) + "/" + name;
}

}  // namespace

TEST_CASE("NemoChonk wide residual read and write mirror the fork formulas") {
  const int tokens = 3, hidden = 4, streams = 2;
  NemoChonkWideResidual conn;
  conn.read_logit = {0.3F, -0.7F};
  conn.write_logit = {-0.2F, 0.5F};
  conn.retention_logit = {0.4F, -1.1F};
  const double max_forget = 0.1;

  const std::vector<float> s = Fill(static_cast<size_t>(tokens * streams * hidden), 7);
  const std::vector<float> upd = Fill(static_cast<size_t>(tokens * hidden), 8);

  std::vector<double> sd(s.begin(), s.end());
  std::vector<double> ud(upd.begin(), upd.end());

  std::vector<float> got_read;
  vllm::NemoChonkWideRead(s, tokens, hidden, conn.read_logit, &got_read);
  const std::vector<double> want_read = RefWideRead(sd, tokens, hidden, conn.read_logit);
  REQUIRE(got_read.size() == want_read.size());
  for (size_t i = 0; i < got_read.size(); ++i) {
    CHECK_MESSAGE(std::fabs(got_read[i] - want_read[i]) < kTol, "read index ", i);
  }

  std::vector<float> got_write;
  vllm::NemoChonkWideWrite(s, upd, tokens, hidden, conn, max_forget, NemoChonkDType::kF32,
                           &got_write);
  const std::vector<double> want_write = RefWideWrite(sd, ud, tokens, hidden, conn, max_forget);
  REQUIRE(got_write.size() == want_write.size());
  for (size_t i = 0; i < got_write.size(); ++i) {
    CHECK_MESSAGE(std::fabs(got_write[i] - want_write[i]) < kTol, "write index ", i);
  }
}

TEST_CASE("NemoChonk clamped squared-ReLU mirrors relu(scale*tanh(x/scale))^2") {
  std::vector<float> x = {-40.0F, -3.0F, -0.5F, 0.0F, 0.5F, 3.0F, 40.0F};
  const double scale = 16.0;
  const std::vector<float> orig = x;
  vllm::NemoChonkClampedRelu2(&x, scale, NemoChonkDType::kF32, false);
  for (size_t i = 0; i < x.size(); ++i) {
    const double clamped = scale * std::tanh(static_cast<double>(orig[i]) / scale);
    const double want = std::max(0.0, clamped) * std::max(0.0, clamped);
    CHECK_MESSAGE(std::fabs(x[i] - want) < kTol, "index ", i);
  }
  // The clamp is real: a huge input saturates at scale^2 instead of growing.
  std::vector<float> big = {10000.0F};
  vllm::NemoChonkClampedRelu2(&big, scale, NemoChonkDType::kF32, false);
  CHECK(std::fabs(big[0] - scale * scale) < 1e-2);
}

TEST_CASE("NemoChonk router selects in score space and renormalizes unbiased scores") {
  // Two experts. sigmoid(logits) = {0.731, 0.269}; bias {0, 0.5}.
  // score space keys {0.731, 0.769} -> expert 1; logit space keys {1, 0.5}
  // -> expert 0. This is the case the two spaces disagree on.
  const std::vector<float> logits = {1.0F, -1.0F};
  const std::vector<float> bias = {0.0F, 0.5F};
  const double routed_scale = 3.16;
  std::vector<int32_t> ids;
  std::vector<float> weights;

  vllm::NemoChonkRouter(logits, 1, 2, bias, 1, routed_scale, "score", &ids, &weights);
  REQUIRE(ids.size() == 1);
  CHECK(ids[0] == 1);
  // Weight is the UNbiased sigmoid of expert 1 (0.269), renormalized over the
  // single selected expert and scaled: 0.269/0.269*3.16.
  CHECK(std::fabs(weights[0] - static_cast<float>(routed_scale)) < 1e-5);

  vllm::NemoChonkRouter(logits, 1, 2, bias, 1, routed_scale, "logit", &ids, &weights);
  CHECK(ids[0] == 0);
  // Even in logit space the weight is the unbiased score of expert 0.
  CHECK(std::fabs(weights[0] - static_cast<float>(routed_scale)) < 1e-5);

  // Top-2 keeps both and renormalizes their scores to sum to routed_scale.
  vllm::NemoChonkRouter(logits, 1, 2, bias, 2, routed_scale, "score", &ids, &weights);
  REQUIRE(weights.size() == 2);
  CHECK(std::fabs((weights[0] + weights[1]) - static_cast<float>(routed_scale)) < 1e-5);
}

TEST_CASE("NemoChonk GDP recurrence mirrors the Householder gated-delta loop") {
  const int tokens = 2, heads = 1, hh = 3, dk = 3, dv = 2;
  const auto q = Fill(static_cast<size_t>(tokens * heads * dk), 21);
  const auto k = Fill(static_cast<size_t>(tokens * heads * hh * dk), 22);
  const auto v = Fill(static_cast<size_t>(tokens * heads * hh * dv), 23);
  const auto g = Fill(static_cast<size_t>(tokens * heads), 24);
  const auto beta = Fill(static_cast<size_t>(tokens * heads * hh), 25);
  const auto state0 = Fill(static_cast<size_t>(heads * dv * dk), 26);

  std::vector<float> state = state0;
  std::vector<float> out;
  vllm::NemoChonkGdpRecurrence(q, k, v, g, beta, tokens, heads, hh, dk, dv, &state, &out);

  std::vector<double> ref_state(state0.begin(), state0.end());
  std::vector<double> ref_out;
  RefGdp(std::vector<double>(q.begin(), q.end()), std::vector<double>(k.begin(), k.end()),
         std::vector<double>(v.begin(), v.end()), std::vector<double>(g.begin(), g.end()),
         std::vector<double>(beta.begin(), beta.end()), tokens, heads, hh, dk, dv, &ref_state,
         &ref_out);

  REQUIRE(out.size() == ref_out.size());
  for (size_t i = 0; i < out.size(); ++i) {
    CHECK_MESSAGE(std::fabs(out[i] - ref_out[i]) < kTol, "output index ", i);
  }
  REQUIRE(state.size() == ref_state.size());
  for (size_t i = 0; i < state.size(); ++i) {
    CHECK_MESSAGE(std::fabs(state[i] - ref_state[i]) < kTol, "state index ", i);
  }

  // The decay really is first-step-only: a run with decay on every step differs.
  std::vector<double> wrong_state(state0.begin(), state0.end());
  for (int t = 0; t < tokens; ++t) {
    for (int h = 0; h < heads; ++h) {
      double* s = wrong_state.data() + static_cast<size_t>(h * dv * dk);
      const double decay = std::exp(g[static_cast<size_t>(t * heads + h)]);
      for (int step = 0; step < hh; ++step) {
        for (int vi = 0; vi < dv; ++vi) {
          double* srow = s + static_cast<size_t>(vi * dk);
          for (int d = 0; d < dk; ++d) srow[d] *= decay;
        }
      }
    }
  }
  bool differs = false;
  for (size_t i = 0; i < ref_state.size(); ++i) {
    differs = differs || std::fabs(ref_state[i] - wrong_state[i]) > 1e-6;
  }
  CHECK(differs);
}

TEST_CASE("NemoChonk DSA sublayer refuses by name") {
  const NemoChonkConfig config = TinyConfig("*");
  NemoChonkHostWeights weights;
  weights.dtype = NemoChonkDType::kF32;
  weights.embed = Fill(static_cast<size_t>(config.vocab_size * config.dim), 1);
  weights.output = Fill(static_cast<size_t>(config.vocab_size * config.dim), 2);
  weights.final_norm = Fill(static_cast<size_t>(config.dim), 3);
  weights.readout.read_logit = Fill(static_cast<size_t>(config.residual.num_residuals), 4);
  weights.blocks.resize(1);
  weights.blocks[0].attn_norm = Fill(static_cast<size_t>(config.dim), 5);
  weights.blocks[0].attn_conn = Connection(static_cast<int>(config.residual.num_residuals), 6);
  weights.materialized = true;

  try {
    (void)vllm::NemoChonkForward(config, weights, {1, 2});
    FAIL("the DSA sublayer did not refuse");
  } catch (const std::exception& e) {
    const std::string message = e.what();
    CHECK(Contains(message, "DSA"));
    CHECK(Contains(message, "sublayer 0"));
    CHECK(Contains(message, "NEW-CANDIDATE-PORTS"));
  }
}

TEST_CASE("NemoChonk tiny text model forward runs and is shaped") {
  const NemoChonkConfig config = TinyConfig("MEM-");
  const NemoChonkHostWeights weights = TinyWeights(config);
  const std::vector<int32_t> ids = {1, 2, 3};
  const std::vector<float> logits = vllm::NemoChonkForward(config, weights, ids);
  REQUIRE(logits.size() == ids.size() * static_cast<size_t>(config.vocab_size));
  for (float value : logits) CHECK(std::isfinite(value));

  // Not a constant: two different prompts produce different logits.
  const std::vector<float> other = vllm::NemoChonkForward(config, weights, {3, 2, 1});
  bool differs = false;
  for (size_t i = 0; i < logits.size(); ++i) differs = differs || logits[i] != other[i];
  CHECK(differs);

  // The bf16 activation arm also runs (the released model dtype).
  NemoChonkHostWeights bf16 = weights;
  bf16.dtype = NemoChonkDType::kBF16;
  const std::vector<float> bf16_logits = vllm::NemoChonkForward(config, bf16, ids);
  REQUIRE(bf16_logits.size() == logits.size());
  for (float value : bf16_logits) CHECK(std::isfinite(value));
}

TEST_CASE("NemoChonk forward refuses unmaterialized or mis-sized weights by name") {
  const NemoChonkConfig config = TinyConfig("MEM-");
  NemoChonkHostWeights weights = TinyWeights(config);
  weights.materialized = false;
  CHECK_THROWS_WITH_AS(vllm::NemoChonkForward(config, weights, {1}),
                       doctest::Contains("not materialized"), std::runtime_error);

  weights = TinyWeights(config);
  weights.blocks[1].dense_w1.pop_back();
  CHECK_THROWS_WITH_AS(vllm::NemoChonkForward(config, weights, {1}),
                       doctest::Contains("ffn.ffn.w1"), std::runtime_error);
}

TEST_CASE("NemoChonk name map accounts for every tensor in the W0 census") {
  std::ifstream in(FixturePath("nemochonk-index-census.json"));
  REQUIRE_MESSAGE(in, "cannot open the census fixture");
  json fixture;
  in >> fixture;

  int checked = 0;
  for (const std::string name : fixture.at("globals")) {
    CHECK(vllm::ClassifyNemoChonkTensorName(name) != vllm::NemoChonkNameKind::kUnknown);
    ++checked;
  }
  for (const auto& [group, info] : fixture.at("layer_groups").items()) {
    (void)group;
    for (const int64_t index : info.at("indices")) {
      for (const std::string suffix : info.at("suffixes")) {
        const std::string name = "layers." + std::to_string(index) + "." + suffix;
        CHECK(vllm::ClassifyNemoChonkTensorName(name) != vllm::NemoChonkNameKind::kUnknown);
        ++checked;
      }
    }
  }
  for (const std::string suffix : fixture.at("mtp").at("non_expert_suffixes")) {
    CHECK(vllm::ClassifyNemoChonkTensorName("mtp_layers.0." + suffix) ==
          vllm::NemoChonkNameKind::kMtp);
    ++checked;
  }
  for (const std::string suffix : fixture.at("vision_encoder").at("layer_suffixes")) {
    CHECK(vllm::ClassifyNemoChonkTensorName("vision_encoder.0." + suffix) ==
          vllm::NemoChonkNameKind::kVision);
    ++checked;
  }
  CHECK(checked > 100);
}
