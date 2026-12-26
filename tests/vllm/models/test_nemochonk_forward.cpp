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
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "support/process_id.h"  // vllm_test::ProcessId, for a unique temp file
#include "nemochonk_tiny_ckpt.h"  // nemochonk_test::{TinyConfig,TinyCheckpoint,BuildSt,StTempFile}
#include "vllm/model_executor/model_loader/safetensors_reader.h"
#include "vllm/model_executor/models/nemochonk.h"
#include "vllm/model_executor/models/nemochonk_forward.h"
#include "vllm/model_executor/models/nemochonk_weights.h"
#include "vt/dtype.h"  // F32ToBF16 / BF16ToF32 (the real BF16 dense arm's bytes)

namespace {

using nlohmann::json;
using vllm::NemoChonkBlockWeights;
using vllm::NemoChonkConfig;
using vllm::NemoChonkDType;
using vllm::NemoChonkHostWeights;
using vllm::NemoChonkTensorClass;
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
        {"spatial_merge_size", 1},
        // Values of the pinned tests/fixtures/nemochonk/params.json:59-61.
        {"image_token_id", 10},
        {"image_break_token_id", 12},
        {"image_end_token_id", 13}}},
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

// ─── W1 repair (fresh review): the mixer/FFN/MoE mechanisms and the whole
// forward, each against its own double transcription, and the loader's name
// admission over the FULL W0 census. ──────────────────────────────────────

namespace {

using vllm::NemoChonkGdpWeights;
using vllm::NemoChonkMoEWeights;
using vllm::SafetensorsFile;

double RefSiluD(double x) { return x / (1.0 + std::exp(-x)); }

double RefSoftplusD(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }

std::vector<double> ToD(const std::vector<float>& v) {
  return std::vector<double>(v.begin(), v.end());
}

// out[m,n] = x[m,k] @ w[n,k]^T, the torch Linear orientation.
std::vector<double> RefLinear(const std::vector<double>& x, const std::vector<float>& w, int64_t m,
                              int64_t k, int64_t n) {
  std::vector<double> out(static_cast<size_t>(m * n), 0.0);
  for (int64_t mi = 0; mi < m; ++mi) {
    for (int64_t ni = 0; ni < n; ++ni) {
      double acc = 0.0;
      for (int64_t ki = 0; ki < k; ++ki) {
        acc += x[static_cast<size_t>(mi * k + ki)] *
               static_cast<double>(w[static_cast<size_t>(ni * k + ki)]);
      }
      out[static_cast<size_t>(mi * n + ni)] = acc;
    }
  }
  return out;
}

// layernorm.py RMSNorm: x * rsqrt(mean(x^2) + eps) * weight.
std::vector<double> RefRmsNorm(const std::vector<double>& x, const std::vector<float>& w,
                              int64_t rows, int64_t cols, double eps) {
  std::vector<double> out(x.size(), 0.0);
  for (int64_t r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (int64_t c = 0; c < cols; ++c) {
      const double v = x[static_cast<size_t>(r * cols + c)];
      ss += v * v;
    }
    const double rstd = 1.0 / std::sqrt(ss / static_cast<double>(cols) + eps);
    for (int64_t c = 0; c < cols; ++c) {
      out[static_cast<size_t>(r * cols + c)] =
          x[static_cast<size_t>(r * cols + c)] * rstd * static_cast<double>(w[static_cast<size_t>(c)]);
    }
  }
  return out;
}

// RMSNormGated with a group per value head and norm_before_gate = false.
std::vector<double> RefRmsNormGroups(const std::vector<double>& x, const std::vector<float>& w,
                                    int64_t rows, int64_t group_size, double eps) {
  const int64_t cols = static_cast<int64_t>(w.size());
  const int64_t groups = cols / group_size;
  std::vector<double> out(x.size(), 0.0);
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t g = 0; g < groups; ++g) {
      double ss = 0.0;
      for (int64_t d = 0; d < group_size; ++d) {
        const double v = x[static_cast<size_t>(r * cols + g * group_size + d)];
        ss += v * v;
      }
      const double rstd = 1.0 / std::sqrt(ss / static_cast<double>(group_size) + eps);
      for (int64_t d = 0; d < group_size; ++d) {
        const size_t i = static_cast<size_t>(r * cols + g * group_size + d);
        out[i] = x[i] * rstd * static_cast<double>(w[static_cast<size_t>(g * group_size + d)]);
      }
    }
  }
  return out;
}

// The causal depthwise conv as F.conv1d over [state | x] in file tap order,
// then SiLU.
std::vector<double> RefConvSilu(const std::vector<double>& x, const std::vector<float>& w,
                                int64_t tokens, int64_t channels, int64_t kernel) {
  std::vector<double> out(static_cast<size_t>(tokens * channels), 0.0);
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t c = 0; c < channels; ++c) {
      double acc = 0.0;
      for (int64_t j = 0; j < kernel; ++j) {
        const int64_t src = t - (kernel - 1) + j;
        if (src >= 0) {
          acc += static_cast<double>(w[static_cast<size_t>(c * kernel + j)]) *
                 x[static_cast<size_t>(src * channels + c)];
        }
      }
      out[static_cast<size_t>(t * channels + c)] = RefSiluD(acc);
    }
  }
  return out;
}

void RefRelu2(std::vector<double>* x, double scale) {
  for (double& v : *x) {
    const double clamped = scale * std::tanh(v / scale);
    const double relu = clamped > 0.0 ? clamped : 0.0;
    v = relu * relu;
  }
}

void RefRouter(const std::vector<double>& logits, int64_t tokens, int64_t experts,
               const std::vector<float>& bias, int64_t top_k, double routed_scale,
               const std::string& bias_space, std::vector<int32_t>* ids,
               std::vector<double>* weights) {
  ids->assign(static_cast<size_t>(tokens * top_k), 0);
  weights->assign(static_cast<size_t>(tokens * top_k), 0.0);
  for (int64_t t = 0; t < tokens; ++t) {
    std::vector<double> scores(static_cast<size_t>(experts));
    std::vector<double> keys(static_cast<size_t>(experts));
    for (int64_t e = 0; e < experts; ++e) {
      const double logit = logits[static_cast<size_t>(t * experts + e)];
      scores[static_cast<size_t>(e)] = RefSigmoid(logit);
      // moe.py:181-185: an empty bias is the fork's `router_biases is None`,
      // and the selection keys are then the plain sigmoid scores.
      keys[static_cast<size_t>(e)] =
          bias.empty()
              ? scores[static_cast<size_t>(e)]
              : (bias_space == "score" ? scores[static_cast<size_t>(e)] +
                                             static_cast<double>(bias[static_cast<size_t>(e)])
                                       : logit + static_cast<double>(bias[static_cast<size_t>(e)]));
    }
    for (int64_t j = 0; j < top_k; ++j) {
      int64_t best = -1;
      for (int64_t e = 0; e < experts; ++e) {
        bool taken = false;
        for (int64_t p = 0; p < j; ++p) {
          taken = taken || (*ids)[static_cast<size_t>(t * top_k + p)] == e;
        }
        if (taken) continue;
        if (best < 0 || keys[static_cast<size_t>(e)] > keys[static_cast<size_t>(best)]) best = e;
      }
      (*ids)[static_cast<size_t>(t * top_k + j)] = static_cast<int32_t>(best);
    }
    double sum = 0.0;
    for (int64_t j = 0; j < top_k; ++j) {
      const int64_t e = (*ids)[static_cast<size_t>(t * top_k + j)];
      (*weights)[static_cast<size_t>(t * top_k + j)] = scores[static_cast<size_t>(e)];
      sum += scores[static_cast<size_t>(e)];
    }
    for (int64_t j = 0; j < top_k; ++j) {
      (*weights)[static_cast<size_t>(t * top_k + j)] =
          (*weights)[static_cast<size_t>(t * top_k + j)] / sum * routed_scale;
    }
  }
}

std::vector<double> RefDenseFfn(const NemoChonkConfig& c, const NemoChonkBlockWeights& b,
                                const std::vector<double>& x, int64_t tokens) {
  const int64_t hidden = c.dim;
  const int64_t inter = c.hidden_dim;
  std::vector<double> h = RefLinear(x, b.dense_w1, tokens, hidden, inter);
  RefRelu2(&h, c.squared_relu_tanh_clamp_scale);
  return RefLinear(h, b.dense_w2, tokens, inter, hidden);
}

std::vector<double> RefShared(const NemoChonkConfig& c, const NemoChonkMoEWeights& w,
                              const std::vector<double>& x, int64_t tokens) {
  const int64_t hidden = c.dim;
  const int64_t inter = c.moe.expert_hidden_dim * c.moe.num_shared_experts;
  std::vector<double> h = RefLinear(x, w.shared_w1, tokens, hidden, inter);
  RefRelu2(&h, c.squared_relu_tanh_clamp_scale);
  return RefLinear(h, w.shared_w2, tokens, inter, hidden);
}

std::vector<double> RefMoe(const NemoChonkConfig& c, const NemoChonkBlockWeights& b,
                           const std::vector<double>& shortcut, int64_t tokens) {
  const int64_t hidden = c.dim;
  const int64_t latent = c.moe.expert_latent_dim;
  const int64_t inter = c.moe.expert_hidden_dim;
  const int64_t experts = c.moe.num_experts;
  const int64_t top_k = c.moe.num_experts_per_tok;

  const std::vector<double> logits = RefLinear(shortcut, b.moe.gate, tokens, hidden, experts);
  std::vector<int32_t> ids;
  std::vector<double> weights;
  // moe.py:314-318: `router_biases` is None when the config's
  // `use_load_balancing_bias` is false, whatever the checkpoint carries.
  const std::vector<float> no_bias;
  RefRouter(logits, tokens, experts, c.moe.use_load_balancing_bias ? b.moe.router_bias : no_bias,
            top_k, c.moe.routed_scale, c.moe.router_bias_space, &ids, &weights);

  const std::vector<double> routed_x = RefLinear(shortcut, b.moe.down, tokens, hidden, latent);
  std::vector<double> routed(static_cast<size_t>(tokens * latent), 0.0);
  for (int64_t t = 0; t < tokens; ++t) {
    const std::vector<double> row(routed_x.begin() + t * latent,
                                  routed_x.begin() + (t + 1) * latent);
    for (int64_t j = 0; j < top_k; ++j) {
      const int64_t e = ids[static_cast<size_t>(t * top_k + j)];
      const double weight = weights[static_cast<size_t>(t * top_k + j)];
      const vllm::NemoChonkExpertWeights& ew = b.moe.experts[static_cast<size_t>(e)];
      std::vector<double> h = RefLinear(row, ew.w1, 1, latent, inter);
      RefRelu2(&h, c.squared_relu_tanh_clamp_scale);
      const std::vector<double> o = RefLinear(h, ew.w2, 1, inter, latent);
      for (int64_t d = 0; d < latent; ++d) {
        routed[static_cast<size_t>(t * latent + d)] += weight * o[static_cast<size_t>(d)];
      }
    }
  }
  const std::vector<double> normed =
      c.moe.expert_latent_rms_norm
          ? RefRmsNorm(routed, b.moe.norm, tokens, latent, c.norm_eps)
          : routed;
  return RefLinear(normed, b.moe.up, tokens, latent, hidden);
}

std::vector<double> RefGdpMixer(const NemoChonkConfig& c, const NemoChonkGdpWeights& w,
                                const std::vector<double>& x, int64_t tokens) {
  const int64_t hidden = c.dim;
  const int64_t heads = c.gdp.n_v_heads;
  const int64_t qk = c.gdp.qk_head_dim;
  const int64_t vd = c.gdp.v_head_dim;
  const int64_t hh = c.gdp.num_householder;
  const int64_t kernel = c.gdp.conv_kernel_size;
  const int64_t q_width = c.gdp.n_qk_heads * qk;
  const int64_t k_width = c.gdp.n_qk_heads * hh * qk;
  const int64_t v_width = heads * hh * vd;
  const int64_t gate_width = heads * vd;

  const std::vector<double> q_raw = RefLinear(x, w.wq, tokens, hidden, q_width);
  const std::vector<double> k_raw = RefLinear(x, w.wk, tokens, hidden, k_width);
  const std::vector<double> v_raw = RefLinear(x, w.wv, tokens, hidden, v_width);
  const std::vector<double> gate = RefLinear(x, w.wo_gate, tokens, hidden, gate_width);
  const std::vector<double> q_conv = RefConvSilu(q_raw, w.q_conv, tokens, q_width, kernel);
  const std::vector<double> k_conv = RefConvSilu(k_raw, w.k_conv, tokens, k_width, kernel);
  const std::vector<double> v_conv = RefConvSilu(v_raw, w.v_conv, tokens, v_width, kernel);

  const std::vector<double> decay_raw = RefLinear(x, w.w_decay, tokens, hidden, heads);
  const std::vector<double> beta_raw = RefLinear(x, w.w_beta, tokens, hidden, heads * hh);

  std::vector<double> g(static_cast<size_t>(tokens * heads));
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t h = 0; h < heads; ++h) {
      double log_decay =
          -std::exp(static_cast<double>(w.a_log[static_cast<size_t>(h)])) *
          RefSoftplusD(decay_raw[static_cast<size_t>(t * heads + h)] +
                       static_cast<double>(w.dt_bias[static_cast<size_t>(h)]));
      if (c.gdp.decay_lower_bound) log_decay = std::max(log_decay, *c.gdp.decay_lower_bound);
      g[static_cast<size_t>(t * heads + h)] = log_decay;
    }
  }
  std::vector<double> beta(beta_raw.size());
  for (size_t i = 0; i < beta.size(); ++i) beta[i] = RefSigmoid(beta_raw[i]);

  std::vector<double> state(static_cast<size_t>(heads * vd * qk), 0.0);
  std::vector<double> core;
  RefGdp(q_conv, k_conv, v_conv, g, beta, tokens, heads, hh, qk, vd, &state, &core);

  std::vector<double> gated(core.size());
  for (size_t i = 0; i < core.size(); ++i) gated[i] = core[i] * RefSiluD(gate[i]);
  const std::vector<double> normed = RefRmsNormGroups(gated, w.o_norm, tokens, vd, c.norm_eps);
  return RefLinear(normed, w.wo, tokens, gate_width, hidden);
}

std::vector<double> RefForward(const NemoChonkConfig& c, const NemoChonkHostWeights& w,
                               const std::vector<int32_t>& ids) {
  const int64_t tokens = static_cast<int64_t>(ids.size());
  const int64_t hidden = c.dim;
  const int64_t streams = c.residual.num_residuals;
  const int64_t vocab = c.vocab_size;
  std::vector<double> residual(static_cast<size_t>(tokens * streams * hidden));
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t s = 0; s < streams; ++s) {
      for (int64_t h = 0; h < hidden; ++h) {
        residual[static_cast<size_t>((t * streams + s) * hidden + h)] =
            static_cast<double>(w.embed[static_cast<size_t>(ids[static_cast<size_t>(t)] * hidden + h)]);
      }
    }
  }
  for (int64_t b = 0; b < c.schedule.num_blocks; ++b) {
    const NemoChonkBlockWeights& bw = w.blocks[static_cast<size_t>(b)];
    const std::string& ffn = c.schedule.ffn_types[static_cast<size_t>(b)];

    const std::vector<double> mixer_input =
        RefWideRead(residual, static_cast<int>(tokens), static_cast<int>(hidden),
                    bw.attn_conn.read_logit);
    const std::vector<double> mixer_norm =
        RefRmsNorm(mixer_input, bw.attn_norm, tokens, hidden, c.norm_eps);

    std::vector<double> shortcut;
    if (ffn == "moe") {
      shortcut = RefRmsNorm(
          RefWideRead(residual, static_cast<int>(tokens), static_cast<int>(hidden),
                      bw.shortcut_reader.read_logit),
          bw.shortcut_norm, tokens, hidden, c.norm_eps);
    }

    const std::vector<double> mixer_out = RefGdpMixer(c, bw.gdp, mixer_norm, tokens);
    residual = RefWideWrite(residual, mixer_out, static_cast<int>(tokens), static_cast<int>(hidden),
                            bw.attn_conn, c.residual.max_forget);

    if (ffn == "none") continue;

    const std::vector<double> ffn_input =
        RefWideRead(residual, static_cast<int>(tokens), static_cast<int>(hidden),
                    bw.ffn_conn.read_logit);
    const std::vector<double> ffn_norm =
        RefRmsNorm(ffn_input, bw.ffn_norm, tokens, hidden, c.norm_eps);

    std::vector<double> update;
    if (ffn == "dense") {
      update = RefDenseFfn(c, bw, ffn_norm, tokens);
    } else {
      const std::vector<double> routed = RefMoe(c, bw, shortcut, tokens);
      const std::vector<double> shared = RefShared(c, bw.moe, ffn_norm, tokens);
      update.resize(routed.size());
      for (size_t i = 0; i < routed.size(); ++i) update[i] = routed[i] + shared[i];
    }
    residual = RefWideWrite(residual, update, static_cast<int>(tokens), static_cast<int>(hidden),
                            bw.ffn_conn, c.residual.max_forget);
  }

  const std::vector<double> final_hidden =
      RefWideRead(residual, static_cast<int>(tokens), static_cast<int>(hidden),
                  w.readout.read_logit);
  const std::vector<double> normed =
      RefRmsNorm(final_hidden, w.final_norm, tokens, hidden, c.norm_eps);
  return RefLinear(normed, w.output, tokens, hidden, vocab);
}

// ─── the synthetic safetensors shard ───────────────────────────────────────

struct FixtureTensor {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

std::string BuildSafetensors(const std::vector<FixtureTensor>& tensors) {
  nlohmann::json header = nlohmann::json::object();
  std::string payload;
  for (const FixtureTensor& t : tensors) {
    const size_t begin = payload.size();
    payload.append(reinterpret_cast<const char*>(t.bytes.data()), t.bytes.size());
    header[t.name] = {{"dtype", t.dtype},
                      {"shape", t.shape},
                      {"data_offsets", {begin, payload.size()}}};
  }
  const std::string head = header.dump();
  std::string out(8, '\0');
  for (int i = 0; i < 8; ++i) out[static_cast<size_t>(i)] = static_cast<char>((head.size() >> (8 * i)) & 0xff);
  return out + head + payload;
}

class TempSafetensors {
 public:
  explicit TempSafetensors(const std::vector<FixtureTensor>& tensors) {
    path_ = std::filesystem::temp_directory_path() /
            ("nemochonk_w1_" + std::to_string(vllm_test::ProcessId()) + "_" +
             std::to_string(counter_++));
    const std::string bytes = BuildSafetensors(tensors);
    std::ofstream out(path_, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.close();
    if (!out) throw std::runtime_error("failed to write the nemochonk fixture shard");
  }
  ~TempSafetensors() {
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
  }
  TempSafetensors(const TempSafetensors&) = delete;
  TempSafetensors& operator=(const TempSafetensors&) = delete;

  SafetensorsFile Open() const { return SafetensorsFile::Open(path_.string()); }

 private:
  static inline int counter_ = 0;
  std::filesystem::path path_;
};

bool EndsWith(const std::string& s, const std::string& p) {
  return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

// The census fixture as a flat name set: globals + every layer group. The
// `dsa_moe` indices are left out - the loader refuses a DSA block whole.
std::vector<std::string> CensusTextNames() {
  std::ifstream in(FixturePath("nemochonk-index-census.json"));
  REQUIRE_MESSAGE(in, "cannot open the census fixture");
  json fixture;
  in >> fixture;
  std::vector<std::string> names;
  for (const std::string name : fixture.at("globals")) names.push_back(name);
  for (const auto& [group, info] : fixture.at("layer_groups").items()) {
    if (group == "dsa_moe") continue;
    for (const int64_t index : info.at("indices")) {
      for (const std::string suffix : info.at("suffixes")) {
        names.push_back("layers." + std::to_string(index) + "." + suffix);
      }
    }
  }
  return names;
}

// Minimal-but-legal stub bytes: this test gates NAME admission, so a tensor
// only needs the shape its loader branch validates (the qscale pair and the
// packed MXFP4 expert), and one element everywhere else.
FixtureTensor CensusStub(const std::string& name, const std::set<std::string>& names) {
  FixtureTensor t;
  t.name = name;
  if (EndsWith(name, ".qscale_weight")) {
    t.dtype = "F8_E8M0";
    t.shape = {2, 1};
    t.bytes.assign(2, 0x7f);
  } else if (names.count(name.substr(0, name.size() - 7) + ".qscale_weight") != 0) {
    t.dtype = "F8_E4M3";
    t.shape = {2, 32};
    t.bytes.assign(64, 0x01);
  } else if (name.find(".experts.") != std::string::npos && EndsWith(name, ".weight")) {
    t.dtype = "U8";
    t.shape = {4, 16};
    t.bytes.assign(64, 0x11);
  } else if (name.find(".experts.") != std::string::npos && EndsWith(name, ".weight_scale")) {
    t.dtype = "F8_E8M0";
    t.shape = {4, 1};
    t.bytes.assign(4, 0x7f);
  } else if (EndsWith(name, ".weight")) {
    // Every other linear weight is read as a 2-D matrix, qscale or not.
    t.dtype = "F32";
    t.shape = {2, 32};
    t.bytes.assign(256, 0);
  } else {
    t.dtype = "F32";
    t.shape = {1};
    t.bytes.assign(4, 0);
  }
  return t;
}

}  // namespace

TEST_CASE("NemoChonk dense FFN runs w1 then w2 against the double path") {
  const NemoChonkConfig config = TinyConfig("M-");
  const NemoChonkHostWeights weights = TinyWeights(config);
  const int64_t tokens = 2;
  const int64_t hidden = config.dim;
  const std::vector<float> xf = Fill(static_cast<size_t>(tokens * hidden), 41);
  const std::vector<float> got =
      vllm::NemoChonkDenseFfn(config, weights.blocks[0], xf, tokens, NemoChonkDType::kF32);
  const std::vector<double> want = RefDenseFfn(config, weights.blocks[0], ToD(xf), tokens);
  REQUIRE(got.size() == want.size());
  for (size_t i = 0; i < got.size(); ++i) {
    CHECK_MESSAGE(std::fabs(got[i] - want[i]) < kTol, "dense index ", i);
  }
}

TEST_CASE("NemoChonk MoE combine latent norm order and shared expert mirror the double path") {
  const NemoChonkConfig config = TinyConfig("ME");
  const NemoChonkHostWeights weights = TinyWeights(config);
  const NemoChonkBlockWeights& block = weights.blocks[0];
  const int64_t tokens = 3;
  const int64_t hidden = config.dim;
  const std::vector<float> shortcutf = Fill(static_cast<size_t>(tokens * hidden), 51);
  const std::vector<float> inputf = Fill(static_cast<size_t>(tokens * hidden), 52);

  const std::vector<float> got =
      vllm::NemoChonkMoeForward(config, block, shortcutf, tokens, NemoChonkDType::kF32);
  const std::vector<double> want = RefMoe(config, block, ToD(shortcutf), tokens);
  REQUIRE(got.size() == want.size());
  for (size_t i = 0; i < got.size(); ++i) {
    CHECK_MESSAGE(std::fabs(got[i] - want[i]) < kTol, "moe index ", i);
  }

  const std::vector<float> got_shared =
      vllm::NemoChonkSharedExpert(config, block.moe, inputf, tokens, NemoChonkDType::kF32);
  const std::vector<double> want_shared = RefShared(config, block.moe, ToD(inputf), tokens);
  REQUIRE(got_shared.size() == want_shared.size());
  for (size_t i = 0; i < got_shared.size(); ++i) {
    CHECK_MESSAGE(std::fabs(got_shared[i] - want_shared[i]) < kTol, "shared index ", i);
  }

  // The latent RMSNorm really sits between the combine and the up projection
  // (moe.py:450-451): normalizing AFTER `up` changes the answer. The norm
  // weight has one entry per latent channel (moe.py:326), so the after-`up`
  // norm over the hidden channels can read the same weight only where the
  // latent is as wide as the hidden. A square latent makes the two orders
  // differ in the order alone. On the 4-wide latent above, an after-`up` norm
  // reads 4 entries past `routed_expert_norm`.
  json square_params = config.raw;
  square_params["moe"]["expert_latent_dim"] = config.dim;
  NemoChonkConfig square = vllm::ParseNemoChonkParamsJson(square_params);
  const NemoChonkHostWeights square_weights = TinyWeights(square);
  const NemoChonkBlockWeights& square_block = square_weights.blocks[0];
  REQUIRE(square_block.moe.norm.size() == static_cast<size_t>(square.dim));
  const std::vector<double> shortcut_d = ToD(shortcutf);
  const std::vector<float> square_got =
      vllm::NemoChonkMoeForward(square, square_block, shortcutf, tokens, NemoChonkDType::kF32);
  // The order the code under test must take: up(norm(combine)).
  const std::vector<double> before = RefMoe(square, square_block, shortcut_d, tokens);
  REQUIRE(square_got.size() == before.size());
  for (size_t i = 0; i < before.size(); ++i) {
    CHECK_MESSAGE(std::fabs(square_got[i] - before[i]) < kTol, "moe square index ", i);
  }
  // The other order is norm(up(combine)). With the flag off, RefMoe returns
  // up(combine) and applies no norm.
  square.moe.expert_latent_rms_norm = false;
  const std::vector<double> up_raw = RefMoe(square, square_block, shortcut_d, tokens);
  const std::vector<double> after =
      RefRmsNorm(up_raw, square_block.moe.norm, tokens, square.dim, square.norm_eps);
  REQUIRE(after.size() == square_got.size());
  bool differs = false;
  for (size_t i = 0; i < square_got.size(); ++i) {
    differs = differs || std::fabs(square_got[i] - after[i]) > 1e-6;
  }
  CHECK_MESSAGE(differs,
                "the output equals norm(up(combine)): the norm follows `up`, or the "
                "two orders coincide on this fixture");
}

TEST_CASE("NemoChonk MoE without a load-balancing bias routes on the plain scores") {
  // nvidia/moe.py:314-318: `router_biases` is None when the config's
  // `use_load_balancing_bias` is false. The router then selects on the plain
  // sigmoid scores, and `bias_space` decides nothing (moe.py:181-185).
  // sigmoid(logits) = {0.731, 0.269} on the logits of the score-space test
  // case, so the selection is expert 0 in both spaces. The bias {0, 0.5} in
  // score space selects expert 1 instead.
  const std::vector<float> logits = {1.0F, -1.0F};
  const std::vector<float> no_bias;
  const double routed_scale = 3.16;
  std::vector<int32_t> ids;
  std::vector<float> weights;
  for (const char* bias_space : {"score", "logit"}) {
    vllm::NemoChonkRouter(logits, 1, 2, no_bias, 1, routed_scale, bias_space, &ids, &weights);
    REQUIRE(ids.size() == 1);
    CHECK(ids[0] == 0);
    // The weight is the unbiased score of the one selected expert, renormalized
    // over itself and scaled.
    CHECK(std::fabs(weights[0] - static_cast<float>(routed_scale)) < 1e-5);
  }
  // Top-2 keeps both experts and renormalizes their scores to routed_scale.
  vllm::NemoChonkRouter(logits, 1, 2, no_bias, 2, routed_scale, "score", &ids, &weights);
  REQUIRE(weights.size() == 2);
  CHECK(ids[0] == 0);
  CHECK(ids[1] == 1);
  const double s0 = RefSigmoid(1.0);
  const double s1 = RefSigmoid(-1.0);
  CHECK(std::fabs(weights[0] - routed_scale * s0 / (s0 + s1)) < 1e-5);
  CHECK(std::fabs(weights[1] - routed_scale * s1 / (s0 + s1)) < 1e-5);

  // The routed path on a parsed config whose flag is false and whose weights
  // carry no bias. TinyWeights fills a bias for every MoE block, so the bias
  // is removed here: a checkpoint of this config carries none.
  json params = TinyConfig("ME").raw;
  params["moe"]["use_load_balancing_bias"] = false;
  const NemoChonkConfig unbiased = vllm::ParseNemoChonkParamsJson(params);
  REQUIRE_FALSE(unbiased.moe.use_load_balancing_bias);
  NemoChonkHostWeights no_bias_weights = TinyWeights(unbiased);
  for (NemoChonkBlockWeights& block : no_bias_weights.blocks) {
    block.moe.router_bias.clear();
  }
  const NemoChonkBlockWeights& block = no_bias_weights.blocks[0];
  REQUIRE(block.moe.router_bias.empty());
  const int64_t tokens = 3;
  const int64_t hidden = unbiased.dim;
  const std::vector<float> shortcutf = Fill(static_cast<size_t>(tokens * hidden), 71);
  const std::vector<float> got =
      vllm::NemoChonkMoeForward(unbiased, block, shortcutf, tokens, NemoChonkDType::kF32);
  const std::vector<double> want = RefMoe(unbiased, block, ToD(shortcutf), tokens);
  REQUIRE(got.size() == want.size());
  for (size_t i = 0; i < got.size(); ++i) {
    CHECK_MESSAGE(std::fabs(got[i] - want[i]) < kTol, "moe no-bias index ", i);
  }

  // The control, on an input with fixed router logits. A zero gate except
  // gate[1][0] = -1 gives logits {0, -1} for a shortcut of ones, so the scores
  // are {0.5, 0.269} and the unbiased selection is expert 0 for every token. A
  // bias of {0, 0.5} in score space moves the keys to {0.5, 0.769} and the
  // selection to expert 1. Each arm matches its reference, and the two outputs
  // differ, so the match above is not a fixture where the bias decides nothing.
  NemoChonkConfig biased = unbiased;
  biased.moe.use_load_balancing_bias = true;
  NemoChonkBlockWeights fixed = block;
  fixed.moe.gate.assign(fixed.moe.gate.size(), 0.0F);
  REQUIRE(fixed.moe.gate.size() == static_cast<size_t>(2 * hidden));
  fixed.moe.gate[static_cast<size_t>(hidden)] = -1.0F;  // expert 1, input 0
  const std::vector<float> ones(static_cast<size_t>(tokens * hidden), 1.0F);
  const std::vector<double> ones_d(ones.begin(), ones.end());
  const std::vector<float> fixed_unbiased =
      vllm::NemoChonkMoeForward(unbiased, fixed, ones, tokens, NemoChonkDType::kF32);
  const std::vector<double> fixed_unbiased_want = RefMoe(unbiased, fixed, ones_d, tokens);
  REQUIRE(fixed_unbiased.size() == fixed_unbiased_want.size());
  for (size_t i = 0; i < fixed_unbiased.size(); ++i) {
    CHECK_MESSAGE(std::fabs(fixed_unbiased[i] - fixed_unbiased_want[i]) < kTol,
                  "moe fixed no-bias index ", i);
  }
  NemoChonkBlockWeights fixed_biased = fixed;
  fixed_biased.moe.router_bias = {0.0F, 0.5F};
  const std::vector<float> fixed_got_biased =
      vllm::NemoChonkMoeForward(biased, fixed_biased, ones, tokens, NemoChonkDType::kF32);
  const std::vector<double> fixed_biased_want = RefMoe(biased, fixed_biased, ones_d, tokens);
  REQUIRE(fixed_got_biased.size() == fixed_biased_want.size());
  for (size_t i = 0; i < fixed_got_biased.size(); ++i) {
    CHECK_MESSAGE(std::fabs(fixed_got_biased[i] - fixed_biased_want[i]) < kTol,
                  "moe fixed biased index ", i);
  }
  REQUIRE(fixed_got_biased.size() == fixed_unbiased.size());
  bool differs = false;
  for (size_t i = 0; i < fixed_unbiased.size(); ++i) {
    differs = differs || std::fabs(fixed_got_biased[i] - fixed_unbiased[i]) > kTol;
  }
  CHECK_MESSAGE(differs, "the bias decides nothing on fixed router logits");
}

TEST_CASE("NemoChonk forward runs a config without a load-balancing bias") {
  // nvidia/moe.py:314-318: `router_biases` is None when the config's
  // `use_load_balancing_bias` is false, so such a checkpoint carries no
  // `router_biases` tensor and the forward must not require one. With the flag
  // true the parameter exists and the weight stays required.
  json params = TinyConfig("ME").raw;
  params["moe"]["use_load_balancing_bias"] = false;
  const NemoChonkConfig unbiased = vllm::ParseNemoChonkParamsJson(params);
  REQUIRE(unbiased.moe.num_experts == 2);
  const std::vector<int32_t> ids = {1, 2, 3};

  NemoChonkHostWeights no_bias = TinyWeights(unbiased);
  for (NemoChonkBlockWeights& block : no_bias.blocks) block.moe.router_bias.clear();
  const std::vector<float> logits = vllm::NemoChonkForward(unbiased, no_bias, ids);
  const std::vector<double> want = RefForward(unbiased, no_bias, ids);
  REQUIRE(logits.size() == want.size());
  for (size_t i = 0; i < logits.size(); ++i) {
    CHECK_MESSAGE(std::fabs(logits[i] - want[i]) < kTol, "logit no-bias index ", i);
  }

  // The flag decides, not the presence of the tensor. In score space this bias
  // selects expert 1 for every token, because the scores stay in (0, 1). A
  // checkpoint that keeps such tensors with the flag false runs the path that
  // carries none, because the fork's parameter is None either way.
  NemoChonkConfig biased = unbiased;
  biased.moe.use_load_balancing_bias = true;
  NemoChonkHostWeights kept = no_bias;
  kept.blocks[0].moe.router_bias = {-2.0F, 2.0F};
  const std::vector<float> kept_logits = vllm::NemoChonkForward(unbiased, kept, ids);
  REQUIRE(kept_logits.size() == logits.size());
  for (size_t i = 0; i < logits.size(); ++i) {
    CHECK_MESSAGE(std::fabs(kept_logits[i] - logits[i]) < kTol, "logit kept-bias index ", i);
  }

  // The control: the same weights with the flag true apply the bias, follow the
  // biased reference, and differ from the unbiased logits. So the match above
  // does not come from a fixture where the bias decides nothing.
  const std::vector<float> biased_logits = vllm::NemoChonkForward(biased, kept, ids);
  const std::vector<double> biased_want = RefForward(biased, kept, ids);
  REQUIRE(biased_logits.size() == biased_want.size());
  for (size_t i = 0; i < biased_logits.size(); ++i) {
    CHECK_MESSAGE(std::fabs(biased_logits[i] - biased_want[i]) < kTol, "logit biased index ", i);
  }
  bool differs = false;
  for (size_t i = 0; i < logits.size(); ++i) {
    differs = differs || std::fabs(biased_logits[i] - logits[i]) > kTol;
  }
  CHECK_MESSAGE(differs, "the bias changes no logit on this fixture");

  // With the flag true the bias weight is still required, by name.
  CHECK_THROWS_WITH_AS(vllm::NemoChonkForward(biased, no_bias, {1}),
                       doctest::Contains("router_biases"), std::runtime_error);
}

TEST_CASE("NemoChonk GDP mixer conv SiLU softplus decay and o_norm mirror the double loop") {
  NemoChonkConfig config = TinyConfig("M");
  const NemoChonkHostWeights weights = TinyWeights(config);
  const int64_t tokens = 3;
  const int64_t hidden = config.dim;
  const std::vector<float> xf = Fill(static_cast<size_t>(tokens * hidden), 61);
  const std::vector<double> xd = ToD(xf);

  const std::vector<float> got =
      vllm::NemoChonkGdpForward(config, weights.blocks[0].gdp, xf, tokens, NemoChonkDType::kF32);
  const std::vector<double> want = RefGdpMixer(config, weights.blocks[0].gdp, xd, tokens);
  REQUIRE(got.size() == want.size());
  for (size_t i = 0; i < got.size(); ++i) {
    CHECK_MESSAGE(std::fabs(got[i] - want[i]) < kTol, "gdp index ", i);
  }

  // gdp.py:679-680: a non-null lower_bound clamps the log decay up, so the same
  // weights with the bound set must produce a different mixer output.
  bool decay_differs = false;
  config.gdp.decay_lower_bound = -0.01;
  const std::vector<float> clamped =
      vllm::NemoChonkGdpForward(config, weights.blocks[0].gdp, xf, tokens, NemoChonkDType::kF32);
  const std::vector<double> want_clamped = RefGdpMixer(config, weights.blocks[0].gdp, xd, tokens);
  for (size_t i = 0; i < clamped.size(); ++i) {
    CHECK_MESSAGE(std::fabs(clamped[i] - want_clamped[i]) < kTol, "clamped index ", i);
  }
  for (size_t i = 0; i < clamped.size(); ++i) decay_differs = decay_differs || clamped[i] != got[i];
  CHECK_MESSAGE(decay_differs, "lower_bound did not bind");
}

TEST_CASE("NemoChonk gdp.decay.lower_bound parses and clamps") {
  const NemoChonkConfig real = vllm::ParseNemoChonkParamsFile(FixturePath("params.json"));
  // The pinned params.json carries null, so no clamp is applied on real weights.
  CHECK_FALSE(real.gdp.decay_lower_bound.has_value());

  const NemoChonkConfig tiny = TinyConfig("M");
  CHECK_FALSE(tiny.gdp.decay_lower_bound.has_value());

  json params = tiny.raw;
  params["gdp"]["decay"]["lower_bound"] = -0.5;
  const NemoChonkConfig set = vllm::ParseNemoChonkParamsJson(params);
  REQUIRE(set.gdp.decay_lower_bound.has_value());
  CHECK(*set.gdp.decay_lower_bound == doctest::Approx(-0.5));

  params["gdp"]["decay"]["lower_bound"] = "no";
  CHECK_THROWS_AS(vllm::ParseNemoChonkParamsJson(params), std::runtime_error);
  params["gdp"]["decay"].erase("lower_bound");
  CHECK_THROWS_AS(vllm::ParseNemoChonkParamsJson(params), std::runtime_error);
}

TEST_CASE("NemoChonk tiny forward logits match the double reference") {
  const NemoChonkConfig config = TinyConfig("MEM-");
  const NemoChonkHostWeights weights = TinyWeights(config);
  const std::vector<int32_t> ids = {1, 2, 3};
  const std::vector<float> got = vllm::NemoChonkForward(config, weights, ids);
  const std::vector<double> want = RefForward(config, weights, ids);
  REQUIRE(got.size() == want.size());
  for (size_t i = 0; i < got.size(); ++i) {
    CHECK_MESSAGE(std::fabs(got[i] - want[i]) < kTol, "logit index ", i);
  }
}

TEST_CASE("NemoChonk loader admits every text tensor the W0 census records") {
  const NemoChonkConfig config = vllm::ParseNemoChonkParamsFile(FixturePath("params.json"));
  const std::vector<std::string> names = CensusTextNames();
  REQUIRE(names.size() > 18000);
  std::set<std::string> name_set(names.begin(), names.end());
  std::vector<FixtureTensor> tensors;
  tensors.reserve(names.size());
  for (const std::string& name : names) tensors.push_back(CensusStub(name, name_set));

  const TempSafetensors shard(tensors);
  std::vector<SafetensorsFile> shards;
  shards.push_back(shard.Open());

  // No refusal for any census name: this is the load a real checkpoint makes.
  NemoChonkHostWeights weights;
  REQUIRE_NOTHROW(weights = vllm::LoadNemoChonkSafetensors(config, shards));
  CHECK(weights.materialized);

  // The two names the census records that used to refuse:
  // layers.N.ffn.ffn.w1.qscale_weight and layers.N.shared_experts.w1.qscale_weight.
  const int64_t dense_block = config.schedule.block_of_sublayer[1];
  const int64_t moe_block = config.schedule.block_of_sublayer[7];
  CHECK(weights.blocks[static_cast<size_t>(dense_block)].dense_w1.size() == 64);
  CHECK(weights.blocks[static_cast<size_t>(moe_block)].moe.shared_w1.size() == 64);
  CHECK(weights.blocks[static_cast<size_t>(moe_block)].moe.experts.size() ==
        static_cast<size_t>(config.moe.num_experts));
  CHECK_FALSE(weights.blocks[static_cast<size_t>(moe_block)].moe.experts[0].w1.empty());
}

TEST_CASE("NemoChonk loader skips and counts DSA, MTP and the vision tower; "
          "an unknown name still refuses") {
  // The W5 census accounting (issue ISSUE-LOCAL-01MAMMCQYSKN9T6MZR1QKP1B09):
  // a tensor of an OWED class (a DSA-block tensor, MTP, the vision tower) is
  // classified, COUNTED and not read, so the real checkpoint loads; the
  // mechanism refusal stays at the forward (NemoChonkRefuseDsa) and the serve
  // boundary. A name the classifier does not know still refuses BY NAME.
  const NemoChonkConfig config = vllm::ParseNemoChonkParamsFile(FixturePath("params.json"));
  auto read_one = [&](const std::string& name) {
    const TempSafetensors shard({CensusStub(name, {name})});
    std::vector<SafetensorsFile> shards;
    shards.push_back(shard.Open());
    return vllm::LoadNemoChonkSafetensors(config, shards);
  };
  auto refusal = [&](const std::string& name) {
    try {
      (void)read_one(name);
    } catch (const std::exception& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  // A DSA-block tensor: skipped (no throw), counted under its W0 class.
  const NemoChonkHostWeights dsa = read_one("layers.5.attention.wq.weight");
  CHECK(dsa.accounting.loaded == 0);
  CHECK(dsa.accounting.Skipped() == 1);
  CHECK(dsa.accounting.skipped.at(NemoChonkTensorClass::kAttentionWeight) == 1);
  // MTP and the vision tower: skipped and counted the same way.
  const NemoChonkHostWeights mtp = read_one("mtp_layers.0.attention.indexer.k_norm.bias");
  CHECK(mtp.accounting.skipped.at(NemoChonkTensorClass::kMtpOther) == 1);
  const NemoChonkHostWeights vision = read_one("vision_encoder.0.attention.wq.weight");
  CHECK(vision.accounting.skipped.at(NemoChonkTensorClass::kVisionEncoder) == 1);
  // An unknown name refuses BY NAME, unchanged (the stop condition).
  const std::string unknown = refusal("layers.0.wibble.weight");
  CHECK(Contains(unknown, "is not a known tensor"));
}

TEST_CASE("NemoChonk W6 deferred reader: per-layer expert materialization is "
          "byte-identical to the eager path, deterministic on repeat, and the "
          "census ledger moves the experts without losing one") {
  // The W6 per-layer deferred expert streaming
  // (issue ISSUE-LOCAL-01MASV05W0Y4ZMSQPRD3NG4ZNZ): a TT-queued owned-shard
  // load defers the routed experts - the packed MXFP4 bytes stay in the shard
  // mmap, the ledger counts them `deferred` (zero-unaccounted, the counted
  // classes keep their counts), and `load_layer_experts` materializes one
  // block's experts to f32 per call. The dequant math is the eager branch's
  // own (same packed bytes, same Mxfp4ToF32), so the produced bytes must be
  // BYTE-IDENTICAL to an eager load of the same shard - only the residency
  // and the timing differ.
  const NemoChonkConfig config = vllm::ParseNemoChonkParamsFile(FixturePath("params.json"));
  const std::vector<std::string> names = CensusTextNames();
  std::set<std::string> name_set(names.begin(), names.end());
  std::vector<FixtureTensor> tensors;
  tensors.reserve(names.size());
  for (const std::string& name : names) tensors.push_back(CensusStub(name, name_set));
  const TempSafetensors shard(tensors);

  // The eager reference load (the CPU arm's unchanged policy) is the oracle
  // for every deferred byte below.
  std::vector<SafetensorsFile> eager_shards;
  eager_shards.push_back(shard.Open());
  const NemoChonkHostWeights eager = vllm::LoadNemoChonkSafetensors(config, eager_shards);
  REQUIRE(eager.load_layer_experts == nullptr);
  REQUIRE(eager.accounting.Deferred() == 0);

  // The deferred load: the keepalive IS the request (the Qwen3.5
  // `shards_owner` contract).
  auto owned = std::make_shared<std::vector<SafetensorsFile>>();
  owned->push_back(shard.Open());
  NemoChonkHostWeights deferred = vllm::LoadNemoChonkSafetensors(config, *owned, owned);

  // The MoE blocks the SHARD carries: the census fixture leaves the dsa_moe
  // group out, so the config schedules 28 `moe` FFN blocks but the shard
  // holds expert tensors for 20 (the gdp_moe indices). Derive the block set
  // from the expert names themselves - the deferred ledger counts what the
  // shard carries, not what the schedule promises.
  std::set<int64_t> moe_block_set;
  for (const std::string& n : names) {
    const size_t experts_mark = n.find(".experts.");
    if (experts_mark == std::string::npos || !EndsWith(n, ".weight")) continue;
    const size_t first = n.find('.');
    moe_block_set.insert(
        config.schedule.block_of_sublayer[static_cast<size_t>(
            std::stoll(n.substr(first + 1, experts_mark - first - 1)))]);
  }
  const std::vector<int64_t> moe_blocks(moe_block_set.begin(), moe_block_set.end());
  REQUIRE(moe_blocks.size() >= 3);
  const int64_t experts = config.moe.num_experts;
  // Two packed names per expert (w1 + w2); the `_scale` sidecars stay consumed.
  const int64_t expected_deferred = static_cast<int64_t>(moe_blocks.size()) * experts * 2;

  // The ledger moves the experts eager -> deferred without losing one:
  // zero-unaccounted holds, the counted classes keep their counts, and the
  // loaded delta equals the deferred total.
  REQUIRE(deferred.load_layer_experts != nullptr);
  CHECK(deferred.accounting.Deferred() == expected_deferred);
  CHECK(deferred.accounting.Deferred() ==
        deferred.accounting.deferred.at(NemoChonkTensorClass::kMoeExperts));
  CHECK(eager.accounting.loaded - deferred.accounting.loaded == expected_deferred);
  CHECK(deferred.accounting.skipped == eager.accounting.skipped);
  CHECK(deferred.accounting.loaded + deferred.accounting.Deferred() +
            deferred.accounting.Skipped() == static_cast<int64_t>(names.size()));

  // Deferred state: no expert materialized yet, everything else loaded.
  for (int64_t b : moe_blocks) {
    CHECK(deferred.blocks[static_cast<size_t>(b)].moe.experts.empty());
  }
  CHECK(deferred.materialized);

  // The deferred-contract tolerance of NemoChonkValidateWeights is pinned on
  // the tiny fixture below (this census fixture gates NAMES and the ledger;
  // its stub bytes are not dimensionally valid for the real config's shape
  // checks, by design).

  auto same_bytes = [](const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
  };

  // l = 0, mid, last of the fixture-backed MoE blocks: materialize, compare
  // expert 0 against the eager bytes (the full-store identity is pinned on the
  // tiny fixture below), free, REPEAT - the repeated materialization must
  // reproduce the same bytes (the dequant is a pure function of the mmap
  // bytes), and the free must actually release (the next call refills from
  // empty). At this scale one block is 512 experts x 6.29 M params x 4 B -
  // the real checkpoint's ~13 GB per-layer streaming window, exercised.
  const std::vector<int64_t> picks{moe_blocks.front(),
                                   moe_blocks[moe_blocks.size() / 2],
                                   moe_blocks.back()};
  for (int64_t l : picks) {
    NemoChonkMoEWeights& moe = deferred.blocks[static_cast<size_t>(l)].moe;
    const auto& eager_experts = eager.blocks[static_cast<size_t>(l)].moe.experts;
    deferred.load_layer_experts(l, moe);
    REQUIRE(moe.experts.size() == eager_experts.size());
    CHECK(same_bytes(moe.experts[0].w1, eager_experts[0].w1));
    CHECK(same_bytes(moe.experts[0].w2, eager_experts[0].w2));

    vllm::NemoChonkFreeLayerExperts(&moe);
    CHECK(moe.experts.empty());

    deferred.load_layer_experts(l, moe);
    CHECK(same_bytes(moe.experts[0].w1, eager_experts[0].w1));
    CHECK(same_bytes(moe.experts[0].w2, eager_experts[0].w2));
    vllm::NemoChonkFreeLayerExperts(&moe);
    CHECK(moe.experts.empty());
  }

  // A non-MoE block has nothing to stream: materializing one must not
  // fabricate an expert store.
  int64_t dense_block = -1;
  for (int64_t b = 0; b < config.schedule.num_blocks; ++b) {
    if (config.schedule.ffn_types[static_cast<size_t>(b)] != "moe") {
      dense_block = b;
      break;
    }
  }
  REQUIRE(dense_block >= 0);
  deferred.load_layer_experts(dense_block, deferred.blocks[static_cast<size_t>(dense_block)].moe);
  CHECK(deferred.blocks[static_cast<size_t>(dense_block)].moe.experts.empty());
}

TEST_CASE("NemoChonk W6 deferred reader on the tiny fixture: the whole expert "
          "store is byte-identical to the eager load, ValidateWeights honours "
          "the deferred contract, and repeated per-layer streaming is "
          "deterministic") {
  // The tiny fixture is dimensionally valid for its config (every tensor the
  // builder writes has the shape the config implies), so this is where the
  // shape-level contracts pin: ValidateWeights accepts a deferred load (the
  // experts are the closure's) and still refuses everything else, and the
  // FULL expert store of blocks 0, mid and last matches the eager load byte
  // for byte across materialize / free / materialize.
  const NemoChonkConfig config = nemochonk_test::TinyConfig("MEMEMEM");
  // Four blocks: three M+E (the MoE blocks 0, 1, 2) and one M-only.
  REQUIRE(config.schedule.num_blocks == 4);
  std::vector<int64_t> moe_blocks;
  for (int64_t b = 0; b < config.schedule.num_blocks; ++b) {
    if (config.schedule.ffn_types[static_cast<size_t>(b)] == "moe")
      moe_blocks.push_back(b);
  }
  REQUIRE(moe_blocks.size() == 3);

  nemochonk_test::StTempFile st(nemochonk_test::BuildSt(nemochonk_test::TinyCheckpoint(config)));

  std::vector<SafetensorsFile> eager_shards;
  eager_shards.push_back(SafetensorsFile::Open(st.path()));
  const NemoChonkHostWeights eager = vllm::LoadNemoChonkSafetensors(config, eager_shards);
  REQUIRE_NOTHROW(vllm::NemoChonkValidateWeights(config, eager));

  auto owned = std::make_shared<std::vector<SafetensorsFile>>();
  owned->push_back(SafetensorsFile::Open(st.path()));
  NemoChonkHostWeights deferred = vllm::LoadNemoChonkSafetensors(config, *owned, owned);
  REQUIRE(deferred.load_layer_experts != nullptr);
  CHECK(deferred.accounting.Deferred() ==
        static_cast<int64_t>(moe_blocks.size()) * config.moe.num_experts * 2);

  // The deferred contract: ValidateWeights accepts it (the experts are the
  // closure's, shape-checked per materialization) and still refuses what it
  // always refused.
  REQUIRE_NOTHROW(vllm::NemoChonkValidateWeights(config, deferred));
  {
    NemoChonkHostWeights broken = deferred;  // a copy shares the closure; the
    broken.embed.clear();                    // embed check must still fire
    CHECK_THROWS_AS(vllm::NemoChonkValidateWeights(config, broken), std::runtime_error);
  }

  auto same_bytes = [](const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
  };
  for (int64_t l : moe_blocks) {
    NemoChonkMoEWeights& moe = deferred.blocks[static_cast<size_t>(l)].moe;
    const auto& eager_experts = eager.blocks[static_cast<size_t>(l)].moe.experts;
    REQUIRE(eager_experts.size() == static_cast<size_t>(config.moe.num_experts));

    deferred.load_layer_experts(l, moe);
    REQUIRE(moe.experts.size() == eager_experts.size());
    for (size_t e = 0; e < moe.experts.size(); ++e) {
      CHECK(same_bytes(moe.experts[e].w1, eager_experts[e].w1));
      CHECK(same_bytes(moe.experts[e].w2, eager_experts[e].w2));
    }

    vllm::NemoChonkFreeLayerExperts(&moe);
    CHECK(moe.experts.empty());

    deferred.load_layer_experts(l, moe);
    for (size_t e = 0; e < moe.experts.size(); ++e) {
      CHECK(same_bytes(moe.experts[e].w1, eager_experts[e].w1));
      CHECK(same_bytes(moe.experts[e].w2, eager_experts[e].w2));
    }
    vllm::NemoChonkFreeLayerExperts(&moe);
    CHECK(moe.experts.empty());
  }

  // The GDP-only block (no MoE FFN) has nothing to stream.
  deferred.load_layer_experts(3, deferred.blocks[3].moe);
  CHECK(deferred.blocks[3].moe.experts.empty());
}

TEST_CASE("NemoChonk W6 reader: the real checkpoint's BF16 + F32-qscale "
          "dense arm reads the bf16 values and consumes the sidecar") {
  // The real consolidated checkpoint publishes its dense/shared/GDP linears
  // as BF16 weights beside F32 (ue8m0-valued) `qscale_weight` sidecars -
  // the fork quantizes such pairs to MXFP8 on the fly for its GPU-serving
  // arm (mistral_large5/nvidia/model.py:915, prepare_ml5_weights); the host
  // reference reads the bf16 values as they stand. The W5 census stubs
  // assumed the F8_E4M3 arm for every sidecar'd linear and the real bytes
  // never reached the reader until the W6 load-through leg first ran.
  const NemoChonkConfig config = vllm::ParseNemoChonkParamsFile(FixturePath("params.json"));
  const std::vector<float> values = Fill(64, 7);
  FixtureTensor weight;
  weight.name = "layers.1.ffn.ffn.w1.weight";
  weight.dtype = "BF16";
  weight.shape = {2, 32};
  weight.bytes.resize(128);
  for (size_t i = 0; i < 64; ++i) {
    const uint16_t bf16 = vt::F32ToBF16(values[i]);
    weight.bytes[2 * i] = static_cast<uint8_t>(bf16 & 0xff);
    weight.bytes[2 * i + 1] = static_cast<uint8_t>(bf16 >> 8);
  }
  FixtureTensor scale;
  scale.name = "layers.1.ffn.ffn.w1.qscale_weight";
  scale.dtype = "F32";
  scale.shape = {2, 1};  // [out, in/32]: the pairing the reader verifies
  scale.bytes.assign(8, 0x7f);  // ue8m0-valued floats; consumed, never applied
  const TempSafetensors shard({weight, scale});
  std::vector<SafetensorsFile> shards;
  shards.push_back(shard.Open());
  const NemoChonkHostWeights w = vllm::LoadNemoChonkSafetensors(config, shards);
  REQUIRE(w.blocks[static_cast<size_t>(config.schedule.block_of_sublayer[1])].dense_w1.size() == 64);
  const NemoChonkBlockWeights& bw =
      w.blocks[static_cast<size_t>(config.schedule.block_of_sublayer[1])];
  for (size_t i = 0; i < 64; ++i) {
    CHECK(bw.dense_w1[i] == vt::BF16ToF32(vt::F32ToBF16(values[i])));
  }
  CHECK(w.accounting.loaded == 2);  // the weight AND its consumed sidecar
  CHECK(w.accounting.Deferred() == 0);
  CHECK(w.accounting.Skipped() == 0);
}
