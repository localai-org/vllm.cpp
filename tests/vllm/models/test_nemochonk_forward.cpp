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

#include <algorithm>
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
#include "vllm/model_executor/models/model_registry.h"
#include "vllm/model_executor/models/nemochonk.h"
#include "vllm/model_executor/models/nemochonk_forward.h"
#include "vllm/model_executor/models/nemochonk_mtp.h"
#include "vllm/v1/worker/gpu/spec_decode/autoregressive/prepare_prefill_inputs.h"
#include "vllm/model_executor/models/nemochonk_weights.h"
#include "vllm/model_executor/models/qwen3_5.h"  // ForwardLogits + ModelForwardInput (case 5)
#include "vt/backend.h"  // vt::Queue / vt::Device (case 5, the CPU queue)
#include "vt/dtype.h"  // F32ToBF16 / BF16ToF32 (the real BF16 dense arm's bytes)

namespace {

using nlohmann::json;
using vllm::NemoChonkBlockWeights;
using vllm::NemoChonkConfig;
using vllm::NemoChonkDsaWeights;
using vllm::NemoChonkDType;
using vllm::NemoChonkExpertWeights;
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
        {"norm_strategy", "megatron"},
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

TEST_CASE("NemoChonk DSA weights are required, not refused (the W7 CPU lift)") {
  // The W7 wave: the CPU row SERVES a DSA sublayer, so the old by-name
  // mechanism refusal is gone from this arm. What still refuses - by name - is
  // an UNFILLED DSA store: the loader contract (NemoChonkValidateWeights
  // names the first missing field), not a mechanism refusal. The TT arm keeps
  // the mechanism refusal (test_nemochonk_tt.cpp, device-gated).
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
    FAIL("the unfilled DSA store did not refuse");
  } catch (const std::exception& e) {
    const std::string message = e.what();
    CHECK(Contains(message, "attention.indexer.q_input_norm.weight"));
    CHECK_FALSE(Contains(message, "sublayer"));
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

// The W7 DSA mixer's double walk (defined in the later anonymous namespace;
// declared here so the whole-model reference can dispatch on the mixer type).
std::vector<double> RefDsaMixer(const NemoChonkConfig& c, const NemoChonkDsaWeights& w,
                                const std::vector<float>& x, const std::vector<float>& x_normed,
                                int64_t tokens);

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

    // model.py:526-529: GDP takes the normed stream; every other mixer is the
    // DSA sparse MQA (qkv on the PRE-norm stream, indexer on the normed one).
    std::vector<double> mixer_out;
    if (c.schedule.mixer_types[static_cast<size_t>(b)] == "linear_attention") {
      mixer_out = RefGdpMixer(c, bw.gdp, mixer_norm, tokens);
    } else {
      std::vector<float> pre(mixer_input.size());
      std::vector<float> normed_in(mixer_norm.size());
      for (size_t i = 0; i < mixer_input.size(); ++i) pre[i] = static_cast<float>(mixer_input[i]);
      for (size_t i = 0; i < mixer_norm.size(); ++i) {
        normed_in[i] = static_cast<float>(mixer_norm[i]);
      }
      mixer_out = RefDsaMixer(c, bw.dsa, pre, normed_in, tokens);
    }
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

// The census fixture as a flat name set: globals + every layer group. The W7
// un-skip admits the `dsa_moe` group (16 attention tensors + the MoE inventory
// per DSA sublayer), so the loader gate sees the names the real index carries.
std::vector<std::string> CensusTextNames() {
  std::ifstream in(FixturePath("nemochonk-index-census.json"));
  REQUIRE_MESSAGE(in, "cannot open the census fixture");
  json fixture;
  in >> fixture;
  std::vector<std::string> names;
  for (const std::string name : fixture.at("globals")) names.push_back(name);
  for (const auto& [group, info] : fixture.at("layer_groups").items()) {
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

TEST_CASE("NemoChonk prefill expert_down skips joint-zero W2 stripes bit-identically") {
  // W2StripeK32 (ISSUE-LOCAL-01MB7RQE19QJS8PV841FCXVNHD): after the clamped
  // squared-ReLU gate, a stripe of 32 consecutive intermediate rows whose gate
  // outputs are all exactly zero contributes exactly zero to every down
  // output, so the prefill down stage may skip those W2 reads - and the output
  // must stay BIT-IDENTICAL to the dense path, not within a tolerance.
  //
  // The fixture zeroes whole w1 stripes in EVERY expert, so the gate output at
  // those features is exactly 0.0f for every token (a zeroed w1 row dot any x
  // is 0, and the gate maps 0 through tanh(0) to relu(0)^2 = 0.0f exactly, in
  // f32 and in bf16). The dense reference is the tokens == 1 call, which the
  // skip never touches (decode stays dense by scope): every op in the MoE
  // stage is row-independent, so the concat of per-token dense outputs IS the
  // dense prefill output. The counter counts the W2 rows the down stage read.
  constexpr int64_t kW2Stripe = 32;
  constexpr int64_t kTokens = 3;

  json params = TinyConfig("ME").raw;
  params["moe"]["expert_hidden_dim"] = 3 * kW2Stripe;  // exactly three stripes
  const NemoChonkConfig config = vllm::ParseNemoChonkParamsJson(params);
  REQUIRE(config.moe.expert_hidden_dim == 3 * kW2Stripe);
  REQUIRE(config.moe.expert_latent_dim == 4);
  const int64_t top_k = config.moe.num_experts_per_tok;
  const int64_t hidden = config.dim;
  const int64_t latent = config.moe.expert_latent_dim;
  const std::vector<float> shortcut = Fill(static_cast<size_t>(kTokens * hidden), 51);

  const NemoChonkHostWeights pristine = TinyWeights(config);
  NemoChonkHostWeights striped = pristine;
  // Joint-zero stripes 0 and 2 in every expert: a zeroed w1 feature row makes
  // the gate output at that feature exactly zero for every token.
  for (NemoChonkBlockWeights& block : striped.blocks) {
    for (NemoChonkExpertWeights& expert : block.moe.experts) {
      const size_t w = static_cast<size_t>(expert.w1.size());
      REQUIRE(w == static_cast<size_t>(3 * kW2Stripe * latent));
      const size_t lo = 0;
      const size_t mid = static_cast<size_t>(kW2Stripe * latent);
      const size_t hi = static_cast<size_t>(2 * kW2Stripe * latent);
      std::fill(expert.w1.begin() + lo, expert.w1.begin() + mid, 0.0F);
      std::fill(expert.w1.begin() + hi, expert.w1.begin() + w, 0.0F);
    }
  }
  const NemoChonkBlockWeights& pristine_block = pristine.blocks[0];
  const NemoChonkBlockWeights& striped_block = striped.blocks[0];

  for (const NemoChonkDType dtype : {NemoChonkDType::kF32, NemoChonkDType::kBF16}) {
    // The gates rest on fixture-structural facts, not magic counts. The clamped
    // squared-ReLU also zeroes NEGATIVE pre-activations, so the un-zeroed
    // stripes hold a few exact zeros of their own and no exact full-width count
    // exists for random weights; what the fixture controls exactly is the
    // zeroed stripes: their 64 rows per pair are unread on the striped path,
    // while the same weights unstriped read strictly more.
    int64_t pristine_rows = -1;
    int64_t striped_rows = -1;
    const std::vector<float> pristine_full =
        vllm::NemoChonkMoeForward(config, pristine_block, shortcut, kTokens, dtype,
                                  &pristine_rows);
    const std::vector<float> striped_full =
        vllm::NemoChonkMoeForward(config, striped_block, shortcut, kTokens, dtype,
                                  &striped_rows);

    // Reduced reads: the striped path never reads a zeroed stripe (at most
    // stripe 1's 32 rows per pair), and it reads strictly less than the
    // pristine weights, whose zeroed stripes are ordinary random rows.
    CHECK_MESSAGE(striped_rows <= kTokens * top_k * kW2Stripe, "striped w2 rows read ",
                  striped_rows, " > the only live stripe's width");
    CHECK_MESSAGE(pristine_rows > striped_rows, "pristine w2 rows read ", pristine_rows,
                  " <= striped ", striped_rows, ": the skip does not skip");

    // BIT-IDENTITY against the dense path (tokens == 1, never skipped): every
    // op in the MoE stage is row-independent, so the concat of per-token dense
    // outputs IS the dense prefill output.
    for (const bool joint_zero : {false, true}) {
      const NemoChonkBlockWeights& block = joint_zero ? striped_block : pristine_block;
      const std::vector<float>& full = joint_zero ? striped_full : pristine_full;
      std::vector<float> dense;
      dense.reserve(full.size());
      for (int64_t t = 0; t < kTokens; ++t) {
        const std::vector<float> row(shortcut.begin() + t * hidden,
                                     shortcut.begin() + (t + 1) * hidden);
        const std::vector<float> one = vllm::NemoChonkMoeForward(config, block, row, 1, dtype);
        REQUIRE(one.size() == static_cast<size_t>(hidden));
        dense.insert(dense.end(), one.begin(), one.end());
      }
      REQUIRE(full.size() == dense.size());
      const bool identical =
          std::memcmp(full.data(), dense.data(), full.size() * sizeof(float)) == 0;
      const char* tag = joint_zero ? "striped " : "pristine ";
      CHECK_MESSAGE(identical, tag, "prefill output is not bit-identical to the dense path (",
                    static_cast<int>(dtype), ")");
    }

    // Decode stays dense by scope: the tokens == 1 call must not take the skip
    // path, so the counter it is handed stays untouched.
    int64_t decode_rows = -1;
    vllm::NemoChonkMoeForward(config, striped_block, shortcut, 1, dtype, &decode_rows);
    CHECK_MESSAGE(decode_rows == -1, "decode wrote the counter: rows ", decode_rows);
  }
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

TEST_CASE("NemoChonk loader admits DSA-block tensors and counts MTP and the "
          "vision tower as skipped; an unknown name still refuses") {
  // The W7 un-skip (issue ISSUE-LOCAL-01MAV792681SC19NE742PQRC1T): a DSA-block
  // tensor LOADS (the 16 attention tensors through the dense arm; the MoE
  // inventory through the branches any MoE block shares). MTP - including the
  // draft's own attention.indexer.* tensors - and the vision tower stay
  // skipped and COUNTED. A name the classifier does not know still refuses BY
  // NAME.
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
  // A DSA-block tensor: LOADED into the block's DSA store, not skipped.
  const int64_t dsa_block = config.schedule.block_of_sublayer.at(5);
  const NemoChonkHostWeights dsa = read_one("layers.5.attention.wq.weight");
  CHECK(dsa.accounting.loaded == 1);
  CHECK(dsa.accounting.Skipped() == 0);
  CHECK_FALSE(dsa.blocks.at(dsa_block).dsa.wq.empty());
  // The indexer tensors load into the same store, per name.
  const NemoChonkHostWeights idx = read_one("layers.5.attention.indexer.wq_b.weight");
  CHECK(idx.accounting.loaded == 1);
  CHECK_FALSE(idx.blocks.at(dsa_block).dsa.wq_b.empty());
  // MTP - the draft's own DSA indexer included - and the vision tower:
  // skipped and counted the same way as W5.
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

  // The MoE blocks the SHARD carries: the census fixture's layer groups cover
  // every sublayer since the W7 un-skip (the dsa_moe group included), so the
  // config schedules 28 `moe` FFN blocks and the shard holds expert tensors
  // for 28. Derive the block set from the expert names themselves - the
  // deferred ledger counts what the shard carries.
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

// ─── W7 DSA wave (issue ISSUE-LOCAL-01MAV792681SC19NE742PQRC1T) ──────────────
// The indexer + sparse MQA gates against independent double transcriptions of
// the fork formulas (the W2 pattern): indexer.py:657-693 (the NON-FP8 branch),
// paged_mqa_logits.cpp:118-126 (the score, INCLUDING the :121-123 per-head
// clamp to zero - a ReLU, three independently corroborated surfaces),
// topk.cpp:650-690 (ties to the lower index, ascending emission, -1 padding)
// and sparse_mqa.py:718-815 (the consumer). Upstream defines no NemoChonk DSA
// unit test and its CPU indexer path is 512-hardcoded
// (sparse_attn_indexer.py:1701-1703), so these gates ARE the oracle pair.

namespace {

using vllm::NemoChonkDsaWeights;

// Deterministic DSA weights for the tiny `*` config, filled per config dims.
NemoChonkDsaWeights DsaTinyWeights(const NemoChonkConfig& c, int seed) {
  NemoChonkDsaWeights w;
  const int64_t hidden = c.dim;
  const int64_t ih = c.dsa.n_heads;
  const int64_t id = c.dsa.head_dim;
  const int64_t mqa_q = c.n_heads * c.head_dim;
  w.q_input_norm = Fill(static_cast<size_t>(hidden), seed++);
  w.q_input_norm_bias = Fill(static_cast<size_t>(hidden), seed++);
  w.k_norm = Fill(static_cast<size_t>(id), seed++);
  w.k_norm_bias = Fill(static_cast<size_t>(id), seed++);
  w.wq_b = Fill(static_cast<size_t>(ih * id * hidden), seed++);
  w.index_wk = Fill(static_cast<size_t>(id * hidden), seed++);
  w.weights_proj = Fill(static_cast<size_t>(ih * hidden), seed++);
  w.wq = Fill(static_cast<size_t>(mqa_q * hidden), seed++);
  w.wk = Fill(static_cast<size_t>(c.head_dim * hidden), seed++);
  w.wv = Fill(static_cast<size_t>(c.head_dim * hidden), seed++);
  w.wo = Fill(static_cast<size_t>(hidden * mqa_q), seed++);
  return w;
}

// torch nn.LayerNorm (mean-subtracted, BIASED variance, weight AND bias).
void RefLayerNorm(const std::vector<float>& x, const std::vector<float>& g,
                  const std::vector<float>& b, int64_t rows, int64_t cols, double eps,
                  std::vector<double>* out) {
  out->assign(static_cast<size_t>(rows * cols), 0.0);
  for (int64_t r = 0; r < rows; ++r) {
    double mean = 0.0;
    for (int64_t c = 0; c < cols; ++c) mean += x[static_cast<size_t>(r * cols + c)];
    mean /= static_cast<double>(cols);
    double var = 0.0;
    for (int64_t c = 0; c < cols; ++c) {
      const double d = x[static_cast<size_t>(r * cols + c)] - mean;
      var += d * d;
    }
    var /= static_cast<double>(cols);
    const double rstd = 1.0 / std::sqrt(var + eps);
    for (int64_t c = 0; c < cols; ++c) {
      (*out)[static_cast<size_t>(r * cols + c)] =
          (x[static_cast<size_t>(r * cols + c)] - mean) * rstd *
              static_cast<double>(g[static_cast<size_t>(c)]) +
          static_cast<double>(b[static_cast<size_t>(c)]);
    }
  }
}

// x[M,K] @ w[N,K]^T in double (torch Linear orientation).
std::vector<double> RefLinear(const std::vector<float>& x, const std::vector<float>& w, int64_t m,
                              int64_t k, int64_t n) {
  std::vector<double> out(static_cast<size_t>(m * n), 0.0);
  for (int64_t mi = 0; mi < m; ++mi) {
    for (int64_t ni = 0; ni < n; ++ni) {
      double acc = 0.0;
      for (int64_t ki = 0; ki < k; ++ki) {
        acc += static_cast<double>(x[static_cast<size_t>(mi * k + ki)]) *
               static_cast<double>(w[static_cast<size_t>(ni * k + ki)]);
      }
      out[static_cast<size_t>(mi * n + ni)] = acc;
    }
  }
  return out;
}

// indexer.py:657-693 + paged_mqa_logits.cpp:118-126, in double. Logits are
// -inf-guarded by the caller's window loop: only s in [0, t] is written.
void RefDsaIndexer(const NemoChonkConfig& c, const NemoChonkDsaWeights& w,
                   const std::vector<float>& x_normed, int64_t tokens,
                   std::vector<double>* logits) {
  const int64_t hidden = c.dim;
  const int64_t ih = c.dsa.n_heads;
  const int64_t id = c.dsa.head_dim;
  std::vector<double> q_in;
  RefLayerNorm(x_normed, w.q_input_norm, w.q_input_norm_bias, tokens, hidden, c.dsa.norm_eps,
               &q_in);
  // wq_b -> [tokens, ih*id], viewed [tokens, ih, id].
  std::vector<float> q_in_f(q_in.size());
  for (size_t i = 0; i < q_in.size(); ++i) q_in_f[i] = static_cast<float>(q_in[i]);
  const std::vector<double> q = RefLinear(q_in_f, w.wq_b, tokens, hidden, ih * id);
  const std::vector<double> kw = RefLinear(x_normed, w.index_wk, tokens, hidden, id);
  std::vector<float> kw_f(kw.size());
  for (size_t i = 0; i < kw.size(); ++i) kw_f[i] = static_cast<float>(kw[i]);
  std::vector<double> k;
  RefLayerNorm(kw_f, w.k_norm, w.k_norm_bias, tokens, id, c.dsa.norm_eps, &k);
  const std::vector<double> wproj = RefLinear(x_normed, w.weights_proj, tokens, hidden, ih);
  const double weights_scale = std::sqrt(1.0 / static_cast<double>(id)) *
                               std::sqrt(1.0 / static_cast<double>(ih));  // indexer.py:625

  logits->assign(static_cast<size_t>(tokens * tokens),
                 -std::numeric_limits<double>::infinity());
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t s = 0; s <= t; ++s) {
      double acc = 0.0;
      for (int64_t h = 0; h < ih; ++h) {
        double dot = 0.0;
        for (int64_t d = 0; d < id; ++d) {
          dot += q[static_cast<size_t>((t * ih + h) * id + d)] *
                 k[static_cast<size_t>(s * id + d)];
        }
        // paged_mqa_logits.cpp:121-123: the per-head clamp to zero.
        const double relu = dot > 0.0 ? dot : 0.0;
        acc += wproj[static_cast<size_t>(t * ih + h)] * weights_scale * relu;
      }
      (*logits)[static_cast<size_t>(t * tokens + s)] = acc;
    }
  }
}

// The selection contract, transcribed independently: all-select below k,
// ties to the LOWER index, ascending emission, -1 padding.
std::vector<int64_t> RefTopkSelect(const std::vector<double>& logits, int64_t tokens,
                                   int64_t topk) {
  std::vector<int64_t> out(static_cast<size_t>(tokens * topk), -1);
  for (int64_t t = 0; t < tokens; ++t) {
    const int64_t n = t + 1;  // the causal window [0, t]
    std::vector<int64_t> cand(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) cand[static_cast<size_t>(i)] = i;
    if (n > topk) {
      std::stable_sort(cand.begin(), cand.end(), [&](int64_t a, int64_t b) {
        const double la = logits[static_cast<size_t>(t * tokens + a)];
        const double lb = logits[static_cast<size_t>(t * tokens + b)];
        if (la != lb) return la > lb;
        return a < b;
      });
      cand.resize(static_cast<size_t>(topk));
    }
    std::sort(cand.begin(), cand.end());
    for (int64_t i = 0; i < static_cast<int64_t>(cand.size()); ++i) {
      out[static_cast<size_t>(t * topk + i)] = cand[static_cast<size_t>(i)];
    }
  }
  return out;
}

// sparse_mqa.py:718-815 in double: qkv on the pre-norm stream, the indexer on
// the normed one, softmax at head_dim**-0.5 over ONLY the selected rows,
// V-weighted sum, wo. This is the whole-model reference's DSA mixer step
// (RefForward dispatches here) and the unit gate's oracle alike.
std::vector<double> RefDsaMixer(const NemoChonkConfig& c, const NemoChonkDsaWeights& w,
                                  const std::vector<float>& x,
                                  const std::vector<float>& x_normed, int64_t tokens) {
  const int64_t hidden = c.dim;
  const int64_t heads = c.n_heads;
  const int64_t hd = c.head_dim;
  const int64_t topk = c.dsa.topk;
  const std::vector<double> qkv = RefLinear(x, w.wq, tokens, hidden, heads * hd);
  const std::vector<double> key = RefLinear(x, w.wk, tokens, hidden, hd);
  const std::vector<double> value = RefLinear(x, w.wv, tokens, hidden, hd);
  std::vector<double> logits;
  RefDsaIndexer(c, w, x_normed, tokens, &logits);
  const std::vector<int64_t> sel = RefTopkSelect(logits, tokens, topk);
  const double scale = std::sqrt(1.0 / static_cast<double>(hd));
  std::vector<double> attn(static_cast<size_t>(tokens * heads * hd), 0.0);
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t h = 0; h < heads; ++h) {
      double best = -std::numeric_limits<double>::infinity();
      std::vector<double> scores(static_cast<size_t>(topk), 0.0);
      int64_t n = 0;
      for (int64_t j = 0; j < topk; ++j) {
        const int64_t s = sel[static_cast<size_t>(t * topk + j)];
        if (s < 0) continue;
        double dot = 0.0;
        for (int64_t d = 0; d < hd; ++d) {
          dot += qkv[static_cast<size_t>((t * heads + h) * hd + d)] *
                 key[static_cast<size_t>(s * hd + d)];
        }
        scores[static_cast<size_t>(n)] = dot * scale;
        best = std::max(best, scores[static_cast<size_t>(n)]);
        ++n;
      }
      double denom = 0.0;
      for (int64_t j = 0; j < n; ++j) {
        scores[static_cast<size_t>(j)] = std::exp(scores[static_cast<size_t>(j)] - best);
        denom += scores[static_cast<size_t>(j)];
      }
      int64_t m = 0;
      for (int64_t j = 0; j < topk; ++j) {
        const int64_t s = sel[static_cast<size_t>(t * topk + j)];
        if (s < 0) continue;
        const double p = scores[static_cast<size_t>(m++)] / denom;
        for (int64_t d = 0; d < hd; ++d) {
          attn[static_cast<size_t>((t * heads + h) * hd + d)] +=
              p * value[static_cast<size_t>(s * hd + d)];
        }
      }
    }
  }
  std::vector<float> attn_f(attn.size());
  for (size_t i = 0; i < attn.size(); ++i) attn_f[i] = static_cast<float>(attn[i]);
  return RefLinear(attn_f, w.wo, tokens, heads * hd, hidden);
}

bool NearEnough(const std::vector<float>& got, const std::vector<double>& want, double tol) {
  if (got.size() != want.size()) return false;
  for (size_t i = 0; i < got.size(); ++i) {
    if (std::fabs(static_cast<double>(got[i]) - want[i]) > tol) return false;
  }
  return true;
}

}  // namespace

TEST_CASE("NemoChonk DSA indexer score mirrors the fork's ReLU'd per-head form") {
  // Case 1: norm -> project -> per-head ReLU clamp -> weight fold -> head sum,
  // over the causal window. The ReLU is load-bearing (a strongly anti-correlated
  // head must contribute ZERO, not a negative term), so the oracle asserts the
  // logits BY VALUE and the selection rides on them.
  NemoChonkConfig config = TinyConfig("*");
  // THE W8 FLAGS: the tiny fixture's dsa block carries the pinned checkpoint's
  // fp8_indexer/fp8_kv_cache TRUE (it mirrors params.json), but this case's
  // subject is the NON-FP8 mirror — the double oracle below is the W7 one and
  // the fixture's indexer head_dim 4 has no 132-byte row format. The FP8 arms
  // have their own cases below (FP8 indexer score, FP8 consumer).
  config.dsa.fp8_indexer = false;
  config.dsa.fp8_kv_cache = false;
  const NemoChonkDsaWeights w = DsaTinyWeights(config, 41);
  const int64_t tokens = 6;
  const std::vector<float> x_normed = Fill(static_cast<size_t>(tokens * config.dim), 42);
  std::vector<float> logits;
  std::vector<int64_t> selection;
  vllm::NemoChonkDsaIndexer(config, w, x_normed, tokens, NemoChonkDType::kF32, &logits,
                            &selection);

  std::vector<double> want_logits;
  RefDsaIndexer(config, w, x_normed, tokens, &want_logits);
  REQUIRE(logits.size() == want_logits.size());
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t s = 0; s < tokens; ++s) {
      const size_t i = static_cast<size_t>(t * tokens + s);
      if (s > t) {
        CHECK(logits[i] < 0.0f);      // outside the causal window...
        CHECK(std::isinf(static_cast<double>(logits[i])));  // ...it is -inf
      } else {
        CHECK(std::fabs(static_cast<double>(logits[i]) - want_logits[i]) <= kTol);
      }
    }
  }
  // The ReLU clamp is IN the production path and LOAD-BEARING. Crafted
  // weights make EVERY index dot exactly -1 (q one-hot positive, k one-hot
  // negative, via the LayerNorm biases alone): the clamped score is then
  // EXACTLY 0 for every in-window pair, while the raw-dot form would score
  // the negative fold - so the mutation "drop the clamp" must go red HERE,
  // by value, and the all-zero row exercises the tie rule on real logits.
  const int64_t ih = config.dsa.n_heads;
  const int64_t id = config.dsa.head_dim;
  const int64_t hidden = config.dim;
  NemoChonkDsaWeights neg;
  neg.q_input_norm.assign(static_cast<size_t>(hidden), 0.0f);
  neg.q_input_norm_bias.assign(static_cast<size_t>(hidden), 0.0f);
  neg.q_input_norm_bias[0] = 1.0f;  // q_in = e0 for every token
  neg.k_norm.assign(static_cast<size_t>(id), 0.0f);
  neg.k_norm_bias.assign(static_cast<size_t>(id), 0.0f);
  neg.k_norm_bias[0] = -1.0f;  // k = -e0 for every key (wk carries zeros)
  neg.wq_b.assign(static_cast<size_t>(ih * id * hidden), 0.0f);
  for (int64_t h = 0; h < ih; ++h) neg.wq_b[static_cast<size_t>(h * id)] = 1.0f;
  neg.index_wk.assign(static_cast<size_t>(id * hidden), 0.0f);
  neg.weights_proj.assign(static_cast<size_t>(ih * hidden), 1.0f);
  neg.wq = w.wq;
  neg.wk = w.wk;
  neg.wv = w.wv;
  neg.wo = w.wo;
  std::vector<float> neg_logits;
  std::vector<int64_t> neg_selection;
  vllm::NemoChonkDsaIndexer(config, neg, x_normed, tokens, NemoChonkDType::kF32, &neg_logits,
                            &neg_selection);
  std::vector<double> want_neg;
  RefDsaIndexer(config, neg, x_normed, tokens, &want_neg);
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t s = 0; s <= t; ++s) {
      const size_t i = static_cast<size_t>(t * tokens + s);
      CHECK(std::fabs(static_cast<double>(neg_logits[i]) - want_neg[i]) <= kTol);
      CHECK(neg_logits[i] == 0.0f);  // every dot negative -> the clamp zeroes it
    }
  }
}

TEST_CASE("NemoChonk DSA top-k selection: full top-k, all-select, ties to the "
          "lower index, ascending, -1 padding") {
  // Case 2: the selection contract, asserted on the INDICES. k < window goes
  // through the full top-k; k >= window selects everything ascending; exact
  // ties (the ReLU's 0.0s are ordinary logits) keep the lower index.
  NemoChonkConfig config = TinyConfig("*");
  // The non-FP8 mirror (case 1's W8 note applies); the contract under test is
  // the selection rule, not the quantization.
  config.dsa.fp8_indexer = false;
  config.dsa.fp8_kv_cache = false;
  config.dsa.topk = 4;  // the pin's 2048 scales down; the contract is k-relative
  const NemoChonkDsaWeights w = DsaTinyWeights(config, 43);
  const int64_t tokens = 6;  // windows 1..6; topk 4 -> full top-k for t >= 4
  const std::vector<float> x_normed = Fill(static_cast<size_t>(tokens * config.dim), 44);
  std::vector<float> logits;
  std::vector<int64_t> selection;
  vllm::NemoChonkDsaIndexer(config, w, x_normed, tokens, NemoChonkDType::kF32, &logits,
                            &selection);

  std::vector<double> want_logits;
  RefDsaIndexer(config, w, x_normed, tokens, &want_logits);
  const std::vector<int64_t> want = RefTopkSelect(want_logits, tokens, config.dsa.topk);
  REQUIRE(selection.size() == want.size());
  for (size_t i = 0; i < want.size(); ++i) CHECK(selection[i] == want[i]);
  // Short context (t < topk): EVERY candidate, ascending, then -1 padding
  // through the end of the ROW (the buffer is [tokens, topk], so the pad
  // slots are t+1 .. topk-1 within this row).
  for (int64_t t = 0; t < config.dsa.topk && t < tokens; ++t) {
    for (int64_t j = 0; j <= t; ++j) {
      CHECK(selection[static_cast<size_t>(t * config.dsa.topk + j)] == j);
    }
    for (int64_t j = t + 1; j < config.dsa.topk; ++j) {
      CHECK(selection[static_cast<size_t>(t * config.dsa.topk + j)] == -1);
    }
  }
  // Full top-k rows are exactly topk long, ascending, causal.
  for (int64_t t = config.dsa.topk; t < tokens; ++t) {
    int64_t prev = -1;
    for (int64_t j = 0; j < config.dsa.topk; ++j) {
      const int64_t s = selection[static_cast<size_t>(t * config.dsa.topk + j)];
      CHECK(s > prev);
      CHECK(s <= t);
      prev = s;
    }
  }

  // Exact ties: a zero weights_proj row folds every logit of that token to
  // 0.0f, and the full top-k on all-equal scores must keep the LOWER indices
  // (the fork's heap compares lhs.index > rhs.index on equal scores,
  // topk.cpp:671-677).
  NemoChonkDsaWeights tied = w;
  std::fill(tied.weights_proj.begin(), tied.weights_proj.end(), 0.0f);
  std::vector<float> tied_logits;
  std::vector<int64_t> tied_selection;
  vllm::NemoChonkDsaIndexer(config, tied, x_normed, tokens, NemoChonkDType::kF32, &tied_logits,
                            &tied_selection);
  const int64_t t_full = tokens - 1;  // window 6 > topk 4
  for (int64_t j = 0; j < config.dsa.topk; ++j) {
    CHECK(tied_selection[static_cast<size_t>(t_full * config.dsa.topk + j)] == j);
  }
}

TEST_CASE("NemoChonk DSA sparse MQA mixer mirrors the fork consumer") {
  // Case 3: the whole mixer - qkv on the pre-norm stream, the indexer on the
  // normed one, softmax at head_dim**-0.5 over ONLY the selected rows, the
  // V-weighted sum, wo - against the double transcription, with a window that
  // overflows topk so the full selection rides the same path.
  NemoChonkConfig config = TinyConfig("*");
  // The non-FP8 mirror (see case 1's W8 note): the double oracle below is the
  // W7 walk; the FP8 consumer has its own case below.
  config.dsa.fp8_indexer = false;
  config.dsa.fp8_kv_cache = false;
  const int64_t tokens = 10;  // windows 9, 10 > topk 8
  const NemoChonkDsaWeights w = DsaTinyWeights(config, 45);
  const std::vector<float> x = Fill(static_cast<size_t>(tokens * config.dim), 46);
  const std::vector<float> x_normed = Fill(static_cast<size_t>(tokens * config.dim), 47);
  const std::vector<float> out =
      vllm::NemoChonkDsaForward(config, w, x, x_normed, tokens, NemoChonkDType::kF32);
  const std::vector<double> want = RefDsaMixer(config, w, x, x_normed, tokens);
  REQUIRE(out.size() == static_cast<size_t>(tokens * config.dim));
  CHECK(NearEnough(out, want, kTol));
  // finite, and the mixer is not a constant map
  for (float v : out) CHECK(std::isfinite(v));
  const std::vector<float> other = vllm::NemoChonkDsaForward(config, w, x_normed, x, tokens,
                                                             NemoChonkDType::kF32);
  bool differs = false;
  for (size_t i = 0; i < out.size(); ++i) differs = differs || out[i] != other[i];
  CHECK(differs);
}

TEST_CASE("NemoChonk W7 un-skip: the DSA inventory loads, the ledger moves out "
          "of skipped, and the MTP draft's indexer stays skipped") {
  // Case 4: the census case against the committed W7 scan
  // (.agents/evidence/nemochonk-tt-w7-census-20261227/). The ledger's skipped
  // bucket holds ONLY the classes that stay owed (MTP, vision) - exactly the
  // fixture's class_counts for them - and the 128 DSA attention tensors (8
  // indexer + 4 MQA weights + 4 qscale sidecars per sublayer x 8) moved into
  // loaded/deferred with zero-unaccounted preserved.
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
  NemoChonkHostWeights weights;
  REQUIRE_NOTHROW(weights = vllm::LoadNemoChonkSafetensors(config, shards));

  // Zero-unaccounted over the whole fixture name set.
  const int64_t accounted = weights.accounting.loaded + weights.accounting.Deferred() +
                            weights.accounting.Skipped();
  CHECK(accounted == static_cast<int64_t>(names.size()));

  // The skipped bucket is EMPTY over this name set: CensusTextNames carries
  // only globals and the layer groups, and since the W7 un-skip no
  // layers.* name is skipped (the fixture's mtp_* and vision_* classes -
  // mtp_expert 2048, mtp_other 33, vision_encoder 272, vision_projector 4 -
  // are the remaining REAL-index skips and are pinned on the single-name
  // loader case above, whose read_one proves the MTP draft's own
  // attention.indexer.* stays kMtp-skipped).
  CHECK_MESSAGE(weights.accounting.skipped.empty(),
                "the W7 un-skip left a class in the skipped bucket");
  std::ifstream in(FixturePath("nemochonk-index-census.json"));
  REQUIRE_MESSAGE(in, "cannot open the census fixture");
  json fixture;
  in >> fixture;

  // The DSA store: every one of the 8 sublayers' 16 attention tensors is in
  // the block weights, and none of their classes is in the skipped ledger.
  const auto& dsa_info = fixture.at("layer_groups").at("dsa_moe");
  REQUIRE(dsa_info.at("indices").size() == 8);
  for (const int64_t sublayer : dsa_info.at("indices")) {
    const int64_t block = config.schedule.block_of_sublayer.at(static_cast<size_t>(sublayer));
    CHECK(config.schedule.mixer_types.at(static_cast<size_t>(block)) != "linear_attention");
    const NemoChonkDsaWeights& d = weights.blocks.at(static_cast<size_t>(block)).dsa;
    CHECK_FALSE(d.q_input_norm.empty());
    CHECK_FALSE(d.q_input_norm_bias.empty());
    CHECK_FALSE(d.k_norm.empty());
    CHECK_FALSE(d.k_norm_bias.empty());
    CHECK_FALSE(d.wq_b.empty());
    CHECK_FALSE(d.index_wk.empty());
    CHECK_FALSE(d.weights_proj.empty());
    CHECK_FALSE(d.wq.empty());
    CHECK_FALSE(d.wk.empty());
    CHECK_FALSE(d.wv.empty());
    CHECK_FALSE(d.wo.empty());
  }
  CHECK(weights.accounting.skipped.count(NemoChonkTensorClass::kDsaIndexer) == 0);
  CHECK(weights.accounting.skipped.count(NemoChonkTensorClass::kAttentionWeight) == 0);
  CHECK(weights.accounting.skipped.count(NemoChonkTensorClass::kAttentionScale) == 0);
}

TEST_CASE("NemoChonk CPU queue decodes a * pattern through the DSA blocks via "
          "ModelRegistry") {
  // Case 5, the reachability gate: the registered factory on a CPU queue -
  // load, prepare, forward - decodes a `*`-pattern synthetic checkpoint. Red
  // first this refused by name ("sublayer 0 is DSA"); the W7 CPU lift makes it
  // produce tokens. The TT row's staged refusal contract is device-gated
  // (test_nemochonk_tt.cpp). The fixture's tiny FP8-flagged dims have no FP8
  // row format, so this reachability case is the NON-FP8 mirror's (the W8
  // flags-off reading of case 1 applies); the FP8-flagged registry decode is
  // the W8 case below.
  NemoChonkConfig config = nemochonk_test::TinyConfig("*E");
  config.dsa.fp8_indexer = false;
  config.dsa.fp8_kv_cache = false;
  // The registry re-parses config.raw, so the flags must be flipped in the
  // doc too (the parsed config alone does not reach the loaded model).
  config.raw["dsa"]["fp8_indexer"] = false;
  config.raw["dsa"]["fp8_kv_cache"] = false;
  const vllm::HfConfig hf = vllm::NemoChonkHfConfig(config);
  nemochonk_test::StTempFile st(
      nemochonk_test::BuildSt(nemochonk_test::TinyCheckpoint(config)));
  std::shared_ptr<std::vector<vllm::SafetensorsFile>> shards;
  shards = std::make_shared<std::vector<vllm::SafetensorsFile>>();
  shards->push_back(vllm::SafetensorsFile::Open(st.path()));
  std::unique_ptr<vllm::LoadedModel> model =
      vllm::ModelRegistry::Load(hf, vllm::ModelSource::FromSafetensors(*shards));
  CHECK(model->registration().architecture == "NemoChonkForCausalLM");

  vt::Queue cpu{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
  auto step = [&](const std::vector<int32_t>& tokens) {
    vllm::v1::CommonAttentionMetadata attn_meta{};
    vllm::v1::GDNAttentionMetadata gdn_meta{};
    std::vector<vllm::PagedKvCache> no_kv;
    std::vector<vllm::GdnStateCache> no_gdn;
    std::vector<int32_t> positions(tokens.size());
    for (size_t i = 0; i < positions.size(); ++i) positions[i] = static_cast<int32_t>(i);
    const std::vector<int32_t> no_indices;
    const vllm::ModelForwardInput in{tokens, positions, attn_meta, gdn_meta,
                                     no_kv,  no_gdn,    hf,         cpu, no_indices};
    return vllm::ModelRegistry::Forward(*model, in);
  };

  // Shape/finite asserts alone cannot see a deleted production call site (a
  // zeroed mixer output stays finite), so the decode is pinned against the
  // INDEPENDENT double reference - RefForward's own DSA mixer walk (the W2
  // pattern). This is the mutation the W7 spec's stop condition names for the
  // reachability case. The loaded arm runs bf16 stores, so the comparison is
  // a bf16-scale tolerance PLUS a token-exact last-row argmax pin.
  std::vector<SafetensorsFile> direct_shards;
  direct_shards.push_back(vllm::SafetensorsFile::Open(st.path()));
  const NemoChonkHostWeights direct = vllm::LoadNemoChonkSafetensors(config, direct_shards);
  auto argmax_of = [&](const std::vector<float>& logits, size_t row, size_t vocab) {
    const size_t base = row * vocab;
    size_t best = base;
    for (size_t i = base + 1; i < base + vocab; ++i) {
      if (logits[i] > logits[best]) best = i;
    }
    return best - base;
  };
  auto check_against_reference = [&](const std::vector<float>& got,
                                     const std::vector<int32_t>& ids, const char* what) {
    const std::vector<double> want = RefForward(config, direct, ids);
    REQUIRE(got.size() == want.size());
    double worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
      // The tolerance is MEASURED: the clean bf16-store gap on this fixture is
      // 6.1e-4 max; the deleted-call-site mutation (a zeroed DSA mixer output)
      // moves the logits 1.7e-2 - 27x the clean gap. 5e-3 sits 8x above the
      // noise and 3x below the signal. The argmax pin below is the discrete
      // half of the same detector.
      CHECK_MESSAGE(std::fabs(static_cast<double>(got[i]) - want[i]) <= 0.005,
                    what << ": logit " << i << " got " << got[i] << " want " << want[i]);
    }
    MESSAGE(what << ": max |got-want| = " << worst);
    const size_t vocab = config.vocab_size;
    const size_t base = (static_cast<size_t>(ids.size()) - 1) * vocab;
    size_t best = base;
    for (size_t i = base + 1; i < base + vocab; ++i) {
      if (got[i] > got[best]) best = i;
    }
    size_t want_best = base;
    for (size_t i = base + 1; i < base + vocab; ++i) {
      if (want[i] > want[want_best]) want_best = i;
    }
    CHECK_MESSAGE(best == want_best, what << ": the last-row argmax disagrees with the reference ("
                                          << best - base << " vs " << want_best - base << ")");
  };

  const vllm::ForwardLogits out = step({1, 2, 3});
  REQUIRE(out.host.size() == 3 * static_cast<size_t>(out.vocab));
  for (float v : out.host) CHECK(std::isfinite(v));
  const std::vector<float> out_rows(out.host.begin(), out.host.end());
  check_against_reference(out_rows, {1, 2, 3}, "prompt");
  const size_t vocab = static_cast<size_t>(out.vocab);
  const int32_t first_id = static_cast<int32_t>(argmax_of(out_rows, 2, vocab));

  // A grown prefix re-decodes through the same DSA block with a longer causal
  // window - the decode shape the W5 Owed token gate builds on - and the
  // grown decode must still match the reference AND keep the greedy argmax
  // consistent with the prompt's.
  const vllm::ForwardLogits grown = step({1, 2, 3, first_id});
  CHECK(grown.host.size() == 4 * static_cast<size_t>(grown.vocab));
  for (float v : grown.host) CHECK(std::isfinite(v));
  const std::vector<float> grown_rows(grown.host.begin(), grown.host.end());
  check_against_reference(grown_rows, {1, 2, 3, first_id}, "grown");
}

// ─── W8: the FP8 arms on the CPU forward (nemochonk-nano-tt-w8-fp8-arms) ────
namespace {

// The fork's UE8M0 exponent-bit trick, restated independently (the same oracle
// the op gate carries): floor the amax, divide by 448, round the exponent UP.
float Ue8m0Oracle(float amax, float amax_floor) {
  const float a = amax > amax_floor ? amax : amax_floor;
  const float raw = a / 448.0f;
  uint32_t bits;
  std::memcpy(&bits, &raw, sizeof(bits));
  bits = (bits + 0x007FFFFFu) & 0x7F800000u;
  float scale;
  std::memcpy(&scale, &bits, sizeof(scale));
  return scale;
}

// The production f32 linears, replicated loop-for-loop so the oracle's FP8
// inputs are the SAME floats the arm quantized (the quant formula itself is
// pinned against the independent double oracle in tests/vt/
// test_ops_dsa_indexer.cpp; this case pins the ARM COMPOSITION: which values
// get quantized, which rows get written, what the consumer reads back).
void RefF32Linear(const std::vector<float>& x, const std::vector<float>& w, int64_t m, int64_t k,
                  int64_t n, std::vector<float>* out) {
  out->assign(static_cast<size_t>(m * n), 0.0F);
  for (int64_t mi = 0; mi < m; ++mi) {
    for (int64_t ni = 0; ni < n; ++ni) {
      float acc = 0.0F;
      for (int64_t ki = 0; ki < k; ++ki) {
        acc += x[static_cast<size_t>(mi * k + ki)] * w[static_cast<size_t>(ni * k + ki)];
      }
      (*out)[static_cast<size_t>(mi * n + ni)] = acc;
    }
  }
}

// The production f32 LayerNorm (mean-subtracted, biased variance, weight AND
// bias), replicated loop-for-loop for the same reason.
void RefF32LayerNorm(const std::vector<float>& x, const std::vector<float>& g,
                     const std::vector<float>& b, int64_t rows, int64_t cols, double eps,
                     std::vector<float>* out) {
  out->assign(static_cast<size_t>(rows * cols), 0.0F);
  for (int64_t r = 0; r < rows; ++r) {
    float mean = 0.0F;
    for (int64_t c = 0; c < cols; ++c) mean += x[static_cast<size_t>(r * cols + c)];
    mean /= static_cast<float>(cols);
    float var = 0.0F;
    for (int64_t c = 0; c < cols; ++c) {
      const float d = x[static_cast<size_t>(r * cols + c)] - mean;
      var += d * d;
    }
    var /= static_cast<float>(cols);
    const float rstd = 1.0F / std::sqrt(var + static_cast<float>(eps));
    for (int64_t c = 0; c < cols; ++c) {
      (*out)[static_cast<size_t>(r * cols + c)] =
          (x[static_cast<size_t>(r * cols + c)] - mean) * rstd * g[static_cast<size_t>(c)] +
          b[static_cast<size_t>(c)];
    }
  }
}

}  // namespace

TEST_CASE("NemoChonk FP8 DSA arms: the indexer score and the fp8_ds_mla consumer "
          "on the CPU forward") {
  // The fixture pins the REAL shapes: indexer head_dim 128 (the 132-byte row)
  // and the 256-wide MQA head (the 528-byte row). The oracle quantizes with
  // the (independently pinned) tree helpers, walks the fork's formulas in
  // double, and reads the row layouts back BYTE-FOR-BYTE — so a dropped
  // k_scale, a skipped dequant, or a quant the arm stops feeding moves the
  // comparison.
  NemoChonkConfig config = TinyConfig("*");
  config.head_dim = 256;
  config.dsa.head_dim = 128;
  config.dsa.fp8_indexer = true;
  config.dsa.fp8_kv_cache = true;
  const int64_t tokens = 10;  // windows 9, 10 > topk 8: the full top-k runs
  const int64_t hidden = config.dim;
  const int64_t heads = config.n_heads;
  const int64_t hd = config.head_dim;
  const int64_t ih = config.dsa.n_heads;
  const int64_t id = config.dsa.head_dim;
  const int64_t topk = config.dsa.topk;
  const NemoChonkDsaWeights w = DsaTinyWeights(config, 45);
  const std::vector<float> x = Fill(static_cast<size_t>(tokens * hidden), 46);
  const std::vector<float> x_normed = Fill(static_cast<size_t>(tokens * hidden), 47);

  const std::vector<float> out =
      vllm::NemoChonkDsaForward(config, w, x, x_normed, tokens, NemoChonkDType::kF32);
  REQUIRE(out.size() == static_cast<size_t>(tokens * hidden));
  for (float v : out) CHECK(std::isfinite(v));

  // The selection the arm decided (deterministic; the oracle consumes it, the
  // score assertion below pins the logits that produced it).
  std::vector<float> logits;
  std::vector<int64_t> selection;
  vllm::NemoChonkDsaIndexer(config, w, x_normed, tokens, NemoChonkDType::kF32, &logits,
                            &selection);
  REQUIRE(logits.size() == static_cast<size_t>(tokens * tokens));
  REQUIRE(selection.size() == static_cast<size_t>(tokens * topk));

  // ── the same stage walk in the oracle ──
  // indexer.py:657-660: q_input_norm -> wq_b.
  std::vector<float> q_in, q, kw, k, wproj;
  RefF32LayerNorm(x_normed, w.q_input_norm, w.q_input_norm_bias, tokens, hidden,
                  config.dsa.norm_eps, &q_in);
  RefF32Linear(q_in, w.wq_b, tokens, hidden, ih * id, &q);
  RefF32Linear(x_normed, w.index_wk, tokens, hidden, id, &kw);
  RefF32LayerNorm(kw, w.k_norm, w.k_norm_bias, tokens, id, config.dsa.norm_eps, &k);
  RefF32Linear(x_normed, w.weights_proj, tokens, hidden, ih, &wproj);

  // indexer.py:695-704: per-(token, head) E4M3 Q + the UE8M0 scale; the K
  // rows; the scale read back from each row's F32 tail.
  const float q_floor = static_cast<float>(config.dsa.fp8_indexer_q_amax_floor);
  const float k_floor = static_cast<float>(config.dsa.fp8_indexer_k_amax_floor);
  constexpr int64_t kIdxRowBytes = 132;
  std::vector<float> q_dec(static_cast<size_t>(tokens * ih * id));
  std::vector<float> q_scale(static_cast<size_t>(tokens * ih));
  std::vector<uint8_t> k_rows(kIdxRowBytes * static_cast<size_t>(tokens));
  std::vector<float> k_scale(static_cast<size_t>(tokens));
  {
    std::vector<uint8_t> scratch(static_cast<size_t>(id));
    for (int64_t t = 0; t < tokens; ++t) {
      for (int64_t h = 0; h < ih; ++h) {
        const size_t base = static_cast<size_t>((t * ih + h) * id);
        vt::QuantE4m3Ue8m0Groups(q.data() + base, id, id, q_floor, scratch.data(),
                                 &q_scale[static_cast<size_t>(t * ih + h)]);
        for (int64_t d = 0; d < id; ++d) {
          q_dec[base + static_cast<size_t>(d)] =
              vt::F8E4M3ToF32(scratch[static_cast<size_t>(d)]);
        }
      }
      vt::WriteIndexerKRow(k.data() + t * id, id, k_floor,
                           &k_rows[kIdxRowBytes * static_cast<size_t>(t)]);
      std::memcpy(&k_scale[static_cast<size_t>(t)],
                  &k_rows[kIdxRowBytes * static_cast<size_t>(t) + id], 4);
    }
    // Every row's tail slot carries the UE8M0 scale the formula restates.
    for (int64_t t2 = 0; t2 < tokens; ++t2) {
      float amax = 0.0F;
      for (int64_t d = 0; d < id; ++d) {
        amax = std::max(amax, std::fabs(k[static_cast<size_t>(t2 * id + d)]));
      }
      CHECK(k_scale[static_cast<size_t>(t2)] == Ue8m0Oracle(amax, k_floor));
    }
  }

  // paged_mqa_logits.cpp:55-126 in double over the DECODED grid: per-head dot,
  // ReLU, the four-factor fold, head sum, the row's k_scale last.
  const double softmax_scale = 1.0 / std::sqrt(static_cast<double>(id));
  const double n_head_scale = 1.0 / std::sqrt(static_cast<double>(ih));
  double worst = 0.0;
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t s = 0; s <= t; ++s) {
      double acc = 0.0;
      for (int64_t h = 0; h < ih; ++h) {
        double dot = 0.0;
        for (int64_t d = 0; d < id; ++d) {
          dot += static_cast<double>(
                     q_dec[static_cast<size_t>((t * ih + h) * id + d)]) *
                 static_cast<double>(vt::F8E4M3ToF32(
                     k_rows[kIdxRowBytes * static_cast<size_t>(s) + static_cast<size_t>(d)]));
        }
        acc += static_cast<double>(wproj[static_cast<size_t>(t * ih + h)]) *
               static_cast<double>(q_scale[static_cast<size_t>(t * ih + h)]) *
               softmax_scale * n_head_scale * (dot > 0.0 ? dot : 0.0);
      }
      const double want = acc * static_cast<double>(k_scale[static_cast<size_t>(s)]);
      const double got = logits[static_cast<size_t>(t * tokens + s)];
      worst = std::max(worst, std::fabs(got - want) / std::max(1.0, std::fabs(want)));
    }
    for (int64_t s = t + 1; s < tokens; ++s) {
      CHECK(std::isinf(logits[static_cast<size_t>(t * tokens + s)]));
    }
  }
  MESSAGE("FP8 indexer: worst rel logit deviation " << worst);
  CHECK(worst < 1e-5);

  // ── the consumer: the fp8_ds_mla rows, dequantized, in the double MQA walk ──
  std::vector<float> qkv, key, value;
  RefF32Linear(x, w.wq, tokens, hidden, heads * hd, &qkv);
  RefF32Linear(x, w.wk, tokens, hidden, hd, &key);
  RefF32Linear(x, w.wv, tokens, hidden, hd, &value);
  constexpr int64_t kKvRowBytes = 528;  // 2*256 + 4 F32 scales
  std::vector<uint8_t> kv_rows(kKvRowBytes * static_cast<size_t>(tokens));
  for (int64_t t = 0; t < tokens; ++t) {
    vt::WriteFp8DsMlaRow(&key[static_cast<size_t>(t * hd)],
                         &value[static_cast<size_t>(t * hd)], hd, /*scale_floor=*/0.0f,
                         &kv_rows[kKvRowBytes * static_cast<size_t>(t)]);
  }
  const float scale_attn = 1.0F / std::sqrt(static_cast<float>(hd));
  std::vector<double> attn(static_cast<size_t>(tokens * heads * hd), 0.0);
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t h = 0; h < heads; ++h) {
      double best = -std::numeric_limits<double>::infinity();
      std::vector<double> scores;
      std::vector<std::vector<float>> sel_k, sel_v;
      for (int64_t j = 0; j < topk; ++j) {
        const int64_t s = selection[static_cast<size_t>(t * topk + j)];
        if (s < 0) continue;
        // Dequant read: the row's bytes and per-128 scales, decoded and
        // bf16-rounded — the workspace the fork's prefill consumer feeds its
        // bf16 kernel.
        const uint8_t* row = &kv_rows[kKvRowBytes * static_cast<size_t>(s)];
        const float* scales = reinterpret_cast<const float*>(row + 2 * hd);
        std::vector<float> kd(static_cast<size_t>(hd)), vd(static_cast<size_t>(hd));
        for (int64_t d = 0; d < hd; ++d) {
          kd[static_cast<size_t>(d)] = vllm::NemoChonkBf16Round(vt::F8E4M3ToF32(row[d]) *
                                                          scales[d / 128]);
          vd[static_cast<size_t>(d)] =
              vllm::NemoChonkBf16Round(vt::F8E4M3ToF32(row[hd + d]) * scales[(d / 128) + hd / 128]);
        }
        sel_k.push_back(std::move(kd));
        sel_v.push_back(std::move(vd));
        double dot = 0.0;
        for (int64_t d = 0; d < hd; ++d) {
          dot += static_cast<double>(qkv[static_cast<size_t>((t * heads + h) * hd + d)]) *
                 static_cast<double>(sel_k.back()[static_cast<size_t>(d)]);
        }
        scores.push_back(dot * scale_attn);
        best = std::max(best, scores.back());
      }
      REQUIRE(!scores.empty());
      double denom = 0.0;
      for (double& sc : scores) {
        sc = std::exp(sc - best);
        denom += sc;
      }
      for (size_t j = 0; j < scores.size(); ++j) {
        const double p = scores[j] / denom;
        for (int64_t d = 0; d < hd; ++d) {
          attn[static_cast<size_t>((t * heads + h) * hd + d)] +=
              p * static_cast<double>(sel_v[j][static_cast<size_t>(d)]);
        }
      }
    }
  }
  std::vector<float> attn_f(attn.size());
  for (size_t i = 0; i < attn.size(); ++i) attn_f[i] = static_cast<float>(attn[i]);
  const std::vector<float> want_out = [&] {
    std::vector<float> wo_out;
    RefF32Linear(attn_f, w.wo, tokens, heads * hd, hidden, &wo_out);
    return wo_out;
  }();
  double out_worst = 0.0;
  for (size_t i = 0; i < out.size(); ++i) {
    out_worst = std::max(out_worst, std::fabs(static_cast<double>(out[i]) -
                                              static_cast<double>(want_out[i])));
  }
  MESSAGE("FP8 consumer: worst abs output deviation " << out_worst);
  CHECK(out_worst < 1e-4);

  // The FP8 cache is LIVE: the same fixture on the non-FP8 arm produces a
  // different mixer output (the E4M3 cache rounding is a real rounding, not a
  // passthrough). The exact dequant round trip is pinned by the op gate.
  config.dsa.fp8_indexer = false;
  config.dsa.fp8_kv_cache = false;
  const std::vector<float> out_nonfp8 =
      vllm::NemoChonkDsaForward(config, w, x, x_normed, tokens, NemoChonkDType::kF32);
  bool differs = false;
  for (size_t i = 0; i < out.size(); ++i) differs = differs || out[i] != out_nonfp8[i];
  CHECK(differs);
}

TEST_CASE("NemoChonk FP8 DSA arms: an FP8-flagged config decodes through the "
          "registered entry on a CPU queue") {
  // Case 6's CPU half: the flags are SERVED, not descriptive. The fixture's
  // dims move to the FP8 formats (indexer 128, MQA 256) and the registered
  // factory decodes the * pattern that W7's CPU lift unlocked.
  NemoChonkConfig config = nemochonk_test::TinyConfig("*E");
  config.head_dim = 256;
  config.dsa.head_dim = 128;
  // The registry re-parses config.raw, so the FP8-format dims must be
  // overridden in BOTH the parsed config and the doc it re-reads.
  config.raw["head_dim"] = 256;
  config.raw["dsa"]["head_dim"] = 128;
  REQUIRE(config.dsa.fp8_indexer);
  REQUIRE(config.dsa.fp8_kv_cache);
  const vllm::HfConfig hf = vllm::NemoChonkHfConfig(config);
  nemochonk_test::StTempFile st(
      nemochonk_test::BuildSt(nemochonk_test::TinyCheckpoint(config)));
  std::shared_ptr<std::vector<vllm::SafetensorsFile>> shards;
  shards = std::make_shared<std::vector<vllm::SafetensorsFile>>();
  shards->push_back(vllm::SafetensorsFile::Open(st.path()));
  std::unique_ptr<vllm::LoadedModel> model =
      vllm::ModelRegistry::Load(hf, vllm::ModelSource::FromSafetensors(*shards));
  CHECK(model->registration().architecture == "NemoChonkForCausalLM");
  vt::Queue cpu{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
  vllm::ModelRegistry::Prepare(*model, hf, cpu);
  vllm::v1::CommonAttentionMetadata attn_meta{};
  vllm::v1::GDNAttentionMetadata gdn_meta{};
  const std::vector<int32_t> tokens{3, 1, 4, 1, 5};
  std::vector<int32_t> positions(tokens.size());
  for (size_t i = 0; i < positions.size(); ++i) positions[i] = static_cast<int32_t>(i);
  std::vector<vllm::PagedKvCache> no_kv;
  std::vector<vllm::GdnStateCache> no_gdn;
  const std::vector<int32_t> no_indices;
  const vllm::ModelForwardInput in{tokens, positions, attn_meta, gdn_meta,
                                   no_kv,  no_gdn,    hf,         cpu, no_indices};
  const vllm::ForwardLogits out = vllm::ModelRegistry::Forward(*model, in);
  REQUIRE(out.host.size() == tokens.size() * static_cast<size_t>(hf.vocab_size));
  for (float v : out.host) CHECK(std::isfinite(v));
}

TEST_CASE("NemoChonk registry prefill (tokens > 1) reaches the W2 stripe skip "
          "on a CPU queue") {
  // The CPU-configured half of the registry-level prefill reachability: the
  // only other registry prefill case lives in test_nemochonk_tt.cpp behind the
  // TT-backend CMake block, so a CPU-only build configured no registry-level
  // prefill at all. This case drives the same chain on a CPU queue with no
  // card: nemochonk_registry.cpp:166 -> NemoChonkForward ->
  // NemoChonkMoeForward (nemochonk_forward.cpp:989), whose `tokens > 1` gate
  // takes the striped down stage. The registry call passes no counter (the
  // seam's default argument), so the skip's observable is asserted at the
  // documented seam (NemoChonkMoeForward's `w2_rows_read`, nemochonk_forward.h)
  // on the SAME fixture weights the registry consumed: prefill advances it,
  // the joint-zero fixture strictly reduces it, and decode leaves it untouched.
  constexpr int64_t kW2Stripe = 32;
  constexpr int64_t kTokens = 3;

  json params = nemochonk_test::TinyParams("*E");
  params["dsa"]["fp8_indexer"] = false;
  params["dsa"]["fp8_kv_cache"] = false;
  params["moe"]["expert_hidden_dim"] = 3 * kW2Stripe;  // exactly three stripes
  const NemoChonkConfig config = vllm::ParseNemoChonkParamsJson(params);
  REQUIRE(config.moe.expert_hidden_dim == 3 * kW2Stripe);
  REQUIRE_FALSE(config.dsa.fp8_indexer);
  const vllm::HfConfig hf = vllm::NemoChonkHfConfig(config);
  nemochonk_test::StTempFile st(
      nemochonk_test::BuildSt(nemochonk_test::TinyCheckpoint(config)));
  std::shared_ptr<std::vector<vllm::SafetensorsFile>> shards;
  shards = std::make_shared<std::vector<vllm::SafetensorsFile>>();
  shards->push_back(vllm::SafetensorsFile::Open(st.path()));
  std::unique_ptr<vllm::LoadedModel> model =
      vllm::ModelRegistry::Load(hf, vllm::ModelSource::FromSafetensors(*shards));
  CHECK(model->registration().architecture == "NemoChonkForCausalLM");
  vt::Queue cpu{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
  vllm::ModelRegistry::Prepare(*model, hf, cpu);

  // The fixture's own host weights: the correctness oracle's weights AND the
  // counter seam's weights, both the bytes the registry loaded.
  std::vector<vllm::SafetensorsFile> direct_shards;
  direct_shards.push_back(vllm::SafetensorsFile::Open(st.path()));
  const NemoChonkHostWeights pristine = vllm::LoadNemoChonkSafetensors(config, direct_shards);
  NemoChonkHostWeights striped = pristine;
  size_t moe_block = striped.blocks.size();
  for (size_t i = 0; i < striped.blocks.size(); ++i) {
    if (!striped.blocks[i].moe.experts.empty()) moe_block = i;
  }
  REQUIRE(moe_block < striped.blocks.size());
  // Joint-zero stripes 0 and 2 in every expert (the focused unit's fixture): a
  // zeroed w1 feature row makes the gate output at that feature exactly zero
  // for every token, so those stripes are unread on the striped path.
  const int64_t latent = config.moe.expert_latent_dim;
  for (NemoChonkExpertWeights& expert : striped.blocks[moe_block].moe.experts) {
    const size_t w = static_cast<size_t>(expert.w1.size());
    REQUIRE(w == static_cast<size_t>(3 * kW2Stripe * latent));
    std::fill(expert.w1.begin(), expert.w1.begin() + static_cast<size_t>(kW2Stripe * latent),
              0.0F);
    std::fill(expert.w1.begin() + static_cast<size_t>(2 * kW2Stripe * latent),
              expert.w1.begin() + w, 0.0F);
  }

  // Prefill through the production entry: three tokens in ONE registry call.
  const std::vector<int32_t> ids{3, 1, 4};
  REQUIRE(static_cast<int64_t>(ids.size()) == kTokens);
  vllm::v1::CommonAttentionMetadata attn_meta{};
  vllm::v1::GDNAttentionMetadata gdn_meta{};
  std::vector<vllm::PagedKvCache> no_kv;
  std::vector<vllm::GdnStateCache> no_gdn;
  std::vector<int32_t> positions(ids.size());
  for (size_t i = 0; i < positions.size(); ++i) positions[i] = static_cast<int32_t>(i);
  const std::vector<int32_t> no_indices;
  const vllm::ModelForwardInput in{ids,  positions, attn_meta, gdn_meta,
                                   no_kv, no_gdn,    hf,        cpu,
                                   no_indices};
  const vllm::ForwardLogits out = vllm::ModelRegistry::Forward(*model, in);
  REQUIRE(out.host.size() == kTokens * static_cast<size_t>(hf.vocab_size));
  for (float v : out.host) CHECK(std::isfinite(v));

  // Correctness against the independent double reference over the same ids
  // (case 5's oracle). The skip is bit-identical to the dense path, so this
  // band IS the dense path's band; a broken skip that changed values moves it.
  // The tolerance is MEASURED: the clean bf16-store gap on this fixture is
  // 3.96e-4, so 0.005 (case 5's band) sits ~12x above the clean gap. The
  // disconnected-branch mutation (`if (tokens > 1)` -> `if (false)`) does NOT
  // move this band - the dense call is the skip's exact identity - which is
  // exactly why the counter assertions below are the case's red-first halves.
  const std::vector<double> want = RefForward(config, pristine, ids);
  REQUIRE(want.size() == out.host.size());
  double worst = 0.0;
  for (size_t i = 0; i < out.host.size(); ++i) {
    worst = std::max(worst, std::fabs(static_cast<double>(out.host[i]) - want[i]));
    CHECK_MESSAGE(std::fabs(static_cast<double>(out.host[i]) - want[i]) <= 0.005,
                  "logit ", i, " got ", out.host[i], " want ", want[i]);
  }
  MESSAGE("registry prefill: max |got-want| = ", worst);

  // The counter seam on the same weights (the registry entry passes no
  // counter, so this is the observable, at the seam the header documents).
  const NemoChonkDType dtype = pristine.dtype;
  const std::vector<float> shortcut = Fill(static_cast<size_t>(kTokens * config.dim), 52);
  int64_t pristine_rows = -1;
  int64_t striped_rows = -1;
  const std::vector<float> routed_pristine = vllm::NemoChonkMoeForward(
      config, pristine.blocks[moe_block], shortcut, kTokens, dtype, &pristine_rows);
  const std::vector<float> routed_striped = vllm::NemoChonkMoeForward(
      config, striped.blocks[moe_block], shortcut, kTokens, dtype, &striped_rows);
  REQUIRE(routed_pristine.size() == static_cast<size_t>(kTokens * config.dim));
  REQUIRE(routed_striped.size() == routed_pristine.size());
  CHECK_MESSAGE(pristine_rows > 0, "prefill wrote no counter: rows ", pristine_rows);
  CHECK_MESSAGE(striped_rows <= kTokens * config.moe.num_experts_per_tok * kW2Stripe,
                "striped w2 rows read ", striped_rows, " > the only live stripe's width");
  CHECK_MESSAGE(pristine_rows > striped_rows, "pristine w2 rows read ", pristine_rows,
                " <= striped ", striped_rows, ": the skip does not skip");
  int64_t decode_rows = -1;
  const std::vector<float> routed_decode = vllm::NemoChonkMoeForward(
      config, striped.blocks[moe_block], shortcut, 1, dtype, &decode_rows);
  REQUIRE(routed_decode.size() == static_cast<size_t>(config.dim));
  CHECK_MESSAGE(decode_rows == -1, "decode wrote the counter: rows ", decode_rows);
}

// ─── W8: the MTP draft head (nemochonk-nano-tt-w8-mtp) ──────────────────────
namespace {

// Hand-built draft weights at the tiny dims (the Fill pattern; the draft's
// own indexer carries the mtp.dsa dims, the MQA consumer the trunk head's).
vllm::NemoChonkMtpWeights MtpTinyWeights(const NemoChonkConfig& c, int seed) {
  vllm::NemoChonkMtpWeights m;
  const int64_t hidden = c.dim;
  const int64_t ih = c.mtp.dsa.n_heads;
  const int64_t id = c.mtp.dsa.head_dim;
  const int64_t mqa_q = c.n_heads * c.head_dim;
  const int64_t latent = c.moe.expert_latent_dim;
  const int64_t inter = c.moe.expert_hidden_dim;
  const int64_t shared_hidden = inter * c.moe.num_shared_experts;
  uint32_t s = static_cast<uint32_t>(seed) * 7919u;
  auto fill = [&](size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = nemochonk_test::Synth(s, 0.6f);
    ++s;
    return v;
  };
  m.eagle_linear = fill(static_cast<size_t>(hidden * 2 * hidden));
  m.norm = fill(static_cast<size_t>(hidden));
  m.norm_e = fill(static_cast<size_t>(hidden));
  m.norm_h = fill(static_cast<size_t>(hidden));
  m.layer_attn_norm = fill(static_cast<size_t>(hidden));
  m.layer_ffn_norm = fill(static_cast<size_t>(hidden));
  m.layer_shortcut_norm = fill(static_cast<size_t>(hidden));
  m.layer_dsa.q_input_norm = fill(static_cast<size_t>(hidden));
  m.layer_dsa.q_input_norm_bias = fill(static_cast<size_t>(hidden));
  m.layer_dsa.k_norm = fill(static_cast<size_t>(id));
  m.layer_dsa.k_norm_bias = fill(static_cast<size_t>(id));
  m.layer_dsa.wq_b = fill(static_cast<size_t>(ih * id * hidden));
  m.layer_dsa.index_wk = fill(static_cast<size_t>(id * hidden));
  m.layer_dsa.weights_proj = fill(static_cast<size_t>(ih * hidden));
  m.layer_dsa.wq = fill(static_cast<size_t>(mqa_q * hidden));
  m.layer_dsa.wk = fill(static_cast<size_t>(c.head_dim * hidden));
  m.layer_dsa.wv = fill(static_cast<size_t>(c.head_dim * hidden));
  m.layer_dsa.wo = fill(static_cast<size_t>(hidden * mqa_q));
  m.layer_moe.gate = fill(static_cast<size_t>(c.moe.num_experts * hidden));
  m.layer_moe.router_bias = fill(static_cast<size_t>(c.moe.num_experts));
  m.layer_moe.down = fill(static_cast<size_t>(latent * hidden));
  m.layer_moe.norm = fill(static_cast<size_t>(latent));
  m.layer_moe.up = fill(static_cast<size_t>(hidden * latent));
  m.layer_moe.shared_w1 = fill(static_cast<size_t>(shared_hidden * hidden));
  m.layer_moe.shared_w2 = fill(static_cast<size_t>(hidden * shared_hidden));
  m.layer_moe.experts.resize(static_cast<size_t>(c.moe.num_experts));
  for (auto& ew : m.layer_moe.experts) {
    ew.w1 = fill(static_cast<size_t>(inter * latent));
    ew.w2 = fill(static_cast<size_t>(latent * inter));
  }
  m.materialized = true;
  return m;
}

// The fork's mtp.py:276-297 in double: embed + megatron norms, the Eagle
// concat projection, the ONE decoder layer over the SAME normed stream (the
// W7 trunk mixer's double walk, both inputs normed), the fused-add residual
// pair, the latent-MoE shortcut compose, the final fused norm.
std::vector<double> RefMtpForward(const NemoChonkConfig& c, const vllm::NemoChonkMtpWeights& m,
                                  const NemoChonkHostWeights& t,
                                  const std::vector<int32_t>& ids,
                                  const std::vector<float>& eagle_hidden) {
  const int64_t tokens = static_cast<int64_t>(ids.size());
  const int64_t hidden = c.dim;
  std::vector<double> e(static_cast<size_t>(tokens * hidden));
  for (int64_t i = 0; i < tokens; ++i) {
    for (int64_t j = 0; j < hidden; ++j) {
      e[static_cast<size_t>(i * hidden + j)] =
          static_cast<double>(
              t.embed[static_cast<size_t>(ids[static_cast<size_t>(i)] * hidden + j)]);
    }
  }
  std::vector<double> h(static_cast<size_t>(tokens * hidden));
  for (size_t i = 0; i < h.size(); ++i) h[i] = static_cast<double>(eagle_hidden[i]);
  if (c.mtp.norm_strategy == "megatron") {
    e = RefRmsNorm(e, m.norm_e, tokens, hidden, c.norm_eps);
    h = RefRmsNorm(h, m.norm_h, tokens, hidden, c.norm_eps);
  }
  std::vector<double> concat(static_cast<size_t>(tokens * 2 * hidden));
  for (int64_t i = 0; i < tokens; ++i) {
    for (int64_t j = 0; j < hidden; ++j) {
      concat[static_cast<size_t>(i * 2 * hidden + j)] = e[static_cast<size_t>(i * hidden + j)];
      concat[static_cast<size_t>(i * 2 * hidden + hidden + j)] =
          h[static_cast<size_t>(i * hidden + j)];
    }
  }
  const std::vector<double> x = RefLinear(concat, m.eagle_linear, tokens, 2 * hidden, hidden);

  // First call: residual = x, a fresh residual (mtp.py:172-175).
  std::vector<double> residual = x;
  const std::vector<double> normed_attn = RefRmsNorm(x, m.layer_attn_norm, tokens, hidden,
                                                     c.norm_eps);
  NemoChonkConfig draft_cfg = c;
  draft_cfg.dsa = c.mtp.dsa;
  const std::vector<float> normed_attn_f(normed_attn.begin(), normed_attn.end());
  const std::vector<double> attn =
      RefDsaMixer(draft_cfg, m.layer_dsa, normed_attn_f, normed_attn_f, tokens);
  std::vector<double> r2(static_cast<size_t>(tokens * hidden));
  for (size_t i = 0; i < r2.size(); ++i) r2[i] = attn[i] + residual[i];
  const std::vector<double> normed_ffn = RefRmsNorm(r2, m.layer_ffn_norm, tokens, hidden,
                                                    c.norm_eps);
  const std::vector<double> routed_in = RefRmsNorm(residual, m.layer_shortcut_norm, tokens,
                                                   hidden, c.norm_eps);
  // The latent MoE: the router and down proj on the shortcut-normed stream,
  // the shared experts on the FFN-normed one, routed + shared (moe.py:431-452).
  NemoChonkBlockWeights view;
  view.moe = m.layer_moe;
  std::vector<double> routed = RefMoe(c, view, routed_in, tokens);
  std::vector<double> shared = RefShared(c, m.layer_moe, normed_ffn, tokens);
  std::vector<double> ffn_out(routed.size());
  for (size_t i = 0; i < ffn_out.size(); ++i) ffn_out[i] = routed[i] + shared[i];
  std::vector<double> fused(static_cast<size_t>(tokens * hidden));
  for (size_t i = 0; i < fused.size(); ++i) fused[i] = ffn_out[i] + r2[i];
  return RefRmsNorm(fused, m.norm, tokens, hidden, c.norm_eps);
}

}  // namespace

TEST_CASE("NemoChonk W8 un-skip: the draft inventory loads and the ledger moves "
          "by exactly the un-skipped names") {
  // Case 2: the MTP inventory through the reader on a synthetic config, both
  // polarities - without the draft store the names stay skipped-and-counted
  // (W5-W8 unchanged), with it they load eagerly and the skipped bucket
  // empties, with zero-unaccounted preserved.
  NemoChonkConfig config = nemochonk_test::TinyConfig("*E");
  config.mtp.dsa.fp8_indexer = false;
  config.raw["mtp"]["dsa"]["fp8_indexer"] = false;
  nemochonk_test::StTempFile st(nemochonk_test::BuildSt(nemochonk_test::TinyCheckpoint(config)));
  std::vector<vllm::SafetensorsFile> shards;
  shards.push_back(vllm::SafetensorsFile::Open(st.path()));

  // The synthetic checkpoint's own name census: the tiny dims carry 26
  // kMtpOther tensors (no qscale sidecars - the tiny builder never emits
  // them) and num_experts*4 kMtpExpert tensors.
  int64_t mtp_other = 0;
  int64_t mtp_expert = 0;
  int64_t total = 0;
  {
    const vllm::SafetensorsFile& f = shards.front();
    for (const std::string& name : f.Names()) {
      ++total;
      const vllm::NemoChonkTensorClass tc = vllm::ClassifyNemoChonkTensor(name);
      if (tc == vllm::NemoChonkTensorClass::kMtpOther) ++mtp_other;
      if (tc == vllm::NemoChonkTensorClass::kMtpExpert) ++mtp_expert;
    }
  }
  // 25: mtp_linear + 3 norms + the layer's 3 norms + 4 MQA + 8 indexer +
  // gate + router_biases + 3 routed-latent + 2 shared-expert (the tiny
  // builder emits no qscale sidecars; the pinned checkpoint's 33 carries
  // the 8 sidecars).
  REQUIRE(mtp_other == 25);
  REQUIRE(mtp_expert == config.moe.num_experts * 4);

  // WITHOUT the draft store: the MTP classes skip-and-count, unchanged from
  // W5-W8; zero-unaccounted holds.
  // `.count()` on a map is key presence (0/1); the ledger's VALUE is the count.
  auto skipped_of = [](const NemoChonkHostWeights& w, vllm::NemoChonkTensorClass tc) {
    const auto it = w.accounting.skipped.find(tc);
    return it == w.accounting.skipped.end() ? 0 : it->second;
  };
  NemoChonkHostWeights plain;
  REQUIRE_NOTHROW(plain = vllm::LoadNemoChonkSafetensors(config, shards));
  CHECK(skipped_of(plain, vllm::NemoChonkTensorClass::kMtpOther) == mtp_other);
  CHECK(skipped_of(plain, vllm::NemoChonkTensorClass::kMtpExpert) == mtp_expert);
  CHECK(plain.accounting.loaded + plain.accounting.Deferred() + plain.accounting.Skipped() ==
        total);

  // WITH the draft store: the 26 + 64 names load through the dense arms (the
  // eager policy), the skipped bucket loses exactly those classes, and the
  // invariant still holds. The draft store itself is validated and ready.
  vllm::NemoChonkMtpWeights mtp;
  NemoChonkHostWeights full;
  REQUIRE_NOTHROW(full = vllm::LoadNemoChonkSafetensors(config, shards, nullptr, &mtp));
  CHECK(skipped_of(full, vllm::NemoChonkTensorClass::kMtpOther) == 0);
  CHECK(skipped_of(full, vllm::NemoChonkTensorClass::kMtpExpert) == 0);
  CHECK(full.accounting.loaded + full.accounting.Deferred() + full.accounting.Skipped() ==
        total);
  CHECK(mtp.materialized);
  REQUIRE_NOTHROW(vllm::NemoChonkValidateMtpWeights(config, mtp, full));
  CHECK(mtp.eagle_linear.size() == static_cast<size_t>(config.dim * 2 * config.dim));
  CHECK(mtp.layer_moe.experts.size() == static_cast<size_t>(config.moe.num_experts));
  // The standalone loader reads the same names into the same store.
  vllm::NemoChonkMtpWeights standalone;
  REQUIRE_NOTHROW(standalone = vllm::LoadNemoChonkMtpSafetensors(config, shards, nullptr));
  CHECK(standalone.eagle_linear == mtp.eagle_linear);
  CHECK(standalone.layer_moe.experts.size() == mtp.layer_moe.experts.size());
}

TEST_CASE("NemoChonk W8 draft head: the Eagle projection, the megatron norms "
          "and the one decoder layer mirror the fork in double") {
  // Cases 3-4: the whole draft forward - embed + norm_e/norm_h, the concat
  // projection, the SAME-stream DSA stage, the fused-add residual pair, the
  // latent-MoE shortcut compose, the final fused norm - against an
  // independent double transcription of mtp.py:276-297. The non-FP8 reading
  // of the tiny draft (index head_dim 4 has no FP8 row format; the flags-off
  // reading is the W7/W8 reference branch).
  NemoChonkConfig config = nemochonk_test::TinyConfig("*E");
  config.mtp.dsa.fp8_indexer = false;
  const int64_t tokens = 6;
  nemochonk_test::StTempFile st(nemochonk_test::BuildSt(nemochonk_test::TinyCheckpoint(config)));
  std::vector<vllm::SafetensorsFile> shards;
  shards.push_back(vllm::SafetensorsFile::Open(st.path()));
  NemoChonkHostWeights target;
  REQUIRE_NOTHROW(target = vllm::LoadNemoChonkSafetensors(config, shards));
  // The DRAFT weights are hand-built (the Fill pattern), so the double gate
  // is not tied to the loader's byte choices; the target rides the reader.
  vllm::NemoChonkMtpWeights mtp = MtpTinyWeights(config, 7);

  const std::vector<int32_t> ids{1, 3, 5, 7, 9, 11};
  const std::vector<float> eagle_hidden = Fill(static_cast<size_t>(tokens * config.dim), 31);
  // THE EXACT GATE AT kF32: the loaded weights are f32 stores, so with the
  // activation dtype off the arms differ only by double-vs-f32 accumulation -
  // a structural defect still moves this far above the f32 noise.
  target.dtype = NemoChonkDType::kF32;
  std::vector<float> got;
  REQUIRE_NOTHROW(got = vllm::NemoChonkMtpForward(config, mtp, target, ids, eagle_hidden));
  REQUIRE(got.size() == static_cast<size_t>(tokens * config.dim));
  {
    const std::vector<double> want = RefMtpForward(config, mtp, target, ids, eagle_hidden);
    double worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
    }
    MESSAGE("draft forward (kF32): max |got-want| = " << worst);
    CHECK(worst <= 1e-4);
  }
  // THE kBF16 ARM: the model dtype the reader resolves. The bf16 stores
  // accumulate; the band is the measured clean gap with 2x headroom, and the
  // structural-defect scale (a zeroed stage) moves far above it.
  target.dtype = NemoChonkDType::kBF16;
  REQUIRE_NOTHROW(got = vllm::NemoChonkMtpForward(config, mtp, target, ids, eagle_hidden));
  {
    const std::vector<double> want = RefMtpForward(config, mtp, target, ids, eagle_hidden);
    double worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
    }
    MESSAGE("draft forward (kBF16): max |got-want| = " << worst);
    CHECK(worst <= 0.05);
  }
  for (float v : got) CHECK(std::isfinite(v));
  // Not a constant map: a zeroed stage would still be finite and shaped.
  bool differs = false;
  for (size_t i = 1; i < got.size(); ++i) differs = differs || got[i] != got[0];
  CHECK(differs);
  // The draft's lm_head is the TARGET's output matrix (nothing to read - the
  // census fact); the logits form applies it.
  const std::vector<float> logits = vllm::NemoChonkMtpLogits(config, target, got);
  CHECK(logits.size() == static_cast<size_t>(tokens * config.vocab_size));
  for (float v : logits) CHECK(std::isfinite(v));
}

TEST_CASE("NemoChonk W8 GDP state brick: the depth-shaped state steps, copies "
          "and rolls back token-exact against the batch forward") {
  // Case 5a: NemoChonkGdpStateShape is the fork's state_shape (conv_len =
  // kernel - 1 + num_spec); stepping T tokens one at a time from a zero state
  // reproduces NemoChonkGdpForward's mixer output bit-for-bit; the copy is a
  // true snapshot; the rollback restores the accepted prefix's conv window
  // and the re-extension matches a fresh run.
  const NemoChonkConfig config = TinyConfig("MEM-");
  const int64_t tokens = 9;
  const int64_t num_spec = 3;
  const vllm::NemoChonkGdpStateShape shape = vllm::NemoChonkGdpStateShapeOf(config, num_spec);
  CHECK(shape.conv_cols == config.gdp.conv_kernel_size - 1 + num_spec);
  CHECK(shape.conv_rows ==
        config.gdp.n_qk_heads * config.gdp.qk_head_dim +
            config.gdp.n_qk_heads * config.gdp.num_householder * config.gdp.qk_head_dim +
            config.gdp.n_v_heads * config.gdp.num_householder * config.gdp.v_head_dim);
  CHECK(shape.recurrent_elems ==
        config.gdp.n_v_heads * config.gdp.v_head_dim * config.gdp.qk_head_dim);

  NemoChonkBlockWeights bw;
  bw.gdp.wq = Fill(static_cast<size_t>(config.gdp.n_qk_heads * config.gdp.qk_head_dim *
                                       config.dim),
                   41);
  bw.gdp.wk = Fill(static_cast<size_t>(config.gdp.n_qk_heads * config.gdp.num_householder *
                                       config.gdp.qk_head_dim * config.dim),
                   42);
  bw.gdp.wv = Fill(static_cast<size_t>(config.gdp.n_v_heads * config.gdp.num_householder *
                                       config.gdp.v_head_dim * config.dim),
                   43);
  bw.gdp.wo_gate =
      Fill(static_cast<size_t>(config.gdp.n_v_heads * config.gdp.v_head_dim * config.dim), 44);
  bw.gdp.wo = Fill(static_cast<size_t>(
                       config.dim * config.gdp.n_v_heads * config.gdp.v_head_dim),
                   45);
  bw.gdp.q_conv =
      Fill(static_cast<size_t>(config.gdp.n_qk_heads * config.gdp.qk_head_dim *
                               config.gdp.conv_kernel_size),
           46);
  bw.gdp.k_conv = Fill(static_cast<size_t>(config.gdp.n_qk_heads * config.gdp.num_householder *
                                           config.gdp.qk_head_dim *
                                           config.gdp.conv_kernel_size),
                       47);
  bw.gdp.v_conv = Fill(static_cast<size_t>(config.gdp.n_v_heads * config.gdp.num_householder *
                                           config.gdp.v_head_dim *
                                           config.gdp.conv_kernel_size),
                       48);
  bw.gdp.w_decay = Fill(static_cast<size_t>(config.gdp.n_v_heads * config.dim), 49);
  bw.gdp.w_beta = Fill(static_cast<size_t>(config.gdp.n_v_heads * config.gdp.num_householder *
                                           config.dim),
                       50);
  bw.gdp.a_log = Fill(static_cast<size_t>(config.gdp.n_v_heads), 51);
  bw.gdp.dt_bias = Fill(static_cast<size_t>(config.gdp.n_v_heads), 52);
  bw.gdp.o_norm = Fill(static_cast<size_t>(config.gdp.n_v_heads * config.gdp.v_head_dim), 53);

  const std::vector<float> x = Fill(static_cast<size_t>(tokens * config.dim), 54);
  const std::vector<float> batch =
      vllm::NemoChonkGdpForward(config, bw.gdp, x, tokens, NemoChonkDType::kF32);

  // Token-by-token steps from a zero state: bit-exact against the batch.
  vllm::NemoChonkGdpLayerState state;
  state.conv_rows = shape.conv_rows;
  state.conv_cols = shape.conv_cols;
  state.conv.assign(static_cast<size_t>(shape.conv_rows * shape.conv_cols), 0.0F);
  state.recurrent.assign(static_cast<size_t>(shape.recurrent_elems), 0.0F);
  std::vector<float> stepped(static_cast<size_t>(tokens * config.dim));
  std::vector<vllm::NemoChonkGdpLayerState> snapshots;
  for (int64_t t = 0; t < tokens; ++t) {
    std::vector<float> row(x.begin() + static_cast<long>(t * config.dim),
                           x.begin() + static_cast<long>((t + 1) * config.dim));
    std::vector<float> out;
    vllm::NemoChonkGdpStateStep(config, bw.gdp, row, NemoChonkDType::kF32, &state, &out);
    for (int64_t j = 0; j < config.dim; ++j) {
      stepped[static_cast<size_t>(t * config.dim + j)] = out[static_cast<size_t>(j)];
    }
    snapshots.push_back(state);
  }
  REQUIRE(batch.size() == stepped.size());
  for (size_t i = 0; i < batch.size(); ++i) {
    CHECK_MESSAGE(batch[i] == stepped[i], "GDP state step diverges at " << i);
  }

  // THE DEPTH WALK: tokens 6..8 are the speculative verify; the accepted
  // prefix ends at snapshot 5. Rolling the 3 speculative taps off the LAST
  // snapshot must restore the base window the pre-verify snapshot carried -
  // column-wise on the kernel-1 window per channel (the deeper columns are
  // the rollback's refilled don't-cares; only the window has a contract).
  vllm::NemoChonkGdpLayerState accepted = snapshots[static_cast<size_t>(tokens - 1)];
  vllm::NemoChonkGdpLayerState rolled = snapshots[static_cast<size_t>(tokens - 1)];
  vllm::NemoChonkGdpStateRollback(config, 3, &rolled);
  const vllm::NemoChonkGdpLayerState pre_verify = snapshots[static_cast<size_t>(tokens - 4)];
  REQUIRE(rolled.conv.size() == pre_verify.conv.size());
  {
    const int64_t kernel = config.gdp.conv_kernel_size;
    const int64_t conv_len = rolled.conv_cols;
    int64_t checked = 0;
    for (int64_t ch = 0; ch < rolled.conv_rows; ++ch) {
      for (int64_t col = conv_len - (kernel - 1); col < conv_len; ++col) {
        CHECK(rolled.conv[static_cast<size_t>(ch * conv_len + col)] ==
              pre_verify.conv[static_cast<size_t>(ch * conv_len + col)]);
        ++checked;
      }
    }
    CHECK(checked == rolled.conv_rows * (kernel - 1));
  }
  CHECK(rolled.recurrent == accepted.recurrent);  // the slot rollback is the caller's select
  vllm::NemoChonkGdpLayerState copy;
  vllm::NemoChonkGdpStateCopy(rolled, &copy);
  CHECK(copy.conv == rolled.conv);
  CHECK(copy.recurrent == rolled.recurrent);
  // A rollback deeper than the speculative columns refuses by name.
  CHECK_THROWS_AS(vllm::NemoChonkGdpStateRollback(config, num_spec + 1, &rolled),
                  std::exception);
  // Re-extension from the rolled-back state over the accepted continuation
  // equals the same run from the copied snapshot (commit == copy).
  const std::vector<float> cont = Fill(static_cast<size_t>(2 * config.dim), 55);
  std::vector<float> a0, a1;
  vllm::NemoChonkGdpStateStep(config, bw.gdp,
                              std::vector<float>(cont.begin(), cont.begin() + config.dim),
                              NemoChonkDType::kF32, &rolled, &a0);
  vllm::NemoChonkGdpStateStep(config, bw.gdp,
                              std::vector<float>(cont.begin(), cont.begin() + config.dim),
                              NemoChonkDType::kF32, &copy, &a1);
  CHECK(a0 == a1);
  (void)accepted;
}

TEST_CASE("NemoChonk W8 propose/verify at K=1 and K=3: accept-iff-equal, "
          "per-depth counters, the draft KV rewind") {
  // Case 5b: the host propose (the speculator contract's prefill + k-1 decode
  // steps over the draft's OWN KV layer) and the verify (the standard
  // RejectionSampler) against an independent accept walk. The spliced prefill
  // rewrites the KV rows byte-identically after a rollback; the per-depth
  // counters and the sampler counts are pinned against the loop arithmetic.
  NemoChonkConfig config = nemochonk_test::TinyConfig("*E");
  config.dsa.fp8_indexer = false;   // the trunk flags: the non-FP8 reference
  config.dsa.fp8_kv_cache = false;  // reading (the tiny dims have no FP8 rows)
  config.mtp.dsa.fp8_indexer = false;
  nemochonk_test::StTempFile st(nemochonk_test::BuildSt(nemochonk_test::TinyCheckpoint(config)));
  std::vector<vllm::SafetensorsFile> shards;
  shards.push_back(vllm::SafetensorsFile::Open(st.path()));
  NemoChonkHostWeights target;
  REQUIRE_NOTHROW(target = vllm::LoadNemoChonkSafetensors(config, shards, nullptr));
  vllm::NemoChonkMtpWeights mtp;
  REQUIRE_NOTHROW(mtp = vllm::LoadNemoChonkMtpSafetensors(config, shards, nullptr));

  std::vector<int32_t> prefix{1, 3, 5, 7};
  {
    const std::vector<float> hidden = vllm::NemoChonkForwardHidden(config, target, prefix);
    const std::vector<float> logits = vllm::NemoChonkForward(config, target, prefix);
    int32_t best = 0;
    for (int64_t v = 1; v < config.vocab_size; ++v) {
      if (logits[(prefix.size() - 1) * static_cast<size_t>(config.vocab_size) +
                 static_cast<size_t>(v)] >
          logits[(prefix.size() - 1) * static_cast<size_t>(config.vocab_size) +
                 static_cast<size_t>(best)]) {
        best = v;
      }
    }
    prefix.push_back(best);
    (void)hidden;
  }

  vllm::NemoChonkMtpDraftKv kv;
  vllm::NemoChonkMtpDraftKvReset(&kv, config, 256);
  // The first propose: the verify batch is the prompt, num_sampled 1, no
  // rejections - the splice is the prompt shifted with the sampled token
  // spliced (query_len = 4).
  const std::vector<float> target_hidden =
      vllm::NemoChonkForwardHidden(config, target, prefix);
  const vllm::NemoChonkMtpProposal p1 = vllm::NemoChonkMtpProposeDrafts(
      config, mtp, target, prefix, target_hidden, prefix.back(), /*num_sampled=*/1,
      /*num_rejected=*/0, /*depth=*/3, &kv);
  REQUIRE(p1.draft_tokens.size() == 3);
  CHECK(p1.num_draft_decode_forwards == 2);  // the k-1 decode forwards RAN
  const int64_t query_len = static_cast<int64_t>(prefix.size());  // nr == 0
  CHECK(kv.length == query_len + 2);  // the spliced span + 2 decode slots

  // THE VERIFY: the target forward over [prefix + drafts], then the accept
  // walk; independently re-derived accept counts must equal the sampler's.
  std::vector<int32_t> batch = prefix;
  batch.insert(batch.end(), p1.draft_tokens.begin(), p1.draft_tokens.end());
  const std::vector<float> batch_logits = vllm::NemoChonkForward(config, target, batch);
  const std::vector<float> batch_hidden = vllm::NemoChonkForwardHidden(config, target, batch);
  const vllm::NemoChonkMtpVerifyResult verified =
      vllm::NemoChonkMtpVerify(config, target, prefix, p1.draft_tokens, batch_logits,
                               batch_hidden);
  // The independent greedy walk (rejection_sampler.h's is_greedy branch).
  const int64_t vocab = config.vocab_size;
  auto argmax_row = [&](int64_t row) {
    size_t base = static_cast<size_t>(row * vocab);
    size_t best = base;
    for (size_t i = base + 1; i < base + static_cast<size_t>(vocab); ++i) {
      if (batch_logits[i] > batch_logits[best]) best = i;
    }
    return static_cast<int32_t>(best - base);
  };
  int want_accepted = 0;
  for (int64_t i = 0; i < static_cast<int64_t>(p1.draft_tokens.size()); ++i) {
    if (p1.draft_tokens[static_cast<size_t>(i)] != argmax_row(prefix.size() - 1 + i)) break;
    ++want_accepted;
  }
  CHECK(verified.sampler.num_sampled[0] == want_accepted + 1);
  CHECK(verified.sampler.num_rejected[0] ==
        static_cast<int32_t>(p1.draft_tokens.size()) - want_accepted);
  // The KV rewind drops exactly the rejected depths' rows.
  const int accepted = static_cast<int>(verified.sampler.num_sampled[0]) - 1;
  vllm::NemoChonkMtpDraftKvRollback(accepted, &kv);
  CHECK(kv.length == static_cast<int64_t>(accepted));

  // The rewrite after the rollback is byte-identical: the same splice over the
  // same Eagle inputs reproduces the same prefill hidden, so the accepted
  // prefix's rows are stable across proposes.
  std::vector<float> prefill_again;
  {
    std::vector<int64_t> vp(prefix.size());
    for (size_t i = 0; i < vp.size(); ++i) vp[i] = static_cast<int64_t>(i);
    const vllm::v1::SpecPrefillInputs spi = vllm::v1::prepare_prefill_inputs(
        prefix, vp, {0, static_cast<int32_t>(prefix.size())},
        {static_cast<int32_t>(prefix.size())}, {0}, {prefix.back()}, {prefix.back()}, {1}, {0},
        1);
    const int64_t ql = prefix.size();
    std::vector<int32_t> ids2(spi.input_ids.begin(), spi.input_ids.begin() + ql);
    std::vector<int32_t> pos2(static_cast<size_t>(ql));
    for (int64_t i = 0; i < ql; ++i) pos2[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    std::vector<float> eh(target_hidden.begin(),
                          target_hidden.begin() + static_cast<long>(ql * config.dim));
    vllm::NemoChonkMtpDraftKv kv2;
    vllm::NemoChonkMtpDraftKvReset(&kv2, config, 256);
    prefill_again = vllm::NemoChonkMtpForwardStep(config, mtp, target, ids2, pos2, eh, &kv2);
    CHECK(kv2.length == ql);
    // And the KV form over the spliced span equals the DENSE form over the
    // same tokens (the paged==dense anchor; same Eagle hidden rows).
    const std::vector<float> dense = vllm::NemoChonkMtpForward(config, mtp, target, ids2, eh);
    REQUIRE(prefill_again.size() == dense.size());
    for (size_t i = 0; i < dense.size(); ++i) CHECK(prefill_again[i] == dense[i]);
  }

  // Depth is a parameter: k=1 early-exits after the prefill and reports no
  // decode forwards.
  const vllm::NemoChonkMtpProposal p_one = vllm::NemoChonkMtpProposeDrafts(
      config, mtp, target, prefix, target_hidden, prefix.back(), 1, 0, /*depth=*/1, &kv);
  CHECK(p_one.draft_tokens.size() == 1);
  CHECK(p_one.num_draft_decode_forwards == 0);
}

TEST_CASE("NemoChonk W8 reachability: a * pattern + MTP config drafts and "
          "verifies through ModelRegistry, and the accepted tokens do not "
          "change with depth") {
  // Case 6: the registered factory on a CPU queue - Load, attach, decode.
  // The MTP arms are gated against depth 0 (the greedy baseline loop) on the
  // IDENTICAL workload: the emitted tokens must be identical at k=0, k=1 and
  // k=3 (MTP proposes, the target verifies; the output must not change), and
  // the throughput axis is recorded - the acceptance rig (a constant-argmax
  // target, a zero draft) makes the drafter's acceptance the DEPTH, which the
  // synthetic gate model cannot produce from random weights (the trained
  // drafter's rate is the real-weights anchor the spec's ## Owed carries).
  NemoChonkConfig config = nemochonk_test::TinyConfig("*E");
  config.dsa.fp8_indexer = false;
  config.dsa.fp8_kv_cache = false;
  config.mtp.dsa.fp8_indexer = false;
  config.raw["dsa"]["fp8_indexer"] = false;
  config.raw["dsa"]["fp8_kv_cache"] = false;
  config.raw["mtp"]["dsa"]["fp8_indexer"] = false;

  // THE ACCEPTANCE RIG: output.weight is rank-1 (one constant row), so the
  // target's greedy argmax is 0 at every position regardless of the hidden;
  // the draft's mtp tensors are all zero, so the draft's argmax is 0 too - a
  // proposal of 0 is accepted at EVERY depth. This exercises the loop's fast
  // path (the propose-verify-accept cycle, the per-depth counters, the KV
  // rewind) and a measured throughput delta; it rigs nothing the unit gates
  // pin, because the draft math is pinned against the double reference above.
  auto rig_tensors = [](const NemoChonkConfig& c) {
    std::vector<nemochonk_test::StTensorBytes> ts =
        nemochonk_test::TinyCheckpoint(c);
    const std::string zero_bf16 = std::string(2, '\0');
    for (auto& t : ts) {
      const bool mtp_tensor = t.name.rfind("mtp_", 0) == 0;
      const bool output = t.name == "output.weight";
      if (!mtp_tensor && !output) continue;
      const int64_t n = nemochonk_test::NumEl(t.shape);
      if (output) {
        // One constant bf16 value across the whole matrix: every logits row
        // is constant across the vocab, so the argmax is index 0.
        const uint16_t bits = vt::F32ToBF16(0.25f);
        std::string bytes(static_cast<size_t>(n) * 2, '\0');
        for (int64_t i = 0; i < n; ++i) {
          bytes[static_cast<size_t>(i) * 2] = static_cast<char>(bits & 0xff);
          bytes[static_cast<size_t>(i) * 2 + 1] = static_cast<char>((bits >> 8) & 0xff);
        }
        t.bytes = std::move(bytes);
      } else if (t.dtype == "BF16") {
        t.bytes = std::string(static_cast<size_t>(n) * 2, '\0');
      }
      // MXFP4 zeros stay as built: a zero packed byte is a zero pair, and the
      // draft's routed experts only scale zeros.
    }
    return ts;
  };
  nemochonk_test::StTempFile st(nemochonk_test::BuildSt(rig_tensors(config)));
  std::shared_ptr<std::vector<vllm::SafetensorsFile>> shards;
  shards = std::make_shared<std::vector<vllm::SafetensorsFile>>();
  shards->push_back(vllm::SafetensorsFile::Open(st.path()));
  const vllm::HfConfig hf = vllm::NemoChonkHfConfig(config);
  std::unique_ptr<vllm::LoadedModel> model =
      vllm::ModelRegistry::Load(hf, vllm::ModelSource::FromSafetensors(*shards));
  REQUIRE(model->registration().architecture == "NemoChonkForCausalLM");
  vt::Queue cpu{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
  vllm::ModelRegistry::Prepare(*model, hf, cpu);

  // The attach is the opt-in (the qwen3_5 AttachMtp shape); the decode
  // refuses without it.
  CHECK_THROWS_WITH_AS(vllm::NemoChonkMtpDecode(*model, hf, cpu, {1, 2, 3}, 2, 1),
                       doctest::Contains("no draft head is attached"),
                       std::exception);
  REQUIRE_NOTHROW(vllm::AttachNemoChonkMtpDraft(*model, config, *shards, nullptr));

  const std::vector<int32_t> prompt{1, 2, 3, 4};
  const int new_tokens = 12;
  const vllm::NemoChonkMtpDecodeResult base =
      vllm::NemoChonkMtpDecode(*model, hf, cpu, prompt, new_tokens, /*depth=*/0);
  const vllm::NemoChonkMtpDecodeResult k1 =
      vllm::NemoChonkMtpDecode(*model, hf, cpu, prompt, new_tokens, /*depth=*/1);
  const vllm::NemoChonkMtpDecodeResult k3 =
      vllm::NemoChonkMtpDecode(*model, hf, cpu, prompt, new_tokens, /*depth=*/3);
  REQUIRE(base.tokens.size() == static_cast<size_t>(new_tokens));
  CHECK(k1.tokens == base.tokens);  // THE TOKEN GATE: depth must not move output
  CHECK(k3.tokens == base.tokens);
  MESSAGE("forwards: base=" << base.counters.target_forwards
                            << " k1=" << k1.counters.target_forwards
                            << " k3=" << k3.counters.target_forwards << "; wall: base="
                            << base.counters.verify_seconds << "s k1="
                            << (k1.counters.verify_seconds + k1.counters.propose_seconds)
                            << "s k3="
                            << (k3.counters.verify_seconds + k3.counters.propose_seconds)
                            << "s");

  // The baseline is one registered forward per token; at depth 3 with the rig
  // accepting every depth, the loop emits 4 tokens per verify forward - the
  // throughput axis, recorded and bounded from below by the forward count.
  CHECK(base.counters.target_forwards == new_tokens);
  CHECK(k3.counters.target_forwards < base.counters.target_forwards);
  CHECK(k3.emitted == new_tokens);
  // The rig accepts every depth, so the per-depth accept counters fire at
  // every depth.
  REQUIRE(k3.counters.drafts_proposed_by_depth.size() == 3);
  REQUIRE(k3.counters.drafts_accepted_by_depth.size() == 3);
  CHECK(k3.counters.drafts_accepted_by_depth[0] > 0);
  CHECK(k3.counters.drafts_accepted_by_depth[1] > 0);
  CHECK(k3.counters.drafts_accepted_by_depth[2] > 0);
  CHECK(k3.counters.drafts_proposed_by_depth[2] >=
        k3.counters.drafts_accepted_by_depth[2]);
  // k=1 proposes but never runs a decode forward past the prefill.
  CHECK(k1.counters.drafts_proposed_by_depth.size() == 1);
}
