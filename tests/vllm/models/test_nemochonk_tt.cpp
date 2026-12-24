// vllm.cpp ORIGINAL - NemoChonk (Mistral 5 Nano) W4: the production-reachability
// gate for the Tenstorrent forward arm.
//
// Owning row NEW-CANDIDATE-PORTS, issue ISSUE-LOCAL-01MAK08TZ29YB9WWFA6PJFCCQP.
// Spec: .agents/specs/nemochonk-nano-tt-w4-forward.md.
//
// WHAT THIS GATES. W1-W3 landed the TT pieces behind
// tests/vt/test_tenstorrent_backend.cpp; this wave is the entry. The gate drives
// a tiny SYNTHETIC NemoChonk checkpoint through ModelRegistry::Load,
// ModelRegistry::Prepare and ModelRegistry::Forward on a TENSTORRENT queue and
// greedy-decodes it against the SAME path on a CPU queue - the registered
// factory on both arms, not a hand-constructed op test. The oracle is the tree's
// CPU forward (nemochonk_forward.cpp:534), which is a stronger statement than
// any copied unit test (upstream defines no TT NemoChonk and no unit test that
// reaches the fork's own forward math - the W2 finding).
//
// THE SYNTHETIC CHECKPOINT. Written as a real safetensors file and read through
// the production loader (LoadNemoChonkSafetensors), so the registry path - parse,
// load, prepare, forward - is the thing under test. The tiny dims deviate from
// test_nemochonk_forward.cpp's TinyConfig where a TT op refuses smaller shapes
// by name, and each deviation is named at the field:
//   * gdp.qk_head_dim / v_head_dim 32 (kGdpDeltaRule refuses non-32-multiple
//     head dims; the W2 unit gate runs the same tile multiples).
//   * moe.num_experts 16 / num_experts_per_tok 2 (the kSigmoidBiasTopK device
//     selection selects a round_up(k, 16) bucket, so E >= 16; top-2 makes the
//     renormalize-x-routed_scale post-processing non-trivial).
//   * moe.expert_hidden_dim 64 / expert_latent_dim 32 (the MXFP4 loader path
//     needs in_dim % 32 == 0; the published checkpoint's expert dims are
//     multiples of 32, so this is the pinned shape class, not a new one).
// Everything else mirrors TinyConfig, and the mirrored constants are checked
// against the pinned fixture (tests/fixtures/nemochonk/params.json) so fixture
// drift fails this gate.
//
// A case SKIPS (not fails) when the box has no Tenstorrent card - the same
// contract as test_tenstorrent_backend.cpp and the test_qwen4_exp_tt_w* gates.
#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include <unistd.h>

#include <nlohmann/json.hpp>

#include "vllm/model_executor/model_loader/safetensors_reader.h"
#include "vllm/model_executor/models/model_registry.h"
#include "vllm/model_executor/models/nemochonk.h"
#include "vllm/model_executor/models/nemochonk_forward.h"
#include "vllm/model_executor/models/nemochonk_tt_forward.h"  // the TT arm (case 3)
#include "vllm/model_executor/models/nemochonk_weights.h"
#include "vllm/model_executor/models/qwen3_5.h"  // ForwardLogits (the step carrier)
#include "vllm/transformers_utils/hf_config.h"
#include "vt/backend.h"
#include "vt/device.h"
#include "vt/dtype.h"  // F32ToBF16 (the BF16 byte emitters)

namespace nemochonk_tt_w4 {

using vt::Device;
using vt::DeviceType;
using vt::Queue;

constexpr DeviceType kTT = DeviceType::kTENSTORRENT;

bool TenstorrentPresent() { return vt::TryGetBackend(kTT) != nullptr; }

// ─── the pinned-fixture anchor ──────────────────────────────────────────────

#ifndef NEMOCHONK_FIXTURE_DIR
#error "test_nemochonk_tt needs NEMOCHONK_FIXTURE_DIR (the test_nemochonk shape)"
#endif

// The pinned checkpoint the row gates against (docs/USAGE.md:420). The tiny
// synthetic config mirrors a handful of its constants; this read is what ties
// those constants to the artifact instead of to this file's own transcription.
nlohmann::json PinnedParams() {
  const std::filesystem::path path =
      std::filesystem::path(NEMOCHONK_FIXTURE_DIR) / "params.json";
  std::ifstream in(path);
  REQUIRE_MESSAGE(in.good(), "the pinned NemoChonk fixture is missing: " << path);
  nlohmann::json params;
  in >> params;
  return params;
}

// ─── the tiny config (the W0 parser, the TinyConfig pattern) ────────────────

// The pattern is an argument, exactly like test_nemochonk_forward.cpp:63: a
// DSA-free pattern exercises every implemented block class, and a pattern with
// `*` reaches the refusal.
nlohmann::json TinyParams(const std::string& pattern) {
  std::string sharing;
  for (size_t i = 0; i < pattern.size(); ++i) {
    if (i != 0) sharing += ",";
    sharing += pattern[i] == '*' ? "full" : "off";
  }
  return {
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
       {{"num_experts", 16},
        {"num_experts_per_tok", 2},
        {"expert_hidden_dim", 64},
        {"num_shared_experts", 1},
        {"expert_latent_dim", 32},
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
        {"qk_head_dim", 32},
        {"v_head_dim", 32},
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
}

vllm::NemoChonkConfig TinyConfig(const std::string& pattern) {
  return vllm::ParseNemoChonkParamsJson(TinyParams(pattern));
}

// The constants the tiny config mirrors from the pinned file. A fixture edit
// that moves one of them must fail here, not silently desynchronize the two
// configs (the pinned values: clamp scale params.json:103, routed_scale and the
// router flags in the moe block, norm_eps params.json:9, the GDP decay
// activation and its null lower_bound params.json:113-114).
void CheckMirrorsPinned(const nlohmann::json& pinned) {
  CHECK(pinned["squared_relu_tanh_clamp_scale"] == 16.0);
  CHECK(pinned["norm_eps"] == 1e-5);
  CHECK(pinned["moe"]["routed_scale"] == 3.16);
  CHECK(pinned["moe"]["use_load_balancing_bias"] == true);
  CHECK(pinned["moe"]["renorm_strategy"] == "NORMALIZED_SIGMOID");
  CHECK(pinned["moe"]["router_bias_space"] == "score");
  CHECK(pinned["gdp"]["decay"]["activation"] == "softplus");
  CHECK(pinned["gdp"]["decay"]["lower_bound"] == nullptr);
  const vllm::NemoChonkConfig tiny = TinyConfig("MEM-");  // M + E, then M + -
  CHECK(tiny.squared_relu_tanh_clamp_scale ==
        pinned["squared_relu_tanh_clamp_scale"].get<double>());
  CHECK(tiny.norm_eps == pinned["norm_eps"].get<double>());
  CHECK(tiny.moe.routed_scale == pinned["moe"]["routed_scale"].get<double>());
  CHECK(tiny.moe.router_bias_space ==
        pinned["moe"]["router_bias_space"].get<std::string>());
  CHECK(tiny.gdp.decay_activation ==
        pinned["gdp"]["decay"]["activation"].get<std::string>());
  CHECK(tiny.gdp.decay_lower_bound == std::nullopt);
}

// ─── the synthetic safetensors checkpoint ────────────────────────────────────

struct StTensorBytes {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::string bytes;
};

inline std::string U64Le(uint64_t v) {
  std::string s(8, '\0');
  for (int i = 0; i < 8; ++i) {
    s[static_cast<size_t>(i)] = static_cast<char>((v >> (8 * i)) & 0xff);
  }
  return s;
}

inline int64_t NumEl(const std::vector<int64_t>& s) {
  int64_t n = 1;
  for (int64_t d : s) n *= d;
  return n;
}

// Deterministic fill, small and signed - the Fill pattern of
// test_nemochonk_forward.cpp:44.
inline float Synth(uint32_t& r, float scale) {
  r = r * 1664525u + 1013904223u;
  const float u = static_cast<float>(r >> 8) / static_cast<float>(1u << 24);
  return (u - 0.5f) * scale;
}

inline std::string Bf16Bytes(size_t n, uint32_t seed, float scale) {
  std::string s(n * 2, '\0');
  uint32_t r = seed * 2654435761u + 1u;
  for (size_t i = 0; i < n; ++i) {
    const uint16_t bf = vt::F32ToBF16(Synth(r, scale));
    s[i * 2] = static_cast<char>(bf & 0xff);
    s[i * 2 + 1] = static_cast<char>((bf >> 8) & 0xff);
  }
  return s;
}

inline std::string F32Bytes(size_t n, uint32_t seed, float scale) {
  std::string s(n * 4, '\0');
  uint32_t r = seed * 2246822519u + 1u;
  for (size_t i = 0; i < n; ++i) {
    const float f = Synth(r, scale);
    std::memcpy(&s[i * 4], &f, 4);
  }
  return s;
}

inline StTensorBytes Bf16(const std::string& name, std::vector<int64_t> shape,
                          uint32_t seed, float scale = 0.5f) {
  return {name, "BF16", shape, Bf16Bytes(static_cast<size_t>(NumEl(shape)), seed, scale)};
}

inline StTensorBytes F32(const std::string& name, std::vector<int64_t> shape,
                         uint32_t seed, float scale = 0.5f) {
  return {name, "F32", shape, F32Bytes(static_cast<size_t>(NumEl(shape)), seed, scale)};
}

// A packed MXFP4 expert weight: E2M1 nibble pairs over the whole tensor, so
// every nibble is a legal encoding, plus the per-32-group E8M0 scale sidecar at
// exponent bias 128 (scale 2.0). The VALUES are irrelevant to this gate - both
// arms dequantize through the same production loader, so the comparison is of
// whatever the loader produces. What matters is determinism and the loader's
// shape contract (packed [out, in/2], scale [out, in/32], in_dim % 32 == 0).
inline StTensorBytes Mxfp4Packed(const std::string& name, int64_t out_dim,
                                 int64_t in_dim, uint32_t seed) {
  const int64_t packed_cols = in_dim / 2;
  std::string s(static_cast<size_t>(out_dim * packed_cols), '\0');
  uint32_t r = seed * 40503u + 7u;
  for (auto& byte : s) {
    r = r * 1664525u + 1013904223u;
    byte = static_cast<char>((r >> 16) & 0xff);
  }
  return {name, "U8", {out_dim, packed_cols}, s};
}

inline StTensorBytes Mxfp4Scale(const std::string& name, int64_t out_dim,
                                int64_t in_dim) {
  const int64_t groups = in_dim / 32;
  // 127 + 1: E8M0 exponent bias 127, so the decoded scale is 2.0.
  return {name, "U8", {out_dim, groups},
          std::string(static_cast<size_t>(out_dim * groups), static_cast<char>(128))};
}

inline std::string BuildSt(const std::vector<StTensorBytes>& ts) {
  nlohmann::json hdr = nlohmann::json::object();
  std::string data;
  for (const StTensorBytes& t : ts) {
    const size_t start = data.size();
    data += t.bytes;
    hdr[t.name] = {{"dtype", t.dtype},
                   {"shape", t.shape},
                   {"data_offsets", {start, data.size()}}};
  }
  const std::string header = hdr.dump();
  return U64Le(header.size()) + header + data;
}

class StTempFile {
 public:
  explicit StTempFile(const std::string& bytes) {
    static int counter = 0;
    path_ = (std::filesystem::temp_directory_path() /
             ("nemochonk_tt_w4_" + std::to_string(::getpid()) + "_" +
              std::to_string(counter++) + ".safetensors"))
                .string();
    std::ofstream out(path_, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  }
  ~StTempFile() { std::remove(path_.c_str()); }
  StTempFile(const StTempFile&) = delete;
  StTempFile& operator=(const StTempFile&) = delete;
  const std::string& path() const { return path_; }

 private:
  std::string path_;
};

// Every tensor the production loader maps for the pattern, at the tiny dims.
// The names mirror the published index the W0 census pinned (the loader's
// branches in nemochonk_weights.cpp are the authoritative list).
std::vector<StTensorBytes> TinyCheckpoint(const vllm::NemoChonkConfig& c) {
  const int64_t hidden = c.dim;
  const int64_t vocab = c.vocab_size;
  const int64_t streams = c.residual.num_residuals;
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

  std::vector<StTensorBytes> ts;
  uint32_t seed = 1000;
  auto next = [&seed]() { return seed += 97; };

  ts.push_back(Bf16("tok_embeddings.weight", {vocab, hidden}, next()));
  ts.push_back(Bf16("output.weight", {vocab, hidden}, next()));
  ts.push_back(Bf16("norm.weight", {hidden}, next()));
  ts.push_back(Bf16("wide_residual_readout.read_logit", {streams}, next()));

  for (int64_t b = 0; b < c.schedule.num_blocks; ++b) {
    // The sublayer index the loader names tensors by: the FIRST sublayer that
    // resolves to this block (the mixer's own index; an FFN char never opens a
    // block, so the mixer is always the block's first sublayer).
    int64_t sub = -1;
    for (size_t i = 0; i < c.schedule.block_of_sublayer.size(); ++i) {
      if (c.schedule.block_of_sublayer[i] == b) {
        sub = static_cast<int64_t>(i);
        break;
      }
    }
    REQUIRE(sub >= 0);
    const std::string L = "layers." + std::to_string(sub) + ".";
    ts.push_back(Bf16(L + "attention_norm.weight", {hidden}, next()));
    ts.push_back(Bf16(L + "attention_connection.reader.read_logit", {streams}, next()));
    ts.push_back(Bf16(L + "attention_connection.writer.write_logit", {streams}, next()));
    ts.push_back(Bf16(L + "attention_connection.writer.discount.retention_logit",
                      {streams}, next()));
    if (c.schedule.mixer_types[static_cast<size_t>(b)] == "linear_attention") {
      ts.push_back(Bf16(L + "attention.wq.weight", {q_width, hidden}, next()));
      ts.push_back(Bf16(L + "attention.wk.weight", {k_width, hidden}, next()));
      ts.push_back(Bf16(L + "attention.wv.weight", {v_width, hidden}, next()));
      ts.push_back(Bf16(L + "attention.wo.weight", {hidden, gate_width}, next()));
      ts.push_back(Bf16(L + "attention.wo_gate.weight", {gate_width, hidden}, next()));
      ts.push_back(Bf16(L + "attention.q_conv1d.weight", {q_width, kernel}, next()));
      ts.push_back(Bf16(L + "attention.k_conv1d.weight", {k_width, kernel}, next()));
      ts.push_back(Bf16(L + "attention.v_conv1d.weight", {v_width, kernel}, next()));
      ts.push_back(Bf16(L + "attention.w_decay.weight", {heads, hidden}, next()));
      ts.push_back(Bf16(L + "attention.w_beta.weight", {heads * hh, hidden}, next()));
      // f32 upstream (nemochonk_forward.h:74-75).
      ts.push_back(F32(L + "attention.decay.A_log", {heads}, next(), 0.2f));
      ts.push_back(F32(L + "attention.decay.dt_bias", {heads}, next(), 0.5f));
      ts.push_back(Bf16(L + "attention.o_norm.weight", {gate_width}, next()));
    }
    const std::string& ffn = c.schedule.ffn_types[static_cast<size_t>(b)];
    if (ffn == "none") continue;
    ts.push_back(Bf16(L + "ffn_norm.weight", {hidden}, next()));
    ts.push_back(Bf16(L + "ffn_connection.reader.read_logit", {streams}, next()));
    ts.push_back(Bf16(L + "ffn_connection.writer.write_logit", {streams}, next()));
    ts.push_back(Bf16(L + "ffn_connection.writer.discount.retention_logit", {streams},
                      next()));
    if (ffn == "dense") {
      ts.push_back(Bf16(L + "ffn.ffn.w1.weight", {c.hidden_dim, hidden}, next()));
      ts.push_back(Bf16(L + "ffn.ffn.w2.weight", {hidden, c.hidden_dim}, next()));
    } else {
      ts.push_back(Bf16(L + "shortcut_moe_reader.read_logit", {streams}, next()));
      ts.push_back(Bf16(L + "shortcut_moe_pre_norm.weight", {hidden}, next()));
      ts.push_back(Bf16(L + "gate.weight", {c.moe.num_experts, hidden}, next()));
      ts.push_back(Bf16(L + "router_biases", {c.moe.num_experts}, next()));
      ts.push_back(Bf16(L + "routed_expert_down_proj.weight", {latent, hidden}, next()));
      ts.push_back(Bf16(L + "routed_expert_norm.weight", {latent}, next()));
      ts.push_back(Bf16(L + "routed_expert_up_proj.weight", {hidden, latent}, next()));
      ts.push_back(Bf16(L + "shared_experts.w1.weight", {shared_hidden, hidden}, next()));
      ts.push_back(Bf16(L + "shared_experts.w2.weight", {hidden, shared_hidden}, next()));
      for (int64_t e = 0; e < c.moe.num_experts; ++e) {
        const std::string E = L + "experts." + std::to_string(e) + ".";
        ts.push_back(Mxfp4Packed(E + "w1.weight", expert_hidden, latent, next()));
        ts.push_back(Mxfp4Scale(E + "w1.weight_scale", expert_hidden, latent));
        ts.push_back(Mxfp4Packed(E + "w2.weight", latent, expert_hidden, next()));
        ts.push_back(Mxfp4Scale(E + "w2.weight_scale", latent, expert_hidden));
      }
    }
  }
  return ts;
}

// ─── the fixture: parse -> checkpoint -> two registry loads ─────────────────

struct Fixture {
  vllm::NemoChonkConfig config;
  vllm::HfConfig hf;
  std::unique_ptr<StTempFile> st;
  std::vector<vllm::SafetensorsFile> shards;

  explicit Fixture(const std::string& pattern)
      : config(TinyConfig(pattern)), hf(vllm::NemoChonkHfConfig(config)) {
    st = std::make_unique<StTempFile>(BuildSt(TinyCheckpoint(config)));
    shards.push_back(vllm::SafetensorsFile::Open(st->path()));
  }

  std::unique_ptr<vllm::LoadedModel> Load() const {
    return vllm::ModelRegistry::Load(hf, vllm::ModelSource::FromSafetensors(shards));
  }
};

// ─── the registry-driven step and the greedy decode ─────────────────────────

Queue CpuQ() { return Queue{Device{DeviceType::kCPU, 0}, nullptr}; }

// One step through the registered factory on `queue`. The W1 forward is the
// host/device PREFILL of one sequence with no caches: the guard at
// nemochonk_registry.cpp:91 refuses cache-driven calls on both arms, so every
// step recomputes the grown prefix from scratch on both arms identically.
vllm::ForwardLogits Step(vllm::LoadedModel& model, const vllm::HfConfig& hf,
                         Queue& queue, const std::vector<int32_t>& tokens) {
  vllm::v1::CommonAttentionMetadata attn_meta{};
  vllm::v1::GDNAttentionMetadata gdn_meta{};
  std::vector<vllm::PagedKvCache> no_kv;
  std::vector<vllm::GdnStateCache> no_gdn;
  std::vector<int32_t> positions(tokens.size());
  for (size_t i = 0; i < positions.size(); ++i) positions[i] = static_cast<int32_t>(i);
  const std::vector<int32_t> no_indices;
  const vllm::ModelForwardInput in{tokens,      positions, attn_meta, gdn_meta,
                                   no_kv,       no_gdn,    hf,        queue,
                                   no_indices};
  return vllm::ModelRegistry::Forward(model, in);
}

int32_t Argmax(const std::vector<float>& row) {
  int32_t best = 0;
  for (size_t i = 1; i < row.size(); ++i) {
    if (row[i] > row[static_cast<size_t>(best)]) best = static_cast<int32_t>(i);
  }
  return best;
}

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  float worst = 0.0f;
  if (a.size() != b.size()) return std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < a.size(); ++i) {
    worst = std::max(worst, std::fabs(a[i] - b[i]));
  }
  return worst;
}

struct DecodeTrace {
  std::vector<int32_t> tokens;               // the generated ids, one per step
  std::vector<std::vector<float>> last_rows;  // the last-row logits, one per step
  std::vector<float> gaps;                    // the top-2 argmax gap, one per step
};

// N-step greedy decode: both arms are fed the identical grown prefix each step
// (the spec's case-1 driver shape).
DecodeTrace GreedyDecode(vllm::LoadedModel& model, const vllm::HfConfig& hf,
                         Queue& queue, const std::vector<int32_t>& prompt,
                         int steps) {
  DecodeTrace trace;
  std::vector<int32_t> prefix = prompt;
  for (int s = 0; s < steps; ++s) {
    const vllm::ForwardLogits out = Step(model, hf, queue, prefix);
    REQUIRE(out.host.size() == static_cast<size_t>(prefix.size() * out.vocab));
    std::vector<float> row(out.host.end() - static_cast<long>(out.vocab),
                           out.host.end());
    const int32_t id = Argmax(row);
    float best = 0.0f, second = 0.0f;
    for (float v : row) {
      if (v > best) {
        second = best;
        best = v;
      } else if (v > second) {
        second = v;
      }
    }
    trace.tokens.push_back(id);
    trace.last_rows.push_back(std::move(row));
    trace.gaps.push_back(best - second);
    prefix.push_back(id);
  }
  return trace;
}

// Hand-built host weights for a `*` pattern (case 3): the refusal is asserted
// at the FORWARD, and a DSA block refuses whole at LOAD, so this case cannot
// go through the loader - it drives the two arms directly on the same weights,
// which is exactly the parity it asserts (the refusal text identical).
vllm::NemoChonkHostWeights DsaPatternWeights(const vllm::NemoChonkConfig& c) {
  vllm::NemoChonkHostWeights w;
  w.dtype = vllm::NemoChonkDType::kF32;
  const int64_t hidden = c.dim;
  const int64_t vocab = c.vocab_size;
  const int64_t streams = c.residual.num_residuals;
  const int64_t heads = c.gdp.n_v_heads;
  const int64_t qk = c.gdp.qk_head_dim;
  const int64_t vd = c.gdp.v_head_dim;
  const int64_t hh = c.gdp.num_householder;
  const int64_t kernel = c.gdp.conv_kernel_size;
  const int64_t q_width = c.gdp.n_qk_heads * qk;
  const int64_t k_width = c.gdp.n_qk_heads * hh * qk;
  const int64_t v_width = heads * hh * vd;
  const int64_t gate_width = heads * vd;

  uint32_t seed = 7000;
  auto fill = [&](size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = Synth(seed, 0.5f);
    ++seed;
    return v;
  };
  w.embed = fill(static_cast<size_t>(vocab * hidden));
  w.output = fill(static_cast<size_t>(vocab * hidden));
  w.final_norm = fill(static_cast<size_t>(hidden));
  w.readout.read_logit = fill(static_cast<size_t>(streams));
  w.blocks.resize(static_cast<size_t>(c.schedule.num_blocks));
  for (int64_t b = 0; b < c.schedule.num_blocks; ++b) {
    vllm::NemoChonkBlockWeights& bw = w.blocks[static_cast<size_t>(b)];
    bw.attn_norm = fill(static_cast<size_t>(hidden));
    bw.attn_conn.read_logit = fill(static_cast<size_t>(streams));
    bw.attn_conn.write_logit = fill(static_cast<size_t>(streams));
    bw.attn_conn.retention_logit = fill(static_cast<size_t>(streams));
    if (c.schedule.mixer_types[static_cast<size_t>(b)] != "linear_attention") continue;
    bw.gdp.wq = fill(static_cast<size_t>(q_width * hidden));
    bw.gdp.wk = fill(static_cast<size_t>(k_width * hidden));
    bw.gdp.wv = fill(static_cast<size_t>(v_width * hidden));
    bw.gdp.wo_gate = fill(static_cast<size_t>(gate_width * hidden));
    bw.gdp.wo = fill(static_cast<size_t>(hidden * gate_width));
    bw.gdp.q_conv = fill(static_cast<size_t>(q_width * kernel));
    bw.gdp.k_conv = fill(static_cast<size_t>(k_width * kernel));
    bw.gdp.v_conv = fill(static_cast<size_t>(v_width * kernel));
    bw.gdp.w_decay = fill(static_cast<size_t>(heads * hidden));
    bw.gdp.w_beta = fill(static_cast<size_t>(heads * hh * hidden));
    bw.gdp.a_log = fill(static_cast<size_t>(heads));
    bw.gdp.dt_bias = fill(static_cast<size_t>(heads));
    bw.gdp.o_norm = fill(static_cast<size_t>(gate_width));
  }
  w.materialized = true;
  return w;
}

// ─── the gates ───────────────────────────────────────────────────────────────

// Case 1 (the reachability gate): the registered factory serves the tiny
// synthetic checkpoint on a TENSTORRENT queue and greedy-decodes to the same
// tokens as the CPU queue. Red-first note: before the W4 dispatch landed, this
// case failed on the registry's own by-name refusal of the missing TT arm.
TEST_CASE("nemochonk tt W4: ModelRegistry::Forward on a TENSTORRENT queue greedy-decodes a tiny synthetic NemoChonk config to the same tokens as the CPU queue") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  CheckMirrorsPinned(PinnedParams());

  Fixture fx("MEM-");  // 4 sublayers, 2 blocks: M + E (MoE), then M + - (dense;
  //                      `-` is itself the dense-FFN symbol, not a separator)
  std::unique_ptr<vllm::LoadedModel> cpu_model = fx.Load();
  std::unique_ptr<vllm::LoadedModel> tt_model = fx.Load();
  REQUIRE(cpu_model != nullptr);
  REQUIRE(tt_model != nullptr);
  Queue cpu_q = CpuQ();
  vllm::ModelRegistry::Prepare(*cpu_model, fx.hf, cpu_q);
  Queue tt_q = vt::GetBackend(kTT).CreateQueue();
  vllm::ModelRegistry::Prepare(*tt_model, fx.hf, tt_q);

  const std::vector<int32_t> prompt{3, 1, 4, 1, 5};
  const int steps = 3;
  const DecodeTrace cpu = GreedyDecode(*cpu_model, fx.hf, cpu_q, prompt, steps);
  DecodeTrace tt;
  try {
    tt = GreedyDecode(*tt_model, fx.hf, tt_q, prompt, steps);
  } catch (const std::exception& e) {
    const std::string refused = e.what();
    FAIL("the TT registry forward refused: ", refused);
  }
  for (int s = 0; s < steps; ++s) {
    MESSAGE("step ", s, ": cpu token ", cpu.tokens[static_cast<size_t>(s)],
            " tt token ", tt.tokens[static_cast<size_t>(s)],
            " cpu argmax gap ", cpu.gaps[static_cast<size_t>(s)],
            " tt argmax gap ", tt.gaps[static_cast<size_t>(s)]);
    CHECK(tt.tokens[static_cast<size_t>(s)] == cpu.tokens[static_cast<size_t>(s)]);
  }
}

// Case 2: the same comparison on the logits rows - the per-step last-row band.
// Loose first (0.01, the W3 composition envelope), tightened to 0.001: the
// measured worst is 5.7e-4 across every recorded run (the tiny-shape device
// path is bit-deterministic run to run, so 1.7x is a stable margin), and the
// mutation set moves above it at EVERY step (mutation/): the relu swap
// 1.2e-2..5.8e-2 with a token flip, the conv swap 1.4e-3..5.3e-3.
TEST_CASE("nemochonk tt W4: the CPU-vs-TT per-step last-row logits stay inside the recorded bands") {
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box");
    return;
  }
  Fixture fx("MEM-");
  std::unique_ptr<vllm::LoadedModel> cpu_model = fx.Load();
  std::unique_ptr<vllm::LoadedModel> tt_model = fx.Load();
  REQUIRE(cpu_model != nullptr);
  REQUIRE(tt_model != nullptr);
  Queue cpu_q = CpuQ();
  vllm::ModelRegistry::Prepare(*cpu_model, fx.hf, cpu_q);
  Queue tt_q = vt::GetBackend(kTT).CreateQueue();
  vllm::ModelRegistry::Prepare(*tt_model, fx.hf, tt_q);

  const std::vector<int32_t> prompt{3, 1, 4, 1, 5};
  const int steps = 3;
  const DecodeTrace cpu = GreedyDecode(*cpu_model, fx.hf, cpu_q, prompt, steps);
  const DecodeTrace tt = GreedyDecode(*tt_model, fx.hf, tt_q, prompt, steps);
  REQUIRE(tt.last_rows.size() == cpu.last_rows.size());
  constexpr float kBand = 0.001f;
  for (int s = 0; s < steps; ++s) {
    const float worst = MaxAbsDiff(cpu.last_rows[static_cast<size_t>(s)],
                                   tt.last_rows[static_cast<size_t>(s)]);
    MESSAGE("step ", s, ": last-row max_abs=", worst, " band=", kBand);
    CHECK(std::isfinite(worst));
    CHECK(worst <= kBand);
  }
}

// Case 3: a `*` pattern refuses BY NAME on both arms identically. The arm
// calls the same NemoChonkRefuseDsa the CPU row calls, so the refusal text -
// DSA named, the sublayer index named - is byte-identical by construction,
// and this case pins that construction (a message edit on one arm only fails
// here).
TEST_CASE("nemochonk tt W4: a * pattern refuses BY NAME on both arms identically") {
  const vllm::NemoChonkConfig config = TinyConfig("M*");  // block 1 is DSA
  // (`-` is the dense-FFN symbol, so the DSA pattern is literally "M*").
  const vllm::NemoChonkHostWeights w = DsaPatternWeights(config);
  const std::vector<int32_t> ids{3, 1, 4};
  std::string cpu_message;
  try {
    (void)vllm::NemoChonkForward(config, w, ids);
  } catch (const std::exception& e) {
    cpu_message = e.what();
  }
  REQUIRE_MESSAGE(!cpu_message.empty(), "the CPU arm did not refuse the DSA sublayer");
  MESSAGE("cpu refusal: ", cpu_message);
  CHECK(cpu_message.find("DSA") != std::string::npos);
  CHECK(cpu_message.find("sublayer 1") != std::string::npos);
  if (!TenstorrentPresent()) {
    MESSAGE("SKIPPED: no Tenstorrent device on this box (the CPU refusal checked)");
    return;
  }
  Queue tt_q = vt::GetBackend(kTT).CreateQueue();
  std::string tt_message;
  try {
    (void)vllm::ForwardNemoChonkTT(config, w, ids, tt_q);
  } catch (const std::exception& e) {
    tt_message = e.what();
  }
  REQUIRE_MESSAGE(!tt_message.empty(), "the TT arm did not refuse the DSA sublayer");
  CHECK(tt_message == cpu_message);
}

}  // namespace nemochonk_tt_w4
