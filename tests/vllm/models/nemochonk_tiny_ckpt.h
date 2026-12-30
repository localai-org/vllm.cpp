// NemoChonk (Mistral 5 Nano) tiny synthetic checkpoint support, shared by the
// model gates that drive the production loader over one (test_nemochonk_tt W4,
// test_nemochonk W5). The config mirrors a handful of the pinned fixture's
// constants and the checkpoint carries every tensor the production reader maps
// for the pattern, at tiny dims. Header-only; nothing here links.
//
// Row NEW-CANDIDATE-PORTS. Extracted verbatim from test_nemochonk_tt.cpp by
// the W5 real-checkpoint lift (issue ISSUE-LOCAL-01MAMMCQYSKN9T6MZR1QKP1B09),
// whose FromModelDir gate builds a directory from the same builder.
#pragma once

#include <doctest/doctest.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <unistd.h>

#include <nlohmann/json.hpp>

#include "vllm/model_executor/models/nemochonk.h"
#include "vt/dtype.h"  // F32ToBF16 (the BF16 byte emitters)

#ifndef NEMOCHONK_FIXTURE_DIR
#error "nemochonk_tiny_ckpt.h needs NEMOCHONK_FIXTURE_DIR (the test_nemochonk shape)"
#endif

namespace nemochonk_test {

// The pinned checkpoint the row gates against (docs/USAGE.md:420). The tiny
// synthetic config mirrors a handful of its constants; this read is what ties
// those constants to the artifact instead of to a file's own transcription.
inline nlohmann::json PinnedParams() {
  const std::filesystem::path path =
      std::filesystem::path(NEMOCHONK_FIXTURE_DIR) / "params.json";
  std::ifstream in(path);
  REQUIRE_MESSAGE(in.good(), "the pinned NemoChonk fixture is missing: " << path);
  nlohmann::json params;
  in >> params;
  return params;
}

// ─── the tiny config (the W0 parser, the TinyConfig pattern) ────────────────

// The pattern is an argument: a DSA-free pattern exercises every implemented
// block class, and a pattern with `*` reaches the DSA skip and the forward's
// refusal.
inline nlohmann::json TinyParams(const std::string& pattern) {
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
        {"norm_strategy", "megatron"},
        {"dspark", nullptr},
        {"is_moe", true},
        {"shortcut_moe", true},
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

inline vllm::NemoChonkConfig TinyConfig(const std::string& pattern) {
  return vllm::ParseNemoChonkParamsJson(TinyParams(pattern));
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
// exponent bias 128 (scale 2.0). The VALUES are irrelevant to these gates -
// both arms dequantize through the same production loader, so the comparison is
// of whatever the loader produces. What matters is determinism and the loader's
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
             ("nemochonk_tiny_ckpt_" + std::to_string(::getpid()) + "_" +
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
inline std::vector<StTensorBytes> TinyCheckpoint(const vllm::NemoChonkConfig& c) {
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
    } else {
      // The W7 wave: the DSA block's 16 attention tensors (the W7 census), so
      // the synthetic `*` checkpoint loads through the production reader and
      // decodes through the CPU arm. Shapes from the tiny config: indexer
      // dsa.n_heads x dsa.head_dim; MQA n_heads x head_dim with ONE shared KV
      // head. No qscale sidecars here - the reader's LinearToF32 takes a null
      // scale, exactly like the builder's GDP weights above.
      const int64_t ih = c.dsa.n_heads;
      const int64_t id = c.dsa.head_dim;
      const int64_t mqa_q = c.n_heads * c.head_dim;
      ts.push_back(Bf16(L + "attention.indexer.q_input_norm.weight", {hidden}, next()));
      ts.push_back(Bf16(L + "attention.indexer.q_input_norm.bias", {hidden}, next()));
      ts.push_back(Bf16(L + "attention.indexer.k_norm.weight", {id}, next()));
      ts.push_back(Bf16(L + "attention.indexer.k_norm.bias", {id}, next()));
      ts.push_back(Bf16(L + "attention.indexer.wq_b.weight", {ih * id, hidden}, next()));
      ts.push_back(Bf16(L + "attention.indexer.wk.weight", {id, hidden}, next()));
      ts.push_back(Bf16(L + "attention.indexer.weights_proj.weight", {ih, hidden}, next()));
      ts.push_back(Bf16(L + "attention.wq.weight", {mqa_q, hidden}, next()));
      ts.push_back(Bf16(L + "attention.wk.weight", {c.head_dim, hidden}, next()));
      ts.push_back(Bf16(L + "attention.wv.weight", {c.head_dim, hidden}, next()));
      ts.push_back(Bf16(L + "attention.wo.weight", {hidden, mqa_q}, next()));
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

  // The W8 MTP inventory (the draft head's census classes at the tiny dims;
  // the same names the pinned checkpoint carries, minus the qscale sidecars
  // the tiny builder never emits). The draft's OWN indexer carries the
  // mtp.dsa dims; the MQA consumer shares the trunk's head geometry.
  {
    const int64_t ih = c.mtp.dsa.n_heads;
    const int64_t id = c.mtp.dsa.head_dim;
    const int64_t mqa_q = c.n_heads * c.head_dim;
    const std::string L = "mtp_layers.0.";
    ts.push_back(Bf16("mtp_linear.weight", {hidden, 2 * hidden}, next()));
    ts.push_back(Bf16("mtp_norm.weight", {hidden}, next()));
    ts.push_back(Bf16("mtp_norm_e.weight", {hidden}, next()));
    ts.push_back(Bf16("mtp_norm_h.weight", {hidden}, next()));
    ts.push_back(Bf16(L + "attention_norm.weight", {hidden}, next()));
    ts.push_back(Bf16(L + "ffn_norm.weight", {hidden}, next()));
    ts.push_back(Bf16(L + "shortcut_moe_pre_norm.weight", {hidden}, next()));
    ts.push_back(Bf16(L + "attention.wq.weight", {mqa_q, hidden}, next()));
    ts.push_back(Bf16(L + "attention.wk.weight", {c.head_dim, hidden}, next()));
    ts.push_back(Bf16(L + "attention.wv.weight", {c.head_dim, hidden}, next()));
    ts.push_back(Bf16(L + "attention.wo.weight", {hidden, mqa_q}, next()));
    ts.push_back(Bf16(L + "attention.indexer.q_input_norm.weight", {hidden}, next()));
    ts.push_back(Bf16(L + "attention.indexer.q_input_norm.bias", {hidden}, next()));
    ts.push_back(Bf16(L + "attention.indexer.k_norm.weight", {id}, next()));
    ts.push_back(Bf16(L + "attention.indexer.k_norm.bias", {id}, next()));
    ts.push_back(Bf16(L + "attention.indexer.wq_b.weight", {ih * id, hidden}, next()));
    ts.push_back(Bf16(L + "attention.indexer.wk.weight", {id, hidden}, next()));
    ts.push_back(Bf16(L + "attention.indexer.weights_proj.weight", {ih, hidden}, next()));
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
  return ts;
}

}  // namespace nemochonk_test
