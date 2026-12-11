// vllm.cpp ORIGINAL — the `inkling2_loop` GGUF census, by-name validation and
// dequantizing weight load, row NEW-CANDIDATE-PORTS W1. The graph the weights
// feed is llama.cpp abca69200 src/models/inkling2.cpp:84-158 and
// inkling2-loop.cpp:43-63; tensor names are src/llama-arch.cpp:565-614.
#include "vllm/model_executor/models/inkling2_loop.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "vllm/model_executor/model_loader/gguf_dequant.h"
#include "vllm/model_executor/models/inkling2_loop_gguf_config.h"

namespace vllm {
namespace {

using json = nlohmann::json;

int64_t RawInt(const HfConfig& c, const char* key, int64_t def = 0) {
  const auto it = c.raw.find("gguf_unmapped");
  if (it == c.raw.end() || !it->is_object()) return def;
  const auto k = it->find(key);
  if (k == it->end()) return def;
  if (k->is_number_integer()) return k->get<int64_t>();
  if (k->is_number_float()) return static_cast<int64_t>(k->get<double>());
  return def;
}

float RawFloat(const HfConfig& c, const char* key, float def = 0.0F) {
  const auto it = c.raw.find("gguf_unmapped");
  if (it == c.raw.end() || !it->is_object()) return def;
  const auto k = it->find(key);
  if (k == it->end()) return def;
  if (k->is_number()) return static_cast<float>(k->get<double>());
  return def;
}

std::vector<int64_t> RawIntArray(const json& obj, const char* key) {
  const auto it = obj.find(key);
  if (it == obj.end() || !it->is_array()) return {};
  std::vector<int64_t> out;
  for (const json& v : *it) out.push_back(v.get<int64_t>());
  return out;
}

std::vector<bool> RawBoolArray(const HfConfig& c, const char* key) {
  const auto it = c.raw.find("gguf_unmapped");
  if (it == c.raw.end() || !it->is_object()) return {};
  const auto k = it->find(key);
  std::vector<bool> out;
  if (k != it->end() && k->is_array()) {
    for (const json& v : *k) out.push_back(v.get<bool>());
  }
  return out;
}

[[noreturn]] void Missing(const char* key) {
  throw std::runtime_error(std::string("inkling2_loop: missing GGUF metadata ") +
                           key);
}

constexpr const char* kLoopStreams[4] = {"q", "k", "v", "ffn"};

// Suffixes every physical layer carries, in llama.cpp load order.
const std::vector<std::string>& CommonLayerSuffixes() {
  static const std::vector<std::string> k = {
      "attn_q.weight",        "attn_k.weight",        "attn_v.weight",
      "attn_output.weight",   "attn_gate.weight",     "attn_q_clip.weight",
      "attn_rel.weight",      "attn_rel_bias.weight", "attn_rel_clip.weight",
      "attn_sink_proj.weight","attn_k_conv.weight",   "attn_v_conv.weight",
      "attn_post_conv.weight","ffn_post_conv.weight", "ffn_res_query.weight",
      "ffn_norm.weight",      "ffn_gate_inp.weight",  "exp_probs_b.bias",
      "ffn_gate_up_exps.weight", "ffn_gate_up_exps.scale",
      "ffn_down_exps.weight", "ffn_down_exps.scale",
  };
  return k;
}

std::string LayerName(int64_t layer, const std::string& suffix) {
  return "blk." + std::to_string(layer) + "." + suffix;
}

std::set<std::string> AllowedNames(const GgufFile& gguf,
                                   const Inkling2LoopParams& p) {
  std::set<std::string> names = {
      "token_embd.weight", "token_embd_norm.weight", "output.weight",
      "output_norm.weight", "output_res_query.weight"};
  for (int64_t l = 0; l < p.layers; ++l) {
    for (const std::string& s : CommonLayerSuffixes()) {
      // The per-expert F32 scale sidecar exists only for the NVFP4 expert
      // arm; the Q5_K/Q8_0 tail layers carry self-contained blocks.
      if ((s == "ffn_gate_up_exps.scale" || s == "ffn_down_exps.scale") &&
          gguf.Get(LayerName(l, s.substr(0, s.find(".scale")) + ".weight"))
                  .ggml_type != 40)
        continue;
      names.insert(LayerName(l, s));
    }
    if (p.swa(l))
      names.insert(LayerName(l, "attn_norm.weight"));
    else {
      names.insert(LayerName(l, "attn_q_inp_norm.weight"));
      names.insert(LayerName(l, "attn_k_inp_norm.weight"));
      names.insert(LayerName(l, "attn_v_inp_norm.weight"));
      names.insert(LayerName(l, "attn_k_conv_proj.weight"));
      names.insert(LayerName(l, "attn_v_conv_proj.weight"));
    }
    if (l > 0) names.insert(LayerName(l, "attn_res_query.weight"));
    if (l >= p.core_start && l < p.core_end) {
      names.insert(LayerName(l, "loop_msg_query.weight"));
      for (const char* s : kLoopStreams) {
        names.insert(LayerName(l, std::string("loop_") + s + "_ctrl_down.weight"));
        names.insert(LayerName(l, std::string("loop_") + s + "_ctrl_gain.weight"));
        names.insert(LayerName(l, std::string("loop_") + s + "_ctrl_forget.weight"));
      }
    }
  }
  return names;
}

bool SupportedType(uint32_t t) {
  return t == 0 || t == 1 || t == 8 || t == 12 || t == 13 || t == 14 || t == 30 ||
         t == 40;
}

void FiniteOrThrow(const std::string& name, const std::vector<float>& v) {
  for (size_t i = 0; i < v.size(); ++i) {
    if (!std::isfinite(v[i])) {
      throw std::runtime_error("inkling2_loop: tensor '" + name +
                               "' dequantized to a non-finite value at " +
                               std::to_string(i));
    }
  }
}

int64_t Numel(const GgufTensorInfo& t) {
  int64_t n = 1;
  for (int64_t d : t.shape) n *= d;
  return n;
}

Inkling2LoopTensor Scalar(const GgufFile& g, const std::string& name) {
  const GgufTensorInfo& t = g.Get(name);
  const int64_t n = Numel(t);
  Inkling2LoopTensor out;
  out.shape = t.shape;
  out.ggml_type = t.ggml_type;
  out.data.resize(static_cast<size_t>(n));
  std::vector<float> v = DequantGgufRowToF32(t.ggml_type, t.data, n);
  FiniteOrThrow(name, v);
  std::memcpy(out.data.data(), v.data(), sizeof(float) * static_cast<size_t>(n));
  if (t.ggml_type == 8) {
    out.q8_raw.assign(t.data, t.data + static_cast<size_t>(n / 32 * 34));
  }
  if (t.ggml_type == 30) {
    out.bf16_raw.resize(static_cast<size_t>(n));
    std::memcpy(out.bf16_raw.data(), t.data, sizeof(uint16_t) * static_cast<size_t>(n));
  }
  return out;
}

// A [rows, cols] projection: dequantize all rows into row-major f32.
Inkling2LoopTensor Matrix(const GgufFile& g, const std::string& name) {
  const GgufTensorInfo& t = g.Get(name);
  const int64_t n = Numel(t);
  Inkling2LoopTensor out;
  out.shape = t.shape;
  out.ggml_type = t.ggml_type;
  out.data.resize(static_cast<size_t>(n));
  std::vector<float> v = DequantGgufRowToF32(t.ggml_type, t.data, n);
  FiniteOrThrow(name, v);
  std::memcpy(out.data.data(), v.data(), sizeof(float) * static_cast<size_t>(n));
  if (t.ggml_type == 8) {
    out.q8_raw.assign(t.data, t.data + static_cast<size_t>(n / 32 * 34));
  }
  if (t.ggml_type == 30) {
    out.bf16_raw.resize(static_cast<size_t>(n));
    std::memcpy(out.bf16_raw.data(), t.data, sizeof(uint16_t) * static_cast<size_t>(n));
  }
  return out;
}

// NVFP4 experts carry one F32 global scale per expert in a sidecar tensor.
// ggml packs [cols, rows, experts]; the dequantized result is row-major
// [experts, rows, cols], with each expert dequantized under its own scalar.
Inkling2LoopTensor Experts(const GgufFile& g, const std::string& stem,
                           const Inkling2LoopParams& p, bool gate_up) {
  const GgufTensorInfo& t = g.Get(stem + ".weight");
  const bool nvfp4 = t.ggml_type == 40;
  const GgufTensorInfo* sc = nvfp4 ? &g.Get(stem + ".scale") : nullptr;
  const int64_t rows = gate_up ? 2 * p.expert_ff : p.hidden;
  const int64_t cols = gate_up ? p.hidden : p.expert_ff;
  if (t.shape.size() != 3 || t.shape[0] != p.experts || t.shape[1] != rows ||
      t.shape[2] != cols) {
    throw std::runtime_error("inkling2_loop: tensor '" + stem +
                             ".weight' shape disagrees with the config");
  }
  if (nvfp4 && (sc->shape.size() != 1 || sc->shape[0] != p.experts)) {
    throw std::runtime_error("inkling2_loop: tensor '" + stem +
                             ".scale' must hold one scalar per expert");
  }
  const float* scales =
      nvfp4 ? reinterpret_cast<const float*>(sc->data) : nullptr;
  Inkling2LoopTensor out;
  out.shape = {p.experts, rows, cols};
  out.ggml_type = t.ggml_type;
  out.data.resize(static_cast<size_t>(p.experts * rows * cols));
  if (t.ggml_type == 40) {
    out.nvfp4_raw.assign(t.data, t.data + t.nbytes);
    out.nvfp4_scale.assign(scales, scales + p.experts);
    const int64_t block_bytes = GgmlTraits(40).block_bytes;
    const int64_t block_elems = GgmlTraits(40).block_elems;
    const int64_t row_bytes = (cols / block_elems) * block_bytes;
    for (int64_t e = 0; e < p.experts; ++e) {
      std::vector<float> v = DequantGgufRowToF32(
          40, t.data + e * rows * row_bytes, rows * cols, scales[e]);
      FiniteOrThrow(stem + ".weight[expert " + std::to_string(e) + "]", v);
      std::memcpy(out.data.data() + e * rows * cols, v.data(),
                  sizeof(float) * static_cast<size_t>(rows * cols));
    }
  } else {
    if (t.ggml_type == 13) out.q5k_raw.assign(t.data, t.data + t.nbytes);
    if (t.ggml_type == 8) out.q8_raw.assign(t.data, t.data + t.nbytes);
    std::vector<float> v =
        DequantGgufRowToF32(t.ggml_type, t.data, p.experts * rows * cols);
    std::memcpy(out.data.data(), v.data(),
                sizeof(float) * v.size());
  }
  return out;
}

}  // namespace

Inkling2LoopParams ParseInkling2LoopParams(const HfConfig& c) {
  const std::string p = "inkling2_loop.";
  Inkling2LoopParams q;
  q.hidden = c.hidden_size;
  q.layers = c.num_hidden_layers;
  q.vocab_padded = c.vocab_size;
  const int64_t unpadded = RawInt(c, (p + "vocab_size_unpadded").c_str());
  if (unpadded <= 0 || unpadded > q.vocab_padded) Missing("vocab_size_unpadded");
  q.vocab = unpadded;
  q.heads = RawIntArray(c.raw, "inkling2_loop_attention_head_count");
  q.kv_heads = RawIntArray(c.raw, "inkling2_loop_attention_head_count_kv");
  if (static_cast<int64_t>(q.heads.size()) != q.layers ||
      static_cast<int64_t>(q.kv_heads.size()) != q.layers)
    Missing("attention.head_count / head_count_kv arrays");
  q.head_dim = c.head_dim;
  q.n_swa = c.sliding_window.value_or(0);
  q.is_swa = RawBoolArray(c, (p + "attention.sliding_window_pattern").c_str());
  if (static_cast<int64_t>(q.is_swa.size()) != q.layers)
    Missing("attention.sliding_window_pattern");
  const auto need = [&](const char* key) {
    const int64_t v = RawInt(c, key);
    if (v <= 0) Missing(key);
    return v;
  };
  q.block_size = need((p + "attn_res.block_size").c_str());
  q.shortconv = need((p + "shortconv.l_cache").c_str());
  q.n_rel = need((p + "attention.relative_length").c_str());
  q.n_extent = need((p + "attention.relative_extent").c_str());
  q.log_floor = need((p + "attention.log_scale_floor").c_str());
  q.log_alpha = RawFloat(c, (p + "attention.log_scale_alpha").c_str());
  q.qk_clip = RawFloat(c, (p + "attention.qk_clip").c_str());
  q.rel_clip = RawFloat(c, (p + "attention.relative_clip").c_str());
  q.eps = static_cast<float>(c.rms_norm_eps);
  q.situ_beta = RawFloat(c, (p + "activation.situ_beta").c_str());
  q.situ_linear_beta = RawFloat(c, (p + "activation.situ_linear_beta").c_str());
  q.softcap = RawFloat(c, (p + "final_logit_softcapping").c_str());
  const float scale = RawFloat(c, (p + "expert_weights_scale").c_str(), 1.0F);
  q.route_scale = scale > 0.0F ? scale : 1.0F;
  q.experts = c.num_experts;
  q.topk = c.num_experts_per_tok;
  q.expert_ff = c.moe_intermediate_size;

  const auto loop = c.raw.find("loop_config");
  if (loop == c.raw.end() || !loop->is_object()) Missing("loop_config");
  q.core_start = loop->at("core_start").get<int64_t>();
  q.core_end = loop->at("core_end").get<int64_t>();
  q.passes = loop->at("num_passes").get<int64_t>();
  q.gate_rank = loop->at("gate_rank").get<int64_t>();
  if (q.core_start <= 0 || q.core_start >= q.core_end ||
      q.core_end > q.layers || q.passes < 2 || q.gate_rank < 1 ||
      q.core_start % q.block_size || q.core_end % q.block_size) {
    throw std::runtime_error("inkling2_loop: invalid loop configuration");
  }
  q.n_slots = q.layers + (q.passes - 1) * (q.core_end - q.core_start);
  return q;
}

std::string Inkling2LoopKvName(int64_t layer) {
  return "model.layers." + std::to_string(layer) + ".inkling2_loop_attn";
}

std::string Inkling2LoopConvName(int64_t layer) {
  return "model.layers." + std::to_string(layer) + ".inkling2_loop_conv";
}

Inkling2LoopCensus CensusInkling2LoopGguf(const GgufFile& gguf) {
  Inkling2LoopCensus out;
  for (const GgufTensorInfo& t : gguf.Tensors()) {
    out.entries.push_back({t.name, -1, t.ggml_type});
    const size_t dot = t.name.find("blk.");
    if (dot == 0 && t.name.size() > 4) {
      const size_t end = t.name.find('.', 4);
      if (end != std::string::npos) {
        try {
          out.entries.back().layer = std::stoll(t.name.substr(4, end - 4));
        } catch (const std::exception&) {
          out.unmapped.push_back(t.name);
        }
      }
    }
  }
  return out;
}

void ValidateInkling2LoopGguf(const GgufFile& gguf, const HfConfig& config) {
  if (!IsInkling2LoopGguf(gguf))
    throw std::runtime_error(
        "inkling2_loop: general.architecture must be inkling2_loop");
  const Inkling2LoopParams p = ParseInkling2LoopParams(config);
  const Inkling2LoopCensus census = CensusInkling2LoopGguf(gguf);
  const std::set<std::string> allowed = AllowedNames(gguf, p);
  std::vector<std::string> bad;
  for (const Inkling2LoopCensusEntry& e : census.entries) {
    if (!SupportedType(e.ggml_type)) {
      bad.push_back(e.name + " (unsupported ggml type " +
                    std::to_string(e.ggml_type) + ")");
    }
    if (allowed.find(e.name) == allowed.end()) bad.push_back(e.name);
  }
  for (const std::string& name : census.unmapped)
    bad.push_back(name + " (unparsable layer index)");
  if (!bad.empty()) {
    std::ostringstream os;
    os << "inkling2_loop: refusing BY NAME " << bad.size()
       << " tensor(s) the CPU arm cannot serve: ";
    for (size_t i = 0; i < bad.size() && i < 8; ++i)
      os << (i ? ", " : "") << bad[i];
    if (bad.size() > 8) os << ", ...";
    throw std::runtime_error(os.str());
  }
  std::set<std::string> present;
  for (const Inkling2LoopCensusEntry& e : census.entries) present.insert(e.name);
  std::vector<std::string> missing;
  for (const std::string& name : allowed)
    if (present.find(name) == present.end()) missing.push_back(name);
  if (!missing.empty()) {
    std::ostringstream os;
    os << "inkling2_loop: missing " << missing.size()
       << " expected tensor(s): " << missing.front();
    throw std::runtime_error(os.str());
  }
}

Inkling2LoopWeights LoadInkling2LoopGgufWeights(const GgufFile& gguf,
                                                const HfConfig& config) {
  ValidateInkling2LoopGguf(gguf, config);  // census-clean before any byte is read
  const Inkling2LoopParams p = ParseInkling2LoopParams(config);
  Inkling2LoopWeights w;
  w.embed = Matrix(gguf, "token_embd.weight");
  w.head = Matrix(gguf, "output.weight");
  w.tok_norm = Scalar(gguf, "token_embd_norm.weight");
  w.output_norm = Scalar(gguf, "output_norm.weight");
  w.output_res_query = Scalar(gguf, "output_res_query.weight");
  w.layers.resize(static_cast<size_t>(p.layers));
  for (int64_t l = 0; l < p.layers; ++l) {
    Inkling2LoopLayerWeights& b = w.layers[static_cast<size_t>(l)];
    b.wq = Matrix(gguf, LayerName(l, "attn_q.weight"));
    b.wk = Matrix(gguf, LayerName(l, "attn_k.weight"));
    b.wv = Matrix(gguf, LayerName(l, "attn_v.weight"));
    b.wo = Matrix(gguf, LayerName(l, "attn_output.weight"));
    b.wqkv_gate = Matrix(gguf, LayerName(l, "attn_gate.weight"));
    b.q_clip = Matrix(gguf, LayerName(l, "attn_q_clip.weight"));
    b.rel = Matrix(gguf, LayerName(l, "attn_rel.weight"));
    b.rel_bias = Matrix(gguf, LayerName(l, "attn_rel_bias.weight"));
    b.rel_clip = Matrix(gguf, LayerName(l, "attn_rel_clip.weight"));
    b.sink_proj = Matrix(gguf, LayerName(l, "attn_sink_proj.weight"));
    b.k_conv = Matrix(gguf, LayerName(l, "attn_k_conv.weight"));
    b.v_conv = Matrix(gguf, LayerName(l, "attn_v_conv.weight"));
    b.post_conv = Matrix(gguf, LayerName(l, "attn_post_conv.weight"));
    b.ffn_post_conv = Matrix(gguf, LayerName(l, "ffn_post_conv.weight"));
    b.ffn_res_query = Scalar(gguf, LayerName(l, "ffn_res_query.weight"));
    b.ffn_norm = Scalar(gguf, LayerName(l, "ffn_norm.weight"));
    b.ffn_gate_inp = Matrix(gguf, LayerName(l, "ffn_gate_inp.weight"));
    b.exp_probs_b = Scalar(gguf, LayerName(l, "exp_probs_b.bias"));
    b.gate_up_exps = Experts(gguf, LayerName(l, "ffn_gate_up_exps"), p, true);
    b.down_exps = Experts(gguf, LayerName(l, "ffn_down_exps"), p, false);
    if (p.swa(l)) {
      b.attn_norm = Scalar(gguf, LayerName(l, "attn_norm.weight"));
    } else {
      b.q_inp_norm = Scalar(gguf, LayerName(l, "attn_q_inp_norm.weight"));
      b.k_inp_norm = Scalar(gguf, LayerName(l, "attn_k_inp_norm.weight"));
      b.v_inp_norm = Scalar(gguf, LayerName(l, "attn_v_inp_norm.weight"));
      b.k_conv_proj = Matrix(gguf, LayerName(l, "attn_k_conv_proj.weight"));
      b.v_conv_proj = Matrix(gguf, LayerName(l, "attn_v_conv_proj.weight"));
    }
    if (l > 0)
      b.attn_res_query = Matrix(gguf, LayerName(l, "attn_res_query.weight"));
    if (l >= p.core_start && l < p.core_end) {
      b.has_loop = true;
      b.msg_query = Matrix(gguf, LayerName(l, "loop_msg_query.weight"));
      for (int c = 0; c < 4; ++c) {
        const std::string stem =
            LayerName(l, std::string("loop_") + kLoopStreams[c] + "_ctrl_");
        b.ctrl_down[c] = Matrix(gguf, stem + "down.weight");
        b.ctrl_gain[c] = Matrix(gguf, stem + "gain.weight");
        b.ctrl_forget[c] = Matrix(gguf, stem + "forget.weight");
      }
    }
  }
  return w;
}

}  // namespace vllm
