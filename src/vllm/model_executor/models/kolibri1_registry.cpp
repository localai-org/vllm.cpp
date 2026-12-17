// Kolibri1 (`Kolibri1ForCausalLM`) registry TU — MODEL-TEXT-kolibri-1 W1,
// spec .agents/specs/kolibri-1-cpu.md. A NEW translation unit with ONE
// REGISTER_VLLM_MODEL line and ZERO edit to any shared array, mirroring the
// mimo_v2_registry.cpp seam.
//
// W1 owns: the config hook (config-descent validation), the KV-cache spec
// (two groups: full-attention + sliding-window, uniform head_dim 128, window
// 513), and the 32-shard FP8-block weight loader (kolibri1_weights.cpp).
// GGUF is refused BY NAME per the row's scope, and the forward pass refuses
// with a message naming the missing part — the CPU forward is a later wave
// of the same row.

#include "vllm/model_executor/models/kolibri1.h"
#include "vllm/model_executor/models/kolibri1_sparse.h"  // U3 pinned constants
#include "vllm/model_executor/models/kolibri1_dequant_cache.h"  // BumpModelGeneration
#include "vllm/model_executor/models/kolibri1_forward.h"
#include "vllm/model_executor/models/kolibri1_gguf_weights.h"  // the GGUF arm
#include "vllm/model_executor/models/kolibri1_tt_forward.h"  // the B2b-i device arm
#include "vllm/model_executor/models/kolibri1_weights.h"
#include "vllm/model_executor/models/model_registry.h"
#include "vllm/model_executor/models/qwen3_5.h"  // ForwardLogits, ModelForwardInput
#include "vllm/v1/kv_cache_dtype.h"  // ResolveKvCacheDType
#include "vllm/v1/kv_cache_interface.h"

#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vllm {

namespace {

int64_t GetInt(const nlohmann::json& j, const char* key, int64_t def = 0) {
  if (const auto it = j.find(key); it != j.end() && it->is_number_integer())
    return it->get<int64_t>();
  if (const auto it = j.find(key); it != j.end() && it->is_number_float())
    return static_cast<int64_t>(it->get<double>());
  return def;
}

double GetDouble(const nlohmann::json& j, const char* key, double def = 0.0) {
  if (const auto it = j.find(key); it != j.end() && it->is_number())
    return it->get<double>();
  return def;
}

bool GetBool(const nlohmann::json& j, const char* key, bool def = false) {
  if (const auto it = j.find(key); it != j.end() && it->is_boolean())
    return it->get<bool>();
  return def;
}

std::string GetString(const nlohmann::json& j, const char* key,
                      const char* def = "") {
  if (const auto it = j.find(key); it != j.end() && it->is_string())
    return it->get<std::string>();
  return def;
}

// Kolibri-1.1 integer arrays. Absent => empty for 1.0; a present but
// malformed array is refused rather than silently truncated.
std::vector<int64_t> GetIntArray(const nlohmann::json& j, const char* key) {
  std::vector<int64_t> out;
  const auto it = j.find(key);
  if (it == j.end()) return out;
  VT_CHECK(it->is_array(), "kolibri1: " + std::string(key) +
                               " must be an integer array");
  for (const auto& e : *it) {
    VT_CHECK(e.is_number_integer(),
             "kolibri1: " + std::string(key) + " has a non-integer element");
    out.push_back(e.get<int64_t>());
  }
  return out;
}

}  // namespace

Kolibri1Params ParseKolibri1Params(const HfConfig& config) {
  Kolibri1Params p;
  const auto& raw = config.raw;

  p.hidden_size = config.hidden_size;
  p.num_hidden_layers = config.num_hidden_layers;
  p.vocab_size = config.vocab_size;
  p.num_attention_heads = config.num_attention_heads;
  p.num_key_value_heads = config.num_key_value_heads;

  // Attention geometry
  p.head_dim = GetInt(raw, "head_dim", 0);
  p.sliding_window = GetInt(raw, "sliding_window", 0);
  p.use_sliding_window = GetBool(raw, "use_sliding_window", false);

  // Hybrid layer kinds: "sliding_attention" / "full_attention" for 1.0;
  // Kolibri-1.1 adds "indexed_attention" (the sparse NoPE layers). RNoPE:
  // RoPE lives ONLY on the sliding layers. Any other string is refused rather
  // than mapped to a guess.
  if (const auto it = raw.find("layer_types"); it != raw.end() && it->is_array()) {
    for (const auto& el : *it) {
      VT_CHECK(el.is_string(),
               "kolibri1: layer_types entries must be strings");
      const std::string kind = el.get<std::string>();
      VT_CHECK(kind == "sliding_attention" || kind == "full_attention" ||
                   kind == "indexed_attention",
               "kolibri1: layer_types entry '" + kind +
                   "' is neither sliding_attention, full_attention nor "
                   "indexed_attention");
      p.layer_types.push_back(kind);
    }
  }

  // Kolibri-1.1 shape fields. All absent for 1.0, so parsing stays byte-neutral.
  p.index_layers = GetIntArray(raw, "index_layers");
  p.kv_source_layers = GetIntArray(raw, "kv_source_layers");
  p.mlp_only_layers = GetIntArray(raw, "mlp_only_layers");
  p.mlp_only_intermediate_size = GetInt(raw, "mlp_only_intermediate_size", 0);
  const int64_t layers = p.num_hidden_layers;
  if (!p.kv_source_layers.empty()) {
    VT_CHECK(static_cast<int64_t>(p.kv_source_layers.size()) == layers,
             "kolibri1: kv_source_layers length must equal num_hidden_layers");
    for (int64_t src : p.kv_source_layers) {
      VT_CHECK(src >= 0 && src < layers,
               "kolibri1: kv_source_layers entry out of range");
    }
  }
  for (int64_t l : p.index_layers) {
    VT_CHECK(l >= 0 && l < layers, "kolibri1: index_layers entry out of range");
    VT_CHECK(l < static_cast<int64_t>(p.layer_types.size()) &&
                 p.IsIndexedLayer(l),
             "kolibri1: index_layers entry is not an indexed_attention layer");
  }
  for (int64_t l : p.mlp_only_layers) {
    VT_CHECK(l >= 0 && l < layers,
             "kolibri1: mlp_only_layers entry out of range");
  }
  if (!p.mlp_only_layers.empty()) {
    VT_CHECK(p.mlp_only_intermediate_size > 0,
             "kolibri1: mlp_only_intermediate_size must be positive when "
             "mlp_only_layers is present");
  }

  // U3: the 1.1 sparse shape is pinned by the oracle PR #32891 converter.
  // All fields are absent for 1.0, so this block is diff-inert there.
  p.indexer_top_k = GetInt(raw, "indexer_top_k", 0);
  p.indexer_block_size = GetInt(raw, "indexer_candidate_block_size", 0);
  p.indexer_num_blocks = GetInt(raw, "indexer_candidate_top_k_blocks", 0);
  p.leading_dense_block_count = GetInt(raw, "leading_dense_block_count", 0);
  p.kv_cache_qat = GetBool(raw, "kv_cache_qat", false);
  p.indexer_types = GetIntArray(raw, "indexer_types");
  if (p.indexer_top_k > 0 || !p.indexer_types.empty()) {
    VT_CHECK(p.indexer_top_k == 2048,
             "kolibri1: indexer_top_k must be 2048 (oracle PR #32891)");
    VT_CHECK(p.indexer_block_size == 16,
             "kolibri1: indexer_candidate_block_size must be 16 (oracle PR #32891)");
    VT_CHECK(p.indexer_num_blocks == 1024,
             "kolibri1: indexer_candidate_top_k_blocks must be 1024 (oracle PR #32891)");
    VT_CHECK(p.leading_dense_block_count == 2,
             "kolibri1: leading_dense_block_count must be 2 (oracle PR #32891)");
    VT_CHECK(p.kv_cache_qat,
             "kolibri1: kv_cache_qat must be true for indexed_attention (oracle PR #32891)");
    // The sink/recent pair is constexpr, so this guard is a compile-time
    // invariant: it can never depend on the parsed config. A static_assert
    // checks the same condition MSVC C4127 could not evaluate without
    // warning that a conditional expression is constant.
    static_assert(kolibri11::kSparseSink == 8 && kolibri11::kSparseRecent == 128,
                  "kolibri1: sink/recent must be 8/128 (oracle PR #32891)");
    VT_CHECK(static_cast<int64_t>(p.indexer_types.size()) == layers,
             "kolibri1: indexer_types length must equal num_hidden_layers");
    for (int64_t t : p.indexer_types)
      VT_CHECK(t == 0 || t == 1,
               "kolibri1: indexer_types entry must be 0 or 1");
  }

  // RoPE (R2): the checkpoint ships a flat rope_theta; the plugin reads the
  // same value through rope_parameters["rope_theta"] on the transformers
  // Qwen3MoeConfig base. Accept both spellings, flat first.
  p.rope_theta = GetDouble(raw, "rope_theta", 0.0);
  if (p.rope_theta == 0.0) {
    if (const auto it = raw.find("rope_parameters"); it != raw.end() &&
                                                      it->is_object()) {
      p.rope_theta = GetDouble(*it, "rope_theta", 0.0);
    }
  }

  // Rotary extent: FULL rotary over head_dim (rotary_dim == head_dim == 128;
  // there is no partial rotary in this architecture). A partial_rotary_factor
  // that narrows it is refused rather than silently applied.
  const double prf = GetDouble(raw, "partial_rotary_factor", 1.0);
  VT_CHECK(prf == 1.0,
           "kolibri1: partial_rotary_factor " + std::to_string(prf) +
               " is not supported — the architecture is full rotary over "
               "head_dim");
  p.rotary_dim = p.head_dim;

  // MoE
  p.num_experts = GetInt(raw, "num_experts", 0);
  p.num_experts_per_tok = GetInt(raw, "num_experts_per_tok", 0);
  p.moe_intermediate_size = GetInt(raw, "moe_intermediate_size", 0);
  p.shared_expert_intermediate_size =
      GetInt(raw, "shared_expert_intermediate_size", 0);
  p.norm_topk_prob = GetBool(raw, "norm_topk_prob", false);

  // Norm / activation
  p.rms_norm_eps = GetDouble(raw, "rms_norm_eps", 1e-6);
  p.hidden_act = GetString(raw, "hidden_act", "silu");
  p.head_dtype = GetString(raw, "head_dtype", "");
  p.tie_word_embeddings = GetBool(raw, "tie_word_embeddings", false);

  // ---- Validation: everything unrepresentable throws ----
  VT_CHECK(p.hidden_size > 0, "kolibri1: hidden_size must be positive");
  VT_CHECK(p.num_hidden_layers > 0,
           "kolibri1: num_hidden_layers must be positive");
  VT_CHECK(p.vocab_size > 0, "kolibri1: vocab_size must be positive");
  VT_CHECK(p.num_attention_heads > 0,
           "kolibri1: num_attention_heads must be positive");
  VT_CHECK(p.num_key_value_heads > 0,
           "kolibri1: num_key_value_heads must be positive");
  VT_CHECK(p.num_attention_heads % p.num_key_value_heads == 0,
           "kolibri1: num_attention_heads must be a multiple of "
           "num_key_value_heads (GQA)");
  VT_CHECK(p.head_dim > 0, "kolibri1: head_dim must be positive");
  VT_CHECK(!p.layer_types.empty(),
           "kolibri1: layer_types must be present — the hybrid RNoPE pattern "
           "cannot be derived");
  VT_CHECK(static_cast<int64_t>(p.layer_types.size()) == p.num_hidden_layers,
           "kolibri1: layer_types length must equal num_hidden_layers");
  if (p.use_sliding_window) {
    VT_CHECK(p.sliding_window > 0,
             "kolibri1: use_sliding_window requires a positive sliding_window");
  }
  VT_CHECK(!p.IsSlidingLayer(0) || p.sliding_window > 0,
           "kolibri1: sliding layers require a positive sliding_window");
  VT_CHECK(p.rope_theta > 0.0, "kolibri1: rope_theta must be positive");
  VT_CHECK(p.rotary_dim == p.head_dim,
           "kolibri1: rotary_dim must equal head_dim (full rotary)");
  VT_CHECK(p.num_experts > 0, "kolibri1: num_experts must be positive");
  VT_CHECK(p.num_experts_per_tok > 0 &&
               p.num_experts_per_tok <= p.num_experts,
           "kolibri1: num_experts_per_tok must be in (0, num_experts]");
  VT_CHECK(p.moe_intermediate_size > 0,
           "kolibri1: moe_intermediate_size must be positive");
  VT_CHECK(p.shared_expert_intermediate_size > 0,
           "kolibri1: shared_expert_intermediate_size must be positive");
  // The sigmoid-logit-add router (kolibri1.py:126-142) renormalizes nothing:
  // norm_topk_prob=true would need a different routing path that does not
  // exist here.
  VT_CHECK(!p.norm_topk_prob,
           "kolibri1: norm_topk_prob=true is not implemented — the "
           "sigmoid-logit-add router runs with no weight renormalisation");
  VT_CHECK(p.rms_norm_eps > 0.0, "kolibri1: rms_norm_eps must be positive");
  VT_CHECK(p.hidden_act == "silu",
           "kolibri1: hidden_act '" + p.hidden_act +
               "' is not the silu the architecture defines");
  VT_CHECK(!p.tie_word_embeddings,
           "kolibri1: tied word embeddings are not implemented — the "
           "checkpoint ships an untied lm_head");
  VT_CHECK(p.head_dtype.empty() || p.head_dtype == "float32",
           "kolibri1: head_dtype '" + p.head_dtype +
               "' is not a known value (the checkpoint carries float32)");

  return p;
}

void ParseKolibri1Config(const HfConfig& config) {
  // The resolve IS the validation: it throws on everything unrepresentable.
  (void)ParseKolibri1Params(config);
}

// ---- KV-cache spec ----
v1::KVCacheConfig MakeKolibri1KVCache(const HfConfig& config, int block_size,
                                      int num_blocks) {
  const Kolibri1Params p = ParseKolibri1Params(config);
  const vt::DType dtype = v1::ResolveKvCacheDType();

  v1::KVCacheConfig kv;
  kv.num_blocks = num_blocks;

  // Two KV-cache groups: full-attention (RNoPE — no rope, full span) and
  // sliding-window (window 513). Uniform head_dim 128 and 4 KV heads across
  // both groups.
  const bool is_11 = !p.kv_source_layers.empty() || !p.index_layers.empty() ||
                     !p.mlp_only_layers.empty();
  if (!is_11) {
    // 1.0 fast path: byte-identical group order and membership to the
    // original two-group construction.
    std::vector<std::string> full_layer_names;
    std::vector<std::string> swa_layer_names;
    for (int64_t i = 0; i < static_cast<int64_t>(p.layer_types.size()); ++i) {
      const std::string name =
          "model.layers." + std::to_string(i) + ".self_attn";
      if (p.IsSlidingLayer(i)) {
        swa_layer_names.push_back(name);
      } else {
        full_layer_names.push_back(name);
      }
    }
    if (!full_layer_names.empty()) {
      kv.kv_cache_groups.emplace_back(
          std::move(full_layer_names),
          std::make_shared<v1::FullAttentionSpec>(
              block_size, static_cast<int>(p.num_key_value_heads),
              static_cast<int>(p.head_dim), dtype));
    }
    if (!swa_layer_names.empty()) {
      kv.kv_cache_groups.emplace_back(
          std::move(swa_layer_names),
          std::make_shared<v1::SlidingWindowSpec>(
              block_size, static_cast<int>(p.num_key_value_heads),
              static_cast<int>(p.head_dim), dtype,
              static_cast<int>(p.sliding_window)));
    }
    return kv;
  }

  // 1.1: ONE GROUP PER KV SOURCE. A consumer and its source must be in the
  // same group; merging them into two broad buckets would not share any KV.
  // Indexed layers are NoPE full-span, so a mixed source group stays full.
  std::map<int64_t, std::vector<int64_t>> by_source;
  for (int64_t i = 0; i < static_cast<int64_t>(p.layer_types.size()); ++i)
    by_source[p.KvSourceLayer(i)].push_back(i);
  for (const auto& entry : by_source) {
    std::vector<std::string> names;
    bool all_sliding = true;
    for (int64_t layer : entry.second) {
      all_sliding = all_sliding && p.IsSlidingLayer(layer);
      names.push_back("model.layers." + std::to_string(layer) + ".self_attn");
    }
    if (all_sliding) {
      kv.kv_cache_groups.emplace_back(
          std::move(names), std::make_shared<v1::SlidingWindowSpec>(
                                block_size,
                                static_cast<int>(p.num_key_value_heads),
                                static_cast<int>(p.head_dim), dtype,
                                static_cast<int>(p.sliding_window)));
    } else {
      kv.kv_cache_groups.emplace_back(
          std::move(names), std::make_shared<v1::FullAttentionSpec>(
                                block_size,
                                static_cast<int>(p.num_key_value_heads),
                                static_cast<int>(p.head_dim), dtype));
    }
  }
  return kv;
}

// ---- LoadedModel subclass ----

class Kolibri1LoadedModel final : public LoadedModel {
 public:
  Kolibri1LoadedModel(const ModelRegistration& registration,
                      Kolibri1Weights weights)
      : LoadedModel(registration), weights_(std::move(weights)) {
    // Scope the process-wide dequant cache to THIS model incarnation
    // (maint-bot P1a on PR #3414, ISSUE-LOCAL-01M4CVDDHAFD7R1QCK9F493SWZ):
    // the cache key carries the model generation, so a later load that
    // reuses this model's freed weight-buffer addresses can never be served
    // this model's cached decodes.
    kolibri1_dequant_cache::BumpModelGeneration();
  }
  const Kolibri1Weights& weights() const { return weights_; }

  // The B2b-i device-resident compute context (the memoized bf16 dequants
  // of the resident fp8-block projections), built ONCE on the model's first
  // Tenstorrent use — eagerly by prepare, lazily by the forward otherwise.
  // The CPU arm never builds one.
  Kolibri1TTResidentDeviceContext& tt_context(vt::Queue& queue) {
    if (tt_ctx_ == nullptr) {
      vt::Backend& be = vt::GetBackend(queue.device.type);
      tt_ctx_ = BuildKolibri1TTResidentDeviceContext(be, queue, weights_);
    }
    return *tt_ctx_;
  }

  // The B2b-ii streaming-MoE device context (the slot pool + the reset
  // lane), built ONCE on the model's first Tenstorrent forward. The
  // streaming arm is the DEFAULT routed path; VT_KOLIBRI1_TT_B2II_STREAM=0
  // falls back to the B2b-i streaming-disabled arm (the refusal) for the
  // b2bi gate.
  Kolibri1TTStreamingDeviceContext* tt_stream_context(vt::Queue& queue) {
    // Read per call (not latched): the b2bi host census flips the env to
    // exercise BOTH arms — the streaming routed path and the
    // streaming-disabled refusal — in one process.
    const char* v = std::getenv("VT_KOLIBRI1_TT_B2II_STREAM");
    if (v != nullptr && std::string(v) == "0") return nullptr;
    if (stream_ctx_ == nullptr) {
      vt::Backend& be = vt::GetBackend(queue.device.type);
      stream_ctx_ = BuildKolibri1TTStreamingDeviceContext(
          be, queue, weights_,
          /*device_budget_bytes=*/int64_t{32} << 30,
          /*kv_reserve_bytes=*/int64_t{2} << 30);
    }
    return stream_ctx_.get();
  }

 private:
  Kolibri1Weights weights_;
  std::unique_ptr<Kolibri1TTResidentDeviceContext> tt_ctx_;
  std::unique_ptr<Kolibri1TTStreamingDeviceContext> stream_ctx_;
};

// ---- Load / Prepare / Forward ----

std::unique_ptr<LoadedModel> LoadKolibri1ForCausalLM(
    const ModelRegistration& registration, const HfConfig& config,
    const ModelSource& source) {
  if (source.kind == ModelSource::Kind::kGguf) {
    // The kolibri1 GGUF arm (.agents/specs/kolibri1-gguf-arch.md, ROUTE A in
    // commit 39dadc637): the published Hob-forge container loads into the same
    // bf16-owned Kolibri1Weights, forward unchanged.
    if (source.gguf == nullptr) {
      throw std::runtime_error(
          "Kolibri1ForCausalLM: the model source says GGUF but carries no "
          "file. See .agents/specs/kolibri1-gguf-arch.md");
    }
    return std::make_unique<Kolibri1LoadedModel>(
        registration, LoadKolibri1FromGguf(*source.gguf, config));
  }
  if (source.safetensors == nullptr) {
    throw std::runtime_error("safetensors model source is empty");
  }
  // U2 changed the 1.1 tensor MAP, not the safetensors materializer: it still
  // reads the 1.0 projection set. Refuse a 1.1 checkpoint by name rather than
  // surfacing a misleading missing-tensor error.
  const Kolibri1Params shape = ParseKolibri1Params(config);
  if (!shape.index_layers.empty() || !shape.mlp_only_layers.empty()) {
    throw std::runtime_error(
        "Kolibri1ForCausalLM: Kolibri-1.1 safetensors loading is not "
        "implemented; U2 provides config, tensor-map and KV-group plumbing "
        "only (row MODEL-TEXT-kolibri-1-1-kolibri1-1-for-causal-lm)");
  }
  return std::make_unique<Kolibri1LoadedModel>(
      registration, LoadKolibri1Weights(*source.safetensors, config));
}

void PrepareKolibri1ForCausalLM(LoadedModel& model, const HfConfig& config,
                                vt::Queue& queue) {
  // The CPU arm needs no device materialization (the forward wave's
  // residency seam uploads lazily). A Tenstorrent queue materializes the
  // B2b-i device context eagerly at prepare — the resident slice's fp8
  // projections dequanted once into device-resident bf16 buffers (spec
  // .agents/specs/kolibri-tt.md ### B2 scope — B2b addendum, slice i).
  if (queue.device.type != vt::DeviceType::kTENSTORRENT) return;
  (void)config;
  auto& m = ModelAs<Kolibri1LoadedModel>(model, "Kolibri1ForCausalLM");
  (void)m.tt_context(queue);
}

// U3 landed the indexed-attention forward. The named refusal is retired; the
// registry keeps the function as a documented no-op so no other call site can
// silently reintroduce a 1.1 refusal.
void RefuseKolibri11SparseForward(const Kolibri1Params&) {}

ForwardLogits ForwardKolibri1ForCausalLM(LoadedModel& model,
                                         const ModelForwardInput& input) {
  auto& m = ModelAs<Kolibri1LoadedModel>(model, "Kolibri1ForCausalLM");
  // U2 is parse/accounting/KV-group plumbing only; refuse the sparse path by
  // name before any device dispatch rather than running it as full attention.
  RefuseKolibri11SparseForward(m.weights().params);
  // The device dispatch: the CPU row owns the CPU arm (unchanged); the
  // Tenstorrent B2b-i dense-resident slice owns the TT arm; every other
  // device is refused by name here, before any model code runs.
  switch (input.queue.device.type) {
    case vt::DeviceType::kCPU:
      // W2: the CPU hybrid forward (RNoPE, qk-norm, sandwich norms,
      // sigmoid-logit-add MoE) lives in kolibri1_forward.cpp.
      // THE SPEC-VERIFY CLASS PIN (ISSUE-LOCAL-01M5H6AE8666C5SPQ3GGCMTB1M):
      // `uniform_query_len > 1` is a uniform speculative VERIFY step (see the
      // field's contract above); the forward pins its rows to the decode
      // compute class so greedy spec decode stays exactness-preserving.
      return ForwardKolibri1Forward(input.token_ids, input.positions,
                                    input.attn_meta, input.attn_kv, m.weights(),
                                    input.multi_kv, input.queue,
                                    input.logits_indices,
                                    input.uniform_query_len > 1);
    case vt::DeviceType::kTENSTORRENT:
      // B2b-i/ii: the dense-resident device forward with the streaming
      // MoE routed path (B2b-ii; spec addendum, slice ii). A null
      // streaming context is the streaming-DISABLED arm (the named
      // B2b-i refusal).
      return ForwardKolibri1TTResidentForward(
          input.token_ids, input.positions, input.attn_meta, input.attn_kv,
          m.weights(), input.multi_kv, input.queue, input.logits_indices,
          m.tt_context(input.queue), m.tt_stream_context(input.queue));
    default:
      throw std::runtime_error(
          std::string("Kolibri1ForCausalLM: the ") +
          vt::DeviceTypeName(input.queue.device.type) +
          " forward arm is not implemented. The landed arms are the CPU row "
          "(MODEL-TEXT-kolibri-1, spec .agents/specs/kolibri-1-cpu.md) and "
          "the Tenstorrent B2b-i dense-resident slice "
          "(MODEL-TEXT-kolibri-1-tenstorrent, spec .agents/specs/kolibri-tt.md "
          "### B2 scope — B2b addendum, slice i); the " +
          vt::DeviceTypeName(input.queue.device.type) +
          " arm is a separate owed row.");
  }
}

// ---- ModelInfo / ModelFactory ----
inline constexpr ModelInfo kKolibri1Info{
    .is_text_generation_model = true,
    .is_hybrid = true,
    .supports_multimodal = false,
};

inline constexpr ModelFactory kKolibri1Factory{
    .parse_config = &ParseKolibri1Config,
    .load_weights = &LoadKolibri1ForCausalLM,
    .prepare = &PrepareKolibri1ForCausalLM,
    .forward = &ForwardKolibri1ForCausalLM,
    .make_kv_cache = &MakeKolibri1KVCache,
    .is_dense_model = false,
    .consumes_multi_kv = true,
};

REGISTER_VLLM_MODEL(kolibri1, "Kolibri1ForCausalLM", kKolibri1Factory,
                    kKolibri1Info)

// The checked accessor over the registry's loaded model (the B2b device
// waves read the weights back out of the LoadedModel they are handed).
const Kolibri1Weights& Kolibri1LoadedModelWeights(LoadedModel& model) {
  return ModelAs<Kolibri1LoadedModel>(model, "Kolibri1ForCausalLM").weights();
}

// The checked accessor over the registry's loaded model's B2b-i device
// context (built by prepare on a Tenstorrent queue, lazily otherwise).
Kolibri1TTResidentDeviceContext& Kolibri1LoadedModelTTContext(
    LoadedModel& model, vt::Queue& queue) {
  return ModelAs<Kolibri1LoadedModel>(model, "Kolibri1ForCausalLM")
      .tt_context(queue);
}

// The checked accessor over the loaded model's B2b-ii streaming context
// (the gate/evidence counters the device leg reads). Null when the
// streaming arm is disabled by env.
Kolibri1TTStreamingDeviceContext* Kolibri1LoadedModelTTStreamContext(
    LoadedModel& model, vt::Queue& queue) {
  return ModelAs<Kolibri1LoadedModel>(model, "Kolibri1ForCausalLM")
      .tt_stream_context(queue);
}

}  // namespace vllm
