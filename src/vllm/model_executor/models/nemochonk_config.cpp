// vllm.cpp ORIGINAL - the NemoChonk (Mistral 5 Nano) params.json parser and
// HfConfig mapping. Mirrors Mistral's vLLM fork
// vllm/transformers_utils/configs/mistral.py::_remap_mistral_large5_args and
// vllm/models/mistral/common/layer_pattern.py::parse_hybrid_layer_pattern, and
// refuses every top-level key the pinned params.json does not carry.
#include "vllm/model_executor/models/nemochonk.h"

#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vllm {
namespace {

using nlohmann::json;

[[noreturn]] void Bad(const std::string& message) {
  throw std::runtime_error("NemoChonk params.json: " + message);
}

const json& Req(const json& object, const char* key, const char* where) {
  const auto it = object.find(key);
  if (it == object.end()) {
    Bad(std::string(where) + " carries no field '" + key + "'");
  }
  return *it;
}

int64_t ReqInt(const json& object, const char* key, const char* where) {
  const json& value = Req(object, key, where);
  if (!value.is_number_integer()) {
    Bad(std::string(where) + "." + key + " is not an integer");
  }
  return value.get<int64_t>();
}

double ReqDouble(const json& object, const char* key, const char* where) {
  const json& value = Req(object, key, where);
  if (!value.is_number()) {
    Bad(std::string(where) + "." + key + " is not a number");
  }
  return value.get<double>();
}

bool ReqBool(const json& object, const char* key, const char* where) {
  const json& value = Req(object, key, where);
  if (!value.is_boolean()) {
    Bad(std::string(where) + "." + key + " is not a boolean");
  }
  return value.get<bool>();
}

std::string ReqString(const json& object, const char* key, const char* where) {
  const json& value = Req(object, key, where);
  if (!value.is_string()) {
    Bad(std::string(where) + "." + key + " is not a string");
  }
  return value.get<std::string>();
}

const json& ReqObject(const json& object, const char* key, const char* where) {
  const json& value = Req(object, key, where);
  if (!value.is_object()) {
    Bad(std::string(where) + "." + key + " is not an object");
  }
  return value;
}

// The top-level key set of the PINNED params.json. A new checkpoint field is
// refused by name rather than silently ignored, which is the strict reading the
// row asked for; adding one here is a deliberate port decision.
const std::set<std::string>& KnownTopLevelKeys() {
  static const std::set<std::string> kKeys = {
      "converted",
      "dim",
      "dsa",
      "ffn_type",
      "gdp",
      "head_dim",
      "hidden_dim",
      "hybrid_layer_pattern",
      "kv_lora_rank",
      "kv_sharing",
      "layer_naming_convention",
      "lerope",
      "llama_4_scaling",
      "max_position_embeddings",
      "moe",
      "mtp",
      "n_heads",
      "n_kv_heads",
      "n_layers",
      "nope",
      "norm_eps",
      "q_lora_rank",
      "qk_nope_head_dim",
      "qk_rope_head_dim",
      "quantization",
      "ragged_attention",
      "residual",
      "rope_theta",
      "softmax_tanh_gating",
      "squared_relu_tanh_clamp_scale",
      "ssmax_scaling",
      "tied_embeddings",
      "unemb_logits_in_fp32",
      "v_head_dim",
      "vision_encoder",
      "vocab_size",
      "yarn",
  };
  return kKeys;
}

NemoChonkDsaConfig ParseDsa(const json& object, const char* where) {
  const json& dsa = ReqObject(object, "dsa", where);
  NemoChonkDsaConfig c;
  c.topk = ReqInt(dsa, "topk", "dsa");
  c.n_heads = ReqInt(dsa, "n_heads", "dsa");
  c.head_dim = ReqInt(dsa, "head_dim", "dsa");
  // Both are REQUIRED: the pinned params.json carries them in the trunk and the
  // MTP group, and the spec declares no optional default for them. A missing
  // field is refused by name rather than silently defaulted to 0.
  c.rope_head_dim = ReqInt(dsa, "rope_head_dim", "dsa");
  c.norm_eps = ReqDouble(dsa, "norm_eps", "dsa");
  c.match_nope = ReqBool(dsa, "match_nope", "dsa");
  c.fp8_indexer = ReqBool(dsa, "fp8_indexer", "dsa");
  c.fp8_kv_cache = ReqBool(dsa, "fp8_kv_cache", "dsa");
  // The amax/scale floors are OPTIONAL (the pinned params.json dsa block
  // carries none; the fork defaults apply — mistral.py:916-921,:929-930).
  const auto q_floor = dsa.find("fp8_indexer_q_amax_floor");
  if (q_floor != dsa.end() && !q_floor->is_null()) {
    if (!q_floor->is_number()) Bad("dsa.fp8_indexer_q_amax_floor is not a number");
    c.fp8_indexer_q_amax_floor = q_floor->get<double>();
  }
  const auto k_floor = dsa.find("fp8_indexer_k_amax_floor");
  if (k_floor != dsa.end() && !k_floor->is_null()) {
    if (!k_floor->is_number()) Bad("dsa.fp8_indexer_k_amax_floor is not a number");
    c.fp8_indexer_k_amax_floor = k_floor->get<double>();
  }
  const auto kv_floor = dsa.find("fp8_kv_cache_scale_floor");
  if (kv_floor != dsa.end() && !kv_floor->is_null()) {
    if (!kv_floor->is_number()) Bad("dsa.fp8_kv_cache_scale_floor is not a number");
    c.fp8_kv_cache_scale_floor = kv_floor->get<double>();
  }
  const auto sharing = dsa.find("sharing");
  if (sharing != dsa.end() && !sharing->is_null()) {
    if (!sharing->is_string()) Bad("dsa.sharing is not a string");
    const std::string& text = sharing->get<std::string>();
    std::string entry;
    for (const char ch : text) {
      if (ch == ',') {
        c.sharing.push_back(entry);
        entry.clear();
      } else {
        entry.push_back(ch);
      }
    }
    c.sharing.push_back(entry);
  }
  return c;
}

NemoChonkSchedule ParseSchedule(const std::string& pattern) {
  NemoChonkSchedule s;
  s.pattern = pattern;
  for (size_t i = 0; i < pattern.size(); ++i) {
    const char symbol = pattern[i];
    if (symbol == 'M' || symbol == '*') {
      s.block_of_sublayer.push_back(s.num_blocks++);
      s.mixer_types.push_back(symbol == 'M' ? "linear_attention" : "full_attention");
      s.ffn_types.push_back("none");
      ++(symbol == 'M' ? s.gdp_sublayers : s.dsa_sublayers);
    } else if (symbol == '-' || symbol == 'E') {
      if (s.ffn_types.empty()) {
        Bad(std::string("hybrid_layer_pattern has an FFN symbol at position ") +
            std::to_string(i) + " with no preceding mixer");
      }
      if (s.ffn_types.back() != "none") {
        Bad(std::string("hybrid_layer_pattern has two FFN symbols after the "
                        "mixer of block ") +
            std::to_string(s.num_blocks - 1));
      }
      s.ffn_types.back() = symbol == '-' ? "dense" : "moe";
      s.block_of_sublayer.push_back(s.num_blocks - 1);
      ++(symbol == '-' ? s.dense_ffn_sublayers : s.moe_sublayers);
    } else {
      Bad(std::string("hybrid_layer_pattern has an unexpected symbol at "
                      "position ") +
          std::to_string(i) + " (blocks are a mixer M/* and at most one "
          "feed-forward -/E)");
    }
  }
  return s;
}

}  // namespace

NemoChonkConfig ParseNemoChonkParamsJson(const nlohmann::json& params) {
  if (!params.is_object()) Bad("the document is not an object");
  for (const auto& item : params.items()) {
    if (KnownTopLevelKeys().count(item.key()) == 0) {
      Bad("unknown top-level key '" + item.key() +
          "' (strict: the pinned params.json does not carry it)");
    }
  }

  NemoChonkConfig c;
  c.raw = params;
  c.dim = ReqInt(params, "dim", "params");
  c.n_layers = ReqInt(params, "n_layers", "params");
  c.head_dim = ReqInt(params, "head_dim", "params");
  c.hidden_dim = ReqInt(params, "hidden_dim", "params");
  c.n_heads = ReqInt(params, "n_heads", "params");
  c.n_kv_heads = ReqInt(params, "n_kv_heads", "params");
  c.vocab_size = ReqInt(params, "vocab_size", "params");
  c.max_position_embeddings = ReqInt(params, "max_position_embeddings", "params");
  c.rope_theta = ReqDouble(params, "rope_theta", "params");
  c.norm_eps = ReqDouble(params, "norm_eps", "params");
  c.tied_embeddings = ReqBool(params, "tied_embeddings", "params");
  c.nope = ReqString(params, "nope", "params");
  c.ffn_type = ReqString(params, "ffn_type", "params");
  c.layer_naming_convention =
      ReqString(params, "layer_naming_convention", "params");
  c.squared_relu_tanh_clamp_scale =
      ReqDouble(params, "squared_relu_tanh_clamp_scale", "params");

  c.dsa = ParseDsa(params, "params");

  {
    const json& moe = ReqObject(params, "moe", "params");
    c.moe.num_experts = ReqInt(moe, "num_experts", "moe");
    c.moe.num_experts_per_tok = ReqInt(moe, "num_experts_per_tok", "moe");
    c.moe.expert_hidden_dim = ReqInt(moe, "expert_hidden_dim", "moe");
    c.moe.num_shared_experts = ReqInt(moe, "num_shared_experts", "moe");
    c.moe.expert_latent_dim = ReqInt(moe, "expert_latent_dim", "moe");
    c.moe.routed_scale = ReqDouble(moe, "routed_scale", "moe");
    c.moe.expert_latent_rms_norm = ReqBool(moe, "expert_latent_rms_norm", "moe");
    c.moe.shortcut_moe_pos1 = ReqBool(moe, "shortcut_moe_pos1", "moe");
    // Optional, default true: the fork reads the flag with
    // `moe.get("use_load_balancing_bias", True)` (configs/mistral.py:587) and
    // defaults the router parameter the same way (nvidia/moe.py:316). An absent
    // key leaves the struct default.
    const auto load_balancing_bias = moe.find("use_load_balancing_bias");
    if (load_balancing_bias != moe.end()) {
      if (!load_balancing_bias->is_boolean()) {
        Bad("moe.use_load_balancing_bias is not a boolean");
      }
      c.moe.use_load_balancing_bias = load_balancing_bias->get<bool>();
    }
    c.moe.experts_fake_quant = ReqString(moe, "experts_fake_quant", "moe");
    c.moe.renorm_strategy = ReqString(moe, "renorm_strategy", "moe");
    c.moe.router_bias_space = ReqString(moe, "router_bias_space", "moe");
  }

  {
    const json& gdp = ReqObject(params, "gdp", "params");
    c.gdp.n_qk_heads = ReqInt(gdp, "n_qk_heads", "gdp");
    c.gdp.n_v_heads = ReqInt(gdp, "n_v_heads", "gdp");
    c.gdp.qk_head_dim = ReqInt(gdp, "qk_head_dim", "gdp");
    c.gdp.v_head_dim = ReqInt(gdp, "v_head_dim", "gdp");
    c.gdp.conv_kernel_size = ReqInt(gdp, "conv_kernel_size", "gdp");
    c.gdp.num_householder = ReqInt(gdp, "num_householder", "gdp");
    c.gdp.output_gate = ReqString(gdp, "output_gate", "gdp");
    const json& decay = ReqObject(gdp, "decay", "gdp");
    c.gdp.decay_activation = ReqString(decay, "activation", "gdp.decay");
    // Required, but nullable: the pinned params.json carries null, and the fork
    // reads it into `linear_decay_lower_bound` either way (mistral.py:572).
    const json& lower_bound = Req(decay, "lower_bound", "gdp.decay");
    if (!lower_bound.is_null()) {
      if (!lower_bound.is_number()) {
        Bad("gdp.decay.lower_bound is not a number or null");
      }
      c.gdp.decay_lower_bound = lower_bound.get<double>();
    }
  }

  {
    const json& residual = ReqObject(params, "residual", "params");
    const json& wide = ReqObject(residual, "wide_residual", "residual");
    c.residual.num_residuals = ReqInt(wide, "num_residuals", "residual.wide_residual");
    c.residual.write_init_scale =
        ReqDouble(wide, "write_init_scale", "residual.wide_residual");
    const json& retention =
        ReqObject(wide, "retention", "residual.wide_residual");
    c.residual.retention_init =
        ReqDouble(retention, "init", "residual.wide_residual.retention");
    c.residual.max_forget =
        ReqDouble(retention, "max_forget", "residual.wide_residual.retention");
  }

  {
    const json& mtp = ReqObject(params, "mtp", "params");
    // The fork refuses a non-sequential draft outright
    // (configs/mistral.py:849-856): a missing block raises the same ValueError
    // the ReqObject above already raises, and a `dspark` block raises it with
    // this message, so this refusal names the fork's rule.
    const auto dspark = mtp.find("dspark");
    if (dspark != mtp.end() && !dspark->is_null()) {
      Bad("mtp.dspark is set: Mistral Large 5 MTP requires a sequential `mtp` "
          "block in params.json, and the fork refuses a `dspark` block for the "
          "sequential path (configs/mistral.py:851-856)");
    }
    // The fork refuses this flag at the params.json loader
    // (configs/mistral.py:639-645).
    const auto share = mtp.find("index_share_for_mtp_iteration");
    if (share != mtp.end() && !share->is_null() && share->get<bool>()) {
      Bad("mtp.index_share_for_mtp_iteration is set: Mistral Large 5 MTP does "
          "not support index_share_for_mtp_iteration (the fork refuses it, "
          "configs/mistral.py:641-645)");
    }
    c.mtp.n_layers = ReqInt(mtp, "n_layers", "mtp");
    c.mtp.depth = ReqInt(mtp, "depth", "mtp");
    c.mtp.is_moe = ReqBool(mtp, "is_moe", "mtp");
    // Optional, the fork's defaults: "eagle" (mistral.py:858) and false
    // (mistral.py:899).
    const auto strategy = mtp.find("norm_strategy");
    if (strategy != mtp.end() && !strategy->is_null()) {
      if (!strategy->is_string()) Bad("mtp.norm_strategy is not a string");
      c.mtp.norm_strategy = strategy->get<std::string>();
    }
    const auto shortcut = mtp.find("shortcut_moe");
    if (shortcut != mtp.end() && !shortcut->is_null()) {
      if (!shortcut->is_boolean()) Bad("mtp.shortcut_moe is not a boolean");
      c.mtp.shortcut_moe = shortcut->get<bool>();
    }
    c.mtp.dsa = ParseDsa(mtp, "mtp");
    // The fork refuses a draft indexer sharing plan
    // (configs/mistral.py:906-908): the draft's layers are
    // `index_topk_pattern = ["F"] * n_layers` — every draft sublayer carries
    // its own full indexer.
    const json& mtp_dsa = ReqObject(mtp, "dsa", "mtp");
    const auto draft_sharing = mtp_dsa.find("sharing");
    if (draft_sharing != mtp_dsa.end() && !draft_sharing->is_null()) {
      Bad("mtp.dsa.sharing is set: invalid mtp.dsa draft config - mtp.dsa."
          "sharing is not supported (the fork refuses it, "
          "configs/mistral.py:906-908)");
    }
  }

  {
    const json& vision = ReqObject(params, "vision_encoder", "params");
    c.vision_encoder.hidden_size = ReqInt(vision, "hidden_size", "vision_encoder");
    c.vision_encoder.intermediate_size =
        ReqInt(vision, "intermediate_size", "vision_encoder");
    c.vision_encoder.num_hidden_layers =
        ReqInt(vision, "num_hidden_layers", "vision_encoder");
    c.vision_encoder.num_attention_heads =
        ReqInt(vision, "num_attention_heads", "vision_encoder");
    c.vision_encoder.patch_size = ReqInt(vision, "patch_size", "vision_encoder");
    c.vision_encoder.image_size = ReqInt(vision, "image_size", "vision_encoder");
    c.vision_encoder.spatial_merge_size =
        ReqInt(vision, "spatial_merge_size", "vision_encoder");
    c.vision_encoder.image_token_id =
        ReqInt(vision, "image_token_id", "vision_encoder");
    c.vision_encoder.image_break_token_id =
        ReqInt(vision, "image_break_token_id", "vision_encoder");
    c.vision_encoder.image_end_token_id =
        ReqInt(vision, "image_end_token_id", "vision_encoder");
  }

  {
    const json& quant = ReqObject(params, "quantization", "params");
    c.quantization.qformat_weight =
        ReqString(quant, "qformat_weight", "quantization");
    c.quantization.qscheme_weight =
        ReqString(quant, "qscheme_weight", "quantization");
    c.quantization.block_size_in = ReqInt(quant, "block_size_in", "quantization");
    c.quantization.block_size_out =
        ReqInt(quant, "block_size_out", "quantization");
    c.quantization.use_ue8m0_for_qscales =
        ReqBool(quant, "use_ue8m0_for_qscales", "quantization");
  }

  c.schedule = ParseSchedule(ReqString(params, "hybrid_layer_pattern", "params"));

  // --- invariants ---------------------------------------------------------
  if (c.nope != "nope") {
    Bad("nope must be \"nope\" (got \"" + c.nope +
        "\"): NoPE attention is the only mode this row parses");
  }
  if (c.n_layers != static_cast<int64_t>(c.schedule.block_of_sublayer.size())) {
    Bad("n_layers " + std::to_string(c.n_layers) +
        " != hybrid_layer_pattern length " +
        std::to_string(c.schedule.block_of_sublayer.size()));
  }
  if (c.dsa.topk <= 0 || c.dsa.topk > 2048) {
    Bad("dsa.topk must be in (0, 2048], got " + std::to_string(c.dsa.topk));
  }
  if (!c.dsa.match_nope) {
    Bad("dsa.match_nope must be true for NemoChonk: its DSA indexer runs NoPE");
  }
  if (c.dsa.n_heads <= 0) {
    Bad("dsa.n_heads must be positive for NemoChonk, got " +
        std::to_string(c.dsa.n_heads));
  }
  if (c.dsa.head_dim <= 0) {
    Bad("dsa.head_dim must be positive for NemoChonk, got " +
        std::to_string(c.dsa.head_dim));
  }
  if (c.mtp.dsa.topk <= 0 || c.mtp.dsa.topk > 2048) {
    Bad("mtp.dsa.topk must be in (0, 2048], got " + std::to_string(c.mtp.dsa.topk));
  }
  // The fork validates the norm strategy against the two-value domain and
  // refuses every other value (configs/mistral.py:857-861).
  if (c.mtp.norm_strategy != "eagle" && c.mtp.norm_strategy != "megatron") {
    Bad("mtp.norm_strategy '" + c.mtp.norm_strategy +
        "' is not a Mistral Large 5 MTP norm strategy: Mistral's vLLM fork "
        "supports \"eagle\" (no draft norms) and \"megatron\" (norm_e/norm_h) "
        "and refuses every other value (configs/mistral.py:857-861)");
  }
  // The dense ClampedReLU2 draft arm is a fork-implemented path this row does
  // not implement (the fork builds ClampedReLU2FeedForward when is_moe is
  // false, mtp.py:183-190). The pinned checkpoint carries is_moe true; refuse
  // the dense arm by name until a checkpoint that needs it is pinned.
  if (!c.mtp.is_moe) {
    Bad("mtp.is_moe false is not implemented: the dense ClampedReLU2 draft arm "
        "(ClampedReLU2FeedForward, mtp.py:183-190) is owed to row "
        "NEW-CANDIDATE-PORTS; this checkpoint's MTP head is refused by name "
        "until a dense-draft checkpoint is pinned");
  }
  if (c.mtp.n_layers < 1) {
    Bad("mtp.n_layers must be >= 1, got " + std::to_string(c.mtp.n_layers));
  }
  if (c.mtp.depth < 1) {
    Bad("mtp.depth must be >= 1, got " + std::to_string(c.mtp.depth));
  }
  if (c.dsa.sharing.size() != static_cast<size_t>(c.n_layers)) {
    Bad("dsa.sharing has " + std::to_string(c.dsa.sharing.size()) +
        " entries but n_layers is " + std::to_string(c.n_layers));
  }
  int64_t full_indexers = 0;
  int64_t shared_indexers = 0;
  for (size_t i = 0; i < c.dsa.sharing.size(); ++i) {
    const std::string& mode = c.dsa.sharing[i];
    if (mode == "full") {
      ++full_indexers;
    } else if (mode == "shared") {
      ++shared_indexers;
    } else if (mode != "off") {
      Bad("dsa.sharing[" + std::to_string(i) + "] is '" + mode +
          "', not one of off/shared/full");
    }
    if (mode != "off" && c.schedule.pattern[i] != '*') {
      Bad("dsa.sharing[" + std::to_string(i) + "] is '" + mode +
          "' but that sublayer is not a DSA mixer");
    }
  }
  if (full_indexers + shared_indexers != c.schedule.dsa_sublayers) {
    Bad("dsa.sharing names " + std::to_string(full_indexers + shared_indexers) +
        " indexers but hybrid_layer_pattern has " +
        std::to_string(c.schedule.dsa_sublayers) + " DSA mixers");
  }
  if (c.gdp.n_qk_heads != c.gdp.n_v_heads) {
    Bad("gdp.n_qk_heads != gdp.n_v_heads: Mistral Large 5 requires equal heads");
  }
  if (c.gdp.output_gate != "mamba2") {
    Bad("gdp.output_gate must be 'mamba2' (got '" + c.gdp.output_gate + "')");
  }
  if (c.gdp.decay_activation != "softplus") {
    Bad("gdp.decay.activation must be 'softplus' (got '" +
        c.gdp.decay_activation + "')");
  }
  if (c.gdp.num_householder < 1) {
    Bad("gdp.num_householder must be >= 1");
  }
  // Mistral's vLLM fork maps the consolidated Megatron tensor names
  // (nvidia/model.py::map_ml5_weight_name) and requires
  // `layer_naming_convention == "megatron"` (configs/mistral.py:520). The
  // parser mirrors that refusal.
  if (c.layer_naming_convention != "megatron") {
    Bad("layer_naming_convention must be \"megatron\" for NemoChonk (got \"" +
        c.layer_naming_convention +
        "\"): Mistral's vLLM fork maps Megatron "
        "tensor names and refuses any other value (configs/mistral.py:520-521)");
  }
  // Mistral's vLLM fork sets `hidden_act` to the clamped squared ReLU
  // (configs/mistral.py:531, nvidia/moe.py:195-199) and requires
  // `ffn_type == "squared_relu"` (configs/mistral.py:521). The parser mirrors
  // that refusal.
  if (c.ffn_type != "squared_relu") {
    Bad("ffn_type must be \"squared_relu\" for NemoChonk (got \"" + c.ffn_type +
        "\"): Mistral's vLLM fork applies the clamped squared ReLU and refuses "
        "any other value (configs/mistral.py:520-521)");
  }
  if (c.moe.num_experts <= 0 || c.moe.num_experts_per_tok <= 0 ||
      c.moe.num_experts_per_tok > c.moe.num_experts) {
    Bad("moe.num_experts / num_experts_per_tok are not a sane top-k");
  }
  if (c.moe.expert_hidden_dim <= 0 || c.moe.expert_latent_dim <= 0) {
    Bad("moe.expert_hidden_dim / expert_latent_dim must be positive");
  }
  if (c.moe.renorm_strategy.empty()) {
    Bad("moe.renorm_strategy must not be empty for NemoChonk: the router needs "
        "a renorm strategy");
  }
  // Mistral's vLLM fork maps `moe.renorm_strategy` onto two routing switches
  // (configs/mistral.py:589-596): NORMALIZED_SIGMOID scores with the sigmoid
  // and renormalizes the top-k, WEIGHTS scores with the softmax and
  // renormalizes, and every other value scores with the softmax and does not
  // renormalize (nvidia/moe.py:340-363). `NemoChonkRouter` implements the
  // first path only, so the parser refuses the other two by value. The fork
  // makes no such refusal.
  if (c.moe.renorm_strategy == "WEIGHTS") {
    Bad("moe.renorm_strategy \"WEIGHTS\" is not implemented for NemoChonk: "
        "Mistral's vLLM fork maps it to softmax scoring with the router bias "
        "as the expert-score correction bias and a renormalized top-k "
        "(nvidia/moe.py:340-363), and the NemoChonk CPU forward implements the "
        "normalized sigmoid path only (configs/mistral.py:589-596); use "
        "\"NORMALIZED_SIGMOID\"");
  }
  if (c.moe.renorm_strategy != "NORMALIZED_SIGMOID") {
    Bad("moe.renorm_strategy \"" + c.moe.renorm_strategy +
        "\" is not implemented for NemoChonk: Mistral's vLLM fork maps every "
        "value other than NORMALIZED_SIGMOID and WEIGHTS to softmax scoring "
        "with the router bias as the expert-score correction bias and no top-k "
        "renormalization (nvidia/moe.py:340-363), and the NemoChonk CPU forward "
        "implements the normalized sigmoid path only "
        "(configs/mistral.py:589-596); use \"NORMALIZED_SIGMOID\"");
  }
  // W5 config-parity pass (fork @ 16916ca8): the fork's router bias space is a
  // two-value domain (`RouterBiasSpace = Literal["logit", "score"]`,
  // nvidia/moe.py:46), and the pinned checkpoint declares "score"
  // (configs/mistral.py:588). The router below implements exactly those two;
  // any third value fell into the logit branch silently, which is a silent
  // widening of the fork's domain, so the parser refuses it by name.
  if (c.moe.router_bias_space != "score" && c.moe.router_bias_space != "logit") {
    Bad("moe.router_bias_space \"" + c.moe.router_bias_space +
        "\" is not a router bias space: Mistral's vLLM fork defines the domain "
        "as Literal[\"logit\", \"score\"] (nvidia/moe.py:46) and the NemoChonk "
        "router implements exactly those two (score adds the bias to the "
        "sigmoid score, logit adds it to the raw logit)");
  }
  // W5 config-parity pass: the routed-expert arm reads MXFP4 packed weights
  // with E8M0 `weight_scale` sidecars only (DequantMxfp4ToF32, the checkpoint's
  // own quantization), and the fork never reads this params-side key. Another
  // declared value would still reach the MXFP4 decoder and be misread, so the
  // parser refuses before any shard is opened.
  if (c.moe.experts_fake_quant != "mxfp4") {
    Bad("moe.experts_fake_quant \"" + c.moe.experts_fake_quant +
        "\" is not an expert arm the reader reads: the routed experts are read "
        "as MXFP4 packed weights with E8M0 weight_scale sidecars "
        "(DequantMxfp4ToF32), which is the only routed-expert arm this row "
        "implements");
  }
  // W5 config-parity pass: the fork maps the grouped-routing keys
  // (`num_expert_groups` -> `n_group`, `num_expert_groups_per_tok` ->
  // `topk_group`, configs/mistral.py:585-586) and the pinned checkpoint
  // carries 1/1. The NemoChonk router implements single-group top-k only
  // (NemoChonkRouter has no group stage), so any other value would be
  // silently ignored here and routed differently by the fork; refuse the
  // unimplemented arm by name.
  {
    const json& moe = ReqObject(params, "moe", "params");
    const std::pair<const char*, const char*> grouped_keys[] = {
        {"num_expert_groups", "n_group"}, {"num_expert_groups_per_tok", "topk_group"}};
    for (const auto& [key, mapped] : grouped_keys) {
      const auto it = moe.find(key);
      if (it == moe.end() || it->is_null()) continue;
      if (!it->is_number_integer()) {
        Bad(std::string("moe.") + key + " is not an integer");
      }
      if (it->get<int64_t>() != 1) {
        Bad(std::string("moe.") + key + " must be 1 for NemoChonk (got " +
            it->dump() + "): Mistral's vLLM fork maps it to " + mapped +
            " (configs/mistral.py:585-586) and routes the grouped top-k, which "
            "the NemoChonk router does not implement");
      }
    }
  }
  if (c.moe.num_shared_experts < 0) {
    Bad("moe.num_shared_experts must be >= 0 for NemoChonk, got " +
        std::to_string(c.moe.num_shared_experts));
  }
  // Mistral's vLLM fork reads the MoE shortcut from the pre-attention streams
  // (nvidia/model.py:439-444) and refuses a config whose flag is not true
  // (configs/mistral.py:523). The parser mirrors that refusal.
  if (!c.moe.shortcut_moe_pos1) {
    Bad("moe.shortcut_moe_pos1 must be true for NemoChonk (got false): "
        "Mistral's vLLM fork reads the MoE shortcut from the pre-attention "
        "streams and refuses any other value (configs/mistral.py:523)");
  }
  // Mistral's vLLM fork applies the latent RMSNorm unconditionally
  // (nvidia/moe.py:450-451) and refuses a config whose flag is not true
  // (configs/mistral.py:524-529). The parser mirrors that refusal.
  if (!c.moe.expert_latent_rms_norm) {
    Bad("moe.expert_latent_rms_norm must be true for NemoChonk (got false): "
        "Mistral's vLLM fork applies the latent RMSNorm unconditionally and "
        "refuses any other value (configs/mistral.py:524-529)");
  }
  if (c.quantization.block_size_in != 32 ||
      c.quantization.block_size_out != 1) {
    Bad("quantization block must be 32 in / 1 out");
  }
  if (c.quantization.qformat_weight != "fp8_e4m3") {
    Bad("quantization.qformat_weight must be 'fp8_e4m3'");
  }
  if (!c.quantization.use_ue8m0_for_qscales) {
    Bad("quantization.use_ue8m0_for_qscales must be true");
  }
  if (c.residual.num_residuals < 1 || c.residual.retention_init <= 0.0 ||
      c.residual.retention_init > 1.0 || c.residual.max_forget < 0.0 ||
      c.residual.max_forget >= 1.0) {
    Bad("residual.wide_residual retention/forget bounds are out of range");
  }
  if (c.vision_encoder.num_hidden_layers <= 0) {
    Bad("vision_encoder.num_hidden_layers must be positive");
  }
  // RECORDED, not fatal: n_heads * head_dim is 4096 over a 3072-wide model
  // (16 Q heads x 256, ONE KV head). The same product mismatch is expected in
  // olala (tpa_rank decomposition) and is carried in the config.
  return c;
}

NemoChonkConfig ParseNemoChonkParamsFile(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    Bad("cannot open '" + path + "'");
  }
  json params;
  try {
    in >> params;
  } catch (const json::exception& e) {
    Bad("'" + path + "' is not valid JSON: " + e.what());
  }
  return ParseNemoChonkParamsJson(params);
}

bool IsNemoChonkParamsFile(const std::string& path) {
  std::ifstream in(path);
  if (!in) return false;
  json params;
  try {
    in >> params;
  } catch (const json::exception&) {
    return false;
  }
  return params.is_object() && params.contains("hybrid_layer_pattern") &&
         params.contains("dsa") && params.contains("moe") &&
         params.contains("gdp");
}

HfConfig NemoChonkHfConfig(const NemoChonkConfig& config) {
  HfConfig c;
  c.model_type = kNemoChonkModelType;
  c.architectures = {kNemoChonkArchitecture};
  c.hidden_size = config.dim;
  // The BLOCK count, mirroring _remap_mistral_large5_args
  // (`num_hidden_layers = len(layer_types)`). NemoChonkConfig::n_layers keeps
  // the 72-sublayer count.
  c.num_hidden_layers = config.schedule.num_blocks;
  c.vocab_size = config.vocab_size;
  c.num_attention_heads = config.n_heads;
  c.num_key_value_heads = config.n_kv_heads;
  c.head_dim = config.head_dim;
  c.rope_theta = config.rope_theta;
  c.rms_norm_eps = config.norm_eps;
  c.max_position_embeddings = config.max_position_embeddings;
  c.intermediate_size = config.hidden_dim;
  c.num_experts = config.moe.num_experts;
  c.num_experts_per_tok = config.moe.num_experts_per_tok;
  c.moe_intermediate_size = config.moe.expert_hidden_dim;
  c.linear_num_key_heads = config.gdp.n_qk_heads;
  c.linear_num_value_heads = config.gdp.n_v_heads;
  c.linear_key_head_dim = config.gdp.qk_head_dim;
  c.linear_value_head_dim = config.gdp.v_head_dim;
  c.linear_conv_kernel_dim = config.gdp.conv_kernel_size;
  c.layer_types = config.schedule.mixer_types;
  c.raw = config.raw;
  return c;
}

bool IsNemoChonkConfig(const HfConfig& config) {
  if (config.model_type == kNemoChonkModelType) return true;
  for (const std::string& architecture : config.architectures) {
    if (architecture == kNemoChonkArchitecture) return true;
  }
  return false;
}

}  // namespace vllm
