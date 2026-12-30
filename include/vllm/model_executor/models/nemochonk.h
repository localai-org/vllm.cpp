// vllm.cpp ORIGINAL - NemoChonk (Mistral 5 Nano) W0: the Mistral-native
// params.json config, the hybrid M/*/-/E schedule, the published-index tensor
// census, and the refuse-at-the-forward-boundary message.
//
// Owning row NEW-CANDIDATE-PORTS, issue ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN.
// Upstream reference: Mistral's vLLM fork (.agents/oracles/mistral5-vllm-fork.md),
// vllm/transformers_utils/configs/mistral.py::_remap_mistral_large5_args and
// vllm/models/mistral/common/layer_pattern.py::parse_hybrid_layer_pattern.
// W0 parses and refuses; it runs nothing.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "vllm/transformers_utils/hf_config.h"

namespace vllm {

// The architecture this row registers. params.json carries no `architectures`
// key, so the name is chosen here: the TEXT model class, because the vision
// tower and MTP are W1+ scope and the multimodal wrapper name would promise a
// forward nothing serves.
inline constexpr const char* kNemoChonkModelType = "nemochonk";
inline constexpr const char* kNemoChonkArchitecture = "NemoChonkForCausalLM";

struct NemoChonkDsaConfig {
  int64_t topk = 0;
  int64_t n_heads = 0;
  int64_t head_dim = 0;
  int64_t rope_head_dim = 0;
  double norm_eps = 0.0;
  bool match_nope = false;
  bool fp8_indexer = false;
  bool fp8_kv_cache = false;
  // The per-path amax floors the fork reads (mistral.py:916-921, :929-930) and
  // defaults (indexer.py:55-56,592-606 floors 1e-10; sparse_mqa.py:483-502 KV
  // scale floor 0.0). The pinned params.json dsa block carries no floor keys,
  // so these defaults are the values the checkpoint runs.
  double fp8_indexer_q_amax_floor = 1e-10;
  double fp8_indexer_k_amax_floor = 1e-10;
  double fp8_kv_cache_scale_floor = 0.0;
  // One entry per sublayer: "off", "shared" or "full".
  std::vector<std::string> sharing;
};

struct NemoChonkMoeConfig {
  int64_t num_experts = 0;
  int64_t num_experts_per_tok = 0;
  int64_t expert_hidden_dim = 0;
  int64_t num_shared_experts = 0;
  int64_t expert_latent_dim = 0;
  double routed_scale = 1.0;
  // Mistral's vLLM fork requires both flags to be true
  // (configs/mistral.py:523-524), and the parser refuses any other value, so
  // the defaults carry the only value a parsed config can hold.
  bool expert_latent_rms_norm = true;
  bool shortcut_moe_pos1 = true;
  // The fork defaults `use_load_balancing_bias` to true
  // (`moe.get("use_load_balancing_bias", True)`, configs/mistral.py:587) and
  // creates `router_biases` only when it is true, defaulting the attribute the
  // same way (nvidia/moe.py:314-318). False runs the router without a bias, as
  // the fork's `None` parameter does.
  bool use_load_balancing_bias = true;
  std::string experts_fake_quant;
  std::string renorm_strategy;
  std::string router_bias_space;
};

struct NemoChonkGdpConfig {
  int64_t n_qk_heads = 0;
  int64_t n_v_heads = 0;
  int64_t qk_head_dim = 0;
  int64_t v_head_dim = 0;
  int64_t conv_kernel_size = 0;
  int64_t num_householder = 0;
  std::string output_gate;
  std::string decay_activation;
  // `gdp.decay.lower_bound`: optional minimum clamp on the log decay
  // (gdp.py:676-681, mistral.py:572). null on the pinned params.json.
  std::optional<double> decay_lower_bound;
};

struct NemoChonkWideResidualConfig {
  int64_t num_residuals = 0;
  double write_init_scale = 0.0;
  double retention_init = 0.0;
  double max_forget = 0.0;
};

struct NemoChonkMtpConfig {
  int64_t n_layers = 0;
  int64_t depth = 0;
  bool is_moe = false;
  // `mtp.norm_strategy`: optional, the fork defaults "eagle"
  // (`mtp.get("norm_strategy", "eagle")`, configs/mistral.py:858) and maps it
  // onto norm_e/norm_h (mtp.py:226-234). "megatron" is the pinned value.
  std::string norm_strategy;
  // `mtp.shortcut_moe`: optional, the fork defaults false
  // (`mtp.get("shortcut_moe", False)`, configs/mistral.py:899) and maps it onto
  // latent_moe_shortcut. The pinned value is true.
  bool shortcut_moe = false;
  NemoChonkDsaConfig dsa;
};

struct NemoChonkVisionConfig {
  int64_t hidden_size = 0;
  int64_t intermediate_size = 0;
  int64_t num_hidden_layers = 0;
  int64_t num_attention_heads = 0;
  int64_t patch_size = 0;
  int64_t image_size = 0;
  int64_t spatial_merge_size = 0;
  // The reserved image-span ids. They are Tekken SPECIAL ranks (10, 12, 13),
  // which the tokenizer binding cross-checks against the loaded specials.
  int64_t image_token_id = -1;
  int64_t image_break_token_id = -1;
  int64_t image_end_token_id = -1;
};

struct NemoChonkQuantConfig {
  std::string qformat_weight;
  std::string qscheme_weight;
  int64_t block_size_in = 0;
  int64_t block_size_out = 0;
  bool use_ue8m0_for_qscales = false;
};

// The hybrid schedule, resolved from `hybrid_layer_pattern` exactly as the
// fork's parse_hybrid_layer_pattern resolves it: each character is a SUBLAYER;
// `M` (GDP) and `*` (DSA) are mixers and open a block; `-` (dense) and `E`
// (MoE) attach to the preceding mixer's block.
struct NemoChonkSchedule {
  std::string pattern;  // the raw hybrid_layer_pattern
  std::vector<std::string> mixer_types;  // per block: linear_attention|full_attention
  std::vector<std::string> ffn_types;    // per block: none|dense|moe
  std::vector<int64_t> block_of_sublayer;
  int64_t gdp_sublayers = 0;
  int64_t dsa_sublayers = 0;
  int64_t moe_sublayers = 0;
  int64_t dense_ffn_sublayers = 0;
  int64_t num_blocks = 0;
};

struct NemoChonkConfig {
  int64_t dim = 0;
  int64_t n_layers = 0;
  int64_t head_dim = 0;
  int64_t hidden_dim = 0;
  int64_t n_heads = 0;
  int64_t n_kv_heads = 0;
  int64_t vocab_size = 0;
  int64_t max_position_embeddings = 0;
  double rope_theta = 0.0;
  double norm_eps = 0.0;
  bool tied_embeddings = false;
  std::string nope;
  std::string ffn_type;
  std::string layer_naming_convention;
  double squared_relu_tanh_clamp_scale = 0.0;
  NemoChonkDsaConfig dsa;
  NemoChonkMoeConfig moe;
  NemoChonkGdpConfig gdp;
  NemoChonkWideResidualConfig residual;
  NemoChonkMtpConfig mtp;
  NemoChonkVisionConfig vision_encoder;
  NemoChonkQuantConfig quantization;
  NemoChonkSchedule schedule;
  // The whole params.json, so a field W0 does not map is carried, not lost.
  nlohmann::json raw;
};

// Parse one params.json document. Strict at the top level: a key outside the
// pinned file's set is refused BY NAME. Throws std::runtime_error.
NemoChonkConfig ParseNemoChonkParamsJson(const nlohmann::json& params);
NemoChonkConfig ParseNemoChonkParamsFile(const std::string& path);

// True when the file is a NemoChonk params.json (Mistral-native signature:
// hybrid_layer_pattern + dsa + moe + gdp). Never throws.
bool IsNemoChonkParamsFile(const std::string& path);

// Map the Mistral-native config onto the shared HfConfig. `num_hidden_layers`
// is the BLOCK count (40), mirroring _remap_mistral_large5_args; the 72-sublayer
// count stays in NemoChonkConfig::n_layers.
HfConfig NemoChonkHfConfig(const NemoChonkConfig& config);
bool IsNemoChonkConfig(const HfConfig& config);

// --- tensor census --------------------------------------------------------
enum class NemoChonkTensorClass {
  kEmbedding,
  kOutput,
  kFinalNorm,
  kWideResidualReadout,
  kAttentionWeight,
  kAttentionScale,
  kDsaIndexer,
  kGdpMixer,
  kAttentionNorm,
  kAttentionConnection,
  kFfnNorm,
  kFfnConnection,
  kDenseFfn,
  kMoeExperts,
  kMoeRouter,
  kMoeSharedExpert,
  kMoeRoutedLatent,
  kMoeShortcut,
  kMtpExpert,
  kMtpOther,
  kVisionEncoder,
  kVisionProjector,
  kUnknown,
};

const char* NemoChonkTensorClassName(NemoChonkTensorClass tensor_class);
NemoChonkTensorClass ClassifyNemoChonkTensor(const std::string& name);

struct NemoChonkCensus {
  std::map<NemoChonkTensorClass, int64_t> counts;
  std::vector<std::string> unknown;
  std::vector<int64_t> populated_layer_indices;
  std::vector<int64_t> gdp_layers;
  std::vector<int64_t> dsa_indexer_layers;
  std::vector<int64_t> moe_layers;
  std::vector<int64_t> dense_ffn_layers;

  int64_t Total() const;
  int64_t Count(NemoChonkTensorClass tensor_class) const;
};

NemoChonkCensus CensusNemoChonk(const std::vector<std::string>& tensor_names);

// Check the census against what the parsed config implies. Throws
// std::runtime_error naming every disagreement (all of them, not the first).
void ValidateNemoChonkCensus(const NemoChonkConfig& config,
                             const NemoChonkCensus& census);

}  // namespace vllm
