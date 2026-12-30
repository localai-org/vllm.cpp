// NemoChonk (Mistral 5 Nano) W0 gate: the params.json parser, the hybrid
// schedule, the HfConfig mapping, the registration, the refusals, and the
// published-index tensor census expanded from the committed fixture.
//
// The fixture is generated from the real 60,861-tensor index by
// tools/nemochonk-index-census.py; the 5 MB index itself is never committed.
// Row NEW-CANDIDATE-PORTS, issue ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN.
#include "nemochonk_tiny_ckpt.h"  // the shared tiny synthetic builder (the W4 shape)
#include "support/process_id.h"  // vllm_test::ProcessId, for unique temp dirs
#include "vllm/entrypoints/model_loader.h"
#include "vllm/model_executor/models/model_registry.h"
#include "vllm/model_executor/models/nemochonk.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace {

using nlohmann::json;
using vllm::NemoChonkCensus;
using vllm::NemoChonkConfig;
using vllm::NemoChonkTensorClass;

std::string FixturePath(const char* name) {
  return std::string(NEMOCHONK_FIXTURE_DIR) + "/" + name;
}

json LoadJson(const std::string& path) {
  std::ifstream in(path);
  REQUIRE_MESSAGE(in, "cannot open ", path);
  json document;
  in >> document;
  return document;
}

NemoChonkConfig PinnedConfig() {
  return vllm::ParseNemoChonkParamsFile(FixturePath("params.json"));
}

// The parser's refusal of a config whose `moe.expert_latent_rms_norm` is not
// true. Mistral's vLLM fork refuses the same config
// (configs/mistral.py:524-529).
const char kLatentNormRefusal[] =
    "NemoChonk params.json: moe.expert_latent_rms_norm must be true for "
    "NemoChonk (got false): Mistral's vLLM fork applies the latent RMSNorm "
    "unconditionally and refuses any other value "
    "(configs/mistral.py:524-529)";

// The parser's refusal of a config whose `moe.shortcut_moe_pos1` is not true.
// Mistral's vLLM fork refuses the same config (configs/mistral.py:523).
const char kShortcutPos1Refusal[] =
    "NemoChonk params.json: moe.shortcut_moe_pos1 must be true for NemoChonk "
    "(got false): Mistral's vLLM fork reads the MoE shortcut from the "
    "pre-attention streams and refuses any other value "
    "(configs/mistral.py:523)";

// The parser's refusal of a config whose `layer_naming_convention` is not
// "megatron". Mistral's vLLM fork refuses the same config in the loop that
// checks the two MoE flags (configs/mistral.py:519-529).
const char kLayerNamingConventionRefusal[] =
    "NemoChonk params.json: layer_naming_convention must be \"megatron\" for "
    "NemoChonk (got \"llama\"): Mistral's vLLM fork maps Megatron tensor names "
    "and refuses any other value (configs/mistral.py:520-521)";

// The parser's refusal of a config whose `ffn_type` is not "squared_relu".
// Mistral's vLLM fork refuses the same config in that loop
// (configs/mistral.py:519-529).
const char kFfnTypeRefusal[] =
    "NemoChonk params.json: ffn_type must be \"squared_relu\" for NemoChonk "
    "(got \"gelu\"): Mistral's vLLM fork applies the clamped squared ReLU and "
    "refuses any other value (configs/mistral.py:520-521)";

// The parser's refusal of a config whose `moe.renorm_strategy` is "WEIGHTS".
// Mistral's vLLM fork maps that value to softmax scoring with a renormalized
// top-k (configs/mistral.py:589-596, nvidia/moe.py:340-363). The CPU forward
// implements the normalized sigmoid path only.
const char kRenormWeightsRefusal[] =
    "NemoChonk params.json: moe.renorm_strategy \"WEIGHTS\" is not implemented "
    "for NemoChonk: Mistral's vLLM fork maps it to softmax scoring with the "
    "router bias as the expert-score correction bias and a renormalized top-k "
    "(nvidia/moe.py:340-363), and the NemoChonk CPU forward implements the "
    "normalized sigmoid path only (configs/mistral.py:589-596); use "
    "\"NORMALIZED_SIGMOID\"";

// The parser's refusal of a config whose `moe.renorm_strategy` is any other
// value. The fork names two values only, and it maps every other one to
// softmax scoring without a renormalized top-k (configs/mistral.py:589-596,
// nvidia/moe.py:340-363). The CPU forward implements the normalized sigmoid
// path only.
const char kRenormOtherValueRefusal[] =
    "NemoChonk params.json: moe.renorm_strategy \"SOFTMAX\" is not "
    "implemented for NemoChonk: Mistral's vLLM fork maps every value other "
    "than NORMALIZED_SIGMOID and WEIGHTS to softmax scoring with the router "
    "bias as the expert-score correction bias and no top-k renormalization "
    "(nvidia/moe.py:340-363), and the NemoChonk CPU forward implements the "
    "normalized sigmoid path only (configs/mistral.py:589-596); use "
    "\"NORMALIZED_SIGMOID\"";

// The loader's refusal of a NemoChonk model directory. The CPU text forward
// exists, but `LoadedEngine::FromModelDir` is not wired to it, and the message
// says so.
// The serve boundary's refusal, byte-for-byte (nemochonk_registry.cpp,
// MakeNemoChonkForCausalLMKVCache): after the W5 lift a NemoChonk directory
// LOADS through the registered factory and the engine ctor refuses HERE, when
// it resolves the kv cache. This literal is the lift gate's oracle.
const char kServeRefusal[] =
    "NemoChonk (Mistral 5 Nano): the KV-cache spec is owed to row "
    "NEW-CANDIDATE-PORTS (issue ISSUE-LOCAL-01MA3MHP2TKAS0MR48QRSSS2Q1); W1 is "
    "the host prefill only.";

// The W5 config-parity refusals (fork @ 16916ca8): the router bias space is a
// two-value domain in the fork (nvidia/moe.py:46), and the reader's routed
// experts are MXFP4-only, so a third bias space or another declared fake-quant
// is refused by the parser instead of running or misreading silently.
const char kRouterBiasSpaceRefusal[] =
    "NemoChonk params.json: moe.router_bias_space \"hidden\" is not a router "
    "bias space: Mistral's vLLM fork defines the domain as "
    "Literal[\"logit\", \"score\"] (nvidia/moe.py:46) and the NemoChonk "
    "router implements exactly those two (score adds the bias to the "
    "sigmoid score, logit adds it to the raw logit)";

const char kExpertsFakeQuantRefusal[] =
    "NemoChonk params.json: moe.experts_fake_quant \"mxfp8\" is not an expert "
    "arm the reader reads: the routed experts are read as MXFP4 packed weights "
    "with E8M0 weight_scale sidecars (DequantMxfp4ToF32), which is the only "
    "routed-expert arm this row implements";

NemoChonkTensorClass ClassNamed(const std::string& name) {
  for (int i = 0; i <= static_cast<int>(NemoChonkTensorClass::kUnknown); ++i) {
    const auto value = static_cast<NemoChonkTensorClass>(i);
    if (name == vllm::NemoChonkTensorClassName(value)) return value;
  }
  throw std::runtime_error("no tensor class named " + name);
}

// The inverse of tools/nemochonk-index-census.py::expand: the fixture stands
// for the full published index, so the test reconstructs every name from it.
std::vector<std::string> ExpandIndex(const json& fixture) {
  std::vector<std::string> names;
  for (const auto& name : fixture.at("globals")) {
    names.push_back(name.get<std::string>());
  }
  for (const auto& entry : fixture.at("layer_groups").items()) {
    const json& group = entry.value();
    for (const auto& index : group.at("indices")) {
      for (const auto& suffix : group.at("suffixes")) {
        const std::string s = suffix.get<std::string>();
        if (s.rfind("experts.", 0) == 0) continue;  // expanded below
        names.push_back("layers." + std::to_string(index.get<int64_t>()) + "." + s);
      }
    }
  }
  std::set<int64_t> moe_layers;
  for (const char* group : {"gdp_moe", "dsa_moe"}) {
    for (const auto& index : fixture.at("layer_groups").at(group).at("indices")) {
      moe_layers.insert(index.get<int64_t>());
    }
  }
  const int64_t experts = fixture.at("mtp").at("num_experts").get<int64_t>();
  const std::vector<std::string> expert_suffixes = {
      "w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"};
  for (const int64_t layer : moe_layers) {
    for (int64_t e = 0; e < experts; ++e) {
      for (const std::string& suffix : expert_suffixes) {
        names.push_back("layers." + std::to_string(layer) + ".experts." +
                        std::to_string(e) + "." + suffix);
      }
    }
  }
  const json& mtp = fixture.at("mtp");
  const std::string mtp_prefix = mtp.at("prefix").get<std::string>();
  for (const auto& suffix : mtp.at("non_expert_suffixes")) {
    names.push_back(mtp_prefix + "." + suffix.get<std::string>());
  }
  for (int64_t e = 0; e < experts; ++e) {
    for (const auto& suffix : mtp.at("expert_suffixes")) {
      names.push_back(mtp_prefix + ".experts." + std::to_string(e) + "." +
                      suffix.get<std::string>());
    }
  }
  const json& vision = fixture.at("vision_encoder");
  for (const auto& suffix : vision.at("top_level")) {
    names.push_back("vision_encoder." + suffix.get<std::string>());
  }
  for (int64_t layer = 0; layer < vision.at("layers").get<int64_t>(); ++layer) {
    for (const auto& suffix : vision.at("layer_suffixes")) {
      names.push_back("vision_encoder.transformer.layers." +
                      std::to_string(layer) + "." + suffix.get<std::string>());
    }
  }
  for (const auto& entry : fixture.at("singleton_prefixes").items()) {
    for (const auto& suffix : entry.value()) {
      names.push_back(entry.key() + "." + suffix.get<std::string>());
    }
  }
  std::sort(names.begin(), names.end());
  return names;
}

}  // namespace

TEST_CASE("NemoChonk params.json parses the pinned released values") {
  const NemoChonkConfig config = PinnedConfig();
  CHECK(config.dim == 3072);
  CHECK(config.n_layers == 72);
  CHECK(config.head_dim == 256);
  CHECK(config.hidden_dim == 12288);
  CHECK(config.n_heads == 16);
  CHECK(config.n_kv_heads == 1);
  CHECK(config.vocab_size == 262144);
  CHECK(config.max_position_embeddings == 1048576);
  CHECK(config.rope_theta == doctest::Approx(10000.0));
  CHECK(config.norm_eps == doctest::Approx(1e-5));
  CHECK_FALSE(config.tied_embeddings);
  CHECK(config.nope == "nope");
  CHECK(config.ffn_type == "squared_relu");
  CHECK(config.squared_relu_tanh_clamp_scale == doctest::Approx(16.0));
  CHECK(config.layer_naming_convention == "megatron");

  CHECK(config.dsa.topk == 2048);
  CHECK(config.dsa.n_heads == 4);
  CHECK(config.dsa.head_dim == 128);
  CHECK(config.dsa.rope_head_dim == 0);
  CHECK(config.dsa.match_nope);
  CHECK(config.dsa.fp8_indexer);
  CHECK(config.dsa.fp8_kv_cache);

  CHECK(config.moe.num_experts == 512);
  CHECK(config.moe.num_experts_per_tok == 10);
  CHECK(config.moe.expert_hidden_dim == 4096);
  CHECK(config.moe.expert_latent_dim == 768);
  CHECK(config.moe.num_shared_experts == 1);
  CHECK(config.moe.routed_scale == doctest::Approx(3.16));
  CHECK(config.moe.renorm_strategy == "NORMALIZED_SIGMOID");
  CHECK(config.moe.experts_fake_quant == "mxfp4");

  CHECK(config.gdp.n_qk_heads == 24);
  CHECK(config.gdp.n_v_heads == 24);
  CHECK(config.gdp.qk_head_dim == 128);
  CHECK(config.gdp.v_head_dim == 64);
  CHECK(config.gdp.conv_kernel_size == 4);
  CHECK(config.gdp.num_householder == 3);
  CHECK(config.gdp.output_gate == "mamba2");
  CHECK(config.gdp.decay_activation == "softplus");

  CHECK(config.residual.num_residuals == 3);
  CHECK(config.residual.retention_init == doctest::Approx(0.999));

  CHECK(config.mtp.n_layers == 1);
  CHECK(config.mtp.depth == 3);
  CHECK(config.mtp.is_moe);
  CHECK(config.mtp.dsa.topk == 2048);

  CHECK(config.vision_encoder.num_hidden_layers == 30);
  CHECK(config.vision_encoder.hidden_size == 2048);

  CHECK(config.quantization.block_size_in == 32);
  CHECK(config.quantization.block_size_out == 1);
  CHECK(config.quantization.qformat_weight == "fp8_e4m3");
  CHECK(config.quantization.use_ue8m0_for_qscales);
}

TEST_CASE("NemoChonk hybrid schedule mirrors parse_hybrid_layer_pattern") {
  const vllm::NemoChonkSchedule& schedule = PinnedConfig().schedule;
  CHECK(schedule.pattern.size() == 72);
  CHECK(schedule.num_blocks == 40);
  CHECK(schedule.gdp_sublayers == 32);
  CHECK(schedule.dsa_sublayers == 8);
  CHECK(schedule.moe_sublayers == 28);
  CHECK(schedule.dense_ffn_sublayers == 4);
  CHECK(schedule.mixer_types.size() == 40);
  CHECK(schedule.ffn_types.size() == 40);
  CHECK(schedule.block_of_sublayer.size() == 72);
  // Sublayer 0 is the first mixer; sublayer 1 is the dense FFN of block 0.
  CHECK(schedule.mixer_types[0] == "linear_attention");
  CHECK(schedule.ffn_types[0] == "dense");
  CHECK(schedule.block_of_sublayer[0] == 0);
  CHECK(schedule.block_of_sublayer[1] == 0);
  // Sublayer 5 is the first DSA mixer (block 3: mixers at 0, 2, 4 precede it),
  // with the MoE at sublayer 6 attached to the same block.
  CHECK(schedule.mixer_types[3] == "full_attention");
  CHECK(schedule.ffn_types[3] == "moe");
  CHECK(schedule.block_of_sublayer[5] == 3);
  CHECK(schedule.block_of_sublayer[6] == 3);
}

TEST_CASE("NemoChonk dsa.sharing is the indexer plan") {
  const NemoChonkConfig config = PinnedConfig();
  REQUIRE(config.dsa.sharing.size() == 72);
  std::vector<int64_t> full;
  for (size_t i = 0; i < config.dsa.sharing.size(); ++i) {
    if (config.dsa.sharing[i] == "full") full.push_back(static_cast<int64_t>(i));
  }
  CHECK(full == std::vector<int64_t>{5, 12, 21, 30, 39, 48, 57, 64});
}

TEST_CASE("NemoChonk params.json refuses what it cannot honour") {
  const json pinned = LoadJson(FixturePath("params.json"));
  // The unmutated fixture is the control: every refusal below is caused by the
  // one field the subcase changes.
  CHECK_NOTHROW(PinnedConfig());

  SUBCASE("an unknown top-level key is refused BY NAME") {
    json mutated = pinned;
    mutated["surprise_field"] = 1;
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated),
                        doctest::Contains("surprise_field"),
                        std::runtime_error);
  }
  SUBCASE("a non-NoPE attention mode is refused") {
    json mutated = pinned;
    mutated["nope"] = "rope";
    CHECK_THROWS_AS(vllm::ParseNemoChonkParamsJson(mutated), std::runtime_error);
  }
  SUBCASE("an index top-k above the DSA bound is refused") {
    json mutated = pinned;
    mutated["dsa"]["topk"] = 4096;
    CHECK_THROWS_AS(vllm::ParseNemoChonkParamsJson(mutated), std::runtime_error);
  }
  SUBCASE("dsa.match_nope false is refused") {
    json mutated = pinned;
    mutated["dsa"]["match_nope"] = false;
    CHECK_THROWS_WITH_AS(
        vllm::ParseNemoChonkParamsJson(mutated),
        "NemoChonk params.json: dsa.match_nope must be true for NemoChonk: its "
        "DSA indexer runs NoPE",
        std::runtime_error);
  }
  SUBCASE("dsa.n_heads zero is refused") {
    json mutated = pinned;
    mutated["dsa"]["n_heads"] = 0;
    CHECK_THROWS_WITH_AS(
        vllm::ParseNemoChonkParamsJson(mutated),
        "NemoChonk params.json: dsa.n_heads must be positive for NemoChonk, "
        "got 0",
        std::runtime_error);
  }
  SUBCASE("dsa.head_dim zero is refused") {
    json mutated = pinned;
    mutated["dsa"]["head_dim"] = 0;
    CHECK_THROWS_WITH_AS(
        vllm::ParseNemoChonkParamsJson(mutated),
        "NemoChonk params.json: dsa.head_dim must be positive for NemoChonk, "
        "got 0",
        std::runtime_error);
  }
  SUBCASE("dsa.rope_head_dim is required") {
    json mutated = pinned;
    mutated["dsa"].erase("rope_head_dim");
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated),
                        "NemoChonk params.json: dsa carries no field "
                        "'rope_head_dim'",
                        std::runtime_error);
  }
  SUBCASE("dsa.norm_eps is required") {
    json mutated = pinned;
    mutated["dsa"].erase("norm_eps");
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated),
                        "NemoChonk params.json: dsa carries no field "
                        "'norm_eps'",
                        std::runtime_error);
  }
  SUBCASE("an empty moe.renorm_strategy is refused") {
    json mutated = pinned;
    mutated["moe"]["renorm_strategy"] = "";
    CHECK_THROWS_WITH_AS(
        vllm::ParseNemoChonkParamsJson(mutated),
        "NemoChonk params.json: moe.renorm_strategy must not be empty for "
        "NemoChonk: the router needs a renorm strategy",
        std::runtime_error);
  }
  // Mistral's vLLM fork maps `moe.renorm_strategy` onto two routing switches
  // (configs/mistral.py:589-596): NORMALIZED_SIGMOID scores with the sigmoid
  // and renormalizes the top-k, WEIGHTS scores with the softmax and
  // renormalizes, and every other value scores with the softmax and does not
  // renormalize (nvidia/moe.py:340-363). The CPU forward implements the first
  // path only. The pinned fixture carries NORMALIZED_SIGMOID, which the
  // control at the top of this test case still parses.
  SUBCASE("moe.renorm_strategy WEIGHTS is refused") {
    json mutated = pinned;
    mutated["moe"]["renorm_strategy"] = "WEIGHTS";
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated), kRenormWeightsRefusal,
                         std::runtime_error);
  }
  SUBCASE("moe.renorm_strategy with a value the fork does not name is refused") {
    json mutated = pinned;
    mutated["moe"]["renorm_strategy"] = "SOFTMAX";
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated), kRenormOtherValueRefusal,
                         std::runtime_error);
  }
  SUBCASE("a negative moe.num_shared_experts is refused") {
    json mutated = pinned;
    mutated["moe"]["num_shared_experts"] = -1;
    CHECK_THROWS_WITH_AS(
        vllm::ParseNemoChonkParamsJson(mutated),
        "NemoChonk params.json: moe.num_shared_experts must be >= 0 for "
        "NemoChonk, got -1",
        std::runtime_error);
  }
  // Mistral's vLLM fork requires `layer_naming_convention == "megatron"` and
  // `ffn_type == "squared_relu"` in the same loop that checks the two MoE
  // flags below (configs/mistral.py:519-529). The pinned fixture carries both
  // required values, which the control at the top of this test case still
  // parses.
  SUBCASE("layer_naming_convention other than megatron is refused") {
    json mutated = pinned;
    mutated["layer_naming_convention"] = "llama";
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated), kLayerNamingConventionRefusal,
                         std::runtime_error);
  }
  SUBCASE("ffn_type other than squared_relu is refused") {
    json mutated = pinned;
    mutated["ffn_type"] = "gelu";
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated), kFfnTypeRefusal,
                         std::runtime_error);
  }
  // Mistral's vLLM fork reads the MoE shortcut from the pre-attention streams
  // (nvidia/model.py:439-444) and refuses a config whose flag is not true
  // (configs/mistral.py:523). The pinned fixture carries true, which the
  // control at the top of this test case still parses.
  SUBCASE("moe.shortcut_moe_pos1 false is refused") {
    json mutated = pinned;
    mutated["moe"]["shortcut_moe_pos1"] = false;
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated),
                         kShortcutPos1Refusal, std::runtime_error);
  }
  // Mistral's vLLM fork applies the latent RMSNorm unconditionally
  // (nvidia/moe.py:450-451) and refuses a config whose flag is not true
  // (configs/mistral.py:524-529). The pinned fixture carries true, which the
  // control at the top of this test case still parses.
  SUBCASE("moe.expert_latent_rms_norm false is refused") {
    json mutated = pinned;
    mutated["moe"]["expert_latent_rms_norm"] = false;
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated),
                         kLatentNormRefusal, std::runtime_error);
  }
  // A recorded divergence. The fork's Python comparison accepts the integer 1,
  // because `1 == True` (configs/mistral.py:524-526). The parser's `ReqBool`
  // refuses every value that is not a boolean. This subcase pins that behavior
  // so the divergence stays visible. The fork makes no such refusal.
  SUBCASE("moe.expert_latent_rms_norm integer 1 is refused: "
          "a recorded divergence") {
    json mutated = pinned;
    mutated["moe"]["expert_latent_rms_norm"] = 1;
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated),
                         "NemoChonk params.json: moe.expert_latent_rms_norm is "
                         "not a boolean",
                         std::runtime_error);
  }
  SUBCASE("a sharing plan that disagrees with the layer count is refused") {
    json mutated = pinned;
    mutated["dsa"]["sharing"] = "off,off";
    CHECK_THROWS_AS(vllm::ParseNemoChonkParamsJson(mutated), std::runtime_error);
  }
  SUBCASE("a sharing entry on a non-DSA sublayer is refused") {
    json mutated = pinned;
    std::string sharing = mutated["dsa"]["sharing"].get<std::string>();
    sharing.replace(0, 3, "full");  // sublayer 0 is an M (GDP) mixer
    mutated["dsa"]["sharing"] = sharing;
    CHECK_THROWS_AS(vllm::ParseNemoChonkParamsJson(mutated), std::runtime_error);
  }
  SUBCASE("GDP with unequal qk/v heads is refused") {
    json mutated = pinned;
    mutated["gdp"]["n_v_heads"] = 8;
    CHECK_THROWS_AS(vllm::ParseNemoChonkParamsJson(mutated), std::runtime_error);
  }
  SUBCASE("an FFN symbol with no preceding mixer is refused") {
    json mutated = pinned;
    mutated["hybrid_layer_pattern"] = "E" + std::string(71, 'M');
    CHECK_THROWS_AS(vllm::ParseNemoChonkParamsJson(mutated), std::runtime_error);
  }
  SUBCASE("two FFN symbols after one mixer are refused") {
    json mutated = pinned;
    mutated["hybrid_layer_pattern"] = "M--";
    CHECK_THROWS_AS(vllm::ParseNemoChonkParamsJson(mutated), std::runtime_error);
  }
  SUBCASE("an unexpected pattern symbol is refused") {
    json mutated = pinned;
    mutated["hybrid_layer_pattern"] = "M?M";
    CHECK_THROWS_AS(vllm::ParseNemoChonkParamsJson(mutated), std::runtime_error);
  }
  SUBCASE("a pattern whose length disagrees with n_layers is refused") {
    json mutated = pinned;
    mutated["hybrid_layer_pattern"] =
        mutated["hybrid_layer_pattern"].get<std::string>().substr(0, 71);
    CHECK_THROWS_AS(vllm::ParseNemoChonkParamsJson(mutated), std::runtime_error);
  }
}

TEST_CASE("NemoChonk MoE config defaults carry the oracle's required values") {
  // Mistral's vLLM fork requires both flags to be true
  // (configs/mistral.py:523-524), and the parser refuses any other value.
  const vllm::NemoChonkMoeConfig defaults;
  CHECK(defaults.expert_latent_rms_norm);
  CHECK(defaults.shortcut_moe_pos1);
  // The fork defaults the load-balancing bias to true as well
  // (configs/mistral.py:587).
  CHECK(defaults.use_load_balancing_bias);
}

TEST_CASE("NemoChonk params.json defaults moe.use_load_balancing_bias to true") {
  // Mistral's vLLM fork reads the flag with a default of true
  // (configs/mistral.py:587), and its MoE block creates `router_biases` only
  // when the flag is true, defaulting the attribute the same way
  // (nvidia/moe.py:314-318).
  const json pinned = LoadJson(FixturePath("params.json"));
  SUBCASE("a params.json without the key parses with the flag true") {
    json mutated = pinned;
    mutated["moe"].erase("use_load_balancing_bias");
    const NemoChonkConfig config = vllm::ParseNemoChonkParamsJson(mutated);
    CHECK(config.moe.use_load_balancing_bias);
  }
  // The control: the default fills in an absent key only. A params.json that
  // states false keeps false, because the forward then routes without a bias.
  SUBCASE("a params.json that states false keeps false") {
    json mutated = pinned;
    mutated["moe"]["use_load_balancing_bias"] = false;
    CHECK_FALSE(vllm::ParseNemoChonkParamsJson(mutated).moe.use_load_balancing_bias);
  }
  // A recorded divergence, the same one the two MoE flags carry: the fork's
  // `bool(...)` accepts any JSON value here (configs/mistral.py:587), and the
  // parser refuses a present value that is not a boolean.
  SUBCASE("a non-boolean moe.use_load_balancing_bias is refused: "
          "a recorded divergence") {
    json mutated = pinned;
    mutated["moe"]["use_load_balancing_bias"] = 1;
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated),
                         "NemoChonk params.json: moe.use_load_balancing_bias is "
                         "not a boolean",
                         std::runtime_error);
  }
}

TEST_CASE("NemoChonk HfConfig mapping and registration") {
  const vllm::HfConfig hf = vllm::NemoChonkHfConfig(PinnedConfig());
  CHECK(hf.model_type == "nemochonk");
  REQUIRE(hf.architectures.size() == 1);
  CHECK(hf.architectures[0] == "NemoChonkForCausalLM");
  CHECK(hf.hidden_size == 3072);
  // The BLOCK count, not the 72-sublayer count (upstream sets
  // num_hidden_layers = len(layer_types)).
  CHECK(hf.num_hidden_layers == 40);
  CHECK(hf.vocab_size == 262144);
  CHECK(hf.num_attention_heads == 16);
  CHECK(hf.num_key_value_heads == 1);
  CHECK(hf.head_dim == 256);
  CHECK(hf.num_experts == 512);
  CHECK(hf.num_experts_per_tok == 10);
  CHECK(hf.moe_intermediate_size == 4096);
  CHECK(hf.linear_num_key_heads == 24);
  CHECK(hf.linear_value_head_dim == 64);
  CHECK(hf.layer_types.size() == 40);
  CHECK(vllm::IsNemoChonkConfig(hf));
  // The registration is reached by the same resolver the loader calls.
  CHECK(std::string(vllm::ModelRegistry::Resolve(hf).architecture) ==
        "NemoChonkForCausalLM");
}

TEST_CASE("NemoChonk FromModelDir on a DSA-free synthetic directory loads and "
          "refuses at the serve boundary") {
  // The W5 lift gate (issue ISSUE-LOCAL-01MAMMCQYSKN9T6MZR1QKP1B09): the
  // production entry point on a synthetic DSA-free directory (params.json +
  // the shared tiny weight builder, no tokenizer files - the binding tolerates
  // a directory that ships neither) proceeds PAST the lifted guard, loads
  // through the registered factory, and refuses at the serve boundary BY NAME
  // when the engine ctor resolves the kv cache. The W0/W1 shape of this case
  // (a params.json-only directory hitting the loader's unconditional throw)
  // died with that throw.
  const vllm::NemoChonkConfig tiny = nemochonk_test::TinyConfig("MEM-");
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("nemochonk-w5-lift-" + std::to_string(vllm_test::ProcessId()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  {
    std::ofstream out(dir / "params.json");
    REQUIRE(out);
    out << nemochonk_test::TinyParams("MEM-");
  }
  {
    const std::string bytes = nemochonk_test::BuildSt(nemochonk_test::TinyCheckpoint(tiny));
    std::ofstream out(dir / "model.safetensors", std::ios::binary);
    REQUIRE(out);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  }
  vllm::entrypoints::EngineParams params;
  params.device = vllm::Device::kCPU;  // deterministic queue; the refusal is device-independent
  std::string thrown;
  try {
    (void)vllm::entrypoints::LoadedEngine::FromModelDir(dir.string(), params);
  } catch (const std::exception& e) {
    thrown = e.what();
  }
  std::filesystem::remove_all(dir);
  // The literal text and the loaded-past-the-guard proof: only a directory
  // whose shards fully loaded reaches the kv-cache resolution, so the serve
  // message is the load-through evidence.
  CHECK(thrown == kServeRefusal);
}

TEST_CASE("NemoChonk FromModelDir on a DSA pattern loads the block and refuses "
          "at the serve boundary") {
  // The W7 un-skip: a `*` block's tensors LOAD through the reader (zero-
  // unaccounted holds), and the directory still terminates at the serve
  // boundary (the kv-cache spec remains owed). Re-arming the reader's old
  // whole-block DSA skip turns this load's ledger red, which is exactly what
  // the W7 census gate exercises; re-arming the old pre-read refusal makes
  // the load throw.
  const vllm::NemoChonkConfig tiny = nemochonk_test::TinyConfig("M*");
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("nemochonk-w5-dsa-skip-" + std::to_string(vllm_test::ProcessId()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  {
    std::ofstream out(dir / "params.json");
    REQUIRE(out);
    out << nemochonk_test::TinyParams("M*");
  }
  {
    const std::string bytes = nemochonk_test::BuildSt(nemochonk_test::TinyCheckpoint(tiny));
    std::ofstream out(dir / "model.safetensors", std::ios::binary);
    REQUIRE(out);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  }
  vllm::entrypoints::EngineParams params;
  params.device = vllm::Device::kCPU;
  std::string thrown;
  try {
    (void)vllm::entrypoints::LoadedEngine::FromModelDir(dir.string(), params);
  } catch (const std::exception& e) {
    thrown = e.what();
  }
  std::filesystem::remove_all(dir);
  CHECK(thrown == kServeRefusal);
}

TEST_CASE("NemoChonk FromModelDir refuses a params.json without the latent norm "
          "flag") {
  // The production entry point on the refusal that Mistral's vLLM fork makes
  // too (configs/mistral.py:524-529): a params.json whose
  // moe.expert_latent_rms_norm is false stops in the parser.
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("nemochonk-w1-latent-norm-refusal-" + std::to_string(vllm_test::ProcessId()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  json mutated = LoadJson(FixturePath("params.json"));
  mutated["moe"]["expert_latent_rms_norm"] = false;
  {
    std::ofstream out(dir / "params.json");
    REQUIRE(out);
    out << mutated;
  }
  vllm::entrypoints::EngineParams params;
  std::string thrown;
  try {
    (void)vllm::entrypoints::LoadedEngine::FromModelDir(dir.string(), params);
  } catch (const std::exception& e) {
    thrown = e.what();
  }
  std::filesystem::remove_all(dir);
  CHECK(thrown == kLatentNormRefusal);
}

TEST_CASE("NemoChonk FromModelDir refuses a params.json without the shortcut "
          "pos1 flag") {
  // The production entry point on the refusal that Mistral's vLLM fork makes
  // too (configs/mistral.py:523): a params.json whose
  // moe.shortcut_moe_pos1 is false stops in the parser.
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("nemochonk-w1-shortcut-pos1-refusal-" + std::to_string(vllm_test::ProcessId()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  json mutated = LoadJson(FixturePath("params.json"));
  mutated["moe"]["shortcut_moe_pos1"] = false;
  {
    std::ofstream out(dir / "params.json");
    REQUIRE(out);
    out << mutated;
  }
  vllm::entrypoints::EngineParams params;
  std::string thrown;
  try {
    (void)vllm::entrypoints::LoadedEngine::FromModelDir(dir.string(), params);
  } catch (const std::exception& e) {
    thrown = e.what();
  }
  std::filesystem::remove_all(dir);
  CHECK(thrown == kShortcutPos1Refusal);
}

TEST_CASE(
    "NemoChonk FromModelDir refuses a params.json whose layer names are "
    "not Megatron") {
  // The production entry point on the refusal that Mistral's vLLM fork makes
  // too (configs/mistral.py:520-521): a params.json whose
  // layer_naming_convention is not "megatron" stops in the parser.
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("nemochonk-w1-naming-convention-refusal-" + std::to_string(vllm_test::ProcessId()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  json mutated = LoadJson(FixturePath("params.json"));
  mutated["layer_naming_convention"] = "llama";
  {
    std::ofstream out(dir / "params.json");
    REQUIRE(out);
    out << mutated;
  }
  vllm::entrypoints::EngineParams params;
  std::string thrown;
  try {
    (void)vllm::entrypoints::LoadedEngine::FromModelDir(dir.string(), params);
  } catch (const std::exception& e) {
    thrown = e.what();
  }
  std::filesystem::remove_all(dir);
  CHECK(thrown == kLayerNamingConventionRefusal);
}

TEST_CASE(
    "NemoChonk FromModelDir refuses a params.json whose FFN is not the "
    "squared ReLU") {
  // The production entry point on the refusal that Mistral's vLLM fork makes
  // too (configs/mistral.py:520-521): a params.json whose ffn_type is not
  // "squared_relu" stops in the parser.
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("nemochonk-w1-ffn-type-refusal-" + std::to_string(vllm_test::ProcessId()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  json mutated = LoadJson(FixturePath("params.json"));
  mutated["ffn_type"] = "gelu";
  {
    std::ofstream out(dir / "params.json");
    REQUIRE(out);
    out << mutated;
  }
  vllm::entrypoints::EngineParams params;
  std::string thrown;
  try {
    (void)vllm::entrypoints::LoadedEngine::FromModelDir(dir.string(), params);
  } catch (const std::exception& e) {
    thrown = e.what();
  }
  std::filesystem::remove_all(dir);
  CHECK(thrown == kFfnTypeRefusal);
}

TEST_CASE(
    "NemoChonk FromModelDir refuses a params.json whose renorm strategy is "
    "WEIGHTS") {
  // The production entry point on a refusal that Mistral's vLLM fork does not
  // make: the fork maps WEIGHTS to softmax scoring (configs/mistral.py:589-596)
  // and this CPU forward implements the normalized sigmoid path only. A
  // params.json whose moe.renorm_strategy is "WEIGHTS" stops in the parser.
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("nemochonk-w1-renorm-strategy-refusal-" + std::to_string(vllm_test::ProcessId()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  json mutated = LoadJson(FixturePath("params.json"));
  mutated["moe"]["renorm_strategy"] = "WEIGHTS";
  {
    std::ofstream out(dir / "params.json");
    REQUIRE(out);
    out << mutated;
  }
  vllm::entrypoints::EngineParams params;
  std::string thrown;
  try {
    (void)vllm::entrypoints::LoadedEngine::FromModelDir(dir.string(), params);
  } catch (const std::exception& e) {
    thrown = e.what();
  }
  std::filesystem::remove_all(dir);
  CHECK(thrown == kRenormWeightsRefusal);
}

TEST_CASE(
    "NemoChonk FromModelDir refuses a params.json whose router bias space is "
    "not a fork value") {
  // The W5 config-parity pass (fork @ 16916ca8): the fork's
  // RouterBiasSpace is Literal["logit", "score"] (nvidia/moe.py:46); a third
  // value used to fall into the router's logit branch silently. A params.json
  // whose moe.router_bias_space is neither stops in the parser.
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("nemochonk-w5-bias-space-refusal-" + std::to_string(vllm_test::ProcessId()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  json mutated = LoadJson(FixturePath("params.json"));
  mutated["moe"]["router_bias_space"] = "hidden";
  {
    std::ofstream out(dir / "params.json");
    REQUIRE(out);
    out << mutated;
  }
  vllm::entrypoints::EngineParams params;
  std::string thrown;
  try {
    (void)vllm::entrypoints::LoadedEngine::FromModelDir(dir.string(), params);
  } catch (const std::exception& e) {
    thrown = e.what();
  }
  std::filesystem::remove_all(dir);
  CHECK(thrown == kRouterBiasSpaceRefusal);
}

TEST_CASE(
    "NemoChonk FromModelDir refuses a params.json whose experts fake-quant is "
    "not the read arm") {
  // The W5 config-parity pass: the routed-expert arm reads MXFP4 packed
  // weights with E8M0 weight_scale sidecars only; another declared value would
  // still reach the MXFP4 decoder and be misread, so the parser refuses before
  // any shard opens.
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("nemochonk-w5-fake-quant-refusal-" + std::to_string(vllm_test::ProcessId()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  json mutated = LoadJson(FixturePath("params.json"));
  mutated["moe"]["experts_fake_quant"] = "mxfp8";
  {
    std::ofstream out(dir / "params.json");
    REQUIRE(out);
    out << mutated;
  }
  vllm::entrypoints::EngineParams params;
  std::string thrown;
  try {
    (void)vllm::entrypoints::LoadedEngine::FromModelDir(dir.string(), params);
  } catch (const std::exception& e) {
    thrown = e.what();
  }
  std::filesystem::remove_all(dir);
  CHECK(thrown == kExpertsFakeQuantRefusal);
}

TEST_CASE(
    "NemoChonk FromModelDir refuses a params.json with grouped MoE routing") {
  // The W5 config-parity pass: the fork maps num_expert_groups -> n_group and
  // num_expert_groups_per_tok -> topk_group (configs/mistral.py:585-586) and
  // routes the grouped top-k; the NemoChonk router implements single-group
  // top-k only, so any other value is an unimplemented arm and refuses BY
  // NAME instead of being silently ignored.
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("nemochonk-w5-grouped-routing-refusal-" + std::to_string(vllm_test::ProcessId()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  json mutated = LoadJson(FixturePath("params.json"));
  mutated["moe"]["num_expert_groups"] = 4;
  mutated["moe"]["num_expert_groups_per_tok"] = 2;
  {
    std::ofstream out(dir / "params.json");
    REQUIRE(out);
    out << mutated;
  }
  vllm::entrypoints::EngineParams params;
  std::string thrown;
  try {
    (void)vllm::entrypoints::LoadedEngine::FromModelDir(dir.string(), params);
  } catch (const std::exception& e) {
    thrown = e.what();
  }
  std::filesystem::remove_all(dir);
  CHECK(thrown.find("moe.num_expert_groups must be 1 for NemoChonk (got 4)") !=
        std::string::npos);
  CHECK(thrown.find("configs/mistral.py:585-586") != std::string::npos);
}

TEST_CASE("NemoChonk published-index census matches the parsed config") {
  const json fixture = LoadJson(FixturePath("nemochonk-index-census.json"));
  const std::vector<std::string> names = ExpandIndex(fixture);
  CHECK(static_cast<int64_t>(names.size()) ==
        fixture.at("tensor_count").get<int64_t>());

  const NemoChonkCensus census = vllm::CensusNemoChonk(names);
  CHECK(static_cast<int64_t>(names.size()) == 60861);
  CHECK(census.Total() == 60861);
  CHECK(census.unknown.empty());
  for (const auto& entry : fixture.at("class_counts").items()) {
    const NemoChonkTensorClass tensor_class = ClassNamed(entry.key());
    INFO("class ", entry.key());
    CHECK(census.Count(tensor_class) == entry.value().get<int64_t>());
  }
  CHECK(static_cast<int64_t>(census.populated_layer_indices.size()) == 44);
  CHECK(static_cast<int64_t>(census.gdp_layers.size()) == 32);
  CHECK(static_cast<int64_t>(census.dsa_indexer_layers.size()) == 8);
  CHECK(static_cast<int64_t>(census.moe_layers.size()) == 28);
  CHECK(static_cast<int64_t>(census.dense_ffn_layers.size()) == 4);
  CHECK(census.Count(NemoChonkTensorClass::kMoeExperts) == 28 * 512 * 4);
  CHECK(census.Count(NemoChonkTensorClass::kMtpExpert) == 512 * 4);

  const NemoChonkConfig config = PinnedConfig();
  CHECK_NOTHROW(vllm::ValidateNemoChonkCensus(config, census));
}

TEST_CASE("NemoChonk census validation fails when a count class is wrong") {
  const NemoChonkConfig config = PinnedConfig();
  // One layer's expert tensors are dropped: the MoE layer set shrinks and the
  // expert total no longer equals moe_layers * num_experts * 4.
  std::vector<std::string> names;
  for (int64_t layer = 0; layer < 28; ++layer) {
    for (int64_t e = 0; e < 512; ++e) {
      for (const char* suffix : {"w1.weight", "w1.weight_scale", "w2.weight",
                                 "w2.weight_scale"}) {
        if (layer == 0) continue;
        names.push_back("layers." + std::to_string(layer) +
                        ".experts." + std::to_string(e) + "." + suffix);
      }
    }
  }
  const NemoChonkCensus mutated = vllm::CensusNemoChonk(names);
  CHECK_THROWS_AS(vllm::ValidateNemoChonkCensus(config, mutated),
                  std::runtime_error);
}

// ─── W8: the MTP group's parse and the fork's refusals ─────────────────────

TEST_CASE("NemoChonk mtp group: the draft config parses and the fork's "
          "refusals fire by name") {
  // The W8 wave's config half (spec cases 1): the pinned mtp group parses
  // with the fork's field map (configs/mistral.py:849-963), and every field
  // the fork validates that a future checkpoint could set to an unsupported
  // value is refused BY NAME.
  const json pinned = LoadJson(FixturePath("params.json"));
  CHECK_NOTHROW(PinnedConfig());
  const NemoChonkConfig config = PinnedConfig();
  CHECK(config.mtp.n_layers == 1);
  CHECK(config.mtp.depth == 3);
  CHECK(config.mtp.norm_strategy == "megatron");
  CHECK(config.mtp.shortcut_moe);
  CHECK(config.mtp.is_moe);
  CHECK(config.mtp.dsa.topk == 2048);
  CHECK(config.mtp.dsa.n_heads == 4);
  CHECK(config.mtp.dsa.head_dim == 128);
  CHECK(config.mtp.dsa.fp8_indexer);
  CHECK_FALSE(config.mtp.dsa.fp8_kv_cache);

  SUBCASE("mtp.dspark set is refused (the sequential path only)") {
    json mutated = pinned;
    mutated["mtp"]["dspark"] = {{"n_layers", 1}};
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated),
                         doctest::Contains("dspark"), std::runtime_error);
  }
  SUBCASE("mtp.index_share_for_mtp_iteration is refused") {
    json mutated = pinned;
    mutated["mtp"]["index_share_for_mtp_iteration"] = true;
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated),
                         doctest::Contains("index_share_for_mtp_iteration"),
                         std::runtime_error);
  }
  SUBCASE("mtp.norm_strategy outside {eagle, megatron} is refused") {
    json mutated = pinned;
    mutated["mtp"]["norm_strategy"] = "conv";
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated),
                         doctest::Contains("norm_strategy"), std::runtime_error);
  }
  SUBCASE("mtp.dsa.sharing is refused (every draft layer carries its own indexer)") {
    json mutated = pinned;
    mutated["mtp"]["dsa"]["sharing"] = "full";
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated),
                         doctest::Contains("mtp.dsa.sharing"), std::runtime_error);
  }
  SUBCASE("mtp.is_moe false refuses the dense ClampedReLU2 draft arm by name") {
    json mutated = pinned;
    mutated["mtp"]["is_moe"] = false;
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated),
                         doctest::Contains("ClampedReLU2"), std::runtime_error);
  }
  SUBCASE("mtp.n_layers 0 and mtp.depth 0 are refused") {
    json mutated = pinned;
    mutated["mtp"]["n_layers"] = 0;
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated),
                         doctest::Contains("mtp.n_layers"), std::runtime_error);
    json mutated2 = pinned;
    mutated2["mtp"]["depth"] = 0;
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated2),
                         doctest::Contains("mtp.depth"), std::runtime_error);
  }
  SUBCASE("a missing mtp block is refused (the fork's own ValueError)") {
    json mutated = pinned;
    mutated.erase("mtp");
    CHECK_THROWS_WITH_AS(vllm::ParseNemoChonkParamsJson(mutated),
                         doctest::Contains("'mtp'"), std::runtime_error);
  }
}
