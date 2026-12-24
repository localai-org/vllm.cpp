// NemoChonk (`NemoChonkForCausalLM`) registry TU - NEW-CANDIDATE-PORTS.
// Self-registers the architecture via REGISTER_VLLM_MODEL (one in-TU line,
// ZERO shared-array edit), mirroring mistral_registry.cpp / olala_registry.cpp.
//
// W0 owned the parse and the refusal. W1 owns the text-only CPU forward
// (nemochonk_forward.h) and the consolidated safetensors loader
// (nemochonk_weights.h). The forward still refuses the 8 DSA sublayers, MTP and
// the vision tower BY NAME; paged KV and decode are owed.
//
// Reference: mistral/Mistral5-NemoChonk-Preview @ 16916ca8
// (vllm/models/mistral/mistral_large5/nvidia/model.py).
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vllm/model_executor/models/model_registry.h"
#include "vllm/model_executor/models/nemochonk.h"
#include "vllm/model_executor/models/nemochonk_forward.h"
#include "vllm/model_executor/models/nemochonk_weights.h"
#include "vllm/model_executor/models/qwen3_5.h"         // ForwardLogits
#include "vllm/model_executor/models/qwen3_5_common.h"  // HostLogits
#include "vllm/v1/kv_cache_interface.h"
#include "vt/device.h"  // DeviceType / DeviceTypeName (the device dispatch)

namespace vllm {
namespace {

// registry.py _ModelInfo for the Mistral 5 family: text generation, hybrid
// (GDP linear mixers interleaved with full/DSA attention), inner state (the GDP
// recurrence), and multimodal only through the separate wrapper this row does
// not register.
inline constexpr ModelInfo kNemoChonkInfo{
    .is_text_generation_model = true,
    .is_pooling_model = false,
    .is_hybrid = true,
    .has_inner_state = true,
    .supports_multimodal = false,
    .score_type = "bi-encoder",
};

class NemoChonkLoadedModel final : public LoadedModel {
 public:
  NemoChonkLoadedModel(const ModelRegistration& registration, NemoChonkConfig config,
                       NemoChonkHostWeights weights)
      : LoadedModel(registration), config_(std::move(config)), weights_(std::move(weights)) {}
  const NemoChonkConfig& config() const { return config_; }
  const NemoChonkHostWeights& weights() const { return weights_; }

 private:
  NemoChonkConfig config_;
  NemoChonkHostWeights weights_;
};

void ParseNemoChonkForCausalLMConfig(const HfConfig& config) {
  // Every invariant is validated by ParseNemoChonkParamsJson before
  // NemoChonkHfConfig is built; this hook is the family's seam, like
  // ParseMistralForCausalLMConfig.
  if (!IsNemoChonkConfig(config)) {
    throw std::runtime_error("NemoChonk: parse_config reached a config that is not NemoChonk");
  }
}

std::unique_ptr<LoadedModel> LoadNemoChonkForCausalLM(const ModelRegistration& registration,
                                                      const HfConfig& config,
                                                      const ModelSource& source) {
  if (source.kind != ModelSource::Kind::kSafetensors || source.safetensors == nullptr) {
    throw std::runtime_error(
        "NemoChonk (Mistral 5 Nano): only the consolidated safetensors arm is "
        "read in W1; the GGUF arm is not ported. Owed to row "
        "NEW-CANDIDATE-PORTS (issue "
        "ISSUE-LOCAL-01MA3MHP2TKAS0MR48QRSSS2Q1).");
  }
  NemoChonkConfig parsed = ParseNemoChonkParamsJson(config.raw);
  NemoChonkHostWeights weights = LoadNemoChonkSafetensors(parsed, *source.safetensors);
  return std::make_unique<NemoChonkLoadedModel>(registration, std::move(parsed),
                                                std::move(weights));
}

void PrepareNemoChonkForCausalLM(LoadedModel& model, const HfConfig& config, vt::Queue& queue) {
  (void)model;
  (void)config;
  (void)queue;
}

ForwardLogits ForwardNemoChonkForCausalLM(LoadedModel& model, const ModelForwardInput& input) {
  auto& nemochonk = ModelAs<NemoChonkLoadedModel>(model, "NemoChonkForCausalLM");
  // W1 is the host PREFILL of one sequence. Paged KV and incremental decode are
  // owed, and the engine supplies caches on every step, so a cache-driven call
  // is refused by name rather than silently recomputing a wrong state.
  VT_CHECK(input.attn_kv.empty() && input.gdn_state.empty(),
           "NemoChonk (Mistral 5 Nano): W1 is the host prefill; paged KV and "
           "decode are owed to row NEW-CANDIDATE-PORTS (issue "
           "ISSUE-LOCAL-01MA3MHP2TKAS0MR48QRSSS2Q1).");
  const NemoChonkConfig& config = nemochonk.config();
  // The device dispatch, in the ForwardKolibri1ForCausalLM shape
  // (kolibri1_registry.cpp:464): the CPU row owns the CPU arm unchanged; every
  // other device is refused by name HERE, before any model code runs, instead
  // of silently executing the host arm on a device queue. The Tenstorrent arm
  // is the W4 forward-entry wave (issue ISSUE-LOCAL-01MAK08TZ29YB9WWFA6PJFCCQP)
  // and is refused until it lands.
  switch (input.queue.device.type) {
    case vt::DeviceType::kCPU:
      break;
    case vt::DeviceType::kTENSTORRENT:
      throw std::runtime_error(
          "NemoChonk (Mistral 5 Nano): the Tenstorrent forward arm is not "
          "implemented yet; refused by name rather than running the host arm "
          "on a device queue. Owed to row NEW-CANDIDATE-PORTS (issue "
          "ISSUE-LOCAL-01MAK08TZ29YB9WWFA6PJFCCQP, spec "
          ".agents/specs/nemochonk-nano-tt-w4-forward.md).");
    default:
      throw std::runtime_error(
          std::string("NemoChonkForCausalLM: the ") +
          vt::DeviceTypeName(input.queue.device.type) +
          " forward arm is not implemented. The landed arm is the CPU row "
          "(spec .agents/specs/nemochonk-nano-w1-cpu-text-forward.md); the " +
          vt::DeviceTypeName(input.queue.device.type) +
          " arm is a separate owed row.");
  }
  const std::vector<float> logits = NemoChonkForward(config, nemochonk.weights(), input.token_ids);

  // Gather the requested rows (all when the runner asks for none).
  const int64_t vocab = config.vocab_size;
  const int64_t tokens = static_cast<int64_t>(input.token_ids.size());
  std::vector<int64_t> rows;
  if (input.logits_indices.empty()) {
    rows.resize(static_cast<size_t>(tokens));
    for (int64_t i = 0; i < tokens; ++i) rows[static_cast<size_t>(i)] = i;
  } else {
    for (int32_t index : input.logits_indices) {
      VT_CHECK(index >= 0 && index < tokens, "NemoChonk forward: logits index out of range");
      rows.push_back(index);
    }
  }
  std::vector<float> gathered;
  gathered.reserve(rows.size() * static_cast<size_t>(vocab));
  for (int64_t row : rows) {
    gathered.insert(gathered.end(), logits.begin() + row * vocab,
                    logits.begin() + (row + 1) * vocab);
  }
  return HostLogits(std::move(gathered), vocab);
}

v1::KVCacheConfig MakeNemoChonkForCausalLMKVCache(const HfConfig& config, int block_size,
                                                  int num_blocks) {
  (void)config;
  (void)block_size;
  (void)num_blocks;
  // The GDP recurrence state and the DSA/KV paging are owed; W1 allocates no
  // cache so no engine step can reach a half-paged forward.
  throw std::runtime_error(
      "NemoChonk (Mistral 5 Nano): the KV-cache spec is owed to row "
      "NEW-CANDIDATE-PORTS (issue "
      "ISSUE-LOCAL-01MA3MHP2TKAS0MR48QRSSS2Q1); W1 is the host prefill only.");
}

const ModelFactory kNemoChonkFactory{
    .parse_config = &ParseNemoChonkForCausalLMConfig,
    .load_weights = &LoadNemoChonkForCausalLM,
    .prepare = &PrepareNemoChonkForCausalLM,
    .forward = &ForwardNemoChonkForCausalLM,
    .make_kv_cache = &MakeNemoChonkForCausalLMKVCache,
    .is_dense_model = false,
    .consumes_multi_kv = true,
};

}  // namespace

REGISTER_VLLM_MODEL(nemochonk, "NemoChonkForCausalLM", kNemoChonkFactory, kNemoChonkInfo)

}  // namespace vllm
