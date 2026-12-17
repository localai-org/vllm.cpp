// NemoChonk (`NemoChonkForCausalLM`) registry TU - NEW-CANDIDATE-PORTS W0.
// Self-registers the architecture via REGISTER_VLLM_MODEL (one in-TU line,
// ZERO shared-array edit), mirroring mistral_registry.cpp / olala_registry.cpp.
//
// W0 owns the parse and the refusal only. The factory's weight loader refuses
// the Mistral-native consolidated safetensors layout BY NAME, and the forward
// refuses by name too; the production FromModelDir path refuses at the forward
// boundary before any shard is opened, so both factory legs are staged behind
// that boundary (recorded under `## Owed` in the W0 spec).
//
// Reference: mistral/Mistral5-NemoChonk-Preview @ 16916ca8
// (vllm/models/mistral/mistral_large5/nvidia/model.py).
#include "vllm/model_executor/models/model_registry.h"

#include <memory>
#include <stdexcept>
#include <string>

#include "vllm/model_executor/models/nemochonk.h"
#include "vllm/model_executor/models/qwen3_5.h"  // ForwardLogits (shared carrier)
#include "vllm/v1/kv_cache_interface.h"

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

void ParseNemoChonkForCausalLMConfig(const HfConfig& config) {
  // Every invariant is validated by ParseNemoChonkParamsJson before
  // NemoChonkHfConfig is built; this hook is the family's seam, like
  // ParseMistralForCausalLMConfig.
  if (!IsNemoChonkConfig(config)) {
    throw std::runtime_error(
        "NemoChonk: parse_config reached a config that is not NemoChonk");
  }
}

std::unique_ptr<LoadedModel> LoadNemoChonkForCausalLM(
    const ModelRegistration& registration, const HfConfig& config,
    const ModelSource& source) {
  (void)registration;
  (void)config;
  (void)source;
  throw std::runtime_error(NemoChonkWeightsRefusal());
}

void PrepareNemoChonkForCausalLM(LoadedModel& model, const HfConfig& config,
                                 vt::Queue& queue) {
  (void)model;
  (void)config;
  (void)queue;
}

ForwardLogits ForwardNemoChonkForCausalLM(LoadedModel& model,
                                          const ModelForwardInput& input) {
  (void)model;
  (void)input;
  // The REFUSE-by-name shape the runner-routing classifier recognizes: this
  // forward decodes nothing until the W1+ waves land.
  VT_CHECK(false, NemoChonkForwardRefusal());
}

v1::KVCacheConfig MakeNemoChonkForCausalLMKVCache(const HfConfig& config,
                                                  int block_size,
                                                  int num_blocks) {
  (void)config;
  (void)block_size;
  (void)num_blocks;
  throw std::runtime_error(
      "NemoChonk (Mistral 5 Nano): the KV-cache spec is owed to row "
      "NEW-CANDIDATE-PORTS (issue ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN); "
      "W0 parses and refuses only.");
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

REGISTER_VLLM_MODEL(nemochonk, "NemoChonkForCausalLM", kNemoChonkFactory,
                    kNemoChonkInfo)

}  // namespace vllm
