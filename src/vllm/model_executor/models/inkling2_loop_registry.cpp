// `inkling2_loop` registry TU — NEW-CANDIDATE-PORTS W1. Self-registers
// "Inkling2LoopForConditionalGeneration" via REGISTER_VLLM_MODEL, mirroring
// olala_registry.cpp:35-191. No shared-array edit; the two arch-list tests
// derive their expected names from the registry.
#include "vllm/model_executor/models/model_registry.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vllm/model_executor/models/inkling2_loop.h"
#include "vllm/model_executor/models/inkling2_loop_paged.h"
#include "vllm/model_executor/models/qwen3_5.h"  // ForwardLogits
#include "vllm/v1/kv_cache_interface.h"
#include "vt/dtype.h"

namespace vllm {
namespace {

inline constexpr ModelInfo kInkling2LoopInfo{
    .is_text_generation_model = true,
    .is_pooling_model = false,
    .is_hybrid = true,
    .has_inner_state = true,  // the per-slot short-conv state
    .supports_multimodal = false,
    .score_type = "bi-encoder",
};

class Inkling2LoopLoadedModel final : public LoadedModel {
 public:
  Inkling2LoopLoadedModel(const ModelRegistration& registration,
                          Inkling2LoopWeights weights)
      : LoadedModel(registration), weights_(std::move(weights)) {}
  const Inkling2LoopWeights& weights() const { return weights_; }

 private:
  Inkling2LoopWeights weights_;
};

void ParseInkling2LoopConfig(const HfConfig& config) {
  const Inkling2LoopParams p = ParseInkling2LoopParams(config);
  VT_CHECK(p.hidden > 0 && p.layers > 0 && p.vocab > 0 && p.vocab_padded >= p.vocab,
           "inkling2_loop: hidden/layers/vocab geometry must be positive");
  VT_CHECK(p.head_dim > 0 && p.kv_heads[0] > 0 && p.heads[0] > 0,
           "inkling2_loop: attention head geometry must be positive");
  VT_CHECK(p.experts > 0 && p.topk > 0 && p.topk <= p.experts &&
               p.expert_ff > 0,
           "inkling2_loop: MoE geometry must be positive");
  VT_CHECK(p.n_slots > p.layers && p.shortconv >= 2 && p.block_size > 0,
           "inkling2_loop: loop and short-conv geometry must be positive");
}

std::unique_ptr<LoadedModel> LoadInkling2LoopForConditionalGeneration(
    const ModelRegistration& registration, const HfConfig& config,
    const ModelSource& source) {
  if (source.kind != ModelSource::Kind::kGguf || source.gguf == nullptr) {
    throw std::runtime_error(
        "inkling2_loop: the safetensors (HF) arm is not ported and refuses BY "
        "NAME — owed to NEW-CANDIDATE-PORTS (the HF name map against "
        "Inkling2LoopForCausalLM). Load a mainline-layout GGUF from "
        "unsloth/Inkling-2-Mini-GGUF/Mainline_Support; the root fork-layout "
        "arms are a different layout and refuse by name.");
  }
  return std::make_unique<Inkling2LoopLoadedModel>(
      registration, LoadInkling2LoopGgufWeights(*source.gguf, config));
}

void PrepareInkling2LoopForConditionalGeneration(LoadedModel& model,
                                                 const HfConfig& config,
                                                 vt::Queue& queue) {
  (void)model;
  (void)config;
  (void)queue;
}

ForwardLogits ForwardInkling2LoopForConditionalGeneration(
    LoadedModel& model, const ModelForwardInput& input) {
  auto& lm = ModelAs<Inkling2LoopLoadedModel>(
      model, "Inkling2LoopForConditionalGeneration");
  if (!input.attn_kv.empty() && !input.gdn_state.empty())
    return Inkling2LoopPagedForward(lm.weights(),
                                    ParseInkling2LoopParams(input.config), input);
  VT_CHECK(false,
           "inkling2_loop: engine decode runs through the paged forward with "
           "runner-allocated KV and short-conv caches; direct forward calls "
           "without them are not a supported path (the block host operand is "
           "not a ModelRegistry seam)");
}

v1::KVCacheConfig MakeInkling2LoopKVCache(const HfConfig& config,
                                          int block_size, int num_blocks) {
  const Inkling2LoopParams p = ParseInkling2LoopParams(config);
  // f32, NOT ResolveKvCacheDType(): the exact gate is against llama.cpp's f32
  // K/V and f32 short-conv state. A bf16 or fp8 cache would round the logits'
  // inputs and buy a plausible near-tie drift into the production path. This
  // is the annotated f32 exception AGENTS.md asks for on model-path buffers.
  const vt::DType kv_dtype = vt::DType::kF32;
  v1::KVCacheConfig kv;
  kv.num_blocks = num_blocks;

  // The runner resolves `.layers.<N>.` to an in-range physical layer and
  // REFUSES to name a layer in both groups. This model has 24 physical layers
  // and 48 loop cache slots, so one page cannot be published per slot. Instead
  // ONE attention cache (owned by layer 0) carries all 24*3 slot head planes,
  // and ONE recurrent state row (owned by layer 1) carries all 24*3 channel
  // blocks. The forward derives (physical layer, pass) → (head plane, channel
  // block); the single block table addresses both.
  const int64_t channels =
      2 * (p.kv_heads[0] * p.head_dim) + 2 * p.hidden;
  kv.kv_cache_groups.emplace_back(
      std::vector<std::string>{Inkling2LoopKvName(0)},
      std::make_shared<v1::SlidingWindowSpec>(
          block_size, static_cast<int>(p.layers * p.passes * p.kv_heads[0]),
          static_cast<int>(p.head_dim), kv_dtype, static_cast<int>(p.n_swa)));
  kv.kv_cache_groups.emplace_back(
      std::vector<std::string>{Inkling2LoopConvName(1)},
      std::make_shared<v1::MambaSpec>(
          block_size,
          std::vector<std::vector<int64_t>>{
              // [packed-slot, tap, channel]: each slot's last shortconv-1
              // inputs are contiguous with channel stride, as the host op reads
              {p.layers * p.passes, p.shortconv - 1, channels},  // conv history
              {1, 1}},  // temporal placeholder: the runner requires >= 2 states
          std::vector<vt::DType>{vt::DType::kF32, vt::DType::kF32}));
  return kv;
}

const ModelFactory kInkling2LoopFactory{
    .parse_config = &ParseInkling2LoopConfig,
    .load_weights = &LoadInkling2LoopForConditionalGeneration,
    .prepare = &PrepareInkling2LoopForConditionalGeneration,
    .forward = &ForwardInkling2LoopForConditionalGeneration,
    .make_kv_cache = &MakeInkling2LoopKVCache,
    .is_dense_model = false,
    .consumes_multi_kv = true,
};

}  // namespace

REGISTER_VLLM_MODEL(inkling2_loop, "Inkling2LoopForConditionalGeneration",
                    kInkling2LoopFactory, kInkling2LoopInfo)

}  // namespace vllm
