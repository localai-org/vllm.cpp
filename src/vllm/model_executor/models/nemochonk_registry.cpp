// NemoChonk (`NemoChonkForCausalLM`) registry TU - NEW-CANDIDATE-PORTS.
// Self-registers the architecture via REGISTER_VLLM_MODEL (one in-TU line,
// ZERO shared-array edit), mirroring mistral_registry.cpp / olala_registry.cpp.
//
// W0 owned the parse and the refusal. W1 owns the text-only CPU forward
// (nemochonk_forward.h) and the consolidated safetensors loader
// (nemochonk_weights.h). The CPU row serves DSA sublayers (the W7 wave, issue
// ISSUE-LOCAL-01MAV792681SC19NE742PQRC1T); the TT row refuses them BY NAME
// until its stage-2 device gates. MTP and the vision tower stay refused by
// name; paged KV and incremental decode are owed.
//
// Reference: mistral/Mistral5-NemoChonk-Preview @ 16916ca8
// (vllm/models/mistral/mistral_large5/nvidia/model.py).
#include <chrono>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vllm/model_executor/models/model_registry.h"
#include "vllm/model_executor/models/nemochonk.h"
#include "vllm/model_executor/models/nemochonk_forward.h"
#include "vllm/model_executor/models/nemochonk_mtp.h"
#include "vllm/model_executor/models/nemochonk_weights.h"
#include "vllm/model_executor/models/nemochonk_tt_forward.h"
#include "vllm/model_executor/models/qwen3_5.h"         // ForwardLogits + PagedKvCache
#include "vllm/model_executor/models/qwen3_5_common.h"  // HostLogits
#include "vllm/model_executor/models/qwen3_5_mtp.h"     // Qwen3_5MTPHiddenStates (the tap carrier)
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

  // The W8 MTP draft (the qwen3_5 AttachMtp shape): the draft head is loaded
  // from the SAME shards the target load read and attached explicitly - the
  // mirror of "loaders intentionally do not call this: vLLM loads the draft
  // only when speculative decoding is enabled" (qwen3_5_mtp.h:82-84). A load
  // without the attach is byte-identical to W5-W8: no MTP name moves bucket.
  void AttachMtpDraft(NemoChonkMtpWeights mtp) { mtp_ = std::move(mtp); }
  const NemoChonkMtpWeights* mtp_weights() const { return mtp_ ? &*mtp_ : nullptr; }

 private:
  NemoChonkConfig config_;
  NemoChonkHostWeights weights_;
  std::optional<NemoChonkMtpWeights> mtp_;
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
  // The W6 residency split (issue ISSUE-LOCAL-01MASV05W0Y4ZMSQPRD3NG4ZNZ): a
  // load whose engine-selected queue is TENSTORRENT and whose shards are
  // OWNED defers the routed experts - the returned weights carry the
  // `load_layer_experts` closure (holding the shard keepalive) and
  // ForwardNemoChonkTT streams one block's experts per layer, so the real
  // 95B checkpoint's ~361 GB of f32 experts never coexist on this host. The
  // borrowed form cannot defer (nothing keeps the mmap alive past this
  // call), and every other shape - the CPU arm's policy first - materializes
  // eagerly, byte-identical to W5. This mirrors the Qwen3.5
  // `shards_owner`-gated deferral (qwen3_5_weights.h:1473).
  const bool tt_load_queue = source.load_queue != nullptr &&
                             source.load_queue->device.type == vt::DeviceType::kTENSTORRENT;
  NemoChonkHostWeights weights =
      LoadNemoChonkSafetensors(parsed, *source.safetensors,
                               tt_load_queue ? source.safetensors_owned : nullptr);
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
  // (kolibri1_registry.cpp:464): the CPU row owns the CPU arm UNCHANGED (the
  // W1 host forward, byte-for-byte); the Tenstorrent arm is the W4
  // forward-entry wave (nemochonk_tt_forward.cpp, the W3 GDP recipe extended
  // to the whole model); every other device is refused by name HERE, before
  // any model code runs, instead of silently executing the host arm on a
  // device queue.
  std::vector<float> logits;
  switch (input.queue.device.type) {
    case vt::DeviceType::kCPU: {
      // The W7 CPU lift: the CPU row walks DSA (`*`) blocks (the indexer +
      // sparse MQA in NemoChonkForward); the refusal below is the TT row's.
      // The SPEC-MTP I5d-pre hidden tap: when the verify step asks for it, the
      // post-final-norm hidden rides back beside byte-identical logits (the
      // same body NemoChonkForwardHidden publishes; the lm_head is the same
      // NemoChonkLinear the logits form ends with). Every other call is
      // unchanged, and Models-other-than-Qwen3.5-ignore-this-field no longer
      // names NemoChonk.
      if (input.hidden_tap != nullptr) {
        std::vector<float> hidden =
            NemoChonkForwardHidden(config, nemochonk.weights(), input.token_ids);
        const int64_t tap_tokens = static_cast<int64_t>(input.token_ids.size());
        std::vector<float> tapped(static_cast<size_t>(tap_tokens * config.vocab_size));
        NemoChonkLinear(hidden.data(), nemochonk.weights().output.data(), tapped.data(),
                        tap_tokens, config.dim, config.vocab_size);
        auto storage = std::make_shared<std::vector<float>>(std::move(hidden));
        input.hidden_tap->storage = storage;
        input.hidden_tap->tensor = vt::Tensor();
        input.hidden_tap->tensor.data = storage->data();
        input.hidden_tap->tensor.dtype = vt::DType::kF32;
        input.hidden_tap->tensor.device = vt::Device{vt::DeviceType::kCPU, 0};
        input.hidden_tap->tensor.rank = 2;
        input.hidden_tap->tensor.shape[0] = tap_tokens;
        input.hidden_tap->tensor.shape[1] = config.dim;
        input.hidden_tap->tensor.stride[0] = config.dim;
        input.hidden_tap->tensor.stride[1] = 1;
        logits = std::move(tapped);
      } else {
        logits = NemoChonkForward(config, nemochonk.weights(), input.token_ids);
      }
      break;
    }
    case vt::DeviceType::kTENSTORRENT: {
      // THE DECODE CLASSIFICATION (W9 stage 3, spec
      // nemochonk-nano-tt-w9-device-fp8): the fork's consumer split reads its
      // engine metadata (sparse_mqa.py:585-592, attn_metadata.prefill /
      // num_fp8_tokens); ours reads the same classification shape the
      // registry input already carries — num_computed_tokens_cpu, upstream's
      // "tokens computed before this step" field. The step's decode queries
      // are the tokens AFTER that mark; W1 is the single-sequence forward, so
      // a batched metadata is refused by name. Absent metadata — every
      // existing caller — is the pure prefill (0), byte-identical. The CPU
      // dispatch below stays untouched: the CPU arm's one consumer serves
      // every query, and it is the arm the parity gate holds on.
      int64_t decode_query_count = 0;
      const size_t n_reqs = input.attn_meta.num_computed_tokens_cpu.size();
      VT_CHECK(n_reqs <= 1,
               "NemoChonkForCausalLM: the TT arm's decode classification "
               "(attn_meta.num_computed_tokens_cpu) is the single-sequence "
               "W1 forward's — one request; a batched metadata is refused by "
               "name rather than silently mis-sliced");
      if (n_reqs == 1) {
        const int64_t computed =
            input.attn_meta.num_computed_tokens_cpu.front();
        const int64_t step_tokens =
            static_cast<int64_t>(input.token_ids.size());
        VT_CHECK(computed >= 0 && computed <= step_tokens,
                 "NemoChonkForCausalLM: num_computed_tokens_cpu entry " +
                     std::to_string(computed) + " out of range for " +
                     std::to_string(step_tokens) + " step tokens");
        decode_query_count = step_tokens - computed;
      }
      logits = ForwardNemoChonkTT(config, nemochonk.weights(), input.token_ids,
                                  input.queue, decode_query_count);
      break;
    }
    default:
      throw std::runtime_error(
          std::string("NemoChonkForCausalLM: the ") +
          vt::DeviceTypeName(input.queue.device.type) +
          " forward arm is not implemented. The landed arms are the CPU row "
          "(spec .agents/specs/nemochonk-nano-w1-cpu-text-forward.md) and the "
          "Tenstorrent arm (spec "
          ".agents/specs/nemochonk-nano-tt-w4-forward.md); the " +
          vt::DeviceTypeName(input.queue.device.type) +
          " arm is a separate owed row.");
  }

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

// The wall-clock helper the MTP decode counters read (steady_clock; the
// throughput axis is a recorded measurement, not a gate here).
double SecondsSinceSteady(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

// ─── the W8 MTP decode loop over the registered model. External linkage (the
// nemochonk_mtp.h seam; the reachability entry the gate drives), defined in
// this TU because ModelAs<NemoChonkLoadedModel> needs the concrete type, which
// is file-local.

void AttachNemoChonkMtpDraft(LoadedModel& model, const NemoChonkConfig& config,
                             const std::vector<SafetensorsFile>& shards,
                             std::shared_ptr<const std::vector<SafetensorsFile>> shards_owner) {
  auto& nemochonk = ModelAs<NemoChonkLoadedModel>(model, "NemoChonkForCausalLM");
  VT_CHECK(!nemochonk.mtp_weights(),
           "NemoChonk MTP: the draft head is already attached");
  nemochonk.AttachMtpDraft(
      shards_owner ? LoadNemoChonkMtpSafetensors(config, shards, shards_owner)
                   : LoadNemoChonkMtpSafetensors(config, shards, nullptr));
}

NemoChonkMtpDecodeResult NemoChonkMtpDecode(LoadedModel& model, const HfConfig& hf,
                                            vt::Queue& queue, const std::vector<int32_t>& prompt,
                                            int new_tokens, int depth) {
  auto& nemochonk = ModelAs<NemoChonkLoadedModel>(model, "NemoChonkForCausalLM");
  const NemoChonkMtpWeights* mtp = nemochonk.mtp_weights();
  VT_CHECK(mtp != nullptr,
           "NemoChonk MTP decode: no draft head is attached - call "
           "AttachNemoChonkMtpDraft after the load (the engine serve half is "
           "Owed; this loop is the registered-model reachability seam)");
  VT_CHECK(depth >= 0, "NemoChonk MTP decode: depth must be >= 0 (0 = the greedy baseline)");
  const NemoChonkConfig& config = nemochonk.config();
  const NemoChonkHostWeights& weights = nemochonk.weights();
  NemoChonkMtpDraftKv draft_kv;
  NemoChonkMtpDraftKvReset(&draft_kv, config,
                           static_cast<int64_t>(prompt.size()) + new_tokens + depth + 1);

  // One registered forward. Every target forward in this loop rides
  // ModelRegistry::Forward - the registered entry point; `hidden_tap` is the
  // SPEC-MTP I5d-pre carrier, which the NemoChonk host forward fills with the
  // post-final-norm hidden the drafter consumes.
  auto registry_step = [&](const std::vector<int32_t>& tokens, Qwen3_5MTPHiddenStates* tap,
                           double* seconds) -> ForwardLogits {
    v1::CommonAttentionMetadata attn_meta{};
    v1::GDNAttentionMetadata gdn_meta{};
    std::vector<PagedKvCache> no_kv;
    std::vector<GdnStateCache> no_gdn;
    std::vector<int32_t> positions(tokens.size());
    for (size_t i = 0; i < positions.size(); ++i) positions[i] = static_cast<int32_t>(i);
    ModelForwardInput in{tokens, positions, attn_meta, gdn_meta, no_kv, no_gdn, hf, queue, {}};
    in.hidden_tap = tap;
    const auto t0 = std::chrono::steady_clock::now();
    ForwardLogits out = ModelRegistry::Forward(model, in);
    *seconds += SecondsSinceSteady(t0);
    return out;
  };
  auto tap_hidden_of = [](const Qwen3_5MTPHiddenStates& tap) {
    return *static_cast<const std::vector<float>*>(tap.storage.get());
  };

  NemoChonkMtpDecodeResult result;
  auto argmax_last = [](const ForwardLogits& out) {
    const int64_t vocab = out.vocab;
    const float* row = out.host.data() + (out.host.size() - static_cast<size_t>(vocab));
    int32_t best = 0;
    for (int64_t v = 1; v < vocab; ++v) {
      if (row[v] > row[best]) best = static_cast<int32_t>(v);
    }
    return best;
  };

  std::vector<int32_t> prefix = prompt;
  int32_t last_sampled = 0;
  int num_sampled = 1;
  int num_rejected = 0;
  std::vector<float> tap_hidden;
  std::vector<int32_t> verify_ids;

  // The PREFILL (the non-spec step): one registered forward, the argmax last
  // row. Its hidden tap and the batch seed the first propose.
  {
    Qwen3_5MTPHiddenStates tap;
    const ForwardLogits out = registry_step(prefix, &tap, &result.counters.verify_seconds);
    result.counters.target_forwards += 1;
    last_sampled = argmax_last(out);
    tap_hidden = tap_hidden_of(tap);
    verify_ids = prefix;  // the PREFILL batch - the tap covers exactly it
    prefix.push_back(last_sampled);
    result.emitted += 1;
  }

  while (result.emitted < new_tokens) {
    if (depth == 0) {
      // THE BASELINE: one registered forward per token - the greedy decode
      // the MTP arms are gated against (the same loop, no propose).
      Qwen3_5MTPHiddenStates tap;
      const ForwardLogits out = registry_step(prefix, &tap, &result.counters.verify_seconds);
      result.counters.target_forwards += 1;
      last_sampled = argmax_last(out);
      prefix.push_back(last_sampled);
      result.emitted += 1;
      continue;
    }

    // THE PROPOSE (the host draft; depth is this call's parameter).
    const auto tp = std::chrono::steady_clock::now();
    NemoChonkMtpProposal proposal =
        NemoChonkMtpProposeDrafts(config, *mtp, weights, verify_ids, tap_hidden, last_sampled,
                                  num_sampled, num_rejected, depth, &draft_kv);
    result.counters.propose_seconds += SecondsSinceSteady(tp);
    result.counters.drafts_proposed_by_depth.resize(static_cast<size_t>(depth), 0);
    for (int d = 0; d < depth; ++d) {
      result.counters.drafts_proposed_by_depth[static_cast<size_t>(d)] += 1;
    }

    // THE VERIFY: one registered forward over [prefix + drafts], then the
    // accept walk through the standard RejectionSampler.
    std::vector<int32_t> batch = prefix;
    batch.insert(batch.end(), proposal.draft_tokens.begin(), proposal.draft_tokens.end());
    Qwen3_5MTPHiddenStates tap;
    const ForwardLogits out = registry_step(batch, &tap, &result.counters.verify_seconds);
    result.counters.target_forwards += 1;
    const std::vector<float> batch_hidden = tap_hidden_of(tap);

    // THE ACCEPT WALK, through the same verify the gate drives: the slicing
    // and the RejectionSampler call live in one place (nemochonk_mtp.cpp).
    const NemoChonkMtpVerifyResult verified =
        NemoChonkMtpVerify(config, weights, prefix, proposal.draft_tokens, out.host,
                           batch_hidden);
    const v1::RejectionSamplerOutput& sampler_out = verified.sampler;

    // THE ROLLBACK: the rejected depths' draft KV rows are dead. The GDP state
    // rollback rides the brick the unit gate pins (NemoChonkGdpStateRollback);
    // the engine serve half is Owed - this host loop recomputes the target per
    // forward, so no target state persists across steps here.
    const int accepted = static_cast<int>(sampler_out.num_sampled[0]) - 1;
    NemoChonkMtpDraftKvRollback(static_cast<int64_t>(accepted), &draft_kv);
    result.counters.drafts_accepted_by_depth.resize(
        std::max(result.counters.drafts_accepted_by_depth.size(), static_cast<size_t>(accepted)),
        0);
    for (int d = 0; d < accepted; ++d) {
      result.counters.drafts_accepted_by_depth[static_cast<size_t>(d)] += 1;
    }

    // The next propose consumes THIS step's verify batch and its hidden tap
    // (the upstream dataflow), captured before the prefix grows.
    verify_ids = std::move(batch);
    tap_hidden = std::move(batch_hidden);
    num_sampled = sampler_out.num_sampled[0];
    num_rejected = sampler_out.num_rejected[0];
    for (const std::vector<int32_t>& row : sampler_out.sampled_token_ids) {
      for (int32_t id : row) {
        if (result.emitted >= new_tokens) break;
        prefix.push_back(id);
        last_sampled = id;
        result.emitted += 1;
      }
      if (result.emitted >= new_tokens) break;
    }
  }
  result.tokens.assign(prefix.begin() + static_cast<long>(prompt.size()), prefix.end());
  return result;
}

REGISTER_VLLM_MODEL(nemochonk, "NemoChonkForCausalLM", kNemoChonkFactory, kNemoChonkInfo)

}  // namespace vllm
