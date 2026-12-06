// vllm.cpp ORIGINAL — the FLINT v1.1 CPU token gate (row
// NEW-CANDIDATE-PORTS-flint-v11).
//
// The goldens come from the PINNED llama-cpp-flint v1.1 oracle
// (llama.cpp b2303 @ 2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737,
// /tmp/flint-v11-lane/goldens/goldens-v11.json): 4 prompts, temperature 0,
// seed 42, single-turn (-st), greedy 128/128/42/127 completion tokens,
// prompt_n 7/10/11/13. The gate replays them through the PRODUCTION entry
// point — ModelRegistry::Resolve, ::Load with ModelSource::FromGguf,
// ::Forward — on the published BF16 3-shard split (metadata-only shard 1).
//
// Exact where the argmax is decided; a divergent step is adjudicated by OUR
// second-best logit gap — the kolibri1 contract VERBATIM, the same band the
// v1.0 flint GGUF gate (test_flint_gguf.cpp kLogitBand) uses and not a new
// tolerance: the band is 2.5 nats, and a flip inside it is a NEAR-TIE (the
// two runs compute the same logits in a different float order), while a flip
// outside it is a HARD MISMATCH and fails the gate.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <doctest/doctest.h>

#include "vllm/model_executor/model_loader/gguf_reader.h"
#include "vllm/tokenizer/tokenizer.h"
#include "vllm/model_executor/models/flint.h"
#include "vllm/model_executor/models/flint_gguf_weights.h"
#include "vllm/model_executor/models/model_registry.h"
#include "vllm/model_executor/models/qwen3_5.h"  // ForwardLogits
#include "vllm/transformers_utils/hf_config.h"
#include "vt/device.h"

#ifndef FLINT_V11_GOLDENS
#define FLINT_V11_GOLDENS "/tmp/flint-v11-lane/goldens/goldens-v11.json"
#endif

#ifndef FLINT_V11_GGUF_PATH
#define FLINT_V11_GGUF_PATH \
  "/mnt/models/unsloth-flint-v1.1-GGUF/BF16/flint-v1.1-BF16-00001-of-00003.gguf"
#endif

namespace {

constexpr const char* kV11Gguf = FLINT_V11_GGUF_PATH;
// The house band (test_flint_gguf.cpp / test_kolibri1_w3.cpp), NOT re-derived.
constexpr double kLogitBand = 2.5;

// The oracle capture ran the llama.cpp chat path (-st): the raw prompt never
// reaches the model alone. The container's own tokenizer.chat_template (kv 44,
// flint_text macro) renders a bare user turn to
//   "<|user|>" + text + "<|assistant|>\n"
// and the pinned oracle's slot log ends the applied prompt at the generation
// prompt "<|assistant|>" (goldens golden-1-raw.log:6388 "parser generation
// prompt: <|assistant|>"), i.e. the trailing newline does NOT reach the
// prompt: 7/10/11/13 == raw 5/8/9/11 + exactly the two control tokens. This
// helper is that render, for the one input shape (single user turn, no
// tools, no system) the goldens exercise; the prompt_n assertion below is
// what proves it against the oracle, per leg.
std::string RenderFlintChat(const std::string& text) {
  return "<|user|>" + text + "<|assistant|>";
}


using vllm::HfConfig;

nlohmann::json LoadGoldens() {
  std::ifstream in(FLINT_V11_GOLDENS);
  REQUIRE_MESSAGE(in, "goldens not found at " << FLINT_V11_GOLDENS);
  return nlohmann::json::parse(
      std::string((std::istreambuf_iterator<char>(in)),
                  std::istreambuf_iterator<char>()));
}

}  // namespace

TEST_CASE("flint v1.1: the tokenizer reproduces the oracle's prompt_n") {
  if (!std::filesystem::exists(kV11Gguf)) {
    MESSAGE("SKIP: " << kV11Gguf << " not mounted");
    return;
  }
  const nlohmann::json g = LoadGoldens();
  vllm::GgufFile gguf = vllm::GgufFile::Open(kV11Gguf);
  vllm::tok::Tokenizer tok = vllm::tok::Tokenizer::FromGguf(gguf);
  for (const auto& p : g.at("prompts")) {
    const std::string text = p.at("prompt").get<std::string>();
    const std::vector<int32_t> got =
        tok.Encode(RenderFlintChat(text));
    CHECK_MESSAGE(static_cast<int>(got.size()) ==
                      p.at("prompt_n").get<int>(),
                  "prompt '" << text << "' encodes to " << got.size()
                             << " tokens, oracle prompt_n "
                             << p.at("prompt_n").get<int>());
  }
}

// THE TOKEN GATE.
TEST_CASE("flint v1.1: the published BF16 split replays the oracle golden run") {
  if (!std::filesystem::exists(kV11Gguf)) {
    MESSAGE("SKIP: " << kV11Gguf << " not mounted");
    return;
  }
  const nlohmann::json g = LoadGoldens();

  vllm::GgufFile gguf = vllm::GgufFile::Open(kV11Gguf);
  const HfConfig config = vllm::FlintHfConfigFromGguf(gguf);
  MESSAGE("resolving the registry entry...");
  const vllm::ModelRegistration& reg = vllm::ModelRegistry::Resolve(config);
  REQUIRE(reg.architecture == "FlintForCausalLM");
  MESSAGE("loading the v1.1 BF16 split through the registry...");
  vllm::ModelSource source =
      vllm::ModelSource::FromGguf(gguf, vt::DeviceType::kCPU);
  std::unique_ptr<vllm::LoadedModel> model =
      vllm::ModelRegistry::Load(config, source);
  REQUIRE(model != nullptr);
  MESSAGE("weights loaded");

  vt::Queue queue{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
  std::vector<vllm::PagedKvCache> attn_kv;   // the reference forward keeps its own host cache
  std::vector<vllm::GdnStateCache> gdn_state;

  int64_t total_exact = 0;
  int64_t total_golden = 0;
  int64_t legs_exact = 0;
  int64_t near_ties = 0;
  int64_t hard_flips = 0;
  double worst_gap = 0.0;

  for (const auto& p : g.at("prompts")) {
    const std::string prompt = p.at("prompt").get<std::string>();
    vllm::GgufFile tok_gguf = vllm::GgufFile::Open(kV11Gguf);
    vllm::tok::Tokenizer tok = vllm::tok::Tokenizer::FromGguf(tok_gguf);
    std::vector<int32_t> ids = tok.Encode(RenderFlintChat(prompt));
    REQUIRE(static_cast<int>(ids.size()) == p.at("prompt_n").get<int>());
    std::vector<int32_t> golden;
    for (const auto& v : p.at("generated_ids"))
      golden.push_back(v.get<int32_t>());

    // Greedy replay; the first divergent step ends the leg with its gap
    // recorded (the chain after a flip measures our own path, not the
    // oracle's, so it carries no gate information).
    int32_t diverge_step = -1;
    int32_t got_at_divergence = -1;
    double diverge_gap = 0.0;
    fprintf(stderr, "[flint-v11 gate] leg %zu (%zu golden tokens): %s\n",
            static_cast<size_t>(total_golden) + 1, golden.size(),
            prompt.c_str());
    for (int32_t step = 0; step < static_cast<int32_t>(golden.size()); ++step) {
      std::vector<int32_t> positions(static_cast<size_t>(ids.size()));
      for (int64_t i = 0; i < static_cast<int64_t>(ids.size()); ++i)
        positions[static_cast<size_t>(i)] = static_cast<int32_t>(i);
      std::vector<int32_t> logits_indices;
      vllm::v1::CommonAttentionMetadata meta;
      meta.num_reqs = 1;
      meta.num_actual_tokens = static_cast<int>(ids.size());
      meta.max_query_len = static_cast<int>(ids.size());
      meta.max_seq_len = static_cast<int>(ids.size());
      meta.causal = true;
      vllm::v1::GDNAttentionMetadata gdn{};
      vllm::ModelForwardInput input{
          .token_ids = ids,
          .positions = positions,
          .attn_meta = meta,
          .gdn_meta = gdn,
          .attn_kv = attn_kv,
          .gdn_state = gdn_state,
          .config = config,
          .queue = queue,
          .logits_indices = logits_indices,
          .num_reqs = 1,
      };
      vllm::ForwardLogits fl = vllm::ModelRegistry::Forward(*model, input);
      REQUIRE(fl.host.size() ==
              static_cast<size_t>(fl.rows * fl.vocab));
      const int64_t last = (fl.rows - 1) * fl.vocab;
      const int32_t got = static_cast<int32_t>(
          std::max_element(fl.host.begin() + last, fl.host.end()) -
          (fl.host.begin() + last));
      const int32_t want = golden[static_cast<size_t>(step)];
      if (got != want) {
        const float top1 = fl.host[static_cast<size_t>(last + want)];
        float second = -std::numeric_limits<float>::infinity();
        for (int64_t n = last; n < last + fl.vocab; ++n)
          if (fl.host[static_cast<size_t>(n)] > second)
            second = fl.host[static_cast<size_t>(n)];
        diverge_gap = static_cast<double>(second) - static_cast<double>(top1);
        diverge_step = step;
        got_at_divergence = got;
        worst_gap = std::max(worst_gap, diverge_gap);
        if (diverge_gap <= kLogitBand) {
          ++near_ties;
        } else {
          ++hard_flips;
        }
        break;
      }
      ++total_exact;
      ids.push_back(got);
      if (step % 8 == 7 || step + 1 == static_cast<int32_t>(golden.size()))
        fprintf(stderr, "[flint-v11 gate] leg %zu step %d/%zu exact so far\n",
                static_cast<size_t>(total_golden), step + 1, golden.size());
    }
    ++total_golden;
    const bool leg_exact = diverge_step < 0;
    if (leg_exact) ++legs_exact;
    MESSAGE("leg '" << RenderFlintChat(prompt) << "': "
                    << (leg_exact ? std::string("EXACT ")
                                  : std::string("DIVERGED at step ")) << (leg_exact ? std::to_string(golden.size()) + " tokens" : std::to_string(diverge_step))
                    << (leg_exact ? std::string("")
                                  : " (got " + std::to_string(got_at_divergence) +
                                        " want " +
                                        std::to_string(
                                            golden[static_cast<size_t>(
                                                diverge_step)]) +
                                        ", gap " + std::to_string(diverge_gap) +
                                        " — adjudicated " +
                                        (diverge_gap <= kLogitBand
                                             ? "NEAR-TIE"
                                             : "HARD MISMATCH") + ")"));
  }

  MESSAGE("token gate: " << legs_exact << "/" << total_golden
                         << " legs exact, " << total_exact << " greedy tokens "
                         << "matching the oracle goldens, " << near_ties
                         << " near-ties (band " << kLogitBand << "), "
                         << hard_flips << " hard flips, worst gap "
                         << worst_gap);
  CHECK(hard_flips == 0);
}

