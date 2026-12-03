// vllm.cpp ORIGINAL — the `inkling2_loop` W1 exact token gate, row
// NEW-CANDIDATE-PORTS. No upstream mirror: the pinned vLLM cannot run this
// architecture (inkling2-vllm-pin-advance.md, gateable = no); the runnable
// oracle is llama.cpp abca69200, whose id captures are the committed goldens.
//
// Drives the REAL pinned GGUFs through the production path
// (LoadedEngine::FromModelDir → scheduler → ModelRegistry::Forward →
// Inkling2LoopPagedForward → on-device/host sampler) and requires greedy
// token-for-token parity with the oracle capture, for both mainline-layout
// arms, all four modes and all six prompts. Prompt entry is by token id: the
// chat template is already applied in the golden, so no text is fed here.
//
// Opt-in: both artifacts are ~16-23 GB and are mounted only on the gate host.
// With neither present the test exits 77 (ctest Skipped).
#include <doctest/doctest.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "vllm/entrypoints/model_loader.h"
#include "vllm/sampling_params.h"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

struct Arm {
  const char* env_model;
  const char* default_model;
  const char* env_golden;
  const char* default_golden;
};

#ifndef PARITY_GOLDENS_DIR
#define PARITY_GOLDENS_DIR "tests/parity/goldens"
#endif

constexpr Arm kArms[] = {
    {"VLLM_INKLING2_LOOP_Q4KM",
     "/tmp/inkling-ref/Inkling-2-Mini-UD-Q4_K_M.mainline.gguf",
     "VLLM_INKLING2_LOOP_Q4KM_GOLDEN",
     PARITY_GOLDENS_DIR "/inkling2_loop_gguf_q4km/llamacpp-abca69200.json"},
    {"VLLM_INKLING2_LOOP_Q8KXL",
     "/tmp/inkling-ref/Inkling-2-Mini-UD-Q8_K_XL.mainline.gguf",
     "VLLM_INKLING2_LOOP_Q8KXL_GOLDEN",
     PARITY_GOLDENS_DIR "/inkling2_loop_gguf_q8kxl/llamacpp-abca69200.json"},
};

std::string EnvOr(const char* name, const char* fallback) {
  const char* v = std::getenv(name);
  return v != nullptr && v[0] != '\0' ? std::string(v) : std::string(fallback);
}

vllm::SamplingParams Greedy(int max_tokens, bool ignore_eos) {
  vllm::SamplingParams sp;
  sp.temperature = 0.0;
  sp.max_tokens = max_tokens;
  sp.ignore_eos = ignore_eos;
  sp.PostInit();
  return sp;
}

// The golden's last field marks the EOS-honouring modes. Those runs are
// compared as a prefix up to the recorded stop; ignore_eos runs are compared
// for their full length. An EOS run is allowed to continue past the capture
// (an earlier rerun reached 128 with the same prefix), never to stop short.
void CheckRun(const std::vector<int32_t>& got, const json& entry,
              bool ignore_eos) {
  const std::vector<int32_t> want =
      entry.at("gen_tokens").get<std::vector<int32_t>>();
  REQUIRE(!want.empty());
  if (ignore_eos) {
    CHECK(got.size() == want.size());
  } else {
    CHECK(got.size() >= want.size());
  }
  const size_t n = ignore_eos ? want.size()
                              : (got.size() < want.size() ? got.size()
                                                          : want.size());
  for (size_t j = 0; j < n; ++j) {
    CAPTURE(j);
    CAPTURE(ignore_eos);
    CHECK(got[j] == want[j]);
  }
}

}  // namespace

TEST_CASE("inkling2_loop decode state agrees with a teacher-forced prefix") {
  // No oracle logit dump needed: a decode step from prompt + the oracle's
  // first k generated ids must land on the same next token as the (k+1)th
  // decode step of a plain generation from the prompt. A mismatch localizes
  // the defect to the state that decode uses and prefill does not (packed
  // K/V page, conv shift, pass slot order, controller messages).
  const std::string model = EnvOr("VLLM_INKLING2_LOOP_Q4KM",
      "/tmp/inkling-ref/Inkling-2-Mini-UD-Q4_K_M.mainline.gguf");
  const std::string default_golden = std::string(PARITY_GOLDENS_DIR) +
      "/inkling2_loop_gguf_q4km/llamacpp-abca69200.json";
  const std::string golden_path =
      EnvOr("VLLM_INKLING2_LOOP_Q4KM_GOLDEN", default_golden.c_str());
  if (!fs::exists(model) || !fs::exists(golden_path)) {
    MESSAGE("SKIP: inkling2_loop model or golden absent");
    std::exit(77);
  }
  std::ifstream in(golden_path);
  REQUIRE(in.good());
  json doc;
  in >> doc;
  const json& entry = doc.at("modes").at(EnvOr("VLLM_INKLING2_TF_MODE", "chat")).at(0);

  vllm::entrypoints::EngineParams ep;
  ep.device = vllm::Device::kCPU;
  ep.max_model_len = 512;
  ep.max_num_seqs = 1;
  auto loaded = vllm::entrypoints::LoadedEngine::FromModelDir(model, ep);
  const std::vector<int32_t> prompt =
      entry.at("prompt_tokens").get<std::vector<int32_t>>();
  const std::vector<int32_t> gen =
      entry.at("gen_tokens").get<std::vector<int32_t>>();
  REQUIRE(gen.size() > 3);

  for (int k : {1, 2, 3, 4, 5}) {
    std::vector<int32_t> forced = prompt;
    forced.insert(forced.end(), gen.begin(), gen.begin() + k);
    const vllm::RequestOutput a = loaded->engine().generate(
        forced, Greedy(1, false), "inkling2-forced-" + std::to_string(k));
    const vllm::RequestOutput b = loaded->engine().generate(
        prompt, Greedy(k + 1, false), "inkling2-plain-" + std::to_string(k));
    REQUIRE(a.outputs.size() == 1);
    REQUIRE(b.outputs.size() == 1);
    REQUIRE(a.outputs[0].token_ids.size() == 1);
    REQUIRE(b.outputs[0].token_ids.size() == static_cast<size_t>(k + 1));
    CAPTURE(k);
    // A's prompt has len(prompt)+k tokens, so A[0] is sampled at absolute
    // position len(prompt)+k — the same position as B[k].
    CHECK(a.outputs[0].token_ids[0] ==
          b.outputs[0].token_ids[static_cast<size_t>(k)]);
  }
}

TEST_CASE("inkling2_loop first-divergence map across all oracle prompts") {
  // Cheap length/position diagnostic: 8 greedy tokens from each of the 12
  // oracle prompts, reporting the first index whose id differs. Never changes
  // the gate itself; it only maps where the forward defect first appears.
  const std::string model = EnvOr("VLLM_INKLING2_LOOP_Q4KM",
      "/tmp/inkling-ref/Inkling-2-Mini-UD-Q4_K_M.mainline.gguf");
  const std::string default_golden = std::string(PARITY_GOLDENS_DIR) +
      "/inkling2_loop_gguf_q4km/llamacpp-abca69200.json";
  const std::string golden_path =
      EnvOr("VLLM_INKLING2_LOOP_Q4KM_GOLDEN", default_golden.c_str());
  if (!fs::exists(model) || !fs::exists(golden_path)) {
    MESSAGE("SKIP: inkling2_loop model or golden absent");
    std::exit(77);
  }
  std::ifstream in(golden_path);
  REQUIRE(in.good());
  json doc;
  in >> doc;
  vllm::entrypoints::EngineParams ep;
  ep.device = vllm::Device::kCPU;
  ep.max_model_len = 512;
  ep.max_num_seqs = 1;
    ep.prefill_ubatch = 16;
  auto loaded = vllm::entrypoints::LoadedEngine::FromModelDir(model, ep);
  int prompts = 0;
  for (const char* mode : {"raw", "chat"}) {
    for (const json& entry : doc.at("modes").at(mode)) {
      const std::vector<int32_t> prompt =
          entry.at("prompt_tokens").get<std::vector<int32_t>>();
      const std::vector<int32_t> want =
          entry.at("gen_tokens").get<std::vector<int32_t>>();
      const vllm::RequestOutput out = loaded->engine().generate(
          prompt, Greedy(8, true), "inkling2-divergence-map");
      REQUIRE(out.outputs.size() == 1);
      const auto& got = out.outputs[0].token_ids;
      size_t first = got.size();
      for (size_t j = 0; j < got.size() && j < want.size(); ++j)
        if (got[j] != want[j]) { first = j; break; }
      MESSAGE(mode << " prompt#" << prompts << " prompt_len=" << prompt.size()
                   << " first_divergence=" << first
                   << " (got=" << (first < got.size() ? got[first] : -1)
                   << " want=" << (first < want.size() ? want[first] : -1) << ")");
      ++prompts;
    }
  }
}

TEST_CASE("inkling2_loop diagnostic first-token probe") {
  // Measurement-only: env VLLM_INKLING2_DIAG_PROMPTS names a JSON array of
  // token-id arrays; emit one greedy token per prompt. Never changes a gate.
  const char* spec = std::getenv("VLLM_INKLING2_DIAG_PROMPTS");
  if (spec == nullptr || spec[0] == '\0') {
    MESSAGE("SKIP: no VLLM_INKLING2_DIAG_PROMPTS");
    return;
  }
  const std::string model = EnvOr("VLLM_INKLING2_LOOP_Q4KM",
      "/tmp/inkling-ref/Inkling-2-Mini-UD-Q4_K_M.mainline.gguf");
  if (!fs::exists(model)) std::exit(77);
  std::ifstream in(spec);
  REQUIRE(in.good());
  json prompts;
  in >> prompts;
  vllm::entrypoints::EngineParams ep;
  ep.device = vllm::Device::kCPU;
  ep.max_model_len = 512;
  ep.max_num_seqs = 1;
  auto loaded = vllm::entrypoints::LoadedEngine::FromModelDir(model, ep);
  int i = 0;
  for (const json& ids : prompts) {
    const std::vector<int32_t> prompt = ids.get<std::vector<int32_t>>();
    const bool ignore = EnvOr("VLLM_INKLING2_DIAG_IGNORE_EOS", "1") != "0";
    vllm::SamplingParams sp = Greedy(1, ignore);
    sp.logprobs = 5;
    const vllm::RequestOutput out = loaded->engine().generate(
        prompt, sp, "inkling2-diag-" + std::to_string(i));
    REQUIRE(out.outputs.size() == 1);
    MESSAGE("DIAG prompt#" << i << " len=" << prompt.size() << " first="
                           << out.outputs[0].token_ids[0]);
    if (out.outputs[0].logprobs.has_value() &&
        !out.outputs[0].logprobs->empty()) {
      std::string top;
      const auto& pos = out.outputs[0].logprobs->front();
      for (int32_t id : pos.order) {
        const vllm::Logprob* lp = pos.find(id);
        top += " " + std::to_string(id) + ":" +
               std::to_string(lp != nullptr ? lp->logprob : 0.0F);
      }
      MESSAGE("DIAG logprobs" << top);
    }
    ++i;
  }
}

TEST_CASE("inkling2_loop diagnostic decode-tap probe") {
  // Measurement-only: env VLLM_INKLING2_DECODE_TAP_PROMPTS names a JSON array
  // of token-id arrays; generate VLLM_INKLING2_DECODE_TAP_STEPS greedy tokens
  // (ignore_eos) per prompt under the gate's chunk config so a tap capture
  // holds one graph stream per prompt. Never changes a gate.
  const char* spec = std::getenv("VLLM_INKLING2_DECODE_TAP_PROMPTS");
  const char* steps = std::getenv("VLLM_INKLING2_DECODE_TAP_STEPS");
  if (spec == nullptr || spec[0] == '\0' || steps == nullptr || steps[0] == '\0') {
    MESSAGE("SKIP: no VLLM_INKLING2_DECODE_TAP_* env");
    return;
  }
  const std::string model = EnvOr("VLLM_INKLING2_LOOP_Q4KM",
      "/tmp/inkling-ref/Inkling-2-Mini-UD-Q4_K_M.mainline.gguf");
  if (!fs::exists(model)) std::exit(77);
  std::ifstream in(spec);
  REQUIRE(in.good());
  json prompts;
  in >> prompts;
  vllm::entrypoints::EngineParams ep;
  ep.device = vllm::Device::kCPU;
  ep.max_model_len = 512;
  ep.max_num_seqs = 1;
  ep.prefill_ubatch = 16;
  auto loaded = vllm::entrypoints::LoadedEngine::FromModelDir(model, ep);
  int i = 0;
  for (const json& ids : prompts) {
    const std::vector<int32_t> prompt = ids.get<std::vector<int32_t>>();
    const vllm::RequestOutput out = loaded->engine().generate(
        prompt, Greedy(std::atoi(steps), true),
        "inkling2-decode-tap-" + std::to_string(i));
    REQUIRE(out.outputs.size() == 1);
    std::string line;
    for (int32_t id : out.outputs[0].token_ids)
      line += " " + std::to_string(id);
    MESSAGE("DECODETAP prompt#" << i << " len=" << prompt.size() << " gen:"
                                << line);
    ++i;
  }
}

TEST_CASE("inkling2_loop paged-engine greedy exact gate vs llama.cpp abca69200") {
  // Each arm dequantizes ~100 GB to host f32 and stays resident, so ctest runs
  // them as two processes: VLLM_INKLING2_LOOP_ARM selects q4km or q8kxl.
  const std::string which = EnvOr("VLLM_INKLING2_LOOP_ARM", "q4km");
  bool any_available = false;
  for (const Arm& arm : kArms) {
    const bool is_q4km = std::string(arm.env_model) == "VLLM_INKLING2_LOOP_Q4KM";
    if ((which == "q4km") != is_q4km) continue;
    const std::string model = EnvOr(arm.env_model, arm.default_model);
    const std::string golden = EnvOr(arm.env_golden, arm.default_golden);
    if (!fs::exists(model) || !fs::exists(golden)) {
      MESSAGE("SKIP arm " << model << ": model or golden absent");
      continue;
    }
    any_available = true;

    std::ifstream in(golden);
    REQUIRE(in.good());
    json doc;
    in >> doc;
    const json& modes = doc.at("modes");

    vllm::entrypoints::EngineParams ep;
    ep.device = vllm::Device::kCPU;
    ep.max_model_len = 512;
    ep.max_num_seqs = 1;
    // Gate config: pin the oracle server's serving shape (-b 16 -ub 16), so
    // prefill graph formation and thus the dispatched kernel family match
    // llama.cpp abca69200. Not an arithmetic or tolerance change.
    ep.prefill_ubatch = 16;
    MESSAGE("inkling2_loop: loading " << model << " through FromModelDir");
    auto loaded = vllm::entrypoints::LoadedEngine::FromModelDir(model, ep);
    MESSAGE("inkling2_loop: loaded; starting generation");

    for (auto it = modes.begin(); it != modes.end(); ++it) {
      const std::string mode = it.key();
      const bool ignore_eos = mode.find("ignore_eos") != std::string::npos;
      for (const json& entry : it.value()) {
        const std::vector<int32_t> prompt =
            entry.at("prompt_tokens").get<std::vector<int32_t>>();
        REQUIRE(!prompt.empty());
        MESSAGE("inkling2_loop: generate " << mode << " prompt '"
                                            << entry.at("user_prompt").get<std::string>()
                                            << "'");
        const vllm::RequestOutput out = loaded->engine().generate(
            prompt, Greedy(128, ignore_eos), "inkling2-loop-gate-" + mode);
        REQUIRE(out.finished);
        REQUIRE(out.outputs.size() == 1);
        CAPTURE(mode);
        CAPTURE(entry.at("user_prompt").get<std::string>());
        CheckRun(out.outputs[0].token_ids, entry, ignore_eos);
      }
    }
  }
  if (!any_available) {
    MESSAGE("SKIP: no inkling2_loop mainline arm or golden is mounted");
    std::exit(77);
  }
}
