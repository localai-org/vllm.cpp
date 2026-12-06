// Kolibri-1.1 U3 token-exact paged-engine gate (issue
// ISSUE-LOCAL-01M89VXP4MQ8C9PWDZ36N3YC38). Drives the pinned Q4_K_M GGUF
// through the production LoadedEngine::FromModelDir path and compares greedy
// token ids against the committed llama.cpp PR #32891 goldens. The whole
// 24-run battery is gated here; each mode honours EOS as a prefix.
// Every model-loading invocation is wrapped by the coordinator's
// `flock -w 7200 /tmp/bigmodel.lock` while the GATE WINDOW is open.
#include <doctest/doctest.h>
#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "vllm/entrypoints/model_loader.h"
#include "vllm/sampling_params.h"

namespace fs = std::filesystem;

namespace {

std::string GoldenPath() {
  const char* env = std::getenv("KOLIBRI11_GATE_GOLDEN");
  return env != nullptr && env[0] != '\0'
             ? std::string(env)
             : std::string("tests/parity/goldens/kolibri11_gguf_q4km/"
                           "llamacpp-pr32891-5f4d22289.json");
}

// Log host MemAvailable immediately before the load so a KV-budget failure is
// attributable to a resident sibling lane rather than to U3's own footprint.
void LogMemAvailable() {
  std::ifstream in("/proc/meminfo");
  std::string line;
  while (std::getline(in, line))
    if (line.rfind("MemAvailable:", 0) == 0) {
      MESSAGE("MemAvailable before load: " << line);
      return;
    }
  MESSAGE("MemAvailable before load: unavailable");
}

std::string ModelPath() {
  const char* env = std::getenv("KOLIBRI11_GGUF");
  return env != nullptr && env[0] != '\0'
             ? std::string(env)
             : std::string("/mnt/models/Aleph-Alpha/Kolibri-1.1-GGUF/"
                           "Kolibri-1.1-Q4_K_M.gguf");
}

}  // namespace

TEST_CASE("kolibri11_u3: paged-engine greedy tokens match the oracle goldens") {
  // ISSUE-LOCAL-01M969Q1M1GK8RHDVKC6KFTMJY: the oracle (llama.cpp PR #32891
  // build = stock semantics, common/common.cpp:1364-1376) bans every EOG token
  // from sampling under ignore_eos (logit_bias_eog). The six ignore_eos legs
  // of this battery diverge on exactly that. Enable the opt-in llama.cpp
  // parity knob for the WHOLE battery: the ban applies only when a leg sets
  // ignore_eos, so the 18 non-ignore_eos legs are untouched. Without the knob
  // this gate sits at 18/24.
  setenv("VT_SAMPLING_LLAMACPP_EOG_BAN", "1", 1);
  const std::string model = ModelPath();
  if (!fs::exists(model)) {
    MESSAGE("SKIP: " << model << " not mounted (set KOLIBRI11_GGUF)");
    return;
  }
  const std::string golden = GoldenPath();
  if (!fs::exists(golden)) {
    MESSAGE("SKIP: " << golden << " not found (set KOLIBRI11_GATE_GOLDEN)");
    return;
  }
  std::ifstream in(golden);
  const nlohmann::json g = nlohmann::json::parse(in);

  vllm::entrypoints::EngineParams ep;
  ep.device = vllm::Device::kCPU;
  ep.max_model_len = 1024;  // golden prompts + 128 gen tokens stay under 400.
  ep.max_num_seqs = 1;
  // The 1.1 KV spec has one group per KV source, so the engine's
  // KVBytesPerBlock sums many groups; a single-sequence max_model_len/block_size
  // count (32) under-provisions it (0.09 GiB against 4.42 GiB needed). Give the
  // pool an explicit byte budget; ResolveNumBlocks turns it into block count.
  // VT_PROBE_UBATCH: engage the ENG-CHUNKED-PREFILL seam (0 = inert default).
  // The oracle capture ran llama-server defaults (-b 2048 -ub 512).
  ep.prefill_ubatch = std::getenv("VT_PROBE_UBATCH") ? std::atoi(std::getenv("VT_PROBE_UBATCH")) : 0;
  ep.kv_cache_memory_bytes = 16LL * 1024 * 1024 * 1024;
  MESSAGE("KV pool: max_model_len=" << ep.max_model_len
          << " block_size=" << ep.block_size
          << " kv_cache_memory_bytes=" << ep.kv_cache_memory_bytes);
  LogMemAvailable();
  MESSAGE("loading the engine via FromModelDir(" << model << ")...");
  auto loaded = vllm::entrypoints::LoadedEngine::FromModelDir(model, ep);

  const auto& modes = g.at("modes");
  for (auto mit = modes.begin(); mit != modes.end(); ++mit) {
    const std::string mode = mit.key();
    const bool ignore_eos = mode.find("ignore_eos") != std::string::npos;
    const bool chat = mode.rfind("chat", 0) == 0;
    for (const auto& run : mit.value()) {
      const auto prompt = run.at("prompt_tokens").get<std::vector<int32_t>>();
      const auto want = run.at("gen_tokens").get<std::vector<int64_t>>();
      vllm::SamplingParams sp;
      sp.temperature = 0.0;
      sp.max_tokens = static_cast<int>(want.size());
      sp.ignore_eos = ignore_eos;
      sp.PostInit();
      const std::string tag = mode + ":" + run.at("user_prompt").get<std::string>();
      CAPTURE(tag);
      (void)chat;  // prompt_tokens already carry the GGUF chat template.
      const vllm::RequestOutput out =
          loaded->engine().generate(prompt, sp, tag);
      REQUIRE(out.finished);
      REQUIRE(out.outputs.size() == 1);
      const auto& got = out.outputs[0].token_ids;
      CAPTURE(got.size());
      CAPTURE(want.size());
      const size_t n = std::min(got.size(), static_cast<size_t>(want.size()));
      for (size_t j = 0; j < n; ++j) {
        CAPTURE(j);
        CHECK(static_cast<int64_t>(got[j]) == want[j]);
      }
      if (!ignore_eos) CHECK(got.size() <= want.size());
    }
  }
}
