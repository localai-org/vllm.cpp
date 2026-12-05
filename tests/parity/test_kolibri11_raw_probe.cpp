// Temporary U3 audit probe: raw first golden prompt only, 3 generated tokens.
#include <doctest/doctest.h>
#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "vllm/entrypoints/model_loader.h"
#include "vllm/sampling_params.h"

namespace fs = std::filesystem;

TEST_CASE("kolibri11_u3 raw probe") {
  const std::string model = "/mnt/models/Aleph-Alpha/Kolibri-1.1-GGUF/Kolibri-1.1-Q4_K_M.gguf";
  if (!fs::exists(model)) { MESSAGE("SKIP"); return; }
  std::ifstream in("tests/parity/goldens/kolibri11_gguf_q4km/llamacpp-pr32891-5f4d22289.json");
  const nlohmann::json g = nlohmann::json::parse(in);
  // VT_PROBE_RUN: 0-based index into the raw battery (scratch adjudication).
  // Direct index (0..5); 0-2 preserve the historical default triple.
  const int run_idx = std::getenv("VT_PROBE_RUN") ? std::atoi(std::getenv("VT_PROBE_RUN")) : 0;
  // VT_PROBE_MODE: golden battery mode (default "raw"); e.g. chat_ignore_eos.
  const std::string mode = std::getenv("VT_PROBE_MODE") ? std::getenv("VT_PROBE_MODE") : "raw";
  // VT_PROBE_NTOK: generated-token count for deep-step bisection (default 3).
  const int ntok = std::getenv("VT_PROBE_NTOK") ? std::atoi(std::getenv("VT_PROBE_NTOK")) : 3;
  const auto& run = g.at("modes").at(mode)[run_idx];
  const auto prompt = run.at("prompt_tokens").get<std::vector<int32_t>>();
  vllm::entrypoints::EngineParams ep;
  ep.device = vllm::Device::kCPU;
  ep.max_model_len = 1024;
  ep.max_num_seqs = 1;
  // VT_PROBE_UBATCH: engage the ENG-CHUNKED-PREFILL seam (0 = inert default).
  // The oracle capture ran llama-server defaults (-b 2048 -ub 512).
  ep.prefill_ubatch = std::getenv("VT_PROBE_UBATCH") ? std::atoi(std::getenv("VT_PROBE_UBATCH")) : 0;
  ep.kv_cache_memory_bytes = 16LL * 1024 * 1024 * 1024;
  auto loaded = vllm::entrypoints::LoadedEngine::FromModelDir(model, ep);
  vllm::SamplingParams sp;
  sp.temperature = 0.0;
  sp.max_tokens = ntok;
  sp.ignore_eos = mode.find("ignore_eos") != std::string::npos;
  sp.PostInit();
  const auto out = loaded->engine().generate(prompt, sp, "raw-probe");
  REQUIRE(out.finished);
  REQUIRE(out.outputs.size() == 1);
  const auto& got = out.outputs[0].token_ids;
  const auto want = run.at("gen_tokens").get<std::vector<int64_t>>();
  for (size_t j = 0; j < got.size() && j < static_cast<size_t>(ntok); ++j) {
    MESSAGE("j=" << j << " got=" << got[j] << " want=" << want[j]);
    CHECK(static_cast<int64_t>(got[j]) == want[j]);
  }
}
