// vllm.cpp ORIGINAL — the `inkling2_loop` tokenizer parity check required by
// the W1 amendment of 2026-11-25. The published GGUF carries
// `tokenizer.ggml.pre = "inkling2"`, which this tree maps onto the GPT4O split
// rule with ignore_merges=true (llama.cpp abca69200 llama-vocab.cpp:2663-2667).
// This test ENCODES the oracle's prompt texts and requires the ids to equal the
// oracle's recorded prompt_tokens, for both raw and chat modes. A mismatch is
// evidence, never a reason to tune the regex.
//
// Checkpoint-gated: env names override the mounted defaults; absent files exit
// 77 so CI without /mnt/models reports Skipped.
#include <doctest/doctest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "vllm/model_executor/model_loader/gguf_reader.h"
#include "vllm/tokenizer/tokenizer.h"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

std::string EnvOr(const char* name, const char* fallback) {
  const char* v = std::getenv(name);
  return v != nullptr && v[0] != '\0' ? std::string(v) : std::string(fallback);
}

}  // namespace

TEST_CASE("inkling2_loop tokenizer encodes the oracle prompt texts exactly") {
  const std::string model = EnvOr(
      "VLLM_INKLING2_LOOP_Q4KM",
      "/tmp/inkling-ref/Inkling-2-Mini-UD-Q4_K_M.mainline.gguf");
  const std::string dir =
      EnvOr("VLLM_INKLING2_LOOP_ORACLE_DIR", "/tmp/inkling-ref/master-abca69200");
  if (!fs::exists(model) || !fs::exists(dir + "/q4km-raw.json") ||
      !fs::exists(dir + "/q4km-chat.json")) {
    MESSAGE("SKIP: inkling2_loop GGUF or oracle capture absent");
    std::exit(77);
  }

  MESSAGE("loading tokenizer from " << model);
  const vllm::GgufFile gguf = vllm::GgufFile::Open(model);
  const vllm::tok::Tokenizer tok = vllm::tok::Tokenizer::FromGguf(gguf);

  bool any = false;
  for (const char* mode : {"raw", "chat"}) {
    const std::string path = dir + "/q4km-" + std::string(mode) + ".json";
    std::ifstream in(path);
    REQUIRE(in.good());
    json doc;
    in >> doc;
    int prompt_no = 0;
    for (const json& entry : doc.at("prompts")) {
      const std::string text = entry.at("prompt_text").get<std::string>();
      const std::vector<int32_t> want =
          entry.at("prompt_tokens").get<std::vector<int32_t>>();
      const std::vector<int32_t> got = tok.Encode(text);
      any = true;
      CAPTURE(mode);
      CAPTURE(prompt_no);
      REQUIRE(got.size() == want.size());
      for (size_t j = 0; j < want.size(); ++j) {
        CAPTURE(j);
        CHECK(got[j] == want[j]);
      }
      ++prompt_no;
    }
  }
  if (!any) std::exit(77);
}
