// NemoChonk (Mistral 5 Nano) tokenizer gate: the Tekken v15 reader on the
// shared tokenizer engine, the right-aligned v15 split arm, the reserved image
// ids, the named chat-template refusal, and the FromModelDir reach.
//
// The fixture is a SMALL hand-built Tekken-style file
// (tests/fixtures/nemochonk/tekken-mini.json): the checkpoint's real v15
// pattern, all 256 single bytes, a handful of merges and the pinned special
// ranks. The real tekken.json is 32 MB and is never committed.
//
// Row NEW-CANDIDATE-PORTS, issue ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN.
#include <doctest/doctest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "vllm/entrypoints/model_loader.h"
#include "vllm/model_executor/models/nemochonk.h"
#include "vllm/model_executor/models/nemochonk_tokenizer.h"
#include "vllm/tokenizer/pretokenizer.h"
#include "vllm/tokenizer/tokenizer.h"

namespace {

using nlohmann::json;
using vllm::tok::Pretokenize;
using vllm::tok::SplitPattern;
using vllm::tok::Tokenizer;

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

// One load for the whole binary: the fixture is small, but the merge table is
// built once and shared.
const Tokenizer& MiniTekken() {
  static const Tokenizer tok = Tokenizer::FromTekkenJson(FixturePath("tekken-mini.json"));
  return tok;
}

std::vector<std::string> Pieces(std::string_view text, SplitPattern p) {
  std::vector<std::string> out;
  size_t prev = 0;
  for (const auto& [begin, end] : Pretokenize(text, p)) {
    REQUIRE(begin == prev);
    REQUIRE(end > begin);
    out.emplace_back(text.substr(begin, end - begin));
    prev = end;
  }
  REQUIRE(prev == text.size());
  return out;
}

// Writes `doc` to a fresh temp file named `name` and returns its path.
std::string WriteTemp(const json& doc, const std::string& name) {
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() / name;
  std::ofstream out(path);
  out << doc.dump();
  out.close();
  return path.string();
}

}  // namespace

TEST_CASE("Tekken v15 loads with the pinned special ids and the v15 split") {
  const Tokenizer& tok = MiniTekken();
  // 1000 specials + 269 regular entries (256 single bytes + 13 merges). The
  // special ids are their ranks and the regular ids are offset by 1000.
  CHECK(tok.VocabSize() == 1269);
  CHECK(tok.BosId() == 1);
  CHECK(tok.EosId() == 2);
  CHECK(tok.Pattern() == SplitPattern::kTekkenV15);
  CHECK(tok.IsSpecial(1));
  CHECK(tok.IsSpecial(2));
  CHECK(tok.IsSpecial(10));
  CHECK(tok.IsSpecial(12));
  CHECK(tok.IsSpecial(13));
  CHECK_FALSE(tok.IsSpecial(1000));
  CHECK(tok.TokenText(10) == "[IMG]");
  CHECK(tok.TokenText(12) == "[IMG_BREAK]");
  CHECK(tok.TokenText(13) == "[IMG_END]");
  // BOS is prepended by EncodeWithSpecialTokens and EOS never is: the fork's
  // encode is `tokenizer.encode(text, bos=add_special_tokens, eos=False)`.
  CHECK(tok.EncodeWithSpecialTokens("hello") ==
        std::vector<int32_t>{1, 1261});
  CHECK(tok.Encode("hello") == std::vector<int32_t>{1261});
}

TEST_CASE("Tekken v15 splits digits right-aligned and leaves kTekken alone") {
  // The checkpoint's number alternative is
  // \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}: groups align to the END of
  // the run, so a 4-digit run is 1 + 3.
  CHECK(Pieces("1234", SplitPattern::kTekkenV15) ==
        std::vector<std::string>{"1", "234"});
  CHECK(Pieces("12345", SplitPattern::kTekkenV15) ==
        std::vector<std::string>{"12", "345"});
  CHECK(Pieces("123456", SplitPattern::kTekkenV15) ==
        std::vector<std::string>{"123", "456"});
  CHECK(Pieces("a1234b", SplitPattern::kTekkenV15) ==
        std::vector<std::string>{"a", "1", "234", "b"});
  // The older Tekken arm keeps single-codepoint digits, and kGpt4o keeps the
  // greedy left-aligned grouping. Neither changed.
  CHECK(Pieces("1234", SplitPattern::kTekken) ==
        std::vector<std::string>{"1", "2", "3", "4"});
  CHECK(Pieces("1234", SplitPattern::kGpt4o) ==
        std::vector<std::string>{"123", "4"});
}

TEST_CASE("Tekken v15 encodes merges, specials and byte fallback") {
  const Tokenizer& tok = MiniTekken();
  const auto ids = [&](const std::string& text) { return tok.Encode(text); };
  // The merge table is DERIVED from the vocab ranks: "abc" merges a+b then
  // ab+c, so it is exactly the one token ranked 257.
  CHECK(ids("ab") == std::vector<int32_t>{1256});
  CHECK(ids("abc") == std::vector<int32_t>{1257});
  CHECK(ids("hello world") == std::vector<int32_t>{1261, 1266});
  CHECK(ids("\u20ac") == std::vector<int32_t>{1268});  // the merged 3-byte token
  // Specials are matched literally before the split, at their rank ids.
  CHECK(ids("[IMG]") == std::vector<int32_t>{10});
  CHECK(ids("[IMG][IMG_BREAK][IMG_END]") ==
        std::vector<int32_t>{10, 12, 13});
  CHECK(ids("<s>hello</s>") == std::vector<int32_t>{1, 1261, 2});

  // Byte fallback: an INCOMPLETE UTF-8 sequence decomposes into the single-byte
  // tokens and decodes back to the same bytes, never to U+FFFD.
  CHECK(ids("\xF0\x9F") == std::vector<int32_t>{1240, 1159});
  CHECK(tok.Decode({1240, 1159}) == "\xF0\x9F");

  // Round trip, including raw invalid UTF-8 and the empty string.
  for (const std::string& text :
       {std::string(), std::string("a"), std::string("abc"),
        std::string("hello world"), std::string("HelloWorld"),
        std::string("1234"), std::string("\u20ac"), std::string("h\u00e9llo"),
        std::string("\xff\xfe"), std::string("\xE2\x82"),
        std::string("\x00\x01")}) {
    INFO("text length ", text.size());
    CHECK(tok.Decode(tok.Encode(text)) == text);
  }
  // A special token decodes literally in a full decode.
  CHECK(tok.Decode({1, 1261, 2}) == "<s>hello</s>");
}

TEST_CASE("Tekken v15 refuses an unknown version or pattern by name") {
  json doc = LoadJson(FixturePath("tekken-mini.json"));
  doc["config"]["version"] = "v14";
  const std::string v14 = WriteTemp(doc, "nemochonk-tekken-v14.json");
  std::string thrown;
  try {
    (void)Tokenizer::FromTekkenJson(v14);
  } catch (const std::exception& e) {
    thrown = e.what();
  }
  std::filesystem::remove(v14);
  CHECK(thrown.find("unsupported version \"v14\"") != std::string::npos);

  doc = LoadJson(FixturePath("tekken-mini.json"));
  doc["config"]["pattern"] = "\\p{L}+";
  const std::string bad_pattern = WriteTemp(doc, "nemochonk-tekken-pattern.json");
  thrown.clear();
  try {
    (void)Tokenizer::FromTekkenJson(bad_pattern);
  } catch (const std::exception& e) {
    thrown = e.what();
  }
  std::filesystem::remove(bad_pattern);
  CHECK(thrown.find("unrecognized pre-tokenizer pattern") != std::string::npos);
}

TEST_CASE("NemoChonk binding reserves the image ids and refuses the chat template") {
  const vllm::NemoChonkConfig config =
      vllm::ParseNemoChonkParamsFile(FixturePath("params.json"));
  // vision_encoder carries the three reserved ids from params.json.
  CHECK(config.vision_encoder.image_token_id == 10);
  CHECK(config.vision_encoder.image_break_token_id == 12);
  CHECK(config.vision_encoder.image_end_token_id == 13);

  // A model directory with params.json + tekken-mini.json loads the binding.
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / "nemochonk-tokenizer-binding";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  std::filesystem::copy_file(FixturePath("params.json"), dir / "params.json");
  std::filesystem::copy_file(FixturePath("tekken-mini.json"),
                            dir / "tekken.json");
  const vllm::NemoChonkTokenizer bound =
      vllm::LoadNemoChonkTokenizer(dir.string(), config);
  CHECK(bound.image_token_id == 10);
  CHECK(bound.image_break_token_id == 12);
  CHECK(bound.image_end_token_id == 13);
  CHECK(bound.tokenizer.Encode("[IMG]") == std::vector<int32_t>{10});

  // The named refusal for the chat template and the parser sources.
  const std::string refusal = vllm::NemoChonkChatTemplateRefusal();
  CHECK(refusal.find("chat template") != std::string::npos);
  CHECK(refusal.find("vllm/parser/mistral.py") != std::string::npos);
  CHECK(refusal.find("vllm/tool_parsers/mistral_tool_parser.py") !=
        std::string::npos);
  CHECK(refusal.find("NEW-CANDIDATE-PORTS") != std::string::npos);
  CHECK(refusal.find("ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN") !=
        std::string::npos);
  std::filesystem::remove_all(dir);
}

TEST_CASE("NemoChonk FromModelDir reaches the tokenizer binding") {
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / "nemochonk-tokenizer-reach";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  std::filesystem::copy_file(FixturePath("params.json"), dir / "params.json");
  std::filesystem::copy_file(FixturePath("tekken-mini.json"),
                            dir / "tekken.json");

  vllm::entrypoints::EngineParams params;
  std::string thrown;
  try {
    (void)vllm::entrypoints::LoadedEngine::FromModelDir(dir.string(), params);
  } catch (const std::exception& e) {
    thrown = e.what();
  }
  // The binding ran and handed off to the load: the W5 lift removed the
  // loader's unconditional throw, so a directory with a readable tokenizer
  // proceeds PAST the binding to the shard open, which refuses a directory
  // that ships no shards. The tokenizer's outcome ordering is proven by the
  // mutated case below.
  CHECK(thrown.find("no *.safetensors shards found") != std::string::npos);
  CHECK(thrown.find("vision_encoder.image_token_id") == std::string::npos);

  // A [IMG] special that disagrees with vision_encoder.image_token_id is
  // refused BY THE TOKENIZER, before the shard open: this is what proves
  // the production path actually loads the binding (delete the call and the
  // message becomes the no-shards error).
  json doc = LoadJson(FixturePath("tekken-mini.json"));
  for (json& special : doc["special_tokens"]) {
    if (special["token_str"] == "[IMG]") special["rank"] = 20;
  }
  const std::string mutated = WriteTemp(doc, "nemochonk-tekken-img20.json");
  std::filesystem::copy_file(mutated, dir / "tekken.json",
                             std::filesystem::copy_options::overwrite_existing);
  thrown.clear();
  try {
    (void)vllm::entrypoints::LoadedEngine::FromModelDir(dir.string(), params);
  } catch (const std::exception& e) {
    thrown = e.what();
  }
  std::filesystem::remove_all(dir);
  std::filesystem::remove(mutated);
  CHECK(thrown.find("vision_encoder.image_token_id") != std::string::npos);
  CHECK(thrown.find("no *.safetensors shards found") == std::string::npos);
}
