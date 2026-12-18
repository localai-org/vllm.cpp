// NemoChonk Tekken v15 tokenizer binding. See nemochonk_tokenizer.h.
#include "vllm/model_executor/models/nemochonk_tokenizer.h"

#include <filesystem>
#include <stdexcept>
#include <string>

#include "vllm/transformers_utils/tokenizer_files.h"

namespace vllm {
namespace {

namespace fs = std::filesystem;

// The id of the special `text`, and it must equal the id params.json reserves.
// The checkpoint's vision ids are Tekken SPECIAL RANKS (10/12/13), so the two
// sources must agree; a disagreement means one of them moved.
int32_t ResolveSpecial(const tok::Tokenizer& tokenizer, const char* text,
                       int64_t declared, const char* field) {
  int32_t found = -1;
  for (const tok::SpecialToken& t : tokenizer.AddedTokens()) {
    if (t.text == text) {
      found = t.id;
      break;
    }
  }
  if (found < 0) {
    throw std::runtime_error(
        std::string("NemoChonk: the tokenizer has no \"") + text +
        "\" special token, which vision_encoder." + field + " reserves");
  }
  if (declared >= 0 && found != declared) {
    throw std::runtime_error(
        std::string("NemoChonk: \"") + text + "\" is id " +
        std::to_string(found) + " in the tokenizer but vision_encoder." + field +
        " reserves " + std::to_string(declared));
  }
  return found;
}

}  // namespace

NemoChonkTokenizer LoadNemoChonkTokenizer(const std::string& model_dir,
                                          const NemoChonkConfig& config) {
  NemoChonkTokenizer out;
  const fs::path dir(model_dir);
  // The generic HF form wins when present: it is what every other model in the
  // tree loads. The checkpoint ships only tekken.json, so Tekken is the arm
  // that actually runs for it.
  const fs::path json_path = ResolveTokenizerFile(dir, "tokenizer.json");
  const fs::path tekken_path = dir / "tekken.json";
  if (fs::exists(json_path)) {
    out.tokenizer = tok::Tokenizer::FromHfJson(json_path.string());
  } else if (fs::exists(tekken_path)) {
    out.tokenizer = tok::Tokenizer::FromTekkenJson(tekken_path.string());
  } else {
    // Empty(): Encode/Decode are never called on it, and the W0 forward
    // refusal owns the outcome.
    return out;
  }
  out.image_token_id = ResolveSpecial(out.tokenizer, "[IMG]",
                                      config.vision_encoder.image_token_id,
                                      "image_token_id");
  out.image_break_token_id =
      ResolveSpecial(out.tokenizer, "[IMG_BREAK]",
                     config.vision_encoder.image_break_token_id,
                     "image_break_token_id");
  out.image_end_token_id =
      ResolveSpecial(out.tokenizer, "[IMG_END]",
                     config.vision_encoder.image_end_token_id,
                     "image_end_token_id");
  return out;
}

std::string NemoChonkChatTemplateRefusal() {
  return "NemoChonk ships no chat template, and its reasoning and tool-call "
         "parsers are not mirrored yet. Mistral's vLLM fork "
         "(mistral/Mistral5-NemoChonk-Preview @ 16916ca8) carries them in "
         "vllm/tokenizers/mistral.py (apply_chat_template), "
         "vllm/parser/mistral.py, vllm/reasoning/mistral_reasoning_parser.py "
         "and vllm/tool_parsers/mistral_tool_parser.py. Row "
         "NEW-CANDIDATE-PORTS, issue ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN.";
}

}  // namespace vllm
