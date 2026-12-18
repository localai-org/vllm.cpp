// vllm.cpp ORIGINAL - NemoChonk (Mistral 5 Nano) tokenizer binding: Tekken v15
// on the shared tokenizer engine, the reserved image-span ids, and the named
// refusal for the chat template and parsers this checkpoint does not ship.
//
// Owning row NEW-CANDIDATE-PORTS, issue
// ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN.
// Upstream references: mistral-common's Tekkenizer (the id layout) and
// Mistral's vLLM fork (.agents/oracles/mistral5-vllm-fork.md),
// vllm/tokenizers/mistral.py @ 16916ca8 (BOS policy, apply_chat_template).
#pragma once

#include <cstdint>
#include <string>

#include "vllm/model_executor/models/nemochonk.h"
#include "vllm/tokenizer/tokenizer.h"

namespace vllm {

// The loaded tokenizer plus the ids the image span reserves. A field is -1 when
// the tokenizer was not loaded (neither tokenizer.json nor tekken.json exists),
// which the W0 forward refusal then owns.
struct NemoChonkTokenizer {
  // Empty() is the only default-constructible form of tok::Tokenizer (its
  // default constructor is private), so it is the member's initializer.
  tok::Tokenizer tokenizer = tok::Tokenizer::Empty();
  int32_t image_token_id = -1;
  int32_t image_break_token_id = -1;
  int32_t image_end_token_id = -1;
};

// Loads `<model_dir>/tokenizer.json` when present, else
// `<model_dir>/tekken.json` (Tekken v15), and cross-checks the `[IMG]`,
// `[IMG_BREAK]` and `[IMG_END]` special ids against
// `config.vision_encoder`. Throws std::runtime_error on a tokenizer the engine
// cannot read or an id disagreement.
NemoChonkTokenizer LoadNemoChonkTokenizer(const std::string& model_dir,
                                          const NemoChonkConfig& config);

// The named refusal for the chat template, the reasoning parser and the
// tool-call parser: the checkpoint publishes no chat_template, and the fork's
// parser sources are not mirrored in this tree yet.
std::string NemoChonkChatTemplateRefusal();

}  // namespace vllm
