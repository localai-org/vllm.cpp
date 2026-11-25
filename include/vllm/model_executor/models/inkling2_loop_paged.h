// vllm.cpp ORIGINAL — the `inkling2_loop` one-sequence CPU paged forward,
// row NEW-CANDIDATE-PORTS W1. Mirrors llama.cpp abca69200 inkling2-loop.cpp:76-123
// (prelude, fixed passes, coda) and inkling2.cpp:290-470 (per-layer graph).
#pragma once

#include "vllm/model_executor/models/inkling2_loop.h"
#include "vllm/model_executor/models/model_registry.h"
#include "vllm/model_executor/models/qwen3_5.h"

namespace vllm {

// Serve one [padded vocab] logit row: copy the unpadded scores (with the
// oracle's softcap) and make every padding slot -inf so a greedy sampler over
// config.vocab_size can never return an id the oracle does not score.
void Inkling2LoopServeLogits(float* out, const float* scores, int64_t vocab,
                             int64_t vocab_padded, float softcap);

// Derive a loop cache slot's (physical layer, pass, packed cache offset).
// The packed offset selects a disjoint KV head plane and short-conv channel
// block inside the single published cache; the forward and its disjointness
// test both call this one derivation.
void Inkling2LoopSlotLayout(const Inkling2LoopParams& p, int64_t slot,
                            int64_t* phys, int64_t* pass, int64_t* packed);

ForwardLogits Inkling2LoopPagedForward(const Inkling2LoopWeights& w,
                                       const Inkling2LoopParams& p,
                                       const ModelForwardInput& input);

}  // namespace vllm
