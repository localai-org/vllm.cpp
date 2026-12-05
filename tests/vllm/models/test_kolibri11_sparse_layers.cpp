// Kolibri-1.1 U3: the sparse-attention layer set is EVERY non-swa layer, not
// the indexer.types subset.
//
// Red-first capture of the L24 divergence localized by the 2026-11-29 stage
// proof at (layer 24, decode 0, raw prompt token 325): the oracle's graph
// constructor dispatches build_attn_sparse on every non-swa layer
// (kolibri1.cpp: `if (inp_sparse && !hparams.is_swa(il))`, layer set
// {4,9,14,19,24,29,34,39,44,49} from sliding_window_pattern), so layer 24 —
// a full-attention layer that is NOT an indexer-full layer — rounds its K/V
// to NVFP4 before the cache write and routes through the candidate mask and
// lightning top-k. Our tree gated the whole sparse path on
// attention.indexer.types (the indexer-full subset {4,14,19,29}), so at
// layer 24 we wrote UNROUNDED K/V and ran plain causal attention: our
// kvwrite_v-24 dump holds continuous values (-0.153, 0.0252 ...) while the
// oracle grid at an indexer-full layer holds NVFP4 steps (3.375, 1.6875 ...),
// and attn_out-24 diverged at relRMS 4.9e-2 with all upstream legs ULP.
//
// The oracle guarantee this mirrors: sparse attention (NVFP4 K/V cache,
// candidate mask, indexer top-k) applies to every non-sliding layer;
// indexer.types only marks the subset that additionally builds the block
// pool (llama.cpp PR #32891 kolibri1.cpp load_arch_hparams / graph ctor).
// Stage-proof evidence:
// docs/bench-evidence/kolibri11-u3-oracle-20261125/sparse-layer-set-20261129.txt
#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "vllm/model_executor/models/kolibri1.h"

namespace {

// The pinned Kolibri-1.1 Q4_K_M sliding_window_pattern (GGUF
// kolibri1.attention.sliding_window_pattern, 50 layers): 1 = swa.
std::vector<int64_t> PinnedSwaPattern() {
  return {1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1,
          1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1,
          0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0};
}

// The pinned Kolibri-1.1 Q4_K_M indexer.types (GGUF
// kolibri1.attention.indexer.types, 50 layers): 1 = indexer-full.
std::vector<int64_t> PinnedIndexerTypes() {
  std::vector<int64_t> t(50, 0);
  for (int64_t l : {4, 14, 19, 29}) t[static_cast<size_t>(l)] = 1;
  return t;
}

vllm::Kolibri1Params PinnedParams() {
  vllm::Kolibri1Params p;
  const auto swa = PinnedSwaPattern();
  const auto idx = PinnedIndexerTypes();
  for (int64_t l = 0; l < static_cast<int64_t>(swa.size()); ++l) {
    if (idx[static_cast<size_t>(l)] != 0) {
      p.layer_types.push_back("indexed_attention");
    } else {
      p.layer_types.push_back(swa[static_cast<size_t>(l)] != 0
                                  ? "sliding_attention"
                                  : "full_attention");
    }
  }
  p.indexer_types = idx;
  return p;
}

}  // namespace

TEST_CASE("kolibri11 sparse path covers every non-swa layer") {
  const vllm::Kolibri1Params p = PinnedParams();

  // The oracle sparse set: every non-swa layer.
  const std::vector<int64_t> oracle_sparse = {4,  9,  14, 19, 24, 29, 34,
                                              39, 44, 49};
  for (int64_t l = 0; l < 50; ++l) {
    const bool want =
        std::find(oracle_sparse.begin(), oracle_sparse.end(), l) !=
        oracle_sparse.end();
    CAPTURE(l);
    const bool got = p.IsSparseLayer(l);
    CHECK(got == want);
  }
  // indexer-full is the strict subset that builds the block pool.
  const bool full_all = p.IsIndexerFull(4) && p.IsIndexerFull(14) &&
                        p.IsIndexerFull(19) && p.IsIndexerFull(29);
  CHECK(full_all);
  const bool reindexer_not_full = !p.IsIndexerFull(24) && !p.IsIndexerFull(9);
  CHECK(reindexer_not_full);
  const bool sparse_but_not_full = p.IsSparseLayer(24) && !p.IsIndexerFull(24);
  CHECK(sparse_but_not_full);
}
