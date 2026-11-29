// Kolibri-1.1 U3: shared-KV consumers must resolve the SOURCE layer's KV-cache
// entry, not their own.
//
// Red-first capture of the exactly-zero attn_out defect localized by the
// 2026-11-29 stage probe (u3probe/probe.tsv): the legacy engine allocates one
// paged KV buffer per layer while the 1.1 registry publishes one group per KV
// SOURCE, so a consumer layer (kv_source_map[l] != l: 9->4, 14->4, 34->29,
// 39->29, 44->29, 49->4) read its own never-written buffer — V read 0, the
// attention core output was EXACTLY zero, and the oracle taps (which read the
// source layer's cells, kolibri1.cpp build_attn_sparse) diverged at relRMS
// 1.000. The mask was proven healthy (kept cells 1..nkv on every layer).
//
// The oracle guarantee this mirrors: a shared-KV layer's attention reads the
// donor layer's cache (llama.cpp PR #32891 clones the source layer's K/V into
// the consumer's graph). The probe evidence:
// docs/bench-evidence/kolibri11-u3-oracle-20261125/kv-source-probe-20261129.txt
#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "vllm/model_executor/models/kolibri1_forward.h"

namespace {

// The pinned Kolibri-1.1 Q4_K_M kv_source_map (GGUF
// kolibri1.attention.kv_source_map, 50 layers).
std::vector<int64_t> PinnedKvSourceMap() {
  return {0, 1, 2, 3, 4, 5, 6, 7, 8, 4,  10, 11, 12, 13, 4,  15, 16,
          17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
          32, 33, 29, 35, 36, 37, 38, 29, 40, 41, 42, 43, 29, 45, 46,
          47, 48, 4};
}

std::vector<std::string> LayerNames(int64_t n) {
  std::vector<std::string> names;
  for (int64_t l = 0; l < n; ++l)
    names.push_back("model.layers." + std::to_string(l) + ".self_attn");
  return names;
}

}  // namespace

TEST_CASE("kolibri11 shared-KV consumer resolves its source layer's cache entry") {
  const std::vector<std::string> names = LayerNames(50);
  vllm::MultiKvCacheIndex mk;
  mk.layer_names = &names;
  const std::vector<int64_t> src = PinnedKvSourceMap();

  // Every consumer must land on the SAME entry its source resolves to.
  const auto entry = [&](int64_t l) {
    return vllm::Kolibri1KvEntryForLayer(&mk, 50, src, l);
  };
  CHECK(entry(4) == entry(4));
  CHECK(entry(9) == entry(4));
  CHECK(entry(14) == entry(4));
  CHECK(entry(49) == entry(4));
  CHECK(entry(34) == entry(29));
  CHECK(entry(39) == entry(29));
  CHECK(entry(44) == entry(29));
  // Owners and out-of-map layers resolve to themselves.
  CHECK(entry(0) == entry(0));
  CHECK(entry(0) == 0);
  CHECK(entry(5) == 5);
  CHECK(entry(19) == 19);
  CHECK(entry(29) == 29);
}

TEST_CASE("kolibri11 kv entry resolves positionally without the by-name channel") {
  const std::vector<int64_t> src = PinnedKvSourceMap();
  CHECK(vllm::Kolibri1KvEntryForLayer(nullptr, 50, src, 9) == 4);
  CHECK(vllm::Kolibri1KvEntryForLayer(nullptr, 50, src, 44) == 29);
  CHECK(vllm::Kolibri1KvEntryForLayer(nullptr, 50, src, 7) == 7);
  // An empty map degrades to the 1.0 identity (attn_kv[layer]).
  std::vector<int64_t> empty;
  CHECK(vllm::Kolibri1KvEntryForLayer(nullptr, 50, empty, 9) == 9);
  // Out-of-range source refuses rather than reading a neighbour's cache.
  CHECK_THROWS(vllm::Kolibri1KvEntryForLayer(nullptr, 50, src, 60));
}
