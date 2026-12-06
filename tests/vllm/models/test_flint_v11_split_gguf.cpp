// vllm.cpp ORIGINAL — the FLINT v1.1 split-GGUF loader acceptance gate
// (FLINT v1.1 lane, row NEW-CANDIDATE-PORTS-flint-v11).
//
// RED FIRST: at the base of this branch the question was whether the loader's
// split-GGUF merge (src/vllm/model_executor/model_loader/gguf_reader.cpp
// GgufFile::Open) accepts a 3-shard split whose SHARD 1 IS METADATA-ONLY
// (0 tensors; all 779 weights live in shards 2 and 3). Every split container
// this tree had gated before (the v1.0 flint Q4_K_M) carries its tensors from
// shard 1, so a metadata-only head shard was unproven. The merge loop appends
// every later shard's tensor table, so the layout reads as admissible by
// construction; this test pins that empirically, plus the v1.1 hparams the
// pinned oracle dumps (see .agents/oracles/llama-cpp-flint-v11.md).
//
// Acceptance bar: metadata comes from shard 1 (the primary), the merged
// census is 57 KV pairs / 779 tensors, no duplicate-tensor refusal, the
// `flint` arch arm dispatches, and the config builder survives the ONE
// validator (ParseFlintParams) on the v1.1 numbers: 49L/2048emb/32-4 heads/
// 256e-6a + 2 shared/ff6144/expert512/shexp1024/gating2/weights_norm/
// eps1e-6/swa 513. The WEIGHT-LEVEL token gate on this container is the CPU
// port wave's job and is NOT claimed here.
#include <filesystem>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "vllm/model_executor/model_loader/gguf_reader.h"
#include "vllm/model_executor/models/flint.h"
#include "vllm/model_executor/models/flint_gguf_weights.h"
#include "vllm/transformers_utils/hf_config.h"

#ifndef FLINT_V11_GGUF_PATH
#define FLINT_V11_GGUF_PATH \
  "/mnt/models/unsloth-flint-v1.1-GGUF/BF16/flint-v1.1-BF16-00001-of-00003.gguf"
#endif

namespace {

constexpr const char* kV11Gguf = FLINT_V11_GGUF_PATH;

// Shard 1 is metadata-only; shards 2/3 carry the weights.
constexpr size_t kExpectedKvCount = 57;
constexpr size_t kExpectedTensorCount = 779;

const vllm::GgufValue* ReqKv(const vllm::GgufFile& gguf,
                             const std::string& key) {
  const vllm::GgufValue* v = gguf.FindKv(key);
  REQUIRE_MESSAGE(v != nullptr, "missing kv: " << key);
  return v;
}

uint64_t ReqUint(const vllm::GgufFile& gguf, const std::string& key) {
  const vllm::GgufValue* v = ReqKv(gguf, key);
  if (const auto* u = std::get_if<uint16_t>(&v->v)) return *u;
  if (const auto* w = std::get_if<uint32_t>(&v->v)) return *w;
  REQUIRE_MESSAGE(false, "kv not an unsigned int: " << key);
  return 0;
}

}  // namespace

TEST_CASE("flint v1.1: the loader accepts the metadata-only-shard-1 split") {
  if (!std::filesystem::exists(kV11Gguf)) {
    MESSAGE("SKIP: " << kV11Gguf << " not mounted");
    return;
  }

  // THE SPLIT MERGE: one Open on the shard-00001 path must surface the whole
  // container — shard 1's KV header merged with shards 2/3's tensor tables.
  vllm::GgufFile gguf = vllm::GgufFile::Open(kV11Gguf);

  CHECK(gguf.Tensors().size() == kExpectedTensorCount);
  CHECK(gguf.Kvs().size() == kExpectedKvCount);
  CHECK(ReqUint(gguf, "split.count") == 3);

  // The weight census by role, against the oracle's load_tensors dump.
  CHECK(gguf.Get("token_embd.weight").shape[0] == 150144);
  size_t shexp = 0, experts = 0, attn = 0, dense = 0;
  for (const vllm::GgufTensorInfo& t : gguf.Tensors()) {
    if (t.name.find("ffn_gate_inp") != std::string::npos) ++dense;
    if (t.name.find("_shexp") != std::string::npos) ++shexp;
    if (t.name.find("ffn_up_exps") != std::string::npos) ++experts;
    if (t.name.find("attn_q.weight") != std::string::npos) ++attn;
  }
  // 49 layers: one router each (minus the 2 dense-lead layers), one shared
  // expert triplet, one packed-expert triplet, one attention per layer.
  CHECK(dense == 47);
  // One shared-expert gate/up/down triplet per MoE layer (47 layers x 3).
  CHECK(shexp == 141);
  CHECK(experts == 47);
  CHECK(attn == 49);
  // A REAL v1.0 -> v1.1 container difference, pinned off the bytes: v1.0
  // packed expert_shared_count = 2 as a rank-3 [2, 2048, 512] matrix; v1.1
  // stores ONE rank-2 ne=[1024, 2048] shared expert of double width
  // (expert_shared_feed_forward_length = 1024). The flint weights loader's
  // shexp expectations are the CPU port wave's problem, not this gate's.
  const vllm::GgufTensorInfo& sh0 = gguf.Get("blk.2.ffn_gate_shexp.weight");
  CHECK(sh0.shape.size() == 2);
  CHECK(sh0.shape[0] == 1024);
  CHECK(sh0.shape[1] == 2048);
}

TEST_CASE("flint v1.1: the flint arm parses the v1.1 hparams") {
  if (!std::filesystem::exists(kV11Gguf)) {
    MESSAGE("SKIP: " << kV11Gguf << " not mounted");
    return;
  }
  vllm::GgufFile gguf = vllm::GgufFile::Open(kV11Gguf);
  REQUIRE(vllm::IsFlintGguf(gguf));
  const vllm::HfConfig config = vllm::FlintHfConfigFromGguf(gguf);
  const vllm::FlintParams p = vllm::ParseFlintParams(config);
  // The oracle's print_info dump, verbatim numbers.
  CHECK(p.hidden_size == 2048);
  CHECK(p.num_hidden_layers == 49);
  CHECK(p.num_attention_heads == 32);
  CHECK(p.num_key_value_heads == 4);
  CHECK(p.head_dim == 128);
  CHECK(p.sliding_window == 513);
  CHECK(p.vocab_size == 150144);
  CHECK(p.num_experts == 256);
  CHECK(p.num_experts_per_tok == 6);
  CHECK(p.moe_intermediate_size == 512);
  CHECK(p.shared_expert_intermediate_size == 1024);
  // The v1.1 schedule is the FILE's own sliding_window_pattern, read off the
  // container header and confirmed against the oracle's load_tensors dump
  // (70/2 = 35 is_swa = 1 lines, 30/2 = 14 is_swa = 0): the SAME FFSSSF
  // schedule as v1.0 — full at {0, 1, 48} and {l >= 5, l % 4 == 1}, 35
  // sliding. The lane's earlier "44 SWA + 5 full" note was a miscount of the
  // oracle log; the bytes and the oracle agree on 35/14, and this test pins
  // the FILE, not the prose.
  size_t sliding = 0;
  for (int64_t l = 0; l < p.num_hidden_layers; ++l) {
    CHECK(p.LayerHasRope(l) == p.IsSlidingLayer(l));
    const bool full = l == 0 || l == 1 || l == 48 || (l >= 5 && l % 4 == 1);
    CHECK(p.IsSlidingLayer(l) == !full);
    if (p.IsSlidingLayer(l)) ++sliding;
  }
  CHECK(sliding == 35);
}
