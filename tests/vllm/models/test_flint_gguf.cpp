// vllm.cpp ORIGINAL — the flint GGUF arm's gate.
// (.agents/specs/flint-gguf-arm.md, row MODEL-TEXT-FLINT wave 2, issue
// ISSUE-LOCAL-01M5PRSC2E4VR54HBSWFPMN37E.)
//
// RED FIRST: at the base of this branch the published container was refused
// by the top-level GGUF dispatch as "not supported by this build" and the
// registry's own loader refused GGUF by name (the W1 refusal,
// src/vllm/model_executor/models/flint.cpp LoadFlintForCausalLM); the
// published Q4_K_M is refused before this row, it loads after.
//
// THE TOKEN GATE: golden greedy chains captured from the PINNED
// llama-cpp-flint oracle (PR #30928 head 1b44e30775dcb2f93952116b05f89e5bd797fb00,
// scripts/gen-flint-goldens.py) on the published Q4_K_M container, replayed
// through the PRODUCTION entry point — ModelRegistry::Resolve, ::Load with
// ModelSource::FromGguf, ::Forward — never by constructing FlintWeights by
// hand. Band: a divergent step is adjudicated by OUR second-best logit gap
// (the kolibri1 contract verbatim); the band is 2.5 nats, the measured
// envelope W1's synthetic gate and the kolibri1 W3 gate use, not re-derived.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <doctest/doctest.h>

#include "vllm/model_executor/model_loader/gguf_reader.h"
#include "vllm/tokenizer/tokenizer.h"
#include "vllm/model_executor/models/flint.h"
#include "vllm/model_executor/models/flint_gguf_weights.h"
#include "vllm/model_executor/models/model_registry.h"
#include "vllm/model_executor/models/qwen3_5.h"  // ForwardLogits
#include "vllm/transformers_utils/hf_config.h"
#include "vt/device.h"
#include "vt/dtype.h"

#ifndef FLINT_GOLDENS
#define FLINT_GOLDENS "tests/vllm/models/flint_goldens_q4_k_m.json"
#endif

#ifndef FLINT_GGUF_PATH
#define FLINT_GGUF_PATH "/mnt/models/flint-GGUF/flint-Q4_K_M.gguf"
#endif

namespace {

constexpr const char* kPublishedGguf = FLINT_GGUF_PATH;
// The house band (test_kolibri1_w3.cpp / the W1 synthetic gate), NOT
// re-derived here.
constexpr double kLogitBand = 2.5;

using vllm::HfConfig;
using Logits = std::vector<float>;

nlohmann::json LoadGoldens() {
  std::ifstream in(FLINT_GOLDENS);
  REQUIRE_MESSAGE(in, "goldens not found at " << FLINT_GOLDENS);
  return nlohmann::json::parse(
      std::string((std::istreambuf_iterator<char>(in)),
                  std::istreambuf_iterator<char>()));
}

}  // namespace

TEST_CASE("flint gguf: the config builder maps the file's own metadata") {
  if (!std::filesystem::exists(kPublishedGguf)) {
    MESSAGE("SKIP: " << kPublishedGguf << " not mounted");
    return;
  }
  vllm::GgufFile gguf = vllm::GgufFile::Open(kPublishedGguf);
  REQUIRE(vllm::IsFlintGguf(gguf));
  const HfConfig config = vllm::FlintHfConfigFromGguf(gguf);
  // ParseFlintParams is the ONE validator; the builder's mapping must
  // survive it, including the layer schedule read off the file's own
  // sliding_window_pattern.
  const vllm::FlintParams p = vllm::ParseFlintParams(config);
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
  CHECK(p.mlp_only_layers == std::vector<int64_t>{0, 1});
  CHECK(p.LayerHasRope(0) == false);
  // The file's own pattern, read off the container header (2026-10-24):
  // 14 full-attention layers at {0, 1, 48} ∪ {l >= 5, l ≡ 1 (mod 4)} — the
  // FFSSSF repeat — 35 sliding. The mapping test pins the FILE, not a
  // re-derived formula.
  for (int64_t l = 0; l < 49; ++l) {
    const bool full = l == 0 || l == 1 || l == 48 || (l >= 5 && l % 4 == 1);
    CHECK(p.IsSlidingLayer(l) == !full);
    CHECK(p.LayerHasRope(l) == p.IsSlidingLayer(l));
  }
}

// The `flint` pre-tokenizer mapping: our Encode must reproduce the ORACLE'S
// OWN prompt ids (the goldens carry them), byte for byte, on every gate
// prompt. A mis-mapped split pattern or vocab would show here.
TEST_CASE("flint gguf: the tokenizer reproduces the oracle's prompt ids") {
  if (!std::filesystem::exists(kPublishedGguf)) {
    MESSAGE("SKIP: " << kPublishedGguf << " not mounted");
    return;
  }
  const nlohmann::json g = LoadGoldens();
  vllm::GgufFile gguf = vllm::GgufFile::Open(kPublishedGguf);
  vllm::tok::Tokenizer tok = vllm::tok::Tokenizer::FromGguf(gguf);
  for (const auto& p : g.at("prompts")) {
    std::vector<int32_t> want;
    for (const auto& v : p.at("input_ids")) want.push_back(v.get<int32_t>());
    const std::vector<int32_t> got =
        tok.Encode(p.at("prompt").get<std::string>());
    CHECK_MESSAGE(got == want, "prompt '" << p.at("prompt").get<std::string>()
                                          << "'");
  }
}

// THE TOKEN GATE.
TEST_CASE("flint gguf: the published Q4_K_M replays the oracle golden run") {
  if (!std::filesystem::exists(kPublishedGguf)) {
    MESSAGE("SKIP: " << kPublishedGguf << " not mounted");
    return;
  }
  const nlohmann::json g = LoadGoldens();

  vllm::GgufFile gguf = vllm::GgufFile::Open(kPublishedGguf);
  const HfConfig config = vllm::FlintHfConfigFromGguf(gguf);
  MESSAGE("resolving the registry entry...");
  const vllm::ModelRegistration& reg = vllm::ModelRegistry::Resolve(config);
  REQUIRE(reg.architecture == "FlintForCausalLM");
  MESSAGE("loading the published Q4_K_M container through the registry...");
  vllm::ModelSource source = vllm::ModelSource::FromGguf(
      gguf, vt::DeviceType::kCPU);
  std::unique_ptr<vllm::LoadedModel> model =
      vllm::ModelRegistry::Load(config, source);
  REQUIRE(model != nullptr);
  MESSAGE("weights loaded");

  vt::Queue queue{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
  std::vector<vllm::PagedKvCache> attn_kv;   // the reference forward keeps its own host cache
  std::vector<vllm::GdnStateCache> gdn_state;

  int64_t argmax_matches = 0;
  int64_t argmax_total = 0;
  int64_t near_ties = 0;
  int64_t flips = 0;
  int64_t hard_flips = 0;
  double worst_gap = 0.0;

  for (const auto& p : g.at("prompts")) {
    const std::string prompt = p.at("prompt").get<std::string>();
    std::vector<int32_t> ids;
    for (const auto& v : p.at("input_ids")) ids.push_back(v.get<int32_t>());
    std::vector<int32_t> golden;
    for (const auto& v : p.at("generated_ids")) golden.push_back(v.get<int32_t>());

    // Greedy replay, first divergence adjudicates — the kolibri1 contract.
    bool diverged = false;
    double diverge_gap = 0.0;
    int32_t diverge_step = -1;
    for (int32_t step = 0; step < static_cast<int32_t>(golden.size()) && !diverged; ++step) {
      std::vector<int32_t> positions(static_cast<size_t>(ids.size()));
      for (int64_t i = 0; i < static_cast<int64_t>(ids.size()); ++i)
        positions[static_cast<size_t>(i)] = static_cast<int32_t>(i);
      std::vector<int32_t> logits_indices;
      vllm::v1::CommonAttentionMetadata meta;
      meta.num_reqs = 1;
      meta.num_actual_tokens = static_cast<int>(ids.size());
      meta.max_query_len = static_cast<int>(ids.size());
      meta.max_seq_len = static_cast<int>(ids.size());
      meta.causal = true;
      vllm::v1::GDNAttentionMetadata gdn{};
      vllm::ModelForwardInput input{
          .token_ids = ids,
          .positions = positions,
          .attn_meta = meta,
          .gdn_meta = gdn,
          .attn_kv = attn_kv,
          .gdn_state = gdn_state,
          .config = config,
          .queue = queue,
          .logits_indices = logits_indices,
          .num_reqs = 1,
      };
      vllm::ForwardLogits fl = vllm::ModelRegistry::Forward(*model, input);
      REQUIRE(fl.host.size() ==
              static_cast<size_t>(fl.rows * fl.vocab));
      const int64_t last = (fl.rows - 1) * fl.vocab;
      const int32_t got = static_cast<int32_t>(
          std::max_element(fl.host.begin() + last, fl.host.end()) -
          (fl.host.begin() + last));
      const int32_t want = golden[static_cast<size_t>(step)];
      ++argmax_total;
      if (got == want) {
        ++argmax_matches;
      } else {
        ++flips;
        const float top1 = fl.host[static_cast<size_t>(last + want)];
        float second = -std::numeric_limits<float>::infinity();
        for (int64_t n = last; n < last + fl.vocab; ++n)
          if (fl.host[static_cast<size_t>(n)] > second)
            second = fl.host[static_cast<size_t>(n)];
        diverge_gap = second - top1;
        diverge_step = step;
        worst_gap = std::max(worst_gap, static_cast<double>(diverge_gap));
        diverged = true;
        if (diverge_gap <= kLogitBand) {
          ++near_ties;
        } else {
          ++hard_flips;
          MESSAGE("HARD flip at prompt '" << prompt << "' step " << step
                                          << ": got " << got << " want " << want
                                          << " (gap " << diverge_gap
                                          << " > band " << kLogitBand << ")");
        }
      }
      ids.push_back(got);
    }
    if (diverged)
      MESSAGE("chain '" << prompt << "' diverged at step " << diverge_step
                        << " with gap " << diverge_gap << " (band "
                        << kLogitBand << ") — adjudicated as "
                        << (diverge_gap <= kLogitBand ? "NEAR-TIE"
                                                      : "HARD MISMATCH"));
  }

  MESSAGE("token gate: " << argmax_matches << "/" << argmax_total
                         << " greedy tokens exact, " << flips << " flips ("
                         << near_ties << " near-tie, " << hard_flips
                         << " hard), worst gap " << worst_gap);
  CHECK(hard_flips == 0);
}

// THE KEEP-QUANT PAGED TOKEN GATE (FLINT-KQ-CPU-DISPATCH, spec
// .agents/specs/flint-kq-cpu-dispatch.md). The same llama.cpp oracle goldens,
// but the tree loads with VT_FLINT_KEEP_QUANT=1 and the step enters through
// the PAGED arm (ModelRegistry::Forward with hand-built per-layer KV caches,
// the tensors the LLMEngine runner hands the model) — the arm that refused
// this tree by name before the row. Adjudication is the test_flint_gguf
// contract shape verbatim: llama.cpp uses integer block dots and we may not,
// so token-exactness is NOT expected — every divergence is adjudicated by OUR
// second-best logit gap against the house 2.5-nat band, and the gate is
// 0 hard flips.
namespace {
struct KeepQuantEnv {
  KeepQuantEnv() { setenv("VT_FLINT_KEEP_QUANT", "1", 1); }
  ~KeepQuantEnv() { unsetenv("VT_FLINT_KEEP_QUANT"); }
};
}  // namespace

TEST_CASE("flint keepquant: the paged arm replays the oracle golden in-band") {
  if (!std::filesystem::exists(kPublishedGguf)) {
    MESSAGE("SKIP: " << kPublishedGguf << " not mounted");
    return;
  }
  const nlohmann::json g = LoadGoldens();

  KeepQuantEnv env;
  vllm::GgufFile gguf = vllm::GgufFile::Open(kPublishedGguf);
  const HfConfig config = vllm::FlintHfConfigFromGguf(gguf);
  const vllm::FlintParams p = vllm::ParseFlintParams(config);
  const vllm::ModelRegistration& reg = vllm::ModelRegistry::Resolve(config);
  REQUIRE(reg.architecture == "FlintForCausalLM");
  vllm::ModelSource source =
      vllm::ModelSource::FromGguf(gguf, vt::DeviceType::kCPU);
  std::unique_ptr<vllm::LoadedModel> model =
      vllm::ModelRegistry::Load(config, source);
  REQUIRE(model != nullptr);

  // REVIEW M5 REPAIR — the TREE-IDENTITY gate. The token gate below proves
  // "the paged arm serves in-band", not "the keep-quant tree served": a
  // loader that silently ignored VT_FLINT_KEEP_QUANT (the bf16 arm) would
  // pass it unchanged. Assert on the loaded tree itself — dtype checks only,
  // no data scan. A routed-expert gate tower and the head must carry block
  // encodings, exactly what LoadFlintKeepQuantFromGguf keeps and
  // LoadFlintFromGguf expands.
  const vllm::FlintWeights& kq_tree = vllm::FlintLoadedModelWeights(*model);
  REQUIRE(vt::IsBlockQuant(kq_tree.lm_head.dtype));
  bool expert_block = false;
  vt::DType expert_dtype = vt::DType::kBF16;
  for (const auto& lw : kq_tree.layers) {
    if (lw.moe.experts.empty()) continue;
    expert_dtype = lw.moe.experts.front().gate_proj.w.dtype;
    expert_block = vt::IsBlockQuant(expert_dtype);
    if (expert_block) break;
  }
  REQUIRE_MESSAGE(expert_block,
                  "keepquant tree identity: no routed-expert gate tower "
                  "carries a block encoding — the loader served the bf16 arm");
  MESSAGE("keepquant tree identity: expert gate_proj dtype "
          << vt::Name(expert_dtype) << " (block), lm_head dtype "
          << vt::Name(kq_tree.lm_head.dtype) << " (block)");

  vt::Queue queue{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
  // FLINT-CPU-ROPE-CACHE: the paged arm reads the shared cos|sin table Prepare
  // builds, so this gate runs the cached rotation rather than the inline
  // fallback.
  vllm::ModelRegistry::Prepare(*model, config, queue);

  // One per-layer KV cache set: [num_blocks, 2, bs, hkv, dh] bf16 pages, the
  // test_flint_paged.cpp KvSet shape at the published container's dims.
  constexpr int64_t kBs = 16;
  constexpr int64_t kNumBlocks = 64;
  const int64_t page =
      2 * kBs * p.num_key_value_heads * p.head_dim *
      static_cast<int64_t>(sizeof(uint16_t));
  std::vector<std::vector<uint8_t>> kv_storage;
  std::vector<vllm::PagedKvCache> attn_kv;
  for (int64_t l = 0; l < p.num_hidden_layers; ++l) {
    kv_storage.emplace_back(static_cast<size_t>(kNumBlocks * page), 0);
    vllm::PagedKvCache kv;
    kv.data = kv_storage.back().data();
    kv.dtype = vt::DType::kBF16;
    kv.num_blocks = kNumBlocks;
    kv.block_size = kBs;
    kv.num_kv_heads = p.num_key_value_heads;
    kv.head_size = p.head_dim;
    attn_kv.push_back(kv);
  }

  int64_t matches = 0;
  int64_t total = 0;
  int64_t near_ties = 0;
  int64_t hard_flips = 0;
  double worst_gap = 0.0;

  for (const auto& pr : g.at("prompts")) {
    const std::string prompt = pr.at("prompt").get<std::string>();
    std::vector<int32_t> ids;
    for (const auto& v : pr.at("input_ids")) ids.push_back(v.get<int32_t>());
    std::vector<int32_t> golden;
    for (const auto& v : pr.at("generated_ids"))
      golden.push_back(v.get<int32_t>());

    bool diverged = false;
    double diverge_gap = 0.0;
    for (int32_t step = 0;
         step < static_cast<int32_t>(golden.size()) && !diverged; ++step) {
      const int64_t t = static_cast<int64_t>(ids.size());
      std::vector<int32_t> positions(static_cast<size_t>(t));
      for (int64_t i = 0; i < t; ++i)
        positions[static_cast<size_t>(i)] = static_cast<int32_t>(i);
      vllm::v1::CommonAttentionMetadata meta;
      meta.num_reqs = 1;
      meta.num_actual_tokens = static_cast<int>(t);
      meta.max_query_len = static_cast<int>(t);
      meta.max_seq_len = static_cast<int>(t);
      meta.seq_lens = {static_cast<int32_t>(t)};
      meta.seq_lens_cpu = meta.seq_lens;
      meta.num_computed_tokens_cpu = {0};
      meta.query_start_loc = {0, static_cast<int32_t>(t)};
      meta.query_start_loc_cpu = meta.query_start_loc;
      meta.causal = true;
      meta.block_table_num_cols = static_cast<int32_t>(kNumBlocks);
      for (int32_t b = 0; b < static_cast<int32_t>(kNumBlocks); ++b)
        meta.block_table_tensor.push_back(b);
      meta.slot_mapping.reserve(static_cast<size_t>(t));
      for (int64_t i = 0; i < t; ++i)
        meta.slot_mapping.push_back(i);
      vllm::v1::GDNAttentionMetadata gdn{};
      std::vector<vllm::GdnStateCache> empty_gdn;
      vllm::ModelForwardInput input{
          .token_ids = ids,
          .positions = positions,
          .attn_meta = meta,
          .gdn_meta = gdn,
          .attn_kv = attn_kv,
          .gdn_state = empty_gdn,
          .config = config,
          .queue = queue,
          .logits_indices = {},
          .num_reqs = 1,
      };
      vllm::ForwardLogits fl = vllm::ModelRegistry::Forward(*model, input);
      // The paged arm returns DEVICE logits (the sampler contract); download.
      std::vector<float> host(static_cast<size_t>(fl.rows * fl.vocab));
      {
        vt::Backend& be = vt::GetBackend(queue.device.type);
        be.Synchronize(queue);
        be.Copy(queue, host.data(), fl.device_tensor.data,
                host.size() * sizeof(float));
      }
      const int64_t last = (fl.rows - 1) * fl.vocab;
      const int32_t got = static_cast<int32_t>(
          std::max_element(host.begin() + last, host.end()) -
          (host.begin() + last));
      const int32_t want = golden[static_cast<size_t>(step)];
      ++total;
      if (got == want) {
        ++matches;
      } else {
        const float top1 = host[static_cast<size_t>(last + want)];
        float second = -std::numeric_limits<float>::infinity();
        for (int64_t n = last; n < last + fl.vocab; ++n)
          if (host[static_cast<size_t>(n)] > second)
            second = host[static_cast<size_t>(n)];
        diverge_gap = static_cast<double>(second - top1);
        worst_gap = std::max(worst_gap, diverge_gap);
        diverged = true;
        if (diverge_gap <= kLogitBand) {
          ++near_ties;
        } else {
          ++hard_flips;
          MESSAGE("HARD flip at prompt '" << prompt << "' step " << step
                                          << ": got " << got << " want " << want
                                          << " (gap " << diverge_gap
                                          << " > band " << kLogitBand << ")");
        }
      }
      ids.push_back(got);
    }
    if (diverged)
      MESSAGE("chain '" << prompt << "' diverged with gap " << diverge_gap
                        << " — adjudicated as "
                        << (diverge_gap <= kLogitBand ? "NEAR-TIE"
                                                      : "HARD MISMATCH"));
  }

  MESSAGE("keepquant paged token gate: " << matches << "/" << total
                                         << " greedy tokens exact, "
                                         << near_ties << " near-tie, "
                                         << hard_flips << " hard, worst gap "
                                         << worst_gap);
  CHECK(hard_flips == 0);
}

// FLINT-KQ-ROUTED-GROUPED: the DECODE-shaped reachability gate. At t == 1 the
// keep-quant routed tier takes the grouped GEMM branch
// (src/vllm/model_executor/models/flint.cpp FlintMoeBlock); every other
// serving test feeds the whole sequence (t > 1) and never reaches it. This
// test prefills a short prompt, then decodes ONE token through the production
// entry point, and asserts (i) the branch actually ran (a counter the test
// reads; no production env knob) and (ii) its output equals the per-expert
// path's, bit for bit, on the same weights (the same forward with the grouped
// branch forced off through the test-only override).
TEST_CASE("flint keepquant: a decode step reaches the grouped routed branch and "
          "matches the per-expert path bitwise") {
  if (!std::filesystem::exists(kPublishedGguf)) {
    MESSAGE("SKIP: " << kPublishedGguf << " not mounted");
    return;
  }
  KeepQuantEnv env;
  vllm::GgufFile gguf = vllm::GgufFile::Open(kPublishedGguf);
  const HfConfig config = vllm::FlintHfConfigFromGguf(gguf);
  const vllm::FlintParams p = vllm::ParseFlintParams(config);
  vllm::ModelSource source =
      vllm::ModelSource::FromGguf(gguf, vt::DeviceType::kCPU);
  std::unique_ptr<vllm::LoadedModel> model =
      vllm::ModelRegistry::Load(config, source);
  REQUIRE(model != nullptr);
  vt::Queue queue{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};

  constexpr int64_t kBs = 16;
  constexpr int64_t kNumBlocks = 64;
  const int64_t page =
      2 * kBs * p.num_key_value_heads * p.head_dim * sizeof(uint16_t);
  const std::vector<int32_t> prompt{1, 2, 3, 4};
  const int32_t next = 5;

  // The tower-slice contract (the spec's other Flint-side check): every expert
  // view is exactly its [out,in] row slice of the contiguous tower, so no
  // weight byte is duplicated and the grouped GEMM's [E*N,K] operand is the
  // same bytes the per-expert path reads.
  {
    const vllm::FlintWeights& tree = vllm::FlintLoadedModelWeights(*model);
    int64_t checked = 0;
    for (const auto& lw : tree.layers) {
      if (lw.moe.experts.empty()) continue;
      const vllm::FlintLinear* towers[] = {&lw.moe.routed_gate_tower,
                                          &lw.moe.routed_up_tower,
                                          &lw.moe.routed_down_tower};
      for (int pi = 0; pi < 3; ++pi) {
        const vllm::FlintLinear& tower = *towers[pi];
        if (tower.Empty()) continue;
        for (size_t e = 0; e < lw.moe.experts.size(); ++e) {
          const vllm::FlintLinear& ev =
              pi == 0
                  ? lw.moe.experts[e].gate_proj
                  : (pi == 1 ? lw.moe.experts[e].up_proj
                             : lw.moe.experts[e].down_proj);
          const size_t out = static_cast<size_t>(ev.w.shape[0]);
          const size_t row_bytes =
              vt::RowSizeBytes(tower.w.dtype, tower.w.shape[1]);
          REQUIRE(ev.w.bytes.size() == out * row_bytes);
          const uint8_t* want = tower.w.bytes.data() + e * out * row_bytes;
          CHECK(std::memcmp(ev.w.bytes.data(), want, out * row_bytes) == 0);
          ++checked;
        }
      }
    }
    CHECK(checked > 0);
  }

  // One decode step after the prefill, on a FRESH zeroed KV cache per call so
  // the two arms see identical state. Returns (grouped-branch call count, the
  // last row's logits).
  const auto run = [&](bool force_per_expert) {
    std::vector<std::vector<uint8_t>> storage;
    std::vector<vllm::PagedKvCache> attn_kv;
    for (int64_t l = 0; l < p.num_hidden_layers; ++l) {
      storage.emplace_back(static_cast<size_t>(kNumBlocks * page), 0);
      vllm::PagedKvCache kv;
      kv.data = storage.back().data();
      kv.dtype = vt::DType::kBF16;
      kv.num_blocks = kNumBlocks;
      kv.block_size = kBs;
      kv.num_kv_heads = p.num_key_value_heads;
      kv.head_size = p.head_dim;
      attn_kv.push_back(kv);
    }
    vllm::v1::GDNAttentionMetadata gdn{};
    std::vector<vllm::GdnStateCache> empty_gdn;
    const auto fwd = [&](const std::vector<int32_t>& ids, int64_t computed) {
      const int64_t t = static_cast<int64_t>(ids.size());
      std::vector<int32_t> positions(ids.size());
      for (size_t i = 0; i < ids.size(); ++i)
        positions[i] = static_cast<int32_t>(computed + static_cast<int64_t>(i));
      vllm::v1::CommonAttentionMetadata meta;
      meta.num_reqs = 1;
      meta.num_actual_tokens = static_cast<int>(t);
      meta.max_query_len = static_cast<int>(t);
      meta.max_seq_len = static_cast<int>(computed + t);
      meta.seq_lens = {static_cast<int32_t>(computed + t)};
      meta.seq_lens_cpu = meta.seq_lens;
      meta.num_computed_tokens_cpu = {static_cast<int32_t>(computed)};
      meta.query_start_loc = {0, static_cast<int32_t>(t)};
      meta.query_start_loc_cpu = meta.query_start_loc;
      meta.causal = true;
      meta.block_table_num_cols = static_cast<int32_t>(kNumBlocks);
      for (int32_t b = 0; b < static_cast<int32_t>(kNumBlocks); ++b)
        meta.block_table_tensor.push_back(b);
      for (int64_t i = 0; i < t; ++i) meta.slot_mapping.push_back(computed + i);
      vllm::ModelForwardInput in{
          .token_ids = ids,
          .positions = positions,
          .attn_meta = meta,
          .gdn_meta = gdn,
          .attn_kv = attn_kv,
          .gdn_state = empty_gdn,
          .config = config,
          .queue = queue,
          .logits_indices = {},
          .num_reqs = 1,
      };
      return vllm::ModelRegistry::Forward(*model, in);
    };

    fwd(prompt, 0);
    vllm::FlintResetRoutedGroupedCallsForTesting();
    vllm::FlintSetRoutedPerExpertForTesting(force_per_expert);
    vllm::ForwardLogits fl = fwd({next}, static_cast<int64_t>(prompt.size()));
    vllm::FlintSetRoutedPerExpertForTesting(false);
    const int64_t calls = vllm::FlintRoutedGroupedCallsForTesting();

    std::vector<float> host(static_cast<size_t>(fl.rows * fl.vocab));
    if (fl.on_device()) {
      vt::Backend& be = vt::GetBackend(queue.device.type);
      be.Synchronize(queue);
      be.Copy(queue, host.data(), fl.device_tensor.data,
              host.size() * sizeof(float));
    } else {
      host = fl.host;
    }
    return std::make_pair(calls, host);
  };

  const auto grouped = run(false);
  const auto per_expert = run(true);

  // (i) the grouped branch ran on the decode step, and only there.
  CHECK(grouped.first > 0);
  CHECK(per_expert.first == 0);
  // (ii) the two routed paths agree bit for bit (the row's numeric contract).
  REQUIRE(grouped.second.size() == per_expert.second.size());
  CHECK(std::memcmp(grouped.second.data(), per_expert.second.data(),
                    grouped.second.size() * sizeof(float)) == 0);
}
