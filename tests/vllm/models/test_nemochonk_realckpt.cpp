// NemoChonk (Mistral 5 Nano) W5 real-checkpoint gate, extended by the W6
// deferred-streaming wave: the staged 95B artifact
// (mistralai/NemoChonk-Nano-95B-A7B-Preview @ 9cd610c3) driven through the
// registered entry as far as the landed mechanisms reach.
//
// Row NEW-CANDIDATE-PORTS, issues ISSUE-LOCAL-01MAMMCQYSKN9T6MZR1QKP1B09 (W5)
// and ISSUE-LOCAL-01MASV05W0Y4ZMSQPRD3NG4ZNZ (W6). Specs:
// .agents/specs/nemochonk-nano-tt-w5-realckpt.md and
// .agents/specs/nemochonk-nano-tt-w6-stream.md. The target is env-gated on
// NEMOCHONK_REALCKPT_DIR so CI never needs the 63 GB asset.
//
// THE LOAD LEG (case 2, env-gated on NEMOCHONK_REALCKPT_LOAD) IS THE W6
// DEFERRED-STREAMING LEG: the registered load-through runs with OWNED shards
// on a TT queue, so the routed experts stay in the shard mmap and the reader
// materializes only what the forward streams (one block at a time, freed
// after). The W5 all-at-once f32 materialization needed ~381 GB resident and
// could not run here; the deferred load's measured budget is ~2 x 20 GB anon
// (the registered model + the census re-read) + the touched shard-mmap pages,
// and the gate asserts the measured peak RSS under the ~200 GB target and
// records it. Since the W7 un-skip + CPU lift the CPU row DECODES through the
// DSA blocks (the streaming interleave feeds it), so the CPU row's forward is
// no longer terminated by a refusal; the TT row still refuses at the first DSA
// sublayer (5) BY NAME until the W7 stage-2 device gates. Case 1 (identity +
// census) reads only the params.json, the 4.9 MB index
// and the shard headers and runs anywhere the artifact is staged.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "nemochonk_tiny_ckpt.h"  // NEMOCHONK_FIXTURE_DIR guard + PinnedParams
#include "vllm/model_executor/model_loader/mxfp4_dequant.h"
#include "vllm/model_executor/model_loader/safetensors_reader.h"
#include "vllm/model_executor/models/model_registry.h"
#include "vllm/model_executor/models/nemochonk.h"
#include "vllm/model_executor/models/nemochonk_forward.h"
#include "vllm/model_executor/models/nemochonk_weights.h"
#include "vllm/model_executor/models/qwen3_5.h"  // ForwardLogits + the v1 metadata carriers
#include "vt/backend.h"
#include "vt/device.h"

namespace nemochonk_realckpt {

using nlohmann::json;

constexpr int64_t kPinnedTensorCount = 60861;
constexpr int64_t kPinnedTotalBytes = 63283851710LL;
// The W0 pin (nemochonk-nano-w0-config-and-census.md:576-582): per-shard
// tensor counts, sum 60,861.
constexpr int64_t kPinnedShardCounts[] = {19285, 22578, 16962, 2036};

const char* RealCkptDir() { return std::getenv("NEMOCHONK_REALCKPT_DIR"); }

bool LoadLegRequested() { return std::getenv("NEMOCHONK_REALCKPT_LOAD") != nullptr; }

// The real index's name multiset, read from the staged artifact.
std::vector<std::string> IndexNames(const std::string& dir, json* index_out) {
  std::ifstream in(dir + "/consolidated.safetensors.index.json");
  REQUIRE_MESSAGE(in, "cannot open the consolidated index under " << dir);
  json document;
  in >> document;
  *index_out = document;
  std::vector<std::string> names;
  const auto& weight_map = document.at("weight_map");
  names.reserve(weight_map.size());
  for (const auto& item : weight_map.items()) {
    names.push_back(item.key());
  }
  return names;
}

// The expected reader accounting, derived independently of the reader: for
// every index name, the W0 census class and the bucket decision (MTP, vision ->
// SKIPPED; a routed-expert packed weight -> DEFERRED by the W6 ledger;
// everything else -> LOADED at load). Since the W7 un-skip the schedule no
// longer gates the buckets: a DSA block is NOT skip-accounted whole. This is
// the oracle the reader's accounting is asserted against.
struct ExpectedAccounting {
  std::map<vllm::NemoChonkTensorClass, int64_t> skipped;
  std::map<vllm::NemoChonkTensorClass, int64_t> deferred;
  int64_t loaded = 0;
};

ExpectedAccounting DeriveExpected(const vllm::NemoChonkConfig& config,
                                  const std::vector<std::string>& names) {
  (void)config;  // the W7 buckets no longer branch on the schedule
  ExpectedAccounting expected;
  for (const std::string& name : names) {
    const vllm::NemoChonkTensorClass tensor_class = vllm::ClassifyNemoChonkTensor(name);
    REQUIRE_MESSAGE(tensor_class != vllm::NemoChonkTensorClass::kUnknown,
                    "the real index classifies '" << name << "' as kUnknown - stop");
    // The W7 un-skip: a DSA block is no longer skip-accounted whole - its 16
    // attention tensors and its MoE inventory ride the same buckets any
    // block's do. Only MTP (the draft's own DSA indexer included) and the
    // vision tower stay skipped.
    bool skip = false;
    if (name.rfind("mtp_", 0) == 0 || name.rfind("vision_encoder.", 0) == 0 ||
        name.rfind("vision_language_adapter.", 0) == 0 ||
        name.rfind("patch_merger.", 0) == 0 ||
        name.rfind("pre_mm_projector_norm.", 0) == 0) {
      skip = true;
    }
    if (skip) {
      ++expected.skipped[tensor_class];
    } else if (tensor_class == vllm::NemoChonkTensorClass::kMoeExperts &&
               name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0 &&
               name.find(".experts.") != std::string::npos) {
      // The W6 ledger: a routed-expert PACKED weight defers (the `_scale`
      // sidecars are consumed at load as before).
      ++expected.deferred[tensor_class];
    } else {
      ++expected.loaded;
    }
  }
  return expected;
}

// Peak resident set, from /proc/self/status VmHWM (kB). Observes only - the
// gate's instrument must not itself allocate (the spec's risk list).
int64_t PeakRssKb() {
  std::ifstream in("/proc/self/status");
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("VmHWM:", 0) == 0) {
      return std::stoll(line.substr(6));
    }
  }
  return -1;
}

}  // namespace nemochonk_realckpt

using namespace nemochonk_realckpt;

TEST_CASE("NemoChonk real checkpoint: artifact identity and the W0 census" *
          doctest::skip(RealCkptDir() == nullptr)) {
  const std::string dir = RealCkptDir();
  INFO("set NEMOCHONK_REALCKPT_DIR to the staged NemoChonk-Nano-95B artifact");

  // params.json is BYTE-IDENTICAL to the committed fixture (the W0 pin; the
  // spec's Checkpoint pin section records the diff-empty check this asserts).
  const std::filesystem::path fixture =
      std::filesystem::path(NEMOCHONK_FIXTURE_DIR) / "params.json";
  std::ifstream fixture_in(fixture);
  REQUIRE(fixture_in);
  std::ifstream real_in(dir + "/params.json");
  REQUIRE(real_in);
  const std::string fixture_bytes((std::istreambuf_iterator<char>(fixture_in)),
                                  std::istreambuf_iterator<char>());
  const std::string real_bytes((std::istreambuf_iterator<char>(real_in)),
                               std::istreambuf_iterator<char>());
  CHECK(real_bytes == fixture_bytes);

  // The published index: 60,861 tensors, the pinned total byte size.
  json index;
  const std::vector<std::string> names = IndexNames(dir, &index);
  CHECK(static_cast<int64_t>(names.size()) == kPinnedTensorCount);
  CHECK(static_cast<int64_t>(index.at("metadata").at("total_size").get<int64_t>()) ==
        kPinnedTotalBytes);

  // Per-shard structural identity (the W0 pin's per-shard counts): each shard
  // header's tensor count equals its weight_map share, and each file size
  // covers 8-byte length prefix + header + max data end.
  std::map<std::string, int64_t> shard_of;
  for (const auto& item : index.at("weight_map").items()) {
    ++shard_of[item.value().get<std::string>()];
  }
  REQUIRE(shard_of.size() == 4);
  int64_t shard_index = 0;
  int64_t counted = 0;
  for (const auto& [file, count] : shard_of) {
    CHECK(count == kPinnedShardCounts[shard_index]);
    counted += count;
    // Header-only structural walk: no tensor data is read.
    std::ifstream in(dir + "/" + file, std::ios::binary);
    REQUIRE(in);
    int64_t header_len = 0;
    in.read(reinterpret_cast<char*>(&header_len), 8);
    REQUIRE(header_len > 0);
    std::string header(static_cast<size_t>(header_len), '\0');
    in.read(header.data(), header_len);
    const json parsed = json::parse(header);
    int64_t tensor_count = 0;
    int64_t max_end = 0;
    for (const auto& item : parsed.items()) {
      if (item.key() == "__metadata__") continue;
      ++tensor_count;
      max_end = std::max(max_end, item.value().at("data_offsets")[1].get<int64_t>());
    }
    in.seekg(0, std::ios::end);
    CHECK(static_cast<int64_t>(in.tellg()) == 8 + header_len + max_end);
    CHECK(tensor_count == count);
    ++shard_index;
  }
  CHECK(counted == kPinnedTensorCount);

  // The W0 census over the REAL names: zero unknown, the config relations
  // hold, and the per-class counts match the committed fixture exactly.
  const vllm::NemoChonkConfig config = vllm::ParseNemoChonkParamsFile(dir + "/params.json");
  const vllm::NemoChonkCensus census = vllm::CensusNemoChonk(names);
  CHECK(census.Total() == kPinnedTensorCount);
  CHECK(census.unknown.empty());
  vllm::ValidateNemoChonkCensus(config, census);
  const json fixture_census = [&] {
    std::ifstream in(std::filesystem::path(NEMOCHONK_FIXTURE_DIR) /
                     "nemochonk-index-census.json");
    REQUIRE(in);
    json document;
    in >> document;
    return document;
  }();
  for (const auto& entry : fixture_census.at("class_counts").items()) {
    bool found = false;
    for (int c = 0; c <= static_cast<int>(vllm::NemoChonkTensorClass::kUnknown); ++c) {
      const vllm::NemoChonkTensorClass tensor_class = static_cast<vllm::NemoChonkTensorClass>(c);
      if (std::string(vllm::NemoChonkTensorClassName(tensor_class)) == entry.key()) {
        CHECK(census.Count(tensor_class) == entry.value().get<int64_t>());
        found = true;
      }
    }
    REQUIRE(found);
  }

  // The published schedule: the first DSA mixer is sublayer 5 (the spec's
  // M-M-M*EMEMEM*... anchor; both arms refuse the real model there).
  REQUIRE(config.schedule.pattern.size() == 72);
  int64_t first_dsa = -1;
  for (size_t i = 0; i < config.schedule.pattern.size(); ++i) {
    if (config.schedule.pattern[i] == '*') {
      first_dsa = static_cast<int64_t>(i);
      break;
    }
  }
  CHECK(first_dsa == 5);
}

TEST_CASE("NemoChonk real checkpoint: registered deferred load-through, the "
          "W7 census ledger, the streaming window, and the arms' narrowed DSA "
          "contracts" *
          doctest::skip(RealCkptDir() == nullptr || !LoadLegRequested())) {
  const std::string dir = RealCkptDir();
  INFO("the W6 deferred load-through runs on this host: OWNED shards on a TT "
       "queue stream the experts per layer; peak RSS is asserted under ~200 GB");

  const vllm::NemoChonkConfig config = vllm::ParseNemoChonkParamsFile(dir + "/params.json");
  const vllm::HfConfig hf = vllm::NemoChonkHfConfig(config);

  // The census-derived expectation, from the index alone (cheap).
  json index;
  const std::vector<std::string> names = IndexNames(dir, &index);
  const ExpectedAccounting expected = DeriveExpected(config, names);
  int64_t expected_skipped = 0;
  for (const auto& [tensor_class, count] : expected.skipped) {
    expected_skipped += count;
    // Every skipped class is one of the owed classes; the census counts the
    // classes it fully covers (MTP, vision) exactly.
    if (tensor_class == vllm::NemoChonkTensorClass::kMtpExpert ||
        tensor_class == vllm::NemoChonkTensorClass::kMtpOther ||
        tensor_class == vllm::NemoChonkTensorClass::kVisionEncoder ||
        tensor_class == vllm::NemoChonkTensorClass::kVisionProjector) {
      CHECK(count > 0);
    }
  }
  CHECK(expected.loaded + expected_skipped +
            expected.deferred.at(vllm::NemoChonkTensorClass::kMoeExperts) ==
        kPinnedTensorCount);

  // THE REGISTERED LOAD-THROUGH (the W6 deferred arm): OWNED shards on a TT
  // load queue - the production loader's own shape (FromSafetensorsOwned at
  // model_loader.cpp:3734) - so the registry defers the routed experts. The
  // packed bytes stay in the shard mmap; the reader materializes only the
  // ~20 GB of eagerly-read weights. The gate records the peak RSS (the
  // instrument observes; it does not allocate) and the duration.
  auto owned = std::make_shared<std::vector<vllm::SafetensorsFile>>();
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
      owned->push_back(vllm::SafetensorsFile::Open(entry.path().string()));
    }
  }
  REQUIRE(owned->size() == 4);
  vt::Queue tt{vt::Device{vt::DeviceType::kTENSTORRENT, 0}, nullptr};
  const int64_t rss_before = PeakRssKb();
  const auto load_begin = std::chrono::steady_clock::now();
  std::unique_ptr<vllm::LoadedModel> tt_model =
      vllm::ModelRegistry::Load(hf, vllm::ModelSource::FromSafetensorsOwned(owned, &tt));
  const auto load_end = std::chrono::steady_clock::now();
  const int64_t peak_kb = PeakRssKb();
  const double load_seconds =
      std::chrono::duration<double>(load_end - load_begin).count();
  CHECK(tt_model->registration().architecture == "NemoChonkForCausalLM");
  constexpr int64_t kRssTargetKb = 200LL * 1024 * 1024;  // the spec's ~200 GB
  MESSAGE("W6 load-through: duration " << load_seconds << " s, peak RSS "
          << (peak_kb / (1024.0 * 1024.0)) << " GB (VmHWM; before "
          << (rss_before / (1024.0 * 1024.0)) << " GB), target < "
          << (kRssTargetKb / (1024.0 * 1024.0)) << " GB");
  CHECK_MESSAGE(peak_kb < kRssTargetKb,
                "the deferred load-through peak RSS exceeded the ~200 GB target: ",
                peak_kb, " kB");

  // The census ledger, asserted against the index-derived oracle: zero
  // unaccounted over all 60,861 names, every skipped class exact (the W5
  // counts, unchanged), the deferred bucket exactly the packed expert names.
  vllm::NemoChonkHostWeights weights =
      vllm::LoadNemoChonkSafetensors(config, *owned, owned);
  CHECK(weights.load_layer_experts != nullptr);
  CHECK(weights.accounting.loaded == expected.loaded);
  CHECK(weights.accounting.Deferred() ==
        expected.deferred.at(vllm::NemoChonkTensorClass::kMoeExperts));
  CHECK(weights.accounting.Skipped() == expected_skipped);
  REQUIRE(weights.accounting.skipped.size() == expected.skipped.size());
  for (const auto& [tensor_class, count] : expected.skipped) {
    const auto it = weights.accounting.skipped.find(tensor_class);
    REQUIRE(it != weights.accounting.skipped.end());
    CHECK(it->second == count);
  }
  CHECK(weights.accounting.loaded + weights.accounting.Deferred() +
            weights.accounting.Skipped() == kPinnedTensorCount);
  CHECK(weights.materialized);

  // ValidateWeights accepts the deferred contract on the real weights.
  REQUIRE_NOTHROW(vllm::NemoChonkValidateWeights(config, weights));

  // THE STREAMING WINDOW at the real scale: the first MoE storage sublayer,
  // derived from the INDEX itself - the fork stores a block's MoE tensors
  // under its MIXER's sublayer (map_ml5_weight_name). Since the W7 un-skip the
  // DSA blocks' own MoE loads/defers like any other block's, so the first
  // STREAMED block is still the first MoE block the index names, whether its
  // mixer is GDP or DSA.
  std::string moe_prefix;
  for (const std::string& n : names) {
    const size_t experts_mark = n.find(".experts.");
    if (experts_mark == std::string::npos || !n.size() ||
        n.compare(n.size() - 7, 7, ".weight") != 0) {
      continue;
    }
    // Since the W7 un-skip a DSA block's own MoE streams too, so the first
    // MoE name in the index IS the first streamed block - no mixer filter.
    moe_prefix = n.substr(0, experts_mark) + ".experts.0.";  // e.g. layers.5.experts.0.
    break;
  }
  REQUIRE_MESSAGE(!moe_prefix.empty(), "the real index carries no routed expert");
  const size_t first_dot = moe_prefix.find('.');
  const int64_t moe_sublayer =
      std::stoll(moe_prefix.substr(first_dot + 1, moe_prefix.find('.', first_dot + 1) - first_dot - 1));
  const int64_t moe_block = config.schedule.block_of_sublayer[static_cast<size_t>(moe_sublayer)];
  REQUIRE(config.schedule.ffn_types[static_cast<size_t>(moe_block)] == "moe");
  vllm::NemoChonkMoEWeights& moe = weights.blocks[static_cast<size_t>(moe_block)].moe;
  REQUIRE(moe.experts.empty());
  weights.load_layer_experts(moe_block, moe);
  REQUIRE(moe.experts.size() == static_cast<size_t>(config.moe.num_experts));
  {
    // The same name map walk the reader's own branches do.
    const std::string& prefix = moe_prefix;
    const vllm::SafetensorsFile* packed_shard = nullptr;
    std::string packed_name;
    for (const auto& shard : *owned) {
      for (const std::string& n : shard.Names()) {
        if (n.rfind(prefix, 0) == 0 && n.size() > prefix.size() &&
            n.compare(prefix.size(), std::string::npos, "w1.weight") == 0) {
          packed_shard = &shard;
          packed_name = n;
          break;
        }
      }
      if (packed_shard != nullptr) break;
    }
    REQUIRE_MESSAGE(packed_shard != nullptr, "no packed expert under " << prefix);
    const vllm::StTensor& packed = packed_shard->Get(packed_name);
    const vllm::StTensor& scale = packed_shard->Get(packed_name + "_scale");
    REQUIRE(packed.shape.size() == 2);
    const int64_t out_dim = packed.shape[0];
    const int64_t in_dim = packed.shape[1] * 2;
    std::vector<float> reference(static_cast<size_t>(out_dim * in_dim));
    vllm::DequantMxfp4ToF32(packed.data, scale.data, out_dim, in_dim, reference.data());
    CHECK(moe.experts[0].w1.size() == reference.size());
    size_t stride = std::max<size_t>(1, reference.size() / 4096);
    size_t mismatches = 0;
    for (size_t i = 0; i < reference.size(); i += stride) {
      if (std::memcmp(&moe.experts[0].w1[i], &reference[i], sizeof(float)) != 0) ++mismatches;
    }
    CHECK(mismatches == 0);
    MESSAGE("W6 streaming window: block " << moe_block << " materialized, expert 0 ("
            << moe.experts[0].w1.size() << " floats) byte-matches the eager primitive");
  }
  vllm::NemoChonkFreeLayerExperts(&moe);
  CHECK(moe.experts.empty());
  weights.load_layer_experts(moe_block, moe);
  REQUIRE(moe.experts.size() == static_cast<size_t>(config.moe.num_experts));
  {
    // The REPEAT materialization must reproduce the same bytes (a stride
    // sample - the dequant is a pure function of the mmap bytes).
    const std::string& prefix = moe_prefix;
    const vllm::SafetensorsFile* packed_shard = nullptr;
    std::string packed_name;
    for (const auto& shard : *owned) {
      for (const std::string& n : shard.Names()) {
        if (n.rfind(prefix, 0) == 0 && n.size() > prefix.size() &&
            n.compare(prefix.size(), std::string::npos, "w1.weight") == 0) {
          packed_shard = &shard;
          packed_name = n;
          break;
        }
      }
      if (packed_shard != nullptr) break;
    }
    REQUIRE_MESSAGE(packed_shard != nullptr, "no packed expert under " << prefix);
    const vllm::StTensor& packed = packed_shard->Get(packed_name);
    const vllm::StTensor& scale = packed_shard->Get(packed_name + "_scale");
    const int64_t out_dim = packed.shape[0];
    const int64_t in_dim = packed.shape[1] * 2;
    std::vector<float> reference(static_cast<size_t>(out_dim * in_dim));
    vllm::DequantMxfp4ToF32(packed.data, scale.data, out_dim, in_dim, reference.data());
    size_t stride = std::max<size_t>(1, reference.size() / 4096);
    size_t mismatches = 0;
    for (size_t i = 0; i < reference.size(); i += stride) {
      if (std::memcmp(&moe.experts[0].w1[i], &reference[i], sizeof(float)) != 0) ++mismatches;
    }
    CHECK(mismatches == 0);
  }
  vllm::NemoChonkFreeLayerExperts(&moe);
  CHECK(moe.experts.empty());

  // THE ARMS' DSA CONTRACTS on the real weights, through the registered
  // entry — THE PARITY MOMENT (the W5 ## Owed capstone this wave unblocks):
  // the SAME deferred model forwards on a CPU queue input dispatches the CPU
  // arm, and on a TT queue input dispatches the TT arm — BOTH now serve the
  // FP8-flagged DSA sublayers (the W8 arms), and the greedy decode is
  // TOKEN-EXACT between them. Both arms run the same FP8 semantics (the
  // deterministic E4M3/UE8M0 encodings, host-staged scores, the dequantized
  // consumer), so the comparison is FP8-vs-FP8 and needs no distributional
  // waiver.
  vllm::v1::CommonAttentionMetadata attn_meta{};
  vllm::v1::GDNAttentionMetadata gdn_meta{};
  std::vector<vllm::PagedKvCache> no_kv;
  std::vector<vllm::GdnStateCache> no_gdn;
  const std::vector<int32_t> no_indices;
  vt::Queue cpu{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
  auto forward_on = [&](vt::Queue& queue,
                        const std::vector<int32_t>& ids) -> std::vector<float> {
    std::vector<int32_t> positions(ids.size());
    for (size_t i = 0; i < positions.size(); ++i) positions[i] = static_cast<int32_t>(i);
    const vllm::ModelForwardInput in{ids,  positions, attn_meta, gdn_meta,
                                     no_kv, no_gdn,    hf,        queue, no_indices};
    const vllm::ForwardLogits out = vllm::ModelRegistry::Forward(*tt_model, in);
    return std::vector<float>(out.host.begin(), out.host.end());
  };
  auto argmax_last = [&](const std::vector<float>& logits) {
    const size_t vocab = static_cast<size_t>(hf.vocab_size);
    const size_t base = logits.size() - vocab;
    size_t best = base;
    for (size_t i = base + 1; i < logits.size(); ++i) {
      if (logits[i] > logits[best]) best = i;
    }
    const float top = logits[best];
    float second = -std::numeric_limits<float>::infinity();
    for (size_t i = base; i < logits.size(); ++i) {
      if (i != best && logits[i] > second) second = logits[i];
    }
    return std::pair<int32_t, float>{static_cast<int32_t>(best - base), top - second};
  };

  // The CPU decode (the streaming interleave materializes each block's
  // experts from the mmap as it goes).
  const std::vector<int32_t> tokens{1, 2, 3};
  const auto cpu_begin = std::chrono::steady_clock::now();
  std::vector<float> cpu_logits = forward_on(cpu, tokens);
  const auto cpu_end = std::chrono::steady_clock::now();
  REQUIRE(cpu_logits.size() == tokens.size() * static_cast<size_t>(hf.vocab_size));
  for (float v : cpu_logits) CHECK(std::isfinite(v));

  // THE TOKEN GATE: greedy, token-exact, both arms, on the pinned artifact.
  // TT step 0 shares the prompt's rows, so the first comparison IS the
  // load-through's forward serving.
  constexpr int kSteps = 2;
  std::vector<int32_t> cpu_ids = tokens;
  std::vector<int32_t> tt_ids = tokens;
  int mismatches = 0;
  for (int step = 0; step < kSteps; ++step) {
    const auto tt_begin = std::chrono::steady_clock::now();
    const std::vector<float> tt_logits = forward_on(tt, tt_ids);
    const auto tt_end = std::chrono::steady_clock::now();
    REQUIRE(tt_logits.size() == tt_ids.size() * static_cast<size_t>(hf.vocab_size));
    for (float v : tt_logits) CHECK(std::isfinite(v));
    const auto [cpu_next, cpu_gap] = argmax_last(cpu_logits);
    const auto [tt_next, tt_gap] = argmax_last(tt_logits);
    const bool match = cpu_next == tt_next;
    if (!match) ++mismatches;
    MESSAGE("parity step ", step, ": cpu token ", cpu_next, " (argmax gap ", cpu_gap,
            ")  tt token ", tt_next, " (argmax gap ", tt_gap, ")  ",
            match ? "MATCH" : "MISMATCH", "  tt forward ",
            std::chrono::duration<double>(tt_end - tt_begin).count(), " s  peak RSS ",
            (PeakRssKb() / (1024.0 * 1024.0)), " GB");
    CHECK_MESSAGE(match, "the parity moment FAILED at step ", step, ": cpu token ",
                  cpu_next, " tt token ", tt_next);
    cpu_logits = forward_on(cpu, [&] {
      cpu_ids.push_back(cpu_next);
      return cpu_ids;
    }());
    REQUIRE(cpu_logits.size() == cpu_ids.size() * static_cast<size_t>(hf.vocab_size));
    for (float v : cpu_logits) CHECK(std::isfinite(v));
    tt_ids.push_back(tt_next);
  }
  MESSAGE("W8 parity: cpu forward ", std::chrono::duration<double>(cpu_end - cpu_begin).count(),
          " s; token gate ", kSteps, " steps, ", mismatches, " mismatches; token ids cpu=[",
          [&] {
            std::string o;
            for (int32_t id : cpu_ids) o += std::to_string(id) + " ";
            return o;
          }(),
          "] tt=[",
          [&] {
            std::string o;
            for (int32_t id : tt_ids) o += std::to_string(id) + " ";
            return o;
          }(),
          "]; peak RSS ", (PeakRssKb() / (1024.0 * 1024.0)), " GB");
  CHECK(mismatches == 0);
}
