// NemoChonk (Mistral 5 Nano) W5 real-checkpoint gate: the staged 95B artifact
// (mistralai/NemoChonk-Nano-95B-A7B-Preview @ 9cd610c3) driven through the
// registered entry as far as the landed mechanisms reach.
//
// Row NEW-CANDIDATE-PORTS, issue ISSUE-LOCAL-01MAMMCQYSKN9T6MZR1QKP1B09.
// Spec: .agents/specs/nemochonk-nano-tt-w5-realckpt.md. The target is
// env-gated on NEMOCHONK_REALCKPT_DIR so CI never needs the 63 GB asset.
//
// MEASURED ENVIRONMENT REQUIREMENT for the load leg (case 2/3, 2026-12-24,
// this host): the reader materializes every routed expert as f32
// (DequantMxfp4ToF32), so a full load is ~381 GB resident anon (90.2 G expert
// params x 4 B, from the real shard headers: w1 packed [4096, 384] = 4096 x
// 768 params, 512 experts x 28 MoE layers) plus the 63 GB reclaimable shard
// mmap. This host reports 224 GB available / 187 GB free swap, so the load
// leg is BLOCKED here and stays opt-in: set NEMOCHONK_REALCKPT_LOAD=1 only on
// a host that holds ~440 GB. Case 1 (identity + census) reads only the
// params.json, the 4.9 MB index and the shard headers and runs anywhere the
// artifact is staged.
#include <algorithm>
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
// every index name, the W0 census class and the skip decision (MTP, vision, or
// a tensor under a non-linear_attention block) from the parsed schedule. This
// is the oracle the reader's accounting is asserted against.
struct ExpectedAccounting {
  std::map<vllm::NemoChonkTensorClass, int64_t> skipped;
  int64_t loaded = 0;
};

ExpectedAccounting DeriveExpected(const vllm::NemoChonkConfig& config,
                                  const std::vector<std::string>& names) {
  ExpectedAccounting expected;
  for (const std::string& name : names) {
    const vllm::NemoChonkTensorClass tensor_class = vllm::ClassifyNemoChonkTensor(name);
    REQUIRE_MESSAGE(tensor_class != vllm::NemoChonkTensorClass::kUnknown,
                    "the real index classifies '" << name << "' as kUnknown - stop");
    bool skip = false;
    if (name.rfind("mtp_", 0) == 0 || name.rfind("vision_encoder.", 0) == 0 ||
        name.rfind("vision_language_adapter.", 0) == 0 ||
        name.rfind("patch_merger.", 0) == 0 ||
        name.rfind("pre_mm_projector_norm.", 0) == 0) {
      skip = true;
    } else if (name.rfind("layers.", 0) == 0) {
      const size_t first = name.find('.');
      const size_t second = name.find('.', first + 1);
      const int64_t sublayer = std::stoll(name.substr(first + 1, second - first - 1));
      const int64_t sublayers = static_cast<int64_t>(config.schedule.block_of_sublayer.size());
      const bool in_range = sublayer >= 0 && sublayer < sublayers;
      REQUIRE_MESSAGE(in_range, "sublayer index out of range in '" << name << "'");
      const int64_t block = config.schedule.block_of_sublayer[static_cast<size_t>(sublayer)];
      skip = config.schedule.mixer_types[static_cast<size_t>(block)] != "linear_attention";
    }
    if (skip) {
      ++expected.skipped[tensor_class];
    } else {
      ++expected.loaded;
    }
  }
  return expected;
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

TEST_CASE("NemoChonk real checkpoint: registered load-through and census "
          "accounting" *
          doctest::skip(RealCkptDir() == nullptr || !LoadLegRequested())) {
  const std::string dir = RealCkptDir();
  INFO("the load leg needs ~440 GB resident (see the file header): set "
       "NEMOCHONK_REALCKPT_LOAD=1 only on a host that holds it");

  const vllm::NemoChonkConfig config = vllm::ParseNemoChonkParamsFile(dir + "/params.json");
  const vllm::HfConfig hf = vllm::NemoChonkHfConfig(config);
  const json pinned = [&] {
    std::ifstream in(std::filesystem::path(NEMOCHONK_FIXTURE_DIR) /
                     "nemochonk-index-census.json");
    REQUIRE(in);
    json document;
    in >> document;
    return document;
  }();
  (void)pinned;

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
  CHECK(expected.loaded + expected_skipped == kPinnedTensorCount);

  // The registered entry: mmap the shards and load through ModelRegistry::Load
  // (the CPU-destined source), the same call the production loader makes.
  std::vector<vllm::SafetensorsFile> shards;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
      shards.push_back(vllm::SafetensorsFile::Open(entry.path().string()));
    }
  }
  REQUIRE(shards.size() == 4);
  std::unique_ptr<vllm::LoadedModel> model =
      vllm::ModelRegistry::Load(hf, vllm::ModelSource::FromSafetensors(shards));
  CHECK(model->registration().architecture == "NemoChonkForCausalLM");

  // The reader's accounting, observed through the public reader (the same
  // function the registry's loader calls), asserted against the census
  // expectation: zero unaccounted, every skipped class exact.
  vllm::NemoChonkHostWeights weights = vllm::LoadNemoChonkSafetensors(config, shards);
  CHECK(weights.accounting.loaded == expected.loaded);
  CHECK(weights.accounting.Skipped() == expected_skipped);
  REQUIRE(weights.accounting.skipped.size() == expected.skipped.size());
  for (const auto& [tensor_class, count] : expected.skipped) {
    const auto it = weights.accounting.skipped.find(tensor_class);
    REQUIRE(it != weights.accounting.skipped.end());
    CHECK(it->second == count);
  }
  CHECK(weights.materialized);

  // Host-weight identity: the reader is the ONE host reader both destinies
  // run (a TT-destined source differs only in the queue pointer the loader
  // ignores), so a second read must be byte-identical. A full second copy
  // would double the ~381 GB resident; compare the full metadata and a fixed
  // stride sample of every large buffer instead.
  vllm::NemoChonkHostWeights again = vllm::LoadNemoChonkSafetensors(config, shards);
  CHECK(again.accounting.loaded == weights.accounting.loaded);
  CHECK(again.accounting.skipped == weights.accounting.skipped);
  CHECK(again.dtype == weights.dtype);
  CHECK(again.blocks.size() == weights.blocks.size());
  auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    size_t stride = std::max<size_t>(1, a.size() / 4096);
    for (size_t i = 0; i < a.size(); i += stride) {
      if (a[i] != b[i]) return false;
    }
    return true;
  };
  CHECK(same(weights.embed, again.embed));
  CHECK(same(weights.output, again.output));
  CHECK(same(weights.final_norm, again.final_norm));
  for (size_t b = 0; b < weights.blocks.size(); ++b) {
    // Spot the block's routed experts (the MXFP4-dequantized buffers) and the
    // GDP mixer: the classes the real bytes exercise.
    const auto& w = weights.blocks[b].moe.experts;
    const auto& g = again.blocks[b].moe.experts;
    REQUIRE(w.size() == g.size());
    for (size_t e = 0; e < w.size(); e += 64) {
      CHECK(same(w[e].w1, g[e].w1));
      CHECK(same(w[e].w2, g[e].w2));
    }
    CHECK(same(weights.blocks[b].gdp.wq, again.blocks[b].gdp.wq));
  }

  // The TT-destined source (a constructed TT queue in the source) loads
  // identically - the queue pointer is ignored by this host-only arm.
  if (vt::TryGetBackend(vt::DeviceType::kTENSTORRENT) != nullptr) {
    vt::Queue tt{vt::Device{vt::DeviceType::kTENSTORRENT, 0}, nullptr};
    vllm::ModelSource tt_source = vllm::ModelSource::FromSafetensors(shards, &tt);
    std::unique_ptr<vllm::LoadedModel> tt_model = vllm::ModelRegistry::Load(hf, tt_source);
    CHECK(tt_model->registration().architecture == "NemoChonkForCausalLM");

    // The real model's first Forward refuses at the first DSA sublayer with
    // the BYTE-IDENTICAL message on a CPU queue and a TENSTORRENT queue.
    vllm::v1::CommonAttentionMetadata attn_meta{};
    vllm::v1::GDNAttentionMetadata gdn_meta{};
    const std::vector<int32_t> tokens{1, 2, 3};
    std::vector<int32_t> positions(tokens.size());
    for (size_t i = 0; i < positions.size(); ++i) positions[i] = static_cast<int32_t>(i);
    std::vector<vllm::PagedKvCache> no_kv;
    std::vector<vllm::GdnStateCache> no_gdn;
    std::vector<int32_t> no_indices;
    std::string cpu_thrown, tt_thrown;
    try {
      vt::Queue cpu{vt::Device{vt::DeviceType::kCPU, 0}, nullptr};
      const vllm::ModelForwardInput in{tokens, positions, attn_meta, gdn_meta,
                                       no_kv,  no_gdn,    hf,         cpu, no_indices};
      (void)vllm::ModelRegistry::Forward(*model, in);
    } catch (const std::exception& e) {
      cpu_thrown = e.what();
    }
    try {
      const vllm::ModelForwardInput in{tokens, positions, attn_meta, gdn_meta,
                                       no_kv,  no_gdn,    hf,         tt,  no_indices};
      (void)vllm::ModelRegistry::Forward(*tt_model, in);
    } catch (const std::exception& e) {
      tt_thrown = e.what();
    }
    REQUIRE_FALSE(cpu_thrown.empty());
    CHECK(cpu_thrown == tt_thrown);
    CHECK(cpu_thrown.find("sublayer 5") != std::string::npos);
    CHECK(cpu_thrown.find("DSA") != std::string::npos);
  }
}
