// Kolibri-1.1 U3 model-free gate (issue ISSUE-LOCAL-01M89VXP4MQ8C9PWDZ36N3YC38).
// Spec .agents/specs/kolibri-1-1-u3-indexed-attention.md. These tests exercise
// the NVFP4 round, the routing score, the top-k tie rule, the candidate/sink/
// recent mask and the long-context block pool without loading the 45.5 GB
// GGUF. The token gate waits for a granted memory window.
#include "vllm/model_executor/models/kolibri1_sparse.h"

#include <doctest/doctest.h>
#include <nlohmann/json.hpp>

#include "vllm/model_executor/models/kolibri1.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace vllm;
using namespace vllm::kolibri11;

namespace {

bool Close(float a, float b, float eps = 1e-5F) { return std::fabs(a - b) <= eps; }

}  // namespace

TEST_CASE("kolibri11_u3: NVFP4 round is ties-to-even and saturates at 6") {
  // Group of 16. amax = 7 -> scale = e4m3(7/6) = 1.125.
  float in[16] = {0.25F, 0.75F, 1.25F, 1.75F, 2.5F, 3.5F, 5.0F, 7.0F,
                  -0.25F, -0.75F, -1.25F, -1.75F, -2.5F, -3.5F, -5.0F, -7.0F};
  float out[16] = {};
  RoundNvfp4(in, out, 16);
  const float want[16] = {0.0F, 0.5625F, 1.125F, 1.6875F, 2.25F, 3.375F, 4.5F, 6.75F,
                          -0.0F, -0.5625F, -1.125F, -1.6875F, -2.25F, -3.375F, -4.5F, -6.75F};
  for (int i = 0; i < 16; ++i) {
    CAPTURE(i);
    CHECK(Close(out[i], want[i]));
  }

  // Ties: with scale = 1 (amax = 6) the E2M1 boundaries land exactly on the
  // input. 0.75 rounds UP to 1.0; 0.25 rounds DOWN to 0.0 (oracle round_e2m1).
  float tie[16] = {};
  tie[0] = 0.75F;
  tie[1] = 0.25F;
  tie[2] = 1.25F;
  tie[3] = 6.0F;
  float tout[16] = {};
  RoundNvfp4(tie, tout, 16);
  CHECK(Close(tout[0], 1.0F));
  CHECK(Close(tout[1], 0.0F));
  CHECK(Close(tout[2], 1.0F));
  CHECK(Close(tout[3], 6.0F));

  // Saturation: amax = 100 -> scale = e4m3(100/6) = 16, x/scale = 6.25 -> 6.
  float big[16] = {};
  big[0] = 100.0F;
  float bout[16] = {};
  RoundNvfp4(big, bout, 16);
  CHECK(Close(bout[0], 96.0F));
}

TEST_CASE("kolibri11_u3: indexer score matches a small f32 reference") {
  // Two routing heads, head_dim 4, one query, three keys.
  const float q[8] = {1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F};
  const float k[12] = {2.0F, 0.0F, 0.0F, 0.0F,   // key 0 -> h0 dot 2, h1 0
                       0.0F, 3.0F, 0.0F, 0.0F,   // key 1 -> h0 0, h1 3
                       -1.0F, -1.0F, 0.0F, 0.0F};  // key 2 -> ReLU -> 0
  float score[3] = {};
  IndexerScores(q, k, 1, 2, 4, 3, score);
  const float inv = 1.0F / (2.0F * std::sqrt(4.0F));  // 1/4
  CHECK(Close(score[0], 2.0F * inv));
  CHECK(Close(score[1], 3.0F * inv));
  CHECK(Close(score[2], 0.0F));
}

TEST_CASE("kolibri11_u3: top-k ties resolve to the lower index") {
  const float scores[6] = {1.0F, 3.0F, 2.0F, 3.0F, 2.0F, 0.0F};
  const auto idx = TopKIndices(scores, 6, 3);
  REQUIRE(idx.size() == 3);
  // 3.0 at 1 and 3 -> lower first; 2.0 at 2 and 4 -> lower first.
  // Emission is ascending: {1, 2, 3}.
  CHECK(idx[0] == 1);
  CHECK(idx[1] == 2);
  CHECK(idx[2] == 3);
}

TEST_CASE("kolibri11_u3: mask keeps sink, recent and selected candidates") {
  const int64_t n_kv = 512;
  float row[512];
  // Query at position 300: sink 0..7, recent 173..300, candidates in [8,172].
  const std::vector<int64_t> selected = {10, 50, 172, 200, 400};
  BuildSparseMaskRow(row, n_kv, 300, selected);
  for (int64_t j = 0; j < kSparseSink; ++j) CHECK(row[j] == 0.0F);
  CHECK(row[10] == 0.0F);
  CHECK(row[50] == 0.0F);
  CHECK(row[172] == 0.0F);
  CHECK(row[173] == 0.0F);
  CHECK(row[200] == 0.0F);  // inside the recent window [173, 300]
  CHECK(row[300] == 0.0F);
  // 150 is in the candidate window but was not selected; 400 is outside.
  CHECK(std::isinf(row[150]));
  CHECK(row[150] < 0.0F);
  CHECK(std::isinf(row[400]));
  CHECK(row[8] < 0.0F);
  CHECK(row[301] < 0.0F);
  CHECK(row[511] < 0.0F);
}

TEST_CASE("kolibri11_u3: sparse config fields parse and validate by name") {
  HfConfig c;
  c.model_type = "kolibri1";
  c.architectures = {"Kolibri1ForCausalLM"};
  c.hidden_size = 2560;
  c.num_hidden_layers = 50;
  c.num_attention_heads = 48;
  c.num_key_value_heads = 4;
  c.vocab_size = 128000;
  nlohmann::json j = nlohmann::json::object();
  j["head_dim"] = 128;
  j["sliding_window"] = 513;
  j["rope_theta"] = 10000.0;
  j["rms_norm_eps"] = 1e-6;
  j["num_experts"] = 384;
  j["num_experts_per_tok"] = 6;
  j["moe_intermediate_size"] = 512;
  j["shared_expert_intermediate_size"] = 512;
  nlohmann::json kinds = nlohmann::json::array();
  nlohmann::json types = nlohmann::json::array();
  for (int i = 0; i < 50; ++i) {
    kinds.push_back(i % 5 == 4 ? "indexed_attention" : "sliding_attention");
    types.push_back(i % 5 == 4 ? 1 : 0);
  }
  j["layer_types"] = kinds;
  j["index_layers"] = {4, 14, 19, 29};
  j["indexer_top_k"] = 2048;
  j["indexer_candidate_block_size"] = 16;
  j["indexer_candidate_top_k_blocks"] = 1024;
  j["leading_dense_block_count"] = 2;
  j["kv_cache_qat"] = true;
  j["indexer_types"] = types;
  c.raw = j;

  const auto p = ParseKolibri1Params(c);
  CHECK(p.indexer_top_k == 2048);
  CHECK(p.indexer_block_size == 16);
  CHECK(p.indexer_num_blocks == 1024);
  CHECK(p.leading_dense_block_count == 2);
  CHECK(p.kv_cache_qat);
  CHECK(p.IsIndexerFull(4));
  CHECK_FALSE(p.IsIndexerFull(0));

  // 1.0 stays byte-neutral: no sparse fields, no refusal.
  nlohmann::json j10 = j;
  j10.erase("indexer_top_k");
  j10.erase("indexer_types");
  j10.erase("kv_cache_qat");
  j10.erase("index_layers");
  j10["layer_types"] = nlohmann::json::array();
  for (int i = 0; i < 50; ++i) j10["layer_types"].push_back("sliding_attention");
  HfConfig c10 = c;
  c10.raw = j10;
  const auto p10 = ParseKolibri1Params(c10);
  CHECK(p10.indexer_top_k == 0);
  CHECK_FALSE(p10.kv_cache_qat);
  CHECK(p10.indexer_types.empty());

  // Named refusals for each pinned value.
  auto bad = c;
  bad.raw["indexer_top_k"] = 1024;
  CHECK_THROWS_WITH(ParseKolibri1Params(bad), doctest::Contains("indexer_top_k must be 2048"));
  bad = c;
  bad.raw["indexer_candidate_block_size"] = 32;
  CHECK_THROWS_WITH(ParseKolibri1Params(bad), doctest::Contains("indexer_candidate_block_size must be 16"));
  bad = c;
  bad.raw["indexer_candidate_top_k_blocks"] = 512;
  CHECK_THROWS_WITH(ParseKolibri1Params(bad), doctest::Contains("indexer_candidate_top_k_blocks must be 1024"));
  bad = c;
  bad.raw["kv_cache_qat"] = false;
  CHECK_THROWS_WITH(ParseKolibri1Params(bad), doctest::Contains("kv_cache_qat must be true"));
}

TEST_CASE("kolibri11_u3: f32 mirror primitives match f64 references") {
  // Bf16 widening is exact.
  const float f = 1.25F;
  const uint16_t bits = [](float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
  }(f);
  CHECK(Bf16ToF32Local(bits) == f);

  // RMSNorm: f32 accumulation matches an f64 reference to ULP level.
  const int n = 8;
  const float x[n] = {1, -2, 3, -4, 0.5, -0.25, 7, -8};
  const uint16_t g[n] = {0x3F80, 0x4000, 0x3F00, 0x4040,
                         0x3F00, 0x4000, 0x3F80, 0x4040};  // 1,2,.75,3,...
  float y[n] = {};
  RmsNormF32(x, y, g, n, 1e-6F);
  double ss = 0;
  for (float v : x) ss += static_cast<double>(v) * v;
  const double rms = std::sqrt(ss / n + 1e-6);
  for (int i = 0; i < n; ++i) {
    const double want = (static_cast<double>(x[i]) / rms) *
                        Bf16ToF32Local(g[i]);
    CHECK(std::fabs(static_cast<double>(y[i]) - want) <= 1e-6);
  }

  // Sequential f32 matmul with widened bf16 weights matches f64 to ULP.
  const int m = 2, k = 4, c = 3;
  const float a[m * k] = {1, 2, 3, 4, -1, -2, -3, -4};
  const uint16_t w[c * k] = {0x3F80, 0x4000, 0x3F00, 0x4040,
                             0x4080, 0x3F80, 0x4000, 0x3F00,
                             0x4040, 0x4080, 0x3F80, 0x4000};
  float out[m * c] = {};
  MatmulF32(a, w, out, m, c, k);
  for (int r = 0; r < m; ++r)
    for (int j = 0; j < c; ++j) {
      double acc = 0;
      for (int i = 0; i < k; ++i)
        acc += static_cast<double>(a[r * k + i]) * Bf16ToF32Local(w[j * k + i]);
      CHECK(std::fabs(static_cast<double>(out[r * c + j]) - acc) <= 1e-5);
    }
}

TEST_CASE("kolibri11_u3: block pool activates past 16384 with 1024 blocks") {
  CHECK(PoolBlockCount(16000) == 0);
  CHECK(PoolBlockCount(16384) == 0);
  CHECK(PoolBlockCount(16385) == 1024);
  CHECK(PoolBlockCount(20000) == 1250);
  CHECK(PoolBlockCount(1000000) == 62500);
  // The top-k selection, unlike the allocation, is capped at 1024.
  CHECK(PoolSelectCount(16385) == 1024);
  CHECK(PoolSelectCount(20000) == 1024);
  CHECK(PoolSelectCount(1000000) == 1024);
  std::vector<int64_t> starts, ends;
  const int64_t n = PoolBlockRanges(20000, starts, ends);
  CHECK(n == 1250);
  REQUIRE(starts.size() == 1250);
  CHECK(starts[0] == 0);
  CHECK(ends[0] == 15);
  CHECK(starts[1249] == 19984);
  CHECK(ends[1249] == 19999);
}

// RED-FIRST (indexed-attention mirror): the score must bit-match the oracle's
// accumulation, not approximate it. ggml_compute_forward_lightning_indexer
// (ggml/src/ggml-cpu/ops.cpp:12491-12583) weights each head's ReLU dot BEFORE
// summing (w_route filled once at kolibri1.cpp:350-351) and the dot itself is
// ggml_vec_dot_f32's 4x4-lane FMA order (ggml/src/ggml-cpu/vec.cpp:11).
// The previous implementation summed unweighted dots sequentially and scaled
// once at the end — different rounding at real shapes.
TEST_CASE("kolibri11_u3: indexer score bit-matches the oracle accumulation") {
  constexpr int64_t kRoute = 12, kD = 128, kKv = 7;
  std::vector<float> q(static_cast<size_t>(kRoute * kD));
  std::vector<float> k(static_cast<size_t>(kKv * kD));
  uint64_t st = 0x9e3779b97f4a7c15ull;
  auto next = [&st] {
    st = st * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<float>(static_cast<int32_t>(st >> 33)) /
           static_cast<float>(0x40000000);
  };
  for (auto& v : q) v = next();
  for (auto& v : k) v = next();

  std::vector<float> got(static_cast<size_t>(kKv));
  IndexerScores(q.data(), k.data(), 1, kRoute, kD, kKv, got.data());

  const float w =
      1.0F / (static_cast<float>(kRoute) * std::sqrt(static_cast<float>(kD)));
  // Reference replica of ggml_vec_dot_f32's 4x4-lane FMA order, kept local so
  // the case compiles against any revision of the header.
  auto ref_dot = [](const float* x, const float* y, int64_t n) {
    float a[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    const int64_t np = n & ~int64_t{15};
    for (int64_t i = 0; i < np; i += 16)
      for (int64_t j = 0; j < 4; ++j)
        for (int64_t l = 0; l < 4; ++l)
          a[static_cast<size_t>(j)] =
              std::fma(x[i + j * 4 + l], y[i + j * 4 + l], a[static_cast<size_t>(j)]);
    float sum = (a[0] + a[1]) + (a[2] + a[3]);
    for (int64_t i = np; i < n; ++i) sum += x[i] * y[i];
    return sum;
  };
  for (int64_t s = 0; s < kKv; ++s) {
    float score = 0.0F;
    for (int64_t h = 0; h < kRoute; ++h) {
      const float dot = ref_dot(q.data() + h * kD, k.data() + s * kD, kD);
      score += std::fmax(0.0F, dot) * w;
    }
    CAPTURE(s);
    CHECK(got[static_cast<size_t>(s)] == score);
  }
}
