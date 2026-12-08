// Kolibri-1.1 U3: the 1.1 f32-attention path's RoPE must reproduce the pinned
// ggml rope arithmetic BIT-EXACTLY. The oracle (ops.cpp @ 5f4d22289) builds
// the theta cache as an f32 SEQUENTIAL CHAIN — `theta = pos`, then one
// `theta *= powf(freq_base, -2.0f/n_dims)` per pair — and rotates with the
// pinned gcc contraction of `x*c - y*s` / `x*s + y*c` (fmaf(-y, s, x*c) and
// fmaf(x, s, y*c)). The retired engine form derived each pair's theta in
// double (`std::pow(base, -2.0*i/rot)`, cos/sin in double) — a data-dependent
// 1-4 ULP difference on roped dims, adjudicated 2026-12-02 by the bitwise
// write-time taps as the dec2-input chain seed: identical norm outputs, first
// diverging bits in the rope output (q dim0 3bcea7b0 vs oracle 3bcea7b4),
// amplified ~200x per stage by the quantized GEMM activation-quantization
// ties (the 543-vs-14147 flip at raw-probe j=2).
//
// Red-first: the fixture is the live L0 decode-1 row (q head 0), whose
// pre-rope inputs are bitwise-equal on both sides, so ANY arithmetic deviation
// fails. The retired double-theta form provably differs on this row (its
// dim0 result 3bcea7b0 != the oracle 3bcea7b4); the control pair (pos=0,
// identity rotation) must pass before AND after — it forbids a fix that just
// perturbs the arithmetic.
#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

#include "vllm/model_executor/models/kolibri1_forward.h"
#include "vt/tensor.h"

namespace {

using vt::Tensor;

float BitsToFloat(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct FixtureRow {
  int dim;
  uint32_t input;
  uint32_t expected;
};

std::vector<FixtureRow> LoadFixture(const std::string& path) {
  std::vector<FixtureRow> rows;
  FILE* f = std::fopen(path.c_str(), "r");
  REQUIRE(f != nullptr);
  char line[256];
  while (std::fgets(line, sizeof line, f) != nullptr) {
    if (line[0] == '#') continue;
    FixtureRow r{};
    if (std::sscanf(line, "%d\t%x\t%x", &r.dim, &r.input, &r.expected) == 3)
      rows.push_back(r);
  }
  std::fclose(f);
  return rows;
}

// Independent inline transcription of the pinned ggml rope (ops.cpp
// ggml_rope_cache_init + rotate_pairs @ 5f4d22289): f32 theta chain, cosf/
// sinf, and the pinned gcc rotation contraction.
void RefGgmlRope(std::vector<float>& q, int rot, double base, int pos) {
  const int half = rot / 2;
  const float theta_scale = std::pow(static_cast<float>(base), -2.0F / static_cast<float>(rot));
  float theta = static_cast<float>(pos);
  for (int i = 0; i < half; ++i) {
    const float c = std::cos(theta);
    const float s = std::sin(theta);
    const float x = q[(size_t)i];
    const float y = q[(size_t)i + (size_t)half];
    q[(size_t)i] = std::fma(-y, s, x * c);
    q[(size_t)i + (size_t)half] = std::fma(x, s, y * c);
    theta *= theta_scale;
  }
}

// The RETIRED engine form: double theta per pair, double cos/sin, separate
// mul/sub. Kept as the red witness: it must differ from the oracle on the
// fixture row (the adjudicated seed), never as production.
void RetiredDoubleThetaRope(std::vector<float>& q, int rot, double base, int pos) {
  const int half = rot / 2;
  for (int i = 0; i < half; ++i) {
    const double freq = std::pow(base, -2.0 * i / rot);
    const double angle = static_cast<double>(pos) * freq;
    const float c = static_cast<float>(std::cos(angle));
    const float s = static_cast<float>(std::sin(angle));
    const float x = q[(size_t)i];
    const float y = q[(size_t)i + (size_t)half];
    q[(size_t)i] = x * c - y * s;
    q[(size_t)i + (size_t)half] = x * s + y * c;
  }
}

// vt::Tensor is a non-owning view. A deque keeps each buffer at a stable
// address for the whole process, so every view outlives its use and the
// container frees the memory at exit instead of leaking it.
Tensor MakeQ(const std::vector<float>& v) {
  static std::deque<std::vector<float>> store;
  store.push_back(v);
  return Tensor::Contiguous(store.back().data(), vt::DType::kF32,
                            vt::Device{vt::DeviceType::kCPU},
                            {1, 1, (int64_t)v.size()});
}

Tensor MakeK() {
  static std::deque<std::vector<float>> store;
  store.emplace_back(128, 0.0f);
  return Tensor::Contiguous(store.back().data(), vt::DType::kF32,
                            vt::Device{vt::DeviceType::kCPU}, {1, 1, 128});
}

Tensor MakePositions(int32_t p) {
  static std::deque<int32_t> store;
  store.push_back(p);
  return Tensor::Contiguous(&store.back(), vt::DType::kI32,
                            vt::Device{vt::DeviceType::kCPU}, {1});
}

}  // namespace

TEST_CASE("kolibri11 rope reproduces the pinned ggml theta-chain arithmetic") {
  // Adjudicated live geometry: rope_theta 10000, rotary_dim 128, decode-1
  // query position 6 (the kolibri position tensor's own value at that step).
  const double kBase = 10000.0;
  const int kRot = 128;
  const int kPos = 6;
  const auto rows = LoadFixture(std::string(KOLIBRI11_SOURCE_DIR) +
                                "/tests/fixtures/kolibri11-rope-oracle-f32.tsv");
  REQUIRE(rows.size() == 128);

  std::vector<float> x(128);
  std::vector<float> want(128);
  for (const auto& r : rows) {
    x[(size_t)r.dim] = BitsToFloat(r.input);
    want[(size_t)r.dim] = BitsToFloat(r.expected);
  }

  // RED witness: the retired double-theta form deviates from the oracle on
  // this row — the two forms are not interchangeable and the seed was real.
  {
    auto retired = x;
    RetiredDoubleThetaRope(retired, kRot, kBase, kPos);
    unsigned diffs = 0;
    for (size_t i = 0; i < want.size(); ++i) {
      uint32_t a, b;
      std::memcpy(&a, &retired[i], 4);
      std::memcpy(&b, &want[i], 4);
      if (a != b) ++diffs;
    }
    CHECK_MESSAGE(diffs > 0,
                  "the retired double-theta rope matched the oracle on a row "
                  "where the 2026-12-02 taps adjudicated a deviation — "
                  "fixture is no longer the red witness");
  }

  // The independent transcription must agree with the production primitive
  // (the transcription IS the red-first oracle here; the fixture carries the
  // pinned oracle's own bits as the ground truth).
  std::vector<float> ref = x;
  RefGgmlRope(ref, kRot, kBase, kPos);
  unsigned ref_diffs = 0;

  // Production primitive: bitwise-equal to the oracle on the same inputs.
  Tensor q = MakeQ(x);
  Tensor k = MakeK();
  Tensor pos = MakePositions(kPos);
  vllm::Kolibri11GgmlRopeNeoxF32(q, k, pos, kBase, kRot);
  const auto* got = static_cast<const float*>(q.data);
  for (size_t i = 0; i < want.size(); ++i) {
    uint32_t a, b;
    std::memcpy(&a, &got[i], 4);
    std::memcpy(&b, &ref[i], 4);
    if (a != b) ++ref_diffs;
  }
  CHECK_MESSAGE(ref_diffs == 0,
                "production rope deviates from the independent transcription");
  for (size_t i = 0; i < want.size(); ++i) {
    uint32_t a, b;
    std::memcpy(&a, &got[i], 4);
    std::memcpy(&b, &want[i], 4);
    CHECK_MESSAGE(a == b, "rope output dim ", i, " deviates from the pinned "
                                                     "oracle bits");
  }

  // CONTROL: pos=0 is the identity rotation, exact in every form — must pass
  // before and after; it forbids a fix that merely perturbs the arithmetic.
  std::vector<float> cx(128);
  for (int i = 0; i < 128; ++i) cx[(size_t)i] = 0.5f + 0.25f * (float)(i % 8);
  Tensor cq = MakeQ(cx);
  Tensor ck = MakeK();
  Tensor cpos = MakePositions(0);
  vllm::Kolibri11GgmlRopeNeoxF32(cq, ck, cpos, kBase, kRot);
  const auto* cgot = static_cast<const float*>(cq.data);
  for (int i = 0; i < 128; ++i) {
    CHECK_EQ(cgot[i], cx[(size_t)i]);
  }
}
