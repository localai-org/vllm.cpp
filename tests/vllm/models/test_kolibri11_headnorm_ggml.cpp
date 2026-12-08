// Kolibri-1.1 U3: the per-head qk-norm on the f32 mirror path must reproduce
// the pinned ggml rms_norm_f32 reduction BIT-EXACTLY. The shared
// vt::RmsNormKernel accumulates the variance sum in f32 (sequential float
// adds of x*x); ggml accumulates the F32-ROUNDED square into a DOUBLE
// (ops.cpp @ 5f4d22289: `sum += (ggml_float)(x[i00]*x[i00])`, scale =
// 1/sqrtf(mean+eps), elementwise (x*scale)*w) — a data-dependent 1-ULP tie
// difference, adjudicated live on q head 1 by the 2026-12-02 bitwise taps
// (the norm ULP band left after the rope seed fix).
//
// Red-first: the adversarial row makes the f32 sum and the double sum of
// f32-rounded squares produce different scales; the control row is exact in
// both forms.
#include <deque>

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <cfloat>
#include <cstring>

#include "vt/tensor.h"
#include <vector>

#include "vllm/model_executor/models/kolibri1_forward.h"
#include "vt/tensor.h"

namespace {

using vt::Tensor;

constexpr float kEps = 1e-6f;
constexpr int64_t kH = 128;

// Independent transcription of ggml rms_norm_f32 (ops.cpp @ 5f4d22289).
void RefGgmlHeadNorm(const std::vector<float>& x, const std::vector<float>& w,
                     float eps, std::vector<float>& y) {
  double sum = 0.0;
  for (int64_t i = 0; i < kH; ++i) {
    const float sq = x[(size_t)i] * x[(size_t)i];
    sum += static_cast<double>(sq);
  }
  const float mean = static_cast<float>(sum / static_cast<double>(kH));
  const float scale = 1.0f / std::sqrt(mean + eps);
  y.resize((size_t)kH);
  for (int64_t i = 0; i < kH; ++i)
    y[(size_t)i] = x[(size_t)i] * scale * w[(size_t)i];
}

// The retired shared form: f32 sequential sum (vt::RmsNormKernel).
void RefF32SumNorm(const std::vector<float>& x, const std::vector<float>& w,
                   float eps, std::vector<float>& y) {
  float sumsq = 0.0f;
  for (int64_t i = 0; i < kH; ++i) sumsq += x[(size_t)i] * x[(size_t)i];
  const float inv = 1.0f / std::sqrt(sumsq / static_cast<float>(kH) + eps);
  y.resize((size_t)kH);
  for (int64_t i = 0; i < kH; ++i) y[(size_t)i] = x[(size_t)i] * inv * w[(size_t)i];
}

// vt::Tensor is a non-owning view. A deque keeps each row at a stable address
// for the whole process, so every view outlives its use and the container
// frees the memory at exit instead of leaking it.
Tensor MakeQ(const std::vector<float>& v) {
  static std::deque<std::vector<float>> store;
  store.push_back(v);
  return Tensor::Contiguous(store.back().data(), vt::DType::kF32,
                            vt::Device{vt::DeviceType::kCPU}, {1, 1, kH});
}

Tensor MakeW() {
  static std::deque<std::vector<float>> store;
  std::vector<float>& w = store.emplace_back((size_t)kH);
  for (int64_t i = 0; i < kH; ++i) w[(size_t)i] = 0.75f + 0.0625f * (float)(i % 9);
  return Tensor::Contiguous(w.data(), vt::DType::kF32,
                            vt::Device{vt::DeviceType::kCPU}, {kH});
}

}  // namespace

TEST_CASE("kolibri11 head norm reproduces the ggml double-sum reduction") {
  std::vector<float> w((size_t)kH);
  for (int64_t i = 0; i < kH; ++i) w[(size_t)i] = 0.75f + 0.0625f * (float)(i % 9);

  // Adversarial row: values just above 1 make each square round in f32 and
  // the two accumulations land on different scale bits.
  std::vector<float> x((size_t)kH);
  for (int64_t i = 0; i < kH; ++i)
    x[(size_t)i] = 1.0f + 0.125f * (float)(i % 7) + 3.0f * FLT_EPSILON * (float)((i * 13) % 5);

  std::vector<float> ref, retired;
  RefGgmlHeadNorm(x, w, kEps, ref);
  RefF32SumNorm(x, w, kEps, retired);

  unsigned seed_diffs = 0;
  for (int64_t i = 0; i < kH; ++i) {
    uint32_t a, b;
    std::memcpy(&a, &retired[(size_t)i], 4);
    std::memcpy(&b, &ref[(size_t)i], 4);
    if (a != b) ++seed_diffs;
  }
  CHECK_MESSAGE(seed_diffs > 0,
                "the retired f32-sum form matched the ggml double-sum form on "
                "the adversarial row — the row is no longer a red witness");

  Tensor q = MakeQ(x);
  Tensor tw = MakeW();
  vllm::Kolibri11HeadRmsNormGgmlF32(q, tw, kEps);
  const auto* got = static_cast<const float*>(q.data);
  for (int64_t i = 0; i < kH; ++i) {
    uint32_t a, b;
    std::memcpy(&a, &got[i], 4);
    std::memcpy(&b, &ref[(size_t)i], 4);
    CHECK_MESSAGE(a == b, "head norm dim ", i,
                  " deviates from the pinned ggml bits");
  }

  // CONTROL: small integers, exact in both accumulation forms.
  std::vector<float> cx((size_t)kH);
  for (int64_t i = 0; i < kH; ++i) cx[(size_t)i] = 0.5f * (float)(i % 5);
  std::vector<float> cref,cret;
  RefGgmlHeadNorm(cx, w, kEps, cref);
  RefF32SumNorm(cx, w, kEps, cret);
  Tensor cq = MakeQ(cx);
  vllm::Kolibri11HeadRmsNormGgmlF32(cq, tw, kEps);
  const auto* cgot = static_cast<const float*>(cq.data);
  for (int64_t i = 0; i < kH; ++i) {
    uint32_t a, b;
    std::memcpy(&a, &cgot[i], 4);
    std::memcpy(&b, &cref[(size_t)i], 4);
    CHECK_MESSAGE(a == b, "control row dim ", i, " deviates");
  }
}
