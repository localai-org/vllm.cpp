// Kolibri-1.1 U3: the f32-chain fused add-RMS-norm must reproduce the pinned
// ggml rms_norm_f32 arithmetic BIT-EXACTLY, including the square-product
// rounding: ggml accumulates the F32-ROUNDED square x[i]*x[i] into a double
// sum (ggml-cpu/ops.cpp, ggml_compute_forward_rms_norm_f32 @ 5f4d22289:
// `sum += (ggml_float)(x[i00] * x[i00])`), while the retired body accumulated
// the exact double product — a data-dependent 1-ULP tie difference in the
// scale, observed live as the L0 pos0 norm row's 1.9e-6 diff (2026-12-01
// decode-flash-chain comparator). Every f32-chain GEMM downstream quantizes
// activations, so one flipped scale bit cascades through the whole prefill
// (the recorded L2 slot-3 K/V corruption and the 24-gate residual).
//
// Red-first: the adversarial row below makes the two summation forms produce
// different scales, so the pre-fix body fails the bitwise comparison; the
// control row (small integers, exact in both forms) must pass before AND
// after — it forbids a fix that just perturbs the arithmetic.
#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <vector>

#include <cfloat>

#include "vllm/model_executor/models/kolibri1_forward.h"
#include "vt/tensor.h"

namespace {

using vt::Tensor;

constexpr float kEps = 1e-5f;

// Independent inline transcription of the pinned ggml rms_norm path
// (ops.cpp ggml_compute_forward_rms_norm_f32, GGML_RMS_NORM_FUSE_OP_MUL):
// the sum accumulates the f32-rounded square, mean and scale are f32,
// and the elementwise order is (x * scale) * w.
void RefGgmlRmsNorm(const std::vector<float>& x, const std::vector<float>& w,
                    float eps, std::vector<float>& y) {
  const int64_t n = (int64_t)x.size();
  double sum = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const float sq = x[(size_t)i] * x[(size_t)i];
    sum += (double)sq;
  }
  const float mean = (float)(sum / (double)n);
  const float scale = 1.0f / std::sqrtf(mean + eps);
  y.resize((size_t)n);
  for (int64_t i = 0; i < n; ++i)
    y[(size_t)i] = x[(size_t)i] * scale * w[(size_t)i];
}

// vt::Tensor is a non-owning view. A deque keeps every row's storage at a
// stable address for the whole process, so the view outlives its use and the
// container frees the memory at exit instead of leaking it.
Tensor MakeF32Row(const std::vector<float>& v) {
  static std::deque<std::vector<float>> store;
  store.push_back(v);
  return Tensor::Contiguous(store.back().data(), vt::DType::kF32,
                            vt::Device{vt::DeviceType::kCPU},
                            {1, (int64_t)v.size()});
}

// A row whose f32-rounded square sum differs from the exact double-product
// sum: values just above 1 make x*x round, and 2048 terms accumulate the
// rounding into the low bits of the double sum — enough to flip the scale's
// last bit.
std::vector<float> AdversarialRow(int64_t n) {
  std::vector<float> v((size_t)n);
  for (int64_t i = 0; i < n; ++i) {
    const float base = 1.0f + (float)(i % 7) * 0.125f;
    const float tick = 3.0f * FLT_EPSILON * (float)((i * 13) % 5);
    v[(size_t)i] = base + tick;
  }
  return v;
}

std::vector<float> ControlRow(int64_t n) {
  std::vector<float> v((size_t)n);
  for (int64_t i = 0; i < n; ++i) v[(size_t)i] = (float)(i % 5) * 0.5f;
  return v;
}

// Runs the production primitive on one row and returns the normalized output.
std::vector<float> RunProduction(const std::vector<float>& x,
                                 const std::vector<float>& w) {
  Tensor tx = MakeF32Row(x);
  Tensor tw = MakeF32Row(w);
  std::vector<float> rbuf(x.size(), 0.0f);
  std::vector<float> obuf(x.size(), 0.0f);
  Tensor res = Tensor::Contiguous(rbuf.data(), vt::DType::kF32, vt::Device{vt::DeviceType::kCPU},
                                  {1, (int64_t)x.size()});
  Tensor out = Tensor::Contiguous(obuf.data(), vt::DType::kF32, vt::Device{vt::DeviceType::kCPU},
                                  {1, (int64_t)x.size()});
  vllm::Kolibri11AddRmsNormF32(tx, tw, res, out, kEps, false);
  std::vector<float> y(x.size());
  std::memcpy(y.data(), out.data, x.size() * sizeof(float));
  return y;
}

unsigned CountDiffBits(const std::vector<float>& a, const std::vector<float>& b) {
  unsigned n = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a[i], 4);
    std::memcpy(&ub, &b[i], 4);
    if (ua != ub) ++n;
  }
  return n;
}

}  // namespace

TEST_CASE("add-norm f32 chain reproduces the ggml square-product rounding") {
  const int64_t H = 2048;
  // Non-trivial gamma: all-1.0 weights would also hide a multiply-order
  // mutation, and the transcription claims (x * scale) * w, ggml's order.
  std::vector<float> w(H);
  for (int64_t i = 0; i < H; ++i) w[(size_t)i] = 0.75f + (float)(i % 9) * 0.0625f;

  // RED case: the retired double-product body computes a different scale.
  auto x = AdversarialRow(H);
  std::vector<float> ref;
  RefGgmlRmsNorm(x, w, kEps, ref);
  auto got = RunProduction(x, w);
  CHECK_MESSAGE(CountDiffBits(ref, got) == 0,
                "production add-norm deviates from the pinned ggml arithmetic "
                "on the f32-rounded-square-sum row");

  // CONTROL row: exact in both summation forms; must pass before and after.
  auto cx = ControlRow(H);
  std::vector<float> cref;
  RefGgmlRmsNorm(cx, w, kEps, cref);
  auto cgot = RunProduction(cx, w);
  CHECK(CountDiffBits(cref, cgot) == 0);

  // The adversarial row genuinely separates the two summation forms (the
  // retired reference must NOT match the ggml reference on it — this guard
  // keeps the test red-capable if ggml ever changes its accumulation).
  double s_float_products = 0.0, s_double_products = 0.0;
  for (float v : x) {
    s_float_products += (double)(v * v);
    s_double_products += (double)v * (double)v;
  }
  CHECK(s_float_products != s_double_products);
}
