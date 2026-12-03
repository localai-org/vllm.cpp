// Kolibri-1.1 U3: the f32 silu-mul computes exp through ggml's VECTORIZED
// expf (ggml_v_expf float32x4_t, ggml-cpu/vec.h:1184-1222 @ 5f4d22289), not
// libm expf.
//
// Red-first (2026-12-03 MoE-tower wave): the previous SiluMulF32 body used
// std::exp. Against the pinned oracle's decode taps that leaves a 439/3584
// 1-ULP band on the L0 dense swiglu at j0 (u3dump evidence, ggml-v-expf
// adjudication), the sub-ULP seed the tap-free logits instrument traced to
// the tower. The retired arm is pinned here with the adversarial value from
// that band so the regression cannot come back silently.
#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "vllm/model_executor/models/kolibri1_forward.h"

namespace {

// The reference transcription of ggml_v_expf (float32x4_t, vec.h:1184 @
// 5f4d22289), lane-wise scalar — every operation a single f32 op, explicit
// fmaf where the NEON uses vfma/vfms.
float RefVExpf(float x) {
  const float r = 0x1.8p23f;
  const float z = fmaf(x, 0x1.715476p+0f, r);
  const float n = z - r;
  const float b = fmaf(-n, 0x1.7f7d1cp-20f, fmaf(-n, 0x1.62e4p-1f, x));
  uint32_t zu;
  std::memcpy(&zu, &z, 4);
  const uint32_t e = zu << 23;
  float k;
  {
    const uint32_t kb = e + 0x3f800000u;
    std::memcpy(&k, &kb, 4);
  }
  const bool c = std::fabs(n) > 126.0f;
  const float u = b * b;
  const float inner1 = fmaf(0x1.555e66p-3f, b, 0x1.fffdb6p-2f);
  const float inner2 = fmaf(0x1.0e4020p-7f, b, 0x1.573e2ep-5f);
  const float mid = fmaf(inner2, u, inner1);
  const float j = fmaf(mid, u, 0x1.ffffecp-1f * b);
  if (!c) return fmaf(k, j, k);
  const uint32_t d = (n <= 0.0f ? 0x82000000u : 0u);
  float s1;
  {
    const uint32_t sb = d + 0x7f000000u;
    std::memcpy(&s1, &sb, 4);
  }
  float s2;
  {
    const uint32_t s2b = e - d;
    std::memcpy(&s2, &s2b, 4);
  }
  if (std::fabs(n) > 192.0f) return s1 * s1;
  if (c) return fmaf(s2, j, s2) * s1;
  return fmaf(k, k, j);
}

uint32_t BitsOf(float v) {
  uint32_t b;
  std::memcpy(&b, &v, 4);
  return b;
}

}  // namespace

TEST_CASE("kolibri11 silu-mul: ggml v_expf transcription is exact") {
  // The j0 dense-gate row from the oracle taps (u3dump ggml-v-expf
  // adjudication 2026-12-03) plus adversarial expf-domain values.
  std::vector<float> xs = {
      -2.3281405f,  -2.20059252f, -1.87790906f, -0.973969042f,
      -0.559024572f, 0.35080117f,  0.774186432f, 2.56154346f,
      3.97861457f,  8.5f,         -8.5f,        20.0f,
      -20.0f,       88.0f,        -104.0f,      96.0f,
      -96.0f,       0.0f,         -1.0f,        1.0f,
  };
  for (float x : xs) {
    CHECK(vllm::Kolibri11GgmlVExpfExportedF32(-x) == RefVExpf(-x));
  }
  // The vector loop's tail never fires on kolibri widths (all multiples of
  // 16), so the lane-wise transcription covers every element the oracle runs.
}

TEST_CASE("kolibri11 silu-mul: mul order and retired std::exp arm") {
  const int64_t n = 16;
  std::vector<float> g(n), u(n), a(n);
  for (int64_t i = 0; i < n; ++i) {
    g[static_cast<size_t>(i)] = -2.3281405f + 0.117f * i;
    u[static_cast<size_t>(i)] = -0.0202014595f + 0.001f * i;
  }
  vllm::Kolibri11SiluMulGgmlF32(g.data(), u.data(), a.data(), n);
  for (int64_t i = 0; i < n; ++i) {
    const float want = (g[static_cast<size_t>(i)] /
                        (1.0F + RefVExpf(-g[static_cast<size_t>(i)]))) *
                       u[static_cast<size_t>(i)];
    CHECK(BitsOf(a[static_cast<size_t>(i)]) == BitsOf(want));
  }
  // RETIRED ARM WITNESS: std::exp disagrees with the ggml polynomial on the
  // adversarial value the oracle band pinned (this exact pair differed in
  // the j0 dense-swiglu tap comparison: engine bcc23f04 vs oracle bcc23f03).
  // If the primitive ever goes back to libm expf, the first CHECK goes red.
  const float v = -2.3281405f;
  const float libm = v / (1.0F + std::exp(-v));
  const float ggml = v / (1.0F + RefVExpf(-v));
  MESSAGE("libm bits=" << BitsOf(libm) << " ggml bits=" << BitsOf(ggml));
  // The engine rides the ggml polynomial, not libm: pin the silu bits and
  // require the two arms to genuinely disagree (the red property — a libm
  // regression flips this CHECK).
  CHECK(BitsOf(vllm::Kolibri11SiluMulOneF32(v)) == BitsOf(ggml));
  CHECK(BitsOf(libm) != BitsOf(ggml));
}
