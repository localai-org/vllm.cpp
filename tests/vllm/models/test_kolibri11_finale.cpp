// Kolibri-1.1 U3 FINALE: the final stage (final norm + untied LM head) must
// reproduce the pinned oracle bitwise. The offline adjudication (PROCESS
// 2026-12-04, dec26 / oracle step25 of the chat_ignore_eos France leg)
// pinned the oracle form: result_norm = (inpL * scale) * output_norm with
// inpL = f32(post-FFW-normed MoE out) + f32 residual, ggml rms_norm_f32
// arithmetic (double sum of F32-ROUNDED squares, scale = 1/sqrtf(mean+eps),
// order (x * scale) * w), and the head as mul_mat over the STORED Q6_K
// output.weight with the f32 result_norm (ggml from_float -> Q8_K ->
// ggml_vec_dot_q6_K_q8_K) — the head_graph_probe through the pinned
// oracle's own libggml-cpu reproduced the oracle result_output exactly.
//
// The engine defects this test pins: the retired finale rounded the
// residual stream to bf16 before the norm (the L49-end cast), computed the
// norm into a bf16 dnorm, and ran the head on a bf16 dequantized master of
// the Q6_K weight — the recorded engine dec26 logits differed from the
// oracle result_output on 127999/128000 elements (max 0.05116).
//
// Red-first: the committed witness fixture is the ORACLE's result_norm bits
// for the engine's own bitwise-proven inputs, so the retired form fails;
// the control row (exact arithmetic in every form) passes before AND after.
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

// The GGUF layer_norm_rms_epsilon of the pinned Kolibri-1.1 Q4_K_M artifact.
constexpr float kEps = 9.999999974752427e-07f;
constexpr int64_t kH = 2560;

struct FinaleFixture {
  std::vector<float> x_in, x_res, gamma, witness;
};

std::string FixturePath() {
  return std::string(KOLIBRI11_SOURCE_DIR) +
         "/tests/fixtures/kolibri11-finale-norm-oracle-f32.tsv";
}

FinaleFixture LoadFixture() {
  FinaleFixture fx;
  std::FILE* f = std::fopen(FixturePath().c_str(), "r");
  REQUIRE_MESSAGE(f != nullptr, "finale fixture missing");
  char line[256];
  while (std::fgets(line, sizeof line, f) != nullptr) {
    if (line[0] == '#') continue;
    char tag[32];
    int idx = -1;
    uint32_t bits = 0;
    if (std::sscanf(line, "%31s\t%d\t%x", tag, &idx, &bits) != 3) continue;
    float v;
    std::memcpy(&v, &bits, 4);
    auto* dst = static_cast<std::vector<float>*>(nullptr);
    if (std::strcmp(tag, "x_in") == 0) dst = &fx.x_in;
    else if (std::strcmp(tag, "x_res") == 0) dst = &fx.x_res;
    else if (std::strcmp(tag, "gamma") == 0) dst = &fx.gamma;
    else if (std::strcmp(tag, "witness") == 0) dst = &fx.witness;
    if (dst == nullptr) continue;
    if ((int64_t)dst->size() <= idx) dst->resize((size_t)idx + 1);
    (*dst)[(size_t)idx] = v;
  }
  std::fclose(f);
  return fx;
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

// The production finale primitive: out = norm(res + x) * gamma, res = res + x.
// add_to_res mirrors the finale call site (the norm consumes the SUM).
std::vector<float> RunProduction(const std::vector<float>& x,
                                 const std::vector<float>& res_in,
                                 const std::vector<float>& gamma) {
  Tensor tx = MakeF32Row(x);
  Tensor tg = MakeF32Row(gamma);
  std::vector<float> rbuf = res_in;
  std::vector<float> obuf(res_in.size(), 0.0f);
  Tensor res = Tensor::Contiguous(rbuf.data(), vt::DType::kF32,
                                  vt::Device{vt::DeviceType::kCPU},
                                  {1, (int64_t)res_in.size()});
  Tensor out = Tensor::Contiguous(obuf.data(), vt::DType::kF32,
                                  vt::Device{vt::DeviceType::kCPU},
                                  {1, (int64_t)res_in.size()});
  vllm::Kolibri11AddRmsNormF32(tx, tg, res, out, kEps, true);
  std::vector<float> y(res_in.size());
  std::memcpy(y.data(), out.data, res_in.size() * sizeof(float));
  return y;
}

// Independent transcription of the pinned oracle form (the same arithmetic
// the offline adjudication reproduced 2560/2560 bitwise in f64 emulation).
std::vector<float> RefOracleForm(const std::vector<float>& x,
                                 const std::vector<float>& res_in,
                                 const std::vector<float>& w) {
  const size_t n = x.size();
  std::vector<double> s(n);
  for (size_t i = 0; i < n; ++i) s[i] = (double)res_in[i] + (double)x[i];
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const float sv = (float)s[i];
    const float sq = sv * sv;
    sum += (double)sq;
  }
  const float mean = (float)(sum / (double)n);
  const float scale = 1.0f / std::sqrt(mean + kEps);
  std::vector<float> y(n);
  for (size_t i = 0; i < n; ++i)
    y[i] = ((float)s[i] * scale) * w[i];
  return y;
}

unsigned BitsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  unsigned n = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a[i], 4);
    std::memcpy(&ub, &b[i], 4);
    if (ua != ub) ++n;
  }
  return n;
}

// The retired engine form: the residual stream rounded to bf16 before the
// norm and the norm output kept in bf16 — the recorded pre-fix defect.
uint32_t RneBf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

std::vector<float> RetiredBf16Form(const std::vector<float>& x,
                                   const std::vector<float>& res_in,
                                   const std::vector<float>& w) {
  const size_t n = x.size();
  std::vector<float> s(n);
  for (size_t i = 0; i < n; ++i) {
    const uint32_t u = RneBf16(res_in[i] + x[i]);
    const uint32_t wide = u << 16;
    std::memcpy(&s[i], &wide, 4);
  }
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const float sq = s[i] * s[i];
    sum += (double)sq;
  }
  const float mean = (float)(sum / (double)n);
  const float scale = 1.0f / std::sqrt(mean + kEps);
  std::vector<float> y(n);
  for (size_t i = 0; i < n; ++i) {
    const uint32_t u = RneBf16(s[i] * scale);
    const uint32_t wide = u << 16;
    float sv;
    std::memcpy(&sv, &wide, 4);
    y[i] = sv * w[i];
  }
  return y;
}

}  // namespace

TEST_CASE("finale final-norm reproduces the pinned oracle result_norm") {
  auto fx = LoadFixture();
  REQUIRE(fx.x_in.size() == (size_t)kH);
  REQUIRE(fx.x_res.size() == (size_t)kH);
  REQUIRE(fx.gamma.size() == (size_t)kH);
  REQUIRE(fx.witness.size() == (size_t)kH);

  // GREEN: the production primitive over the bitwise-proven f32 operands
  // must equal the oracle's result_norm BIT-FOR-BIT.
  auto got = RunProduction(fx.x_in, fx.x_res, fx.gamma);
  CHECK_MESSAGE(BitsDiff(got, fx.witness) == 0,
                "finale norm deviates from the pinned oracle result_norm bits");

  // CONTROL: the independent transcription must agree with the production
  // primitive — it forbids a fix that passes by weakening the comparison.
  auto ref = RefOracleForm(fx.x_in, fx.x_res, fx.gamma);
  CHECK(BitsDiff(ref, got) == 0);

  // RED capability: the RETIRED bf16-rounding form must NOT reproduce the
  // witness on the real finale operands (this keeps the test red-capable).
  auto retired = RetiredBf16Form(fx.x_in, fx.x_res, fx.gamma);
  CHECK_MESSAGE(BitsDiff(retired, fx.witness) > 0,
                "the retired bf16-rounded form unexpectedly matches the "
                "oracle — the fixture no longer separates the forms");
}

TEST_CASE("finale control row is exact in every summation form") {
  // Small-magnitude row where bf16 rounding and f32 summation are exact:
  // must pass against the transcription before AND after any repair.
  std::vector<float> x(kH), res(kH), w(kH);
  for (int64_t i = 0; i < kH; ++i) {
    x[(size_t)i] = (float)(i % 5) * 0.25f;
    res[(size_t)i] = (float)(i % 3) * 0.5f;
    w[(size_t)i] = 1.0f;
  }
  auto got = RunProduction(x, res, w);
  auto ref = RefOracleForm(x, res, w);
  CHECK(BitsDiff(ref, got) == 0);
}
