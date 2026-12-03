// vllm.cpp ORIGINAL — the `inkling2_loop` host-op unit tests, row
// NEW-CANDIDATE-PORTS W1. Ports the APPLICABLE math references from upstream
// tests/models/inkling2/test_core_ops.py at vLLM ab18334a4 (PR #69028),
// preserving parameters and tolerances; the CUDA/GPU-kernel cases are not
// applicable to this CPU arm. Host f32 replaces the torch bf16 operand.
#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <tuple>
#include <vector>

#include "vllm/model_executor/models/inkling2_loop.h"
#include "vllm/model_executor/models/inkling2_ggml_dots.h"
#include "vllm/model_executor/models/inkling2_q5k_repack_gemv.h"
#include "vt/quant.h"
#include "vllm/model_executor/models/inkling2_loop_ops.h"
#include "vllm/model_executor/models/inkling2_loop_paged.h"

namespace {

using vllm::Inkling2LoopTensor;

bool Close(float a, float b, float atol, float rtol) {
  return std::fabs(a - b) <= atol + rtol * std::fabs(b);
}

std::vector<float> Rnd(int64_t n, uint32_t seed) {
  std::mt19937 gen(seed);
  std::normal_distribution<float> d(0.0F, 1.0F);
  std::vector<float> v(static_cast<size_t>(n));
  for (float& f : v) f = d(gen);
  return v;
}

Inkling2LoopTensor Tensor(std::vector<int64_t> shape, const std::vector<float>& v) {
  Inkling2LoopTensor t;
  t.shape = std::move(shape);
  t.data = v;
  return t;
}

}  // namespace



TEST_CASE("inkling2_loop flash score dot bit-matches ggml_vec_dot_f16_f32") {
  // The flash K tensor is the F16 cache row, so the executed score dot is
  // ggml_vec_dot_f16_f32's GGML_SIMD branch: per-64-chunk ggml_vec_dot_f32
  // results summed in f64 (ggml-cpu/vec.cpp:425-449). Pinned against the
  // live libggml-cpu.so of the pinned tap build (abca69200) under the
  // project's own -ffp-contract=off flags; bit-pinned goldens, one seeded
  // generator per case.
  struct Case {
    unsigned seed;
    float x0;
    float want;
  };
  constexpr Case kCases[] = {
      {20261203u, 0.878904521F, -16.0916786F},
      {20261204u, -1.21295893F, -3.96095514F},
      {20261205u, -2.09395981F, -18.9713593F},
      {20261206u, 0.639203906F, 12.4298801F},
  };
  for (const Case& c : kCases) {
    std::mt19937 gen(c.seed);
    std::normal_distribution<float> d(0.0F, 1.0F);
    std::vector<float> xf(128), y(128);
    for (int64_t i = 0; i < 128; ++i) {
      xf[static_cast<size_t>(i)] = d(gen);
      y[static_cast<size_t>(i)] = d(gen);
    }
    REQUIRE(xf[0] == c.x0);
    std::vector<float> xr(128);
    for (int64_t i = 0; i < 128; ++i) {
      const auto h = static_cast<_Float16>(xf[static_cast<size_t>(i)]);
      xr[static_cast<size_t>(i)] = static_cast<float>(h);
    }
    CHECK(vllm::Inkling2DotF16F32(xr.data(), y.data(), 128) == c.want);
  }
}

TEST_CASE("inkling2_loop f32 score dot bit-matches ggml_vec_dot_f32") {
  // The flash_attn_ext score dot for an F32 K cache is ggml_vec_dot_f32's
  // NEON branch (ggml-cpu/vec.cpp:105-152), not the double-accumulating
  // scalar fallback. Pinned against the live libggml-cpu.so of the pinned
  // tap build (abca69200); the sequence below reproduces the vectors the
  // goldens were captured from.
  struct Case {
    int64_t n;
    float want;
  };
  // Goldens captured from the live libggml-cpu.so under the project's own
  // -ffp-contract=off flags (the generator draws are themselves
  // contraction-sensitive), bit-pinned to survive decimal round-trip.
  constexpr Case kCases[] = {
      {128, -22.4058952F}, {128, -3.87644577F},  {128, -12.3237677F},
      {128, -15.6224155F}, {23, -1.21663249F},   {23, -1.90797222F},
      {23, -1.30924237F},  {23, 0.53867352F},
  };
  std::mt19937 gen(20261202);
  std::normal_distribution<float> d(0.0F, 1.0F);
  int scalar_would_lose = 0;
  for (const Case& c : kCases) {
    std::vector<float> x(static_cast<size_t>(c.n)),
        y(static_cast<size_t>(c.n));
    for (int64_t i = 0; i < c.n; ++i) {
      x[static_cast<size_t>(i)] = d(gen);
      y[static_cast<size_t>(i)] = d(gen);
    }
    CHECK(vllm::Inkling2DotF32Vec(x.data(), y.data(), c.n) == c.want);
    double acc = 0.0;
    for (int64_t i = 0; i < c.n; ++i)
      acc += static_cast<double>(x[static_cast<size_t>(i)]) *
             y[static_cast<size_t>(i)];
    if (static_cast<float>(acc) != c.want) ++scalar_would_lose;
  }
  // Mutation guard: the pinned goldens must discriminate the NEON form from
  // the old double-accumulating mirror. If they ever agree, the pin is blind.
  CHECK(scalar_would_lose > 0);
}

TEST_CASE("inkling2_loop attn-res combine bit-matches ggml_vec_dot_f32 per n") {
  // The AttnRes bank-mix weighted sum executes ggml_vec_dot_f32 over the n
  // states, whose association changes with n: the executed binary contracts
  // each 4-element group as fmul then fadd and runs a <=3 remainder as
  // explicit fma. n<=2 therefore validated bitwise under a plain ascending
  // fma chain while n>=4 diverged (892/2304 ULP at il12, wave-11 hex taps).
  // Goldens are raw output words of Inkling2AttnRes (dim 16, seeds 20261203,
  // normal draws, query scaled by sqrt(dim)) captured from the fixed build.
  constexpr int64_t dim = 16;
  struct Golden {
    int64_t ns;
    uint32_t word;
  };
  constexpr Golden kGoldens[] = {
      {3, 0x3f2990eeu}, {3, 0xbf53b051u}, {3, 0xbf583256u},
      {3, 0x3fa29560u}, {4, 0x3c1b00d9u}, {4, 0x3d76fd81u},
      {4, 0x3f6ac1ffu}, {4, 0x3eddad5fu}, {5, 0x3f4a13d1u},
      {5, 0xbf75c67bu}, {5, 0xbf6dacf2u}, {5, 0x3fa3316cu},
  };
  size_t g = 0;
  for (int64_t ns : {3, 4, 5}) {
    std::mt19937 gen(20261203);
    std::normal_distribution<float> d(0.0F, 1.0F);
    std::vector<std::vector<float>> src;
    for (int64_t s = 0; s < ns; ++s) {
      std::vector<float> v(static_cast<size_t>(dim));
      for (auto& f : v) f = d(gen);
      src.push_back(v);
    }
    std::vector<float> last(static_cast<size_t>(dim));
    for (auto& f : last) f = d(gen);
    std::vector<float> q(static_cast<size_t>(dim));
    for (auto& f : q) f = d(gen) * std::sqrt(static_cast<float>(dim));
    std::vector<const float*> sources;
    for (const auto& v : src) sources.push_back(v.data());
    float out[16];
    vllm::Inkling2AttnRes(out, sources, last.data(), q.data(), 1, 1, dim);
    for (int64_t k = 0; k < 4; ++k, ++g) {
      uint32_t u;
      std::memcpy(&u, out + k, 4);
      CHECK(u == kGoldens[g].word);
    }
  }
  REQUIRE(g == sizeof(kGoldens) / sizeof(kGoldens[0]));
}

TEST_CASE("inkling2_loop nvfp4 expert dot bit-matches ggml_vec_dot_nvfp4_q8_0") {
  // The expert weights are NVFP4, so mul_mat_id runs the executed NEON
  // DOTPROD ggml_vec_dot_nvfp4_q8_0 (ggml-cpu/arch/arm/quants.c:815-905):
  // two sdot chains over the zip'd q8 16-byte halves, one vpaddq into four
  // sumi lanes, four f32 lanes each holding one fma per super-block, and a
  // pairwise lane reduce. Pinned against the live libggml-cpu.so of the
  // pinned tap build (abca69200); bit-pinned goldens, one seeded generator
  // per case. Inputs are re-derived byte-for-byte from the same seed.
  struct Case {
    int64_t n;
    unsigned seed;
    int x0;
    float want;
  };
  constexpr Case kCases[] = {
      {2304, 20261207u, 206, -0x1.089308p+17F},
      {2304, 20261208u, 201, -0x1.b975a4p+18F},
      {512, 20261209u, 254, 0x1.b59de4p+15F},
      {512, 20261210u, 62, 0x1.5844d8p+15F},
      {64, 20261211u, 146, 0x1.1f802cp+5F},
      {64, 20261212u, 123, -0x1.4f7efcp+10F},
  };
  for (const Case& c : kCases) {
    std::mt19937 rng(c.seed);
    std::uniform_int_distribution<int> byte(0, 255);
    const int64_t nb = c.n / 64;
    std::vector<uint8_t> x(static_cast<size_t>(36 * nb)),
        y(static_cast<size_t>(34 * 2 * nb));
    for (auto& b : x) b = static_cast<uint8_t>(byte(rng));
    for (auto& b : y) b = static_cast<uint8_t>(byte(rng));
    for (int64_t ib = 0; ib < nb; ++ib) {
      for (int qb = 0; qb < 2; ++qb) {
        uint8_t* d = &y[static_cast<size_t>((2 * ib + qb) * 34)];
        d[0] = static_cast<uint8_t>(byte(rng));
        d[1] = static_cast<uint8_t>(byte(rng) & 0x3e);
        if (d[0] == 0 && d[1] == 0) d[0] = 0x40;
      }
    }
    REQUIRE(static_cast<int>(x[0]) == c.x0);
    CHECK(vllm::inkling2_dots::DotNvfp4Q8_0(x.data(), y.data(), c.n) ==
          c.want);
  }
}

TEST_CASE("inkling2_loop served logits cannot sample a padded id") {
  // The runner samples over config.vocab_size (the padded GGUF width). A
  // temperature-0 step must return the argmax of the ORACLE's unpadded vocab,
  // never a padded slot holding stale row bytes.
  constexpr int64_t vocab = 8, padded = 12;
  float scores[padded] = {0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F,
                          1e30F, 1e30F, 1e30F, 1e30F};
  float served[padded];
  vllm::Inkling2LoopServeLogits(served, scores, vocab, padded, 0.0F);
  for (int64_t i = vocab; i < padded; ++i)
    CHECK(served[static_cast<size_t>(i)] ==
          -std::numeric_limits<float>::infinity());
  int64_t best = 0;
  for (int64_t i = 1; i < padded; ++i)
    if (served[static_cast<size_t>(i)] > served[static_cast<size_t>(best)])
      best = i;
  CHECK(best == 7);
}

TEST_CASE("inkling2_loop packed cache slots never alias") {
  // The runner only publishes 24 in-range layer names, so the 48 loop slots
  // are packed into disjoint head planes and short-conv channel blocks of one
  // published cache. Break the packing (alias two slots) and this fails.
  vllm::Inkling2LoopParams p;
  p.layers = 24;
  p.core_start = 6;
  p.core_end = 18;
  p.passes = 3;
  p.n_slots = p.layers + (p.passes - 1) * (p.core_end - p.core_start);
  REQUIRE(p.n_slots == 48);
  std::vector<int64_t> packed(static_cast<size_t>(p.n_slots));
  for (int64_t slot = 0; slot < p.n_slots; ++slot) {
    int64_t phys = -1, pass = -1, off = -1;
    vllm::Inkling2LoopSlotLayout(p, slot, &phys, &pass, &off);
    CHECK(phys >= 0);
    CHECK(phys < p.layers);
    CHECK(pass >= 0);
    CHECK(pass < p.passes);
    CHECK(off >= 0);
    CHECK(off < p.layers * p.passes);
    packed[static_cast<size_t>(slot)] = off;
  }
  std::sort(packed.begin(), packed.end());
  for (size_t i = 1; i < packed.size(); ++i)
    CHECK(packed[i - 1] < packed[i]);  // every slot owns a distinct block
}

TEST_CASE("inkling2_loop rms_norm matches the torch reference") {
  // test_core_ops.py::test_rms_norm_rounds_once_to_bf16, widths 4608 and 128;
  // tolerance atol=0, rtol=1e-2. The 4608 row is the model's full width.
  for (int64_t width : {128, 4608}) {
    const float eps = 1e-6F;
    std::vector<float> x = Rnd(37 * width, 1);
    std::vector<float> w = Rnd(width, 2);
    std::vector<float> got(static_cast<size_t>(37 * width));
    vllm::Inkling2RmsNorm(got.data(), x.data(), w.data(), 37, width, eps);
    for (int64_t r = 0; r < 37; ++r) {
      double sum = 0.0;
      for (int64_t c = 0; c < width; ++c)
        sum += static_cast<double>(x[static_cast<size_t>(r * width + c)]) *
               x[static_cast<size_t>(r * width + c)];
      const float rms = std::sqrt(static_cast<float>(sum / width) + eps);
      for (int64_t c = 0; c < width; ++c) {
        const float want =
            (x[static_cast<size_t>(r * width + c)] / rms) * w[static_cast<size_t>(c)];
        CHECK(Close(got[static_cast<size_t>(r * width + c)], want, 1e-5F, 1e-2F));
      }
    }
  }
}

TEST_CASE("inkling2_loop attn_res matches softmax mix then norm") {
  // test_core_ops.py::test_attn_res_matches_softmax_mix_then_norm with
  // (num_stack, num_q, addend, normalize) cases; upstream tolerances
  // atol=1e-5, rtol=1e-2 (norm) / 1e-4 (no norm).
  constexpr int64_t dim = 2304;
  const std::array<std::tuple<int64_t, int64_t, bool, bool>, 3> cases{{
      {1, 1, false, true}, {5, 3, true, true}, {2, 4, false, false}}};
  for (const auto& cfg : cases) {
    const int64_t ns = std::get<0>(cfg), nq = std::get<1>(cfg);
    const bool addend = std::get<2>(cfg), normalize = std::get<3>(cfg);
    const int64_t tokens = 1;
    std::vector<std::vector<float>> src;
    for (int64_t s = 0; s < ns; ++s) src.push_back(Rnd(tokens * dim, 100 + s));
    std::vector<float> last = Rnd(tokens * dim, 200);
    std::vector<float> add = addend ? Rnd(tokens * dim, 300) : std::vector<float>();
    // Upstream's pseudo-queries are already scaled by dim**-0.5. This host
    // op applies the softmax scale itself (llama.cpp mix(): 1/sqrt(D)), so
    // undo the test query's upstream scaling before calling it.
    std::vector<float> queries = Rnd(nq * dim, 400);  // upstream: already dim^-0.5
    std::vector<float> op_queries = queries;         // undo that scaling for the op
    for (float& f : op_queries) f *= std::sqrt(static_cast<float>(dim));

    // The host op takes the already-added `last`: the upstream kernel receives
    // the addend separately, but folding it here keeps this op's surface the
    // same as llama.cpp's mix(stack, cur, query).
    std::vector<float> last_use = last;
    if (addend)
      for (int64_t d = 0; d < dim; ++d)
        last_use[static_cast<size_t>(d)] += add[static_cast<size_t>(d)];
    std::vector<const float*> sources;
    for (const auto& v : src) sources.push_back(v.data());
    // The host op returns the fp32 mix; the caller applies the next sublayer's
    // RMSNorm (upstream attn_res does it inside when a norm weight is passed).
    std::vector<float> got(static_cast<size_t>(nq * tokens * dim));
    vllm::Inkling2AttnRes(got.data(), sources, last_use.data(), op_queries.data(), nq,
                          tokens, dim);
    std::vector<float> norm_w = Rnd(nq * dim, 500);
    if (normalize) {
      // Per-query norm rows (upstream NormW + q*D), not one shared row.
      for (int64_t q = 0; q < nq; ++q) {
        double sq = 0.0;
        for (int64_t d = 0; d < dim; ++d)
          sq += static_cast<double>(got[static_cast<size_t>(q + d * nq)]) *
                got[static_cast<size_t>(q + d * nq)];
        const float rms = std::sqrt(static_cast<float>(sq / dim) + 1e-6F);
        for (int64_t d = 0; d < dim; ++d)
          got[static_cast<size_t>(q + d * nq)] =
              (got[static_cast<size_t>(q + d * nq)] / rms) *
              norm_w[static_cast<size_t>(q * dim + d)];
      }
    }

    // The torch reference: values = [stack, last + addend], each RMS-normalized
    // with eps 1e-6; logits = einsum(values, queries) * inv_rms; softmax.
    std::vector<std::vector<float>> values(ns + 1, std::vector<float>(tokens * dim));
    for (int64_t s = 0; s < ns; ++s) values[static_cast<size_t>(s)] = src[static_cast<size_t>(s)];
    for (int64_t d = 0; d < dim; ++d)
      values[static_cast<size_t>(ns)][static_cast<size_t>(d)] =
          last[static_cast<size_t>(d)] + (addend ? add[static_cast<size_t>(d)] : 0.0F);
    std::vector<double> inv(ns + 1);
    for (int64_t s = 0; s <= ns; ++s) {
      double sum = 0.0;
      for (int64_t d = 0; d < dim; ++d)
        sum += static_cast<double>(values[static_cast<size_t>(s)][static_cast<size_t>(d)]) *
               values[static_cast<size_t>(s)][static_cast<size_t>(d)];
      inv[static_cast<size_t>(s)] = 1.0 / std::sqrt(sum / dim + 1e-6);
    }
    std::vector<float> probs(static_cast<size_t>((ns + 1) * nq));
    for (int64_t q = 0; q < nq; ++q) {
      double maxv = -1e30;
      for (int64_t s = 0; s <= ns; ++s) {
        double dot = 0.0;
        for (int64_t d = 0; d < dim; ++d)
          dot += static_cast<double>(queries[static_cast<size_t>(q * dim + d)]) *
                 values[static_cast<size_t>(s)][static_cast<size_t>(d)];
        probs[static_cast<size_t>(q * (ns + 1) + s)] =
            static_cast<float>(dot * inv[static_cast<size_t>(s)]);
        maxv = std::max(maxv,
                        static_cast<double>(probs[static_cast<size_t>(q * (ns + 1) + s)]));
      }
      double z = 0.0;
      for (int64_t s = 0; s <= ns; ++s)
        z += std::exp(probs[static_cast<size_t>(q * (ns + 1) + s)] - maxv);
      for (int64_t s = 0; s <= ns; ++s)
        probs[static_cast<size_t>(q * (ns + 1) + s)] =
            static_cast<float>(std::exp(probs[static_cast<size_t>(q * (ns + 1) + s)] - maxv) / z);
    }
    const float atol = normalize ? 1e-5F : 1e-5F;
    const float rtol = normalize ? 1e-2F : 1e-4F;
    for (int64_t q = 0; q < nq; ++q) {
      for (int64_t d = 0; d < dim; ++d) {
        double acc = 0.0;
        for (int64_t s = 0; s <= ns; ++s)
          acc += probs[static_cast<size_t>(q * (ns + 1) + s)] *
                 values[static_cast<size_t>(s)][static_cast<size_t>(d)] *
                 inv[static_cast<size_t>(s)];
        float want = static_cast<float>(acc);
        if (normalize) {
          double sq = 0.0;
          for (int64_t e = 0; e < dim; ++e) {
            double a = 0.0;
            for (int64_t s = 0; s <= ns; ++s)
              a += probs[static_cast<size_t>(q * (ns + 1) + s)] *
                   values[static_cast<size_t>(s)][static_cast<size_t>(e)] *
                   inv[static_cast<size_t>(s)];
            sq += a * a;
          }
          const float rms = std::sqrt(static_cast<float>(sq / dim) + 1e-6F);
          want = (want / rms) * norm_w[static_cast<size_t>(q * dim + d)];
        }
        CHECK(Close(got[static_cast<size_t>(q + d * nq)], want, atol, rtol));
      }
    }
  }
}

TEST_CASE("inkling2_loop clip scales each row to its L2 threshold") {
  constexpr int64_t rows = 4, dim = 128;
  const float threshold = 22.627416610717773F;  // inkling2_loop.attention.qk_clip
  std::vector<float> x = Rnd(rows * dim, 7);
  std::vector<float> scale = Rnd(rows * dim, 8);
  std::vector<float> got(static_cast<size_t>(rows * dim));
  vllm::Inkling2Clip(got.data(), x.data(), scale.data(), rows, dim, threshold);
  for (int64_t r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (int64_t d = 0; d < dim; ++d) {
      const float v = x[static_cast<size_t>(r * dim + d)] * scale[static_cast<size_t>(r * dim + d)];
      ss += static_cast<double>(v) * v;
    }
    const float norm = std::sqrt(static_cast<float>(ss));
    const float factor = threshold / std::max(norm, threshold);
    for (int64_t d = 0; d < dim; ++d) {
      const float want =
          x[static_cast<size_t>(r * dim + d)] * scale[static_cast<size_t>(r * dim + d)] * factor;
      CHECK(Close(got[static_cast<size_t>(r * dim + d)], want, 1e-6F, 1e-6F));
    }
  }
}

TEST_CASE("inkling2_loop clip bit-matches the ggml two-step scale") {
  // ggml executes clip as ggml_scale(ggml_l2_norm(cur, t), t): the l2_norm op
  // multiplies by the reciprocal 1/fmaxf(sqrtf(sum), t) (ggml-cpu ops.cpp
  // l2_norm scale) and the scale op multiplies by t as a second rounded step.
  // The previous fused factor t/max(norm,t) rounds differently; this dim-1
  // case separates the two and pins the executed ggml arithmetic.
  constexpr float x = -31.533966064453125F, threshold = 20.481225967407227F;
  const float want = -20.481224060058594F;
  std::vector<float> row(1, x);
  std::vector<float> got(1);
  vllm::Inkling2Clip(got.data(), row.data(), nullptr, 1, 1, threshold);
  CHECK(got[0] == want);
}



namespace {
constexpr float kClipX[] = {
  -4.25592566F,
  1.04224396F,
  -0.794154704F,
  -1.02438223F,
  3.85419369F,
  -5.26710796F,
  -6.12886429F,
  -0.282371372F,
  0.524775267F,
  -1.59502172F,
  2.78623056F,
  -0.729019403F,
  -1.01258469F,
  0.462299526F,
  0.463430643F,
  -2.0351336F,
  1.15236545F,
  0.875741184F,
  1.73174715F,
  -0.597874641F,
  0.0848655254F,
  -4.15990305F,
  -0.776543856F,
  -8.04012299F,
  -5.58429098F,
  1.93698692F,
  6.23465824F,
  -5.12610579F,
  -4.56296682F,
  2.06907034F,
  -3.19971299F,
  -0.239571989F,
  4.73194361F,
  -1.81634188F,
  1.20127273F,
  -1.6196934F,
  4.30336428F,
  -1.23691297F,
  0.356308818F,
  3.40547633F,
  -0.573836863F,
  1.40079761F,
  0.183971524F,
  -1.03000247F,
  1.24000359F,
  -1.09947371F,
  1.240134F,
  2.79767895F,
  -1.93457472F,
  -0.455700934F,
  4.03876066F,
  -1.77877617F,
  2.84876919F,
  -6.89711189F,
  0.210572779F,
  -0.172117218F,
  0.325751454F,
  -0.570436716F,
  -1.87348783F,
  1.21819222F,
  -2.82511401F,
  -0.934812367F,
  -2.00347996F,
  -2.17624545F,
  -3.21563244F,
  -2.21049929F,
  0.993988752F,
  -2.74398208F,
  0.820393085F,
  -0.834057391F,
  2.07254481F,
  -1.22555518F,
  -2.98832679F,
  1.29560685F,
  2.15323091F,
  1.74046576F,
  -3.45571685F,
  -2.85105515F,
  6.34522963F,
  -0.0344010219F,
  -0.954223216F,
  0.388021737F,
  1.28690076F,
  2.07382584F,
  -0.5472278F,
  -1.7415036F,
  0.945871532F,
  -6.51483536F,
  3.9345367F,
  0.466344118F,
  0.997083843F,
  3.17336106F,
  2.4086864F,
  -3.20818925F,
  0.815382123F,
  -1.18991303F,
  1.20969868F,
  1.39125752F,
  0.486443818F,
  -0.959558666F,
  -0.994760633F,
  4.92804575F,
  2.37636232F,
  6.05964327F,
  -0.976767898F,
  -1.67342019F,
  5.35498667F,
  1.95759153F,
  -2.58901429F,
  1.05003965F,
  -3.19918036F,
  1.43978751F,
  2.13507557F,
  -0.864968777F,
  0.0726624429F,
  2.02321553F,
  -0.911910772F,
  1.36225259F,
  0.596967161F,
  -0.927389205F,
  4.81216383F,
  -3.02064586F,
  1.75392973F,
  -1.57641101F,
  -1.90304875F,
  2.33695865F,
  -3.38657022F,
  5.57735729F,
};
constexpr float kClipWant[] = {
  -3.1079402F,
  0.761111021F,
  -0.579940915F,
  -0.748067379F,
  2.8145709F,
  -3.84636831F,
  -4.47567606F,
  -0.206205055F,
  0.383223385F,
  -1.1647836F,
  2.03467798F,
  -0.532375097F,
  -0.739452004F,
  0.337599725F,
  0.338425756F,
  -1.48618066F,
  0.841528594F,
  0.639520407F,
  1.26462901F,
  -0.436605096F,
  0.0619740635F,
  -3.03781867F,
  -0.567080379F,
  -5.87139559F,
  -4.0779953F,
  1.41450775F,
  4.55293369F,
  -3.74339962F,
  -3.33216071F,
  1.51096332F,
  -2.33662844F,
  -0.174950302F,
  3.45555806F,
  -1.32640529F,
  0.877243757F,
  -1.18280041F,
  3.14258289F,
  -0.903270423F,
  0.260198742F,
  2.4868896F,
  -0.4190512F,
  1.0229491F,
  0.134347394F,
  -0.752171636F,
  0.905527413F,
  -0.802903771F,
  0.905622661F,
  2.04303837F,
  -1.41274619F,
  -0.332781047F,
  2.94935322F,
  -1.29897249F,
  2.08034778F,
  -5.03669786F,
  0.153773278F,
  -0.125690639F,
  0.237883866F,
  -0.41656819F,
  -1.36813688F,
  0.889599442F,
  -2.06307316F,
  -0.682657838F,
  -1.46306515F,
  -1.58922923F,
  -2.34825397F,
  -1.61424351F,
  0.725872159F,
  -2.00382543F,
  0.599101782F,
  -0.609080315F,
  1.51350057F,
  -0.894976258F,
  -2.18226123F,
  0.946132362F,
  1.5724225F,
  1.27099586F,
  -2.52357841F,
  -2.08201694F,
  4.63367939F,
  -0.0251217559F,
  -0.696832895F,
  0.283357501F,
  0.939774573F,
  1.51443601F,
  -0.399619639F,
  -1.27175379F,
  0.690733969F,
  -4.75753641F,
  2.87324238F,
  0.340553343F,
  0.728132308F,
  2.31738472F,
  1.75897193F,
  -2.34281826F,
  0.595442474F,
  -0.868948162F,
  0.883396804F,
  1.01598239F,
  0.355231375F,
  -0.700729132F,
  -0.72643584F,
  3.59876418F,
  1.73536694F,
  4.42512655F,
  -0.713296354F,
  -1.22203505F,
  3.91054273F,
  1.42955446F,
  -1.8906585F,
  0.76680398F,
  -2.33623958F,
  1.051422F,
  1.55916429F,
  -0.631653726F,
  0.0530626141F,
  1.47747731F,
  -0.665933669F,
  0.994801164F,
  0.435942382F,
  -0.677236974F,
  3.51414013F,
  -2.20586276F,
  1.280828F,
  -1.1511929F,
  -1.38972402F,
  1.70659196F,
  -2.47308326F,
  4.07293129F,
};

constexpr float kRmsX[] = {
  -2.9094167F,
  -2.1070542F,
  -7.3883653F,
  -1.0197744F,
  -4.3354077F,
  -2.5095108F,
  -10.291173F,
  0.32377616F,
  2.822469F,
  0.9912501F,
  1.4185581F,
  1.8332179F,
  0.83039665F,
  0.69659334F,
  -0.8444938F,
  1.9549098F,
  0.294811F,
  0.9501796F,
  1.2726377F,
  -0.4080214F,
  -0.58599395F,
  -5.1108966F,
  0.72382927F,
  0.56646323F,
  -0.5381284F,
  -1.5249753F,
  -1.3131804F,
  0.43431315F,
  2.4484828F,
  -3.1389558F,
  0.15220276F,
  -3.351133F,
  -0.33659798F,
  0.430387F,
  0.109213926F,
  1.202493F,
  -1.9421786F,
  0.73508966F,
  0.6574442F,
  -1.3729454F,
  -1.4698617F,
  1.6954829F,
  1.8944317F,
  -2.534178F,
  -1.1464655F,
  -0.9881693F,
  -1.6955479F,
  4.280548F,
  -0.21308324F,
  2.6960511F,
  -0.8912003F,
  -3.6888766F,
  -0.4043876F,
  4.5317926F,
  -2.8973439F,
  -1.3587058F,
  1.0009191F,
  -0.9529519F,
  -0.019264687F,
  -0.51583445F,
  1.0409201F,
  -0.46618232F,
  -1.3574557F,
  -1.9574077F,
  2.5268254F,
  0.027677462F,
  1.0629923F,
  1.9253393F,
  -3.2860558F,
  1.4206368F,
  -0.5680011F,
  0.7207282F,
  0.14449263F,
  0.21361049F,
  1.0258341F,
  0.805229F,
  2.4386592F,
  -1.7731824F,
  0.10256211F,
  -2.4353995F,
  2.457234F,
  0.5214834F,
  2.1872945F,
  0.36771157F,
  -4.3432455F,
  0.7604753F,
  0.68998545F,
  1.7222826F,
  -1.7132858F,
  -1.1644309F,
  -1.3210245F,
  2.6262922F,
  2.8491256F,
  -2.011487F,
  2.1677022F,
  0.21246248F,
  1.1390562F,
  -1.0897164F,
  3.743654F,
  0.4046812F,
  0.95858103F,
  -0.49060807F,
  0.123878144F,
  0.5291058F,
  -1.6398337F,
  -0.848652F,
  5.444186F,
  -0.8257556F,
  2.0606906F,
  -0.43503666F,
  -1.7686762F,
  -1.6479752F,
  -0.5924487F,
  0.3476669F,
  1.5717778F,
  -1.8584214F,
  0.107213125F,
  -2.0351717F,
  0.39262667F,
  0.29767632F,
  -1.118478F,
  -24.51151F,
  -0.81427747F,
  1.9894367F,
  -2.8901129F,
  -0.8901947F,
  -0.76980317F,
  1.5468768F,
};
constexpr float kRmsWant[] = {
  -0.95520395F,
  -0.6917767F,
  -2.4257083F,
  -0.33480683F,
  -1.4233776F,
  -0.82390904F,
  -3.3787425F,
  0.10630044F,
  0.9266578F,
  0.32544187F,
  0.46573335F,
  0.6018722F,
  0.27263135F,
  0.22870177F,
  -0.27725965F,
  0.64182544F,
  0.09679076F,
  0.31195784F,
  0.41782555F,
  -0.13395938F,
  -0.19239037F,
  -1.677982F,
  0.23764372F,
  0.18597814F,
  -0.17667541F,
  -0.5006717F,
  -0.4311363F,
  0.14259134F,
  0.80387264F,
  -1.030565F,
  0.04997039F,
  -1.1002259F,
  -0.11051003F,
  0.14130233F,
  0.035856526F,
  0.39479598F,
  -0.6376456F,
  0.24134067F,
  0.21584852F,
  -0.45075804F,
  -0.4825771F,
  0.5566518F,
  0.6219696F,
  -0.83200765F,
  -0.37640136F,
  -0.3244304F,
  -0.55667317F,
  1.4053664F,
  -0.06995834F,
  0.88515294F,
  -0.29259408F,
  -1.211112F,
  -0.13276635F,
  1.4878536F,
  -0.9512403F,
  -0.44608295F,
  0.32861635F,
  -0.31286803F,
  -0.006324878F,
  -0.16935599F,
  0.34174928F,
  -0.15305446F,
  -0.44567254F,
  -0.64264554F,
  0.82959366F,
  0.009086914F,
  0.3489959F,
  0.63211703F,
  -1.0788602F,
  0.4664158F,
  -0.18648306F,
  0.2366256F,
  0.04743904F,
  0.07013144F,
  0.3367963F,
  0.26436844F,
  0.80064744F,
  -0.58216166F,
  0.03367264F,
  -0.79957724F,
  0.80674577F,
  0.17121062F,
  0.7181207F,
  0.12072508F,
  -1.4259509F,
  0.24967514F,
  0.2265323F,
  0.56545055F,
  -0.5624967F,
  -0.38229966F,
  -0.43371165F,
  0.8622501F,
  0.93540955F,
  -0.66040057F,
  0.7116883F,
  0.06975453F,
  0.37396878F,
  -0.35776982F,
  1.2290963F,
  0.13286275F,
  0.31471616F,
  -0.16107379F,
  0.040671002F,
  0.17371315F,
  -0.53838134F,
  -0.27862483F,
  1.7874058F,
  -0.2711076F,
  0.6765548F,
  -0.14282888F,
  -0.5806822F,
  -0.5410543F,
  -0.19450957F,
  0.11414412F,
  0.5160376F,
  -0.6101469F,
  0.035199635F,
  -0.6681766F,
  0.12890507F,
  0.097731486F,
  -0.36721265F,
  -8.047487F,
  -0.26733917F,
  0.6531611F,
  -0.94886625F,
  -0.29226393F,
  -0.2527376F,
  0.5078622F,
};

// The ggml-executed norm sums: sequential double accumulation of the
// FLOAT-ROUNDED squares (ggml-cpu ops.cpp l2_norm:4675 / rms_norm:4255),
// then a reciprocal scale multiply.
double GgmlF32SquareSum(const float* x, int64_t n) {
  double sum = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const float sq = x[i] * x[i];
    sum += static_cast<double>(sq);
  }
  return sum;
}
}  // namespace

TEST_CASE("inkling2_loop clip sum squares in f32 like ggml l2_norm") {
  // Red-first fixture: a real pre-attention V row (post-conv, head 3 of the
  // il0 chunk-1 capture, oracle llama.cpp abca69200) whose L2 norm lands on a
  // rounding boundary. ggml's f32-square sum reproduces the oracle row
  // bitwise (0/128); the previous double-square sum (mutant) flipped 118/128
  // output elements by one ULP.
  constexpr int64_t kDim = 128;
  constexpr float kThreshold = 22.627416610717773F;
  std::vector<float> got(kDim);
  vllm::Inkling2Clip(got.data(), kClipX, nullptr, 1, kDim, kThreshold);
  const double sum = GgmlF32SquareSum(kClipX, kDim);
  const float inv = 1.0F / std::fmax(std::sqrt(static_cast<float>(sum)),
                                     kThreshold);
  for (int64_t d = 0; d < kDim; ++d) {
    const float want = (kClipX[d] * inv) * kThreshold;
    CHECK(got[static_cast<size_t>(d)] == kClipWant[d]);
    CHECK(kClipWant[d] == want);
  }
}

TEST_CASE("inkling2_loop rms_norm sum squares in f32 like ggml rms_norm") {
  // Same fixture class as the clip case: the double-square mutant (the
  // pre-fix binary, bitwise-reproduced) flips 118/128 elements of this
  // oracle head row; the f32-square sum is bitwise against the oracle.
  constexpr int64_t kDim = 128;
  constexpr float kEps = 1e-6F;
  const std::vector<float> ones(static_cast<size_t>(kDim), 1.0F);
  std::vector<float> got(static_cast<size_t>(kDim));
  vllm::Inkling2RmsNorm(got.data(), kRmsX, ones.data(), 1, kDim, kEps);
  const double sum = GgmlF32SquareSum(kRmsX, kDim);
  const float rms = std::sqrt(static_cast<float>(sum / kDim) + kEps);
  const float scale = 1.0F / rms;
  for (int64_t d = 0; d < kDim; ++d) {
    const float want = kRmsX[d] * scale;
    CHECK(got[static_cast<size_t>(d)] == kRmsWant[d]);
    CHECK(kRmsWant[d] == want);
  }
}

TEST_CASE("inkling2_loop clip sum squares in f32 like ggml l2_norm") {
  // Red-first fixture: a real pre-attention V row (post-conv, head 3 of the
  // il0 chunk-1 capture, oracle llama.cpp abca69200) whose L2 norm lands on a
  // rounding boundary. ggml's f32-square sum reproduces the oracle row
  // bitwise (0/128); the previous double-square sum (mutant) flipped 118/128
  // output elements by one ULP.
  constexpr int64_t kDim = 128;
  constexpr float kThreshold = 22.627416610717773F;
  std::vector<float> got(kDim);
  vllm::Inkling2Clip(got.data(), kClipX, nullptr, 1, kDim, kThreshold);
  const double sum = GgmlF32SquareSum(kClipX, kDim);
  const float inv = 1.0F / std::fmax(std::sqrt(static_cast<float>(sum)),
                                     kThreshold);
  for (int64_t d = 0; d < kDim; ++d) {
    const float want = (kClipX[d] * inv) * kThreshold;
    CHECK(got[static_cast<size_t>(d)] == kClipWant[d]);
    CHECK(kClipWant[d] == want);
  }
}

TEST_CASE("inkling2_loop rms_norm sum squares in f32 like ggml rms_norm") {
  // Same fixture class as the clip case: the double-square mutant (the
  // pre-fix binary, bitwise-reproduced) flips 118/128 elements of this
  // oracle head row; the f32-square sum is bitwise against the oracle.
  constexpr int64_t kDim = 128;
  constexpr float kEps = 1e-6F;
  const std::vector<float> ones(static_cast<size_t>(kDim), 1.0F);
  std::vector<float> got(static_cast<size_t>(kDim));
  vllm::Inkling2RmsNorm(got.data(), kRmsX, ones.data(), 1, kDim, kEps);
  const double sum = GgmlF32SquareSum(kRmsX, kDim);
  const float rms = std::sqrt(static_cast<float>(sum / kDim) + kEps);
  const float scale = 1.0F / rms;
  for (int64_t d = 0; d < kDim; ++d) {
    const float want = kRmsX[d] * scale;
    CHECK(got[static_cast<size_t>(d)] == kRmsWant[d]);
    CHECK(kRmsWant[d] == want);
  }
}

TEST_CASE("inkling2_loop short conv matches the dense causal reference") {
  // test_core_ops.py::_dense_conv with width=4, dynamic=false; the residual
  // and the 1/sqrt(width+1) scale are part of the op, tolerance rtol=1e-2.
  constexpr int64_t channels = 8, nconv = 4, tokens = 9;
  std::vector<float> cur = Rnd(tokens * channels, 11);
  std::vector<float> weight = Rnd(channels * nconv, 12);
  std::vector<float> hist(static_cast<size_t>((nconv - 1) * channels), 0.0F);
  std::vector<float> got(static_cast<size_t>(tokens * channels));
  for (int64_t t = 0; t < tokens; ++t)
    vllm::Inkling2ConvStep(hist.data(), got.data() + t * channels,
                           cur.data() + t * channels, weight.data(), nullptr,
                           channels, 1, nconv, channels);
  const float scale = 1.0F / std::sqrt(static_cast<float>(nconv + 1));
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t c = 0; c < channels; ++c) {
      double acc = 0.0;
      for (int64_t lag = 0; lag < nconv; ++lag) {
        const int64_t pos = t - (nconv - 1 - lag);
        if (pos < 0) continue;
        acc += static_cast<double>(cur[static_cast<size_t>(pos * channels + c)]) *
               weight[static_cast<size_t>(c * nconv + lag)];
      }
      const float want =
          (cur[static_cast<size_t>(t * channels + c)] + static_cast<float>(acc)) * scale;
      CHECK(Close(got[static_cast<size_t>(t * channels + c)], want, 1e-5F, 1e-5F));
    }
  }
}

TEST_CASE("inkling2_loop short conv accumulates in staged f32 like ggml") {
  // ggml_compute_forward_ssm_conv_f32 accumulates the static taps in FLOAT,
  // sequentially (ops.cpp:10170-10176: "not using ggml_vec_dot_f32, because
  // its sum is in double precision" — the opposite choice). The previous
  // fused f64 sum rounds differently; this tap set separates the two and
  // pins the executed ggml arithmetic.
  constexpr int64_t channels = 1, nconv = 4;
  const std::vector<float> cur = {0.594294011592865F, -0.7224651575088501F,
                                  0.23490503430366516F, -0.7466015219688416F};
  const std::vector<float> weight = {-0.44103527069091797F, 0.8326907157897949F,
                                     0.5314509272575378F, -0.6807915568351746F};
  std::vector<float> hist(static_cast<size_t>((nconv - 1) * channels), 0.0F);
  std::vector<float> got(static_cast<size_t>(channels));
  for (int64_t t = 0; t < 4; ++t)
    vllm::Inkling2ConvStep(hist.data(), got.data(), cur.data() + t, weight.data(),
                           nullptr, channels, 1, nconv, channels);
  // Only the last token sees the full window; its static sum (before the
  // residual add and the 1/sqrt(5) scale) is the staged f32 accumulation.
  const float scale = 1.0F / std::sqrt(static_cast<float>(nconv + 1));
  const float want = (-0.2305741310119629F + cur[3]) * scale;
  CHECK(got[0] == want);
}


TEST_CASE("inkling2_loop controller matches the ggml control form") {
  // Oracle (llama.cpp abca69200) inkling2.cpp:330-343: gate = concat(cur,
  // message) along dim 1 -> (dim, 2, tokens); ggml_rms_norm(eps 1e-6)
  // normalizes over ne00 = dim, so EACH HALF carries its own rms
  // (ggml-cpu/ops.cpp:4269-4289); only then is the gate reshaped to
  // (2*dim, tokens). The retired joint 2*dim normalization is a different op
  // and was the wave-13 red (0.456 at cycle1 ip6 attn_in, bitwise inputs).
  constexpr int64_t dim = 128, rank = 64;
  std::vector<float> c = Rnd(dim, 21), m = Rnd(dim, 22);
  auto down = Tensor({rank, 2 * dim}, Rnd(rank * 2 * dim, 23));
  auto gain = Tensor({dim, rank}, Rnd(dim * rank, 24));
  auto forget = Tensor({dim, rank}, Rnd(dim * rank, 25));
  std::vector<float> got(static_cast<size_t>(dim));
  vllm::Inkling2Control(got.data(), c.data(), m.data(), down, gain, forget, 1,
                        dim, rank);
  // ggml-form reference: per-half rms (double sum of f32-rounded squares,
  // mean = float(sum/dim), scale = 1/sqrtf(mean + eps), y = x*scale).
  std::vector<float> pair(static_cast<size_t>(2 * dim));
  auto norm_half = [dim](const float* x, float* y) {
    double s = 0.0;
    for (int64_t i = 0; i < dim; ++i) {
      const float sq = x[i] * x[i];
      s += static_cast<double>(sq);
    }
    const float mean = static_cast<float>(s / dim);
    const float scale = 1.0F / std::sqrt(mean + 1e-6F);
    for (int64_t i = 0; i < dim; ++i) y[i] = x[i] * scale;
  };
  norm_half(c.data(), pair.data());
  norm_half(m.data(), pair.data() + dim);
  auto dot = [](const float* a, const float* b, int64_t n) {
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
  };
  for (int64_t d = 0; d < dim; ++d) {
    float g = 0.0F, f = 0.0F;
    for (int64_t r = 0; r < rank; ++r) {
      const float h = dot(down.Ptr() + r * 2 * dim, pair.data(), 2 * dim);
      g += h * gain.Ptr()[static_cast<size_t>(d * rank + r)];
      f += h * forget.Ptr()[static_cast<size_t>(d * rank + r)];
    }
    const float want = (c[static_cast<size_t>(d)] - std::tanh(f) * c[static_cast<size_t>(d)]) +
                       std::tanh(g) * m[static_cast<size_t>(d)];
    CHECK(Close(got[static_cast<size_t>(d)], want, 1e-5F, 1e-5F));
  }
}

TEST_CASE("inkling2_loop controller normalizes cur and message halves separately") {
  // Discriminating bitwise pin: a case where the joint 2*dim rms and the
  // per-half rms differ, asserting the exact per-half values. The joint form
  // fails this by construction (verified: the pre-fix binary was red here).
  constexpr int64_t dim = 4, rank = 2;
  const std::vector<float> c = {1.0F, 2.0F, 3.0F, 4.0F};
  const std::vector<float> m = {100.0F, 0.5F, -3.0F, 7.0F};
  auto down = Tensor({rank, 2 * dim},
                     std::vector<float>{0.1F, -0.2F, 0.3F, 0.4F, -0.5F, 0.6F,
                                        -0.7F, 0.8F, 0.9F, -1.0F, 1.1F, -1.2F,
                                        1.3F, -1.4F, 1.5F, -1.6F});
  auto gain = Tensor({dim, rank},
                     std::vector<float>{0.25F, -0.75F, 0.5F, -0.25F, 0.125F,
                                        -0.375F, 0.625F, -0.875F});
  auto forget = Tensor({dim, rank},
                       std::vector<float>{-0.5F, 0.5F, -0.25F, 0.75F, 0.375F,
                                          -0.625F, 0.875F, -0.125F});
  std::vector<float> got(static_cast<size_t>(dim));
  vllm::Inkling2Control(got.data(), c.data(), m.data(), down, gain, forget, 1,
                        dim, rank);
  std::vector<float> pair(static_cast<size_t>(2 * dim));
  auto norm_half = [dim](const float* x, float* y) {
    double s = 0.0;
    for (int64_t i = 0; i < dim; ++i) {
      const float sq = x[i] * x[i];
      s += static_cast<double>(sq);
    }
    const float mean = static_cast<float>(s / dim);
    const float scale = 1.0F / std::sqrt(mean + 1e-6F);
    for (int64_t i = 0; i < dim; ++i) y[i] = x[i] * scale;
  };
  norm_half(c.data(), pair.data());
  norm_half(m.data(), pair.data() + dim);
  auto dot = [](const float* a, const float* b, int64_t n) {
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(s);
  };
  std::vector<float> g(static_cast<size_t>(dim)), f(static_cast<size_t>(dim));
  for (int64_t d = 0; d < dim; ++d) {
    const float h0 = dot(down.Ptr(), pair.data(), 2 * dim);
    const float h1 = dot(down.Ptr() + 2 * dim, pair.data(), 2 * dim);
    g[static_cast<size_t>(d)] = h0 * gain.Ptr()[static_cast<size_t>(d * rank)] +
           h1 * gain.Ptr()[static_cast<size_t>(d * rank + 1)];
    f[static_cast<size_t>(d)] = h0 * forget.Ptr()[static_cast<size_t>(d * rank)] +
           h1 * forget.Ptr()[static_cast<size_t>(d * rank + 1)];
  }
  for (int64_t d = 0; d < dim; ++d) {
    const float want =
        (c[static_cast<size_t>(d)] - std::tanh(f[static_cast<size_t>(d)]) * c[static_cast<size_t>(d)]) +
        std::tanh(g[static_cast<size_t>(d)]) * m[static_cast<size_t>(d)];
    // The dot tier inside Inkling2MatVec (ggml NEON vec_dot_f32) rounds
    // differently from this scalar double-accumulating reference, so this
    // pin is near-exact rather than bitwise; the joint-rms mutant fails it
    // by orders of magnitude (red: 0.530556 vs -1.00826).
    CHECK(Close(got[static_cast<size_t>(d)], want, 1e-5F, 1e-5F));
  }
  // The joint 2*dim normalization must NOT reproduce this: show the two
  // forms actually differ on these inputs.
  std::vector<float> joint;
  joint.insert(joint.end(), c.begin(), c.end());
  joint.insert(joint.end(), m.begin(), m.end());
  double ss = 0.0;
  for (float v : joint) {
    const float sq = v * v;
    ss += static_cast<double>(sq);
  }
  const float joint_scale =
      1.0F / std::sqrt(static_cast<float>(ss / (2 * dim)) + 1e-6F);
  double cs = 0.0;
  for (int64_t i = 0; i < dim; ++i) {
    const float sq = c[static_cast<size_t>(i)] * c[static_cast<size_t>(i)];
    cs += static_cast<double>(sq);
  }
  const float half_scale =
      1.0F / std::sqrt(static_cast<float>(cs / dim) + 1e-6F);
  REQUIRE(joint_scale != half_scale);
}

TEST_CASE("inkling2_loop f32 MatVec dot bit-matches ggml_vec_dot_f32") {
  // The oracle executes the control projections (F32 ctrl_down/gain/forget,
  // exact f32 sizes in the GGUF) through ggml mul_mat's F32 traits, whose
  // m=1 path is the NEON ggml_vec_dot_f32 (ggml-cpu.c:219-224). The retired
  // scalar double-accumulating Dot diverges from it by ULP dust on real
  // draws, and that dust is what tipped the raw[0] j=5 near-tie.
  constexpr int64_t cols = 4608, rows = 8;
  std::vector<float> x = Rnd(cols, 41);
  auto w = Tensor({rows, cols}, Rnd(rows * cols, 42));
  std::vector<float> got(static_cast<size_t>(rows));
  vllm::Inkling2MatVec(got.data(), w, x.data());
  int discriminating = 0;
  for (int64_t r = 0; r < rows; ++r) {
    const float* wr = w.Ptr() + r * cols;
    const float want = vllm::Inkling2DotF32Vec(wr, x.data(), cols);
    CHECK(got[static_cast<size_t>(r)] == want);
    double s = 0.0;
    for (int64_t i = 0; i < cols; ++i)
      s += static_cast<double>(wr[i]) * x[static_cast<size_t>(i)];
    if (static_cast<float>(s) != want) ++discriminating;
  }
  // The pin must be able to catch the retired scalar arm.
  CHECK(discriminating > 0);
}

TEST_CASE("inkling2_loop ggml quantized-input kernels match the pinned reference") {
  // Golden vectors were produced by the ggml functions compiled from the
  // pinned oracle tap build (ggml-cpu.c:276 quantize_row_q8_0 and
  // ggml-cpu/quants.c:499 / :335 generic dots), same inputs, byte compare.
  const float x[] = {-0.52515161, 1.32124376, 1.24202394, -0.640471816, 0.845407784, 0.47176677, 0.0884302855, -0.494286686, 0.669960022, 0.0861307383, 0.280761123, -1.10422814, -0.020760119, -0.938882828, -1.43942559, 1.38840246, 0.395996511, 0.409201741, 0.882891834, 0.368268549, -0.500737906, -0.613457084, -0.0871474743, -1.19240594, 0.940011978, 0.550432563, -1.43777454, 1.04308999, -0.851974428, 1.26822102, 0.22693187, -0.895679772, 1.4252913, 0.737110019, -0.1398274, -0.428744763, -0.497153968, 0.4439587, 1.10065961, 0.479777813, 1.16473365, -0.0424527526, 1.06266654, -1.39486766, 1.10949087, 0.827338815, 1.20478439, 0.0651131272, 1.43186975, 1.17741442, 1.32162559, 0.236829579, -1.39613497, -1.03890288, -1.2284168, -0.954798222, 0.164607704, 0.124021411, -0.804268122, 0.109104931, 0.0515779853, 0.386191964, -1.06010103, 0.158461869, -0.856448412, -1.15114295, -1.14586461, 0.698769629, 0.779306352, -0.590913713, 0.997710407, 0.340985656, -0.07113415, 0.747033477, 1.48486328, 0.882205725, -1.10770547, 0.0847553015, 1.16612887, 0.0464884043, -0.700847983, 0.0845296383, 1.22494626, -1.21899641, 0.349139214, 1.20760107, 1.28848267, -0.537561357, -0.277775556, -0.85436523, -0.147985071, -0.467468888, -0.501593232, -0.360363722, 0.36785835, 1.47790611, -0.459765673, 0.200987935, -0.455286831, -0.95278281, 0.671602249, 0.754104495, 1.28396726, -0.371693999, -0.941719949, 0.737126827, 1.06488132, 0.245012105, 1.11397314, 0.945282161, 0.349243104, -1.22271085, 1.14216638, -1.47213805, -0.856927395, 0.974212825, -0.0250608623, 1.05337286, 0.37663132, -0.849971294, -0.130726039, -1.46597815, 0.468178153, -0.423353255, 0.548167884, 0.55470103, -0.303972423, 1.47286606};
  const uint8_t qx[] = {206, 33, 210, 117, 110, 199, 75, 42, 8, 212, 59, 8, 25, 159, 254, 173, 129, 122, 35, 36, 78, 32, 212, 202, 248, 151, 83, 49, 129, 92, 181, 112, 20, 177, 198, 33, 126, 65, 244, 218, 212, 39, 98, 43, 103, 252, 94, 132, 98, 73, 107, 6, 127, 104, 117, 21, 132, 164, 147, 171, 15, 11, 185, 10, 5, 34, 162, 14, 252, 33, 183, 158, 158, 60, 67, 205, 85, 29, 250, 64, 127, 75, 161, 7, 100, 4, 196, 7, 105, 152, 30, 103, 110, 210, 232, 183, 243, 216, 213, 225, 31, 126, 240, 33, 216, 17, 217, 174, 58, 65, 111, 224, 175, 64, 92, 21, 96, 82, 30, 151, 98, 129, 182, 84, 254, 91, 32, 183, 245, 130, 40, 219, 47, 48, 230, 127};
  const uint8_t qw[] = {243, 33, 80, 189, 244, 213, 168, 86, 4, 42, 166, 106, 142, 241, 41, 246, 186, 216, 155, 158, 105, 155, 206, 39, 104, 129, 189, 208, 20, 73, 32, 234, 113, 117, 244, 33, 197, 229, 93, 12, 105, 63, 213, 45, 18, 246, 205, 88, 34, 227, 159, 75, 185, 200, 17, 201, 112, 197, 159, 82, 72, 58, 129, 93, 178, 39, 18, 112, 198, 33, 73, 228, 76, 159, 101, 244, 127, 184, 251, 48, 143, 131, 140, 176, 53, 161, 140, 6, 220, 139, 248, 240, 243, 84, 39, 108, 249, 81, 154, 20, 174, 39, 198, 33, 235, 37, 137, 183, 127, 254, 35, 98, 164, 81, 36, 146, 160, 138, 87, 0, 213, 41, 157, 228, 70, 6, 222, 68, 129, 188, 10, 56, 219, 217, 56, 89};
  std::vector<uint8_t> got_qx(sizeof(qx));
  vllm::inkling2_dots::QuantizeRowQ8_0(x, 128, got_qx.data());
  CHECK(std::memcmp(got_qx.data(), qx, sizeof(qx)) == 0);
  const float d1 = vllm::inkling2_dots::DotQ8_0(qw, qx, 128);
  uint32_t b1 = 0; std::memcpy(&b1, &d1, 4);
  CHECK(b1 == 0xc0c2cfccU);

  const uint8_t nv[] = {104, 59, 73, 62, 127, 5, 53, 108, 77, 93, 22, 123, 124, 156, 98, 62, 169, 142, 128, 244, 236, 57, 242, 139, 168, 29, 101, 216, 195, 117, 84, 160, 9, 95, 105, 44, 52, 72, 71, 11, 28, 28, 164, 126, 206, 22, 145, 174, 219, 39, 158, 58, 174, 34, 218, 67, 178, 132, 117, 185, 125, 205, 175, 6, 206, 146, 184, 74, 26, 229, 212, 63};
  const float d2 = vllm::inkling2_dots::DotNvfp4Q8_0(nv, qx, 128);
  uint32_t b2 = 0; std::memcpy(&b2, &d2, 4);
  CHECK(b2 == 0x44593be0U);
}

TEST_CASE("inkling2_loop BF16 activation quantization matches pinned ggml") {
  // Golden from ggml-cpu.c:404 BF16 traits (from_float and vec_dot) compiled
  // from the pinned oracle tap build, same inputs, byte compare.
  const float x[] = {0.516835749, -0.0357648432, 0.97648555, -1.40566087, 0.92414993, 0.196852326, -0.607132494, -1.35991287, 1.47188222, -1.47952282, 0.809379101, 0.740301311, -0.367683202, -0.0175576508, 1.28684521, -0.313637853, 1.4218688, 0.0732441545, -1.21916068, 0.939925253, -0.86493963, 0.16303736, -0.623192668, 0.948427141, 0.9841277, -0.835267901, 0.434504092, -1.21445513, -0.265010297, -1.20940423, -1.06796694, -0.863411486, -0.0700314939, -1.26715851, -0.794868648, -1.48034096, 1.19593263, 0.156703234, -0.99736011, 1.28663456, 0.126263022, -1.37472439, 0.0746304989, 0.42042768, 0.901974499, 1.00475657, -0.742103338, 1.40482056, -0.101285577, -0.707726479, 0.148135185, -0.36799863, -0.888814926, 1.24638748, 1.31753218, 1.01248074, -0.201632023, 0.648338914, 1.05403197, -1.26285994, -0.270124376, 0.424710274, 1.42935395, 0.615865052, 0.409860313, -0.883839846, -0.620804667, -1.01996982, -0.58820039, 0.655519187, 1.37393999, -1.45265341, -0.56221664, -1.35326195, 1.12431264, 0.581273675, 0.979675591, 1.25504446, -1.04064465, -0.0899141729, 0.138805926, 0.0487588048, 0.661252677, 0.967575431, -0.79420042, -1.18338001, 0.341640115, -0.769031048, 0.980839312, -0.10341239, 0.573089719, -0.435590923, -1.18960094, -0.603361845, -1.01037335, -0.80152756, 0.133252323, -0.435266376, 0.733941793, 0.444476545, 0.810112953, 0.870995343, 0.0797590613, -0.731122077, 1.48609471, -1.18012989, -0.255176157, -1.03613961, 0.021238625, 0.920629799, -0.0757123232, -0.197574556, -0.504889548, -1.26975489, 0.672676206, 0.754061222, 0.345118225, 1.2065382, -1.10059178, -0.898022234, 1.044698, 0.483351052, 0.0493095517, 0.817741513, 0.82926929, 0.164591968, 0.568594873, -0.752587974};
  const uint16_t qx[] = {16132, 48402, 16250, 49076, 16237, 15946, 48923, 49070, 16316, 49085, 16207, 16190, 48828, 48272, 16293, 48801, 16310, 15766, 49052, 16241, 48989, 15911, 48928, 16243, 16252, 48982, 16094, 49051, 48776, 49051, 49033, 48989, 48527, 49058, 48971, 49085, 16281, 15904, 49023, 16293, 15873, 49072, 15769, 16087, 16231, 16257, 48958, 16308, 48591, 48949, 15896, 48828, 48996, 16288, 16297, 16258, 48718, 16166, 16263, 49058, 48778, 16089, 16311, 16158, 16082, 48994, 48927, 49027, 48919, 16168, 16304, 49082, 48912, 49069, 16272, 16149, 16251, 16289, 49029, 48568, 15886, 15688, 16169, 16248, 48971, 49047, 16047, 48965, 16251, 48596, 16147, 48863, 49048, 48922, 49025, 48973, 15880, 48863, 16188, 16100, 16207, 16223, 15779, 48955, 16318, 49047, 48771, 49029, 15534, 16236, 48539, 48714, 48897, 49059, 16172, 16193, 16049, 16282, 49037, 48998, 16262, 16119, 15690, 16209, 16212, 15913, 16146, 48961};
  const uint16_t qw[] = {16171, 16255, 16180, 16154, 49004, 16311, 15983, 15657, 16263, 48823, 48942, 16088, 48285, 48891, 16051, 48854, 48897, 16068, 16149, 48901, 48779, 16180, 16160, 48935, 16291, 48779, 16002, 49071, 16054, 48930, 49057, 15869, 49054, 16238, 48891, 49038, 49061, 49050, 16158, 48828, 48912, 49002, 16297, 48818, 16071, 48888, 16301, 16307, 49031, 16233, 49068, 16059, 16318, 16140, 16277, 48991, 48943, 48796, 49018, 15567, 48925, 48938, 16309, 49025, 16219, 16149, 16047, 16016, 49059, 16261, 16292, 16199, 16283, 16166, 16158, 49069, 49032, 49075, 49043, 15967, 49043, 48738, 16239, 16171, 48799, 48977, 48514, 15861, 48971, 15940, 48928, 48593, 16239, 16250, 16009, 16164, 48983, 49029, 48903, 48955, 48963, 16163, 49080, 15749, 16235, 48643, 48773, 16310, 16052, 16276, 15665, 49067, 16303, 16167, 48700, 49059, 48945, 16215, 15887, 16154, 16269, 16201, 49060, 49036, 48934, 16269, 49003, 49078};
  std::vector<uint16_t> got(sizeof(qx) / sizeof(qx[0]));
  vllm::inkling2_dots::QuantizeRowBf16(x, 128, got.data());
  CHECK(std::memcmp(got.data(), qx, sizeof(qx)) == 0);
  const float d = vllm::inkling2_dots::DotBf16(qw, qx, 128);
  uint32_t b = 0; std::memcpy(&b, &d, 4);
  CHECK(b == 0xbebf702cU);
}

TEST_CASE("inkling2_loop Q5_K/Q8_K dot matches pinned ggml") {
  // Golden from ggml-quants.c:2784 quantize_row_q8_K_ref and
  // ggml-cpu/quants.c:819 ggml_vec_dot_q5_K_q8_K_generic, compiled from the
  // pinned oracle tap build; same inputs, byte compare.
  const float x[] = {-1.38934505, 0.585798979, -0.790573597, -1.19709492, -1.7518543, 0.545017242, -0.160558581, -1.00776136, 1.34101343, 0.254116058, 1.70798826, 0.446793556, 0.907955885, 1.02533293, 1.07398486, 1.53109097, -0.923179746, -0.448053002, 0.576117277, -0.611133575, -1.62650692, -0.449681878, -1.68125641, 0.0817644596, 0.358454943, -0.454406977, -0.626637816, 1.88178205, 1.95550466, 1.73930264, 0.505892754, -0.427865148, 0.727117062, 1.71870351, 0.20902729, 1.24928308, -0.924559712, -1.5211575, -0.506962419, 1.20891023, -1.10828757, 1.8185463, -1.25422955, -1.11083245, -0.437407613, 0.203517437, -1.22735035, -1.12164426, 0.443643808, -1.13260591, 1.53123379, -1.7945267, 0.489355326, -1.81400144, -0.987524271, 0.419584513, -1.2802788, 1.86957216, 1.26561785, -1.83526659, -1.0985136, 1.53277588, 0.0674285889, -1.87232471, 0.0739831924, 1.2802875, 0.401499748, 1.25126863, 0.130481958, -1.66267943, -1.94675982, 0.48849225, 0.0963890553, 1.26627517, 1.58353877, 1.60888815, 1.0796051, 0.0664093494, -1.5085932, 0.1447258, -0.816509247, 1.1106112, 0.448094368, -0.830074906, 0.90455246, 1.86017799, -0.14601016, 0.0311906338, 1.07644153, -1.72053909, -1.23347592, 0.392041922, 0.23146677, 1.76516986, 0.203112602, 1.51259732, -0.111098051, 0.279509544, 1.16753983, -0.988342166, -1.53900123, 1.8623414, 0.725215673, -0.789917946, -0.550665498, -1.84787631, -0.623164415, 0.703225136, -0.201925039, -0.771627903, -1.89223099, 1.95926952, -0.339009285, -0.0658739805, 1.6889267, 1.72336483, -1.63517773, -0.0211439133, -0.73951292, -0.639940262, 0.112088919, 1.76255417, -0.687751889, -0.379059553, -0.204337835, -0.496311307, -1.93466234, -1.60978401, -1.61189234, -0.314628243, 0.770354271, 1.10462737, 1.3437736, -1.33956695, -0.302712083, -0.330138922, 1.39509726, 0.58884573, 0.187164783, -1.93520033, -0.583586216, 0.621613264, 0.908998728, -1.89352548, -1.62459326, -1.85874283, 1.57143521, -1.93357599, -0.654966831, 1.05328298, 1.5673306, 1.95819092, -0.812603951, -1.82331884, -0.793406844, -1.44223261, 1.22496247, 0.736709833, 1.35043979, 1.24345851, 0.537125349, 1.29663587, -0.754690766, 0.00436449051, -1.88220572, -0.378736854, -0.400890708, -1.64020526, 0.0726938248, 1.38027239, -1.97044623, -1.64643621, 1.09979105, 1.5455749, 1.41788483, 0.0601804256, -1.47386873, 1.33823729, -0.849305391, 1.628865, -0.693644762, 0.329696417, 1.62623811, 1.43986988, 1.99823809, 1.59262252, 1.0835371, -0.861158252, -1.82860994, -0.250122309, 1.86100435, -0.837856054, 1.90084982, -0.0497094393, -1.18993282, -1.23901701, 0.719412327, -1.77209735, -0.138619781, -1.28647816, 1.68006992, 1.4970324, 0.912829399, -0.224949956, -1.01657391, -0.190456033, -1.92184019, 0.799646378, 0.823955297, 0.220732689, 1.09793139, 0.186619282, -0.108101606, 0.273825645, 1.20586944, 0.991295338, -1.29840827, -0.0144289732, 0.880677462, -1.56818366, -0.528496385, 0.0600755215, 0.128371716, 1.90287066, -0.811224103, 0.638387203, -0.502833962, -0.319492936, 0.912400484, 1.02409077, -0.405968666, 0.160602331, -1.57668197, 0.409879684, -0.405669451, 1.60846925, 0.0878558159, 1.41146326, -1.57595003, -1.10385251, 1.41396952, -1.12016821, 0.0735895634, 1.26888847, 0.444264174, -0.0333812237, 1.31660199, -0.366778612, -1.93243086, 1.57767797, 1.08120799, 0.364358187, 1.23389888, 1.76522827, 1.21222925, -0.397213578};
  const uint8_t qx[] = {236, 228, 128, 188, 88, 219, 50, 76, 111, 221, 10, 64, 171, 240, 147, 228, 198, 191, 188, 159, 59, 28, 219, 39, 103, 29, 107, 251, 233, 29, 40, 136, 132, 145, 224, 27, 210, 147, 243, 177, 59, 97, 32, 179, 70, 140, 80, 71, 28, 243, 78, 71, 228, 72, 159, 114, 225, 115, 63, 229, 81, 137, 176, 117, 70, 159, 252, 119, 251, 175, 230, 176, 248, 106, 124, 225, 250, 176, 155, 154, 187, 252, 96, 247, 52, 185, 228, 53, 199, 138, 9, 254, 188, 109, 78, 231, 241, 144, 243, 160, 7, 238, 182, 63, 98, 138, 210, 50, 35, 117, 40, 211, 13, 49, 120, 131, 22, 4, 149, 146, 104, 1, 47, 41, 249, 144, 44, 24, 13, 32, 123, 102, 102, 20, 207, 186, 171, 85, 19, 21, 167, 219, 244, 123, 37, 216, 198, 120, 103, 118, 156, 123, 42, 189, 156, 132, 52, 116, 50, 92, 178, 209, 170, 177, 222, 174, 48, 0, 120, 24, 25, 104, 251, 168, 125, 105, 186, 158, 166, 252, 94, 171, 54, 152, 44, 235, 153, 164, 129, 155, 187, 55, 116, 16, 138, 53, 135, 3, 76, 79, 210, 113, 9, 82, 149, 161, 198, 14, 65, 12, 122, 205, 204, 242, 186, 244, 7, 239, 179, 193, 83, 1, 200, 100, 34, 252, 248, 135, 52, 215, 32, 20, 198, 191, 26, 246, 100, 230, 26, 154, 250, 166, 100, 70, 166, 71, 251, 175, 228, 2, 172, 23, 123, 156, 187, 233, 178, 144, 179, 25, 57, 255, 9, 0, 133, 0, 12, 1, 236, 254, 208, 254, 166, 0, 221, 0, 87, 0, 15, 0, 80, 0, 124, 254, 97, 0, 243, 254, 28, 0, 9, 254};
  const uint8_t w[] = {0, 60, 0, 56, 220, 91, 217, 233, 213, 68, 22, 161, 182, 182, 19, 83, 219, 55, 166, 49, 197, 74, 165, 140, 255, 162, 168, 100, 192, 19, 142, 194, 79, 75, 192, 197, 41, 69, 55, 125, 227, 120, 62, 122, 208, 210, 247, 34, 98, 103, 158, 198, 81, 232, 143, 114, 124, 213, 9, 135, 145, 113, 175, 9, 110, 120, 209, 184, 69, 145, 111, 224, 129, 132, 248, 240, 107, 43, 214, 203, 139, 41, 170, 224, 207, 92, 87, 251, 109, 19, 191, 217, 135, 255, 78, 125, 147, 233, 58, 69, 119, 39, 136, 186, 119, 207, 205, 41, 207, 168, 184, 245, 30, 228, 83, 169, 136, 143, 3, 208, 153, 197, 84, 132, 234, 165, 117, 198, 133, 8, 132, 147, 9, 240, 138, 178, 140, 193, 68, 78, 67, 50, 166, 71, 226, 1, 31, 72, 195, 104, 157, 151, 201, 82, 78, 174, 2, 76, 43, 141, 13, 60, 53, 204, 65, 212, 125, 114, 137, 195, 229, 136, 16, 176, 167, 107};
  std::vector<uint8_t> got(sizeof(qx));
  vllm::inkling2_dots::QuantizeRowQ8_K(x, 256, got.data());
  CHECK(std::memcmp(got.data(), qx, sizeof(qx)) == 0);
  const float d = vllm::inkling2_dots::DotQ5_KQ8_K(w, qx, 256);
  uint32_t b = 0; std::memcpy(&b, &d, 4);
  CHECK(b == 0xc48dc954U);
}

TEST_CASE("inkling2_loop Q8_0 mmla nrc=2 dot matches pinned ggml") {
  // Golden from ggml's aarch64 nrc=2 i8mm mmla vec_dot compiled from the
  // pinned oracle tap build; same inputs, byte compare. Skips where the
  // mmla tier is not live.
  auto fn = vt::cpu::QuantMmlaVecDot(vt::DType::kQ8_0);
  if (fn == nullptr) return;
  const uint8_t qa[] = {226, 35, 166, 142, 87, 59, 196, 150, 23, 127, 47, 196, 184, 228, 29, 32, 173, 185, 5, 8, 6, 70, 203, 59, 70, 15, 249, 156, 220, 243, 234, 150, 7, 243, 7, 36, 154, 85, 89, 219, 153, 214, 204, 78, 34, 136, 5, 70, 162, 212, 127, 140, 121, 46, 107, 191, 52, 249, 173, 222, 204, 58, 156, 6, 90, 28, 133, 78, 138, 35, 40, 37, 17, 70, 226, 225, 225, 118, 117, 153, 124, 14, 179, 133, 127, 104, 87, 143, 86, 5, 75, 126, 139, 120, 19, 127, 130, 204, 252, 255, 120, 222, 126, 35, 235, 164, 40, 42, 129, 72, 131, 50, 89, 230, 94, 106, 91, 23, 109, 239, 253, 135, 102, 243, 15, 19, 255, 4, 44, 70, 28, 96, 179, 254, 108, 121};
  const uint8_t qw[] = {217, 35, 204, 246, 111, 70, 38, 146, 215, 33, 14, 223, 174, 176, 100, 192, 83, 4, 26, 129, 103, 158, 29, 246, 176, 13, 76, 47, 215, 133, 110, 208, 211, 130, 242, 35, 50, 236, 12, 59, 101, 101, 205, 87, 207, 230, 129, 91, 201, 105, 70, 120, 179, 247, 59, 132, 71, 78, 57, 8, 224, 230, 230, 154, 5, 85, 70, 78, 230, 35, 178, 191, 29, 99, 216, 5, 122, 228, 81, 78, 184, 183, 140, 27, 137, 135, 81, 32, 104, 9, 202, 2, 25, 98, 192, 205, 46, 127, 112, 215, 231, 152, 229, 35, 72, 235, 130, 133, 131, 127, 162, 81, 0, 150, 149, 4, 106, 93, 200, 202, 176, 173, 241, 52, 12, 64, 154, 123, 235, 10, 104, 184, 82, 232, 24, 230};
  float out[32] = {0};
  fn(64, out, 16, qw, 68, qa, 68, 2);
  uint32_t b[4] = {0};
  memcpy(&b[0], &out[0], 4); memcpy(&b[1], &out[1], 4);
  memcpy(&b[2], &out[16], 4); memcpy(&b[3], &out[17], 4);
  CHECK(b[0] == 0x408bc960U);
  CHECK(b[1] == 0x41116bc9U);
  CHECK(b[2] == 0x41a499fdU);
  CHECK(b[3] == 0xbfdee314U);
}

namespace {
// Deterministic fixture bytes shared by the two Q5_K repack+gemv pins below.
// Same LCG as the wave-15 fixture generator (/tmp/ink2-w1-cap/genq5kfix.cpp);
// the generator's raw-bytes checksum 0x63083378 pins the stream.
uint32_t g_q5k_fixture_state = 0x12345678u;
uint32_t Q5KFixtureLcg() {
  g_q5k_fixture_state = g_q5k_fixture_state * 1664525u + 1013904223u;
  return g_q5k_fixture_state;
}
// Each pin rebuilds the SAME fixture: reset to the generator seed first, so
// test order can never change the bytes.
void Q5KFixtureReset() { g_q5k_fixture_state = 0x12345678u; }
std::vector<uint8_t> Q5KFixtureWeights() {
  const int rows = 32, esz = 176;
  std::vector<uint8_t> raw(static_cast<size_t>(rows) * esz);
  for (auto& b : raw) b = static_cast<uint8_t>(Q5KFixtureLcg() >> 16);
  for (int r = 0; r < rows; ++r) {
    uint8_t* p = raw.data() + r * esz;
    for (int i = 0; i < 8; ++i) {
      uint16_t hv = static_cast<uint16_t>(0x3800u | (Q5KFixtureLcg() & 0x3ffu));
      p[2 * i] = static_cast<uint8_t>(hv & 0xff);
      p[2 * i + 1] = static_cast<uint8_t>(hv >> 8);
      hv = static_cast<uint16_t>(0x3000u | (Q5KFixtureLcg() & 0x3ffu));
      p[2 + 2 * i] = static_cast<uint8_t>(hv & 0xff);
      p[2 + 2 * i + 1] = static_cast<uint8_t>(hv >> 8);
    }
  }
  return raw;
}
std::vector<float> Q5KFixtureX() {
  std::vector<float> x(256);
  for (int i = 0; i < 256; ++i) {
    x[static_cast<size_t>(i)] =
        (static_cast<float>(static_cast<int>(Q5KFixtureLcg() % (1u << 20))) /
         262144.0F) - 2.0F;
  }
  return x;
}
// Expected gate/up outputs, captured from the LIVE libggml-cpu.so of the
// pinned tap build (quantize_row_q8_K + ggml_gemv_q5_K_8x8_q8_K on the
// oracle's own repack_q5_K_to_q5_K_8_bl(8) bytes).
constexpr uint32_t kQ5KGolden[32] = {
    0xc63af0f9U, 0xc65d9faaU, 0xc62ecc56U, 0xc6a1fb19U, 0xc618bc6fU,
    0xc6a5ab1fU, 0xc696d8ceU, 0xc6134305U, 0xc62fae8aU, 0xc5ede248U,
    0xc6949c6aU, 0xc63b8c7fU, 0xc680c23cU, 0xc62ea8e2U, 0xc6923617U,
    0xc64e955aU, 0xc60aa723U, 0xc6037c25U, 0xc5f8fc88U, 0xc638643aU,
    0xc664af72U, 0xc68a04a9U, 0xc6cf7962U, 0xc45085b3U, 0xc649bf25U,
    0xc65fff97U, 0xc673cf7dU, 0xc5e8681aU, 0xc6823fd2U, 0xc5f8dea8U,
    0xc656b204U, 0xc65a25feU};
inline float Q5KGoldenFloat(size_t i) {
  float f = 0.0F;
  std::memcpy(&f, &kQ5KGolden[i], 4);
  return f;
}
}  // namespace

TEST_CASE("inkling2_loop Q5_K expert repack+gemv tier matches pinned ggml") {
  // Wave 15: verbatim transcription of repack_q5_K_to_q5_K_8_bl(8)
  // (ggml-cpu/repack.cpp:3730) and ggml_gemv_q5_K_8x8_q8_K
  // (arch/arm/repack.cpp:1198). The transcription was proven bitwise against
  // the live tap-build library: 11057024/11057024 repack bytes (dlsym'd
  // oracle repacker) and 775296/775296 gemv outputs across 8 shapes x 48
  // activations; this pin keeps the executed byte contract from drifting.
  if (!vllm::inkling2_q5k::GemvActive()) return;
  Q5KFixtureReset();
  const auto raw = Q5KFixtureWeights();
  // Self-check the fixture stream against the generator.
  uint32_t c = 0;
  for (auto b : raw) c = c * 31u + b;
  REQUIRE(c == 0x63083378u);
  std::vector<uint8_t> repacked(static_cast<size_t>(32 / 8) * 1408);
  vllm::inkling2_q5k::RepackQ5KExpert(raw.data(), 32, 256, repacked.data());
  const auto x = Q5KFixtureX();
  std::vector<uint8_t> qx(292);
  vllm::inkling2_dots::QuantizeRowQ8_K(x.data(), 256, qx.data());
  std::vector<float> out(32);
  vllm::inkling2_q5k::GemvQ5K8x8Q8K(256, 32, out.data(), repacked.data(),
                                    qx.data());
  for (int i = 0; i < 32; ++i) {
    uint32_t b = 0;
    std::memcpy(&b, &out[static_cast<size_t>(i)], 4);
    CHECK(b == kQ5KGolden[i]);
  }
}

TEST_CASE("inkling2_loop MoE routes Q5_K gate/up through the repack gemv tier") {
  // Reachability pin: the dispatch predicate must select the wave-15 tier
  // for a Q5_K expert tensor, and the served MoE output must be the oracle
  // tier's, not the vec_dot reference's. The fixture is discriminating: the
  // vec_dot arm disagrees with the pinned oracle words below (verified by
  // mutation in wave 15).
  if (!vllm::inkling2_q5k::GemvActive()) return;
  Q5KFixtureReset();
  const int64_t hidden = 256, inter = 16;
  const auto raw = Q5KFixtureWeights();
  const auto x = Q5KFixtureX();

  vllm::Inkling2LoopLayerWeights w;
  w.gate_up_exps.ggml_type = 13;  // GGML_TYPE_Q5_K
  w.gate_up_exps.q5k_raw = raw;
  w.gate_up_exps.shape = {1, 2 * inter, hidden};
  // One-hot f32 down projection: the down dot returns act[r] exactly under
  // ANY accumulation order, so out[r] isolates wt * situ(gate[r], up[r]).
  w.down_exps.shape = {1, hidden, inter};
  w.down_exps.data.assign(static_cast<size_t>(hidden) *
                              static_cast<size_t>(inter),
                          0.0F);
  for (int64_t r = 0; r < inter; ++r)
    w.down_exps.data[static_cast<size_t>(r) * static_cast<size_t>(inter) +
                     static_cast<size_t>(r)] = 1.0F;
  w.ffn_gate_inp.shape = {1, hidden};
  w.ffn_gate_inp.data.assign(static_cast<size_t>(hidden), 0.0F);
  for (int64_t i = 0; i < hidden; ++i)
    w.ffn_gate_inp.data[static_cast<size_t>(i)] =
        x[static_cast<size_t>(hidden - 1 - i)];
  w.exp_probs_b.shape = {1};
  w.exp_probs_b.data = {0.0F};

  vllm::Inkling2LoopParams p;
  p.hidden = hidden;
  p.experts = 1;
  p.topk = 1;
  p.expert_ff = inter;
  p.situ_beta = 1.0F;
  p.situ_linear_beta = 1.0F;
  p.route_scale = 1.0F;

  std::vector<float> out(static_cast<size_t>(hidden));
  vllm::Inkling2Moe(out.data(), x.data(), w, p, 0);

  // Expected chain, oracle-derived through pinned pieces: gate/up are the
  // pinned lib words; situ is the executed elementwise form
  // (llama-graph.cpp:2636-2643); the weight is the executed f32 chain
  // sigmoid -> sum_rows -> eps add -> divide.
  float logit = vllm::Inkling2DotF32Vec(w.ffn_gate_inp.data.data(), x.data(),
                                        hidden);
  const float prob = 1.0F / (1.0F + std::exp(-logit));
  const float wt = prob / (prob + 1e-20F);
  const float invb = 1.0F / p.situ_beta;
  const float invl = 1.0F / p.situ_linear_beta;
  for (int64_t r = 0; r < hidden; ++r) {
    float a = 0.0F;
    if (r < inter) {
      const float g = Q5KGoldenFloat(static_cast<size_t>(r));
      const float u = Q5KGoldenFloat(static_cast<size_t>(inter + r));
      a = std::tanh(g * invb) * p.situ_beta *
          (1.0F / (1.0F + std::exp(-g)));
      a *= std::tanh(u * invl) * p.situ_linear_beta;
    }
    uint32_t eb = 0, ob = 0;
    const float expected = wt * a;
    std::memcpy(&eb, &expected, 4);
    std::memcpy(&ob, &out[static_cast<size_t>(r)], 4);
    if (eb != ob) MESSAGE("row ", r, " eb=", eb, " ob=", ob);
    CHECK(eb == ob);
  }
}
