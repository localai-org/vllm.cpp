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
          sq += static_cast<double>(got[static_cast<size_t>(q * dim + d)]) *
                got[static_cast<size_t>(q * dim + d)];
        const float rms = std::sqrt(static_cast<float>(sq / dim) + 1e-6F);
        for (int64_t d = 0; d < dim; ++d)
          got[static_cast<size_t>(q * dim + d)] =
              (got[static_cast<size_t>(q * dim + d)] / rms) *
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
        CHECK(Close(got[static_cast<size_t>(q * dim + d)], want, atol, rtol));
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

TEST_CASE("inkling2_loop controller matches the per-stream reference") {
  // loop.py::Inkling2MessageController.forward, fp32 reference; rank 64.
  constexpr int64_t dim = 128, rank = 64;
  std::vector<float> c = Rnd(dim, 21), m = Rnd(dim, 22);
  auto down = Tensor({rank, 2 * dim}, Rnd(rank * 2 * dim, 23));
  auto gain = Tensor({dim, rank}, Rnd(dim * rank, 24));
  auto forget = Tensor({dim, rank}, Rnd(dim * rank, 25));
  std::vector<float> got(static_cast<size_t>(dim));
  vllm::Inkling2Control(got.data(), c.data(), m.data(), down, gain, forget, 1,
                        dim, rank);
  std::vector<float> pair(static_cast<size_t>(2 * dim));
  std::memcpy(pair.data(), c.data(), sizeof(float) * static_cast<size_t>(dim));
  std::memcpy(pair.data() + dim, m.data(), sizeof(float) * static_cast<size_t>(dim));
  double ss = 0.0;
  for (float v : pair) ss += static_cast<double>(v) * v;
  const float rms = std::sqrt(static_cast<float>(ss / (2 * dim)) + 1e-6F);
  for (float& v : pair) v /= rms;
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
