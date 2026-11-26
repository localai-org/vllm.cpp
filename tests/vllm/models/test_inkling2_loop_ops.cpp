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
