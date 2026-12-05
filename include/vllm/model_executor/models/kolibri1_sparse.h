// Kolibri-1.1 U3 sparse-attention building blocks (CPU, model-free).
// Ported from the pinned oracle ggml-org/llama.cpp PR #32891 head 5f4d22289:
//   ggml/src/ggml-cpu/ops.cpp:11745-11785 (NVFP4 round)
//   src/models/kolibri1.cpp:14-15 (sink/recent), :142-243 (mask, pool cells),
//   :252-345 (sparse graph), :360-382 (pool allocation).
// Header-only so no root CMakeLists.txt change is needed; the model-free unit
// gate tests these functions directly and the forward calls them behind the
// existing sparse-forward refusal until the model gate window opens.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace vllm {
namespace kolibri11 {

// Oracle constants (kolibri1.cpp:14-15, converter / load_arch_hparams).
constexpr int64_t kSparseSink = 8;
constexpr int64_t kSparseRecent = 128;
constexpr int64_t kSparseTopK = 2048;
constexpr int64_t kSparsePoolBlock = 16;
constexpr int64_t kSparsePoolBlocks = 1024;
constexpr int64_t kSparsePoolThreshold = kSparsePoolBlock * kSparsePoolBlocks;  // 16384

// E2M1 round-to-nearest-even of |x|, saturated at 6 (oracle round_e2m1).
inline float RoundE2M1(float x) {
  const float a = std::fabs(x);
  const float r = a <= 0.25F ? 0.0F
                  : a < 0.75F ? 0.5F
                  : a <= 1.25F ? 1.0F
                  : a < 1.75F ? 1.5F
                  : a <= 2.5F ? 2.0F
                  : a < 3.5F ? 3.0F
                  : a <= 5.0F ? 4.0F
                              : 6.0F;
  return std::copysign(r, x);
}

// fp8-e4m3fn byte <-> f32, bit-matching vt's F32ToFp8 / Fp8ToF32
// (src/vt/cpu/cpu_ops.cpp:958-1002). The oracle's
// ggml_fp32_to_f8_e4m3(fmax(amax/6, 2^-9)) uses the same RNE saturation.
constexpr float kSparseFp8Max = 448.0F;

inline uint8_t F32ToE4M3(float f) {
  if (std::isnan(f)) return 0x7FU;
  const uint8_t sign = std::signbit(f) ? 0x80U : 0x00U;
  const float a = std::fabs(f);
  if (!std::isfinite(a) || a >= kSparseFp8Max) return static_cast<uint8_t>(sign | 0x7EU);
  if (a == 0.0F) return sign;
  int e2 = 0;
  const float frac = std::frexp(a, &e2);
  int exp_field = (e2 - 1) + 7;
  if (exp_field <= 0) {
    const double qd = static_cast<double>(a) * 512.0;
    const int qi = static_cast<int>(std::nearbyint(qd));
    if (qi <= 0) return sign;
    if (qi < 8) return static_cast<uint8_t>(sign | static_cast<uint8_t>(qi));
    return static_cast<uint8_t>(sign | (1U << 3));
  }
  const double sig = static_cast<double>(frac) * 2.0;
  int mi = static_cast<int>(std::nearbyint(sig * 8.0));
  if (mi == 16) {
    mi = 8;
    exp_field += 1;
  }
  const int mant = mi - 8;
  if (exp_field > 15 || (exp_field == 15 && mant >= 7)) {
    return static_cast<uint8_t>(sign | 0x7EU);
  }
  return static_cast<uint8_t>(sign | (static_cast<uint8_t>(exp_field) << 3) |
                              static_cast<uint8_t>(mant));
}

inline float E4M3ToF32(uint8_t byte) {
  const uint32_t sign = static_cast<uint32_t>(byte >> 7) & 0x1U;
  const uint32_t exp = static_cast<uint32_t>(byte >> 3) & 0xFU;
  const uint32_t mant = static_cast<uint32_t>(byte) & 0x7U;
  const float sm = sign ? -1.0F : 1.0F;
  if (exp == 0xFU && mant == 0x7U) return std::numeric_limits<float>::quiet_NaN();
  if (exp == 0U) return sm * (static_cast<float>(mant) * (1.0F / 512.0F));
  const float mantissa = 1.0F + static_cast<float>(mant) * (1.0F / 8.0F);
  return sm * std::ldexp(mantissa, static_cast<int>(exp) - 7);
}

// NVFP4 round: groups of 16, scale = e4m3_rne(max(amax/6, 2^-9)),
// value = e2m1_rne(x/scale) * scale. f32 in/out, bit-identical to the oracle.
inline void RoundNvfp4(const float* x, float* y, int64_t n) {
  for (int64_t i0 = 0; i0 < n; i0 += 16) {
    const int64_t count = std::min<int64_t>(16, n - i0);
    float amax = 0.0F;
    for (int64_t j = 0; j < count; ++j)
      amax = std::fmax(amax, std::fabs(x[i0 + j]));
    const float scale = E4M3ToF32(F32ToE4M3(std::fmax(amax / 6.0F, 0.001953125F)));
    for (int64_t j = 0; j < count; ++j)
      y[i0 + j] = RoundE2M1(x[i0 + j] / scale) * scale;
  }
}

// ggml_vec_dot_f32 (PR head 5f4d22289, ggml/src/ggml-cpu/vec.cpp:11) on this
// host's NEON path: GGML_F32_STEP=16, GGML_F32_EPR=4 — 4 partial
// accumulators of 4 lanes with FMA, reduced as (a0+a1)+(a2+a3), then scalar
// leftovers. A strictly sequential sum is NOT bit-identical (the router
// lesson recorded in PROCESS.md).
inline float VecDotF32Ggml(const float* x, const float* y, int64_t n) {
  float a[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  const int64_t np = n & ~int64_t{15};
  for (int64_t i = 0; i < np; i += 16)
    for (int64_t j = 0; j < 4; ++j)
      for (int64_t l = 0; l < 4; ++l)
        a[static_cast<size_t>(j)] = std::fma(
            x[i + j * 4 + l], y[i + j * 4 + l], a[static_cast<size_t>(j)]);
  float sum = (a[0] + a[1]) + (a[2] + a[3]);
  for (int64_t i = np; i < n; ++i) sum += x[i] * y[i];
  return sum;
}

// Lightning-indexer score, bit-mirroring ggml_compute_forward_lightning_indexer
// (ggml/src/ggml-cpu/ops.cpp:12491-12583): w_route is filled ONCE with
// 1/(n_route*sqrt(d)) (kolibri1.cpp:350-351) and each head contributes
// relu(dot(q_h,k)) * w accumulated in f32 — the weight multiplies PER HEAD,
// not once at the end. q is [n_tokens, n_route, d], k is [n_kv, d]; out is
// [n_tokens, n_kv], row-major. The caller applies the cand mask on the score
// (the kernel adds it after the sum, ops.cpp:12579).
inline void IndexerScores(const float* q, const float* k, int64_t n_tokens,
                          int64_t n_route, int64_t d, int64_t n_kv, float* out) {
  const float w =
      1.0F / (static_cast<float>(n_route) * std::sqrt(static_cast<float>(d)));
  for (int64_t t = 0; t < n_tokens; ++t) {
    for (int64_t s = 0; s < n_kv; ++s) {
      float score = 0.0F;
      for (int64_t h = 0; h < n_route; ++h) {
        const float* qh = q + (t * n_route + h) * d;
        const float* ks = k + s * d;
        const float dot = VecDotF32Ggml(qh, ks, d);
        score += std::fmax(0.0F, dot) * w;
      }
      out[t * n_kv + s] = score;
    }
  }
}

// Top-k indices of a score row, ties to the LOWER index, emitted ascending
// (matches vt::kDsaTopkSelect's documented contract, include/vt/ops.h:673).
inline std::vector<int64_t> TopKIndices(const float* scores, int64_t n, int64_t k) {
  k = std::min<int64_t>(k, n);
  std::vector<int64_t> idx(n);
  for (int64_t i = 0; i < n; ++i) idx[static_cast<size_t>(i)] = i;
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [scores](int64_t a, int64_t b) {
                      const float sa = scores[a], sb = scores[b];
                      return sa > sb || (sa == sb && a < b);
                    });
  std::sort(idx.begin(), idx.begin() + k);
  return std::vector<int64_t>(idx.begin(), idx.begin() + k);
}

// Candidate / sink / recent mask for one query row. `positions[t]` is the
// absolute sequence position of query t. `selected[t]` holds the top-k
// positions (already restricted to [sink, p-recent]). The row is f32 with
// 0.0 for kept cells and -inf for dropped cells, as the oracle's fp16 mask.
inline void BuildSparseMaskRow(float* row, int64_t n_kv, int64_t p,
                               const std::vector<int64_t>& selected,
                               float keep = 0.0F,
                               float drop = -std::numeric_limits<float>::infinity()) {
  std::fill(row, row + n_kv, drop);
  for (int64_t j = 0; j < kSparseSink && j <= p && j < n_kv; ++j)
    row[j] = keep;  // sink cells
  const int64_t recent_start = std::max<int64_t>(0, p - kSparseRecent + 1);
  for (int64_t j = recent_start; j <= p && j < n_kv; ++j)
    row[j] = keep;  // recent cells
  for (int64_t s : selected) {
    if (s >= kSparseSink && s <= p - kSparseRecent && s >= 0 && s < n_kv)
      row[s] = keep;  // candidate cells (computed by the indexer)
  }
}

// The block pool is active only past 16384 positions. The oracle allocates
// n_kv/16 blocks (kolibri1.cpp:374-382) and caps the TOP-K SELECTION at 1024
// (kolibri1.cpp:320), not the allocation.
inline int64_t PoolBlockCount(int64_t n_kv) {
  if (n_kv <= kSparsePoolThreshold) return 0;
  return n_kv / kSparsePoolBlock;
}

inline int64_t PoolSelectCount(int64_t n_kv) {
  return std::min<int64_t>(kSparsePoolBlocks, PoolBlockCount(n_kv));
}

// Block cell ranges for a single sequence: block b covers positions
// [b*16, b*16+15]. Returns the number of blocks (PoolBlockCount).
inline int64_t PoolBlockRanges(int64_t n_kv, std::vector<int64_t>& out_starts,
                               std::vector<int64_t>& out_ends) {
  const int64_t n_blk = PoolBlockCount(n_kv);
  out_starts.clear();
  out_ends.clear();
  for (int64_t b = 0; b < n_blk; ++b) {
    out_starts.push_back(b * kSparsePoolBlock);
    out_ends.push_back((b + 1) * kSparsePoolBlock - 1);
  }
  return n_blk;
}

// ---- Model-local f32 mirror of the llama.cpp PR #32891 graph ----
// Mirrors the llama.cpp PR #32891 f32 graph: activations stay f32 and each
// bf16 weight element is widened at use, with sequential per-row accumulation
// in ggml's order. These are model-local twins, not vt shared-seam changes.
inline float Bf16ToF32Local(uint16_t bits) {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// f32 RMSNorm with a bf16 gamma, matching ggml_rms_norm(eps) semantics.
inline void RmsNormF32(const float* x, float* y, const uint16_t* gamma,
                       int64_t n, float eps) {
  double ss = 0.0;
  for (int64_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
  const float rms = std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
  for (int64_t i = 0; i < n; ++i)
    y[i] = (x[i] / rms) * Bf16ToF32Local(gamma[i]);
}

// f32-gamma / f32-weight twins for the hermetic oracle-tap comparison, where
// the GGUF weights are dequantized to f32 directly at use.
inline void RmsNormF32Full(const float* x, float* y, const float* gamma,
                           int64_t n, float eps) {
  double ss = 0.0;
  for (int64_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
  const float scale = 1.0F / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
  for (int64_t i = 0; i < n; ++i) y[i] = x[i] * scale * gamma[i];
}

inline void MatmulF32Full(const float* x, const float* w, float* out,
                          int64_t m, int64_t n, int64_t k) {
  for (int64_t r = 0; r < m; ++r)
    for (int64_t c = 0; c < n; ++c) {
      float acc = 0.0F;
      for (int64_t i = 0; i < k; ++i) acc += x[r * k + i] * w[c * k + i];
      out[r * n + c] = acc;
    }
}

// f32 matmul out[m,n] = sum_k x[m,k] * W[n,k], with W [n,k] bf16 and a
// STRICTLY sequential k reduction (ggml's order). Mirrors the oracle graph.
inline void MatmulF32(const float* x, const uint16_t* w, float* out,
                      int64_t m, int64_t n, int64_t k) {
  for (int64_t r = 0; r < m; ++r) {
    for (int64_t c = 0; c < n; ++c) {
      float acc = 0.0F;
      for (int64_t i = 0; i < k; ++i)
        acc += x[r * k + i] * Bf16ToF32Local(w[c * k + i]);
      out[r * n + c] = acc;
    }
  }
}

}  // namespace kolibri11
}  // namespace vllm
