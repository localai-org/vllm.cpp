// NEW-CANDIDATE-PORTS W1: ggml's quantized-input dot for the inkling2_loop
// CPU arm. llama.cpp abca69200 does NOT dequantize Q8_0 weights to f32 before
// a projection: ggml-cpu.c:1380-1408 converts the F32 activation row to the
// weight's vec_dot_type with from_float, and for Q8_0 that is
// quantize_row_q8_0 (ggml-cpu.c:276). The dot is then
// ggml_vec_dot_q8_0_q8_0 (ggml-cpu/quants.c:499-528). An exact-token gate
// against that oracle needs the same integer arithmetic path; a dequantize
// and f32-dot path differs by ~1% even with identical weights and input.
//
// The two primitives below transcribe the pinned ggml reference byte for
// byte. They are validated against the real ggml functions compiled from
// the oracle tap build in tests/vllm/models/test_inkling2_loop_ops.cpp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace vllm {
namespace inkling2_dots {

// 32 int8 quants plus one f16 scale, exactly ggml's block_q8_0.
constexpr int64_t kQ8_0Group = 32;
constexpr int64_t kQ8_0BlockBytes = 34;

inline uint16_t F16FromF32(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000U;
  const uint32_t abs = x & 0x7FFFFFFFU;
  const int exp = static_cast<int>(abs >> 23);
  const uint32_t mant = abs & 0x7FFFFFU;
  if (exp == 0xFF) return static_cast<uint16_t>(sign | 0x7C00U | (mant != 0 ? 0x200U : 0U));
  int e = exp - 127 + 15;
  if (e >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00U);
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x800000U;
    const int shift = 14 - e;
    uint32_t r = m >> shift;
    const uint32_t rem = m & ((1U << shift) - 1U);
    const uint32_t half = 1U << (shift - 1);
    if (rem > half || (rem == half && (r & 1U) != 0)) ++r;
    return static_cast<uint16_t>(sign | r);
  }
  uint32_t r = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1FFFU;
  if (rem > 0x1000U || (rem == 0x1000U && (r & 1U) != 0)) ++r;
  return static_cast<uint16_t>(sign | r);
}

inline float F32FromF16(uint16_t h) {
  // Exact bit expansion (no floating-point arithmetic), matching ggml's
  // GGML_CPU_FP16_TO_FP32 on the pinned host.
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000U)) << 16;
  const int e = (h >> 10) & 0x1FU;
  uint32_t m = h & 0x3FFU;
  uint32_t bits = sign;
  if (e == 0) {
    if (m == 0) {
      bits = sign;
    } else {
      int shift = 0;
      while ((m & 0x400U) == 0) {
        m <<= 1;
        ++shift;
      }
      m &= 0x3FFU;
      bits |= (static_cast<uint32_t>(127 - 14 - shift) << 23) | (m << 13);
    }
  } else if (e == 0x1FU) {
    bits |= 0x7F800000U | (m << 13);
  } else {
    bits |= (static_cast<uint32_t>(e - 15 + 127) << 23) | (m << 13);
  }
  float f = 0.0F;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// ggml-quants.c:273 quantize_row_q8_0_ref. The scale stored in the block is
// the f16-rounded d, but the reciprocal used for the quants is formed from
// the UNROUNDED f32 d; that distinction is part of the reference.
inline void QuantizeRowQ8_0(const float* x, int64_t n, uint8_t* out) {
  const int64_t nb = n / kQ8_0Group;
  for (int64_t ib = 0; ib < nb; ++ib) {
    const float* block = x + ib * kQ8_0Group;
    float amax = 0.0F;
    for (int64_t j = 0; j < kQ8_0Group; ++j)
      amax = std::max(amax, std::fabs(block[static_cast<size_t>(j)]));
    const float d = amax / 127.0F;
    const float id = d != 0.0F ? 1.0F / d : 0.0F;
    const uint16_t dh = F16FromF32(d);
    uint8_t* dst = out + ib * kQ8_0BlockBytes;
    std::memcpy(dst, &dh, sizeof(dh));
    for (int64_t j = 0; j < kQ8_0Group; ++j) {
      // The pinned oracle runs on aarch64, where the active
      // quantize_row_q8_0 uses vcvtnq_s32_f32: ties go to EVEN, unlike the
      // scalar reference's roundf (ties away from zero).
      const float q = std::nearbyint(block[static_cast<size_t>(j)] * id);
      dst[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(q)));
    }
  }
}

// ggml-cpu/quants.c:499 ggml_vec_dot_q8_0_q8_0_generic. Each 32-element
// block is an integer dot accumulated in int, scaled by the product of the
// two f16 block scales and accumulated in f32 (not double). This is the
// bit-reference for the dot; the aarch64 vector kernel is a different
// accumulation order and is compared at ULP level in the harness.
#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif
inline float DotQ8_0(const uint8_t* a, const uint8_t* b, int64_t n) {
  const int64_t nb = n / kQ8_0Group;
  float sumf = 0.0F;
  for (int64_t ib = 0; ib < nb; ++ib) {
    const uint8_t* ba = a + ib * kQ8_0BlockBytes;
    const uint8_t* bb = b + ib * kQ8_0BlockBytes;
    int sumi = 0;
    for (int64_t j = 0; j < kQ8_0Group; ++j)
      sumi += static_cast<int8_t>(ba[2 + j]) * static_cast<int8_t>(bb[2 + j]);
    uint16_t da = 0;
    uint16_t db = 0;
    std::memcpy(&da, ba, sizeof(da));
    std::memcpy(&db, bb, sizeof(db));
    sumf += static_cast<float>(sumi) * (F32FromF16(da) * F32FromF16(db));
  }
  return sumf;
}
#if defined(__GNUC__)
#pragma GCC pop_options
#endif


// ggml/src/ggml-impl.h:521 ggml_ue4m3_to_fp32 (unsigned E4M3, bias 7), and
// ggml-cpu/quants.c:335 ggml_vec_dot_nvfp4_q8_0_generic. The NVFP4 block is
// 64 elements: four f16-scaled Q8_0 blocks share one Q8_0 activation row.
constexpr int64_t kNvfp4Group = 64;
constexpr int64_t kNvfp4BlockBytes = 36;
constexpr int64_t kNvfp4Sub = 16;

inline float Ue4m3ToF32(uint8_t x) {
  if (x == 0 || x == 0x7F) return 0.0F;
  const int exp = (x >> 3) & 0xF;
  const int man = x & 0x7;
  const float raw = exp == 0 ? std::ldexp(static_cast<float>(man), -9)
                             : std::ldexp(1.0F + static_cast<float>(man) / 8.0F, exp - 7);
  return raw * 0.5F;
}

// E2M1 nibble -> doubled value, ggml's kvalues_mxfp4 table.
inline int Mxfp4NibbleValue(uint8_t n) {
  static constexpr int8_t k[16] = {0, 1, 2, 3, 4, 6, 8, 12,
                                   0, -1, -2, -3, -4, -6, -8, -12};
  return k[n & 0xF];
}

#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif
inline float DotNvfp4Q8_0(const uint8_t* w, const uint8_t* qx, int64_t n) {
  // Transcription of the EXECUTED NEON DOTPROD ggml_vec_dot_nvfp4_q8_0
  // (ggml-cpu/arch/arm/quants.c:815-905; the pinned oracle binary
  // disassembles to tbl/sdot/addp/scvtf/fmul/fmla/faddp): two sdot chains
  // over the 16-byte lo/hi nibble vectors of qs bytes 0..15 (chain A) and
  // 16..31 (chain B) against the zip'd 16-byte q8 halves, one vpaddq folding
  // quarter groups into four sumi lanes, then four f32 lanes each holding
  // one fma per super-block, and a pairwise lane reduce. The previous scalar
  // fallback arm summed dy*d*sumi sequentially and differed by 1-ULP dust
  // (il0 moe 1713/2304 @9.5e-7). Validated bitwise 2000/2000 random draws at
  // n in {64, 512, 2304} against the live libggml-cpu.so (nvfp4probe.cpp).
  const int64_t nb = n / kNvfp4Group;
  float acc0 = 0.0F, acc1 = 0.0F, acc2 = 0.0F, acc3 = 0.0F;
  for (int64_t ib = 0; ib < nb; ++ib) {
    const uint8_t* bw = w + ib * kNvfp4BlockBytes;
    const uint8_t* qa = qx + (2 * ib) * kQ8_0BlockBytes;
    const uint8_t* qb = qx + (2 * ib + 1) * kQ8_0BlockBytes;
    const float da = F32FromF16(static_cast<uint16_t>(
        static_cast<uint16_t>(qa[0]) | static_cast<uint16_t>(qa[1] << 8)));
    const float db = F32FromF16(static_cast<uint16_t>(
        static_cast<uint16_t>(qb[0]) | static_cast<uint16_t>(qb[1] << 8)));
    const float sc[4] = {Ue4m3ToF32(bw[0]) * da, Ue4m3ToF32(bw[1]) * da,
                         Ue4m3ToF32(bw[2]) * db, Ue4m3ToF32(bw[3]) * db};
    int32_t p0[4], p1[4];
    for (int t = 0; t < 4; ++t) {
      int32_t a0 = 0, a1 = 0, b0 = 0, b1 = 0;
      for (int j = 0; j < 4; ++j) {
        const int k = 4 * t + j;
        const uint8_t bl = bw[4 + k];       // nibble byte k (chain A)
        const uint8_t bb = bw[4 + 16 + k];  // nibble byte 16+k (chain B)
        // zip1/zip2 q8 halves: q8lo = [qs 0..7 | qs 16..23], q8hi =
        // [qs 8..15 | qs 24..31] per q8 block.
        a0 += Mxfp4NibbleValue(bl & 0xF) *
              static_cast<int8_t>(qa[2 + (k < 8 ? k : k + 8)]);
        a1 += Mxfp4NibbleValue(bl >> 4) *
              static_cast<int8_t>(qa[2 + (k < 8 ? k + 8 : k + 16)]);
        b0 += Mxfp4NibbleValue(bb & 0xF) *
              static_cast<int8_t>(qb[2 + (k < 8 ? k : k + 8)]);
        b1 += Mxfp4NibbleValue(bb >> 4) *
              static_cast<int8_t>(qb[2 + (k < 8 ? k + 8 : k + 16)]);
      }
      p0[t] = a0 + a1;
      p1[t] = b0 + b1;
    }
    const int32_t sumi[4] = {p0[0] + p0[1], p0[2] + p0[3],
                             p1[0] + p1[1], p1[2] + p1[3]};
    acc0 = std::fma(static_cast<float>(sumi[0]), sc[0], acc0);
    acc1 = std::fma(static_cast<float>(sumi[1]), sc[1], acc1);
    acc2 = std::fma(static_cast<float>(sumi[2]), sc[2], acc2);
    acc3 = std::fma(static_cast<float>(sumi[3]), sc[3], acc3);
  }
  return (acc0 + acc1) + (acc2 + acc3);
}

#if defined(__GNUC__)
#pragma GCC pop_options
#endif


// ggml-cpu.c:404-408: BF16 weights take a BF16 activation (vec_dot_type
// BF16). ggml_cpu_fp32_to_bf16 rounds to nearest even with the tie going to
// the even low bit; ggml_vec_dot_bf16 widens both halves to f32 and
// accumulates in ggml_float (double on this build).
inline uint16_t F32ToBf16Bits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  const uint32_t r = u + 0x7FFFU + ((u >> 16) & 1U);
  return static_cast<uint16_t>(r >> 16);
}

inline float Bf16BitsToF32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0F;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline void QuantizeRowBf16(const float* x, int64_t n, uint16_t* out) {
  for (int64_t i = 0; i < n; ++i)
    out[static_cast<size_t>(i)] = F32ToBf16Bits(x[static_cast<size_t>(i)]);
}

inline float DotBf16(const uint16_t* w, const uint16_t* x, int64_t n) {
  double s = 0.0;
  for (int64_t i = 0; i < n; ++i)
    s += static_cast<double>(Bf16BitsToF32(w[static_cast<size_t>(i)])) *
         Bf16BitsToF32(x[static_cast<size_t>(i)]);
  return static_cast<float>(s);
}


// Q5_K experts (ggml-cpu.c:331) take Q8_K activations: 256-element blocks,
// iscale = -127/max, per-16 bsums, d = 1/iscale.
constexpr int64_t kQK8K = 256;
constexpr int64_t kQ8KBlockBytes = 292;   // f32 d + 256 i8 + 16 i16 bsums
constexpr int64_t kQ5KBlockBytes = 176;   // 2 f16 + 12 scale + 32 qh + 128 qs

#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif
inline void QuantizeRowQ8_K(const float* x, int64_t n, uint8_t* out) {
  const int64_t nb = n / kQK8K;
  for (int64_t i = 0; i < nb; ++i) {
    uint8_t* b = out + i * kQ8KBlockBytes;
    const float* v = x + i * kQK8K;
    float amax = 0.0F, max = 0.0F;
    for (int64_t j = 0; j < kQK8K; ++j) {
      const float ax = std::fabs(v[j]);
      if (ax > amax) { amax = ax; max = v[j]; }
    }
    if (amax == 0.0F) {
      std::memset(b, 0, static_cast<size_t>(kQ8KBlockBytes));
      continue;
    }
    const float iscale = -127.0F / max;
    const float d = 1.0F / iscale;
    std::memcpy(b, &d, sizeof(d));
    for (int64_t j = 0; j < kQK8K; ++j) {
      // ggml-quants.c:630 nearest_int: round-to-nearest-even via the
      // 2^23 magic-add bit trick (differs from std::nearbyint on ties).
      const float shifted = std::fma(iscale, v[j], 12582912.0F);
      int bits = 0;
      std::memcpy(&bits, &shifted, sizeof(bits));
      const int q = std::min(127, (bits & 0x007FFFFF) - 0x00400000);
      b[4 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }
    for (int64_t j = 0; j < kQK8K / 16; ++j) {
      int sum = 0;
      for (int64_t k = 0; k < 16; ++k) sum += static_cast<int8_t>(b[4 + j * 16 + k]);
      const int16_t bs = static_cast<int16_t>(sum);
      std::memcpy(b + 4 + kQK8K + j * 2, &bs, sizeof(bs));
    }
  }
}
#if defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif
inline float DotQ5_KQ8_K(const uint8_t* w, const uint8_t* qx, int64_t n) {
  const int64_t nb = n / kQK8K;
  const uint32_t kmask1 = 0x3f3f3f3fU, kmask2 = 0x0f0f0f0fU, kmask3 = 0x03030303U;
  uint32_t utmp[4] = {0, 0, 0, 0};
  const uint8_t* scales = reinterpret_cast<const uint8_t*>(&utmp[0]);
  const uint8_t* mins = reinterpret_cast<const uint8_t*>(&utmp[2]);
  int8_t aux8[kQK8K];
  int16_t aux16[8];
  float sums[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  int32_t aux32[8];
  float sumf = 0.0F;
  for (int64_t i = 0; i < nb; ++i) {
    const uint8_t* bw = w + i * kQ5KBlockBytes;
    const uint8_t* bq = qx + i * kQ8KBlockBytes;
    const uint8_t* q4 = bw + 48;   // block_q5_K: d,dmin,scales(12),qh(32),qs(128)
    const uint8_t* hm = bw + 16;
    const int8_t* q8 = reinterpret_cast<const int8_t*>(bq + 4);
    std::memset(aux32, 0, sizeof(aux32));
    int8_t* a = aux8;
    uint8_t m = 1;
    for (int j = 0; j < 4; ++j) {
      for (int l = 0; l < 32; ++l) a[l] = static_cast<int8_t>(q4[l] & 0xF);
      for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m) ? 16 : 0;
      a += 32; m <<= 1;
      for (int l = 0; l < 32; ++l) a[l] = static_cast<int8_t>(q4[l] >> 4);
      for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m) ? 16 : 0;
      a += 32; m <<= 1;
      q4 += 32;
    }
    std::memcpy(utmp, bw + 4, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
    int sumi = 0;
    for (int j = 0; j < 16; ++j) {
      int16_t bs = 0;
      std::memcpy(&bs, bq + 4 + kQK8K + j * 2, sizeof(bs));
      sumi += bs * mins[j / 2];
    }
    a = aux8;
    int is = 0;
    for (int j = 0; j < 8; ++j) {
      const int32_t scale = scales[is++];
      for (int rep = 0; rep < 4; ++rep) {
        for (int l = 0; l < 8; ++l) aux16[l] = static_cast<int16_t>(q8[l] * a[l]);
        for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
        q8 += 8; a += 8;
      }
    }
    uint16_t dh = 0, dmh = 0;
    std::memcpy(&dh, bw, sizeof(dh));
    std::memcpy(&dmh, bw + 2, sizeof(dmh));
    float yd = 0.0F;
    std::memcpy(&yd, bq, sizeof(yd));
    const float d = F32FromF16(dh) * yd;
    const float dmin = F32FromF16(dmh) * yd;
    for (int l = 0; l < 8; ++l)
      sums[l] = std::fma(d, static_cast<float>(aux32[l]), sums[l]);
    sumf = std::fma(-dmin, static_cast<float>(sumi), sumf);
  }
  for (int l = 0; l < 8; ++l) sumf += sums[l];
  return sumf;
}
#if defined(__GNUC__)
#pragma GCC pop_options
#endif

}  // namespace inkling2_dots
}  // namespace vllm
