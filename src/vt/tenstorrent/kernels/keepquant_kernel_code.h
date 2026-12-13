// SPDX-License-Identifier: Apache-2.0
//
// KEEPQUANT W4b (#3031): the quantized-domain keep-quant dot and the Q8
// activation quantization for the TT int8-dot device kernel, as ONE source
// shared by the device kernel (compiled by tt-metal's RISC toolchain, where
// `float` is soft-float IEEE with the same `-ffp-contract=off` semantics the
// CPU ports compile with) and by the host-side review against the CPU ports
// it must mirror bit-exactly:
//
//   quantize_row_q8_K_ref  cpu_quant_act.cpp:88  (ggml-quants.c:2696)
//   quantize_row_q8_0_ref  cpu_quant_act.cpp:47  (ggml-quants.c:~478)
//   vec_dot_q4_K_q8_K      cpu_quant_dot.cpp:285 (quants.c:645)
//   vec_dot_q5_K_q8_K      cpu_quant_dot.cpp:367 (quants.c:720)
//   vec_dot_q6_K_q8_K      cpu_quant_dot.cpp:457 (quants.c:800)
//   vec_dot_q8_0_q8_0      cpu_quant_dot.cpp:~170 (quants.c:400)
//   vec_dot_iq3_xxs_q8_K   cpu_quant_dot.cpp:622 (quants.c:999)
//   vec_dot_iq2_xxs_q8_K   cpu_quant_dot.cpp:577 (quants.c:855)
//   vec_dot_iq2_xs_q8_K    cpu_quant_dot.cpp:938 (quants.c:948)
//   vec_dot_iq2_s_q8_K     cpu_quant_dot.cpp:899 (quants.c:947)
//   vec_dot_iq3_s_q8_K     cpu_quant_dot.cpp (quants.c:1094)
//   vec_dot_iq4_xs_q8_K    cpu_quant_dot.cpp:1000 (quants.c:1283)
//   vec_dot_q3_K_q8_K      cpu_quant_dot.cpp:202 (quants.c:566)
//
// The accumulation ORDER inside every routine is the ported order, because
// the whole point of the lever is bit-exactness against it: per block 8
// int32 lanes (each <= 2^24 by upstream design, so exactly f32-
// representable), a per-lane f32 mul-then-add across blocks, the min
// correction interleaved per block, and the lane sum LAST in ascending lane
// order. The arithmetic is written in that order; the code claims no more
// than the build actually delivers.
//
// The bit-exactness is carried by ONE device build hazard: tt-metal compiles
// ALL device kernels with -ffast-math (tt_metal/hw/CMakeLists.txt:311), and
// its -freciprocal-math rewrites the q8_K quantizer's two divisions —
// `iscale = -127.0f / max` and the `1.0f / iscale` stored as the block's d —
// into algebraic reciprocal-multiply against a compile-time-rounded
// constant, which changes the y payload and with it every dot that consumes
// the row (legs A7/A14, ~1 ulp). The defense is provenance hiding: `iscale`
// is a `volatile float`, so its defining division is invisible to the
// algebraic passes and both divisions execute as written. The cross-check
// that pinned the mechanism: strict-y + ANY dot build = oracle bits, fast-y
// + ANY dot build = the 1-ulp-off bits — the dot's own build flags were
// irrelevant, and legA21 proved the dot-side volatile accumulators changed
// nothing bit-for-bit, so the dots carry none. The q8_0 divisions
// (amax/127.0f, 1.0f/d) stay as written: the q8_0 arm matches the oracle on
// device today; revisit only on evidence.
//
// All multi-byte loads/stores are explicit little-endian: the packed GGUF
// blocks, the staged i32 words, and the device DRAM/L1 are little-endian.

#pragma once

#include <cstdint>

#include "iq2_tables.h"
#include "iq3s_tables.h"
#include "iq4xs_tables.h"
#include "iq3xxs_tables.h"
#include "iq1s_tables.h"

// ---- little-endian loads --------------------------------------------------

static inline uint16_t kq_load16(const uint8_t* p) {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                               static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8));
}

static inline uint32_t kq_load32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

static inline void kq_store32(uint8_t* p, uint32_t v) {
  p[0] = static_cast<uint8_t>(v);
  p[1] = static_cast<uint8_t>(v >> 8);
  p[2] = static_cast<uint8_t>(v >> 16);
  p[3] = static_cast<uint8_t>(v >> 24);
}

static inline void kq_store16(uint8_t* p, uint16_t v) {
  p[0] = static_cast<uint8_t>(v);
  p[1] = static_cast<uint8_t>(v >> 8);
}

// ---- exact f32 <-> f16 bit conversions -------------------------------------
// Exact IEEE conversions in integer arithmetic: the device soft-float has no
// conversion instructions to diverge from, and the host reviewer can compare
// against the hardware's cvt directly.

static inline float kq_f16_bits_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t man = h & 0x3FFu;
  uint32_t bits;
  if (exp == 0) {
    if (man == 0) {
      bits = sign;  // +/-0
    } else {
      // Subnormal f16: value = man * 2^-24. Shift the MSB to bit 10, then
      // value = 1.m x 2^(-14-shifts), so the f32 exponent field is
      // (-14 - shifts) + 127 = 113 - shifts.
      uint32_t m = man;
      int32_t shifts = 0;
      while (!(m & 0x400u)) {
        m <<= 1;
        shifts++;
      }
      m &= 0x3FFu;
      bits = sign | (static_cast<uint32_t>(113 - shifts) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (man << 13);  // inf / nan
  } else {
    bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
  }
  float f;
  __builtin_memcpy(&f, &bits, 4);
  return f;
}

// Round-to-nearest-even f32 -> f16. All input classes handled (the q8_0
// activation scale d = amax/127 can be tiny or huge).
static inline uint16_t kq_f32_to_f16_bits(float f) {
  uint32_t x;
  __builtin_memcpy(&x, &f, 4);
  const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
  const uint32_t exp = (x >> 23) & 0xFFu;
  const uint32_t man = x & 0x7FFFFFu;
  if (exp == 0xFF) {  // inf / nan
    return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x200u : 0u));
  }
  int32_t e = static_cast<int32_t>(exp) - 127 + 15;  // unbiased+15
  if (e >= 0x1F) {
    return static_cast<uint16_t>(sign | 0x7C00u);  // overflow -> inf
  }
  if (e <= 0) {
    if (e < -10) {
      return sign;  // underflow -> +/-0
    }
    // Subnormal: keep the implicit bit, round to nearest even on the 13
    // dropped bits.
    const uint32_t m = man | 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - e);
    uint32_t r = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (r & 1u))) r++;
    return static_cast<uint16_t>(sign | r);
  }
  uint32_t r = man >> 13;
  const uint32_t rem = man & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) r++;
  if (r == 0x400u) {  // mantissa carry
    r = 0;
    e++;
    if (e >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00u);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | r);
}

// ---- NearestInt (cpu_quant_act.cpp:42) --------------------------------------
// The magic-constant round-half-to-even. One f32 add (RNE by the add's own
// rounding) then a bit extract; valid while |fval| <= 4194303 — the callers
// keep the values inside that window.
static inline int kq_nearest_int(float fval) {
  float val = fval + 12582912.0f;
  int32_t i;
  __builtin_memcpy(&i, &val, 4);
  return static_cast<int>((i & 0x007fffff) - 0x00400000);
}

// roundf (round-half-away) for the q8_0 quantizer. The quant values satisfy
// |x| <= ~128, where x +/- 0.5f is exact, so truncation of x+/-0.5f IS
// roundf; kept as the named helper so the domain assumption lives with the
// code.
static inline float kq_roundf(float x) {
  return (x >= 0.0f) ? static_cast<float>(static_cast<int32_t>(x + 0.5f))
                     : static_cast<float>(static_cast<int32_t>(x - 0.5f));
}

// ---- row byte geometry -----------------------------------------------------
// q8_K row: nb * 292B blocks {f32 d; i8 qs[256]; i16 bsums[16]}.
// q8_0 row: n32 * 34B blocks {f16 d; i8 qs[32]}.
static inline uint32_t kq_q8_k_row_bytes(uint32_t K) { return (K / 256) * 292u; }
static inline uint32_t kq_q8_0_row_bytes(uint32_t K) { return (K / 32) * 34u; }

// ---- activation quantizers --------------------------------------------------

// cpu_quant_act.cpp:88 quantize_row_q8_K. x is K little-endian f32 values;
// y receives kq_q8_k_row_bytes(K) bytes.
static inline void kq_quantize_row_q8_K(const uint8_t* x, uint8_t* y, uint32_t K) {
  const uint32_t nb = K / 256;
  for (uint32_t i = 0; i < nb; ++i, x += 256 * 4, y += 292) {
    const float* xf = reinterpret_cast<const float*>(x);
    float amax = 0.0f;
    float max = 0.0f;
    for (uint32_t j = 0; j < 256; ++j) {
      // Upstream's fabs via integer sign clear (bit-exact, no fabsf call).
      uint32_t xb;
      __builtin_memcpy(&xb, &xf[j], 4);
      const float av = __builtin_bit_cast(float, xb & 0x7FFFFFFFu);
      if (av > amax) {
        amax = av;
        max = xf[j];
      }
    }
    kq_store32(y + 0, 0);  // d
    if (amax == 0.0f) {
      for (uint32_t j = 0; j < 256; ++j) y[4 + j] = 0;
      for (uint32_t j = 0; j < 32; ++j) y[260 + j] = 0;
      continue;
    }
    // fast-math: volatile hides the division's provenance — without it
    // -freciprocal-math rewrote `1.0f / iscale` into `max * (1/-127.0f)`
    // (constant reciprocal, rounded at compile time) and folded iscale's
    // own rounding away in `iscale * xf[j]`; the payload drifted by ~1 ulp
    // and the dot followed (legs A7/A14/A21).
    volatile float iscale = -127.0f / max;
    for (uint32_t j = 0; j < 256; ++j) {
      volatile float xq = iscale * xf[j];  // fast-math: keep mul+round un-fused
      const int v = kq_nearest_int(xq);
      y[4 + j] = static_cast<uint8_t>(v < 127 ? v : 127);
    }
    for (uint32_t j = 0; j < 16; ++j) {
      int32_t sum = 0;
      for (uint32_t l = 0; l < 16; ++l) sum += static_cast<int8_t>(y[4 + j * 16 + l]);
      kq_store16(y + 260 + j * 2, static_cast<uint16_t>(static_cast<int16_t>(sum)));
    }
    kq_store32(y + 0, __builtin_bit_cast(uint32_t, 1.0f / iscale));
  }
}

// cpu_quant_act.cpp:47 quantize_row_q8_0. y receives kq_q8_0_row_bytes(K)
// bytes; d is stored f16 (the f16 rounding is part of the encoding — the
// vec_dot widens it back).
static inline void kq_quantize_row_q8_0(const uint8_t* x, uint8_t* y, uint32_t K) {
  const uint32_t nb = K / 32;
  for (uint32_t i = 0; i < nb; ++i, x += 32 * 4, y += 34) {
    const float* xf = reinterpret_cast<const float*>(x);
    float amax = 0.0f;
    for (uint32_t j = 0; j < 32; ++j) {
      uint32_t xb;
      __builtin_memcpy(&xb, &xf[j], 4);
      const float av = __builtin_bit_cast(float, xb & 0x7FFFFFFFu);
      amax = amax > av ? amax : av;
    }
    const float d = amax / 127.0f;
    const float id = d ? 1.0f / d : 0.0f;
    kq_store16(y + 0, kq_f32_to_f16_bits(d));
    for (uint32_t j = 0; j < 32; ++j) {
      volatile float x0 = xf[j] * id;  // fast-math: keep mul+round un-fused
      y[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(kq_roundf(x0)));
    }
  }
}

// ---- the dots ---------------------------------------------------------------
// xblock points at ONE packed weight block in the staged i32-words byte form
// (the block's bytes are the little-endian byte lanes of its wpb words — see
// EnsureKeepQuantWords — with the same layout BlockQ4_K/BlockQ5_K/BlockQ6_K/
// BlockQ8_0 have host-side, padded to wpb*4); yrow points at the activation
// row's FIRST block; nb blocks are consumed from both, the x stride being
// block_word_bytes (wpb*4) and the y stride the activation block size.

// cpu_quant_dot.cpp:285 (quants.c:645). Q4_K block: {f16 d; f16 dmin;
// u8 scales[12]; u8 qs[128]} = 144B.
static inline float kq_vec_dot_q4_K_q8_K(const uint8_t* xblock,
                                         uint32_t block_word_bytes,
                                         const uint8_t* yrow, uint32_t nb) {
  float sums[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float sumf = 0.0f;
  int8_t aux8[256];
  for (uint32_t i = 0; i < nb; ++i, xblock += block_word_bytes, yrow += 292) {
    const uint8_t* q4 = xblock + 16;
    const int8_t* q8 = reinterpret_cast<const int8_t*>(yrow + 4);
    const float yd = __builtin_bit_cast(float, kq_load32(yrow));
    for (uint32_t j = 0; j < 4; ++j) {
      for (uint32_t l = 0; l < 32; ++l)
        aux8[j * 64 + l] = static_cast<int8_t>(q4[j * 32 + l] & 0xF);
      for (uint32_t l = 0; l < 32; ++l)
        aux8[j * 64 + 32 + l] = static_cast<int8_t>(q4[j * 32 + l] >> 4);
    }
    uint32_t utmp[4];
    utmp[0] = kq_load32(xblock + 4);
    utmp[1] = kq_load32(xblock + 8);
    utmp[2] = kq_load32(xblock + 12);
    utmp[3] = ((utmp[2] >> 4) & 0x0f0f0f0fu) | (((utmp[1] >> 6) & 0x03030303u) << 4);
    const uint32_t uaux = utmp[1] & 0x3f3f3f3fu;
    utmp[1] = (utmp[2] & 0x0f0f0f0fu) | (((utmp[0] >> 6) & 0x03030303u) << 4);
    utmp[2] = uaux;
    utmp[0] &= 0x3f3f3f3fu;
    const uint8_t* scales = reinterpret_cast<const uint8_t*>(&utmp[0]);
    const uint8_t* mins = reinterpret_cast<const uint8_t*>(&utmp[2]);
    int32_t sumi = 0;
    for (uint32_t j = 0; j < 16; ++j) {
      int16_t bs;
      __builtin_memcpy(&bs, yrow + 260 + j * 2, 2);
      sumi += bs * mins[j / 2];
    }
    int32_t aux32[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int8_t* a = aux8;
    const int8_t* q8p = q8;
    uint32_t is = 0;
    for (uint32_t j = 0; j < 8; ++j) {
      const int32_t scale = static_cast<int32_t>(scales[is++]);
      for (uint32_t rep = 0; rep < 4; ++rep) {
        for (uint32_t l = 0; l < 8; ++l) {
          const int16_t p = static_cast<int16_t>(q8p[l] * a[l]);
          aux32[l] += scale * p;
        }
        q8p += 8;
        a += 8;
      }
    }
    const float d = kq_f16_bits_to_f32(kq_load16(xblock)) * yd;
    for (uint32_t l = 0; l < 8; ++l) {
      // mul-then-add as written (the ported order; see the file header).
      const float prod = d * static_cast<float>(aux32[l]);
      sums[l] = sums[l] + prod;
    }
    const float dmin = kq_f16_bits_to_f32(kq_load16(xblock + 2)) * yd;
    const float corr = dmin * static_cast<float>(sumi);
    sumf = sumf - corr;
  }
  float s = sumf;
  for (uint32_t l = 0; l < 8; ++l) s = s + sums[l];
  return s;
}

// cpu_quant_dot.cpp:367 (quants.c:720). Q5_K block: {f16 d; f16 dmin;
// u8 scales[12]; u8 qh[32]; u8 qs[128]} = 176B.
static inline float kq_vec_dot_q5_K_q8_K(const uint8_t* xblock,
                                         uint32_t block_word_bytes,
                                         const uint8_t* yrow, uint32_t nb) {
  float sums[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float sumf = 0.0f;
  int8_t aux8[256];
  for (uint32_t i = 0; i < nb; ++i, xblock += block_word_bytes, yrow += 292) {
    const uint8_t* q4 = xblock + 48;
    const uint8_t* hm = xblock + 16;
    const int8_t* q8 = reinterpret_cast<const int8_t*>(yrow + 4);
    const float yd = __builtin_bit_cast(float, kq_load32(yrow));
    uint8_t m = 1;
    for (uint32_t j = 0; j < 4; ++j) {
      for (uint32_t l = 0; l < 32; ++l)
        aux8[j * 64 + l] = static_cast<int8_t>(q4[l] & 0xF);
      for (uint32_t l = 0; l < 32; ++l)
        aux8[j * 64 + l] =
            static_cast<int8_t>(aux8[j * 64 + l] + ((hm[l] & m) ? 16 : 0));
      m = static_cast<uint8_t>(m << 1);
      for (uint32_t l = 0; l < 32; ++l)
        aux8[j * 64 + 32 + l] = static_cast<int8_t>(q4[l] >> 4);
      for (uint32_t l = 0; l < 32; ++l)
        aux8[j * 64 + 32 + l] =
            static_cast<int8_t>(aux8[j * 64 + 32 + l] + ((hm[l] & m) ? 16 : 0));
      m = static_cast<uint8_t>(m << 1);
      q4 += 32;
    }
    uint32_t utmp[4];
    utmp[0] = kq_load32(xblock + 4);
    utmp[1] = kq_load32(xblock + 8);
    utmp[2] = kq_load32(xblock + 12);
    utmp[3] = ((utmp[2] >> 4) & 0x0f0f0f0fu) | (((utmp[1] >> 6) & 0x03030303u) << 4);
    const uint32_t uaux = utmp[1] & 0x3f3f3f3fu;
    utmp[1] = (utmp[2] & 0x0f0f0f0fu) | (((utmp[0] >> 6) & 0x03030303u) << 4);
    utmp[2] = uaux;
    utmp[0] &= 0x3f3f3f3fu;
    const uint8_t* scales = reinterpret_cast<const uint8_t*>(&utmp[0]);
    const uint8_t* mins = reinterpret_cast<const uint8_t*>(&utmp[2]);
    int32_t sumi = 0;
    for (uint32_t j = 0; j < 16; ++j) {
      int16_t bs;
      __builtin_memcpy(&bs, yrow + 260 + j * 2, 2);
      sumi += bs * mins[j / 2];
    }
    int32_t aux32[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int8_t* a = aux8;
    const int8_t* q8p = q8;
    uint32_t is = 0;
    for (uint32_t j = 0; j < 8; ++j) {
      const int32_t scale = static_cast<int32_t>(scales[is++]);
      for (uint32_t rep = 0; rep < 4; ++rep) {
        for (uint32_t l = 0; l < 8; ++l) {
          const int16_t p = static_cast<int16_t>(q8p[l] * a[l]);
          aux32[l] += scale * p;
        }
        q8p += 8;
        a += 8;
      }
    }
    const float d = kq_f16_bits_to_f32(kq_load16(xblock)) * yd;
    for (uint32_t l = 0; l < 8; ++l) {
      // mul-then-add as written (the ported order; see the file header).
      const float prod = d * static_cast<float>(aux32[l]);
      sums[l] = sums[l] + prod;
    }
    const float dmin = kq_f16_bits_to_f32(kq_load16(xblock + 2)) * yd;
    const float corr = dmin * static_cast<float>(sumi);
    sumf = sumf - corr;
  }
  float s = sumf;
  for (uint32_t l = 0; l < 8; ++l) s = s + sums[l];
  return s;
}

// cpu_quant_dot.cpp:457 (quants.c:800). Q6_K block: {u8 ql[128]; u8 qh[64];
// i8 scales[16]; f16 d} = 210B. No min term; the -32 bias is baked in.
static inline float kq_vec_dot_q6_K_q8_K(const uint8_t* xblock,
                                         uint32_t block_word_bytes,
                                         const uint8_t* yrow, uint32_t nb) {
  float sums[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float sumf = 0.0f;
  for (uint32_t i = 0; i < nb; ++i, xblock += block_word_bytes, yrow += 292) {
    const int8_t* q8 = reinterpret_cast<const int8_t*>(yrow + 4);
    const float yd = __builtin_bit_cast(float, kq_load32(yrow));
    // The aux32 lanes, held in registers instead of a stack array: the
    // reference fills aux8[256] first and then cycles eight accumulators
    // through memory, so every MAC pays one load and one store.
    //
    // Equivalent by construction: position p = j + l + 32*Q (j in {0,128},
    // l in 0..31, Q in 0..3) belongs to lane p % 8 == l % 8 and consumes
    // scale index p >> 4 == ((j + l) >> 4) + 2*Q. Each term is
    // scale * (q8[p] * aux8[p]), the int32 sum is exact (each lane stays
    // under 2^24 upstream), and the int16 product truncation is exact for
    // every possible input (|q8| <= 128, |aux8| <= 32 -> |product| <= 4096),
    // so the set of terms per lane is unchanged and no bit moves.
    int32_t aux32[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t j = 0; j < 256; j += 128) {
      const uint8_t* q4 = xblock + (j >> 1);
      const uint8_t* qh = xblock + 128 + (j >> 2);
      const int8_t* yq = q8 + j;
      for (uint32_t l0 = 0; l0 < 32; l0 += 8) {
        // sbase is constant across the eight lanes (l0 is a multiple of 8 and
        // j of 128), so the four scale bytes load once per group.
        const uint32_t sbase = 192 + ((j + l0) >> 4);
        const int32_t s0 = static_cast<int32_t>(static_cast<int8_t>(xblock[sbase]));
        const int32_t s1 = static_cast<int32_t>(static_cast<int8_t>(xblock[sbase + 2]));
        const int32_t s2 = static_cast<int32_t>(static_cast<int8_t>(xblock[sbase + 4]));
        const int32_t s3 = static_cast<int32_t>(static_cast<int8_t>(xblock[sbase + 6]));
#pragma GCC unroll 8
        for (uint32_t m = 0; m < 8; ++m) {
          const uint32_t l = l0 + m;
          const int32_t hb = qh[l];
          const int32_t qa = q4[l];
          const int32_t qb = q4[l + 32];
          const int32_t v0 = static_cast<int32_t>((qa & 0xF) | ((hb & 3) << 4)) - 32;
          const int32_t v1 = static_cast<int32_t>((qb & 0xF) | (((hb >> 2) & 3) << 4)) - 32;
          const int32_t v2 = static_cast<int32_t>((qa >> 4) | (((hb >> 4) & 3) << 4)) - 32;
          const int32_t v3 = static_cast<int32_t>((qb >> 4) | (((hb >> 6) & 3) << 4)) - 32;
          const int8_t* q = yq + l;
          aux32[m] += s0 * (q[0] * v0);
          aux32[m] += s1 * (q[32] * v1);
          aux32[m] += s2 * (q[64] * v2);
          aux32[m] += s3 * (q[96] * v3);
        }
      }
    }
    const float d = kq_f16_bits_to_f32(kq_load16(xblock + 208)) * yd;
    for (uint32_t l = 0; l < 8; ++l) {
      const float prod = d * static_cast<float>(aux32[l]);
      sums[l] = sums[l] + prod;
    }
  }
  float s = sumf;
  for (uint32_t l = 0; l < 8; ++l) s = s + sums[l];
  return s;
}

// cpu_quant_dot.cpp ~170 (quants.c:400). Q8_0 x Q8_0: {f16 d; i8 qs[32]}
// = 34B activation blocks; sumi per block, then ONE f32 mul-add per block —
// note the CPU's parenthesization: sumi * (dx * dy), the d product FIRST.
static inline float kq_vec_dot_q8_0_q8_0(const uint8_t* xblock,
                                         uint32_t block_word_bytes,
                                         const uint8_t* yrow, uint32_t nb) {
  float sumf = 0.0f;
  for (uint32_t i = 0; i < nb; ++i, xblock += block_word_bytes, yrow += 34) {
    int32_t sumi = 0;
    for (uint32_t j = 0; j < 32; ++j) {
      sumi += static_cast<int8_t>(xblock[2 + j]) * static_cast<int8_t>(yrow[2 + j]);
    }
    const float dx = kq_f16_bits_to_f32(kq_load16(xblock));
    const float dy = kq_f16_bits_to_f32(kq_load16(yrow));
    const float prod = static_cast<float>(sumi) * (dx * dy);
    sumf = sumf + prod;
  }
  return sumf;
}

// cpu_quant_dot.cpp:622 (quants.c:999, ggml_vec_dot_iq3_xxs_q8_K_generic).
// IQ3_XXS block: {f16 d; u8 qs[96]} = 98B — qs[0..63] grid-index bytes (one
// full byte indexes kIq3xxsGrid[256], a u32 codebook read four bytes at a
// time), qs[64..71] the per-32-element sub-block scale+sign u32s (4-bit
// scale in the top nibble: ls = 2*(aux32>>28)+1; four 7-bit kKsignsIq2xs
// selectors in bits 0..27). The int32 accumulation order is the CPU's:
// per sub-block sumi over the four lanes (grid1[j] sign-paired with q8[j],
// grid2[j] with q8[j+4], j ascending), folded by ls into bsum, one
// d * bsum f32 mul-add per block, the 0.25f grid-magnitude fold LAST. No
// divisions, so the file's reciprocal hazard does not arise; the decoder
// reads only the true 98 block bytes — the staging pad is never touched.
static inline float kq_vec_dot_iq3_xxs_q8_K(const uint8_t* xblock,
                                           uint32_t block_word_bytes,
                                           const uint8_t* yrow, uint32_t nb) {
  float sumf = 0.0f;
  for (uint32_t i = 0; i < nb; ++i, xblock += block_word_bytes, yrow += 292) {
   const float yd = __builtin_bit_cast(float, kq_load32(yrow));
   const float d = kq_f16_bits_to_f32(kq_load16(xblock)) * yd;
   const uint8_t* q3 = xblock + 2;
   const uint8_t* gas = xblock + 2 + 64;
   const int8_t* q8 = reinterpret_cast<const int8_t*>(yrow + 4);
   int32_t bsum = 0;
   for (uint32_t ib32 = 0; ib32 < 8; ++ib32) {
     const uint32_t aux32 = kq_load32(gas);
     gas += 4;
     const int32_t ls = static_cast<int32_t>(2u * (aux32 >> 28) + 1u);
     int32_t sumi = 0;
     for (uint32_t l = 0; l < 4; ++l) {
       const uint8_t* grid1 =
           reinterpret_cast<const uint8_t*>(&kIq3xxsGrid[q3[2 * l + 0]]);
       const uint8_t* grid2 =
           reinterpret_cast<const uint8_t*>(&kIq3xxsGrid[q3[2 * l + 1]]);
       const uint8_t signs = kKsignsIq2xs[(aux32 >> (7 * l)) & 127];
       for (uint32_t j = 0; j < 4; ++j) {
         sumi += grid1[j] * q8[j + 0] * ((signs & kKmaskIq2xs[j + 0]) ? -1 : 1);
         sumi += grid2[j] * q8[j + 4] * ((signs & kKmaskIq2xs[j + 4]) ? -1 : 1);
       }
       q8 += 8;
     }
     q3 += 8;
     bsum += sumi * ls;
   }
   sumf = sumf + d * static_cast<float>(bsum);
  }
  return 0.25f * sumf;
}

// cpu_quant_dot.cpp IQ3_S arm (quants.c:1094 — ggml_vec_dot_iq3_s_q8_K_generic;
// the dequant twin dequantize_row_iq3_s is ggml-quants.c:2607). IQ3_S is the
// IQ3_XXS cousin above with the scale+sign data split into their own arrays:
// block_iq3_s = { f16 d; u8 qs[64]; u8 qh[8]; u8 signs[32]; u8 scales[4] } =
// 110 B — qs[0..63] the 8-bit half of each 9-bit kIq3sGrid[512] index (the
// high bit spliced from qh: `(qh[b] << (8-2l)) & 256` / `(qh[b] << (7-2l)) &
// 256` for lane l of pair member b), qh one byte per sub-block PAIR, signs
// one 8-bit kKsignsIq2xs selector per lane, scales two 4-bit scale nibbles
// per byte (ls = 2*nibble + 1, one per 32-sub-block). The int32 accumulation
// order is the CPU's: per sub-block sumi over the four lanes (grid1[j]
// sign-paired with q8[j], grid2[j] with q8[j+4], j ascending), folded by ls
// into bsum (ls1 and ls2 folded SEPARATELY within each pair, the upstream
// order), one d * bsum f32 mul-add per block. NO final grid-magnitude fold
// (unlike IQ3_XXS's 0.25f — IQ3_S stores nothing implicit). No divisions, so
// the file's reciprocal hazard does not arise; the decoder reads only the
// true 110 block bytes — the staging pad is never touched.
static inline float kq_vec_dot_iq3_s_q8_K(const uint8_t* xblock,
                                          uint32_t block_word_bytes,
                                          const uint8_t* yrow, uint32_t nb) {
  float sumf = 0.0f;
  for (uint32_t i = 0; i < nb; ++i, xblock += block_word_bytes, yrow += 292) {
    const float yd = __builtin_bit_cast(float, kq_load32(yrow));
    const float d = kq_f16_bits_to_f32(kq_load16(xblock)) * yd;
    const uint8_t* qs = xblock + 2;
    const uint8_t* qh = xblock + 2 + 64;
    const uint8_t* signs = xblock + 2 + 64 + 8;
    const uint8_t* scales = xblock + 2 + 64 + 8 + 32;
    const int8_t* q8 = reinterpret_cast<const int8_t*>(yrow + 4);
    int32_t bsum = 0;
    for (uint32_t ib32 = 0; ib32 < 8; ib32 += 2) {
      const uint32_t ls1 = 2u * (scales[ib32 / 2] & 0xf) + 1u;
      const uint32_t ls2 = 2u * (scales[ib32 / 2] >> 4) + 1u;
      int32_t sumi = 0;
      for (uint32_t l = 0; l < 4; ++l) {
        const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(
            &kIq3sGrid[qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)]);
        const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(
            &kIq3sGrid[qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)]);
        const uint8_t sign = signs[l];
        for (uint32_t j = 0; j < 4; ++j) {
          sumi += grid1[j] * q8[j + 0] * ((sign & kKmaskIq2xs[j + 0]) ? -1 : 1);
          sumi += grid2[j] * q8[j + 4] * ((sign & kKmaskIq2xs[j + 4]) ? -1 : 1);
        }
        q8 += 8;
      }
      qs += 8;
      signs += 4;
      bsum += static_cast<int32_t>(sumi * ls1);
      sumi = 0;
      for (uint32_t l = 0; l < 4; ++l) {
        const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(
            &kIq3sGrid[qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)]);
        const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(
            &kIq3sGrid[qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)]);
        const uint8_t sign = signs[l];
        for (uint32_t j = 0; j < 4; ++j) {
          sumi += grid1[j] * q8[j + 0] * ((sign & kKmaskIq2xs[j + 0]) ? -1 : 1);
          sumi += grid2[j] * q8[j + 4] * ((sign & kKmaskIq2xs[j + 4]) ? -1 : 1);
        }
        q8 += 8;
      }
      qs += 8;
      signs += 4;
      bsum += static_cast<int32_t>(sumi * ls2);
      qh += 2;
    }
    sumf = sumf + d * static_cast<float>(bsum);
  }
  return sumf;
}

// cpu_quant_dot.cpp IQ4_XS arm (quants.c:1283 — ggml_vec_dot_iq4_xs_q8_K_generic;
// the dequant twin dequantize_row_iq4_xs is ggml-quants.c:2743). block_iq4_xs
// = { f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128] } = 136 B staged as
// 48 words (the staged word grid pads the row to 192 B, the same 64-B-
// multiple geometry the other registered encodings stage; the decoder reads
// only the first 136 bytes). scales_l is FOUR bytes (QK_K/64 = 4 — one byte
// per sub-block PAIR, 4 pairs over 8 sub-blocks) and qs starts at byte 8.
// qs bytes are pairs of kvalues_iq4nl[16] indices (low
// nibble first, the SAME codebook as IQ4_NL — the nibble is an index, not a
// quant), and the 6-bit sub-block scale is a SPLICE: ls = 4-bit scales_l[ib/2]
// nibble (low for the even sub-block of each pair, high for the odd) with two
// bits of scales_h shifted in at bits 4-5; the scale is an offset encoding,
// dl = d4d8 * (ls - 32), d4d8 = d * yd folded ONCE per 256-elem block. The
// int32 accumulation order is the CPU's: per sub-block pair, sumi1 over the
// 16 low nibbles against q8[0..15] and sumi2 over the 16 high nibbles against
// q8[16..31], folded as sumf += d1 * (sumi1 + sumi2) per sub-block (d1/d2
// SEPARATE per sub-block, the upstream order — no bsum consolidation). Each
// per-lane int32 accumulator stays <= 2^24 (|q8|<=128, |kvalues|<=127, 16
// lanes => 260096), so the P==1 f32 dot per output element on the SFPU is
// f32-exact — the same floor the existing IQ/k decodes ride. No divisions, so
// the file's reciprocal hazard does not arise; the decoder reads only the
// true 136 block bytes — the staged pad (bytes 136..191) is never touched.
static inline float kq_vec_dot_iq4_xs_q8_K(const uint8_t* xblock,
                                           uint32_t block_word_bytes,
                                           const uint8_t* yrow, uint32_t nb) {
  float sumf = 0.0f;
  for (uint32_t i = 0; i < nb; ++i, xblock += block_word_bytes, yrow += 292) {
    const float yd = __builtin_bit_cast(float, kq_load32(yrow));
    const float d4d8 = kq_f16_bits_to_f32(kq_load16(xblock)) * yd;
    uint32_t h = kq_load16(xblock + 2);
    const uint8_t* scales_l = xblock + 4;
    const uint8_t* qs = xblock + 8;
    const int8_t* q8 = reinterpret_cast<const int8_t*>(yrow + 4);
    for (uint32_t ib = 0; ib < 8; ib += 2) {
      const uint32_t ls1 = (scales_l[ib / 2] & 0xf) | ((h << 4) & 0x30);
      const uint32_t ls2 = (scales_l[ib / 2] >> 4) | ((h << 2) & 0x30);
      h >>= 4;
      const float d1 = d4d8 * (static_cast<int32_t>(ls1) - 32);
      const float d2 = d4d8 * (static_cast<int32_t>(ls2) - 32);
      int32_t sumi1 = 0;
      int32_t sumi2 = 0;
      for (uint32_t j = 0; j < 16; ++j) {
        sumi1 += q8[j + 0] * kValuesIq4nl[qs[j] & 0xf];
        sumi2 += q8[j + 16] * kValuesIq4nl[qs[j] >> 4];
      }
      sumf = sumf + d1 * static_cast<float>(sumi1 + sumi2);
      qs += 16;
      q8 += 32;
      sumi1 = 0;
      sumi2 = 0;
      for (uint32_t j = 0; j < 16; ++j) {
        sumi1 += q8[j + 0] * kValuesIq4nl[qs[j] & 0xf];
        sumi2 += q8[j + 16] * kValuesIq4nl[qs[j] >> 4];
      }
      sumf = sumf + d2 * static_cast<float>(sumi1 + sumi2);
      qs += 16;
      q8 += 32;
    }
  }
  return sumf;
}

// quants.c:855 — ggml_vec_dot_iq2_xxs_q8_K_generic. Codebook dot: the block
// is { f16 d; u16 qs[32] } (66 B), the u16s read as 8 u32 PAIRS per
// sub-block: the pair's low u32 bytes are four grid indices into
// kIq2xxsGrid[256] (u64 ternary entries), the second u32's top nibble the
// 4-bit scale (ls = 2*(>>28)+1) and bits 0..27 four 7-bit kKsignsIq2xs
// selectors. Same int32 accumulation order as IQ3_XXS; the 0.125f fold LAST.
// No divisions.
static inline float kq_vec_dot_iq2_xxs_q8_K(const uint8_t* xblock,
                                           uint32_t block_word_bytes,
                                           const uint8_t* yrow, uint32_t nb) {
  float sumf = 0.0f;
  for (uint32_t i = 0; i < nb; ++i, xblock += block_word_bytes, yrow += 292) {
  const float yd = __builtin_bit_cast(float, kq_load32(yrow));
  const float d = kq_f16_bits_to_f32(kq_load16(xblock)) * yd;
  const uint8_t* q2 = xblock + 2;
  const int8_t* q8 = reinterpret_cast<const int8_t*>(yrow + 4);
  uint32_t aux32[2];
  uint8_t* aux8 = reinterpret_cast<uint8_t*>(aux32);
  int32_t bsum = 0;
  for (uint32_t ib32 = 0; ib32 < 8; ++ib32) {
    aux32[0] = kq_load32(q2);
    aux32[1] = kq_load32(q2 + 4);
    q2 += 8;
    const int32_t ls = static_cast<int32_t>(2u * (aux32[1] >> 28) + 1u);
    int32_t sumi = 0;
    for (uint32_t l = 0; l < 4; ++l) {
      const uint8_t* grid =
          reinterpret_cast<const uint8_t*>(&kq_iq2xxs_grid[aux8[l]]);
      const uint8_t signs = kKsignsIq2xs[(aux32[1] >> (7 * l)) & 127];
      for (uint32_t j = 0; j < 8; ++j)
        sumi += grid[j] * q8[j] * ((signs & kKmaskIq2xs[j]) ? -1 : 1);
      q8 += 8;
    }
    bsum += sumi * ls;
  }
  sumf = sumf + d * static_cast<float>(bsum);
  }
  return 0.125f * sumf;
}

// quants.c:948 — ggml_vec_dot_iq2_xs_q8_K_generic (tenstorrent-gsq-keepquant
// wave 3). Codebook dot: the block is { f16 d; u16 qs[32]; u8 scales[8] }
// (74 B) staged as 32 words (the 128-B word grid, the IQ2_XXS footprint). Each
// of the four q2 u16 per sub-block carries BOTH the 9-bit kq_iq2xs_grid index
// (`& 511`) and the 7-bit kKsignsIq2xs selector (`>> 9`) — one u16 doing both
// jobs, the third distinct sign convention in the IQ2 family. The two halves
// of a sub-block take DIFFERENT scales (ls1 from the low nibble of
// scales[ib32], ls2 from the high one, each read as 2*n + 1), so upstream
// folds sumi into bsum TWICE per sub-block — that split is the accumulation
// order and is kept verbatim. Same int32 lane bound (|q8|<=128, grid<=127,
// 8 lanes => <= 130048 per sumi, <= 2^24 per bsum term), the 0.125f fold LAST
// (the grid's fixed 8x magnitude; exact power of two). No divisions; the
// decoder reads only the true 74 block bytes — the staged pad (bytes
// 74..127) is never touched.
static inline float kq_vec_dot_iq2_xs_q8_K(const uint8_t* xblock,
                                           uint32_t block_word_bytes,
                                           const uint8_t* yrow, uint32_t nb) {
  float sumf = 0.0f;
  for (uint32_t i = 0; i < nb; ++i, xblock += block_word_bytes, yrow += 292) {
  const float yd = __builtin_bit_cast(float, kq_load32(yrow));
  const float d = kq_f16_bits_to_f32(kq_load16(xblock)) * yd;
  const uint8_t* q2 = xblock + 2;
  const uint8_t* sc = xblock + 2 + 64;
  const int8_t* q8 = reinterpret_cast<const int8_t*>(yrow + 4);
  int32_t bsum = 0;
  for (uint32_t ib32 = 0; ib32 < 8; ++ib32) {
    const int32_t ls1 = 2 * (sc[ib32] & 0xf) + 1;
    const int32_t ls2 = 2 * (sc[ib32] >> 4) + 1;
    int32_t sumi = 0;
    for (uint32_t l = 0; l < 2; ++l) {
      const uint16_t q = kq_load16(q2 + 2 * l);
      const uint8_t* grid =
          reinterpret_cast<const uint8_t*>(&kq_iq2xs_grid[q & 511]);
      const uint8_t signs = kKsignsIq2xs[q >> 9];
      for (uint32_t j = 0; j < 8; ++j)
        sumi += grid[j] * q8[j] * ((signs & kKmaskIq2xs[j]) ? -1 : 1);
      q8 += 8;
    }
    bsum += sumi * ls1;
    sumi = 0;
    for (uint32_t l = 2; l < 4; ++l) {
      const uint16_t q = kq_load16(q2 + 2 * l);
      const uint8_t* grid =
          reinterpret_cast<const uint8_t*>(&kq_iq2xs_grid[q & 511]);
      const uint8_t signs = kKsignsIq2xs[q >> 9];
      for (uint32_t j = 0; j < 8; ++j)
        sumi += grid[j] * q8[j] * ((signs & kKmaskIq2xs[j]) ? -1 : 1);
      q8 += 8;
    }
    bsum += sumi * ls2;
    q2 += 8;
  }
  sumf = sumf + d * static_cast<float>(bsum);
  }
  return 0.125f * sumf;
}

// quants.c:565 — ggml_vec_dot_q2_K_q8_K_generic (the dequant twin
// dequantize_row_q2_K is ggml-quants.c:961). The wave-4 k-quant: block_q2_K =
// { u8 scales[16]; u8 qs[64]; f16 d; f16 dmin } = 84 B (ggml-common.h:301-308;
// the in-tree BlockQ2_K mirrors it with the deltas TRAILING the block, unlike
// q4_K/q5_K). scales[j] carries the 4-bit sub-scale d in the LOW nibble and
// the 4-bit sub-min in the HIGH nibble; each 2-bit qs lane selects one of four
// shifts (shift = 2*j/16 within the 128 loop). The accumulation is INTEGER
// end to end per block: summs sums the activation bsums against the min
// nibbles, isum the (q2&3)*q8 products against the sub-scale nibbles — both
// stay far under 2^24 (isum <= 16*15*6144, summs <= 16*2032*15), so any int
// grouping is exact — then ONE f32 mul-sub per block, sumf += dall*isum -
// dmin*summs, exactly the CPU oracle's association (cpu_quant_dot.cpp:523).
// No tables, no divisions; the decoder reads only the true 84 block bytes —
// the staged pad (bytes 84..127) is never touched.
static inline float kq_vec_dot_q2_k_q8_K(const uint8_t* xblock,
                                         uint32_t block_word_bytes,
                                         const uint8_t* yrow, uint32_t nb) {
  float sumf = 0.0f;
  for (uint32_t i = 0; i < nb; ++i, xblock += block_word_bytes, yrow += 292) {
    const float yd = __builtin_bit_cast(float, kq_load32(yrow));
    const uint8_t* sc = xblock;
    const uint8_t* q2 = xblock + 16;
    const int8_t* q8 = reinterpret_cast<const int8_t*>(yrow + 4);
    int32_t summs = 0;
    for (uint32_t j = 0; j < 16; ++j) {
      int16_t bs;
      __builtin_memcpy(&bs, yrow + 260 + j * 2, 2);
      summs += static_cast<int32_t>(bs) * static_cast<int32_t>(sc[j] >> 4);
    }
    const float dall = yd * kq_f16_bits_to_f32(kq_load16(xblock + 80));
    const float dmin = yd * kq_f16_bits_to_f32(kq_load16(xblock + 82));
    int32_t isum = 0;
    uint32_t is = 0;
    for (uint32_t k = 0; k < 2; ++k) {  // QK_K/128
      uint32_t shift = 0;
      for (uint32_t j = 0; j < 4; ++j) {
        int32_t d = static_cast<int32_t>(sc[is++] & 0xF);
        int32_t isuml = 0;
        for (uint32_t l = 0; l < 16; ++l)
          isuml += static_cast<int32_t>(q8[l]) *
                   static_cast<int32_t>((q2[l] >> shift) & 3);
        isum += d * isuml;
        d = static_cast<int32_t>(sc[is++] & 0xF);
        isuml = 0;
        for (uint32_t l = 16; l < 32; ++l)
          isuml += static_cast<int32_t>(q8[l]) *
                   static_cast<int32_t>((q2[l] >> shift) & 3);
        isum += d * isuml;
        shift += 2;
        q8 += 32;
      }
      q2 += 32;
    }
    const float prod = dall * static_cast<float>(isum) -
                       dmin * static_cast<float>(summs);
    sumf = sumf + prod;
  }
  return sumf;
}

// quants.c:1150 — ggml_vec_dot_iq1_s_q8_K_generic (tenstorrent-gsq-keepquant
// wave 5). Codebook dot: the block is { f16 d; u8 qs[32]; u16 qh[8] } = 50 B
// (ggml-common.h:426-430). Eight 32-element sub-blocks, each four lane groups
// of 8: the 11-bit kIq1sGrid index is qs[l] widened by 3 bits of qh[ib] at
// bit 3*l, qh bits 12-14 give the sub-block scale ls = 2*n+1, and bit 15
// picks the delta sign. kIq1sGrid entries are packed TERNARY (-1/0/+1) bytes
// read as int8_t, so there is no sign array. IQ1 reconstructs
// dl*(grid[j] + delta), so the dot splits into sum(ls*grid*q8) plus
// delta*ls*sum(q8) — and that second sum over each group of 16 is exactly
// what Q8_K already caches in bsums. The per-block accumulator is INTEGER
// end to end (|lsum| <= 1024, ls <= 15, sumi <= 122880; sumi1 <= 491520),
// then ONE f32 fold per block, sumf += d*yd*(sumi + 0.125f*sumi1), exactly
// the CPU oracle's association (cpu_quant_dot.cpp:754). The 0.125f fold is
// upstream's own IQ1S_DELTA (ggml-common.h:1132), an exact power of two. No
// divisions; the decoder reads only the true 50 block bytes — the staged pad
// (bytes 50..63) is never touched.
static inline float kq_vec_dot_iq1_s_q8_K(const uint8_t* xblock,
                                          uint32_t block_word_bytes,
                                          const uint8_t* yrow, uint32_t nb) {
  float sumf = 0.0f;
  for (uint32_t i = 0; i < nb; ++i, xblock += block_word_bytes, yrow += 292) {
    const float yd = __builtin_bit_cast(float, kq_load32(yrow));
    const float d = kq_f16_bits_to_f32(kq_load16(xblock)) * yd;
    const uint8_t* qs = xblock + 2;
    const int8_t* q8 = reinterpret_cast<const int8_t*>(yrow + 4);
    int32_t sumi = 0;
    int32_t sumi1 = 0;
    for (uint32_t ib = 0; ib < 8; ++ib) {
      const uint16_t qh = kq_load16(xblock + 34 + 2 * ib);
      const int32_t ls = 2 * ((qh >> 12) & 7) + 1;
      const int32_t delta = (qh & 0x8000) ? -1 : 1;
      int32_t lsum = 0;
      for (uint32_t l = 0; l < 4; ++l) {
        const int8_t* grid = reinterpret_cast<const int8_t*>(
            &kIq1sGrid[qs[l] | (((qh >> (3 * l)) & 7) << 8)]);
        for (uint32_t j = 0; j < 8; ++j) lsum += q8[j] * grid[j];
        q8 += 8;
      }
      int16_t b0, b1;
      __builtin_memcpy(&b0, yrow + 260 + 4 * ib, 2);
      __builtin_memcpy(&b1, yrow + 262 + 4 * ib, 2);
      sumi += ls * lsum;
      sumi1 += ls * delta * (static_cast<int32_t>(b0) + static_cast<int32_t>(b1));
      qs += 4;
    }
    sumf = sumf + d * (static_cast<float>(sumi) +
                       0.125f * static_cast<float>(sumi1));
  }
  return sumf;
}

// quants.c:1193 — ggml_vec_dot_iq1_m_q8_K_generic (tenstorrent-gsq-keepquant
// wave 5). Structurally the IQ1_S dot with the fields re-homed: the block is
// { u8 qs[32]; u8 qh[16]; u8 scales[8] } = 56 B (ggml-common.h:433-438), NO
// f16 field — the super-block scale is the f16 SPLICED from the four top
// nibbles of scales, packed = (sc[0]>>12) | ((sc[1]>>8)&0x00f0) |
// ((sc[2]>>4)&0x0f00) | (sc[3]&0xf000) over the little-endian u16 view of the
// eight bytes (the layout the #3228 IQ1_M CPU row documented). The per-32
// sub-block scales are two 3-bit values per scales byte at 6*(ib%2)+{0,3} —
// one per HALF of the sub-block — and the delta signs live in qh bits
// 0x08/0x80, one per 16-group. Sub-blocks 0/1 scale with ls1 and 2/3 with
// ls2, mirroring the dequant loop; sum2 accumulates the delta-weighted
// activation sums and meets the dot as IQ1M_DELTA * sumi2 (upstream's own
// macro, ggml-common.h:1133, = 0.125f). Here the delta term is computed from
// q8 directly (no bsums read — the groups split at 8, not 16). Same integer
// per-block accumulation (each lane sum <= 2^24), ONE f32 fold per block,
// exactly the CPU oracle's association (cpu_quant_dot.cpp:858). No
// divisions; the decoder reads only the true 56 block bytes — the staged pad
// (bytes 56..63) is never touched.
static inline float kq_vec_dot_iq1_m_q8_K(const uint8_t* xblock,
                                          uint32_t block_word_bytes,
                                          const uint8_t* yrow, uint32_t nb) {
  float sumf = 0.0f;
  for (uint32_t i = 0; i < nb; ++i, xblock += block_word_bytes, yrow += 292) {
    const float yd = __builtin_bit_cast(float, kq_load32(yrow));
    const uint8_t* qs = xblock;
    const uint8_t* qh = xblock + 32;
    const uint8_t* sb = xblock + 48;
    const uint16_t sc[4] = {
        static_cast<uint16_t>(sb[0] | (sb[1] << 8)),
        static_cast<uint16_t>(sb[2] | (sb[3] << 8)),
        static_cast<uint16_t>(sb[4] | (sb[5] << 8)),
        static_cast<uint16_t>(sb[6] | (sb[7] << 8)),
    };
    const uint16_t packed = static_cast<uint16_t>(
        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) |
        (sc[3] & 0xf000));
    const float d = kq_f16_bits_to_f32(packed) * yd;
    const int8_t* q8 = reinterpret_cast<const int8_t*>(yrow + 4);
    int32_t sumi1 = 0;
    int32_t sumi2 = 0;
    for (uint32_t ib = 0; ib < 8; ++ib) {
      int32_t sum1[2] = {0, 0};
      int32_t sum2[2] = {0, 0};
      for (uint32_t l = 0; l < 4; ++l) {
        const int32_t delta =
            (qh[l / 2] & (l % 2 == 0 ? 0x08 : 0x80)) ? -1 : 1;
        const int8_t* grid = reinterpret_cast<const int8_t*>(
            &kIq1sGrid[qs[l] | ((static_cast<uint16_t>(qh[l / 2])
                                 << (8 - 4 * (l % 2))) & 0x700)]);
        int32_t lsum1 = 0;
        int32_t lsum2 = 0;
        for (uint32_t j = 0; j < 8; ++j) {
          lsum1 += q8[j] * grid[j];
          lsum2 += q8[j];
        }
        q8 += 8;
        sum1[l / 2] += lsum1;
        sum2[l / 2] += lsum2 * delta;
      }
      const int32_t ls1 = 2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1;
      const int32_t ls2 = 2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1;
      sumi1 += sum1[0] * ls1 + sum1[1] * ls2;
      sumi2 += sum2[0] * ls1 + sum2[1] * ls2;
      qs += 4;
      qh += 2;
    }
    sumf = sumf + d * (static_cast<float>(sumi1) +
                       0.125f * static_cast<float>(sumi2));
  }
  return sumf;
}

// quants.c:947 — ggml_vec_dot_iq2_s_q8_K_generic. Codebook dot: the block is
// { f16 d; u8 qs[64]; u8 qh[8]; u8 scales[8] } (82 B). Per 32-sub-block the
// 8-bit qs index widens by 2 bits spliced from qh[ib32]
// (`qs[l] | ((qh[ib32] << (8-2l)) & 0x300)`), into kIq2sGrid[1024] u64
// ternary entries; the byte's low/high nibbles give ls1 (lanes 0-1) and ls2
// (lanes 2-3) as 1 + 2*<nibble>. Signs are kKsignsIq2xs selectors read
// straight from the sign bytes qs+64. Same accumulation order; 0.125f LAST.
// No divisions.
static inline float kq_vec_dot_iq2_s_q8_K(const uint8_t* xblock,
                                         uint32_t block_word_bytes,
                                         const uint8_t* yrow, uint32_t nb) {
  float sumf = 0.0f;
  for (uint32_t i = 0; i < nb; ++i, xblock += block_word_bytes, yrow += 292) {
  const float yd = __builtin_bit_cast(float, kq_load32(yrow));
  const float d = kq_f16_bits_to_f32(kq_load16(xblock)) * yd;
  const uint8_t* qs = xblock + 2;
  const uint8_t* qh = xblock + 2 + 64;
  const uint8_t* scales = xblock + 2 + 64 + 8;
  const uint8_t* signs = qs + 32;
  const int8_t* q8 = reinterpret_cast<const int8_t*>(yrow + 4);
  int32_t bsum = 0;
  for (uint32_t ib32 = 0; ib32 < 8; ++ib32) {
    const int32_t ls1 = 1 + 2 * (scales[ib32] & 0xf);
    const int32_t ls2 = 1 + 2 * (scales[ib32] >> 4);
    int32_t sumi1 = 0;
    int32_t sumi2 = 0;
    for (uint32_t l = 0; l < 2; ++l) {
      const uint8_t* grid = reinterpret_cast<const uint8_t*>(
          &kq_iq2s_grid[qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)]);
      for (uint32_t j = 0; j < 8; ++j)
        sumi1 += q8[j] * grid[j] * ((signs[l] & kKmaskIq2xs[j]) ? -1 : 1);
      q8 += 8;
    }
    for (uint32_t l = 2; l < 4; ++l) {
      const uint8_t* grid = reinterpret_cast<const uint8_t*>(
          &kq_iq2s_grid[qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)]);
      for (uint32_t j = 0; j < 8; ++j)
        sumi2 += q8[j] * grid[j] * ((signs[l] & kKmaskIq2xs[j]) ? -1 : 1);
      q8 += 8;
    }
    bsum += ls1 * sumi1 + ls2 * sumi2;
    qs += 4;
    signs += 4;
  }
  sumf = sumf + d * static_cast<float>(bsum);
  }
  return 0.125f * sumf;
}

// cpu_quant_dot.cpp:202 (quants.c:566 — ggml_vec_dot_q3_K_q8_K_generic).
// Q3_K block: {u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d} = 110B,
// zero-padded to 128B in the staged words — hmask/qs/scales/d sit at their
// true block offsets (0/32/96/108) inside the padded stride. Q3_K is NOT
// the codebook family: a min-term K-quant — two bits per element pulled
// from qs over four 32-lane passes per 128, minus 4 wherever the matching
// hmask bit is CLEAR (`? 0 : 4` — the polarity trap), the 32 sub-block
// scales spliced from the 12 scale bytes with the inline kmask1/kmask2
// constants and consumed as (scales[j] - 32). No codebook, no divisions,
// NO new tables — the only constants are the two inline masks. Statement-
// for-statement with the CPU port, including the aux8[256] local, the
// aux32/sums 8-lane split and the final ascending-lane fold.
static inline float kq_vec_dot_q3_k_q8_K(const uint8_t* xblock,
                                         uint32_t block_word_bytes,
                                         const uint8_t* yrow, uint32_t nb) {
  const uint32_t kmask1 = 0x03030303u;
  const uint32_t kmask2 = 0x0f0f0f0fu;
  int8_t aux8[256];
  int16_t aux16[8];
  float sums[8];
  int32_t aux32[8];
  for (uint32_t l = 0; l < 8; ++l) sums[l] = 0.0f;
  uint32_t auxs[4];
  const int8_t* scales = reinterpret_cast<const int8_t*>(auxs);
  float sumf = 0.0f;
  for (uint32_t i = 0; i < nb; ++i, xblock += block_word_bytes, yrow += 292) {
    const uint8_t* q3 = xblock + 32;  // qs
    const uint8_t* hm = xblock;       // hmask
    const int8_t* q8 = reinterpret_cast<const int8_t*>(yrow + 4);
    for (uint32_t l = 0; l < 8; ++l) aux32[l] = 0;
    int8_t* a = aux8;
    uint8_t m = 1;
    for (uint32_t j = 0; j < 256; j += 128) {
      for (uint32_t l = 0; l < 32; ++l)
        a[l] = static_cast<int8_t>(q3[l] & 3);
      for (uint32_t l = 0; l < 32; ++l)
        a[l] = static_cast<int8_t>(a[l] - ((hm[l] & m) ? 0 : 4));
      a += 32;
      m = static_cast<uint8_t>(m << 1);
      for (uint32_t l = 0; l < 32; ++l)
        a[l] = static_cast<int8_t>((q3[l] >> 2) & 3);
      for (uint32_t l = 0; l < 32; ++l)
        a[l] = static_cast<int8_t>(a[l] - ((hm[l] & m) ? 0 : 4));
      a += 32;
      m = static_cast<uint8_t>(m << 1);
      for (uint32_t l = 0; l < 32; ++l)
        a[l] = static_cast<int8_t>((q3[l] >> 4) & 3);
      for (uint32_t l = 0; l < 32; ++l)
        a[l] = static_cast<int8_t>(a[l] - ((hm[l] & m) ? 0 : 4));
      a += 32;
      m = static_cast<uint8_t>(m << 1);
      for (uint32_t l = 0; l < 32; ++l)
        a[l] = static_cast<int8_t>((q3[l] >> 6) & 3);
      for (uint32_t l = 0; l < 32; ++l)
        a[l] = static_cast<int8_t>(a[l] - ((hm[l] & m) ? 0 : 4));
      a += 32;
      m = static_cast<uint8_t>(m << 1);
      q3 += 32;
    }
    a = aux8;
    // The 12-byte scale splice, statement-for-statement with
    // cpu_quant_dot.cpp:261-266 (auxs[3] is never read before the splice
    // writes it — the CPU memcpy leaves it uninitialized too).
    auxs[0] = kq_load32(xblock + 96);
    auxs[1] = kq_load32(xblock + 100);
    auxs[2] = kq_load32(xblock + 104);
    uint32_t tmp = auxs[2];
    auxs[2] = ((auxs[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    auxs[3] = ((auxs[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    auxs[0] = (auxs[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    auxs[1] = (auxs[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    for (uint32_t j = 0; j < 16; ++j) {
      for (uint32_t l = 0; l < 8; ++l)
        aux16[l] = static_cast<int16_t>(q8[l] * a[l]);
      for (uint32_t l = 0; l < 8; ++l)
        aux32[l] += (scales[j] - 32) * aux16[l];
      q8 += 8;
      a += 8;
      for (uint32_t l = 0; l < 8; ++l)
        aux16[l] = static_cast<int16_t>(q8[l] * a[l]);
      for (uint32_t l = 0; l < 8; ++l)
        aux32[l] += (scales[j] - 32) * aux16[l];
      q8 += 8;
      a += 8;
    }
    const float yd = __builtin_bit_cast(float, kq_load32(yrow));
    const float d = kq_f16_bits_to_f32(kq_load16(xblock + 108)) * yd;
    for (uint32_t l = 0; l < 8; ++l) {
      const float prod = d * static_cast<float>(aux32[l]);
      sums[l] = sums[l] + prod;
    }
  }
  float s = sumf;
  for (uint32_t l = 0; l < 8; ++l) s = s + sums[l];
  return s;
}
