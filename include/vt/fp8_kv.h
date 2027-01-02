// fp8 KV-cache storage codec + dtype selector (KV-FP8 W1).
//
// vt-layer home for the fp8-e4m3fn <-> f32 conversions the paged KV cache uses,
// plus the `Fp8KVCacheDataType` selector that mirrors vLLM's kernel-level
// `Fp8KVCacheDataType` enum (csrc/attention/dtype_fp8.cuh:9-13 @ 555967922) and
// the per-tensor k/v scale contract.
//
// The vt runtime deliberately does NOT depend on the vllm:: model layer
// (see src/vt/cpu/cpu_ops.cpp:408-410), so the e4m3 math is re-stated here as
// the canonical vt-layer copy. It is BIT-IDENTICAL to the landed codecs
//   vllm::F8E4M3ToF32   (src/vllm/model_executor/model_loader/nvfp4_dequant.cpp:11)
//   vllm::F32ToF8E4M3   (src/vllm/model_executor/layers/quantization/
//                        compressed_tensors/nvfp4_emulation.cpp:14)
// and to the in-file copies in cpu_ops.cpp (Fp8ToF32 / F32ToFp8), which a later
// cleanup can consolidate onto these (recorded in .agents/specs/fp8-kv-cache.md).
//
// SCALE CONVENTION (mirror vLLM quant_utils.cuh:296-300 "Convention of the
// scale"): the stored fp8 byte is Quantize(HP / scale); the read dequant is
// Dequant(fp8) * scale. So StoreKvFp8 divides by the scale, LoadKvFp8 multiplies.
#ifndef VT_FP8_KV_H_
#define VT_FP8_KV_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "vt/dtype.h"  // F32ToBF16 (the dequant-to-bf16 consumer helper)

namespace vt {

// The KV-cache storage interpretation of a 1-byte (DType::kI8) cache page.
// Mirrors vLLM's Fp8KVCacheDataType (dtype_fp8.cuh:9-13): the cache tensor's
// element type is a raw byte and the *interpretation* travels as this enum,
// exactly as vLLM passes CACHE_T=uint8_t + the KV_DTYPE template param.
enum class Fp8KVCacheDataType : uint8_t {
  kAuto = 0,   // not fp8: the cache holds the model float dtype (no scale)
  kFp8E4M3,    // IEEE fp8-e4m3fn (bias 7, finite, NaN at 0x7F/0xFF)
  kFp8E5M2,    // IEEE fp8-e5m2 (bias 15, has inf/nan) — CPU compute is a later brick
};

// IEEE fp8-e4m3fn byte -> f32. Bit-matches vllm::F8E4M3ToF32.
inline float F8E4M3ToF32(uint8_t byte) {
  const uint32_t sign = static_cast<uint32_t>(byte >> 7) & 0x1U;
  const uint32_t exp = static_cast<uint32_t>(byte >> 3) & 0xFU;
  const uint32_t mant = static_cast<uint32_t>(byte) & 0x7U;
  const float sm = sign ? -1.0F : 1.0F;
  if (exp == 0xFU && mant == 0x7U) return std::numeric_limits<float>::quiet_NaN();
  if (exp == 0U) return sm * (static_cast<float>(mant) * (1.0F / 512.0F));
  const float mantissa = 1.0F + static_cast<float>(mant) * (1.0F / 8.0F);
  return sm * std::ldexp(mantissa, static_cast<int>(exp) - 7);
}

// f32 -> fp8-e4m3fn byte, round-to-nearest-even, SATURATING to +/-448 (no inf;
// NaN only at 0x7F/0xFF). Bit-matches vllm::F32ToF8E4M3.
inline uint8_t F32ToF8E4M3(float f) {
  constexpr float kFp8Max = 448.0F;
  if (std::isnan(f)) return 0x7FU;
  const uint8_t sign = std::signbit(f) ? 0x80U : 0x00U;
  const float a = std::fabs(f);
  if (!std::isfinite(a) || a >= kFp8Max) return static_cast<uint8_t>(sign | 0x7EU);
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

// Store: fp8 byte = Quantize(hp / scale). scale must be > 0 (per-tensor k/v
// scale). Mirrors CopyWithScaleOp's fp8 branch (cache_kernels.cu:246-250) via
// fp8::scaled_convert (quant_utils.cuh scale convention).
inline uint8_t StoreKvFp8E4M3(float hp, float scale) {
  return F32ToF8E4M3(hp / scale);
}

// Read: hp = Dequant(fp8) * scale. Mirrors scaled_vec_conversion<float,uint8_t>
// (quant_utils.cuh:302-308): fp8 -> float, then * scale.
inline float LoadKvFp8E4M3(uint8_t byte, float scale) { return F8E4M3ToF32(byte) * scale; }

// ─── the UE8M0 group-scale FP8 quant (NemoChonk FP8 arms W8) ───────────────
// The Mistral Large 5 DSA arms quantize per group with ONE power-of-two scale
// rounded UP, encoded by the exponent-bit trick: bits(amax / 448 floored) +
// 0x007FFFFF forces any nonzero mantissa to carry into the exponent field, so
// the masked result is the smallest power of two >= the raw scale, and an
// exact power of two stays itself
//   indexer.py:96-107 `_ue8m0_scale_from_amax`
//   sparse_mqa_fp8_cache.py:37-41  (the KV rows' identical trick)
// both @ the fork pin 16916ca8. An all-zero group with a zero floor yields
// scale 0, and the reciprocal is defined 0 there (quant_scale = where(scale
// == 0, 0, 1/scale)) so the group quantizes to zero bytes, not NaN.
inline float Ue8m0ScaleFromAmax(float amax, float amax_floor) {
  const float a = amax > amax_floor ? amax : amax_floor;
  const float raw = a / 448.0F;  // fp8_max; the trick rounds THIS up, not the amax
  uint32_t bits;
  std::memcpy(&bits, &raw, sizeof(bits));
  bits = (bits + 0x007FFFFFU) & 0x7F800000U;
  float scale;
  std::memcpy(&scale, &bits, sizeof(scale));
  return scale;
}

// The group writer both FP8 row formats call: quantize `n` floats into
// `group`-wide groups — amax floored, UE8M0 scale, clamp(x * (1/scale), ±448)
// RNE-saturating E4M3 bytes, the F32 scale per group. Precondition: n is a
// multiple of `group` (both upstream formats quantize whole 128-wide groups;
// the callers' shapes already say so). `bytes` takes n bytes, `scales` n/group.
inline void QuantE4m3Ue8m0Groups(const float* x, int64_t n, int64_t group,
                                 float amax_floor, uint8_t* bytes, float* scales) {
  const int64_t groups = n / group;
  for (int64_t g = 0; g < groups; ++g) {
    const float* src = x + g * group;
    float amax = 0.0F;
    for (int64_t i = 0; i < group; ++i) amax = std::max(amax, std::fabs(src[i]));
    const float scale = Ue8m0ScaleFromAmax(amax, amax_floor);
    const float quant_scale = scale == 0.0F ? 0.0F : 1.0F / scale;
    for (int64_t i = 0; i < group; ++i) {
      bytes[g * group + i] = F32ToF8E4M3(std::clamp(src[i] * quant_scale, -448.0F, 448.0F));
    }
    scales[g] = scale;
  }
}

// The FP8 indexer K-cache row: `head_dim` E4M3 bytes + one F32 scale slot per
// 128-value group in the row's tail — `indexer_cache_row`'s
// `head_dim + head_dim//128*4` bytes per token (indexer.py:459-464; 132 for
// the shipped head_dim 128). `row` must hold that many bytes.
inline void WriteIndexerKRow(const float* k, int64_t head_dim, float amax_floor,
                             uint8_t* row) {
  QuantE4m3Ue8m0Groups(k, head_dim, 128, amax_floor, row,
                       reinterpret_cast<float*>(row + head_dim));
}

// The F32 scale the row's tail slot carries (paged_mqa_logits.cpp:108-110 reads
// it back per cached token).
inline float ReadIndexerKRowScale(const uint8_t* row, int64_t head_dim) {
  float scale;
  std::memcpy(&scale, row + head_dim, sizeof(scale));
  return scale;
}

// The `fp8_ds_mla` KV row: [K e4m3 (head_size) | V e4m3 (head_size) | the F32
// scales], one power-of-two scale per 128 values — 528 bytes for the fork's
// 256-wide head (`FP8_ROW_BYTES`, sparse_mqa_fp8_cache.py:1-13). `scale_floor`
// is the config's `dsa_fp8_kv_cache_scale_floor` (default 0.0), applied as the
// writer applies it: the amax floor is 448 * floor (sparse_mqa.py:37-41).
inline void WriteFp8DsMlaRow(const float* key, const float* value, int64_t head_size,
                             float scale_floor, uint8_t* row) {
  const int64_t groups = head_size / 128;
  float* scales = reinterpret_cast<float*>(row + 2 * head_size);
  QuantE4m3Ue8m0Groups(key, head_size, 128, 448.0F * scale_floor, row, scales);
  QuantE4m3Ue8m0Groups(value, head_size, 128, 448.0F * scale_floor, row + head_size,
                       scales + groups);
}

// The consumer's dequantization, the fork's PREFILL design: decode the
// selected rows ONCE into bf16 (sparse_mqa.py:14-22 `dequantize_rows` /
// `triton_sparse_mqa_fp8_gather_bf16`) and run the bf16 kernel on them. The
// power-of-two scales make the dequantization itself exact: decode(byte) *
// scale reproduces the encoded grid value bit-for-bit; the bf16 store is the
// rounding point the bf16 kernel then reads.
inline void DequantFp8DsMlaRow(const uint8_t* row, int64_t head_size, uint16_t* key_bf16,
                               uint16_t* value_bf16) {
  const float* scales = reinterpret_cast<const float*>(row + 2 * head_size);
  const int64_t groups = head_size / 128;
  for (int64_t part = 0; part < 2; ++part) {
    const uint8_t* src = part == 0 ? row : row + head_size;
    uint16_t* dst = part == 0 ? key_bf16 : value_bf16;
    const float* part_scales = scales + part * groups;  // K's slots, then V's
    for (int64_t i = 0; i < head_size; ++i) {
      dst[i] = F32ToBF16(F8E4M3ToF32(src[i]) * part_scales[i / 128]);
    }
  }
}

// ─── the pin-mapped row (nemochonk-nano-tt-w9-device-fp8, stage 1) ──────────
//
// The TT arm consumes the fp8_ds_mla rows as BYTES through the pin's
// `transformer::sparse_sdpa` with `SparseKVFormat::SCALED_FP8`. The pin's row
// contract (`packed_kv_payload_bytes`, kernels/sparse_sdpa_common.hpp:84-87 @
// 9cca6a3e893) is `[v_dim FP8 latent | v_dim/128 F32 scales | (K_DIM - v_dim)
// BF16 tail]`, and its own validation additionally forces v_dim ≡ 0 (mod 512)
// (sparse_sdpa_device_operation.cpp:134-142). The probe's mapping decision
// (.agents/evidence/nemochonk-tt-w9-stage1-20270101/NOTES.md, lossless
// in-window on 64/64 fixture rows, roundtrip byte/bit-exact) maps the fork row
// as: the V payload verbatim into the latent's leading head_size bytes, zero
// pad to v_dim, the V scales verbatim into the leading slots, 1.0 into the pad
// slots (benign: the pad latent is zero bytes), and the K half decoded EXACTLY
// into the bf16 tail (an fp8-grid value times a power-of-two scale has a
// 4-significand mantissa and fits bf16; the K scales drop, and the amax is
// unchanged so an unmap reproduces them bit-exactly). Only head_size 256 is
// PROVEN (v_dim 512 / K_DIM 768 = 1040 bytes); every other head dim has no
// measured mapping and is refused by name at the composition.

// The scale window the pin kernel asserts and validates NOTHING
// (sparse_sdpa.hpp:57-62): every scale a power of two in [2^-23, 2^7], block
// max 448 * 2^7 = 57344. Below the floor the kernel's fp16-biased dequant
// flushes the scale to a SILENT ZERO; above the ceiling it saturates to
// garbage (stage-1 swept table).
inline constexpr double kFp8DsMlaPinScaleFloor = 0x1p-23;  // 2^-23
inline constexpr double kFp8DsMlaPinBlockMax = 57344.0;    // 448 * 2^7

// The fork row's byte width: [K e4m3 | V e4m3 | head_size/128 * 2 F32 scales].
inline constexpr int64_t Fp8DsMlaForkRowBytes(int64_t head_size) {
  return 2 * head_size + (head_size / 128) * 8;
}

// The pin row's byte width for the fork mapping (v_dim = 2 * head_size,
// K_DIM = 3 * head_size): `packed_kv_payload_bytes(3h, 2h)` = 2h + (2h/128)*4
// + h*2. 1040 at the proven head_size 256.
inline constexpr int64_t Fp8DsMlaPinRowBytes(int64_t head_size) {
  return 2 * head_size + (2 * head_size / 128) * 4 + head_size * 2;
}

// The EFFECTIVE cache-write floor the pin-consumed arms apply: the config's
// `dsa_fp8_kv_cache_scale_floor` lifted to the pin window floor. The fork's
// default 0.0 is NOT conservative for the pin window — 225/512 swept groups
// land below 2^-23 and the pin kernel flushes them to silent zeros (stage-1
// swept table) — so the arms quantize the cache rows with the lift and stay
// byte-identical to each other. A config floor above the window floor wins
// (the knob can only tighten).
inline double Fp8DsMlaEffectiveScaleFloor(double config_floor) {
  return config_floor > kFp8DsMlaPinScaleFloor ? config_floor : kFp8DsMlaPinScaleFloor;
}

// True when every F32 scale slot of the fork row sits in the pin window
// {0} ∪ [2^-23, 2^7]: the zero scale is an all-zero group's benign scale (the
// bytes are zero, so the dequant is zero through any scale).
inline bool Fp8DsMlaForkRowScalesInWindow(const uint8_t* fork_row, int64_t head_size) {
  const float* scales = reinterpret_cast<const float*>(fork_row + 2 * head_size);
  const int64_t n = head_size / 128;
  for (int64_t i = 0; i < n; ++i) {
    const double s = static_cast<double>(scales[i]);
    if (s == 0.0) continue;
    if (!(s >= kFp8DsMlaPinScaleFloor && s <= static_cast<double>(1u << 7))) return false;
  }
  return true;
}

// The pin row's scale slots carry the same window (the pad slots are 1.0), so
// the consumer side validates the COMPOSED row with the same helper over its
// own layout: v_dim latent bytes, then v_dim/128 F32 slots.
inline bool PackedScaledFp8RowScalesInWindow(const uint8_t* pin_row, int64_t v_dim) {
  const float* scales = reinterpret_cast<const float*>(pin_row + v_dim);
  const int64_t n = v_dim / 128;
  for (int64_t i = 0; i < n; ++i) {
    const double s = static_cast<double>(scales[i]);
    if (s == 0.0) continue;
    if (!(s >= kFp8DsMlaPinScaleFloor && s <= static_cast<double>(1u << 7))) return false;
  }
  return true;
}

// The composition, one fork row in, one pin row out (`pin_row` must hold
// Fp8DsMlaPinRowBytes(head_size)). Byte-exact on the latent and the V scales,
// exact on the bf16 K tail (see the block comment above).
inline void ComposePackedScaledFp8Row(const uint8_t* fork_row, int64_t head_size,
                                      uint8_t* pin_row) {
  const int64_t groups = head_size / 128;
  const int64_t v_dim = 2 * head_size;
  const float* fork_scales = reinterpret_cast<const float*>(fork_row + 2 * head_size);
  std::memcpy(pin_row, fork_row + head_size, static_cast<size_t>(head_size));  // V bytes
  std::memset(pin_row + head_size, 0, static_cast<size_t>(v_dim - head_size));  // pad
  float* scales = reinterpret_cast<float*>(pin_row + v_dim);
  std::memcpy(scales, fork_scales + groups, static_cast<size_t>(groups) * sizeof(float));
  for (int64_t i = groups; i < 2 * groups; ++i) scales[i] = 1.0F;
  uint16_t* tail = reinterpret_cast<uint16_t*>(pin_row + v_dim + 2 * groups * 4);
  for (int64_t d = 0; d < head_size; ++d) {
    tail[d] = F32ToBF16(F8E4M3ToF32(fork_row[d]) * fork_scales[d / 128]);
  }
}

}  // namespace vt

#endif  // VT_FP8_KV_H_
