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

}  // namespace vt

#endif  // VT_FP8_KV_H_
