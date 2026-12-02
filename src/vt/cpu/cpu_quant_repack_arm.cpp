// CIQ G7 repack-at-load — Arm i8mm gemm/gemv kernels + dispatch.
//
// Ported from llama.cpp. The q8_0 arm mirrors @ 237ad9b96
// `ggml/src/ggml-cpu/arch/arm/repack.cpp`:
//   ggml_gemm_q8_0_4x8_q8_0  :5006  (NEON + i8mm 4x4-tile prefill kernel)
//   ggml_gemv_q8_0_4x8_q8_0  :1757  (NEON + dotprod M=1 / leftover-row kernel)
// selected for q8_0 on NEON + i8mm by `ggml_repack_get_optimal_repack_type`
// (repack.cpp:4683 -> q8_0_4x8_q8_0 == tensor_traits<block_q8_0, 8, 4>).
//
// BIT-IDENTITY WITH THE ORACLE (ISSUE-LOCAL-01M8EVYQFB7561HSRHS4DF2KGJ).
// ggml's NEON+i8mm gemm folds the per-block scale with the FUSED `vfmaq_f32`
// (ggml/src/ggml-cpu/arch/arm/repack.cpp:5780); this port mirrors it in the SAME
// block order so the repacked tier is byte-identical to ggml's own tier. The
// portable/generic dot path keeps its NON-FUSED `vmlaq_f32`; ggml's generic tier
// is a different scalar accumulation, so cross-tier byte identity is NOT an
// invariant here — the hermetic gate holds each tier to its own counterpart.
//
// DEVIATION POLICY for the Q4_K/Q6_K arms (recorded, the W1 transcription
// policy). The bit-identity target here IS the oracle kernel — a different fp
// order from the vec_dot path — so the upstream kernels' fused `vfmaq_f32`
// scale folds are kept VERBATIM (an explicit intrinsic cannot be un-fused by
// -ffp-contract=off), and the activation quantizers use the oracle binary's
// fused nearest_int (std::fma). The fused quantizer arms are additive: the
// default BlockFromFloat table is untouched (see vt/quant.h).
//
// COMPILE/RUNTIME GATING mirrors the mmla tier: compiled with +i8mm+dotprod for
// one TU (CMakeLists), body guarded by `__aarch64__ &&
// __ARM_FEATURE_MATMUL_INT8`, and handed out at runtime only after the shared
// Linux HWCAP/HWCAP2 or Darwin sysctl detector proves i8mm+DotProd.
// VT_CPU_QUANT_REPACK can force portable or i8mm; forcing i8mm on unsupported
// hardware fails before these instructions can execute. Off i8mm aarch64 the
// loader never repacks.
#include "vt/quant.h"

#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)

#include <arm_neon.h>

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "cpu_quant_blocks.h"
#include "cpu_quant_repack.h"
#include "cpu_threadpool.h"
#include "vt/cpu/cpu_isa_arm.h"
#include "vt/tensor.h"

namespace vt::cpu {
namespace {

}  // namespace

namespace {

float LoadActF32(const Tensor& t, int64_t elem_offset) {
  switch (t.dtype) {
    case DType::kF32: return t.Ptr<float>()[elem_offset];
    case DType::kF16: return F16ToF32(t.Ptr<uint16_t>()[elem_offset]);
    case DType::kBF16: return BF16ToF32(t.Ptr<uint16_t>()[elem_offset]);
    default:
      VT_CHECK(false, "quant_repack: unsupported activation dtype");
      return 0.0f;
  }
}

void StoreOutF32(const Tensor& t, int64_t elem_offset, float v) {
  switch (t.dtype) {
    case DType::kF32: t.Ptr<float>()[elem_offset] = v; break;
    case DType::kBF16: t.Ptr<uint16_t>()[elem_offset] = F32ToBF16(v); break;
    default: VT_CHECK(false, "quant_repack: unsupported output dtype");
  }
}

// ggml_gemm_q8_0_4x8_q8_0 (NEON+i8mm branch, repack.cpp:5091-5155), restricted
// to a range of weight COLUMN-groups [xg0, xg1) so the driver can parallelize
// over them. Runs the full set of activation ROW-groups (mgroups). `wgroups` and
// `agroups` are the repacked weight / interleaved activation, laid out as
// group-major (each group = `nblocks` BlockQ8_0x4). `s` is f32 [*, N] row stride
// `bs`. Non-fused vmla — see the file header (bit-identity).
void GemmTileQ8_0(float* s, int64_t bs, const BlockQ8_0x4* wgroups,
                  const BlockQ8_0x4* agroups, int64_t mgroups, int64_t nblocks,
                  int64_t xg0, int64_t xg1) {
  for (int64_t yg = 0; yg < mgroups; ++yg) {
    const BlockQ8_0x4* a_base = agroups + yg * nblocks;
    for (int64_t xg = xg0; xg < xg1; ++xg) {
      const BlockQ8_0x4* b_ptr = wgroups + xg * nblocks;
      const BlockQ8_0x4* a_ptr = a_base;

      float32x4_t acc_f32[4];
      for (int i = 0; i < 4; i++) acc_f32[i] = vdupq_n_f32(0);

      for (int64_t bi = 0; bi < nblocks; ++bi) {
        int32x4_t acc[4];
        for (int i = 0; i < 4; i++) acc[i] = vdupq_n_s32(0);

        for (int chunk = 0; chunk < 4; chunk++) {
          int8x16_t a01 = vld1q_s8(a_ptr->qs + chunk * 32);
          int8x16_t a23 = vld1q_s8(a_ptr->qs + chunk * 32 + 16);
          int8x16_t b01 = vld1q_s8(b_ptr->qs + chunk * 32);
          int8x16_t b23 = vld1q_s8(b_ptr->qs + chunk * 32 + 16);

          acc[0] = vmmlaq_s32(acc[0], a01, b01);
          acc[1] = vmmlaq_s32(acc[1], a01, b23);
          acc[2] = vmmlaq_s32(acc[2], a23, b01);
          acc[3] = vmmlaq_s32(acc[3], a23, b23);
        }

        int32x4_t row0 = vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1]));
        int32x4_t row1 = vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1]));
        int32x4_t row2 = vcombine_s32(vget_low_s32(acc[2]), vget_low_s32(acc[3]));
        int32x4_t row3 = vcombine_s32(vget_high_s32(acc[2]), vget_high_s32(acc[3]));

        float32x4_t a_d = vcvt_f32_f16(vld1_f16((const __fp16*)a_ptr->d));
        float32x4_t b_d = vcvt_f32_f16(vld1_f16((const __fp16*)b_ptr->d));

        acc_f32[0] = vfmaq_f32(acc_f32[0], vcvtq_f32_s32(row0), vmulq_laneq_f32(b_d, a_d, 0));
        acc_f32[1] = vfmaq_f32(acc_f32[1], vcvtq_f32_s32(row1), vmulq_laneq_f32(b_d, a_d, 1));
        acc_f32[2] = vfmaq_f32(acc_f32[2], vcvtq_f32_s32(row2), vmulq_laneq_f32(b_d, a_d, 2));
        acc_f32[3] = vfmaq_f32(acc_f32[3], vcvtq_f32_s32(row3), vmulq_laneq_f32(b_d, a_d, 3));

        a_ptr++;
        b_ptr++;
      }

      const int64_t x = xg * 4;
      for (int row = 0; row < 4; row++) {
        vst1q_f32(s + (yg * 4 + row) * bs + x, acc_f32[row]);
      }
    }
  }
}

// ggml_gemv_q8_0_4x8_q8_0 (NEON+dotprod branch, repack.cpp:1779-1820) for ONE
// activation row (plain BlockQ8_0, NOT interleaved), restricted to weight
// column-groups [xg0, xg1). `s_row` is the f32 output row. Non-fused vmla.
void GemvRowQ8_0(float* s_row, const BlockQ8_0x4* wgroups,
                 const BlockQ8_0* a_row, int64_t nblocks, int64_t xg0,
                 int64_t xg1) {
  for (int64_t xg = xg0; xg < xg1; ++xg) {
    const BlockQ8_0x4* b_ptr = wgroups + xg * nblocks;
    const BlockQ8_0* a_ptr = a_row;
    float32x4_t acc = vdupq_n_f32(0);

    for (int64_t bi = 0; bi < nblocks; ++bi) {
      int8x16x4_t b_low = vld1q_s8_x4((const int8_t*)b_ptr->qs);
      int8x16x4_t b_high = vld1q_s8_x4((const int8_t*)b_ptr->qs + 64);
      float16x4_t bd = vld1_f16((const __fp16*)b_ptr->d);

      int8x8x4_t a_chunks = vld1_s8_x4(a_ptr->qs);
      int8x16_t a0 = vcombine_s8(a_chunks.val[0], a_chunks.val[0]);
      int8x16_t a1 = vcombine_s8(a_chunks.val[1], a_chunks.val[1]);
      int8x16_t a2 = vcombine_s8(a_chunks.val[2], a_chunks.val[2]);
      int8x16_t a3 = vcombine_s8(a_chunks.val[3], a_chunks.val[3]);
      float16x4_t ad = vld1_dup_f16((const __fp16*)&a_ptr->d);

      int32x4_t ret0 = vdupq_n_s32(0);
      int32x4_t ret1 = vdupq_n_s32(0);
      ret0 = vdotq_s32(ret0, b_low.val[0], a0);
      ret1 = vdotq_s32(ret1, b_low.val[1], a0);
      ret0 = vdotq_s32(ret0, b_low.val[2], a1);
      ret1 = vdotq_s32(ret1, b_low.val[3], a1);
      ret0 = vdotq_s32(ret0, b_high.val[0], a2);
      ret1 = vdotq_s32(ret1, b_high.val[1], a2);
      ret0 = vdotq_s32(ret0, b_high.val[2], a3);
      ret1 = vdotq_s32(ret1, b_high.val[3], a3);

      int32x4_t ret = vpaddq_s32(ret0, ret1);
      // ggml-cpu/arch/arm/repack.cpp gemv uses the FUSED vfmaq_f32 (the scale
      // product is NOT rounded before the add). The non-fused vmlaq rounds
      // the multiply, which is ULP dust against the oracle's gemv tier.
      acc = vfmaq_f32(acc, vcvtq_f32_s32(ret),
                      vmulq_f32(vcvt_f32_f16(ad), vcvt_f32_f16(bd)));
      a_ptr++;
      b_ptr++;
    }
    vst1q_f32(s_row + xg * 4, acc);
  }
}

// --- Q4_K / Q6_K 8x8 twins (oracle tap 5f4d22289, verbatim) -----------------

// arch/arm/repack.cpp:29 decode_q_Kx8_6bit_scales — decodes one 12-byte
// scale/min group of an interleaved Kx8 block into 8 mins (int16x8) and 8
// scales (int8[8]).
void DecodeQKx86BitScales(const uint8_t* scales_in, int16x8_t* out_mins,
                          int8_t* out_scales) {
  constexpr uint32_t kmask1 = 0x3f3f3f3f;
  constexpr uint32_t kmask2 = 0x0f0f0f0f;
  constexpr uint32_t kmask3 = 0x03030303;
  constexpr uint8_t scales_size = 12;

  uint32_t sm[3];
  std::memcpy(sm, scales_in, scales_size);

  const uint32_t mins_0_3 = sm[1] & kmask1;
  const uint32_t mins_4_7 = ((sm[2] >> 4) & kmask2) | (((sm[1] >> 6) & kmask3) << 4);
  const uint32x2_t mins_u32 = {mins_0_3, mins_4_7};

  *out_mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins_u32)));

  uint32_t scales_u32[2];
  scales_u32[0] = sm[0] & kmask1;
  scales_u32[1] = (sm[2] & kmask2) | (((sm[0] >> 6) & kmask3) << 4);
  std::memcpy(out_scales, scales_u32, 8);
}

// ggml_gemv_q4_K_8x8_q8_K (arch/arm/repack.cpp:781, NEON + dotprod). ONE
// activation row (plain BlockQ8_K) against 8-column interleaved tiles; the
// fused vfmaq_f32 scale folds are verbatim (the bit-identity target is the
// oracle kernel).
void GemvQ4K8x8(float* s_row, const BlockQ4Kx8* wgroups, const BlockQ8_K* a_row,
                int64_t nblocks, int64_t xg0, int64_t xg1) {
  constexpr int col_pairs = 4;  // ncols_interleaved / 2
  const uint8x16_t m4b = vdupq_n_u8(0x0f);

  // 1x8 tile = 2 x 4
  float32x4_t acc_f32[2];

  for (int64_t x = xg0; x < xg1; x++) {
    const BlockQ4Kx8* q4_ptr = wgroups + x * nblocks;

    for (int i = 0; i < 2; i++) acc_f32[i] = vdupq_n_f32(0);

    for (int64_t b = 0; b < nblocks; b++) {
      float32x4_t q4_d_0 = vcvt_f32_f16(vld1_f16((const __fp16*)q4_ptr[b].d));
      float32x4_t q4_d_1 =
          vcvt_f32_f16(vld1_f16((const __fp16*)q4_ptr[b].d + 4));
      float32x4_t q8_d = vdupq_n_f32(a_row[b].d);
      float32x4_t sb_scale_0 = vmulq_f32(q4_d_0, q8_d);
      float32x4_t sb_scale_1 = vmulq_f32(q4_d_1, q8_d);
      float32x4_t q4_dmin_0 =
          vcvt_f32_f16(vld1_f16((const __fp16*)q4_ptr[b].dmin));
      float32x4_t q4_dmin_1 =
          vcvt_f32_f16(vld1_f16((const __fp16*)q4_ptr[b].dmin + 4));
      float32x4_t sb_min_0 = vmulq_f32(q4_dmin_0, q8_d);
      float32x4_t sb_min_1 = vmulq_f32(q4_dmin_1, q8_d);

      // interleaved bias_acc: [0]->r0 0123, [1]->r0 4567
      int32x4_t bias_acc[2] = {vdupq_n_s32(0), vdupq_n_s32(0)};
      // 2 sb each iteration
      int32x4_t acc_lo[col_pairs];
      int32x4_t acc_hi[col_pairs];

      // Each bsum is 16 elements, pairwise add leaves us with the 8 bsums of
      // the entire block
      const int16x8_t bsums =
          vpaddq_s16(vld1q_s16(a_row[b].bsums), vld1q_s16(a_row[b].bsums + 8));
      int16_t bsums_arr[8];
      vst1q_s16(bsums_arr, bsums);
      for (int sb = 0; sb < kQK_K / 64; sb++) {
        for (int i = 0; i < col_pairs; i++) {
          acc_lo[i] = vdupq_n_s32(0);
          acc_hi[i] = vdupq_n_s32(0);
        }
        // Need scales for the low and high nibbles
        // 2 * 12 = 24 bytes per subblock, 4 sbs -> 4 * 24 = 96 bytes total
        int16x8_t q4sb_mins[2];
        int16x8_t q4sb_scales[2];
        for (int i = 0; i < 2; i++) {
          int8_t aux_q4sb[8];
          const int offset = sb * 24 + i * 12;
          DecodeQKx86BitScales(&q4_ptr[b].scales[offset], &q4sb_mins[i],
                               aux_q4sb);
          q4sb_scales[i] = vmovl_s8(vld1_s8(aux_q4sb));
        }

        const uint8_t* q4_base = q4_ptr[b].qs + sb * kQK_K;

        // Load the 64 quans from q8K duplicated to use vecdots with the
        // interleaved columns but still need the qs to use the low and hi
        // bits from q4
        const int8_t* q8_base = a_row[b].qs + sb * 64;
        int8x16_t q8_qs[8];
        for (int i = 0; i < 8; i++) {
          q8_qs[i] = (int8x16_t)vld1q_dup_s64((const int64_t*)(q8_base + i * 8));
        }

        // Q4s columns iterated in pairs (01, 23, 45, 67)
        for (int cp = 0; cp < col_pairs; cp++) {
          uint8x16_t q4_qs_cp_0 = vld1q_u8(q4_base + 16 * cp);
          uint8x16_t q4_qs_cp_1 = vld1q_u8(q4_base + 16 * cp + 64);
          uint8x16_t q4_qs_cp_2 = vld1q_u8(q4_base + 16 * cp + 128);
          uint8x16_t q4_qs_cp_3 = vld1q_u8(q4_base + 16 * cp + 192);

          acc_lo[cp] = vdotq_s32(acc_lo[cp],
                                 vreinterpretq_s8_u8(vandq_u8(q4_qs_cp_0, m4b)),
                                 q8_qs[0]);
          acc_lo[cp] = vdotq_s32(acc_lo[cp],
                                 vreinterpretq_s8_u8(vandq_u8(q4_qs_cp_1, m4b)),
                                 q8_qs[1]);
          acc_lo[cp] = vdotq_s32(acc_lo[cp],
                                 vreinterpretq_s8_u8(vandq_u8(q4_qs_cp_2, m4b)),
                                 q8_qs[2]);
          acc_lo[cp] = vdotq_s32(acc_lo[cp],
                                 vreinterpretq_s8_u8(vandq_u8(q4_qs_cp_3, m4b)),
                                 q8_qs[3]);

          acc_hi[cp] = vdotq_s32(acc_hi[cp],
                                 vreinterpretq_s8_u8(vshrq_n_u8(q4_qs_cp_0, 4)),
                                 q8_qs[4]);
          acc_hi[cp] = vdotq_s32(acc_hi[cp],
                                 vreinterpretq_s8_u8(vshrq_n_u8(q4_qs_cp_1, 4)),
                                 q8_qs[5]);
          acc_hi[cp] = vdotq_s32(acc_hi[cp],
                                 vreinterpretq_s8_u8(vshrq_n_u8(q4_qs_cp_2, 4)),
                                 q8_qs[6]);
          acc_hi[cp] = vdotq_s32(acc_hi[cp],
                                 vreinterpretq_s8_u8(vshrq_n_u8(q4_qs_cp_3, 4)),
                                 q8_qs[7]);
        }

        // Iterates over a pair of column pairs (4 columns) to use a single
        // 128 register; p = 0 -> 0123, p = 2 -> 4567
        for (int i = 0, p = 0; p < col_pairs; i++, p += 2) {
          int16x4_t group_scales_lo =
              p == 0 ? vget_low_s16(q4sb_scales[0]) : vget_high_s16(q4sb_scales[0]);
          int16x4_t group_scales_hi =
              p == 0 ? vget_low_s16(q4sb_scales[1]) : vget_high_s16(q4sb_scales[1]);
          float32x4_t sb_scale = p == 0 ? sb_scale_0 : sb_scale_1;

          // 0123 or 4567
          float32x4_t sumf_0 =
              vcvtq_f32_s32(vmulq_s32(vmovl_s16(group_scales_lo),
                                      vpaddq_s32(acc_lo[p], acc_lo[p + 1])));
          acc_f32[i] = vfmaq_f32(acc_f32[i], sb_scale, sumf_0);

          float32x4_t sumf_1 =
              vcvtq_f32_s32(vmulq_s32(vmovl_s16(group_scales_hi),
                                      vpaddq_s32(acc_hi[p], acc_hi[p + 1])));
          acc_f32[i] = vfmaq_f32(acc_f32[i], sb_scale, sumf_1);
        }

        // Multiply Acc bsum + mins; each pair of subblocks share the same
        // bsums.
        int16x4_t bsums_vec_lo = vdup_n_s16(bsums_arr[2 * sb + 0]);
        int16x4_t bsums_vec_hi = vdup_n_s16(bsums_arr[2 * sb + 1]);

        // cols 0-3 bias
        bias_acc[0] = vmlal_s16(bias_acc[0], bsums_vec_lo, vget_low_s16(q4sb_mins[0]));
        bias_acc[0] = vmlal_s16(bias_acc[0], bsums_vec_hi, vget_low_s16(q4sb_mins[1]));

        // cols 4-7 bias
        bias_acc[1] = vmlal_s16(bias_acc[1], bsums_vec_lo, vget_high_s16(q4sb_mins[0]));
        bias_acc[1] = vmlal_s16(bias_acc[1], bsums_vec_hi, vget_high_s16(q4sb_mins[1]));
      }  // for sb

      acc_f32[0] = vmlsq_f32(acc_f32[0], vcvtq_f32_s32(bias_acc[0]), sb_min_0);
      acc_f32[1] = vmlsq_f32(acc_f32[1], vcvtq_f32_s32(bias_acc[1]), sb_min_1);

      vst1q_f32(s_row + x * 8, acc_f32[0]);
      vst1q_f32(s_row + x * 8 + 4, acc_f32[1]);
    }
  }
}

// ggml_gemm_q4_K_8x8_q8_K (arch/arm/repack.cpp:4015, NEON + i8mm arm). FOUR
// activation rows (BlockQ8Kx4 interleave) against 8-column interleaved tiles.
// `s` is f32 [4*mgroups, N]; parallelized over row GROUPS (yg), never inside a
// tile, so each output element is written by exactly one thread.
void GemmQ4K8x8(float* s, int64_t bs, const BlockQ4Kx8* wgroups,
                const BlockQ8Kx4* agroups, int64_t mgroups, int64_t nblocks,
                int64_t xg0, int64_t xg1) {
  constexpr int q8_k_blocklen = 4;
  const uint8x16_t m4b = vdupq_n_u8(0x0f);

  // 8 accumulators: 2 row pairs x 4 col pairs
  float32x4_t acc_f32[8];

  for (int64_t y = 0; y < mgroups; y++) {
    const BlockQ8Kx4* q8_ptr = agroups + y * nblocks;

    for (int64_t x = xg0; x < xg1; x++) {
      const BlockQ4Kx8* q4_ptr = wgroups + x * nblocks;

      for (int i = 0; i < 8; i++) {
        acc_f32[i] = vdupq_n_f32(0);
      }

      for (int64_t b = 0; b < nblocks; b++) {
        // bsums pairs belongs to the same q8_k subblock
        const int16x8_t bsums[4]{
            vpaddq_s16(vld1q_s16(q8_ptr[b].bsums + 16 * 0),
                       vld1q_s16(q8_ptr[b].bsums + 16 * 0 + 8)),
            vpaddq_s16(vld1q_s16(q8_ptr[b].bsums + 16 * 1),
                       vld1q_s16(q8_ptr[b].bsums + 16 * 1 + 8)),
            vpaddq_s16(vld1q_s16(q8_ptr[b].bsums + 16 * 2),
                       vld1q_s16(q8_ptr[b].bsums + 16 * 2 + 8)),
            vpaddq_s16(vld1q_s16(q8_ptr[b].bsums + 16 * 3),
                       vld1q_s16(q8_ptr[b].bsums + 16 * 3 + 8)),
        };
        int16_t bsums_arr[4][8];
        for (int q8_row = 0; q8_row < 4; q8_row++) {
          vst1q_s16(bsums_arr[q8_row], bsums[q8_row]);
        }

        int32x4_t sb_acc[4];    // Aux accumulators to store subblock (partial) results
        int32x4_t acc[8];       // rows 01 stored in [0][1][2][3] rows 23 stored in [4][5][6][7]
        int32x4_t bias_acc[8];  // interleaved bias_acc: [0]->r0 0123, [1]->r0 4567, [2]->r1 0123 ...
        for (int i = 0; i < 8; i++) {
          acc[i] = vdupq_n_s32(0);
          bias_acc[i] = vdupq_n_s32(0);
        }

        for (int sb = 0; sb < kQK_K / 64; sb++) {
          // Need scales for the low and high nibbles
          // 2 * 12 = 24 bytes per subblock, 4 sbs -> 4 * 24 = 96 bytes total
          int8_t q4sb_scales[2][8];
          int16x8_t q4sb_mins[2];  // int16 as its needed for bias_acc later
          for (int i = 0; i < 2; i++) {
            const int offset = sb * 24 + i * 12;
            DecodeQKx86BitScales(&q4_ptr[b].scales[offset], &q4sb_mins[i],
                                 q4sb_scales[i]);
          }

          // q8_ptr[b].qs has interleaved Q8 rows (01, 23)
          const int8_t* q8_base = q8_ptr[b].qs + sb * 256;

          int8x16_t q8_qs_01[8];
          int8x16_t q8_qs_23[8];

          // Load 32-byte per row pair, 1 subblock each time
          for (int i = 0; i < 8; i++) {
            const int offset = i * 32;  // 16 for row 01, 16 for row 23
            q8_qs_01[i] = vld1q_s8(q8_base + offset);
            q8_qs_23[i] = vld1q_s8(q8_base + offset + 16);
          }

          const int8x16_t q8s[2][8] = {
              {q8_qs_01[0], q8_qs_01[1], q8_qs_01[2], q8_qs_01[3], q8_qs_01[4],
               q8_qs_01[5], q8_qs_01[6], q8_qs_01[7]},
              {q8_qs_23[0], q8_qs_23[1], q8_qs_23[2], q8_qs_23[3], q8_qs_23[4],
               q8_qs_23[5], q8_qs_23[6], q8_qs_23[7]},
          };

          // Q4s columns iterated in pairs (01, 23, 45, 67)
          for (int cp = 0; cp < 4; cp++) {
            for (int i = 0; i < 4; i++) {
              sb_acc[i] = vdupq_n_s32(0);
            }

            uint8x16_t q4_qs_cp_0 = vld1q_u8(q4_ptr[b].qs + sb * kQK_K + 16 * cp + 0);
            uint8x16_t q4_qs_cp_1 = vld1q_u8(q4_ptr[b].qs + sb * kQK_K + 16 * cp + 64);
            uint8x16_t q4_qs_cp_2 = vld1q_u8(q4_ptr[b].qs + sb * kQK_K + 16 * cp + 128);
            uint8x16_t q4_qs_cp_3 = vld1q_u8(q4_ptr[b].qs + sb * kQK_K + 16 * cp + 192);
            const int8x16_t q4_nibbles[2][4] = {
                {vreinterpretq_s8_u8(vandq_u8(q4_qs_cp_0, m4b)),
                 vreinterpretq_s8_u8(vandq_u8(q4_qs_cp_1, m4b)),
                 vreinterpretq_s8_u8(vandq_u8(q4_qs_cp_2, m4b)),
                 vreinterpretq_s8_u8(vandq_u8(q4_qs_cp_3, m4b))},
                {vreinterpretq_s8_u8(vshrq_n_u8(q4_qs_cp_0, 4)),
                 vreinterpretq_s8_u8(vshrq_n_u8(q4_qs_cp_1, 4)),
                 vreinterpretq_s8_u8(vshrq_n_u8(q4_qs_cp_2, 4)),
                 vreinterpretq_s8_u8(vshrq_n_u8(q4_qs_cp_3, 4))}};

            // Calculates the Qs muladd of every row pair (rp) rows 01 and 23
            // of q8 for each of the internal 32 qs subblock (blk)
            for (int rp = 0; rp < 2; rp++) {
              for (int blk = 0; blk < 2; blk++) {
                const int8x16_t* q8 = &q8s[rp][4 * blk];
                const int8x16_t* q4 = q4_nibbles[blk];
                int32x4_t accm = sb_acc[2 * rp + blk];
                // mul add for each qs in the same subblock
                for (int qs_offset = 0; qs_offset < 4; qs_offset++) {
                  accm = vmmlaq_s32(accm, q4[qs_offset], q8[qs_offset]);
                }
                sb_acc[2 * rp + blk] = accm;
              }
            }

            // Scales[i] corresponds to column i
            const int scale_offset = cp * 2;
            const int32_t scale_00 = q4sb_scales[0][scale_offset];
            const int32_t scale_01 = q4sb_scales[0][scale_offset + 1];
            const int32_t scale_10 = q4sb_scales[1][scale_offset];
            const int32_t scale_11 = q4sb_scales[1][scale_offset + 1];
            const int32x4_t block_scale_0 =
                vcombine_s32(vdup_n_s32(scale_00), vdup_n_s32(scale_01));
            const int32x4_t block_scale_1 =
                vcombine_s32(vdup_n_s32(scale_10), vdup_n_s32(scale_11));

            acc[cp] = vmlaq_s32(acc[cp], sb_acc[0], block_scale_0);
            acc[cp + 4] = vmlaq_s32(acc[cp + 4], sb_acc[2], block_scale_0);
            acc[cp] = vmlaq_s32(acc[cp], sb_acc[1], block_scale_1);
            acc[cp + 4] = vmlaq_s32(acc[cp + 4], sb_acc[3], block_scale_1);
          }

          // Multiply Acc bsum + mins
          for (int q8_row = 0; q8_row < 4; q8_row++) {
            // Each pair of subblocks share the same bsums
            // Load scalar bsum -> broadcast to a vector (vdupq_n_s16(s)).
            int16x4_t bsums_vec_lo = vdup_n_s16(bsums_arr[sb][q8_row * 2]);
            int16x4_t bsums_vec_hi = vdup_n_s16(bsums_arr[sb][q8_row * 2 + 1]);

            bias_acc[2 * q8_row] =
                vmlal_s16(bias_acc[2 * q8_row], bsums_vec_lo,
                          vget_low_s16(q4sb_mins[0]));
            bias_acc[2 * q8_row] =
                vmlal_s16(bias_acc[2 * q8_row], bsums_vec_hi,
                          vget_low_s16(q4sb_mins[1]));
            bias_acc[2 * q8_row + 1] =
                vmlal_s16(bias_acc[2 * q8_row + 1], bsums_vec_lo,
                          vget_high_s16(q4sb_mins[0]));
            bias_acc[2 * q8_row + 1] =
                vmlal_s16(bias_acc[2 * q8_row + 1], bsums_vec_hi,
                          vget_high_s16(q4sb_mins[1]));
          }
        }  // for sb

        // Reorder of i8mm output with bias and output layout
        for (int i = 0; i < 8; i++) {
          int32x2x2_t aux = vzip_s32(vget_low_s32(acc[i]), vget_high_s32(acc[i]));
          acc[i] = vcombine_s32(aux.val[0], aux.val[1]);
        }
        int32x4_t reorder_acc[8] = {
            vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1])),
            vcombine_s32(vget_low_s32(acc[2]), vget_low_s32(acc[3])),
            vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1])),
            vcombine_s32(vget_high_s32(acc[2]), vget_high_s32(acc[3])),
            vcombine_s32(vget_low_s32(acc[4]), vget_low_s32(acc[5])),
            vcombine_s32(vget_low_s32(acc[6]), vget_low_s32(acc[7])),
            vcombine_s32(vget_high_s32(acc[4]), vget_high_s32(acc[5])),
            vcombine_s32(vget_high_s32(acc[6]), vget_high_s32(acc[7])),
        };

        for (int i = 0; i < q8_k_blocklen; i++) {
          for (int j = 0; j < 2; j++) {
            float32x4_t q8_d = vdupq_n_f32(q8_ptr[b].d[i]);
            float32x4_t q4_dmin =
                vcvt_f32_f16(vld1_f16((const __fp16*)(q4_ptr[b].dmin + j * 4)));
            const float32x4_t dmins = vmulq_f32(q4_dmin, q8_d);

            float32x4_t q4_d =
                vcvt_f32_f16(vld1_f16((const __fp16*)(q4_ptr[b].d + j * 4)));
            const float32x4_t scale = vmulq_f32(q4_d, q8_d);

            acc_f32[2 * i + j] = vmlsq_f32(acc_f32[2 * i + j],
                                           vcvtq_f32_s32(bias_acc[2 * i + j]),
                                           dmins);
            acc_f32[2 * i + j] =
                vmlaq_f32(acc_f32[2 * i + j],
                          vcvtq_f32_s32(reorder_acc[2 * i + j]), scale);
          }
        }
      }  // for b

      // With the previous reorder, the tile is already in the correct memory layout.
      for (int i = 0; i < q8_k_blocklen; i++) {
        const int64_t row = y * q8_k_blocklen + i;
        for (int j = 0; j < 2; j++) {
          const int64_t col = x * 8 + j * 4;
          vst1q_f32(s + row * bs + col, acc_f32[2 * i + j]);
        }
      }
    }  // for x
  }  // for y
}

// ggml_gemv_q6_K_8x8_q8_K (arch/arm/repack.cpp:1570, NEON + dotprod). ONE
// activation row (plain BlockQ8_K).
void GemvQ6K8x8(float* s_row, const BlockQ6Kx8* wgroups, const BlockQ8_K* a_row,
                int64_t nblocks, int64_t xg0, int64_t xg1) {
  constexpr int col_pairs = 4;
  const uint8x16_t m4b = vdupq_n_u8(0x0f);
  const uint8x16_t mask_lo = vdupq_n_u8(0x03);
  const uint8x16_t mask_hi = vdupq_n_u8(0x30);

  // 1x8 tile = 2 x 4
  float32x4_t acc_f32[2];

  for (int64_t x = xg0; x < xg1; x++) {
    const BlockQ6Kx8* q6_ptr = wgroups + x * nblocks;

    acc_f32[0] = vdupq_n_f32(0);
    acc_f32[1] = vdupq_n_f32(0);

    for (int64_t b = 0; b < nblocks; b++) {
      float32x4_t q6_d_0 = vcvt_f32_f16(vld1_f16((const __fp16*)q6_ptr[b].d));
      float32x4_t q6_d_1 =
          vcvt_f32_f16(vld1_f16((const __fp16*)q6_ptr[b].d + 4));
      float32x4_t q8_d = vdupq_n_f32(a_row[b].d);
      float32x4_t sb_scale_0 = vmulq_f32(q6_d_0, q8_d);
      float32x4_t sb_scale_1 = vmulq_f32(q6_d_1, q8_d);

      int32x2_t acc[col_pairs];
      for (int i = 0; i < col_pairs; i++) {
        acc[i] = vdup_n_s32(0);
      }

      // Load all 16 scales once and widen to int16 (Q6_K has 16 scales per block)
      // Reused for bias and dequantization later
      int16_t q6_scales[16 * 8];
      for (int i = 0; i < 16; i++) {
        int16x8_t scales = vmovl_s8(vld1_s8(q6_ptr[b].scales + i * 8));
        vst1q_s16(q6_scales + i * 8, scales);
      }

      // Compute bias per column using q8 bsums and preloaded scales to skip the -32 shift
      int32x4_t bias_lo = vdupq_n_s32(0);
      int32x4_t bias_hi = vdupq_n_s32(0);

      // Load bsums in chunks of 4 to process with vectorized operations
      for (int i = 0; i < 16; i += 4) {
        int16x4_t bsums_vec = vld1_s16(a_row[b].bsums + i);
        int16x4_t scales_lo_0 = vld1_s16(q6_scales + (i + 0) * 8);
        int16x4_t scales_hi_0 = vld1_s16(q6_scales + (i + 0) * 8 + 4);
        int16x4_t scales_lo_1 = vld1_s16(q6_scales + (i + 1) * 8);
        int16x4_t scales_hi_1 = vld1_s16(q6_scales + (i + 1) * 8 + 4);
        int16x4_t scales_lo_2 = vld1_s16(q6_scales + (i + 2) * 8);
        int16x4_t scales_hi_2 = vld1_s16(q6_scales + (i + 2) * 8 + 4);
        int16x4_t scales_lo_3 = vld1_s16(q6_scales + (i + 3) * 8);
        int16x4_t scales_hi_3 = vld1_s16(q6_scales + (i + 3) * 8 + 4);

        bias_lo = vmlal_lane_s16(bias_lo, scales_lo_0, bsums_vec, 0);
        bias_hi = vmlal_lane_s16(bias_hi, scales_hi_0, bsums_vec, 0);
        bias_lo = vmlal_lane_s16(bias_lo, scales_lo_1, bsums_vec, 1);
        bias_hi = vmlal_lane_s16(bias_hi, scales_hi_1, bsums_vec, 1);
        bias_lo = vmlal_lane_s16(bias_lo, scales_lo_2, bsums_vec, 2);
        bias_hi = vmlal_lane_s16(bias_hi, scales_hi_2, bsums_vec, 2);
        bias_lo = vmlal_lane_s16(bias_lo, scales_lo_3, bsums_vec, 3);
        bias_hi = vmlal_lane_s16(bias_hi, scales_hi_3, bsums_vec, 3);
      }
      bias_lo = vshlq_n_s32(bias_lo, 5);
      bias_hi = vshlq_n_s32(bias_hi, 5);

      // Process two 128-value halves per superblock
      for (int half = 0; half < 2; half++) {
        const uint8_t* ql_base = q6_ptr[b].ql + half * 512;
        const uint8_t* qh_base = q6_ptr[b].qh + half * 256;

        for (int sb = 0; sb < kQK_K / 64; sb++) {
          const int8_t* q8_base_l = a_row[b].qs + half * 128 + sb * 16;
          const int8_t* q8_base_h = q8_base_l + 64;

          // Load and duplicate q8 values (each register covers two interleaved columns of q6)
          int8x16_t q8_l[2];
          int8x16_t q8_h[2];
          for (int i = 0; i < 2; i++) {
            q8_l[i] = (int8x16_t)vld1q_dup_s64((const int64_t*)(q8_base_l + i * 8));
            q8_h[i] = (int8x16_t)vld1q_dup_s64((const int64_t*)(q8_base_h + i * 8));
          }

          const int ql_off_base = sb * kQK_K / 2;
          const int qh_off_base = ql_off_base & 255;  // wraps after 256 bytes

          // Load 4 vectors at once (64 bytes each for ql_0, ql_1, qh_0, qh_1)
          uint8x16x4_t q6_ql_0 = vld1q_u8_x4(ql_base + ql_off_base);
          uint8x16x4_t q6_ql_1 = vld1q_u8_x4(ql_base + ql_off_base + 64);
          uint8x16x4_t q6_qh_0 = vld1q_u8_x4(qh_base + qh_off_base);
          uint8x16x4_t q6_qh_1 = vld1q_u8_x4(qh_base + qh_off_base + 64);

          // Adjust qh for subblocks 2 and 3 (shift right by 2)
          if (sb > 1) {
            q6_qh_0.val[0] = vshrq_n_u8(q6_qh_0.val[0], 2);
            q6_qh_0.val[1] = vshrq_n_u8(q6_qh_0.val[1], 2);
            q6_qh_0.val[2] = vshrq_n_u8(q6_qh_0.val[2], 2);
            q6_qh_0.val[3] = vshrq_n_u8(q6_qh_0.val[3], 2);
            q6_qh_1.val[0] = vshrq_n_u8(q6_qh_1.val[0], 2);
            q6_qh_1.val[1] = vshrq_n_u8(q6_qh_1.val[1], 2);
            q6_qh_1.val[2] = vshrq_n_u8(q6_qh_1.val[2], 2);
            q6_qh_1.val[3] = vshrq_n_u8(q6_qh_1.val[3], 2);
          }

          // Process column pairs (0-1, 2-3, 4-5, 6-7)
          for (int cp = 0; cp < col_pairs; cp++) {
            const uint8x16_t q6_qs_cp_0_l = q6_ql_0.val[cp];
            const uint8x16_t q6_qs_cp_1_l = q6_ql_1.val[cp];
            const uint8x16_t q6_qs_cp_0_h = q6_qh_0.val[cp];
            const uint8x16_t q6_qs_cp_1_h = q6_qh_1.val[cp];

            // Extract high 2 bits for upper nibble reconstruction
            const uint8x16_t q6_qs_cp_0_hh = vandq_u8(q6_qs_cp_0_h, mask_hi);
            const uint8x16_t q6_qs_cp_1_hh = vandq_u8(q6_qs_cp_1_h, mask_hi);

            // q6 = (low4 | high2<<4), without -32 bias (handled via bsums)
            const int8x16_t q6_l0 = vreinterpretq_s8_u8(
                vsliq_n_u8(vandq_u8(q6_qs_cp_0_l, m4b),
                           vandq_u8(q6_qs_cp_0_h, mask_lo), 4));
            const int8x16_t q6_l1 = vreinterpretq_s8_u8(
                vsliq_n_u8(vandq_u8(q6_qs_cp_1_l, m4b),
                           vandq_u8(q6_qs_cp_1_h, mask_lo), 4));
            const int8x16_t q6_h0 = vreinterpretq_s8_u8(
                vorrq_u8(vshrq_n_u8(q6_qs_cp_0_l, 4), q6_qs_cp_0_hh));
            const int8x16_t q6_h1 = vreinterpretq_s8_u8(
                vorrq_u8(vshrq_n_u8(q6_qs_cp_1_l, 4), q6_qs_cp_1_hh));

            int32x4_t sb_acc_l = vdupq_n_s32(0);
            sb_acc_l = vdotq_s32(sb_acc_l, q6_l0, q8_l[0]);
            sb_acc_l = vdotq_s32(sb_acc_l, q6_l1, q8_l[1]);

            int32x4_t sb_acc_h = vdupq_n_s32(0);
            sb_acc_h = vdotq_s32(sb_acc_h, q6_h0, q8_h[0]);
            sb_acc_h = vdotq_s32(sb_acc_h, q6_h1, q8_h[1]);

            // Pairwise add to get per-column sums: [col0, col1]
            int32x2_t sum_l =
                vpadd_s32(vget_low_s32(sb_acc_l), vget_high_s32(sb_acc_l));
            int32x2_t sum_h =
                vpadd_s32(vget_low_s32(sb_acc_h), vget_high_s32(sb_acc_h));

            const int scale_idx_l = half * 8 + sb;
            const int scale_idx_h = half * 8 + sb + 4;

            // Access scales using array indexing (scales are interleaved by column)
            const int32x2_t scale_vec_l = {
                (int32_t)q6_scales[scale_idx_l * 8 + cp * 2],
                (int32_t)q6_scales[scale_idx_l * 8 + cp * 2 + 1]};
            const int32x2_t scale_vec_h = {
                (int32_t)q6_scales[scale_idx_h * 8 + cp * 2],
                (int32_t)q6_scales[scale_idx_h * 8 + cp * 2 + 1]};

            // Accumulate scaled results
            acc[cp] = vmla_s32(acc[cp], sum_l, scale_vec_l);
            acc[cp] = vmla_s32(acc[cp], sum_h, scale_vec_h);
          }
        }
      }  // for half

      // Bias correction
      acc[0] = vsub_s32(acc[0], vget_low_s32(bias_lo));
      acc[1] = vsub_s32(acc[1], vget_high_s32(bias_lo));
      acc[2] = vsub_s32(acc[2], vget_low_s32(bias_hi));
      acc[3] = vsub_s32(acc[3], vget_high_s32(bias_hi));

      // Apply superblock scale (no mins for q6_K)
      // acc[cp] has [c0, c1]
      float32x2_t w_01 = vmul_f32(vcvt_f32_s32(acc[0]), vget_low_f32(sb_scale_0));
      float32x2_t w_23 = vmul_f32(vcvt_f32_s32(acc[1]), vget_high_f32(sb_scale_0));
      float32x2_t w_45 = vmul_f32(vcvt_f32_s32(acc[2]), vget_low_f32(sb_scale_1));
      float32x2_t w_67 = vmul_f32(vcvt_f32_s32(acc[3]), vget_high_f32(sb_scale_1));

      acc_f32[0] = vaddq_f32(acc_f32[0], vcombine_f32(w_01, w_23));
      acc_f32[1] = vaddq_f32(acc_f32[1], vcombine_f32(w_45, w_67));
    }  // for b

    vst1q_f32(s_row + x * 8, acc_f32[0]);
    vst1q_f32(s_row + x * 8 + 4, acc_f32[1]);
  }  // for x
}

// ggml_gemm_q6_K_8x8_q8_K (arch/arm/repack.cpp:4984, NEON + i8mm arm). FOUR
// activation rows (BlockQ8Kx4 interleave) against 8-column interleaved tiles.
void GemmQ6K8x8(float* s, int64_t bs, const BlockQ6Kx8* wgroups,
                const BlockQ8Kx4* agroups, int64_t mgroups, int64_t nblocks,
                int64_t xg0, int64_t xg1) {
  constexpr int q8_k_blocklen = 4;
  const uint8x16_t m4b = vdupq_n_u8(0x0f);
  const uint8x16_t mask_lo = vdupq_n_u8(0x03);
  const uint8x16_t mask_hi = vdupq_n_u8(0x30);
  const int8x16_t m32s = vdupq_n_s8(32);

  // 8 accumulators: 4 q8 rows x 2 col groups (0-3, 4-7)
  float32x4_t acc_f32[8];

  for (int64_t y = 0; y < mgroups; y++) {
    const BlockQ8Kx4* q8_ptr = agroups + y * nblocks;

    for (int64_t x = xg0; x < xg1; x++) {
      const BlockQ6Kx8* q6_ptr = wgroups + x * nblocks;

      for (int i = 0; i < 8; i++) {
        acc_f32[i] = vdupq_n_f32(0);
      }

      for (int64_t b = 0; b < nblocks; b++) {
        int32x4_t acc[8];  // rows 01 stored in [0][1][2][3], rows 23 stored in [4][5][6][7]
        for (int i = 0; i < 8; i++) {
          acc[i] = vdupq_n_s32(0);
        }

        // Q6_K has simple 8-bit scales, 16 per block (one per 16 values)
        // Reused for bias and dequantization later
        int16_t q6_scales[16 * 8];
        for (int i = 0; i < 16; ++i) {
          int16x8_t s16 = vmovl_s8(vld1_s8(q6_ptr[b].scales + i * 8));
          vst1q_s16(q6_scales + i * 8, s16);
        }

        // Process two 128-value halves per superblock
        for (int half = 0; half < 2; half++) {
          const uint8_t* ql_base = q6_ptr[b].ql + half * 512;
          const uint8_t* qh_base = q6_ptr[b].qh + half * 256;

          // A subblock (sb) is a set of weights that share the scale
          // Since q6_K scales are per 16 elements
          for (int sb = 0; sb < kQK_K / 64; sb++) {
            // Q6_K weight index increasing by 64 instead of 32 requires
            // loading various q8 memory regions
            const int8_t* q8_base_l = q8_ptr[b].qs + half * 512 + sb * 64;
            const int8_t* q8_base_h = q8_ptr[b].qs + half * 512 + 256 + sb * 64;

            int8x16_t q8_l_01[2];
            int8x16_t q8_l_23[2];
            for (int i = 0; i < 2; i++) {
              const int offset = i * 32;
              q8_l_01[i] = vld1q_s8(q8_base_l + offset);       // 0..7 & 8..15 (r01)
              q8_l_23[i] = vld1q_s8(q8_base_l + offset + 16);  // 0..7 & 8..15 (r23)
            }

            int8x16_t q8_h_01[2];
            int8x16_t q8_h_23[2];
            for (int i = 0; i < 2; i++) {
              const int offset = i * 32;
              q8_h_01[i] = vld1q_s8(q8_base_h + offset);
              q8_h_23[i] = vld1q_s8(q8_base_h + offset + 16);
            }

            const int ql_off_base = sb * kQK_K / 2;

            uint8x16_t q6_ql_0[4];
            uint8x16_t q6_ql_1[4];
            for (int k = 0; k < 4; k++) {
              q6_ql_0[k] = vld1q_u8(ql_base + ql_off_base + 16 * k);
              q6_ql_1[k] = vld1q_u8(ql_base + ql_off_base + 64 + 16 * k);
            }

            const int qh_off_base = (sb * kQK_K / 2) & 255;  // wrap after 256 bytes
            uint8x16_t q6_qh_0[4];
            uint8x16_t q6_qh_1[4];
            for (int k = 0; k < 4; k++) {
              q6_qh_0[k] = vld1q_u8(qh_base + qh_off_base + 16 * k);
              q6_qh_1[k] = vld1q_u8(qh_base + qh_off_base + 64 + 16 * k);
            }

            // Adjust for the proper high bits (Sb 2 and 3)
            if (sb > 1) {
              for (int k = 0; k < 4; k++) {
                q6_qh_0[k] = vshrq_n_u8(q6_qh_0[k], 2);
                q6_qh_1[k] = vshrq_n_u8(q6_qh_1[k], 2);
              }
            }

            // Process column pairs (0-1, 2-3, 4-5, 6-7)
            for (int cp = 0; cp < 4; cp++) {
              const uint8x16_t q6_qs_cp_0_l = q6_ql_0[cp];
              const uint8x16_t q6_qs_cp_1_l = q6_ql_1[cp];
              const uint8x16_t q6_qs_cp_0_h = q6_qh_0[cp];
              const uint8x16_t q6_qs_cp_1_h = q6_qh_1[cp];

              // Extract high 2 bits for upper nibble reconstruction
              const uint8x16_t q6_qs_cp_0_hh = vandq_u8(q6_qs_cp_0_h, mask_hi);
              const uint8x16_t q6_qs_cp_1_hh = vandq_u8(q6_qs_cp_1_h, mask_hi);

              // q6 = (low4 | high2<<4) - 32
              const int8x16_t q6_l0 = vsubq_s8(
                  vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(q6_qs_cp_0_l, m4b),
                                                 vandq_u8(q6_qs_cp_0_h, mask_lo),
                                                 4)),
                  m32s);
              const int8x16_t q6_l1 = vsubq_s8(
                  vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(q6_qs_cp_1_l, m4b),
                                                 vandq_u8(q6_qs_cp_1_h, mask_lo),
                                                 4)),
                  m32s);
              const int8x16_t q6_h0 = vsubq_s8(
                  vreinterpretq_s8_u8(
                      vorrq_u8(vshrq_n_u8(q6_qs_cp_0_l, 4), q6_qs_cp_0_hh)),
                  m32s);
              const int8x16_t q6_h1 = vsubq_s8(
                  vreinterpretq_s8_u8(
                      vorrq_u8(vshrq_n_u8(q6_qs_cp_1_l, 4), q6_qs_cp_1_hh)),
                  m32s);

              // row pair 0, base_l
              int32x4_t sb_acc_0l =
                  vmmlaq_s32(vdupq_n_s32(0), q6_l0, q8_l_01[0]);
              sb_acc_0l = vmmlaq_s32(sb_acc_0l, q6_l1, q8_l_01[1]);
              // row pair 0, base_h
              int32x4_t sb_acc_0h =
                  vmmlaq_s32(vdupq_n_s32(0), q6_h0, q8_h_01[0]);
              sb_acc_0h = vmmlaq_s32(sb_acc_0h, q6_h1, q8_h_01[1]);
              // row pair 1, base_l
              int32x4_t sb_acc_1l =
                  vmmlaq_s32(vdupq_n_s32(0), q6_l0, q8_l_23[0]);
              sb_acc_1l = vmmlaq_s32(sb_acc_1l, q6_l1, q8_l_23[1]);
              // row pair 1, base_h
              int32x4_t sb_acc_1h =
                  vmmlaq_s32(vdupq_n_s32(0), q6_h0, q8_h_23[0]);
              sb_acc_1h = vmmlaq_s32(sb_acc_1h, q6_h1, q8_h_23[1]);

              const int scale_idx_l = half * 8 + sb;
              const int scale_idx_h = half * 8 + sb + 4;

              const int32x4_t scale_vec_l = {
                  q6_scales[scale_idx_l * 8 + cp * 2 + 0],
                  q6_scales[scale_idx_l * 8 + cp * 2 + 0],
                  q6_scales[scale_idx_l * 8 + cp * 2 + 1],
                  q6_scales[scale_idx_l * 8 + cp * 2 + 1],
              };
              const int32x4_t scale_vec_h = {
                  q6_scales[scale_idx_h * 8 + cp * 2 + 0],
                  q6_scales[scale_idx_h * 8 + cp * 2 + 0],
                  q6_scales[scale_idx_h * 8 + cp * 2 + 1],
                  q6_scales[scale_idx_h * 8 + cp * 2 + 1],
              };

              acc[cp] = vmlaq_s32(acc[cp], sb_acc_0l, scale_vec_l);
              acc[cp] = vmlaq_s32(acc[cp], sb_acc_0h, scale_vec_h);
              acc[cp + 4] = vmlaq_s32(acc[cp + 4], sb_acc_1l, scale_vec_l);
              acc[cp + 4] = vmlaq_s32(acc[cp + 4], sb_acc_1h, scale_vec_h);
            }
          }
        }  // for half

        // Reorder i8mm output to match memory layout
        for (int i = 0; i < 8; i++) {
          int32x2x2_t aux = vzip_s32(vget_low_s32(acc[i]), vget_high_s32(acc[i]));
          acc[i] = vcombine_s32(aux.val[0], aux.val[1]);
        }
        int32x4_t reorder_acc[8] = {
            vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1])),
            vcombine_s32(vget_low_s32(acc[2]), vget_low_s32(acc[3])),
            vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1])),
            vcombine_s32(vget_high_s32(acc[2]), vget_high_s32(acc[3])),
            vcombine_s32(vget_low_s32(acc[4]), vget_low_s32(acc[5])),
            vcombine_s32(vget_low_s32(acc[6]), vget_low_s32(acc[7])),
            vcombine_s32(vget_high_s32(acc[4]), vget_high_s32(acc[5])),
            vcombine_s32(vget_high_s32(acc[6]), vget_high_s32(acc[7])),
        };

        // Apply superblock scale (no mins for q6_K)
        for (int i = 0; i < q8_k_blocklen; i++) {
          for (int j = 0; j < 2; j++) {
            float32x4_t q8_d = vdupq_n_f32(q8_ptr[b].d[i]);
            float32x4_t q6_d =
                vcvt_f32_f16(vld1_f16((const __fp16*)(q6_ptr[b].d + j * 4)));
            const float32x4_t scale = vmulq_f32(q6_d, q8_d);

            acc_f32[2 * i + j] =
                vmlaq_f32(acc_f32[2 * i + j],
                          vcvtq_f32_s32(reorder_acc[2 * i + j]), scale);
          }
        }
      }  // for b

      // Store results
      for (int i = 0; i < q8_k_blocklen; i++) {
        const int64_t row = y * q8_k_blocklen + i;
        for (int j = 0; j < 2; j++) {
          const int64_t col = x * 8 + j * 4;
          vst1q_f32(s + row * bs + col, acc_f32[2 * i + j]);
        }
      }
    }  // for x
  }  // for y
}

}  // namespace

namespace {

// The Q4_K/Q6_K repack driver (the oracle's forward_mul_mat shape). out[M,N],
// a[M,K], b a repacked Q4_K/Q6_K weight (N % 8 == 0, K % 256 == 0).
void KQuantRepackMatmul(Tensor& out, const Tensor& a, const Tensor& b) {
  const int64_t m = a.shape[0];
  const int64_t k = a.shape[1];
  const int64_t n = b.shape[0];
  VT_CHECK(n % 8 == 0 && k % kQK_K == 0,
           "quant_repack_matmul: K-quant repack requires N%8 and K%256");
  const int64_t nblocks = k / kQK_K;
  const int64_t a_rs = a.stride[0];

  // Output: f32 directly when possible, else through an f32 scratch (the
  // layout mirrors the Q8_0 driver; MatmulBTQuant guarantees `out` contiguous).
  const bool out_is_f32 = (out.dtype == DType::kF32);
  std::vector<float> out_scratch;
  float* s;
  if (out_is_f32) {
    s = out.Ptr<float>();
  } else {
    out_scratch.resize(static_cast<size_t>(m) * n);
    s = out_scratch.data();
  }
  const int64_t bs = n;
  const int64_t ncol_groups = n / 8;
  const bool is_q4k = (b.dtype == DType::kQ4_K);

  // Rows > 3: the i8mm gemm over 4-row groups.
  const int64_t mgroups = m / 4;
  if (mgroups > 0) {
    const size_t group_bytes = static_cast<size_t>(nblocks) * sizeof(BlockQ8Kx4);
    std::vector<uint8_t> act(static_cast<size_t>(mgroups) * group_bytes);
    std::vector<float> rows(static_cast<size_t>(4) * k);
    for (int64_t g = 0; g < mgroups; ++g) {
      for (int r = 0; r < 4; ++r) {
        const int64_t i = g * 4 + r;
        float* row = rows.data() + static_cast<size_t>(r) * k;
        for (int64_t p = 0; p < k; ++p) row[p] = LoadActF32(a, i * a_rs + p);
      }
      QuantizeRowQ8K4x8Fused(rows.data(),
                             act.data() + static_cast<size_t>(g) * group_bytes,
                             k);
    }
    const void* wgroups = b.data;
    if (is_q4k) {
      ParallelForRows(CurrentThreadpool(), ncol_groups,
                      [&](int64_t xg0, int64_t xg1) {
                        GemmQ4K8x8(s, bs,
                                   reinterpret_cast<const BlockQ4Kx8*>(wgroups),
                                   reinterpret_cast<const BlockQ8Kx4*>(act.data()),
                                   mgroups, nblocks, xg0, xg1);
                      });
    } else {
      ParallelForRows(CurrentThreadpool(), ncol_groups,
                      [&](int64_t xg0, int64_t xg1) {
                        GemmQ6K8x8(s, bs,
                                   reinterpret_cast<const BlockQ6Kx8*>(wgroups),
                                   reinterpret_cast<const BlockQ8Kx4*>(act.data()),
                                   mgroups, nblocks, xg0, xg1);
                      });
    }
  }

  // Leftover rows (m % 4) AND the whole decode regime (m <= 3): the dotprod
  // gemv, one plain-q8_K activation row at a time (the oracle's fused
  // QuantizeRowQ8KFused, the arm that reproduces the oracle binary's bytes).
  const int64_t gemm_rows = mgroups * 4;
  if (gemm_rows < m) {
    const size_t act_row_bytes = static_cast<size_t>(nblocks) * sizeof(BlockQ8_K);
    std::vector<uint8_t> arow(act_row_bytes);
    std::vector<float> row(static_cast<size_t>(k));
    for (int64_t i = gemm_rows; i < m; ++i) {
      for (int64_t p = 0; p < k; ++p) row[p] = LoadActF32(a, i * a_rs + p);
      QuantizeRowQ8KFused(row.data(), arow.data(), k);
      float* s_row = s + i * bs;
      if (is_q4k) {
        ParallelForRows(CurrentThreadpool(), ncol_groups,
                        [&](int64_t xg0, int64_t xg1) {
                          GemvQ4K8x8(s_row,
                                     reinterpret_cast<const BlockQ4Kx8*>(b.data),
                                     reinterpret_cast<const BlockQ8_K*>(arow.data()),
                                     nblocks, xg0, xg1);
                        });
      } else {
        ParallelForRows(CurrentThreadpool(), ncol_groups,
                        [&](int64_t xg0, int64_t xg1) {
                          GemvQ6K8x8(s_row,
                                     reinterpret_cast<const BlockQ6Kx8*>(b.data),
                                     reinterpret_cast<const BlockQ8_K*>(arow.data()),
                                     nblocks, xg0, xg1);
                        });
      }
    }
  }

  if (!out_is_f32) {
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        StoreOutF32(out, i * n + j, out_scratch[static_cast<size_t>(i) * n + j]);
      }
    }
  }
}

}  // namespace

// ggml's RUNTIME activation quantizer on this host family is the NEON one
// (ggml-cpu/arch/arm/quants.c:43 quantize_row_q8_0, and repack.cpp:201
// ggml_quantize_mat_q8_0_4x8, whose per-row blocks use the same arithmetic):
// both convert with vcvtnq_s32_f32, whose ties go to EVEN. The scalar
// reference (quantize_row_q8_0_ref, roundf) ties away from zero, and the two
// disagree on exact .5 products — inkling2's oracle capture hits one such
// tie, which corrupts a whole gemm row. The magic-number trick rounds in the
// FPU's current rounding mode (nearest-even), matching vcvtnq bit-for-bit
// for |v| <= 127 (ggml-cpu/ggml-cpu.c nearest_int shape).
void QuantizeRowQ8_0Runtime(const float* x, BlockQ8_0* y, int64_t k) {
  const int64_t nb = k / kQK8_0;
  for (int64_t i = 0; i < nb; i++) {
    float amax = 0.0f;
    for (int j = 0; j < kQK8_0; j++) {
      const float av = std::fabs(x[i * kQK8_0 + j]);
      amax = amax > av ? amax : av;
    }
    const float d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f / d : 0.0f;
    const uint16_t dh = F32ToF16(d);
    std::memcpy(&y[i].d, &dh, sizeof(dh));
    for (int j = 0; j < kQK8_0; ++j) {
      const float v = x[i * kQK8_0 + j] * id + 12582912.0f;
      int q = 0;
      std::memcpy(&q, &v, sizeof(int));
      y[i].qs[j] = static_cast<int8_t>((q & 0x007fffff) - 0x00400000);
    }
  }
}

bool QuantRepackActive() {
  static const bool v = [] {
    const char* e = std::getenv("VT_CPU_QUANT_REPACK");
    bool enabled = false;
    std::string error;
    VT_CHECK(ResolveArmIsaToggle(DetectArmIsaCaps(), ArmIsaTier::kI8mm,
                                e == nullptr ? "auto" : e, &enabled, &error),
             error);
    return enabled;
  }();
  return v;
}

void QuantRepackMatmul(Tensor& out, const Tensor& a, const Tensor& b) {
  if (b.dtype == DType::kQ4_K || b.dtype == DType::kQ6_K) {
    // QUANT-GGUF-CIQ-GEMM: the K-quant twins mirror the pinned oracle's
    // dispatch exactly — rows <= 3 the dotprod gemv over plain q8_K rows,
    // rows > 3 the i8mm 4-row gemm over BlockQ8Kx4 groups with the leftover
    // rows back on the gemv. The activation quantizers are the oracle-binary
    // fused-nearest_int arms (see vt/quant.h).
    VT_CHECK(b.repacked, "quant_repack_matmul: weight must be repacked");
    KQuantRepackMatmul(out, a, b);
    return;
  }
  VT_CHECK(b.repacked && b.dtype == DType::kQ8_0,
           "quant_repack_matmul: weight must be a repacked q8_0 tensor");
  const int64_t m = a.shape[0];
  const int64_t k = a.shape[1];
  const int64_t n = b.shape[0];
  const int64_t nblocks = k / kQK8_0;
  const int64_t a_rs = a.stride[0];
  VT_CHECK(n % kQ8_0xNrowsInterleaved == 0 && k % kQK8_0 == 0,
           "quant_repack_matmul: N%4 and K%32 required (repack eligibility)");

  // Activation quantization must be ggml's RUNTIME tier (nearest-even ties,
  // QuantizeRowQ8_0Runtime above), not the scalar reference the QuantTraits
  // table carries: the i8mm gemm consumes ggml_quantize_mat_q8_0_4x8-shaped
  // rows and the gemv consumes quantize_row_q8_0-shaped rows, and both round
  // ties to even on this host family.
  const BlockQ8_0x4* wgroups = reinterpret_cast<const BlockQ8_0x4*>(b.data);

  // Output: write f32 directly when possible, else into an f32 scratch that is
  // converted to bf16 at the end. MatmulBTQuant guarantees `out` contiguous, so
  // the f32 row stride is exactly N.
  const bool out_is_f32 = (out.dtype == DType::kF32);
  std::vector<float> out_scratch;
  float* s;
  if (out_is_f32) {
    s = out.Ptr<float>();
  } else {
    out_scratch.resize(static_cast<size_t>(m) * n);
    s = out_scratch.data();
  }
  const int64_t bs = n;
  const int64_t ncol_groups = n / kQ8_0xNrowsInterleaved;

  // Prefill: activation rows in groups of 4 -> the i8mm gemm.
  const int64_t mgroups = m / kQ8_0xNrowsInterleaved;
  if (mgroups > 0) {
    // Interleave the first mgroups*4 activation rows into group-major
    // BlockQ8_0x4, quantizing each row with the SAME from_float as tier-0.
    std::vector<uint8_t> act(static_cast<size_t>(mgroups) * nblocks *
                             sizeof(BlockQ8_0x4));
    BlockQ8_0x4* actb = reinterpret_cast<BlockQ8_0x4*>(act.data());
    std::vector<BlockQ8_0> tmp(static_cast<size_t>(kQ8_0xNrowsInterleaved) * nblocks);
    std::vector<float> row(static_cast<size_t>(k));
    for (int64_t g = 0; g < mgroups; ++g) {
      for (int r = 0; r < kQ8_0xNrowsInterleaved; ++r) {
        const int64_t i = g * kQ8_0xNrowsInterleaved + r;
        for (int64_t p = 0; p < k; ++p) row[p] = LoadActF32(a, i * a_rs + p);
        QuantizeRowQ8_0Runtime(row.data(), tmp.data() + r * nblocks, k);
      }
      InterleaveQ8_0Rows4(tmp.data() + 0 * nblocks, tmp.data() + 1 * nblocks,
                          tmp.data() + 2 * nblocks, tmp.data() + 3 * nblocks,
                          actb + g * nblocks, nblocks);
    }
    ParallelForRows(CurrentThreadpool(), ncol_groups,
                    [&](int64_t xg0, int64_t xg1) {
                      GemmTileQ8_0(s, bs, wgroups, actb, mgroups, nblocks, xg0,
                                   xg1);
                    });
  }

  // Leftover rows (m % 4, includes decode m == 1): the i8mm/dotprod gemv, one
  // plain-q8_0 activation row at a time.
  const int64_t mg_rows = mgroups * kQ8_0xNrowsInterleaved;
  if (mg_rows < m) {
    for (int64_t i = mg_rows; i < m; ++i) {
      std::vector<BlockQ8_0> arow(static_cast<size_t>(nblocks));
      std::vector<float> row(static_cast<size_t>(k));
      for (int64_t p = 0; p < k; ++p) row[p] = LoadActF32(a, i * a_rs + p);
      QuantizeRowQ8_0Runtime(row.data(), arow.data(), k);
      float* s_row = s + i * bs;
      ParallelForRows(CurrentThreadpool(), ncol_groups,
                      [&](int64_t xg0, int64_t xg1) {
                        GemvRowQ8_0(s_row, wgroups, arow.data(), nblocks, xg0,
                                    xg1);
                      });
    }
  }

  if (!out_is_f32) {
    for (int64_t i = 0; i < m; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        StoreOutF32(out, i * n + j, out_scratch[static_cast<size_t>(i) * n + j]);
      }
    }
  }
}

}  // namespace vt::cpu

#else  // no aarch64 i8mm — stubs; the loader never repacks, so these are inert.

#include "vt/tensor.h"

namespace vt::cpu {
bool QuantRepackActive() { return false; }
void QuantRepackMatmul(Tensor&, const Tensor&, const Tensor&) {
  VT_CHECK(false, "quant_repack_matmul: repack tier is not built on this target");
}
}  // namespace vt::cpu

#endif
