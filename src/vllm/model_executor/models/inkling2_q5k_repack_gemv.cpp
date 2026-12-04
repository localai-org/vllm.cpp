// See inkling2_q5k_repack_gemv.h for the transcription anchors and the
// bitwise evidence. The two kernels below are verbatim transcriptions of the
// pinned oracle (llama.cpp abca69200); every named constant and accumulation
// order is the executed binary's, not a reformulation.
#include "vllm/model_executor/models/inkling2_q5k_repack_gemv.h"

#include <cstdlib>
#include <cstring>

#include "vt/cpu/cpu_isa_arm.h"

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#define INKLING2_Q5K_DOT 1
#endif

namespace vllm {
namespace inkling2_q5k {
namespace {

constexpr int kQKK = 256;            // QK_K
constexpr int kScaleBytes = 12;      // K_SCALE_SIZE
constexpr int kQ5KBlock = 176;       // sizeof(block_q5_K)
constexpr int kQ5Kx8Block = 1408;    // sizeof(block_q5_Kx8)
constexpr int kQ8KBlock = 292;       // sizeof(block_q8_K)
constexpr int kRowsInterleaved = 8;  // ncols_interleaved

struct BlockQ5K {
  uint16_t d, dmin;
  uint8_t scales[kScaleBytes];
  uint8_t qh[kQKK / 8];
  uint8_t qs[kQKK / 2];
};

struct BlockQ5Kx8 {
  uint16_t d[8];
  uint16_t dmin[8];
  uint8_t scales[96];
  uint8_t qh[kQKK];
  uint8_t qs[kQKK * 4];
};

struct BlockQ8K {
  float d;
  int8_t qs[kQKK];
  int16_t bsums[kQKK / 16];
};

static_assert(sizeof(BlockQ5K) == kQ5KBlock, "q5_K block size");
static_assert(sizeof(BlockQ5Kx8) == kQ5Kx8Block, "q5_Kx8 block size");
static_assert(sizeof(BlockQ8K) == kQ8KBlock, "q8_K block size");

// Verbatim: ggml-cpu/repack.cpp:3349 make_block_q5_Kx8(in, 8).
void MakeBlockQ5Kx8(const BlockQ5K* in, BlockQ5Kx8* out) {
  constexpr unsigned int kInterleave = 8;  // blck_size_interleave
  for (int i = 0; i < 8; i++) out->d[i] = in[i].d;
  for (int i = 0; i < 8; i++) out->dmin[i] = in[i].dmin;
  const int end = kQKK * 4 / kInterleave;
  for (int i = 0; i < end; ++i) {
    const int src_id = i % 8;
    const int src_offset = (i / 8) * kInterleave;
    const int dst_offset = i * kInterleave;
    std::memcpy(&out->qs[dst_offset], &in[src_id].qs[src_offset], kInterleave);
  }
  for (int i = 0; i < end / 4; ++i) {
    const int src_id = i % 8;
    const int src_offset = (i / 8) * kInterleave;
    const int dst_offset = i * kInterleave;
    std::memcpy(&out->qh[dst_offset], &in[src_id].qh[src_offset], kInterleave);
  }
  uint8_t s[8], m[8];
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 8; j++) {
      s[j] = in[j].scales[i] & 63;
      m[j] = in[j].scales[i + 4] & 63;
    }
    out->scales[i * 12 + 0] = (s[0] & 63) + ((s[4] & 48) << 2);
    out->scales[i * 12 + 1] = (s[1] & 63) + ((s[5] & 48) << 2);
    out->scales[i * 12 + 2] = (s[2] & 63) + ((s[6] & 48) << 2);
    out->scales[i * 12 + 3] = (s[3] & 63) + ((s[7] & 48) << 2);
    out->scales[i * 12 + 4] = (m[0] & 63) + ((m[4] & 48) << 2);
    out->scales[i * 12 + 5] = (m[1] & 63) + ((m[5] & 48) << 2);
    out->scales[i * 12 + 6] = (m[2] & 63) + ((m[6] & 48) << 2);
    out->scales[i * 12 + 7] = (m[3] & 63) + ((m[7] & 48) << 2);
    out->scales[i * 12 + 8] = (s[4] & 15) + ((m[4] & 15) << 4);
    out->scales[i * 12 + 9] = (s[5] & 15) + ((m[5] & 15) << 4);
    out->scales[i * 12 + 10] = (s[6] & 15) + ((m[6] & 15) << 4);
    out->scales[i * 12 + 11] = (s[7] & 15) + ((m[7] & 15) << 4);
  }
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 8; j++) {
      s[j] = ((in[j].scales[i] & 192) >> 2) | (in[j].scales[i + 8] & 15);
      m[j] = ((in[j].scales[i + 4] & 192) >> 2) |
             ((in[j].scales[i + 8] & 240) >> 4);
    }
    out->scales[i * 12 + 48] = (s[0] & 63) + ((s[4] & 48) << 2);
    out->scales[i * 12 + 49] = (s[1] & 63) + ((s[5] & 48) << 2);
    out->scales[i * 12 + 50] = (s[2] & 63) + ((s[6] & 48) << 2);
    out->scales[i * 12 + 51] = (s[3] & 63) + ((s[7] & 48) << 2);
    out->scales[i * 12 + 52] = (m[0] & 63) + ((m[4] & 48) << 2);
    out->scales[i * 12 + 53] = (m[1] & 63) + ((m[5] & 48) << 2);
    out->scales[i * 12 + 54] = (m[2] & 63) + ((m[6] & 48) << 2);
    out->scales[i * 12 + 55] = (m[3] & 63) + ((m[7] & 48) << 2);
    out->scales[i * 12 + 56] = (s[4] & 15) + ((m[4] & 15) << 4);
    out->scales[i * 12 + 57] = (s[5] & 15) + ((m[5] & 15) << 4);
    out->scales[i * 12 + 58] = (s[6] & 15) + ((m[6] & 15) << 4);
    out->scales[i * 12 + 59] = (s[7] & 15) + ((m[7] & 15) << 4);
  }
}

}  // namespace

bool GemvActive() {
  static const bool v = [] {
    const char* e = std::getenv("VT_CPU_INKLING2_Q5K_DOT");
    if (e != nullptr && std::strcmp(e, "0") == 0) return false;
#if defined(INKLING2_Q5K_DOT)
    // Same HWCAP probe the other NEON quant tiers gate on; bypassing it on a
    // non-DotProd host would SIGILL at the first sdot.
    return vt::cpu::ArmIsaTierSupported(vt::cpu::DetectArmIsaCaps(),
                                        vt::cpu::ArmIsaTier::kDotProd);
#else
    return false;
#endif
  }();
  return v;
}

void RepackQ5KExpert(const uint8_t* src, int64_t rows, int64_t cols,
                     uint8_t* dst) {
  // Verbatim structure: ggml-cpu/repack.cpp:3730 repack_q5_K_to_q5_K_8_bl
  // (interleave_block 8): for each group of 8 rows, for each k-block,
  // gather the 8 per-row blocks and emit one q5_Kx8.
  const int64_t nblocks = cols / kQKK;
  const BlockQ5K* s = reinterpret_cast<const BlockQ5K*>(src);
  BlockQ5Kx8* d = reinterpret_cast<BlockQ5Kx8*>(dst);
  BlockQ5K tmp[8];
  for (int64_t b = 0; b < rows; b += kRowsInterleaved) {
    for (int64_t x = 0; x < nblocks; x++) {
      for (int i = 0; i < kRowsInterleaved; i++) {
        tmp[i] = s[x + static_cast<int64_t>(i) * nblocks];
      }
      MakeBlockQ5Kx8(tmp, d);
      ++d;
    }
    s += kRowsInterleaved * nblocks;
  }
}

#ifdef INKLING2_Q5K_DOT
namespace {

// Verbatim: arch/arm/repack.cpp:29 decode_q_Kx8_6bit_scales.
inline void DecodeQKx86bitScales(const uint8_t* scales_in, int16x8_t* out_mins,
                                 int8_t* out_scales) {
  constexpr uint32_t kmask1 = 0x3f3f3f3f;
  constexpr uint32_t kmask2 = 0x0f0f0f0f;
  constexpr uint32_t kmask3 = 0x03030303;
  constexpr uint8_t kScalesSize = 12;
  uint32_t sm[3];
  std::memcpy(sm, scales_in, kScalesSize);
  const uint32_t mins_0_3 = sm[1] & kmask1;
  const uint32_t mins_4_7 = ((sm[2] >> 4) & kmask2) |
                            (((sm[1] >> 6) & kmask3) << 4);
  const uint32x2_t mins_u32 = {mins_0_3, mins_4_7};
  *out_mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins_u32)));
  uint32_t scales_u32[2];
  scales_u32[0] = sm[0] & kmask1;
  scales_u32[1] = (sm[2] & kmask2) | (((sm[0] >> 6) & kmask3) << 4);
  std::memcpy(out_scales, scales_u32, 8);
}

}  // namespace

void GemvQ5K8x8Q8K(int k, int nc, float* s, const void* vx, const void* vy) {
  // Verbatim: arch/arm/repack.cpp:1198 ggml_gemv_q5_K_8x8_q8_K, DotProd
  // branch (the branch the live binary executes; its disassembly carries
  // the sdot/fmla mix this TU compiles to).
  const int nb = k / kQKK;
  constexpr int col_pairs = kRowsInterleaved / 2;
  const uint8x16_t m4b = vdupq_n_u8(0x0f);
  const uint8x16_t mone = vdupq_n_u8(1);
  const uint8x16_t mtwo = vdupq_n_u8(2);
  float32x4_t acc_f32[kRowsInterleaved / 4];
  const BlockQ8K* q8_ptr = reinterpret_cast<const BlockQ8K*>(vy);

  for (int x = 0; x < nc / kRowsInterleaved; x++) {
    const BlockQ5Kx8* q5_ptr =
        reinterpret_cast<const BlockQ5Kx8*>(vx) + (x * nb);
    for (int i = 0; i < kRowsInterleaved / 4; i++) acc_f32[i] = vdupq_n_f32(0);

    for (int b = 0; b < nb; b++) {
      float32x4_t q5_d_0 = vcvt_f32_f16(vld1_f16((const __fp16*)q5_ptr[b].d));
      float32x4_t q5_d_1 =
          vcvt_f32_f16(vld1_f16((const __fp16*)q5_ptr[b].d + 4));
      float32x4_t q8_d = vdupq_n_f32(q8_ptr[b].d);
      float32x4_t sb_scale_0 = vmulq_f32(q5_d_0, q8_d);
      float32x4_t sb_scale_1 = vmulq_f32(q5_d_1, q8_d);
      float32x4_t q5_dmin_0 =
          vcvt_f32_f16(vld1_f16((const __fp16*)q5_ptr[b].dmin));
      float32x4_t q5_dmin_1 =
          vcvt_f32_f16(vld1_f16((const __fp16*)q5_ptr[b].dmin + 4));
      float32x4_t sb_min_0 = vmulq_f32(q5_dmin_0, q8_d);
      float32x4_t sb_min_1 = vmulq_f32(q5_dmin_1, q8_d);

      int32x4_t acc_lo[col_pairs];
      int32x4_t acc_hi[col_pairs];
      const int16x8_t bsums =
          vpaddq_s16(vld1q_s16(q8_ptr[b].bsums), vld1q_s16(q8_ptr[b].bsums + 8));
      int16_t bsums_arr[8];
      vst1q_s16(bsums_arr, bsums);

      const uint8_t* qh_base = q5_ptr[b].qh;
      uint8x16_t qh[col_pairs][4];
      for (int cp = 0; cp < col_pairs; cp++) {
        qh[cp][0] = vld1q_u8(qh_base + 16 * cp);
        qh[cp][1] = vld1q_u8(qh_base + 16 * cp + 64);
        qh[cp][2] = vld1q_u8(qh_base + 16 * cp + 128);
        qh[cp][3] = vld1q_u8(qh_base + 16 * cp + 192);
      }

      for (int sb = 0; sb < kQKK / 64; sb++) {
        for (int i = 0; i < col_pairs; i++) {
          acc_lo[i] = vdupq_n_s32(0);
          acc_hi[i] = vdupq_n_s32(0);
        }
        int16x8_t q5sb_mins[2];
        int16x8_t q5sb_scales[2];
        for (int i = 0; i < 2; i++) {
          int8_t aux_q5sb[8];
          const int offset = sb * 24 + i * 12;
          DecodeQKx86bitScales(&q5_ptr[b].scales[offset], &q5sb_mins[i],
                               aux_q5sb);
          q5sb_scales[i] = vmovl_s8(vld1_s8(aux_q5sb));
        }

        const uint8_t* qs_base = q5_ptr[b].qs + sb * kQKK;
        const int8_t* q8_base = q8_ptr[b].qs + sb * 64;
        int8x16_t q8_qs[8];
        for (int i = 0; i < 8; i++) {
          q8_qs[i] =
              (int8x16_t)vld1q_dup_s64(reinterpret_cast<const int64_t*>(
                  q8_base + i * 8));
        }

        for (int cp = 0; cp < col_pairs; cp++) {
          const uint8_t* qs_cp = qs_base + cp * 16;
          uint8x16_t qs_0 = vld1q_u8(qs_cp);
          uint8x16_t qs_1 = vld1q_u8(qs_cp + 64);
          uint8x16_t qs_2 = vld1q_u8(qs_cp + 128);
          uint8x16_t qs_3 = vld1q_u8(qs_cp + 192);
          uint8x16_t hbit_lo_0 = vandq_u8(qh[cp][0], mone);
          uint8x16_t hbit_lo_1 = vandq_u8(qh[cp][1], mone);
          uint8x16_t hbit_lo_2 = vandq_u8(qh[cp][2], mone);
          uint8x16_t hbit_lo_3 = vandq_u8(qh[cp][3], mone);
          uint8x16_t hbit_hi_0 = vshlq_n_u8(vandq_u8(qh[cp][0], mtwo), 3);
          uint8x16_t hbit_hi_1 = vshlq_n_u8(vandq_u8(qh[cp][1], mtwo), 3);
          uint8x16_t hbit_hi_2 = vshlq_n_u8(vandq_u8(qh[cp][2], mtwo), 3);
          uint8x16_t hbit_hi_3 = vshlq_n_u8(vandq_u8(qh[cp][3], mtwo), 3);
          qh[cp][0] = vshrq_n_u8(qh[cp][0], 2);
          qh[cp][1] = vshrq_n_u8(qh[cp][1], 2);
          qh[cp][2] = vshrq_n_u8(qh[cp][2], 2);
          qh[cp][3] = vshrq_n_u8(qh[cp][3], 2);
          acc_lo[cp] = vdotq_s32(
              acc_lo[cp],
              vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(qs_0, m4b), hbit_lo_0, 4)),
              q8_qs[0]);
          acc_lo[cp] = vdotq_s32(
              acc_lo[cp],
              vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(qs_1, m4b), hbit_lo_1, 4)),
              q8_qs[1]);
          acc_lo[cp] = vdotq_s32(
              acc_lo[cp],
              vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(qs_2, m4b), hbit_lo_2, 4)),
              q8_qs[2]);
          acc_lo[cp] = vdotq_s32(
              acc_lo[cp],
              vreinterpretq_s8_u8(vsliq_n_u8(vandq_u8(qs_3, m4b), hbit_lo_3, 4)),
              q8_qs[3]);
          acc_hi[cp] = vdotq_s32(
              acc_hi[cp],
              vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qs_0, 4), hbit_hi_0)),
              q8_qs[4]);
          acc_hi[cp] = vdotq_s32(
              acc_hi[cp],
              vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qs_1, 4), hbit_hi_1)),
              q8_qs[5]);
          acc_hi[cp] = vdotq_s32(
              acc_hi[cp],
              vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qs_2, 4), hbit_hi_2)),
              q8_qs[6]);
          acc_hi[cp] = vdotq_s32(
              acc_hi[cp],
              vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qs_3, 4), hbit_hi_3)),
              q8_qs[7]);
        }

        int16x4_t bsums_vec_lo = vdup_n_s16(bsums_arr[2 * sb + 0]);
        int16x4_t bsums_vec_hi = vdup_n_s16(bsums_arr[2 * sb + 1]);
        for (int i = 0, p = 0; p < col_pairs; i++, p += 2) {
          int16x4_t group_scales_lo =
              p == 0 ? vget_low_s16(q5sb_scales[0]) : vget_high_s16(q5sb_scales[0]);
          int16x4_t group_scales_hi =
              p == 0 ? vget_low_s16(q5sb_scales[1]) : vget_high_s16(q5sb_scales[1]);
          int16x4_t group_mins_lo =
              p == 0 ? vget_low_s16(q5sb_mins[0]) : vget_high_s16(q5sb_mins[0]);
          int16x4_t group_mins_hi =
              p == 0 ? vget_low_s16(q5sb_mins[1]) : vget_high_s16(q5sb_mins[1]);
          float32x4_t sb_scale = p == 0 ? sb_scale_0 : sb_scale_1;
          float32x4_t sb_min = p == 0 ? sb_min_0 : sb_min_1;

          float32x4_t sumf_0 = vcvtq_f32_s32(vmulq_s32(
              vmovl_s16(group_scales_lo), vpaddq_s32(acc_lo[p], acc_lo[p + 1])));
          acc_f32[i] = vfmaq_f32(acc_f32[i], sb_scale, sumf_0);
          float32x4_t sumf_1 = vcvtq_f32_s32(vmulq_s32(
              vmovl_s16(group_scales_hi), vpaddq_s32(acc_hi[p], acc_hi[p + 1])));
          acc_f32[i] = vfmaq_f32(acc_f32[i], sb_scale, sumf_1);

          int32x4_t bias = vmull_s16(bsums_vec_lo, group_mins_lo);
          bias = vmlal_s16(bias, bsums_vec_hi, group_mins_hi);
          float32x4_t bias_f32 = vcvtq_f32_s32(bias);
          acc_f32[i] = vmlsq_f32(acc_f32[i], sb_min, bias_f32);
        }
      }
    }
    const int base = x * kRowsInterleaved;
    vst1q_f32(s + base, acc_f32[0]);
    vst1q_f32(s + base + 4, acc_f32[1]);
  }
}

#else  // non-DotProd host: scalar fallback (never executes on the gated
       // path; the gate refuses before this tier is dispatched).

void GemvQ5K8x8Q8K(int k, int nc, float* s, const void* vx, const void* vy) {
  (void)k;
  (void)nc;
  (void)s;
  (void)vx;
  (void)vy;
}

#endif

}  // namespace inkling2_q5k
}  // namespace vllm
