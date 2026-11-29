// CIQ G7 repack-at-load — portable transform + eligibility (arch-independent).
//
// The q8_0 weight repack and the shared 4-row interleave. Both mirror
// llama.cpp @ 237ad9b96:
//   make_block_q8_0x4          repack.cpp:2725  (the 8-byte-chunk interleave)
//   repack_q8_0_to_q8_0_4_bl   repack.cpp:3480  (the whole-tensor loop)
// The weight repack (nrows_interleaved = 4, interleave_block = 8) is exactly
// what `ggml_repack_get_optimal_repack_type` selects for q8_0 on NEON + i8mm
// (repack.cpp:4683 -> q8_0_4x8_q8_0). It is a byte permutation only, so the
// resident buffer keeps the same total size and the quant math is unchanged.
#include "cpu_quant_repack.h"

#include <cstdlib>
#include <cstring>
#include <vector>

#include "vt/dtype.h"
#include "vt/quant.h"

namespace vt::cpu {

void InterleaveQ8_0Rows4(const BlockQ8_0* row0, const BlockQ8_0* row1,
                         const BlockQ8_0* row2, const BlockQ8_0* row3,
                         BlockQ8_0x4* dst, int64_t nblocks) {
  const BlockQ8_0* rows[4] = {row0, row1, row2, row3};
  for (int64_t x = 0; x < nblocks; ++x) {
    BlockQ8_0x4& out = dst[x];
    for (int i = 0; i < kQ8_0xNrowsInterleaved; ++i) {
      out.d[i] = rows[i][x].d;
    }
    // make_block_q8_0x4(in, blck_size_interleave = 8): 128/8 = 16 chunks,
    // chunk i takes 8 bytes from row (i % 4) at source offset (i / 4) * 8.
    const int end = kQK8_0 * kQ8_0xNrowsInterleaved / kQ8_0xInterleaveBlock;  // 16
    for (int i = 0; i < end; ++i) {
      const int src_id = i % kQ8_0xNrowsInterleaved;
      const int src_offset = (i / kQ8_0xNrowsInterleaved) * kQ8_0xInterleaveBlock;
      const int dst_offset = i * kQ8_0xInterleaveBlock;
      std::memcpy(&out.qs[dst_offset], &rows[src_id][x].qs[src_offset],
                  kQ8_0xInterleaveBlock);
    }
  }
}

bool QuantRepackEligible(DType weight_dtype, int64_t n, int64_t k) {
  if (!QuantRepackActive()) return false;
  // The pinned oracle (5f4d22289) on a NEON+i8mm host selects q8_0_4x8_q8_0 for
  // q8_0 with ne[1] % 4 == 0, and q4_K_8x8_q8_K / q6_K_8x8_q8_K for EVERY Q4_K
  // / Q6_K weight with ne[1] % 8 == 0 (ggml-cpu/repack.cpp:5011-5017/:5052-
  // 5059). K % 256 is the whole-block rule and subsumes the k-quants' ne[0] % 8.
  switch (weight_dtype) {
    case DType::kQ8_0:
      return n > 0 && k > 0 && n % kQ8_0xNrowsInterleaved == 0 && k % kQK8_0 == 0;
    case DType::kQ4_K:
    case DType::kQ6_K:
      // OPT-IN until every consumer of a Q4_K/Q6_K MatmulBTQuant weight is
      // re-proofed against the repacked class (the kolibri1 logit band, the
      // deepseek_v4 stacked-expert non-repacked contract, inkling2-w1): the
      // repacked kernels are a different fp order from the vec_dot path, so
      // flipping eligibility by default silently moves every k-quant model's
      // outputs on an i8mm host. VT_CPU_QUANT_REPACK_KQ=1 selects the pinned
      // oracle's predicate; the default (off) is byte-identical to today.
      // Read per call (cheap) so tests can enable it in-process.
      if (std::getenv("VT_CPU_QUANT_REPACK_KQ") == nullptr) return false;
      return n > 0 && k > 0 && n % 8 == 0 && k % kQK_K == 0;
    default:
      return false;
  }
}

void QuantRepackWeight(DType weight_dtype, uint8_t* blocks, int64_t n,
                       int64_t k) {
  VT_CHECK(QuantRepackEligible(weight_dtype, n, k),
           "quant_repack_weight: weight is not repack-eligible");
  if (weight_dtype == DType::kQ4_K || weight_dtype == DType::kQ6_K) {
    // repack_{q4_K,q6_K}_to_*_8_bl: 8-row groups, snapshot first (not
    // in-place-safe; all three layouts are size-neutral).
    const int64_t nblocks = k / kQK_K;
    const size_t row_bytes =
        weight_dtype == DType::kQ4_K ? sizeof(BlockQ4_K) : sizeof(BlockQ6_K);
    const size_t total = static_cast<size_t>(n) * nblocks * row_bytes;
    std::vector<uint8_t> src(blocks, blocks + total);
    const uint8_t* srcb = src.data();
    for (int64_t g = 0; g < n / 8; ++g) {
      const uint8_t* in = srcb + static_cast<size_t>(g) * 8 * nblocks * row_bytes;
      if (weight_dtype == DType::kQ4_K) {
        RepackQ4KRows8(reinterpret_cast<const BlockQ4_K*>(in),
                       reinterpret_cast<BlockQ4Kx8*>(blocks) + g * nblocks,
                       nblocks);
      } else {
        RepackQ6KRows8(reinterpret_cast<const BlockQ6_K*>(in),
                       reinterpret_cast<BlockQ6Kx8*>(blocks) + g * nblocks,
                       nblocks);
      }
    }
    return;
  }
  const int64_t nblocks = k / kQK8_0;
  const int64_t ngroups = n / kQ8_0xNrowsInterleaved;
  // The transform is not in-place-safe, so snapshot the plain rows first. Same
  // total size (block_q8_0x4 == 4 * block_q8_0), so the dest fits `blocks`.
  const size_t total = static_cast<size_t>(n) * nblocks * sizeof(BlockQ8_0);
  std::vector<uint8_t> src(blocks, blocks + total);
  const BlockQ8_0* srcb = reinterpret_cast<const BlockQ8_0*>(src.data());
  BlockQ8_0x4* dst = reinterpret_cast<BlockQ8_0x4*>(blocks);

  for (int64_t g = 0; g < ngroups; ++g) {
    const int64_t r0 = g * kQ8_0xNrowsInterleaved;
    InterleaveQ8_0Rows4(srcb + (r0 + 0) * nblocks, srcb + (r0 + 1) * nblocks,
                        srcb + (r0 + 2) * nblocks, srcb + (r0 + 3) * nblocks,
                        dst + g * nblocks, nblocks);
  }
}

// Brick 4 (DeepSeek-V4 last-mile): repack a Q8_0 weight into the CUDA
// coalesced-load layout. The in-place 34-byte block (`uint16 d + 32×int8 qs`)
// interleaves the scale into the qs stream and starts qs at offset 2 (2-byte
// aligned), which precludes wide aligned loads on the decode Q8_0 matvec. This
// DEINTERLEAVES the whole tensor into two contiguous sections — `[all qs | all
// scales]` — so every block's 32 qs sit at a 32-byte-aligned offset (b*32) and a
// warp lane reads them via aligned `int4` (128-bit) loads. Byte permutation only:
// same total size (n*nb*32 qs + n*nb*2 scales = n*nb*34), same scale + int8
// values, so the integer dot is BIT-IDENTICAL to the in-place BlockQ8_0 path.
// dst layout for global block index i = r*nb+b (r in [0,n), b in [0,nb)):
//   qs bytes  : blocks[ i*32 .. i*32+32 )
//   scale d   : *(uint16*)(blocks + n*nb*32 + i*2)
// make_block_q4_Kx8 (ggml-cpu/repack.cpp:3177 @ 5f4d22289), interleave_block=8:
// d/dmin carried verbatim; qs interleaved in 8-byte chunks round-robin over the
// 8 rows; scales unpacked from the 6-bit q4_K packing into the 12-byte-per-
// group interleaved layout (4 subblocks x 2 nibble groups x 12 bytes = 96).
void RepackQ4KRows8(const BlockQ4_K* rows0_7, BlockQ4Kx8* dst,
                    int64_t nblocks) {
  for (int64_t x = 0; x < nblocks; ++x) {
    const BlockQ4_K* in[8];
    BlockQ4Kx8& out = *dst++;
    for (int i = 0; i < 8; i++) in[i] = &rows0_7[x + i * nblocks];

    for (int i = 0; i < 8; i++) out.d[i] = in[i]->d;
    for (int i = 0; i < 8; i++) out.dmin[i] = in[i]->dmin;

    const int end = kQK_K * 4 / 8;  // 128 8-byte chunks
    for (int i = 0; i < end; ++i) {
      const int src_id = i % 8;
      const int src_offset = (i / 8) * 8;
      const int dst_offset = i * 8;
      std::memcpy(&out.qs[dst_offset], &in[src_id]->qs[src_offset], 8);
    }

    uint8_t s[8], m[8];
    for (int i = 0; i < 4; i++) {
      for (int j = 0; j < 8; j++) {
        s[j] = in[j]->scales[i] & 63;
        m[j] = in[j]->scales[i + 4] & 63;
      }
      out.scales[i * 12 + 0] = (s[0] & 63) + ((s[4] & 48) << 2);
      out.scales[i * 12 + 1] = (s[1] & 63) + ((s[5] & 48) << 2);
      out.scales[i * 12 + 2] = (s[2] & 63) + ((s[6] & 48) << 2);
      out.scales[i * 12 + 3] = (s[3] & 63) + ((s[7] & 48) << 2);
      out.scales[i * 12 + 4] = (m[0] & 63) + ((m[4] & 48) << 2);
      out.scales[i * 12 + 5] = (m[1] & 63) + ((m[5] & 48) << 2);
      out.scales[i * 12 + 6] = (m[2] & 63) + ((m[6] & 48) << 2);
      out.scales[i * 12 + 7] = (m[3] & 63) + ((m[7] & 48) << 2);
      out.scales[i * 12 + 8] = (s[4] & 15) + ((m[4] & 15) << 4);
      out.scales[i * 12 + 9] = (s[5] & 15) + ((m[5] & 15) << 4);
      out.scales[i * 12 + 10] = (s[6] & 15) + ((m[6] & 15) << 4);
      out.scales[i * 12 + 11] = (s[7] & 15) + ((m[7] & 15) << 4);
    }
    for (int i = 0; i < 4; i++) {
      for (int j = 0; j < 8; j++) {
        s[j] = ((in[j]->scales[i] & 192) >> 2) | (in[j]->scales[i + 8] & 15);
        m[j] = ((in[j]->scales[i + 4] & 192) >> 2) |
               ((in[j]->scales[i + 8] & 240) >> 4);
      }
      out.scales[i * 12 + 48] = (s[0] & 63) + ((s[4] & 48) << 2);
      out.scales[i * 12 + 49] = (s[1] & 63) + ((s[5] & 48) << 2);
      out.scales[i * 12 + 50] = (s[2] & 63) + ((s[6] & 48) << 2);
      out.scales[i * 12 + 51] = (s[3] & 63) + ((s[7] & 48) << 2);
      out.scales[i * 12 + 52] = (m[0] & 63) + ((m[4] & 48) << 2);
      out.scales[i * 12 + 53] = (m[1] & 63) + ((m[5] & 48) << 2);
      out.scales[i * 12 + 54] = (m[2] & 63) + ((m[6] & 48) << 2);
      out.scales[i * 12 + 55] = (m[3] & 63) + ((m[7] & 48) << 2);
      out.scales[i * 12 + 56] = (s[4] & 15) + ((m[4] & 15) << 4);
      out.scales[i * 12 + 57] = (s[5] & 15) + ((m[5] & 15) << 4);
      out.scales[i * 12 + 58] = (s[6] & 15) + ((m[6] & 15) << 4);
      out.scales[i * 12 + 59] = (s[7] & 15) + ((m[7] & 15) << 4);
    }
  }
}

// make_block_q6_Kx8 (ggml-cpu/repack.cpp:3433 @ 5f4d22289), interleave_block=8:
// d verbatim; ql in 8-byte chunks (128), qh in 8-byte chunks (64); scales
// transposed to [16 groups][8 rows] so a column's scale bytes are contiguous.
void RepackQ6KRows8(const BlockQ6_K* rows0_7, BlockQ6Kx8* dst,
                    int64_t nblocks) {
  constexpr int n_blocks = 8;
  for (int64_t x = 0; x < nblocks; ++x) {
    const BlockQ6_K* in[8];
    BlockQ6Kx8& out = *dst++;
    for (int i = 0; i < n_blocks; i++) in[i] = &rows0_7[x + i * nblocks];

    for (int i = 0; i < n_blocks; i++) out.d[i] = in[i]->d;

    constexpr int kInterleave = 8;
    const int end_ls = kQK_K * 4 / kInterleave;  // 128 chunks
    for (int i = 0; i < end_ls; ++i) {
      const int src_id = i % n_blocks;
      const int src_offset = (i / n_blocks) * kInterleave;
      const int dst_offset = i * kInterleave;
      std::memcpy(&out.ql[dst_offset], &in[src_id]->ql[src_offset], kInterleave);
    }
    const int end_hs = end_ls / 2;  // 64 chunks
    for (int i = 0; i < end_hs; ++i) {
      const int src_id = i % n_blocks;
      const int src_offset = (i / n_blocks) * kInterleave;
      const int dst_offset = i * kInterleave;
      std::memcpy(&out.qh[dst_offset], &in[src_id]->qh[src_offset], kInterleave);
    }

    constexpr int n_scales = kQK_K / 16;  // 16
    for (int i = 0; i < n_blocks; i++) {
      for (int j = 0; j < n_scales; j++) {
        out.scales[j * n_blocks + i] = in[i]->scales[j];
      }
    }
  }
}

bool RepackQ8_0CudaEligible(DType weight_dtype, int64_t n, int64_t k) {
  return weight_dtype == DType::kQ8_0 && n > 0 && k > 0 && k % kQK8_0 == 0;
}

void RepackQ8_0Cuda(uint8_t* blocks, int64_t n, int64_t k) {
  VT_CHECK(RepackQ8_0CudaEligible(DType::kQ8_0, n, k),
           "repack_q8_0_cuda: weight is not Q8_0 / K not a whole number of blocks");
  const int64_t nb = k / kQK8_0;
  const int64_t nblk = n * nb;
  const size_t total = static_cast<size_t>(nblk) * sizeof(BlockQ8_0);  // n*nb*34
  // Not in-place-safe (the qs section overlaps the source interleave), so
  // snapshot the plain blocks first; the deinterleaved sections fit `blocks`.
  std::vector<uint8_t> src(blocks, blocks + total);
  const BlockQ8_0* sb = reinterpret_cast<const BlockQ8_0*>(src.data());
  uint8_t* qs = blocks;                                                    // [nblk*32]
  uint8_t* dd = blocks + static_cast<size_t>(nblk) * kQK8_0;               // [nblk*2]
  for (int64_t i = 0; i < nblk; ++i) {
    std::memcpy(qs + static_cast<size_t>(i) * kQK8_0, sb[i].qs, kQK8_0);
    std::memcpy(dd + static_cast<size_t>(i) * sizeof(uint16_t), &sb[i].d, sizeof(uint16_t));
  }
}

}  // namespace vt::cpu
