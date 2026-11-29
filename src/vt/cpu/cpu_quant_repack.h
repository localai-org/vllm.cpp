// CIQ G7 repack-at-load — CPU-internal shared helpers (portable byte shuffles).
//
// The two transforms below are pure BYTE/scale permutations that mirror
// llama.cpp @ 237ad9b96 `make_block_q8_0x4` (repack.cpp:2725) exactly. They
// carry the quant values and fp16 deltas VERBATIM, so a weight repacked by
// RepackQ8_0Rows4 and an activation interleaved by InterleaveQ8_0Rows4 dot to
// the same integer sums as the plain BlockQ8_0 rows they came from — which is
// what lets the repacked GEMM be bit-identical to the tier-0 path. They are
// architecture-independent and always compiled (the round-trip unit test
// exercises them on every CI box); only the GEMM kernels that CONSUME the
// layout are i8mm-gated (cpu_quant_repack_arm.cpp).
#pragma once

#include <cstdint>

#include "cpu_quant_blocks.h"

namespace vt::cpu {

// Interleave FOUR plain q8_0 rows (each `nblocks` contiguous BlockQ8_0) into
// `nblocks` BlockQ8_0x4 written to `dst`. `make_block_q8_0x4(in, 8)` per block:
// out.d[i] = in[i].d; out.qs laid out in 8-byte chunks round-robin across the
// four rows. Used for BOTH the weight repack (rows = 4 weight rows) and the
// activation interleave (rows = 4 activation rows) — the gemm consumes both.
void InterleaveQ8_0Rows4(const BlockQ8_0* row0, const BlockQ8_0* row1,
                         const BlockQ8_0* row2, const BlockQ8_0* row3,
                         BlockQ8_0x4* dst, int64_t nblocks);

// Interleave EIGHT plain Q4_K rows (each `nblocks` contiguous BlockQ4_K) into
// `nblocks` BlockQ4Kx8 written to `dst`. make_block_q4_Kx8 (ggml-cpu/repack.cpp
// :3177 @ 5f4d22289) with interleave_block = 8, under
// repack_q4_K_to_q4_K_8_bl (:3572). Pure byte permutation.
void RepackQ4KRows8(const BlockQ4_K* rows0_7, BlockQ4Kx8* dst,
                    int64_t nblocks);

// Interleave EIGHT plain Q6_K rows into `nblocks` BlockQ6Kx8.
// make_block_q6_Kx8 (ggml-cpu/repack.cpp:3433 @ 5f4d22289) with
// interleave_block = 8, under repack_q6_K_to_q6_K_8_bl (:3761).
void RepackQ6KRows8(const BlockQ6_K* rows0_7, BlockQ6Kx8* dst,
                    int64_t nblocks);

}  // namespace vt::cpu
