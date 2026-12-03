// Inkling-2-Mini W1 (row NEW-CANDIDATE-PORTS): transcribed Q5_K expert
// repack + gemv tier for the layers 20-23 ffn_gate_up_exps arm.
//
// The pinned oracle (llama.cpp abca69200) routes mul_mat_id over Q5_K expert
// weights in the repack buffer through repack_q5_K_to_q5_K_8_bl(8)
// (ggml-cpu/repack.cpp:3730, make_block_q5_Kx8 at :3349) and
// ggml_gemv_q5_K_8x8_q8_K (ggml-cpu/arch/arm/repack.cpp:1198) for the
// <=3-src1-row decode graphs. The scalar/reference vec_dot tier differs by
// 1-ULP dust (PROCESS wave 14), which flipped near-ties at France; this file
// carries the executed kernels verbatim instead.
//
// Bitwise evidence (PROCESS wave 15): transcription vs the dlsym'd LIVE
// libggml-cpu.so of the tap build — 2304/2304 on the staged real blk.20
// gate/up bytes + ffn_norm activation, and 775296/775296 across 8 shapes x
// 48 random/tie activations (q5ksweep). Binary validation: the live symbol
// (0xca0c0) executes the sdot DotProd tier (56 sdot + fmla sites in its
// disassembly), and this TU compiles to the same sdot/fmla mix.
//
// Compile shape mirrors cpu_quant_dot_q4k_neon.cpp: this ONE TU is built
// with -march=armv8.2-a+dotprod+fp16 so vdotq_s32 is exposed; runtime entry
// is gated on the same HWCAP DotProd probe, and the scalar fallback below
// (the reference vec_dot tier already pinned by the hermetic suites) serves
// non-DotProd hosts unchanged.
#ifndef VLLM_MODEL_EXECUTOR_MODELS_INKLING2_Q5K_REPACK_GEMV_H_
#define VLLM_MODEL_EXECUTOR_MODELS_INKLING2_Q5K_REPACK_GEMV_H_

#include <cstdint>

namespace vllm {
namespace inkling2_q5k {

// Runtime gate: DotProd ISA (auto) with the VT_CPU_INKLING2_Q5K_DOT
// override, same resolve semantics as the other NEON quant tiers.
bool GemvActive();

// Repack ONE expert's [rows, cols] Q5_K weight matrix (rows % 8 == 0,
// cols % 256 == 0) into the interleaved block_q5_Kx8 layout. dst receives
// (rows/8) * (cols/256) * 1408 bytes (the wave-14 note "1280 B" was a
// miscount; the packed struct is 16 + 16 + 96 + 256 + 1024 = 1408 B).
void RepackQ5KExpert(const uint8_t* src, int64_t rows, int64_t cols,
                     uint8_t* dst);

// Transcribed gemv tier. vx: repacked rows/8 groups of (k/256) q5_Kx8
// blocks; vy: (k/256) block_q8_K activations (nearest-even quantizer,
// already bitwise-proven); s: one float per weight row (nc == rows).
void GemvQ5K8x8Q8K(int k, int nc, float* s, const void* vx, const void* vy);

}  // namespace inkling2_q5k
}  // namespace vllm

#endif  // VLLM_MODEL_EXECUTOR_MODELS_INKLING2_Q5K_REPACK_GEMV_H_
