// vllm.cpp ORIGINAL — the `inkling2_loop` host f32 ops, row NEW-CANDIDATE-PORTS
// W1. Each cites the llama.cpp abca69200 graph line it mirrors; all arithmetic
// is host f32 over the dequantized weights, as in the runnable oracle.
#pragma once

#include <cstdint>
#include <vector>

#include "vllm/model_executor/models/inkling2_loop.h"

namespace vllm {

// llama.cpp build_norm / ggml_rms_norm: out = x / sqrt(mean(x^2)+eps) * w.
/// `x` and `out` are [rows, dim] row-major; `w` is [dim].
void Inkling2RmsNorm(float* out, const float* x, const float* w, int64_t rows,
                     int64_t dim, float eps);

// [rows, cols] GEMV over a dequantized f32 weight, with each output row's
// double accumulation left untouched. A bounded worker pool splits OUTPUT
// ROWS across threads (VLLM_CPP_CPU_THREADS, capped at 32), so the result is
// bit-identical to the serial loop.
void Inkling2MatVec(float* out, const Inkling2LoopTensor& w, const float* x);
// Shape-selected aarch64 nrc=2 i8mm mmla Q8_0 projection (fall back to
// Inkling2MatVec where the tier or the Q8_0 encoding is unavailable).
void Inkling2MatVecMmla(float* out, const Inkling2LoopTensor& w, const float* x);

// Layer-major ubatch projection (row NEW-CANDIDATE-PORTS wave 4): out[t, :] =
// W @ act[t, :] for all T rows in ONE call. Repack-eligible Q8_0 weights
// (QuantRepackActive, rows%4==0, cols%32==0) go through vt::cpu::QuantRepackMatmul
// against a lazily repacked copy cached on `owner` — the oracle's gemm order,
// bit-proven against the captured kproj tap. Everything else falls back to the
// proven per-token arms (mmla for Q8_0, the dot arms otherwise).
void Inkling2BatchedProj(std::vector<float>& out, const Inkling2LoopTensor& w,
                         const Inkling2LoopWeights& owner, const float* act,
                         int64_t tokens);

// llama.cpp inkling2.cpp:176-205 (mix_stack + mix). Sources are the completed
/// block states, last first, then `last` (the current partial block). Each
/// source is RMS-normalized with eps 1e-6 and no gamma; scores are
/// (query . normalized_source) / sqrt(dim), softmaxed over sources, and the
/// mix is a weighted sum of the normalized sources. out: [queries, tokens, dim].
void Inkling2AttnRes(float* out, const std::vector<const float*>& sources,
                     const float* last, const float* queries, int64_t queries_n,
                     int64_t tokens, int64_t dim, int64_t tap_layer = -1);

// llama.cpp inkling2.cpp:254-265 (control). h = down(rms_norm([cur; msg]));
/// out = (1 - tanh(forget(h))) * cur + tanh(gain(h)) * msg.
void Inkling2Control(float* out, const float* cur, const float* msg,
                     const Inkling2LoopTensor& down,
                     const Inkling2LoopTensor& gain,
                     const Inkling2LoopTensor& forget, int64_t tokens,
                     int64_t dim, int64_t rank);

// llama.cpp inkling2.cpp:165-172 (clip): x * min(1, threshold/L2(x)).
void Inkling2Clip(float* out, const float* x, const float* scale,
                  int64_t rows, int64_t dim, float threshold);

// llama.cpp inkling2.cpp:208-252 (convolve), one token at a time. `hist` holds
/// the last n_conv-1 inputs [n_conv-1, channels] oldest first and is updated in
/// place; `dynamic` is [n_conv * n_heads] or null. out: [channels].
void Inkling2ConvStep(float* hist, float* out, const float* cur,
                      const float* weight, const float* dynamic,
                      int64_t channels, int64_t n_heads, int64_t n_conv,
                      int64_t stride);

// llama.cpp llama-graph.cpp:3219-3262 with the zero sink of inkling2.cpp:386-394.
/// `bias` is [tokens * keys * heads], the gathered relative bias minus the
/// sink projection; `keys`/`vals` are one row per key [kv_heads * head_dim].
/// The extra zero-logit sink contributes the +1 in the softmax denominator.
// ggml_vec_dot_f32 (ggml-cpu/vec.cpp:11), the non-SVE NEON branch: four
/// f32 accumulator vectors, step 16, pairwise tree reduce, and the executed
/// binary's fmul+fadd groups-of-4 / explicit-fma tail. This is the score dot
/// ggml's flash_attn_ext runs when the K cache is F32 (ggml-cpu.c:219-224);
/// the double-accumulating scalar form differs by 1-ULP dust.
float Inkling2DotF32Vec(const float* x, const float* y, int64_t n);

// ggml_vec_dot_f16_f32 (ggml-cpu/vec.cpp:380), the GGML_SIMD branch: f64
// accumulation of per-64-chunk ggml_vec_dot_f32 results over the F16 key
// (already rounded; widening is the identity). This is the flash_attn_ext
// score dot when the K cache is F16 (ggml-cpu.c:226-230).
float Inkling2DotF16F32(const float* x, const float* y, int64_t n);

void Inkling2AttentionStep(float* out, const float* q,
                           const std::vector<const float*>& keys,
                           const std::vector<const float*>& vals,
                           const float* bias, int64_t heads, int64_t kv_heads,
                           int64_t head_dim, int64_t n_kv, float scale);

// llama.cpp llama-graph.cpp:2394-2524, 2636-2649 and inkling2.cpp:418-431:
/// sigmoid router, exp_probs_b selection bias, top-8, sigmoid-normalized
/// weights times expert_weights_scale, SiTU activation, sigmoid expert gate.
void Inkling2Moe(float* out, const float* x, const Inkling2LoopLayerWeights& w,
                 const Inkling2LoopParams& p, int64_t tap_layer = -1);

}  // namespace vllm
