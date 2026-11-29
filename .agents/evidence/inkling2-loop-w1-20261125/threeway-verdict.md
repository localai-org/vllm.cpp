# INKLING2-W1 wave 3 (2026-11-30): the missing three-way

## Question
Does the oracle's il=0 k_proj equal the ggml kernel computed on the ORACLE'S OWN
captured inputs and weight bytes?

## Non-perturbation proof (capture validity)
Tap build /tmp/llamacpp-inkling-tap at abca69200 (in-repo diff: capture-only taps;
ggml/ pristine except one getenv-guarded debug print in ggml-cpu.c, disabled —
W1NRC unset during capture). Golden prompt [371,151451,149879,151194,149884]
confirmed by /tokenize parity. Three oracle-server runs, all under
`flock -w 7200 /tmp/bigmodel.lock` (MemAvailable 161 GB logged):
- taps OFF, -t 1  -> gen [152717, 13, 68014, 32] (== golden prefix)
- taps ON,  -t 1  -> gen [152717, 13, 68014, 32]
- taps OFF, -t 32 -> gen [152717, 13, 68014, 32]
Identical. `--no-warmup` on all three.

## Capture shape (new fact)
The oracle splits the 5-token prefill into graphs [1 token @t371] + [4 tokens
@t151451..149884] (tap files taps.0000/0001.bin probes + 0002.bin = the 4-token
prefill, 0003.bin = decode @t152717). So the failing k_proj runs as ONE mul_mat
with nrc=4, not a single 5-token graph and not five nrc=1 calls.

## Three-way result (harness /tmp/ink2-w1-cap/threeway.cpp, ggml from the tap build)
Weight blk.0.attn_k.weight q8_0 ne=[2304,1024]. kproj_in/kproj taps from
taps.0002.bin (tag p1, il0). Comparison per output column:

| route (weight buffer)            | nrc | maxabs vs oracle kproj | bitwise match |
|----------------------------------|-----|------------------------|---------------|
| plain ctx buffer (vec_dot tier)  | 4   | 9.5e-7                 | 0/1024        |
| plain ctx buffer (vec_dot tier)  | 1   | 2.4e-6                 | 0/1024        |
| CPU_REPACK buffer (gemm q8_0_4x8)| 4   | 0.0                    | 1024/1024     |
| CPU_REPACK buffer                | 1 (decode taps.0003.bin) | 0.0 | 1024/1024 (== plain vec_dot too) |

VERDICT: oracle kproj == kernel(oracle inputs) BIT-FOR-BIT, but ONLY when the
weight is routed the way llama-server routes it: weights are allocated in
ggml_backend_cpu_repack_buffer_type() (registered at ggml-cpu.cpp:65), so the
mul_mat dispatches through ggml::cpu::repack::extra_buffer_type::supports_op
(repack.cpp:5240) to ggml_gemm_q8_0_4x8_q8_0. With the same inputs and the same
weight bytes in a plain buffer, the chunked multi-row vec_dot path
(ggml-cpu.c:1294, blck 16x16, interleaved num_rows_per_vec_dot) differs by
~1e-6 ULP dust. For nrc=1 (decode) repack/gemm falls back and ALL routes agree
bitwise — consistent with decode tokens 0..4 already matching the golden.

FUSED-WQKV SUSPECT FALSIFIED at source: inkling2.cpp:408-410 issues separate
build_lora_mm(layer.wq/wk/wv, ...) ops; no fused [q;k;v] projection exists.

## Structural cause pinned (ours vs oracle)
- Oracle prefill k_proj: one nrc=4 mul_mat through ggml_gemm_q8_0_4x8_q8_0
  (i8mm 4x8 tile; per (32-block, 8-subblock): int dot of 8 elements scaled by
  d_w[l]*d_x[l], accumulated into f32 per subblock).
- Ours: src/vllm/model_executor/models/inkling2_loop_paged.cpp:330-334 — the
  forward is TOKEN-major (for tt at :282); each proj call sees m=1, so prefill
  runs Inkling2MatVecMmla (inkling2_loop_ops.cpp:155), a per-row interleaved
  vec_dot tier. Summation order != the gemm's: vec_dot sums the four 8-wide
  int partials of a 32-block together before one scale; the gemm scales each
  8-wide partial separately. That ~1e-6 ULP dust at kproj is the seed that
  amplifies through the short conv into the j=5 token flip (151663 vs 161721).

## Fix design (next wave; no arithmetic invention)
vt::cpu::QuantRepackMatmul (src/vt/cpu/cpu_quant_repack_arm.cpp:184) already
transcribes both tiers with proven bit-parity to ggml (m%4==0 rows -> GemmTileQ8_0
in the gemm order; remainder rows -> GemvRowQ8_0 in the vec_dot/gemv order).
Decode needs no change. The repair is routing, not arithmetic: for prefill
ubatches (T>=2) the Q8_0 attention projections must be issued as ONE
QuantRepackMatmul call over all T columns per layer (gemm order), which requires
making the prefill path LAYER-major (or at minimum batching the projection op
across the ubatch where its inputs are already resolved). Token-major per-token
calls can never reach the gemm tier: m=1 selects the fallback, which is exactly
the route the oracle does not take for prefill.
Red-first bit-proof available cheaply: harness threeway.cpp pattern — route our
projection through QuantRepackMatmul on the oracle's captured kproj_in and
require 1024/1024 bitwise vs the oracle tap before any gate run; then the
5-token gate (single capture shape, knob matching the [1,4] oracle plan) must
flip j=5 151663 -> 161721.
