ID: ISSUE-LOCAL-01M89VPD6BYJNCQA3NQNV34F9D
Title: inkling2_loop CPU: dequantize expert weights on demand instead of resident f32 masters
Row: -
State: OPEN
Kind: task
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-11-25
Updated: 2026-11-26
Closed: -

## Problem

W1 loads the two mainline-layout inkling2_loop GGUFs as resident f32 masters so the host-f32 graph can be gated against llama.cpp abca69200. Measured peak RSS on the UD-Q4_K_M arm is about 106.7 GB (anon-rss 106699264 kB at the kernel OOM of a non-interleaved run); with numactl --interleave=all one arm fits in the 4x64 GB node host, but two arms in one process cannot. The checkpoint has about 26B parameters, its experts are stored at 4-6 bits, and only about 6 percent of experts (top-8 of 128) are touched per token, so resident f32 masters move far more bytes than the compute needs. Follow-up: keep the GGUF weights memory-mapped and dequantize on demand from the stored types (NVFP4 with per-expert F32 scale, Q8_0, Q5_K, F32, BF16), gated on the same abca69200 goldens. bf16 masters are rejected for this CPU arm. Do not change W1.

## Resolution

- SUPERSEDED for the W1 CPU arm on 2026-11-26 (developer-approved scope
  enlargement under `.agents/specs/inkling2-loop-w1-cpu-forward-and-token-gate.md`,
  amendment of the same date). The exact token gate runs against llama.cpp,
  whose mul_mat quantizes the F32 activation to the weight vec_dot_type before
  the dot (`ggml-cpu.c:276`, `:1380-1408`); a dequantize-to-f32 arm differs by
  ~1% and cannot pass. The CPU arm must instead mirror ggml's quantized-input
  dot per stored type, keeping the packed quants resident. The footprint
  problem this issue records is therefore NOT solved by the original f32
  on-demand route: that route is withdrawn. Speed (resident f32 masters at
  ~106.7 GB peak RSS) remains owed; do not close this issue until a
  stored-quant compute path is measured and gated.
