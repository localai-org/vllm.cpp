ID: ISSUE-LOCAL-01M89VPD6BYJNCQA3NQNV34F9D
Title: inkling2_loop CPU: dequantize expert weights on demand instead of resident f32 masters
Row: -
State: OPEN
Kind: task
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-11-25
Updated: 2026-11-25
Closed: -

## Problem

W1 loads the two mainline-layout inkling2_loop GGUFs as resident f32 masters so the host-f32 graph can be gated against llama.cpp abca69200. Measured peak RSS on the UD-Q4_K_M arm is about 106.7 GB (anon-rss 106699264 kB at the kernel OOM of a non-interleaved run); with numactl --interleave=all one arm fits in the 4x64 GB node host, but two arms in one process cannot. The checkpoint has about 26B parameters, its experts are stored at 4-6 bits, and only about 6 percent of experts (top-8 of 128) are touched per token, so resident f32 masters move far more bytes than the compute needs. Follow-up: keep the GGUF weights memory-mapped and dequantize on demand from the stored types (NVFP4 with per-expert F32 scale, Q8_0, Q5_K, F32, BF16), gated on the same abca69200 goldens. bf16 masters are rejected for this CPU arm. Do not change W1.

## Resolution

-
