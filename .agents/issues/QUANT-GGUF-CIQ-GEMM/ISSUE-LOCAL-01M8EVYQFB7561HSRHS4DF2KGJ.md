ID: ISSUE-LOCAL-01M8EVYQFB7561HSRHS4DF2KGJ
Title: GemmTileQ8_0 uses vmlaq_f32 where ggml accumulates separately; bit-proof vs ggml_gemm_q8_0_4x8_q8_0 fails on 73% of outputs
Row: QUANT-GGUF-CIQ-GEMM
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-11-27
Updated: 2026-11-27
Closed: -

## Problem

Bit-proof of vt::cpu::QuantRepackMatmul (cpu_quant_repack_arm.cpp:185, transcribed from ggml_gemm_q8_0_4x8_q8_0) against the pinned ggml reference FAILED: 4656 of 6400 outputs differ bit-for-bit across 100 randomized cases ([4,2304] activations x [16,2304] Q8_0 weights, same QuantRepackWeight/BlockQ8_0x4 interleave both sides; example 3144487.75 vs 3144492.5, rel 1.5e-6; large-magnitude rows included). Root cause identified by diff: vt's GemmTileQ8_0 computes acc = vmlaq_f32(acc, int_to_float, b_d*a_d) (fused multiply-add, one rounding), while ggml's gemm accumulates the product separately (multiply then add, two roundings). The FMA gap is ~1.5e-6 relative on the accumulated dot. Consequence: the F16-rounded K/V cache inherits one-ULP-of-F16 flips (~1e-3 absolute at magnitude 2-4) wherever the f32 dot lands near an F16 rounding boundary, which is exactly the ~1e-3 uniform K residual the Inkling-2-Mini W1 lane measured against the llama.cpp oracle across all ten positions (evidence: /tmp/inkling2-w1/docs/bench-evidence/new-candidate-inkling2-w1-20261125/, the Inkling lane's validated three-way: attention ULP on identical bytes; and /tmp/kolibri11-u3/docs/bench-evidence/kolibri11-u3-oracle-20261125/). The seam is SHARED: kolibri1's proven parity and inkling2's W1 both route projections through MatmulBTQuant/GemmTileQ8_0, so the fix requires re-proving both consumers. Developer approved the seam-fix unit 2026-11-27.

## Resolution

-
