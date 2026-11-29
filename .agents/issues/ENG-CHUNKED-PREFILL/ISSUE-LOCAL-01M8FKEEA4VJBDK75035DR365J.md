ID: ISSUE-LOCAL-01M8FKEEA4VJBDK75035DR365J
Title: Prefill graph formation must follow the oracle server's ubatch chunking
Row: ENG-CHUNKED-PREFILL
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-11-27
Updated: 2026-11-29
Closed: 2026-11-29

## Problem

Our CPU prefill computes projections one token at a time (per-token matvec), so ggml-shape-dependent batched GEMM accumulation never matches a serving oracle that forms multi-token ubatches. Measured on Inkling-2-Mini W1: llama-server abca69200 with -b 16 -ub 16 forms prefill graphs of 1,2,6,4 tokens for a 10-token prompt; oracle Kcur differs from ours ~2e-4..4e-4 exactly at the positions the oracle's 6-token graph computes (evidence .agents/evidence of the W1 lane, focused.log 2026-11-27 per-position preconv/postconv table), and the exact token gate flips at raw j=5 (151663 vs 161721). Inputs match ULP; quantization matches byte-for-byte; the divergence is batch-shape-dependent matmul accumulation plus conv-state hand-off across graph boundaries. Our scheduler has token-budget chunking, but the prefill forward does not form ubatch-style multi-token graphs and --max-num-batched-tokens does not change graph formation.

## Resolution

Falsified by measurement (2026-11-28, consumer-measured): the premise that divergence comes from batch-shape-dependent matmul accumulation fixable by matching the oracle's graph boundaries does not hold on our side. The consuming Inkling-2-Mini W1 raw token gate ran with chunking ENGAGED at the oracle shape (knob=16): the runner's chunk plan was (1,4) for the 5-token prompt, two ModelRegistry::Forward calls, stderr-verified in the exact failing run (probe record, /tmp/inkling2-w1/docs/bench-evidence/new-candidate-inkling2-w1-20261125/focused.log lines 1041-1050, worktree a2fdde9f6), and the raw gate did NOT move (j=5 flips 151663 vs oracle 161721, unchanged), with the per-position pre/post-conv table byte-identical with and without chunking. Our quantized kernels compute each output row independently, so the oracle server's graph formation does not change per-row numerics here. CORRECTION (2026-11-30): the kernel-class hypothesis was ALSO falsified the same day — vt::cpu::QuantRepackMatmul proved bit-exact to ggml_gemm_q8_0_4x8_q8_0 on live rows (0/6400), and routing W1's Q8_0 projections through the repack class left the per-position table byte-for-byte unchanged. With inputs ULP, kernels bit-exact, and shapes engaged, the residue mechanism remains UNIDENTIFIED; the consuming row continues the hunt via a three-way against the oracle's own captured kproj inputs (fused-projection suspect), and owns the residue. The seam itself landed mutation-verified and inert-by-default; the falsification closes this issue per the falsified-by-the-tree rule.
