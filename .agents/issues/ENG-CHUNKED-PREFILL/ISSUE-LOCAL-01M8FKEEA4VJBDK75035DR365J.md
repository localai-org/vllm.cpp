ID: ISSUE-LOCAL-01M8FKEEA4VJBDK75035DR365J
Title: Prefill graph formation must follow the oracle server's ubatch chunking
Row: ENG-CHUNKED-PREFILL
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-11-27
Updated: 2026-11-27
Closed: -

## Problem

Our CPU prefill computes projections one token at a time (per-token matvec), so ggml-shape-dependent batched GEMM accumulation never matches a serving oracle that forms multi-token ubatches. Measured on Inkling-2-Mini W1: llama-server abca69200 with -b 16 -ub 16 forms prefill graphs of 1,2,6,4 tokens for a 10-token prompt; oracle Kcur differs from ours ~2e-4..4e-4 exactly at the positions the oracle's 6-token graph computes (evidence .agents/evidence of the W1 lane, focused.log 2026-11-27 per-position preconv/postconv table), and the exact token gate flips at raw j=5 (151663 vs 161721). Inputs match ULP; quantization matches byte-for-byte; the divergence is batch-shape-dependent matmul accumulation plus conv-state hand-off across graph boundaries. Our scheduler has token-budget chunking, but the prefill forward does not form ubatch-style multi-token graphs and --max-num-batched-tokens does not change graph formation.

## Resolution

-
