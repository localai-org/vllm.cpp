ID: ISSUE-LOCAL-01MA4S1E4HT8CB00JS9Y3902QM
Title: qwen35 TT gate proof list asserts kEmbedding on the keep-quant arm, which dispatches kEmbeddingQuant
Row: BACKEND-TENSTORRENT
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-18
Updated: 2026-12-18
Closed: 2026-12-18

## Problem

The qwen35 keep-quant TT gate's backend-proof list (tests/parity/test_qwen35_paged_engine.cpp kGdnOps) asserts `kEmbedding` on both arms, but vt::Embedding selects kEmbeddingQuant for a block-quantized table (src/vt/ops.cpp:1826), and the q4km vehicle's Q6_K token_embd is block-quantized. Since 47847ad9c (TT-EMBED-DUAL-RESIDENCY: the TT gather decodes the tied table's rows) kEmbeddingQuant is registered on Tenstorrent, so the keep-quant arm dispatches it and never kEmbedding. The gate therefore fails `CHECK(st.selections > 0)` with `op 4 was never dispatched on device type 6` even when the tokens and anchor pass.

This is a stale proof list, not a backend defect: the arm does gather, through the quantized op. The fix keeps the assertion meaningful by asserting the arm's actual gather op (arm-aware, like the existing kMatmulBT/kMatmulBTQuant and kSiluAndMul/kMoeSiluMul pair) rather than deleting it.

## Resolution

-

- 2026-12-18 (helper, row/BACKEND-TENSTORRENT-anchor-recapture): the proof
  list is arm-aware now: the keep-quant arm asserts kEmbeddingQuant, the bf16
  arm keeps kEmbedding. Red before: `op 4 was never dispatched on device type
  6` with 146/147 assertions. Green after (P150, flock mutex, taskset 32-63,
  9cca6a3e893 install): 147/147 assertions, exit 0, 155 s.
