ID: ISSUE-LOCAL-01M9BJ58QH2MSCE045FZ9M6KZX
Title: The paged CPU attention kernel re-dequantizes every K/V element once per q-head (8x GQA amplification)
Row: -
State: OPEN
Kind: performance
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-08
Updated: 2026-12-08
Closed: -

## Problem

In src/vt/cpu/cpu_paged_attn.cpp the parallel unit is (token, q-head) (:349-350) and each unit maps g = h/qpk (:387) before running three passes over the window keys. Every K/V element is therefore loaded and dequantized qpk times per token. Flint (hq=32, hkv=4, qpk=8, d=dv=128, sliding window 513, bf16 KV) reads 32x513x128x2x2 = 8,404,992 B (~8.4 MB) per token per sliding layer where only 4x513x128x2x2 = 1,050,624 B (~1.05 MB) are distinct. Batch-1 decode is 32 units, so the 8x amplification is on the critical path of every serving step. Fix: dequantize each K/V element once per (token, kv-head) into f32 scratch, then run the unchanged softmax passes per q-head against the read-only scratch, bit-identically.

## Resolution

-
