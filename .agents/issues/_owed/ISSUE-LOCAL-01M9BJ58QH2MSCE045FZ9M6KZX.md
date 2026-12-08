ID: ISSUE-LOCAL-01M9BJ58QH2MSCE045FZ9M6KZX
Title: The paged CPU attention kernel re-dequantizes every K/V element once per q-head (8x GQA amplification)
Row: -
State: CLOSED
Kind: performance
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-08
Updated: 2026-12-08
Closed: 2026-12-08

## Problem

In src/vt/cpu/cpu_paged_attn.cpp the parallel unit is (token, q-head) (:349-350) and each unit maps g = h/qpk (:387) before running three passes over the window keys. Every K/V element is therefore loaded and dequantized qpk times per token. Flint (hq=32, hkv=4, qpk=8, d=dv=128, sliding window 513, bf16 KV) reads 32x513x128x2x2 = 8,404,992 B (~8.4 MB) per token per sliding layer where only 4x513x128x2x2 = 1,050,624 B (~1.05 MB) are distinct. Batch-1 decode is 32 units, so the 8x amplification is on the critical path of every serving step. Fix: dequantize each K/V element once per (token, kv-head) into f32 scratch, then run the unchanged softmax passes per q-head against the read-only scratch, bit-identically.

## Resolution

MEASURED, NOT LANDED (2026-12-08). Both bit-identical designs for reusing K/V dequantization across q-heads are SLOWER on the target workload (Flint Q4_K_M keep-quant, batch-1 decode, 32 threads, taskset 32-95, 3 interleaved reps): the two-phase f32 scratch runs at 0.966 (qchunk=1), 0.959 (2), 0.860 (4), 0.777 (8) of the base attention-phase time; q-head chunking without scratch runs at 0.906 (2), 0.889 (4), 0.826 (8). The dtype bit-identity gate passes 196/196 at every qchunk. The kernel is parallel-axis-bound at 32 q-head units; dequantization is a bf16->f32 shift, not the cost, and the f32 scratch doubles the load width. Kernel unchanged; the extended GQA decode dtype case landed. Evidence: .agents/specs/kernel-attn-paged-gqa-reuse.md
