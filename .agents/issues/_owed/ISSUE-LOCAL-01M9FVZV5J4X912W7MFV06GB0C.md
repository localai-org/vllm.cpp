ID: ISSUE-LOCAL-01M9FVZV5J4X912W7MFV06GB0C
Title: Qwen4-EXP has no Tenstorrent arm
Row: -
State: OPEN
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-10
Updated: 2026-12-10
Closed: -

## Problem

Qwen4-EXP (Qwen4ExpForConditionalGeneration) has CPU, CUDA and ROCm arms but no Tenstorrent arm: 14 of the ops its production forward calls are unregistered on kTENSTORRENT, and a Tenstorrent queue currently falls through to an unnamed failure at the first missing op. The P150 is a single-Blackhole 32 GiB card; the smallest complete local Qwen4 arm (UD-IQ1_S, 19.81 GiB) is an encoding the TT keep-quant path does not register, while the smallest registered encoding (Q4_K_S, 31.83 GiB) leaves no room for KV or scratch. Row BACKEND-TENSTORRENT-QWEN4-EXP is not yet in the backend matrix; the scope and wave plan are in .agents/specs/tenstorrent-qwen4-exp.md.

## Resolution

-
