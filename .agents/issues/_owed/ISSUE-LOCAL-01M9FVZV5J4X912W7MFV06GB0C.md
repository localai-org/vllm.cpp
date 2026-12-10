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

Qwen4-EXP (Qwen4ExpForConditionalGeneration) has CPU, CUDA and ROCm arms but no Tenstorrent arm: 13 of the 22 ops its production forward path needs are unregistered on kTENSTORRENT (12 called directly from the Qwen4 translation units plus VHeadPermute through the shared GDN block), and a Tenstorrent queue currently falls through to an unnamed failure at the first missing op. The P150 is a single-Blackhole 32 GiB card; the smallest complete local Qwen4 arm (UD-IQ1_S, 21,272,334,624 B = 19.81 GiB) is admitted by the TT keep-quant path (IQ1_S/IQ1_M, DeviceKeepQuantSupported at gguf_keep_quant.cpp:265, landed in 12ec0f211) and leaves ~12.2 GiB for KV and scratch at 33 KiB per QSA token, and five larger local arms up to UD-IQ4_XS (29.84 GiB) also fit and are admitted. Row BACKEND-TENSTORRENT-QWEN4-EXP is not yet in the backend matrix; the scope and wave plan are in .agents/specs/tenstorrent-qwen4-exp.md.

## Resolution

W0 (2026-12-10, PR #3627) landed the scoping, the op survey and a NAMED Tenstorrent refusal at the production entry point; the spec above carries the survey, the memory fit and the six-wave plan. The memory verdict recorded here was wrong in an earlier revision: {Q4_K,Q5_K,Q6_K,Q8_0} is only the k-quant grouped subset under VT_TT_KEEPQUANT_INT8DOT, while the IQ encodings are unconditional, so UD-IQ1_S fits with ~12.2 GiB left and no second blocker exists. The arm itself is still owed: 13 ops are unregistered, and W5 runs the device memory gate on UD-IQ1_S. This issue stays OPEN until a device forward and the token gate land.
