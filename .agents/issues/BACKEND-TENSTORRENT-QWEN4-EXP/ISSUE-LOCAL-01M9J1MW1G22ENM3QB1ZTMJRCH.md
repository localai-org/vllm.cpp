ID: ISSUE-LOCAL-01M9J1MW1G22ENM3QB1ZTMJRCH
Title: qwen4_exp registry forward dereferences attn_kv[0] on a config with no QSA layer
Row: BACKEND-TENSTORRENT-QWEN4-EXP
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-11
Updated: 2026-12-11
Closed: 2026-12-11

## Problem

ForwardQwen4ExpForConditionalGeneration's positional arm reads input.attn_kv[0].block_size unconditionally when multi_kv == nullptr. A qwen4exp config with zero qwen_sparse_attention layers (a GDN-only stack, which ParseQwen4ExpParams explicitly supports: the QSA group is validated only when a QSA layer exists) passes attn_kv.size() == n_qsa == 0 and then indexes an empty vector. Measured: SIGSEGV in a one-layer GDN production forward on the W5b TT layer gate.

## Resolution

Fixed in the W5b branch: the positional arm now reads input.attn_kv[0] only when n_qsa > 0 and falls back to T otherwise (qwen4_exp_registry.cpp, the idx_page resolution). Re-ran the one-layer GDN production forward on UD-IQ1_S: it now completes on the P150 (T=8, rel_rms 0.00464) where it previously SIGSEGV'd before the GDN block.
