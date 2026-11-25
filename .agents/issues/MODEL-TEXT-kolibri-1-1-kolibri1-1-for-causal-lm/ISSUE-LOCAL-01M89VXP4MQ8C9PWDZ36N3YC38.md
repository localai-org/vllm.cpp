ID: ISSUE-LOCAL-01M89VXP4MQ8C9PWDZ36N3YC38
Title: Kolibri-1.1 U3: NVFP4 round, lightning indexer and the top-2048 sparse attention mask, gated on the llama.cpp PR #32891 goldens
Row: MODEL-TEXT-kolibri-1-1-kolibri1-1-for-causal-lm
State: OPEN
Kind: task
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-11-25
Updated: 2026-11-25
Closed: -

## Problem

Unit U3 of docs/bench-evidence/kolibri11-assessment-20261123/ASSESSMENT.md (:144) is not started: the NVFP4 round op, the lightning-indexer score path, the candidate mask builder, the block pool, the top-2048 selection and the mask application into paged attention. Today the 1.1 forward is refused by name (RefuseKolibri11SparseForward, src/vllm/model_executor/models/kolibri1_registry.cpp:417-424), no round_nvfp4, lightning_indexer or top_k_mask op exists, vt::PagedAttentionArgs (include/vt/ops.h:2014-2050) carries no mask field, and the 1.1 config fields indexer_top_k, pool size, sink and local token counts and kv_cache_qat are not parsed (kolibri1_registry.cpp:99-140). Oracle: the local GGUF Kolibri-1.1-Q4_K_M (45,508,762,048 B, sha256 ee511452dceb9171e9b2b7c2e585327dbf097b5852fdd2ffbdc4ee1223d1ab10) served by ggml-org/llama.cpp PR #32891 head 5f4d22289 (unmerged; arch string kolibri1, detected by indexer_top_k > 0), 24 greedy captures in four modes at /tmp/kolibri11-u3-oracle, coherent and bit-identical across two passes. The PR is a scratch implementation and the goldens are recorded as such.

## Resolution

-
