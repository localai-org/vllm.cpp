ID: ISSUE-LOCAL-01M8MF8KGV1MD6VJDM5YMVS6XA
Title: Kolibri-1.1 shared-KV consumers read their own never-written KV cache buffer
Row: -
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-11-29
Updated: 2026-11-29
Closed: -

## Problem

The legacy engine path allocates one paged KV buffer per LAYER (v1 runner legacy arm) while MakeKolibri1KVCache publishes one group per KV SOURCE for 1.1; the CPU forward resolved kv_ptr by the layer's OWN name/index, so every kv_source_map consumer (layers 9->4, 14->4, 34->29, 39->29, 44->29, 49->4) attended over an all-zero cache: attn_out_pre_norm EXACTLY zero (relRMS 1.000 vs the oracle taps at L9/L14/L34/L39/L44/L49, first divergence L9). The 2026-11-29 stage probe (VT_KOLIBRI11_U3_PROBE) proved the sparse mask healthy (kept 1..nkv on every layer) and v0=0 on exactly the consumer set. The oracle's build_attn_sparse reads the DONOR layer's cells (llama.cpp PR #32891 kolibri1.cpp). Fix: resolve the KV entry through the source layer (Kolibri1KvEntryForLayer).

## Resolution

-
