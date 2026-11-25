ID: ISSUE-LOCAL-01M8A4WPJ7KV6F2PX7QCNR5TNN
Title: dequantize-on-demand for the kolibri1 GGUF weight path
Row: -
State: OPEN
Kind: task
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-11-25
Updated: 2026-11-25
Closed: -

## Problem

The kolibri1 GGUF weight path (LoadKolibri1FromGguf, src/vllm/model_executor/models/kolibri1_gguf_weights.cpp:320-425) eagerly dequantizes the full 384-expert tower to bf16 per MoE layer and makes a separate bf16 copy per expert. For Kolibri-1.1 Q4_K_M this is a ~149.4 GB resident master copy (384 experts x 48 layers x 3,932,160 elements x 2 B = 144.96 GB for experts, plus ~4.5 GB shared/attention/embeddings), 2.49x the U3 lane's 60 GB ceiling and above the 104 GB available on the current host. U3 must not rewrite this path (its own unit). Owed: read stored GGUF types and dequantize on use so the 45.5 GB Q4_K_M file can be served without a full-width master copy. This issue is rowless and referenced only by .agents/specs/kolibri-1-1-u3-indexed-attention.md under ## Owed.

## Resolution

-
