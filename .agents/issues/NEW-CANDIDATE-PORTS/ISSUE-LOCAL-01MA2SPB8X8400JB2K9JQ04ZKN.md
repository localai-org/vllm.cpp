ID: ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN
Title: Port Mistral 5 Nano (NemoChonk 95B-A7B) - W0 config, registration and tensor census
Row: NEW-CANDIDATE-PORTS
State: OPEN
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-17
Updated: 2026-12-17
Closed: -

## Problem

Mistral 5 Nano (NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL, HF mistralai/NemoChonk-Nano-95B-A7B-Preview at repo commit 9cd610c3f4de49ebdaed5ca745acee74757713d6) is a 72-sublayer hybrid decoder in Mistral's native Megatron-style layout: params.json instead of config.json, a hybrid_layer_pattern of 32 GDP (Gated DeltaProduct) mixers, 8 DeepSeek-style sparse-attention (DSA) mixers, 28 MXFP4 512-expert top-10 MoE FFNs and 4 dense squared-ReLU FFNs, plus a 3-stream wide residual, a 30-layer vision tower and an MTP head, 60,861 tensors over 63,283,851,710 bytes. No row owns it and this tree cannot even parse its config: there is no params.json config path, no NemoChonk registration, and no record of what the checkpoint contains. W0 is the parse-only wave: read params.json into a NemoChonkConfig, validate the invariants the later waves rely on, register the architecture, census the published tensor index against the hybrid pattern, and refuse the forward by name. It touches no runtime kernel.

## Resolution

-
