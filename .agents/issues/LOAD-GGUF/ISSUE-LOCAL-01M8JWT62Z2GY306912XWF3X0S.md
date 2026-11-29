ID: ISSUE-LOCAL-01M8JWT62Z2GY306912XWF3X0S
Title: GGUF loaders build full-width weight masters instead of dequantizing at use
Row: LOAD-GGUF
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-11-29
Updated: 2026-11-29
Closed: -

## Problem

Two GGUF ports materialize a full-width master copy at load. The inkling2_loop W1 loader (src/vllm/model_executor/models/inkling2_loop_gguf_weights.cpp:149-216 in worktree /tmp/inkling2-w1) calls DequantGgufRowToF32 for every tensor and holds resident f32 masters; the measured peak is about 107 GB for a 16.6 GB Q4_K_M file, tracked by the rowless owed issue filed 2026-11-25 in that worktree under .agents/issues/_owed/ (title: inkling2_loop CPU dequantize expert weights on demand instead of resident f32 masters). The kolibri1 GGUF loader (src/vllm/model_executor/models/kolibri1_gguf_weights.cpp:403-420 at this pin) dequantizes each stacked expert tower to bf16 once per layer and then cuts a per-expert owned bf16 copy for all 384 experts, about 149 GB for a 45.5 GB file; the rowless owed issue filed 2026-11-25 in worktree /tmp/kolibri11-u3 under .agents/issues/_owed/ (title: dequantize-on-demand for the kolibri1 GGUF weight path) records the 149.4 GB figure. The TT-side residency and dequant-cache findings are recorded under .agents/issues/BACKEND-TENSTORRENT/ (ISSUE-LOCAL-01M54CJVSXAW32PB9AVKGJG2RH and ISSUE-LOCAL-01M4D5W0HSEPNP26AT30CEP874). The repository rule is that a model inherits one dtype and an f32 buffer is an annotated exception. The developer direction for the CPU arm is to keep GGUF weights memory-mapped in their stored types and dequantize on demand at use. The shared keep-quant seam (src/vllm/model_executor/model_loader/gguf_keep_quant.cpp:345-434) already keeps qwen-family block weights resident, and the kolibri1 dequant cache (src/vllm/model_executor/models/kolibri1_dequant_cache.h:305-462) already leases decoded fp8-block bytes, but neither serves these two loaders. This issue tracks the spec for extending dequantize-at-use to Q8_0/Q4_K/Q5_K/Q6_K/NVFP4 and the kolibri1 expert towers without changing the exact-token gates.

## Resolution

-
