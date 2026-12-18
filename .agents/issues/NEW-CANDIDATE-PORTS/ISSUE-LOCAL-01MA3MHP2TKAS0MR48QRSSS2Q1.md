ID: ISSUE-LOCAL-01MA3MHP2TKAS0MR48QRSSS2Q1
Title: NemoChonk W1: CPU text-only bf16 forward (wide residual, clamped-relu2 FFN, latent shortcut MoE, GDP mixer; DSA refused)
Row: NEW-CANDIDATE-PORTS
State: OPEN
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-18
Updated: 2026-12-18
Closed: -

## Problem

W0 parses params.json, registers NemoChonkForCausalLM and refuses the forward. W1 must run the text-only CPU forward on a small synthetic config: the 3-stream wide residual, the clamped squared-ReLU dense FFN, the 512-expert latent shortcut MoE with a sigmoid score-space router (renormalized unbiased scores times routed_scale 3.16), and the GDP (Gated DeltaProduct) mixer with 3 Householder steps per token. The 8 DSA attention sublayers stay refused by name. The real 95B checkpoint is still downloading, so the end-to-end leg on real weights is pending and unit tests use a synthetic config.

## Resolution

-
