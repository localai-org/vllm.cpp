ID: ISSUE-LOCAL-01M8JV2Y5910VH8CHBW6Z3HPWA
Title: NEW-CANDIDATE-PORTS W2 (inkling2_loop): Tenstorrent P150 forward spec with dequantize-on-device from resident quantized weights
Row: NEW-CANDIDATE-PORTS
State: OPEN
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-11-29
Updated: 2026-11-29
Closed: -

## Problem

The inkling2_loop CPU forward (W1) is census-complete and bit-proven, but no Tenstorrent arm exists: the P150 cannot serve the pinned UD-Q4_K_M / UD-Q8_K_XL mainline GGUFs. W2 must port the forward with dequantize-on-device from resident quantized weights, hold each op to the W1 per-op table against llama.cpp abca69200, and keep GGUF k-quant arms in scope or named owed. The vLLM TT plugin pin 6a3482a660bd is gateable=no (HF weights only, not a GGUF decode oracle); expert streaming is owed to ENG-EXPERT-STREAM. This unit drafts the spec only.

## Resolution

Draft the W2 spec; implementation, device runs and gate wiring are owed to later units.
