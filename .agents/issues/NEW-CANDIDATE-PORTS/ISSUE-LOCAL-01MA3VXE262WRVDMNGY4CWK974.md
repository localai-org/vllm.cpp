ID: ISSUE-LOCAL-01MA3VXE262WRVDMNGY4CWK974
Title: TT W1 first wave: clamp-square registration, k=10 arm, NoPE MQA, MXFP4 dense arm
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

The first Tenstorrent implementation wave of the NemoChonk TT plan (.agents/specs/nemochonk-nano-tt-w1.md): register and test kClampSquareRelu, gate the kSigmoidBiasTopK k=10 padded-bucket arm, gate the NoPE MQA decode arm (16 q / 1 kv, head_dim 256, bf16 KV) on kPagedAttention, and gate the MXFP4 host-dequant dense-bf16 kMatmulBT arm. GDP/Householder is the named next item, not in this wave. Relation to ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN: that issue is the W0 config/registration and tensor-census issue and stays OPEN; this W1 issue is scoped to the implementation wave and does not close W0. Production wiring of kClampSquareRelu into the NemoChonk FFN is owned by the NemoChonk forward row and stays Owed in the spec.

## Resolution

-
