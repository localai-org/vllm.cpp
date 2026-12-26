ID: ISSUE-LOCAL-01MASV05W0Y4ZMSQPRD3NG4ZNZ
Title: W6: per-layer deferred expert streaming unblocks the NemoChonk real-weights load leg
Row: NEW-CANDIDATE-PORTS
State: OPEN
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-26
Updated: 2026-12-26
Closed: -

## Problem

The W5 lift landed with the real-weights LOAD leg capacity-blocked: the all-at-once f32 expert materialization needs ~381 GB resident (90.2 G expert params x 4 B + ~20 GB) against this host's ~225 GB (spec nemochonk-nano-tt-w5-realckpt.md ## Evidence). The operator chose the storage-contract solution: per-layer deferred expert streaming mirroring the Qwen3.5 deferred-expert mechanism (qwen3_5.cpp:9476-9482 MaterializeAllDeferredExperts fallback vs the :9506-9518 per-layer interleave), with rapidtt's host-RAM expert residency as prior art (contract only; our dequant math stays vLLM-mirrored token-exact). Spec: .agents/specs/nemochonk-nano-tt-w6-stream.md. Gate: the opt-in load-through leg runs on THIS host with peak RSS recorded under ~200 GB, census identical to W5, DSA-refusal identity on real weights; FULL + canaries unchanged.

## Resolution

-
