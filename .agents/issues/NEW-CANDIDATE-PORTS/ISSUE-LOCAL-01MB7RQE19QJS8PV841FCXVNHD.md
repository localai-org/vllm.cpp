ID: ISSUE-LOCAL-01MB7RQE19QJS8PV841FCXVNHD
Title: W2StripeK32 for the nemochonk CPU arm: skip joint-zero expert_down rows
Row: NEW-CANDIDATE-PORTS
State: CLOSED
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2027-01-01
Updated: 2027-01-01
Closed: 2027-01-01

## Problem

The official nemochonk-engine skips W2 (expert_down) weight reads for rows that are joint-zero after the clamped squared-ReLU gate: 78-86% of rows at decode C=1, 74-77% at C=32, ~40% at prefill BM=96 (peer burn-vllm page study, verified file-by-line). Our CPU arm computes expert_down densely over all 4096 rows, and its prefill measured 0.11 t/s vs the llama.cpp floor at 81.45 (ISSUE-LOCAL-01MB5SJJ60Z9KBV0MCZ3YQE985) - row skipping is the largest available traffic cut for this DRAM-bound path. Skipping is mathematically exact: a joint-zero row contributes exactly zero, so the gate is BIT-IDENTICAL output vs the dense path on fixtures that exercise zero rows, not a tolerance. Peer datum: a NEON parallel transposed W2 layout reaches parity with dense while staying bit-identical, so skip + transposed-NEON compose. Scope: the CPU prefill expert_down path first (the arm decode path is refused pending the KV-cache spec); measure t/s delta on node-3 reservation with peer-window coordination; the decode-side application is a later unit once the KV-cache spec lands.

## Resolution

-
- 2027-01-01 (the operator close — this change): the skip landed bit-identical and
  the review loop converged without a blocking finding. Spec 0b0b1e212 +
  implementation 9d4c8b177: ExpertDownStriped (32-row stripes, active iff any
  post-ReLU gate output nonzero, dense ascending-j accumulation preserved) is an
  exact add-identity drop — real-weights proof: all four logits buffers hash
  ccee95f0..., mutation-red via stripe-mask corruption and via the reviewer's
  archive-member replacement (the whole-archive link voids plain injection).
  Honest result: -1.4% prefill wall-clock at 16 tokens, NOT the peer's ~40% —
  stripe-32 all-zero coincidence is rare (287/288 rows active); the traceable
  hypotheses (per-row skipping, chunk-joint K-stripes, decode-side once the
  KV-cache spec lands) are recorded, not ceilings. The repair 2aaf979f8 added
  the CPU-only registry-driven prefill case (the MEDIUM reachability gap) and
  the scoped re-review adjudicated the registry-config contradiction: the TT
  queue gates only the deferred-load branch; the tiny fixture loads eagerly on
  CPU (both prior claims true for different configs). Stale NOTES line cites
  fixed in this commit. Full tier 60,772/60,772 at 2aaf979f8.
