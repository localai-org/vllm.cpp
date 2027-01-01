ID: ISSUE-LOCAL-01MB7RQE19QJS8PV841FCXVNHD
Title: W2StripeK32 for the nemochonk CPU arm: skip joint-zero expert_down rows
Row: NEW-CANDIDATE-PORTS
State: OPEN
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2027-01-01
Updated: 2027-01-01
Closed: -

## Problem

The official nemochonk-engine skips W2 (expert_down) weight reads for rows that are joint-zero after the clamped squared-ReLU gate: 78-86% of rows at decode C=1, 74-77% at C=32, ~40% at prefill BM=96 (peer burn-vllm page study, verified file-by-line). Our CPU arm computes expert_down densely over all 4096 rows, and its prefill measured 0.11 t/s vs the llama.cpp floor at 81.45 (ISSUE-LOCAL-01MB5SJJ60Z9KBV0MCZ3YQE985) - row skipping is the largest available traffic cut for this DRAM-bound path. Skipping is mathematically exact: a joint-zero row contributes exactly zero, so the gate is BIT-IDENTICAL output vs the dense path on fixtures that exercise zero rows, not a tolerance. Peer datum: a NEON parallel transposed W2 layout reaches parity with dense while staying bit-identical, so skip + transposed-NEON compose. Scope: the CPU prefill expert_down path first (the arm decode path is refused pending the KV-cache spec); measure t/s delta on node-3 reservation with peer-window coordination; the decode-side application is a later unit once the KV-cache spec lands.

## Resolution

-
