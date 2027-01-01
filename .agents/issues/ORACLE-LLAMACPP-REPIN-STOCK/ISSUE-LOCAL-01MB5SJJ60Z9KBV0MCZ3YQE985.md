ID: ISSUE-LOCAL-01MB5SJJ60Z9KBV0MCZ3YQE985
Title: llama-cpp-nemochonk oracle is stale: PR #35028 is merged mainline, not an open draft
Row: ORACLE-LLAMACPP-REPIN-STOCK
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-31
Updated: 2026-12-31
Closed: -

## Problem

The oracle record and the AGENTS.md registry line frame llama.cpp PR #35028 as an open draft that no released llama.cpp defines. False since 2026-12-17 22:02 UTC: the PR is MERGED (its merge commit 80ca635e IS the record pin), Nano 95B-A7B and Flash 422B-A24B are supported in mainline, the first release carrying it is b13465 (Dec 18), and MTP-in-GGUF landed via #35052 (3ea58b1). gateable stays no only because OUR side has not yet built/run a quant-matched comparison - which is now unblocked and owed, not impossible.

## Resolution

-
- 2026-12-31: the owed quant-matched CPU/GGUF floor comparison is MEASURED on
  both sides (node-3 aarch64 reservation, pp512/tg128, 32 threads, raw +
  `numactl --interleave` pairs, NUMA-page verified per leg). llama.cpp
  `80ca635e1` pp512 81.45 ± 0.04 t/s raw / 79.30 ± 1.53 interleave, tg128
  11.06 ± 0.02 raw / 14.51 ± 0.01 interleave, greedy QA coherent at temp 0.
  Our CPU arm prefills only (the KV-cache spec stays owed to
  NEW-CANDIDATE-PORTS, ISSUE-LOCAL-01MA3MHP2TKAS0MR48QRSSS2Q1), and its
  streamed per-block dequant makes one 512-token forward cost tens of
  minutes, so the arm-vs-GGUF prefill ratio is 0.0013x (the GGUF engine prefills
  ~743x faster; our 512-token forward = 4672.82 s single leg, llama-bench
  pp512 81.45 ± 0.04 t/s over 3 reps); full tables, NUMA pairs, build
  recipes, and raw logs:
  `.agents/evidence/nemochonk-cpu-floor-20261231/NOTES.md`. The
  tokenizer-divergence claim for the GGUF path did not reproduce at this pin
  (9 probe lines identical modulo BOS). Greedy-QA sanity: llama.cpp coherent
  at temp 0; our arm's 1-step argmax continues on-task (" Capt..."); a temp-1
  inversion control on llama.cpp changes the text, so the QA harness observes
  the greedy knob. The oracle record moves `gateable` to yes FOR BUILD + RUN,
  scoped like the flint-v11 record. State stays OPEN for the operator:
  ratification of that decision, the arm-vs-GGUF token-exact gate, and our
  decode side (owed to the KV-cache row) remain open.
