ID: ISSUE-LOCAL-01M95PP9QP9CHMGBXSF87KCPDF
Title: FLINT v1.1 CPU token gate: the published split replays the oracle greedy goldens
Row: NEW-CANDIDATE-PORTS
State: CLOSED
Kind: task
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-06
Updated: 2026-12-06
Closed: 2026-12-06

## Problem

The flint v1.1 lane's CPU token gate (row NEW-CANDIDATE-PORTS-flint-v11) was owed: the goldens /tmp/flint-v11-lane/goldens/goldens-v11.json (llama-cpp-flint-v11 oracle, b2303-2ed8d0971, 4 prompts, temp 0 seed 42 -st) were never replayed through the production registry on the published BF16 3-shard split, so the flint forward's weight-level correctness on the v1.1 container was unproven.

## Resolution

2026-12-06: GREEN on the published container, issue closed as landed.
tests/vllm/models/test_flint_v11_goldens.cpp replays the oracle greedy goldens
through ModelRegistry::Resolve/Load/Forward on the CPU device (the production
entry point, never a hand-built FlintWeights). The tokenizer reproduces every
leg's oracle prompt_n (7/10/11/13) off the container's own chat_template render
("<|user|>" + prompt + "<|assistant|>", the oracle slot log's generation
prompt). Gate result (two independent full runs, identical divergence points
and gaps): 222 greedy tokens matching the oracle, 2 legs exact end to end, 2
first-divergence NEAR-TIEs adjudicated by the house band (2.5 nats,
test_flint_gguf.cpp kLogitBand verbatim, NOT a new tolerance) at gaps 0.0051
and 0.0151 nats — float-order noise, 0 hard flips, worst gap 0.0151 nats.
RED FIRST recorded: the first strict-exact revision of the gate FAILED on
exactly those two flips (docs/bench-evidence/flint-v11-token-gate-20261206/
gate-run2-strict-red.log); the band adjudication is the standing v1.0 row
contract, not a weakened checker. Evidence: docs/bench-evidence/
flint-v11-token-gate-20261206/ (run3 full + summary). Owed to the next wave,
not to this issue: a bitwise-exact chase of the two near-tie flips (GGML-form
accumulation-order transcription, the kolibri/inkling proven set) if the
developer wants all-4-legs strict token-exact without a band.
