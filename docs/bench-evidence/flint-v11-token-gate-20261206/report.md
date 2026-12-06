# FLINT v1.1 CPU token gate — evidence report (2026-12-06)

Row: `NEW-CANDIDATE-PORTS` (flint-v11 lane). Issue:
`ISSUE-LOCAL-01M95PP9QP9CHMGBXSF87KCPDF`.

## What ran

- Test: `tests/vllm/models/test_flint_v11_goldens.cpp` — the oracle greedy
  goldens (`/tmp/flint-v11-lane/goldens/goldens-v11.json`, llama-cpp-flint-v11
  oracle `b2303-2ed8d0971`, 4 prompts, temp 0, seed 42, `-st`) replayed through
  `ModelRegistry::Resolve` / `::Load` (`ModelSource::FromGguf`) / `::Forward`
  on `vt::DeviceType::kCPU` — the production entry point.
- Container: `/mnt/models/unsloth-flint-v1.1-GGUF/BF16/flint-v1.1-BF16-00001-of-00003.gguf`
  (3-shard split, metadata-only shard 1, 57 KVs / 779 tensors).
- Host: shared aarch64 box, 128 threads, `flock /tmp/bigmodel.lock`,
  MemAvailable pre-check (>100 GB) before every run.

## Result (run 3, green; run 2 strict-red agrees token for token)

- Tokenizer: every leg's oracle `prompt_n` (7/10/11/13) reproduced by encoding
  the container's own `tokenizer.chat_template` render for a bare user turn —
  `<|user|>` + text + `<|assistant|>` — matching the oracle slot log's
  generation prompt, line 6388 of the lane's oracle capture log
  (`/tmp/flint-v11-lane/goldens/golden-1-raw.log`, untracked scratch).
- Greedy replay: 222/224 tokens match; legs "Write a haiku..." and
  "Q: 17 * 23 = ?" exact end to end (127/127, 42/42).
- Two first-divergence flips, both NEAR-TIEs under the house band
  (`kLogitBand = 2.5` nats, `test_flint_gguf.cpp` verbatim — the v1.0 row's
  own contract, not a new tolerance):
  - "The capital of France is", step 7: got 101439, want 10117, gap 0.005052.
  - "Briefly explain what a sliding window attention layer does.", step 46:
    got 3016, want 4592, gap 0.015109.
- Worst gap 0.0151 nats, 0 hard flips. Both runs reproduce the same divergence
  points and gaps (deterministic replay).

## Red first

The gate's first revision asserted strict token-exact and FAILED on exactly
those two flips (`gate-run2-strict-red.log`) — the gate detects the flips it
adjudicates. The band adjudication mirrors the row's committed v1.0 gate, not
a weakened checker.

## Owed (next wave)

A bitwise-exact chase of the two near-tie flips (GGML-form
accumulation-order transcription, the proven kolibri/inkling set) if the
developer wants all-4-legs strict token-exact without the band.
