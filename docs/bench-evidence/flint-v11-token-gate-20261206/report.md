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

## Mutation review (reachability discipline, 2026-12-06)

Fresh-reviewer mutation proof that the gate exercises the paths it claims.
Each mutation was a temporary product-source edit, restored byte-for-byte
(`git diff` empty) and the binary relinked after every change; the gate was
confirmed back at its exact prior result (2/4, near-ties 0.005052/0.015109,
0 hard flips) between mutations and after the final restore. Runs wrapped in
`flock -w 7200 /tmp/bigmodel.lock` with a MemAvailable >= 100 GB pre-check
(218–223 GB observed) per run.

- **Mutation 1 — sink deletion** (`flint.cpp` reference forward, the
  per-head sink removed from the softmax denominator):
  `mut1-sink-deletion.log` — ALL 4 LEGS RED at step 0, HARD MISMATCHes with
  gaps 12.065 / 9.593 / 8.592 / 7.829 nats, `CHECK(hard_flips == 0)` failed
  (0/4 legs exact). The gate is sensitive to the attention-sink path.
- **Mutation 2 — router break** (top-k inverted to select the 6 LOWEST
  expert scores): `mut2-router-break-v2.log` — ALL 4 LEGS RED at j=0,
  HARD MISMATCHes with gaps 13.397 / 19.774 / 57.744 / 14.199 nats,
  `CHECK(hard_flips == 0)` failed. The gate is sensitive to the MoE router.
  An intermediate attempt (`mut2-router-break.log`) used a comparator that
  still selected the top scores (a mutation-authoring error, not gate
  insensitivity) and reproduced the baseline byte-for-byte; it is retained
  here as evidence of the correction.
- Baseline and both restores: `baseline2.log`, `restore-confirm-1.log`,
  `restore-confirm-2.log` — all three identical to `gate-run3-summary.log`,
  divergence points and gaps reproduced exactly (deterministic replay).

Deviation recorded: the task's `timeout 3600` per run is not achievable on
this host at a cold page cache (measured ~37 s/token, leg 1 step 96/127 at
the 3600 s mark — see the killed first attempt, retained in the reviewer's
scratch `/tmp/flint-v11-mutation/baseline.log`); runs here used
`timeout 21600` with the same flock and memory pre-check. Warm-cache runs
complete in well under the budget.

## Owed (next wave)

A bitwise-exact chase of the two near-tie flips (GGML-form
accumulation-order transcription, the proven kolibri/inkling set) if the
developer wants all-4-legs strict token-exact without the band.
