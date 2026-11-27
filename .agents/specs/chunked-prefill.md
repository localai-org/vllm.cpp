# Row: ENG-CHUNKED-PREFILL — Prefill graph formation mirrors the serving oracle's ubatch chunking

Status: ACTIVE (spec committed before implementation)
Issue: `.agents/issues/ENG-CHUNKED-PREFILL/ISSUE-LOCAL-01M8FKEEA4VJBDK75035DR365J.md`
Base SHA: `891c4f27d`
Git integration: repository default — one pull request carries this spec and its
implementation (no recorded developer answer for this row, no split case).

## Scope

The engine's prefill path forms ONE forward per scheduler step: the runner packs
every scheduled token row into a single `ModelRegistry::Forward` call
(`src/vllm/v1/worker/gpu/runner.cpp:3273`, `prepare_inputs.cpp:2182`). A
whole-prompt prefill below the token budget therefore computes all positions in
one graph. A serving oracle that mirrors llama.cpp splits the same prompt into
ubatches (`-b`/`-ub`), and llama.cpp's batched GEMM accumulation is
shape-dependent: per-position results differ between one T=10 graph and the
ubatch sequence the oracle actually ran.

This row adds the missing chunk dimension: a model-facing prefill ubatch
(`n_ubatch`) split at the runner/model boundary that mirrors llama.cpp's batch
splitting, so a gate that pins the oracle's serving batch shape can also match
its graph formation. `--max-num-batched-tokens` (the scheduler token budget)
stays the scheduler-level knob; this row adds the ubatch-level knob and its
split rules.

In scope:

- An engine-level prefill chunk size (the `-ub` analog), plumbed from
  `EngineParams`/CLI through the runner to the forward boundary.
- The split rule that turns a scheduled token range into chunks, pinned from
  llama.cpp source at the oracle revision (see Upstream anchors).
- Conv/recurrent-state hand-off across chunk boundaries, mirroring how
  llama.cpp carries hybrid state from one ubatch to the next.
- A focused test proving the chunk sequence for a fixed prompt shape.

Out of scope:

- Model-local rewrites of per-token loops (the consuming model port owns its
  forward; the W1 Inkling-2-Mini row consumes this seam in its own change).
- Scheduler-level token-budget behavior (already landed,
  `ResolveMaxNumBatchedTokens`, `model_loader.cpp:1365`).
- Partial-prefill concurrency (`max_num_partial_prefills`) — separate row.
- vLLM parity of the split rule itself: vLLM's CUDA path does not expose
  llama.cpp's ubatch concept; this seam exists because our GGUF/CPU lane is
  gated against llama.cpp. The vLLM-mirror obligation for scheduler chunking is
  already discharged; this row is the llama.cpp-parity lane and states so
  explicitly.

## Upstream anchors

- Oracle: llama.cpp `abca69200` (pinned in the W1 row's evidence,
  `docs/bench-evidence/new-candidate-inkling2-w1-20261125/oracle-revision.txt`).
- Batch splitting: `src/llama-batch.cpp`, `llama_batch_allocr::split` and
  `llama_batch_allocr::ubatch_add` at `abca69200` — the implementer pins the
  exact rule (file:line) before coding. The observed denominator: a 10-token
  prompt with `-b 16 -ub 16` produced graphs of **1, 2, 6, 4 tokens** in one
  request (`focused.log` 2026-11-26 record); the 1-token graph is the first
  prefill graph, warmup graphs are separate and excluded by `--no-warmup`.
- Server prompt processing loop: `tools/server/server.cpp` prompt-processing
  path at `abca69200` (how the server hands batches to the context).
- Hybrid state carry: `src/llama-context.cpp` / `src/llama-graph.cpp`
  memory-hybrid input handling at `abca69200`.

## Design

1. `EngineParams` gains a prefill ubatch field (0 = default). CLI/server flag
   follows the existing knob pattern (`--max-num-batched-tokens`,
   `examples/bench/main.cpp:124`). Default preserves current behavior where the
   whole scheduled range is one chunk (no silent gate change for existing
   models).
2. The runner applies the split rule to the scheduled token range BEFORE
   building forward input, producing an ordered chunk sequence. Each chunk is
   one `ModelRegistry::Forward` call with the chunk's token rows. Conv/recurrent
   state inputs (the model's cached-state slots) must be read and written at
   chunk boundaries exactly as llama.cpp does: the state entering chunk k+1 is
   the state chunk k wrote.
3. The split rule is transcribed, not invented: pin the llama.cpp rule from
   source, record `file:line` in this spec's Outcome, and encode the rule in one
   function with a table test. The observed 10-token/`-ub 16` sequence
   (1, 2, 6, 4) is the concrete case.
4. Bit-parity contract: with the oracle's serving batch shape pinned
   (`-b`/`-ub` equivalents) and this row's chunking enabled, a consuming model
   port running the exact token gate must reproduce the oracle's graph
   boundaries and its per-position arithmetic. The kernel-selection rule
   (nrc by batch shape) is already landed in the tree
   (`vt::cpu::QuantMmlaVecDot`, shape-selected).

## Risks

- R1: The pinned split rule may not reproduce 1,2,6,4 from first principles
  (the observed sequence could depend on server-side prompt-cache state, not
  only `-b`/`-ub`). Evidence: the W1 probe with growing prefixes hit cache hits
  and produced no further graphs (`focused.log` 2026-11-26). Mitigation: pin
  from `llama-batch.cpp` source, not from logs alone; if source and observation
  disagree, stop and report `NEEDS_DECISION` — do not invent a rule that fits
  the logs.
- R2: Within-graph position dependence is not yet fully explained: in the W1
  per-position table, position 1 (inside the oracle's 2-token graph) differs
  pre-conv at 2.0e-4 while position 0 (same graph) matches at 9.1e-8. Chunking
  alone may not close the residue. Mitigation: this row lands the seam + tests;
  the consuming row's gate is the judge. If the gate stays red with boundaries
  matched, the residue hunt returns to the consuming row with the new
  instrument (planner-allocated wdata capture) — that is a stop condition for
  THIS row's parity claim, not a failure of the seam.
- R3: Chunking the forward multiplies graph-build overhead per prefill. The
  default (one chunk) must keep existing benchmarks byte-identical in behavior;
  the enabled path is opt-in via the knob, and the consuming gate sets it to
  the oracle's shape.
- R4: Conv-state hand-off across boundaries is where the postconv-only
  differences (positions 2, 5, 6, 7 in the W1 table) live. The hand-off must be
  proven state-exact, not approximately carried: the focused test asserts the
  entering state of chunk k+1 equals the written state of chunk k bit-for-bit.

## Tests

Red-first, smallest failing test first:

- T1: the split-rule function, table-driven: 10-token prompt with ub=16 yields
  chunks (1, 2, 6, 4); boundary cases (prompt <= ub, prompt == ub, prompt >
  ub with remainder, multi-sequence ranges) each asserted against the pinned
  rule. RED before the rule exists.
- T2: runner-level: with the knob set, one scheduled prefill step of N tokens
  produces N_chunk forward calls with the pinned chunk sizes, in order. RED
  before plumbing.
- T3: state hand-off: chunk k+1's input state equals chunk k's output state
  (bit-for-bit on a synthetic model). RED before the hand-off exists.
- T4: default inertness: knob unset → exactly one forward call per step,
  unchanged from today. Guards R3.

## Gates

- Full gate on the touched targets; preflight `--staged` before commit.
- The exact token gate that judges this row's parity is the consuming model
  row's gate (Inkling-2-Mini W1: raw j=5 flips 151663 → 161721 with chunking
  enabled at the oracle's shape). That flip is recorded here as evidence when
  it lands; until then this row's own gates are T1–T4 plus the full suite.
- No tolerance change, no distributional gate. The gate is token-exact.

## Evidence

- W1 lane record: `/tmp/inkling2-w1/docs/bench-evidence/new-candidate-inkling2-w1-20261125/focused.log`
  (2026-11-26 graph-boundary observation; 2026-11-27 per-position
  preconv/postconv table; kernel four-way bit-identity; instrument attempts).
- Oracle server logs with `-b 16 -ub 16` behavior: same directory.
- Tap build: `/tmp/llamacpp-inkling-tap` (scratch worktree at `abca69200`),
  captures under `/tmp/inkling-ref/master-abca69200/`.

## Stop conditions

- The pinned llama.cpp split rule contradicts the observed 1,2,6,4 sequence and
  no source-level explanation exists → stop, report `NEEDS_DECISION` with both
  readings. Never encode a fitted rule.
- Chunk boundaries match and the consuming gate stays red with a residue
  explainable only by a new mechanism → this row lands its seam and tests, and
  files the follow-up on the consuming row. Do not expand this row's scope into
  kernel arithmetic (that lane is proven bit-identical already).
- Any change that would alter default-path behavior (knob unset) beyond the
  declared inertness contract → stop, revise the spec first.

## Owed

- Split-rule mirror for multi-sequence mixed prefill/decode steps beyond the
  single-request prefill case (T2 covers single-request; concurrency shapes are
  a follow-up once a consuming gate needs them).
- vLLM-side anchor for the ubatch concept does not exist; if vLLM later gains a
  matching surface, reconcile this seam onto it and record the change here.
