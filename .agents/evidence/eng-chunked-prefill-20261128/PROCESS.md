# ENG-CHUNKED-PREFILL process record

Status: BLOCKED — NEEDS_DECISION (reconciliation gate, spec §R1 / stop conditions)

## 2026-11-29T05:02:07Z — reconciliation gate: source rule does not reproduce 1,2,6,4

- Verified llama.cpp pin: `abca6920035ed77c1d80eaf23d066e9d3a7c5b23` (matches
  `oracle-revision.txt`). Upstream master of /home/lu_zero/Sources/llama.cpp is
  `e300919cc`, so the rule was read from `git show abca69200:src/llama-batch.cpp`
  (1629 lines extracted).
- Pinned rule, single-request prefill for a hybrid/recurrent model:
  - `src/llama-context.cpp:351` — `cparams.n_ubatch = min(n_batch, n_ubatch or n_batch)`
    → 16 with `-b 16 -ub 16`.
  - `src/llama-memory-hybrid.cpp:70-100` (and recurrent twin
    `src/llama-memory-recurrent.cpp:480-505`) — `init_batch` chooses
    `split_seq(n_ubatch)` when all tokens are outputs, else
    `split_equal(n_ubatch, sequential, n_keep_tail = n_rs_seq + 1)`
    (`llama-memory-hybrid.cpp:81-92`).
  - `src/llama-batch.cpp:665-834` (`split_equal`), `:836-876` (`split_seq`),
    `:631-663` (`split_simple`), `:913` (`ubatch_add`). All three fill each
    ubatch greedily up to `n_ubatch`; for one sequence and n_tokens(10) <
    n_ubatch(16), every one of them yields exactly ONE ubatch of 10 tokens.
  - Tap-build working tree diff (`/tmp/llamacpp-inkling-tap`, HEAD = abca69200)
    touches only tap capture (`ggml-cpu`, `llama-graph.cpp` taps,
    `llama-context.cpp:3131` post-compute dump). No split-path change.
- Both readings:
  1. Source rule: a 10-token prompt at `-b 16 -ub 16` forms ONE prefill
     ubatch/graph of 10 tokens. No function in `llama-batch.cpp` at abca69200
     can emit the non-greedy sequence 1,2,6,4.
  2. Observed record (`focused.log` 2026-11-26): graphs of 1,2,6,4 tokens.
     Note the sum is 13, not 10, and the record itself is internally tense
     ("last graph holds positions 6..9" = 4 tokens, "6-token graph for 2..5" =
     4 positions), so the raw evidence for the sequence is a prose note, not
     captured server output; no raw server log in the evidence directory shows
     per-ubatch sizes.
- The live oracle (tap build, port 8100) was held by another agent's capture
  (`/tmp/opencode/kdump2` flow) during this window, so it was not disturbed and
  not probed. A decisive reproduction would be: fresh `llama-server` from the
  tap build, `-b 16 -ub 16 --no-warmup`, the exact 10-token prompt,
  `cache_prompt=false`, counting graph computes and their `n_tokens` with tap
  logging of ubatch size.
- Per spec stop conditions ("The pinned llama.cpp split rule contradicts the
  observed 1,2,6,4 sequence and no source-level explanation exists → stop,
  report NEEDS_DECISION — never encode a fitted rule"), no split function was
  implemented and no tests were written past the gate. T1–T4 remain RED-by-
  absence; tree is unchanged from spec commit `462c25a16`.

## 2026-11-29T09:40:00Z — decisive observation (coordinator-authorized experiment): multi-ubatch IS formed; mechanism is the SERVER checkpoint rule, not split_equal — returning NEEDS_DECISION

Coordinator authorized one experiment on this host under `/tmp/bigmodel.lock`
(port 8177; the 8100 oracle of the other lane was untouched). One-line
`fprintf(stderr, "UBATCH_DBG n_tokens=...")` added at the ubatch consumption
point (`/tmp/llamacpp-inkling-tap/src/llama-context.cpp:2355`, `decode()` `do`
loop); later passes added capture-only fprintf in
`src/llama-memory-hybrid-iswa.cpp`, `src/llama-batch.cpp` (`split_equal`), and
`tools/server/server-context.cpp` (`FILL_DBG`/`DECODE_DBG`). Rebuilt
`/tmp/llamacpp-inkling-tap-build` CPU-only (`cmake --build -j16 --target
llama-server`). MemAvailable 190 GB before load.

- Model: `/tmp/inkling-ref/Inkling-2-Mini-UD-Q4_K_M.mainline.gguf` (sha256
  matches the W1 golden record). Prompt: the EXACT raw golden
  "Write a Python function that reverses a string." = the 10 prompt tokens
  `[3711,149878,152743,150131,149890,156815,82,149878,150379,13]` from
  `/tmp/inkling2-w1/tests/parity/goldens/inkling2_loop_gguf_q4km/llamacpp-abca69200.json`.
- Command (both passes identical):
  `llama-server -m <model> --host 127.0.0.1 --port 8177 --threads 1 --no-warmup
  --ctx-size 256 --batch-size 16 --ubatch-size 16 --parallel 1 --no-webui`
  then one POST `/completion` `{"prompt":..., "n_predict":1,
  "temperature":0, "cache_prompt":false}`; server killed by PID after.
- **Observed ubatch sequence — IDENTICAL both passes: 2, 6, 4**
  (`/tmp/ubatch-exp-pass1.log`, `/tmp/ubatch-exp-pass2.log`; passes 5-7 with
  deeper instrumentation reproduce 6,4 for the request). `tokens_evaluated=10`;
  server progress log: "prompt processing, n_tokens = 6, progress = 0.60".
- **Mechanism, pinned at abca69200 (NOT the batch splitter):**
  1. `tools/server/server-context.cpp` `pre_decode()` prompt-fill loop: with
     checkpoints enabled (`do_checkpoint`; `n_ctx_checkpoints` default ON,
     COMPLETION tasks) the loop breaks early via
     `const int checkpoint_offsets[] = {4 + n_ubatch, 4};` when
     `task->n_tokens() == prompt_n + min(n_batch, offset)` (ref upstream PR
     #20288) — the server intentionally stops the batch 4 tokens before the
     end so a checkpoint can be created. 10-token prompt at -b 16 -ub 16 →
     first batch of 6 (10 = 6 + 4), second batch of 4. This is the 6,4.
  2. The 2-token graph happens BEFORE server init (log line 681 vs line 730
     "srv load_model: initializing"): a load-time probe compute in model load,
     not a request graph. `--no-warmup` does not cover it.
  3. The old record's 1-token graph is the same class: a warmup/probe artifact
     of the 2026-11-26 capture, not a prefill chunk. The "sums to 13, not 10"
     tension is resolved — 1 and 2 were never prompt tokens.
  4. llama-side, `llama_memory_hybrid_iswa::init_batch`
     (src/llama-memory-hybrid-iswa.cpp:92) selects
     `split_equal(n_ubatch=16, !unified, n_keep_tail = n_rs_seq > 0 ?
     n_rs_seq+1 : 0)` with **n_rs_seq = 0** for this model → n_keep_tail = 0 →
     `split_equal` (src/llama-batch.cpp:665-833) fills greedily and NEVER splits
     a 6- or 4-token batch: each server batch becomes exactly ONE ubatch
     (instrumented: "SE_DBG break: exhausted").
- **Why I stopped (dispatch branch rule):** reproducing the oracle's graph
  boundaries requires encoding the SERVER checkpoint-offset rule
  ({4+n_ubatch, 4}, gated on n_ctx_checkpoints and task type), while the
  committed spec (`.agents/specs/chunked-prefill.md` Upstream anchors /
  Design §3) pins the split rule to `llama-batch.cpp` and treats 1,2,6,4 as
  prefill graph boundaries with warmup "excluded by --no-warmup" — which this
  experiment falsifies (2 survives --no-warmup; 1 and 2 are probes). T1's
  target sequence would encode probe artifacts + server segmentation policy,
  semantics the spec does not authorize. Per the dispatch's contradiction
  branch: STOP, NEEDS_DECISION. No T1-T4, no implementation, no commit.
  Tree unchanged from spec commit 462c25a16 apart from this append.
- Tap tree state: capture-only fprintf at the sites named above; nothing
  changed under the repo beyond this file. Experiment servers killed by PID;
  bigmodel lock released. Logs: /tmp/ubatch-exp-pass1.log, pass2, pass5,
  pass6, pass7.

## 2026-11-29T07:20:00Z — implementation per the AMENDED spec (server checkpoint rule)

Spec read WHOLE first (3a27457bf, the amended pin). The pinned rule is
UNAMBIGUOUS in source — no NEEDS_DECISION. Transcribed from
`git show abca69200:tools/server/server-context.cpp` `pre_decode()`:

- **Design item 3 Outcome pin (file:line):**
  `tools/server/server-context.cpp:4350-4360` — the `do_checkpoint` gate chain
  (`n_ctx_checkpoints > 0` AND `task->type == SERVER_TASK_TYPE_COMPLETION` AND
  the memory-shape condition `seq_rm_type FULL/RS || n_swa > 0`);
  `tools/server/server-context.cpp:4479-4495` — the fill-loop early break:
  `static const int checkpoint_offsets[] = {4 + n_ubatch, 4};` with
  `const int n_last = std::min(n_batch, offset);` and the break when
  `slot.task->n_tokens() == slot.prompt.n_tokens() + n_last` (upstream PR
  #20288). `llama-batch.cpp` does NOT split here (n_rs_seq = 0 → greedy fill;
  `src/llama-memory-hybrid-iswa.cpp:92`).
- **Mapping** (encoded in `include/vllm/v1/worker/gpu/prefill_chunks.h`): the
  server batch (fill cap `n_batch`) is the scheduler step's scheduled range, so
  `n_batch` maps to `max_num_batched_tokens` (the per-step budget);
  `n_ubatch` maps to the new `EngineParams::prefill_ubatch` knob; the
  `do_checkpoint` gate maps to `knob > 0` (0 = default = inert).
- T1 RED (verbatim, header absent):
  `test_prefill_chunks.cpp:20:10: fatal error: vllm/v1/worker/gpu/prefill_chunks.h:
  No such file or directory` — compilation terminated, ninja build stopped.
- T1–T4 GREEN: `test_prefill_chunks` 5 cases / 1274 assertions, 0 failed
  (doctest Status: SUCCESS!), build Debug at /tmp/engcp-build.
  - T1 table: (10,16,16)->{6,4}; (5,16,16)->{1,4}; (4)->{4}; (16,16,16)->{12,4};
    (20,16,16)->{4,12,4}; (40,16,16)->{16,8,12,4}; checkpoints off -> no split
    (greedy n_batch caps only); 20x4x4 totals sweep summing exactly, no empty
    chunk. One expected-vector slip ({12,12,6} for T=30) was corrected against
    the RULE (break at 14 via offset 4+ub=20, then 12 via offset 4): {14,12,4}.
    Never fitted to the observation; {6,4} falls out of the rule.
  - T2: PlanPrefillChunks gates (knob/multi-req/decode/spec/mm/full-logits/
    live device ids) + SliceCommonAttentionMetadata row slices (query_start_loc,
    num_computed = context before the chunk, seq_lens = context through it,
    slot_mapping rows).
  - T3: per-chunk GDN rebuild keeps the SAME compact state slot and flips
    has_initial_state from context>0 — chunk k+1 addresses exactly the state
    chunk k wrote (bit-exact by address identity; the GdnStateCache buffers are
    persistent and written in place).
  - T4: knob 0 -> empty plan -> exactly ONE forward per step.
- Production wiring (reachability): `EngineParams::prefill_ubatch`
  (model_loader.h) -> `LoadedEngine` ctor body `runner_.set_prefill_ubatch`
  (model_loader.cpp) -> `GPUModelRunner::prefill_ubatch_` (runner.h) ->
  the forward site in `execute_model` (runner.cpp, the line that was
  `ForwardLogits logits = ModelRegistry::Forward(*model_, forward_input);`):
  plan computed BEFORE forward input; `chunk_plan.size() <= 1` takes the
  existing single forward unchanged; otherwise one `ModelRegistry::Forward`
  per chunk, in order, final chunk carrying the gathered last-prompt-token row.
- Focused gate: ctest
  `^(test_prefill_chunks|test_runner|test_prepare_inputs|test_input_batch|test_engine_core|test_llm_engine|test_engine_types)$`
  — 7/7 passed.
- Scope honesty (spec `## Owed`): the split is per the single-request prefill
  population; multi-sequence mixed steps take the whole-step path (the range is
  one stream to the rule — asserted in T1 so the boundary is pinned, not
  accidental). Full-engine (synthetic-model) execution of T2/T3 was NOT run:
  no synthetic-model engine fixture exists in-tree on CPU (the paged-engine
  suites SKIP without real checkpoints), so T2/T3 are asserted at the
  runner-slice/metadata level the production loop composes. Flagged for the
  reviewer; the consuming model row's token gate remains the row's judge
  (spec §Gates).
- Preflight `--staged` started in background after this entry.

## 2026-11-29T07:55:00Z — preflight + commit

- Preflight `--staged` run 1: FAIL check-agent-record — the 4-line loader
  insertion shifted the ENG-MOE-LOADSTREAM record anchor
  (`src/vllm/entrypoints/model_loader.cpp:2576` -> `:2580`,
  `LoadedEngine::FromModelDir`). Repaired the anchor in
  `.agents/engine-matrix.md` (record-staleness repair, checker untouched);
  `check-agent-record --report` -> rot 0.
- Preflight `--staged` run 2: exit 0 ("ok 9 files changed, 680 insertions(+),
  3 deletions(-)").
- Committed as `1f4069521` on `row/ENG-CHUNKED-PREFILL` (base spec commit
  `3a27457bf`). No push.

## 2026-11-29 (repair round) — F1 + F2 review findings repaired, commit 77472837c

- F1 (reachability, critical): added
  `TEST_CASE("ENG-CHUNKED-PREFILL: execute_model runs ONE forward PER CHUNK")`
  in `tests/vllm/v1/worker/test_runner.cpp` (tail). It enters through the
  PRODUCTION entry point `GPUModelRunner::execute_model` on CPU with a
  counting synthetic model (`ChunkCountingModel` + `ModelFactory` whose
  forward records call count and each call's token-row width; fixture
  pattern from `test_device_token_ids_refusal.cpp`; the runner ctor routes
  through `ModelRegistry::Prepare`, so the fixture also registers a no-op
  prepare). 10-token single-request prefill, `max_num_batched_tokens=16`:
  knob 0 → exactly 1 forward of 10 rows; `set_prefill_ubatch(16)` → exactly
  2 forwards, (6, 4) in order. This supersedes the earlier caveat that T2/T3
  were never exercised through full runner execution — the forward loop now
  is.
- F1 mutation-RED (verbatim): with the PlanPrefillChunks call site neutered
  at `src/vllm/v1/worker/gpu/runner.cpp:3302` (plan forced empty, exactly the
  reviewer's mutation), the focused case REDs:
  `ERROR: CHECK( g_chunk_forward_calls == 2 ) is NOT correct! values: CHECK( 1 == 2 )`
  and `FATAL ERROR: REQUIRE( g_chunk_forward_token_counts.size() == 2 ) ... (1 == 2)`
  (doctest, `Status: FAILURE!`, 1 failed / 1). After restoring runner.cpp the
  case is GREEN (9/9 assertions, `Status: SUCCESS!`).
- F2 (T1 blind spot): two new subcases in
  `tests/vllm/v1/worker/test_prefill_chunks.cpp` with n_batch >= n_ubatch + 4:
  (T=12, b=16, ub=4) → {4, 4, 4} and (T=13, b=16, ub=8) → {1, 8, 4}; plus
  (T=17, b=16, ub=32) → {1, 12, 4} pinning the min(n_batch, 4+n_ubatch) half.
  NOTE: the finding's example value {8, 4} for (12,16,4) is wrong under the
  pinned rule — offsets are iterated in {4 + n_ubatch, 4} order, first match
  breaks (server-context.cpp:4480-4490 @ abca69200), so {4, 4, 4} is correct
  and equally distinctive against the reviewer's {n_ubatch, 4} mutation.
- F2 mutation-RED: applying the reviewer's offset mutation
  (`{n_ubatch, 4}` in `include/vllm/v1/worker/gpu/prefill_chunks.h:66`),
  the new cases RED (`PrefillCheckpointChunks(12, 16, 4, true)` != {4, 4, 4}
  and `(13, 16, 8, true)` != {1, 8, 4} — 1 failed / 5 cases); the min() case
  stays green under that mutation by design (it pins the min() half, not the
  order). Header restored byte-for-byte; GREEN (5/5 cases, 1277/1277).
- Focused set green after restore: test_prefill_chunks, test_runner (full
  binary, 42 cases 1927 assertions), test_prepare_inputs — all
  `Status: SUCCESS!`.
- Preflight `--staged` (PATH=/usr/share/pwsh-7.6): exit 0 after 1582 s.
- Committed as `77472837c` on `row/ENG-CHUNKED-PREFILL`
  (`test(ENG-CHUNKED-PREFILL): reach the production chunk-forward loop and
  pin the 4+ub offset order`). No push.

## 2026-11-29 — consumer crash repair: hybrid empty slot_mapping in the slice

- Consumer report: the Inkling-2-Mini exact-token gate SIGSEGVs inside
  `vllm::v1::SliceCommonAttentionMetadata` on ce128190e with
  `EngineParams::prefill_ubatch=16`; knob unset → gate green. gdb frame named
  the slice, before any token comparison.
- ROOT CAUSE (source-level, no live gate run needed — the W1 tree
  `/tmp/inkling2-w1` @ 25983a7bd carries the shape): `MakeInkling2LoopKVCache`
  publishes the packed KV group as a `SlidingWindowSpec` (kind kSlidingWindow,
  `inkling2_loop_registry.cpp:122`); the runner's group selector only takes
  kFullAttention/kMlaAttention groups (`runner.cpp:846`), so
  `full_attn_group_id_` stays the -1 sentinel; `MakeCommonAttentionMetadata`
  casts the sentinel and the `group < step.slot_mapping.size()` guard is false
  (`backend.cpp:86-89`), leaving the whole-step `slot_mapping` EMPTY. The
  whole-step path passes it through untouched (the hybrid forward reads pages
  through the runner's per-group tables); the chunk loop sliced
  `cam.slot_mapping.begin() + begin` on the empty vector (`prefill_chunks.h:139`
  pre-fix) — the consumer's SIGSEGV. T2's fixture populated slot_mapping, so
  the shape was never covered: a fixture gap, not a transcription error.
- RED FIRST: new case `T2b: SliceCommonAttentionMetadata rides the empty
  slot_mapping through` (`test_prefill_chunks.cpp:216`) builds the crashing
  shape (10-token prefill, empty slot_mapping + empty block table). Verbatim
  red on the pre-fix header (this build's allocator turned the UB into garbage
  rather than a segfault; the consumer's binary died in the same assign):
  `test_prefill_chunks.cpp:234: ERROR: CHECK( chunk.slot_mapping.empty() ) is
  NOT correct! values: CHECK( false )` — 1 failed / 6 cases, `Status: FAILURE!`.
- FIX (`include/vllm/v1/worker/gpu/prefill_chunks.h:139-149`): guard the slice
  on `!cam.slot_mapping.empty()`; an empty step-level slot_mapping rides
  through empty — byte-identical to what the whole-step path hands the model.
  Populated slot_mappings slice exactly as before (T2 unchanged, green).
- GREEN after: test_prefill_chunks 6/6 (1291/1291), test_prepare_inputs 9/9,
  test_runner 42/42 (1927/1927) — all `Status: SUCCESS!`, CPU-only.
- Mutation checks (tree restored byte-for-byte after each, `cmp` verified):
  1. runner.cpp plan forced empty → F1
     (`ENG-CHUNKED-PREFILL: execute_model runs ONE forward PER CHUNK`) RED
     (7 assertions, 2 failed, `Status: FAILURE!`); restored.
  2. header guard reverted (`if (true)`) → T2b RED (14 assertions, 2 failed,
     `Status: FAILURE!`); restored.
- Focused gate re-run green after both restores. Preflight `--staged`
  (PATH=/usr/share/pwsh-7.6) launched; result recorded below.
- Consumer re-verification of the staged W1 gate is OWED to the consumer
  (no committed W1 config in this row).
