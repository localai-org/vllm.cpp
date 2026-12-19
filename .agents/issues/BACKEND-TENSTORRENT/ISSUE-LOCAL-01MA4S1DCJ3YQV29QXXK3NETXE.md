ID: ISSUE-LOCAL-01MA4S1DCJ3YQV29QXXK3NETXE
Title: qwen38-27B keep-quant TT gate: (6,2) near-tie re-roll, pair re-captured and re-gated
Row: BACKEND-TENSTORRENT
State: CLOSED
Kind: gap
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-18
Updated: 2026-12-18
Closed: 2026-12-18

## Problem

The qwen38-27B Q4_K_M keep-quant TT gate (tests/parity/test_qwen35_paged_engine.cpp RunGate)
fails REQUIRE(anchor_ok) against the committed TT capture pair at
`anchor drift prompt[6] tok=2 engine=13 committed anchor=303`. Re-measured at HEAD
215dac57c on the P150 (flock mutex, taskset 96-127, 9cca6a3e893 install, 987 s):
the same cell with the same values (`repair/27b-tt-samplerdump-head.log` in the
row worktree).

**RETRACTED (with provenance).** The original record said:

> This is classified B (a real TT bug), not a stale anchor. At (6,2) the triple
> is: recorded anchor 303, CPU engine 303, TT engine 13. The CPU arm of the same
> binary reproduces the committed anchor row for prompt 6 at all 16 cells, so
> the anchor still describes the CPU engine and only the TT arm disagrees. The
> committed teacher-forced gap at that cell is 0 mnats (the anchor token is the
> oracle greedy), so the TT token is not an admissible near-tie flip. Per the
> binding rule: STOP, report, do not re-capture.

**The original's Extra pin paragraph is quoted here rather than silently
deleted:**

> Extra pin: this is not caused by the pin advance - the old pin fails too - but
> the old-pin cell (1,4) IS a 32-mnat near-tie flip (TT 2512 = oracle greedy,
> anchor 2944), a different failure mode from the new pin's gap-0 divergence.

Its first half is retained as history: on the old pin, cell (1,4) was a 32-mnat
near-tie flip, with TT 2512 the oracle greedy and anchor 2944. Its second half,
"a different failure mode from the new pin's gap-0 divergence", is retracted
with the class-B call: a gap-0 cell means the oracle agrees with the anchor
token, and the TT arm's own margin at (6,2) is 9.5 mnats, so the new pin shows
the same near-tie shape rather than a distinct failure mode.

The class-B call is retracted because the CPU half of it was never
anchor-adjudicated:

- The cited CPU run (`27b-cpu.log`, 2026-12-18 15:09, 69 s) ran with
  `VT_DUMP_IDS` set, and tests/parity/test_qwen35_paged_engine.cpp:435
  (`anchor_ok = dump || first_div < 0`) BYPASSES the anchor REQUIRE in that
  mode. Its `1/16 PASS ... max gap 0 @ prompt[-1] tok=-1` line cannot decide
  CPU-vs-anchor.
- At HEAD the CPU arm does not reach the anchor loop at all: it exits 77 with
  `goldens are ROCm-oracle-captured; this run is on device type 0`
  (`repair/27b-cpu-nodump-head.log`), with or without `VT_DUMP_IDS`.
- With a local, uncommitted measurement bypass (`VT_GATE_MEASURE_CPU`), the CPU
  arm runs and its FIRST anchor drift is `prompt[8] tok=11 engine=321 committed
  anchor=13` (`repair/27b-cpu-anchor-measure.log`). It does reproduce prompt 6
  at all 16 cells, but not the whole anchor.
- `our_ids.i32` is tracked and equals `our_ids.npy` at all 256 cells, but its
  mtime (15:25) postdates the 15:10 run and no log records that write. It is
  not evidence of an adjudicated CPU run.

**The CPU measurement is a local diagnostic, not committable evidence.**
`repair/27b-cpu-anchor-measure.log` reached the anchor loop only through the
uncommitted `VT_GATE_MEASURE_CPU` bypass, which is absent from the tree at HEAD,
and the probe source was never committed and is no longer in the worktree. The
log header records `VT_GATE_FORCE_CPU=unset VT_MARGIN_PROBE=unset
VT_DUMP_IDS=unset`, so the log itself does not name the bypass. Its numbers are
retained as diagnostics only: the conclusion that the CPU half was never
anchor-adjudicated rests on the retained log and the sampler dump, not on a
reproducible command.

## Measurement at (6,2)

Read-only sampler dump of the exact logits row the sampler draws from
(local uncommitted probe in src/vllm/v1/sample/sampler.cpp; the probe does not
mutate the row):

| arm | top1 | top2 | gap |
|---|---|---|---|
| TT (`repair/27b-tt-samplerdump-head.log`) | 13 @ 20.258175 | 303 @ 20.248663 | **9.512 mnats** |
| CPU (`repair/27b-cpu-anchor-measure.log`) | 303 @ 20.282135 | 13 @ 20.201454 | **80.681 mnats** |

At the CPU arm's own first drift (8,11): top1 321 @ 21.576340, top2 13 @
21.474663, gap 101.677 mnats.

**Discarded probe.** `repair/27b-tt-marginprobe-head.log` (`VT_MARGIN_PROBE=1`)
is DISCARDED, and no number from it is cited. It is inconsistent with the kept
run at the same HEAD: it reports `anchor drift prompt[0] tok=3 engine=198
committed anchor=760`, while the kept sampler-dump run first drifts at (6,2).
The per-step probe perturbs the executed path, so its token sequence is not the
production sequence.

## Classification

Band-internal re-roll, not a confirmed TT bug: at (6,2) tokens 13 and 303 are
within 0.0095 nats on the TT arm and 0.0807 nats on the CPU arm, both far inside
the 500-mnat band.

Wording: commit 87d35d825's body says "band-internal re-roll, not a TT bug".
That was stronger than the evidence then: a 9.512-mnat TT margin and an
8.39-mnat oracle margin make a flip plausible but do not prove the
classification. The re-capture below is what decides, and it supports
"band-internal re-roll". It still does not prove the TT kernels correct: it
shows every flip lies inside the ratified 500-mnat band.

## Oracle and re-capture status

**RETRACTED: the b10451 blocker.** The 2026-12-18 record said:

> The TT ids can be re-captured from a `VT_DUMP_IDS` run, but the gap array must
> be re-derived with the pinned llama.cpp b10451 oracle, and on this host that
> oracle rejects the pinned 27B artifact during load (`missing tensor
> 'blk.64.ssm_conv1d.weight'`; forcing `qwen35.block_count=64` then fails the
> tensor-count check, expected 866 got 851), with no recorded MTP-strip or
> override recipe.
>
> Deriving the gap from the TT arm's own logits would be an invented update
> path, so it was not done.

That is false. The b10451 records (`.agents/oracles/llama-cpp.md`;
`docs/bench-evidence/oracle-llamacpp-b10451-gateable-20260822.md`) say b10451
loads 851 of the 866 tensors, ignores the 15 `blk.64` tensors, reads
`nextn_predict_layers=1` so `n_layer()=64`, and runs the model; `TENSOR_SKIP`
still counts in `n_created`, so 851+15=866 is clean.

The binary in that run was not b10451. `repair/oracle/build/bin/llama-tokenize
--version` reports `version: 0.1.0-dev (build 7050, commit 215dac57c)`;
`repair/oracle/src` carries no `.git`, and 215dac57c is the parent vllm.cpp
checkout's commit. The run logged `n_layer = 65`, which is a build that ignores
nextn, and `repair/oracle/validate/` held no oracle log. The `n_layer = 65` line
also does not describe that 7050 build: with the ambient `LD_LIBRARY_PATH`,
`libllama.so.0` resolves to `/home/lu_zero/.local/lib64/libllama.so.0`
(`0.0.8980`), and with `LD_LIBRARY_PATH` pointed at `repair/oracle/build/bin`
the same reader loads the artifact at `n_layer = 64`.

**b10451 was built on this host, and it loads and runs the artifact.** The
source is the pinned object `10bf611e533d81f739128304991c5e133c6aebd8` (tag
b10451), extracted with `git archive` from a local object store that contains
the commit, and built CPU-only with the recorded recipe (`GGML_NATIVE=ON`,
shared libraries, tools off). Against
`/mnt/models/unsloth-qwen3.8-27B-gguf/Qwen3.8-27B-Q4_K_M.gguf` (sha256
`7e78da5d...c6fe169`, the pinned artifact) it reports `n_layer = 64` and
`n_layer_all = 65`, decodes all 16 prompts greedily and teacher-forced, and
exits 0. Retained: `repair/oracle/validate/b10451-load-run.log` and
`b10451-validation.txt`.

**The gap array is unchanged.** Teacher-forcing the committed TT capture ids
(`our_ids_tenstorrent_capture.npy`) with b10451 reproduces
`neartie_gap_mnats_tenstorrent_capture.npy` at all 256 cells: the same 7
non-zero cells (32, 61, 60, 29, 14, 62, 37 mnats) and the same 62-mnat maximum.
`scripts/qwen3-neartie-gap-llamacpp-oracle.py` over b10451 logit dumps agrees
with the reader's array. At (6,2) the oracle ranks 303 over 13 by 8.39 mnats
(logits 20.250027 and 20.241636), so the TT arm's 9.512-mnat flip is an
admissible near-tie on the oracle's own numbers as well.

**The pair was re-captured and re-gated GREEN.**

- Fresh TT capture (`VT_DUMP_IDS=1`, HEAD 87d35d825, P150, flock mutex,
  taskset 96-127, install
  `/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium`): 52 of 256 cells
  changed from the committed anchor. The first is (6,2): quoted old anchor
  303, new capture 13. The committed `our_ids_tenstorrent_capture.i32` was a
  zero placeholder; the fresh dump fills it with the captured ids
  (`repair/27b-tt-dump-b10451.log`).
- Gap re-derived with b10451 on the new ids: max 88 mnats at (11,5), 8
  non-zero cells, 0 above the 500-mnat band. At (6,2) the gap is 8 mnats,
  matching the oracle's own 8.39-mnat separation between 303 and 13.
- Re-gate without `VT_DUMP_IDS` on the same host: SUCCESS, 147/147 assertions,
  16/16 prompts (11 strict + 5 near-tie), max gap 0.088 nats @ (11,5), 0
  forward-divergent, exit 0, backend proof on device type 6 with 0 declines
  (`repair/27b-tt-regate-b10451pair.log`).

## Committed evidence

The minimal subset is committed at
`docs/bench-evidence/tt-anchor-recapture-20261218/` (README.md plus
`b10451-validation.txt`, `wrong-binary-build-info.txt`,
`b10451-load-run-excerpt.txt`, `b10451-neartie-script.log`,
`neartie-gap-newids-b10451.log`, `tt-dump-b10451-excerpt.txt`, and
`27b-tt-regate-b10451pair.log`). The full load and TT-dump logs are /tmp-local
at `/tmp/tt-anchor-recapture/repair/oracle/validate/b10451-load-run.log` and
`/tmp/tt-anchor-recapture/repair/27b-tt-dump-b10451.log`; the ~350 MB oracle
logit dumps are not committed.

The gap derivation was re-run on 2026-12-18 from the committed re-captured ids:
the b10451 dumps were regenerated into `/tmp/tt-anchor-b2`, and
`scripts/qwen3-neartie-gap-llamacpp-oracle.py` reproduced the committed
`neartie_gap_mnats_tenstorrent_capture.npy` bit-for-bit (the command line is in
the README and at the head of `neartie-gap-newids-b10451.log`).

Two logs are non-evidence, recorded as one-line dispositions:
`repair/27b-tt-marginprobe-head.log` is DISCARDED (the probe perturbs the
executed path, so no number from it is cited), and
`repair/27b-cpu-anchor-measure.log` is a CPU diagnostic only (it reached the
anchor loop through the uncommitted `VT_GATE_MEASURE_CPU` bypass).

## Resolution

- 2026-12-18 (helper, row/BACKEND-TENSTORRENT-anchor-recapture): retracted the
  class-B call. The CPU evidence it rested on came from a `VT_DUMP_IDS` run in
  which the anchor REQUIRE is bypassed (test:435), and the retained
  `our_ids.i32` has no log for its post-run write. Measured the deviating
  token's own margin at HEAD: TT 9.512 mnats (13 over 303), CPU 80.681 mnats
  (303 over 13). Reclassified as a band-internal re-roll. The pair re-capture is
  owed and blocked on the pinned llama.cpp b10451 oracle loading the 27B
  artifact; the issue stays OPEN until that gap is re-derived and the gate is
  green. [RETRACTED 2026-12-18: b10451 does load the artifact; see "Oracle and
  re-capture status".]
- 2026-12-18 (helper, same row): corrected the blocker and the evidence
  provenance. The rejected run was a build reporting 7050/215dac57c, not
  b10451, and its `n_layer = 65` line belongs to a shadowed installed
  `libllama.so.0` (`0.0.8980`), not to that build. A b10451 oracle built from
  the pinned commit loads and runs the artifact, and reproduces the committed
  gap array exactly.
- 2026-12-18 (helper, same row): re-captured the TT pair and re-gated green.
  The fresh capture differs from the old anchor at 52 cells, first (6,2)
  (old 303 quoted, new 13); the b10451 gap on the new ids has max 88 mnats at
  (11,5) and 0 cells above the band; the re-gate passes 16/16 with 0
  forward-divergent. The old gap array was reproduced cell-for-cell first, so
  the oracle path did not change; only the ids and their gap did. The first
  flip is a near-tie (oracle 8.39 mnats between 303 and 13), and the other 51
  cells are its cascade. The issue closes.
- 2026-12-19 (coordinator, same row): rebase record. The row branch was
  rebased onto main 482a5f8ad, which carries the stale supported-arch pin
  fix. Every commit replayed unchanged (`git range-diff` reports `=` for
  all six) and the row's net delta is byte-identical, so every measurement
  above stands at the same content. Commit identities changed. The SHAs
  quoted above are the pre-rebase identities the runs observed:
  215dac57c is now 92391b3bd, 87d35d825 is now 8568f9be8, 388d0487a is
  37cfc8447, 5d11e17e7 is 3369ba2be, 432653b93 is 223892b33, and
  ed564e824 is d409b43a4.
