ID: ISSUE-LOCAL-01MA4S1DCJ3YQV29QXXK3NETXE
Title: qwen38-27B keep-quant TT gate: (6,2) is a 9.5-mnat near-tie re-roll, not a proven TT bug; re-capture owed
Row: BACKEND-TENSTORRENT
State: OPEN
Kind: gap
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-18
Updated: 2026-12-18
Closed: -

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
> oracle greedy), so the TT token is not an admissible near-tie flip.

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

## Classification

Band-internal re-roll, not a confirmed TT bug: at (6,2) tokens 13 and 303 are
within 0.0095 nats on the TT arm and 0.0807 nats on the CPU arm, both far inside
the 500-mnat band.

The re-capture is OWED and was NOT done. The TT ids can be re-captured from a
`VT_DUMP_IDS` run, but the gap array must be re-derived with the pinned
llama.cpp b10451 oracle, and on this host that oracle rejects the pinned 27B
artifact during load (`missing tensor 'blk.64.ssm_conv1d.weight'`; forcing
`qwen35.block_count=64` then fails the tensor-count check, expected 866 got
851), with no recorded MTP-strip or override recipe. Deriving the gap from the
TT arm's own logits would be an invented update path, so it was not done.

## Resolution

- 2026-12-18 (helper, row/BACKEND-TENSTORRENT-anchor-recapture): retracted the
  class-B call. The CPU evidence it rested on came from a `VT_DUMP_IDS` run in
  which the anchor REQUIRE is bypassed (test:435), and the retained
  `our_ids.i32` has no log for its post-run write. Measured the deviating
  token's own margin at HEAD: TT 9.512 mnats (13 over 303), CPU 80.681 mnats
  (303 over 13). Reclassified as a band-internal re-roll. The pair re-capture is
  owed and blocked on the pinned llama.cpp b10451 oracle loading the 27B
  artifact; the issue stays OPEN until that gap is re-derived and the gate is
  green.
