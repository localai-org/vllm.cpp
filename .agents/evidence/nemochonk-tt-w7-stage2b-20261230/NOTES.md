# NemoChonk TT W7 stage-2b device window — 2026-12-30 (raw evidence)

Raw evidence for spec `nemochonk-nano-tt-w7-dsa.md` ## Evidence stage-2b and
ISSUE-LOCAL-01MAV792681SC19NE742PQRC1T's 2026-12-30 Resolution entry. The
window ran on this host's P150 at head `41e38ae53` under the recorded ritual
(`flock -x $HOME/gpu.lock`; `luwen reset` + 15 s; the `TT_UMD_LOCK` /
`tt_device` shm cleanup; the tt-metal-cache wipe at window open;
`TT_METAL_RUNTIME_ROOT` on the pinned install; `taskset -c 32-63` per run).
The fuller originals lived at `/tmp/nemochonk-tt-w7-logs/` and were
session-local; this directory is the in-tree archive (added by the follow-up
records repair after head `175cb03d7`).

## Inventory

| File | What it is |
|---|---|
| `device-sweep.sh` | the pass-1 sweep script (defective exit capture; see below) |
| `device-sweep-pass2.sh` | the pass-2 sweep script (per-command `rc=$?` capture) |
| `device-exits.log` | pass-1 per-gate exit lines — VOID as exit evidence for the defective capture (see below) |
| `device-exits2.log` | pass-2 per-gate reset/run exits |
| `sha256-step0.log` | the six staged shard/params/tokenizer sha256 pins, all matching, exit 0 |
| `dev-w1.log`, `dev-w2.log`, `dev-w3.log` | canary TAILS (last 30 lines: doctest summary + `Status: SUCCESS!` + UMD teardown) |
| `dev-nemochonk_tt.log` | FULL `test_nemochonk_tt` at HEAD with the card present — carries the band table |
| `dev-realckpt.log` | FULL: the realckpt parity leg at HEAD |
| `dev2-test_model_registry.log`, `dev2-test_nemochonk.log`, `dev2-test_nemochonk_forward.log` | pass-2 TT-build CPU-tier runs, whole logs |
| `cpu-gates-exits.log` | the CPU-build per-binary exits |
| `cpu-realckpt-case1.log` | the CPU-build realckpt case-1 summary |
| `san-test_nemochonk_forward.log` | the sanitized FULL forward re-run (ASan+UBSan, `VT_POOL_BYPASS=1`) |
| `dev-full-backend.excerpt.log` | excerpt of the 2014-line FULL `test_tenstorrent_backend` log: banner (1-2), the sibling `0/200` leg + the failing case's full span + the RAC-seeded sweep + the unsynced-staging `0/50` leg (1826-1892), the doctest summary (2005-2007) |

Tail policy: `dev-w*.log` are the last 30 lines of their originals; the
dropped head matter is per-case doctest output the records do not cite.

## The band table, measured at the window

`dev-nemochonk_tt.log` carries every value (7 cases | 101 assertions,
0 failed, 0 skipped, `[doctest] Status: SUCCESS!` at :72):

| Leg | Measured (log line) | Band |
|---|---|---|
| device last-row, step 0 | 5.73583e-4 (:41) | 1e-3 |
| device last-row, step 1 | 5.23970e-4 (:43) | 1e-3 |
| device last-row, step 2 | 2.50865e-4 (:45) | 1e-3 |
| host-rig stage-2, non-FP8 `**` | 2.23517e-8 / 1.49012e-8 (:51, :53) | 1e-5 |
| host-rig stage-2, FP8 `**` | 3.07336e-8 / 2.23517e-8 (:59, :61) | 1e-5 |
| host-rig MTP draft | 5.96046e-8 (:67) | 1e-5 |

Every measured value lands ON the W4 recorded table, so no assertion was
added or tightened and no mutation set is owed.

## The pass-1 script defect (why `device-exits.log` exit lines are VOID)

Pass 1's `device-sweep.sh` expanded `$?` after a command substitution in the
same word, which writes 0 regardless of the child's status — every exit line
it printed is void exit evidence. Its TT-build CPU-tier leg also called three
binaries that build dir had never built (`taskset: failed to execute ...`).
The doctest summaries in the per-gate logs are the authoritative per-gate
results; the affected gates were RE-RUN in pass 2 (`device-sweep-pass2.sh`,
per-command `rc=$?` capture; `device-exits2.log`) after building the three
targets in the TT config. No gate result rests on the defective capture: the
canary claims rest on each log's `[doctest] Status: SUCCESS!` at tail :23 in
each archived tail (original-log :75/:71/:65), not on pass-1 exits.

## The single FULL `test_tenstorrent_backend` failure (dispositioned)

146 cases | 145 passed | 1 failed, assertions 821,760 | 821,759 | 1 — the one
failure is the dispositioned intermittent `kTENSTORRENT kMatmulBT M=9 bfp8
with unsynced staging temporary`'s fresh-per-seq PA arm: `:17208
CHECK(r.max_abs < kPaSweepGarbage)`, fresh-per-seq seq=2 max_abs 900.059,
`garbage seqs = [2 ] / 8 swept` — the class-A widening campaign's W20/M=9
seq=2-garbage family (`.agents/evidence/tt-unit-reds-20261220/lane/NOTES.md`;
the W3 run read max_abs 1080 at the same seq). The excerpt carries the whole
neighborhood: the failing case's header, its eight per-seq messages, the
garbage-seq summary and the ERROR through its `logged:` line
(`dev-full-backend.excerpt.log` :16-:38, log lines 1836-1858); the sibling
legs — `bad_reps=0/50` on the failing case's
warm leg, the unsynced-staging M=9 bfp8 repeated-warm summary at test-file
`:17320` (log line 1890, excerpt from log lines 1888-1890) — and
`bad_reps=0/200` on the sibling `warm repeated M=9 bfp8` leg at test-file
`:17118` (log line 1832, excerpt from log lines 1830-1832); and the
RAC-seeded sweep `garbage seqs = []` (log lines 1826 and 1881, excerpt :6 and
:61). The final
doctest summary reads `Status: FAILURE!` (log line 2007) because of this one
dispositioned case; nothing outside the dispositioned set failed.

## The W8 reconciliation

The W8 FP8 wave's parity moment (spec `nemochonk-nano-tt-w8-fp8-arms.md` ##
Evidence) had already measured the realckpt leg at the W8-FP8 head; the MTP
commits between that run and this window's HEAD (`f54dafb74..41e38ae53`)
touch the trunk files, so the window RE-MEASURED the leg at HEAD instead of
citing W8's run — and reproduced W8's numbers exactly (`dev-realckpt.log`):
token ids `cpu=[1 2 3 3236 3236 ] tt=[1 2 3 3236 3236 ]` (:43), argmax gaps
cpu 0.135765/1.78441, tt 0.172528/1.83411 (:37, :40), 2 steps, 0 mismatches,
2 cases | 5,041,720 assertions, 0 failed (:47-49), deferred load-through
4.03 s at 28.1183 GB peak RSS (:23; W8's cold read 77.5 s / 28.26 GB — the
shard page cache was warm from the sha256 read; the resident is the same).
The CPU tier W8 had already measured at HEAD too; the window re-ran it anyway
with the same counts.
