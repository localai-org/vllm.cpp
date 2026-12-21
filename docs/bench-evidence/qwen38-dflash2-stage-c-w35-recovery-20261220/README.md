# W35 — the W31 hunt chain's recovery onto main at pin 9cca6a3e893 (2026-12-20)

The `row/QWEN38-DFLASH2-STAGE-C-HUNT-W31` branch (12 unmerged commits on a
stale 050f9745a base) was recovered onto origin/main `05309ad4c` as
`row/QWEN38-DFLASH2-STAGE-C-HUNT-W31-LAND` and re-adjudicated at the current
tt-metal pin. Logs in this directory are byte-identical to the runs they
record; each run went through the device ritual (luwen reset, 15 s settle,
`/dev/shm` lock cleanup, `taskset -c 32-63`,
`TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium`),
serialized by `$HOME/gpu.lock`.

## The focused unit case: `kMatmulBT M=9 bfp8 with unsynced staging temporary`

Case body verified byte-identical between main and the recovered head. Every
run is a SOLO process (`-tc='*unsynced staging temporary*'`), 8 seqs swept.

**The reproducible contract: the case-level disposition reproduces; the
garbage-set VALUES do not.** The review round re-ran the identical
binary+env repeatedly (8-run mapping, review scratch `m1-*.log`,
2026-12-20/21) and the swept set flips — `[]` PASS, `[4]` FAIL,
`[2 5 6 7 8]` FAIL — including two back-to-back runs of one build where
run 1 swept `[2 5 6 7 8]` FAIL and run 2 swept `[]` PASS with nothing
recorded changed between them. The set is a noisy distribution, NOT a
stable signature; the per-leg values below are single samples of it and
the documented env columns do NOT reproduce them.

| log | tree | `VT_TT_BFP8_SCRATCH` | `VT_TT_BFP8_RESTAGE` | garbage set (single sample) | disposition |
|---|---|---|---|---|---|
| `unit-scratch-ON.log` | head | 1 (default) | default ON | 2 5 6 7 8 (max_abs 1.59507e+38) | FAIL |
| `unit-scratch-ON-dnr-OFF.log` | head | 1 | 0 | 2 5 6 7 8 | FAIL |
| `unit-scratch-OFF-dnr-OFF.log` | head | 0 | 0 | 2 4 5 6 8 | FAIL |
| `unit-mainref-unit.log` | **pure main** `05309ad4c` | unset | unset | 2 4 5 6 8 | FAIL |

Three conclusions:

1. **The pin-advance matrix's leg-6 PASS for this case was a run-shape
   artifact.** That leg ran a 49-case representative subset in ONE process;
   in a solo process the unsynced-staging hazard reproduces on pure main.
   "Main passes, head fails" was never true; the recovered head is not a
   regression.
2. The head's `SCRATCH=0 RESTAGE=0` quadrant and the pure-main control
   FAIL alike (disposition-identical; the historical read that their
   garbage sets were set-identical — `[2 4 5 6 8]` both — was a
   single-sample coincidence the 8-run mapping withdraws): with the
   repair arms off, the recovered chain behaves like main on this case.
3. The case is a hazard REPLAY, not a fix discriminator. The 27B anchor
   below is the discriminator.

## The 27B keep-quant anchor: the fix's A/B

Checkpoint-gated case `qwen3.8-27B GGUF Q4_K_M paged-engine greedy near-tie
gate (Tenstorrent, checkpoint-gated)`, `VLLM_CPP_QWEN38_27B_GGUF` =
`/mnt/models/unsloth-qwen3.8-27B-gguf/Qwen3.8-27B-Q4_K_M.gguf` (17,106,775,008
bytes — the size the gate's REQUIRE names; unsloth `fe1e2a23`).

| leg | tree | `VT_TT_BFP8_SCRATCH` | result | log |
|---|---|---|---|---|
| recovery, knob ON | head | 1 (default) | **PASS: 147/147 assertions**, 2364 s | `anchor-scratch-ON.log` |
| recovery, knob OFF | head | 0 | **PASS: 147/147 assertions**, 2327 s | `anchor-scratch-OFF.log` |
| main control | **pure main** `05309ad4c` | n/a (fix absent) | **PASS: 147/147 assertions**, 2306 s | `anchor-mainref-anchor.log` |
| matrix leg 19 | older main (2026-12-18) | n/a | **FAIL** (anchor drift `prompt[6] tok=2 engine=13 committed anchor=303`, 1255 s) | `.agents/evidence/tt-metal-pin-advance-20261218/matrix-logs/10-qwen38-27b-q4km-new.log` |

## Tail — the attribution the A/B forced

The knob does NOT discriminate: the anchor passes at the head in both knob
states AND on pure main. Two facts explain why, both verified:

1. `VT_TT_WEIGHT_RESIDENCY` was never set in any anchor leg, and
   `Bfp8WeightsEnabled()` requires it explicitly — the ENTIRE BFP8
   staging layer (the W34 scratch, the W25/W26 repair) is INACTIVE in the
   anchor's plain keep-quant decode path. The anchor cannot see the
   staging-scratch fix at all.
2. The chain carries no active-by-default product change in the
   drafter-OFF, non-BFP8 decode path (the W27 sampler delta is
   `VT_EAGER_TOP2_TRACE`-gated; the runner deltas are `VT_DFLASH_HOST`-
   gated; the DNR is `M == 9`-gated and inactive in plain decode).

So the anchor result reads: **matrix leg 19's FAIL is stale at current
main**. The class-A lane's landing between the matrix's base and
`05309ad4c` already repaired the drift the matrix adjudicated as
"pre-existing on both pins"; the leg-19 vs leg-20 drift positions
(`prompt[6] tok=2` vs `prompt[1] tok=4`) were already build-dependent.
The recovery neither fixes nor regresses the 27B anchor: green at both
trees, knob-independent. The W34 staging-scratch fix remains what its own
evidence claims — an OLD-pin (`74bb2db5471`) drafter-ON geometry fix —
and lands as such, with the BFP8-active geometry still open (the solo
unit replay above reproduces on BOTH trees and is the named open
observation).

## What the recovery changed to compile and run at the new pin

The hunt's raw-byte instruments were written against the OLD pin's
`tt::tt_metal::detail::{ReadFromBuffer, WriteToBuffer,
ReadFromDeviceDRAMChannel}`, all removed at `9cca6a3e893`. The recovery's
adaptation commit routes them through `ttnn::read_buffer` / `ttnn::write_buffer`
and collapses the per-bank page reads into one logical prefix read (page p of
an interleaved buffer lives at logical offset p * page_size with
`bank = page % banks` — the identity the W29 scan documents). The W34 README's
pin (`74bb2db5471`) is verified in its own text: its PASS evidence was old-pin
evidence and does not transfer; the anchor legs above are the first new-pin
measurement of the staging-scratch fix.

## Build adaptation (environment, no tree change)

`-DCMAKE_CXX_FLAGS=-DTT_METALIUM_SUPPRESS_DEPRECATED_HEADER_WARNINGS` — the
pin's install emits a deprecation `#warning` (`memory_reporter.hpp:11`) that
the tree's `-Werror` promotes; the reference builds predate it.

## Tail — the scratch-OFF attribution leg

The leg this section reserved was folded into the focused-case table
(`unit-scratch-OFF-dnr-OFF.log`): its disposition is FAIL like every other
quadrant, and its single-sample garbage set carries no signature weight
under the reproducible contract above.

## Final gate lines at the landed head (2026-12-20/21)

- FULL `test_tenstorrent_backend` (`full-gate-final.log`): **141 cases |
  138 passed | 3 failed** — the post-#3644 baseline shape. The three:
  `batched decode RAC is capture-safe` (the named RAC intermittent),
  `TT-PA-SMALL-WINDOW W1: RAC-seeded sweep with the program cache
  disabled` (the named SMALL-WINDOW intermittent), and
  `kGdnStateGather/Scatter match the CPU f32 oracle` — the one deviation
  to name: it dies on the W21 `ScatterRowsExact` refusal
  (`tenstorrent_gdn.cpp:1940`), and the PURE-MAIN binary throws the
  identical refusal on the identical case
  (`unit-mainref-gdnstate.log`) — inherited from main, not introduced by
  the recovery.
- The pure-main reference binary behind both `unit-mainref-*` logs:
  `test_tenstorrent_backend`, built Release/TT from **pure main
  `05309ad4c`** (clean tree, build dir `/tmp/tt-main-ref-build`,
  2026-12-20 21:55 local), 33,202,240 bytes, sha256
  `468287407843add460a8607ac1ae7887b1023da39648bf4ab40052602c9e3292`.
- Canaries, all green: `test_qwen4_exp_tt_w1` 3/3 (48/48), `_w2` 4/4,
  `_w3` 3/3 (48/48), `test_nemochonk` 16/16 (223/223).

## The adaptation commit's page-size correction (round 2)

Round 1 of the full gate failed 8: the pin rejects a `BufferRegion` whose
size is not a page multiple (`buffer.cpp:679`), and a BFP8 tile page is
1088 B, so the adaptation's W31-era `2048`-byte page constant violated it.
Fixed by deriving the stride from `buf->page_size()`; round 2 (this log)
is the corrected binary.
