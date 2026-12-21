ID: ISSUE-LOCAL-01M833SZ523B0B875BWQQW3D2Y
Title: the BFP8 staging-temp recycle hosts the deterministic header clobber; persistent per-shape staging scratch fixes it
Row: QWEN38-DFLASH2-STAGE-C
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-11-23
Updated: 2026-12-21
Closed: 2026-12-21

## Problem

The deterministic BFP8 tile-0 exponent-header clobber (strikes at canary probes #52/#58/#61, Q4_K_M KV64 drafter-ON RESTAGE=0+canary repro) depends on the staging-temp RECYCLE: W34 freeze bisect (VT_TT_BFP8_FREEZE, docs/bench-evidence/qwen38-dflash2-stage-c-w34-20261123/w34-freeze-3) kept the bf16 upload temporaries alive and the entire strike window passed clean while baseline reproduced ARRIVED-ZEROED at the same probe indices; the compile-time constant audit of every cached kernel ELF in the active build key (~/.cache/tt-metal-cache/17089598622106942383) found ZERO victim-base immediates (3,169,493 in-window words are all the known instruction-encoding false-positive class). Fix shipped: Bfp8TypecastInstall stages the bf16 upload into a persistent per-(rows,cols) device scratch that is never freed (default on; VT_TT_BFP8_SCRATCH=0 restores the old path); w34-scratch-1 ran the full repro exit 0 with 0/64 strikes and coherent token output where the corrupted baseline emitted [220,0,0,...].

## W35 recovery (2026-12-20) — the diagnosis does not hold at the 9cca pin

(The Problem text above is the W34-era record at the old pin
`74bb2db5471`; it stands as history, not as the current claim.) At the
current pin `9cca6a3e893` the W35 recovery measured:

- The focused unit case (`kMatmulBT M=9 bfp8 with unsynced staging
  temporary`, body byte-identical between the trees) FAILS on PURE MAIN
  `05309ad4c` too — the case-level red reproduces on both trees, so it
  is upstream of this chain, not a recovery regression. The pin-advance
  matrix's PASS for this case was a 49-case-subset run-shape artifact.
- The scratch fix does NOT fix the case at this pin: the case fails in
  every knob quadrant, with the fix default-ON included. The surviving
  mechanism at `9cca6a3e893` is NOT the staging-temp recycle the W34
  bisect convicted. The W34 scratch evidence remains OLD-pin evidence
  (its own README names `74bb2db5471`), and the fix lands as such.
- "Deterministic" is falsified at this pin: the garbage-set VALUES are
  a noisy distribution (identical binary+env flips `[]` / `[4]` /
  `[2 5 6 7 8]`; review-round 8-run mapping) while the case-level
  disposition reproduces. The set is not a signature to convict a
  mechanism with.
- The defect is unobservable at the 27B anchor: the ENTIRE BFP8 staging
  layer (this fix, the W25/W26/W27 repair) is inactive in the anchor's
  plain keep-quant decode path (`VT_TT_WEIGHT_RESIDENCY` unset), and
  the anchor is 147/147 on pure main AND at the recovery head in both
  knob states — the pin-advance matrix's leg-19 anchor FAIL is stale at
  current main.

## Resolution

CLOSED AS FALSIFIED (2026-12-21). The issue's diagnosis — the
staging-temp recycle hosts a DETERMINISTIC header clobber, and the
persistent per-shape scratch fixes it — is falsified at the current
pin: the fix demonstrably does not fix the case at `9cca6a3e893`, the
case-level red exists on pure main without the chain, the clobber set
is nondeterministic, and the defect is unobservable at the anchor the
chain is gated on. What survives is the bare observation that the solo
unit replay fails on both trees; that observation stays open under the
row issue ISSUE-LOCAL-01M7FY5W1A91XHV1PZDGZEKR7H ("the surviving
mechanism at 9cca is the next diagnosis"), with the reproducible
contract (disposition reproduces; garbage-set values are noise)
recorded in the W35 README. The shipped `VT_TT_BFP8_SCRATCH` knob stays
as landed: default-on, old-pin evidence, inert at the anchor, recorded
unreached lanes in the row spec's Owed.
