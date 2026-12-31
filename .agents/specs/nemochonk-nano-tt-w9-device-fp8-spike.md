# W9 stage 0 — the E4M3-at-the-pin spike (tt-metal 9cca6a3e, P150)

## Scope

Answer ONE substrate question with a measured probe, NO product code: does
the pinned tt-metal (`/tmp/ttmetal-freshen-20261218`, pin `9cca6a3e893`) expose
an E4M3-capable compute surface on the P150 that a W9 device-FP8 wave could
build on?

This is a spike. The output is a dated GO/NO-GO report; either result closes
its half of the question. NO-GO does not fail anything: it records the
substrate refusal, keeps the W8 dequantized composition as the standing
design, and moves the device-FP8 Owed item behind a pin-advance precondition.
GO does not land anything: it anchors the W9 wave spec (`nemochonk-nano-tt-w9-*.md`),
which is authored AFTER this report, spec-before-code.

## Substrate anchors

- Pin: tt-metal `9cca6a3e893`, install
  `/tmp/ttmetal-freshen-20261218/install` (`TT_METAL_RUNTIME_ROOT=.../libexec/tt-metalium`).
  Read `ttnn/types.hpp` / the DataType enum and the tensor-creation paths in
  the pin's source (`/tmp/ttmetal-freshen-20261218/src`, if present) BEFORE
  writing the probe: enumerate what FP8-ish formats exist (E4M3 native?
  BFLOAT8_BLOCKED `bfp8_b` tiles? SFU instructions?).
- The in-tree E4M3 codec is the numeric reference: `test_ops_dsa_indexer`
  carries the codec cases landed by W8 (`kDsaIndexerLogits` + the row writer;
  commit `c3bdec955`'s op brick). The probe compares against THESE bytes, not
  against a reimplemented codec.
- The fork reference for what the surface would eventually serve:
  `paged_mqa_logits.cpp` (the FP8 score) and `sparse_mqa_fp8_cache.py`
  (the 528-byte `[K|V]` row, per-128 scales) — read-only anchors; the spike
  does not implement them.
- Device: P150, ritual per the W7 spec stage-2 block (`nemochonk-nano-tt-w7-dsa.md`
  ## Gates stage-2 list: flock + luwen reset + shm cleanup + cache wipe +
  `TT_METAL_RUNTIME_ROOT` + `taskset -c 32-63`). The card is free as of
  2026-12-31; coordinate via `$HOME/gpu.lock` only.

## Method (the three probes)

1. **Enumeration** (no device): what the pin's DataType/ops expose for FP8.
   Record the exact enum values, tensor-layout support, and which core ops
   (`matmul`, `mul`, `add`, `typecast`) accept them. This half alone can
   produce a NO-GO.
2. **Elementwise probe**: build a small tensor (≥32x32, tile-shaped) carrying
   the in-tree codec's E4M3 bytes (reuse a fixture pattern from
   `test_ops_dsa_indexer`), run one elementwise op on the device, read back,
   compare byte-decoded values vs the CPU codec result. Record max_abs and
   the rounding-mode match (the codec uses `nearbyint`; W8's mutation history
   pins this).
3. **Matmul probe**: one small `matmul` in the best FP8-ish format the
   enumeration found (bfp8_b tiles if E4M3 native does not exist), vs the CPU
   double reference over the same decoded operands. Record max_abs, the
   accumulate dtype the op reports, and the scale granularity the format
   imposes (per-tile/per-block vs the per-token-group-of-128 scales the
   fork's FP8 cache rows use — `sparse_mqa_fp8_cache.py:15-18`). The
   granularity mismatch, if any, is the spec-critical finding.

Keep every probe under the existing test harnesses (a scratch test file or a
`tests/` scratch binary in the worktree is fine — this is spike code; mark it
as scratch in the report and do NOT wire it into the registered suites).

## Gates

- The report is the gate: `.agents/evidence/nemochonk-tt-w9-spike-<date>/`
  carries the probe sources, raw run logs, the enumeration table, and a
  NOTES.md with the GO/NO-GO verdict + the numbers above.
- Records gates: `scripts/agent-issue-index.py --refresh`,
  `scripts/check-agent-record.py`; commit gates: `scripts/check-commit-style.py
  --range origin/main..HEAD`, `scripts/check-commit-trailers.py --range
  origin/main..HEAD`, `scripts/check-pr-size.py --base origin/main --head HEAD`.
- The known pwsh `check-windows-portability` fake-tool quirk is the recorded
  preflight failure on this host; not this spike's finding.
- The distributional-gate question is NOT opened by this spike: probes
  compare against byte/numeric references, not against a sampling oracle.

## Risks / decisions

- The pin may have NO E4M3/FP8 surface at all (`9cca6a3e` predates the
  newer tt-metal FP8 work). That is a valid NO-GO and the most likely one;
  the enumeration probe must cite the exact header lines that prove absence.
- `bfp8_b` tile blocking may make per-token-group-of-128 scale placement
  impossible without host repacking. Measure it, do not design around it —
  the design is the W9 spec's job.
- Device instability follows the standing ritual; a reset-cycled probe that
  still aborts is recorded as an environment finding, not a substrate answer.

## Stop conditions

- The enumeration finds a surface AND both probes run clean → GO report.
- The enumeration proves absence → NO-GO report, probes 2-3 omitted with the
  citation.
- The card is held by another lane > 30 min of lock contention → BLOCKED
  report (the card is free at spec time; do not fight the lock).

## Git integration

One PR for spec and implementation (recorded row answer for
`NEW-CANDIDATE-PORTS`, developer-preferences.md:53). Branch
`row/NEW-CANDIDATE-PORTS-nemochonk-tt-w9-device-fp8-spike`, base
`origin/main` `41e38ae53`, worktree `/home/lu_zero/Sources/vllm.cpp-w9`.

## Owed

Nothing here — the spike claims nothing beyond its report. The W9 wave spec
(the device FP8 compute arm per `nemochonk-nano-tt-w8-fp8-arms.md` ## Owed
first bullet, the decode-side FP8-direct consumer per its second bullet) is
authored against this spike's evidence and carries its own issue.

## Evidence

2026-12-31, this branch, worktree `/home/lu_zero/Sources/vllm.cpp-w9` —
**GO**. `.agents/evidence/nemochonk-tt-w9-spike-20261231/` carries the full
report: `NOTES.md` (verdict + numbers), `enumeration.md` (the surface table
with file:line citations at pin `9cca6a3e893`), the probe sources (scratch,
inside this evidence directory, built by an explicit standalone-CMake
invocation, registered nowhere), and the raw run logs.
Summary of the measured answer: the pin exposes `FP8_E4M3` storage
(ROW_MAJOR-only, `tensor_spec.cpp:172` @ pin) with a device `typecast` arm in
both directions, and the DeepSeek DSA attention op
`transformer::sparse_sdpa` / `sparse_sdpa_msa` ("Blackhole single-chip")
accepts `FP8_E4M3` and `SCALED_FP8` rows — per-token packed FP8 with
per-128-group power-of-two FP32 scales, the fork's own scheme
(`sparse_sdpa.hpp:57-61`); generic `matmul` has NO FP8 arm (bfp8_b only).
Executed on the P150: `typecast` (both directions) and the `bfp8_b`
`matmul` only. The sdpa ops' executability is unmeasured — no sdpa/sparse
op appears in any shipped run log; it is the W9 wave's first device run
(## Owed).
Measured: device E4M3 decode is byte-exact against the in-tree codec across
the 240 non-NaN normal-domain codes (max_abs 0; the two NaN codes are
normal-domain and mismatch, disclosed next); device E4M3 ENCODE truncates
toward zero where
the codec is RNE (1262/4096 bytes differ on the probe fixture) and overflows
to the NaN code 0x7F; NaN codes 0x7F/0xFF decode as ±511.75 finite;
bfp8_b's per-16 data-derived exponents (roundtrip max_abs 7.08e-06 on the
contrast row) cannot carry the fork's per-128 UE8M0 scale placement (max_abs
2.34e-05 on the same row) — the granularity mismatch the spec named, with
numbers. bfp8_b matmul [128³] vs a CPU double reference over the same decoded
operands: max_abs 0 (fp32 accumulate, dyadic fixture). Implication recorded
for the W9 wave: parity requires quant host-side (or a re-baselined device
quant gate); the SCALED_FP8 row scheme is the natural surface, under a
geometry adaptation. The distributional-gate question was not opened. IMP-MUTATE:
the probe's decode comparison was corrupted in a scratch build and flagged
(`byte=0x38 want=2 got=1`, 16×, with decode max_abs moving 0 → 1), then
aborted at its encode readback (`exit=134`) before printing a failures
total; the corrupted and final binaries differ by the post-mutation
readback fix (`probe_elementwise_clean` `fa1c29c1…` vs `515320b7…`), and
the restore was not sha-recorded (NOTES §IMP-MUTATE).
