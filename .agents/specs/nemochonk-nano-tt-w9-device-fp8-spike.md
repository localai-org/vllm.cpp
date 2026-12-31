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

(filled by the spike run)
