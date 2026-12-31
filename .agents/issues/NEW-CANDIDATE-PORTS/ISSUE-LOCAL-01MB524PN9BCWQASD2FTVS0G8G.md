ID: ISSUE-LOCAL-01MB524PN9BCWQASD2FTVS0G8G
Title: W9 stage 0 spike: does the 9cca6a3e pin expose an E4M3 compute surface on the P150?
Row: NEW-CANDIDATE-PORTS
State: OPEN
Kind: spike
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-31
Updated: 2026-12-31
Closed: -

## Problem

The W8 spec ## Owed names the device FP8 compute arm unproven at the substrate pin: the TT ops receive DEQUANTIZED values today and the FP8 byte path is exercised only at the row-format level (nemochonk-nano-tt-w8-fp8-arms.md ## Owed, first bullet). Landing an E4M3 compute surface at tt-metal 9cca6a3e reopens the distributional-gate question (AGENTS.md ## Gates) and must clear the rapidtt FP32-mandate bar (engine.md:168,245) — but before any of that can be specced, the substrate question needs an answer: does the pinned tt-metal expose ANY E4M3-capable compute surface on the P150 (ttnn dtype support for E4M3/FP8 in matmul and elementwise ops, or an SFU path), and does a minimal probe produce byte-comparable results against the in-tree E4M3 codec? A GO answer anchors the W9 wave spec; a NO-GO answer records the substrate refusal and keeps the dequantized composition as the standing design, moving the owed debt to a pin-advance precondition.

## Resolution

- 2026-12-31 (this branch): **GO** — measured, probes 1-3 all ran. Surface
  exists: `FP8_E4M3` storage + device `typecast` in/out + `sparse_sdpa` /
  `sparse_sdpa_msa` `FP8_E4M3`/`SCALED_FP8` (DeepSeek DSA, Blackhole
  single-chip); generic `matmul` has no FP8 arm. Only `typecast` and the
  `bfp8_b` `matmul` executed; the sdpa ops' executability is unmeasured (no
  sdpa/sparse op in any shipped log) — the W9 wave's first device run.
  Device E4M3 decode is byte-exact vs the in-tree codec across the 240 non-NaN
  normal-domain codes (max_abs 0; the two NaN codes are
  normal-domain and mismatch — the ±511.75 anomaly disclosed below); device
  ENCODE truncates toward zero (1262/4096 bytes differ vs RNE) and overflows
  to the NaN code 0x7F; NaN codes decode as ±511.75; bfp8_b per-16 exponents
  (7.08e-06 roundtrip) cannot carry the fork's per-128 UE8M0 placement
  (2.34e-05 same row). bfp8_b matmul vs CPU double over the same decoded
  operands: max_abs 0. Evidence:
  `.agents/evidence/nemochonk-tt-w9-spike-20261231/NOTES.md` +
  `enumeration.md`; spec `nemochonk-nano-tt-w9-device-fp8-spike.md` ## Evidence
  filled. Distributional gate not opened. State stays OPEN for the operator
  to close on review.
