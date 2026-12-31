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

-
