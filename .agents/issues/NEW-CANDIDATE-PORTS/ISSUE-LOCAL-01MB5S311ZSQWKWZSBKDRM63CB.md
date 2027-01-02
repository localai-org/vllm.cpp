ID: ISSUE-LOCAL-01MB5S311ZSQWKWZSBKDRM63CB
Title: W9: the device FP8 compute arm — the TT arm consumes FP8 bytes end to end
Row: NEW-CANDIDATE-PORTS
State: OPEN
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-31
Updated: 2027-01-02
Closed: -

## Problem

The W8 spec ## Owed names the device FP8 compute arm: the TT ops receive DEQUANTIZED values today and the FP8 byte path is exercised only at the row-format level. The W9 stage-0 spike (ISSUE-LOCAL-01MB524PN9BCWQASD2FTVS0G8G, GO) measured the substrate: DataType::FP8_E4M3 exists (ROW_MAJOR Blackhole-only), device encode TRUNCATES toward zero vs the codec RNE (1262/4096) so parity requires HOST-side quant, matmul has no FP8 arm and bfp8_b cannot express per-128 UE8M0 placement, and transformer::sparse_sdpa/sparse_sdpa_msa EXIST at the pin carrying the fork's own per-token FP8 + per-128 pow2-scale scheme under a 656 B row geometry vs the fork 528 B — with sdpa P150 executability owed to this wave's first device run. The wave specs the byte path end to end (row-geometry mapping, host quant placement, the decode-side FP8-direct consumer and the fork-parity FP8 anchor riding the same Owed family) and gates it on the card.

## Resolution

-
- 2027-01-01 (stage 2, CPU half): the byte path LANDS on both arms — the
  cache-write floor lifts to the pin window floor 2^-23 at BOTH arms' write
  sites (the fork's own 2^-23 knob configuration; `test_nemochonk_forward`
  stays 60,772|60,772 so the lift moved no recorded CPU output), block max
  |x| > 57344 refuses by name (the owed clamp-or-refuse decision: refusal),
  the TT cache write composes the stage-1-proved 1040 B packed SCALED_FP8
  row, and the consumer runs `kDsaSparseSdpa` (the probe-executed
  `transformer::sparse_sdpa`) instead of the staging dequant. Red-first
  captured (dequant fallback via census deltas, missing geometry refusal,
  missing byte path); the three-mutation set is red with sha-verified
  restores; bands measured per the W4 policy (worst 5.99e-4, band 1e-3);
  `test_nemochonk_tt` 9 cases / 118 assertions, CPU tiers exact, records
  green. Evidence
  `.agents/evidence/nemochonk-tt-w9-stage2-20270101/`. The issue STAYS
  OPEN: the device windows are QUEUED (the card leg gates the TT-vs-CPU
  token gate at these bands and owns the select_plan observation), stage 3
  (the decode FP8-direct consumer) and stage 4 (the real-weights anchor)
  remain.
- 2027-01-01/02 (stage 2, device window, PARTIAL): the byte path RAN on the
  card — the recorded-crash shape (bf16 q / S=12 / topk 8) EXECUTES through
  the real kernel on a cold ritualed start (the focused W9 rig run 3 cases |
  34 assertions green, `run1-rig-w9.log`; the stage-2 `select_plan` crash
  did not recur, so stage 3 carries no shape-workaround requirement from
  this window); the FP8 bands measured digit-for-digit the host table (case
  5 5.9855e-4/3.50989e-4, band 1e-3 stands); FULL `test_nemochonk_tt` green
  9|118 on the card; the card mutation (composed-row V scales doubled) went
  band-RED through the real kernel at the stage-2 MUT1 numbers
  digit-for-digit, tokens exact, restore sha-verified — the byte path is
  live through the real kernel. HUNG: FULL `test_tenstorrent_backend`
  stalled at 44/146 cases, output-silent 5h47m, operator-killed at 6h10m
  (the sweep's exit-0 line is the TERM shape, not a pass); its stall is in
  `kMatmulBTQuant` cases, a family stage 2 does not touch. NOT RUN (killed
  with the sweep): canaries w1/w2/w3, the TT-build CPU tier, the sanitized
  run (build stands), and the post-restore card re-proof (the restored
  bytes' green is leg 1's intact log plus the 19:05 FULL summary). Owed to
  the next device window: the backend green-or-dispositioned, the canaries,
  the CPU tier, the sanitized run. A wrap-up disposition named the
  select_plan shape as hanging the kernel; the window's forensics
  contradict that (the hung rig process waited on `CHIP_IN_USE_0_PCIe`
  before any kernel; the shape served green twice under the ritual) —
  NEEDS_DECISION to the operator, both readings recorded. Evidence
  `.agents/evidence/nemochonk-tt-w9-stage2-device-20270101/`. The issue
  STAYS OPEN: stage 3 (the decode FP8-direct consumer) and stage 4 (the
  real-weights anchor) remain.
- 2027-01-02 (stage 3, CPU-first): the decode arm of the byte path LANDS —
  the TT FP8 branch splits its consumer the way the fork's forward does
  (sparse_mqa.py:14-16): the step's decode queries (the tokens after the
  step's `num_computed` mark, derived at the TT dispatch from
  `attn_meta.num_computed_tokens_cpu`; absent metadata = 0 =
  bit-identical) are served by `kDsaSparseSdpaDecode` — a new op id whose
  CPU reference and TT kernel are the stage-2 ones — at the fork's decode
  shape (S decode queries against T staged rows, S <= T at the wrapper),
  while the prefill queries keep the stage-2 batched consumer; both calls
  read THE SAME composed row buffer (the decode read inherits the written
  bytes, no requant). The CPU arm is untouched (one consumer serves every
  query — the parity definition). Red-first captured on the pre-change
  tree: parity green, the decode consumer's census delta `0 >= 4` FAIL;
  the mutation set is red (scale corrupt → band 1.86e-2/1.97e-2; decode
  call-site skip → census-only) with sha-verified restores. Bands measured
  loose-first then tightened (worst 0 — bit-identical at the bf16 fixture;
  band 1e-3, case 5's class). Gates: focused host-rig sweep 8|96 (grew by
  case 6), CPU tiers exact 330|330, 60,772|60,772, 1299|1299,
  test_ops_dsa_indexer 2474|2474; the touched TT TUs compile in the tree
  TT configure. Records gates green after repairing ONE anchor this
  change's op_provider.cpp edit shifted (backend-matrix DFLASH2-STAGE-A
  `:761` → `:763` — the record edit rides this change). NEW on-card shapes
  enumerated for the queued window owner: the decode consumer's (S=1, T=13)
  and (S=1, T=14). Unreached: the ENGINE-side cache-driven decode step
  (refused by name at the registry; the spec ## Owed names it). Evidence
  `.agents/evidence/nemochonk-tt-w9-stage3-20270102/`. The issue STAYS
  OPEN: stage 4 (the real-weights anchor) and the device windows remain.
- 2027-01-02 (stage 4, CPU-first): the OUR-ARMS half of the real-weights
  anchor LANDS GREEN on real bytes — the W8 arms' fp8_ds_mla cache-row
  quant/dequant numerics (`fp8_kv.h`) held BYTE-FOR-BYTE against the fork's
  own reference (`write_fp8_rows` plus the Triton-interpreter gather
  dequant, fork pin `16916ca8`) on the identical captured fixture bytes:
  zero divergence across 128 real tokens × all 8 DSA sublayers (0 row
  bytes, 0 bf16 dequant slots), the 32-token anchor fixture byte-identical
  too, and every observed scale slot a power of two (512/512, range
  [2^-10, 2^-1]) inside the pin window. The 2^-23 floor lift is measured
  INERT on this checkpoint's real bytes — it stays a LIVE pin-window
  obligation (the pin kernel validates nothing and would flush a
  below-floor scale to a silent zero); nothing real approaches the floor
  today. Red-first discharged by two sha-verified mutations (MUT1 rows
  RED 32/39 first at payload byte 0, MUT2 dequant-only RED). The anchor
  suite is `test_fp8_kv_fork_anchor`, its own binary, green at the grown
  count over all 32 fixture token-rows. The DEVICE half of the stage-4 leg
  (the TT kernel's numerics on the card against the same fixture bytes)
  stays QUEUED with the device window and is named in the spec `## Owed`.
  Evidence `.agents/evidence/nemochonk-tt-w9-stage4-20270102/`. The issue
  STAYS OPEN: the stage-4 device half, the stage-2-backend
  green-or-dispositioned rerun, the canaries, the CPU tier, and the
  sanitized run remain Owed.
