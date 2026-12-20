# TT class-A widening — implementer log (worktree /tmp/tt-g1, branch row/BACKEND-TENSTORRENT-classa-g1)

Base: d6a5a409d (origin/main tip, verified). Build: /tmp/tt-g1-build (Release, TT=ON, CUDA=OFF,
CMAKE_PREFIX_PATH=/tmp/ttmetal-freshen-20261218/install/{lib64,share}/cmake, ninja -j 24 on CPUs 32-63). Build green.
Binary: /tmp/tt-g1-build/tests/test_tenstorrent_backend.

## Context discrepancies found at start (recorded for the coordinator)

1. `.agents/evidence/tt-unit-reds-20261220/` (PROCESS.md, TRIAGE.md, dev-full-suite-nosn.log) does NOT exist on my
   base nor anywhere in git history, the shared checkout (tracked or untracked), or /tmp. The coordinator's triage
   working dir `/tmp/tt-triage/` DOES contain TRIAGE.md (complete: mechanism M1, per-case floors, all commit sites);
   I used that. PROCESS.md and the committed red log were unavailable; the red-capture duty is mine per the brief
   ("run each affected focused case at your unmodified base") and I captured fresh reds below.
2. Issues named 01MA9P6ZVJCFFXBD4EKHPPJCA4 (campaign) and 01MA9P6C57NY9R0HJGX83P891S (SiluAndMul) do not exist on
   my base or anywhere else. Only 01M9GJ9HTN0WWRN8X7S07DAGJ2 (kAdd) exists. I created the two missing local issues
   (same content, new generated ULIDs; both records were later retired by the
   reconciliation commit, which ported their resolutions onto the canonical
   campaign and SiluAndMul issues, so their IDs no longer resolve here).
3. kQkvSplit: the brief says "already fixed by the kRelu repair on main — verify green, do not touch". The tree at
   d6a5a409d has NO typecast in QkvSplitKernel's device arm (ops:2461-2463); the kRelu repair a9317b64f
   (ClampSquareRelu + MulScalar widenings) IS an ancestor. Verified by device run below — see the per-site table.

## Anchors verified at d6a5a409d (all re-checked in the live tree, not copied from TRIAGE)

| Site | Anchor (TRIAGE) | Current tree | Status |
|---|---|---|---|
| AddKernel commit | ops:565 | ops:565 | exact |
| EmbeddingKernel commit (block-quant widen 694-696) | ops:735 | ops:735 / 694-696 | exact |
| LayerNormKernel commit | ops:817 | ops:817 | exact |
| SiluAndMulKernel commit | ops:1284 | ops:1284 | exact |
| MoeSiluMulKernel commit | ops:1313 | ops:1313 | exact |
| L2NormKernel commit | gdn:1449 | gdn:1449 | exact |
| RmsNormGatedKernel commit | gdn:1651 | gdn:1651 | exact |
| GdnPostConv q/k/v commits | gdn:94-96 | gdn:94-96 | exact |
| expert-tower P==1 | kq:1889-1890 | kq:1889-1890 (`assembled = std::move(outs[0])` :1890) | exact |
| QkvSplit commits | ops:2461-2463 | ops:2461-2463, NO widening present | verify-by-run |
| ClampSquareRelu reference | ops:610 | ops:610 (reason :607-609) | exact |
| MulScalar reference | ops:2518-2522 | ops:2518-2522 (reason :2515-2517) | exact |
| EnsureDevice2D refusal | res:929-931 | res:929-931 "expects contiguous rank-2" | exact |
| EnsureHostBytes half-write | res:1698-1703 | res:1698-1703 (f32 branch n*4; else n*2) | exact |
| Case-13 test | T:4678 | test:4678-4719 (name "…uploads a row-strided bf16 view…byte-exactly") | exact |

Site → focused case name (test file, d6a5a409d):
1 kAdd @269; 2 kEmbedding @544; 3 kLayerNorm @600; 4 kSiluAndMul @916; 5 kMoeSiluMul @965; 6 kL2Norm @3318;
7 kRmsNormGated @3450 ("serves a [256,6144] committed gate …"); 8 kGdnPostConv @6579; 9 kMatmulBTQuantGrouped @10969;
10 kQkvSplit @1446/@1505/@1576; 11 row-strided @4678. (142 TEST_CASEs total at base.)

## Per-site base RED capture (ritual per command; see run.sh; one focused case per reset, unmodified base d6a5a409d)

| # | Site / case | Assertion | RED value at base | doctest summary | log |
|---|---|---|---|---|---|
| 1a | kAdd same-rank @307 | max_abs_diff<0.1 | 3.46835e+12 | 4\|2p\|2f | red-01-kadd.log |
| 1b | kAdd bias-bcast @339 | max_abs_diff<0.1 | 7.43978e+28 | (same run) | red-01-kadd.log |
| 2 | kEmbedding @597 | max_abs_diff<0.1 | 7.61397e+36 | 3\|2p\|1f | red-02-embedding.log |
| 3a | kLayerNorm affine @679 | max_abs_diff<0.5 | 25479.8 | 4\|2p\|2f | red-03-layernorm.log |
| 3b | kLayerNorm plain @679 | max_abs_diff<0.5 | 1.82226 | (same run) | red-03-layernorm.log |
| 4 | kSiluAndMul @957 | max_abs_diff<0.05 | 0.902845 (= TRIAGE floor 0.90) | 2\|1p\|1f | red-04-siluandmul.log |
| 5 | kMoeSiluMul @1012 | max_abs_diff<0.05 | 0.836215 (= TRIAGE old-pin value) | 2\|1p\|1f | red-05-moesilumul.log |
| 6 | kL2Norm @3358 | d.within | 8 of 16 sub-cases fail | 16\|8p\|8f | red-06-l2norm.log |
| 7a | kRmsNormGated oracle @3437 (16 sub-cases) | d.within | max_abs 1.95921 … 2.61502 | 32\|16p\|16f | red-07b-rmsnormgated.log |
| 7b | kRmsNormGated committed-gate @3564 | d.within | 1 of 3 fail | 3\|2p\|1f | red-07-rmsnormgated.log |
| 8 | kGdnPostConv @6758-6760 | dq/dk/dv.within | 60 failed = 20 out=f32 sub-cases (g/beta pass) | 200\|140p\|60f | red-08-gdnpostconv.log |
| 9 | kMatmulBTQuantGrouped @11217/@11222 | d_ref<=bound | 30 failed = 15 indices (e.g. 275.763 <= 23.3863) | 46153\|46123p\|30f | red-09-grouped.log |
| 11 | row-strided @4678 | (upload assertion) | THREW "expects contiguous rank-2" res:930 | 0\|0p\|0f | red-13-rowstrided.log |

All red values are garbage-magnitude (= M1 stale-heap) or exactly the TRIAGE predicted floors; every site's red matches
the recorded mechanism.

## SCOPE DISCREPANCIES at base (recorded, NOT repaired — see final report)

- kQkvSplit is RED at base, contradicting the brief ("already fixed by the kRelu repair — verify green").
  `kQkvSplit accepts rank-3 [T,H,Dh] outs (OPT shape)` @1569: `1.50599e+09 < 0.05` (12053\|12052p\|1f, red-10-qkvsplit.log).
  The device arm ops:2461-2463 has NO widening at d6a5a409d; the kRelu repair a9317b64f added ONLY the new
  kClampSquareRelu op (its diff touches no ReluKernel/QkvSplit line). The other two kQkvSplit focused cases
  (BIT-EXACT @1446, BF16-envelope @1505) PASS at base. Untouched per the brief; left for a scope decision.
- kRelu (ReluKernel ops:569-582, commit :581) is unwidened at base and RED: @376 `1.5 < 0.1` (2\|1p\|1f,
  red-krelu.log) — exactly TRIAGE case 2's predicted floor. kRelu is in neither my fix list nor the brief's
  dispositioned-failures list. Untouched per the brief; left for a scope decision.

## Fixes applied (all beside the commit call, per-site reason comment, ClampSquareRelu/MulScalar pattern)

| # | File | Widening inserted | Note |
|---|---|---|---|
| 1 | ops AddKernel | `if (out.dtype == kF32) dev_c = typecast(FLOAT32)` before CommitDevice2D :565 | |
| 2 | ops EmbeddingKernel | `if (!in_place && out.dtype == kF32) dev_out = typecast(...)` before :735 commit | in-place decode path untouched (caller-managed shadow) |
| 3 | ops LayerNormKernel | typecast before :817 commit | |
| 4 | ops SiluAndMulKernel | typecast before :1284 commit | |
| 5 | ops MoeSiluMulKernel | typecast before :1313 commit | |
| 6 | gdn L2NormKernel | typecast before :1449 commit | |
| 7 | gdn RmsNormGatedKernel | typecast BEFORE :1651 commit but AFTER the [NORM-PRECOMMIT] probe block | probe keeps dumping the un-widened shadow |
| 8 | gdn GdnPostConvKernel | per-slot `q_out/k_out/v_out` f32 typecasts before the :94-96 commits | g/beta untouched (already f32) |
| 9 | kq expert-tower | `if (P == 1 && out.dtype == kF32) assembled = typecast(...)` before the whole-output commit | P>1 arm already lands out.dtype |
| 10 | QkvSplit ops:2461-2463 | NOT TOUCHED (brief: verify only) — RED at base AND at head, see discrepancies | |
| 11 | test case 13 | rewritten @4659-4717: "EnsureDevice2D refuses a row-strided bf16 view (the qkvz z slice)", asserts the throw + the "expects contiguous rank-2" phrase; setup bytes kept | no other assertion touched |

## Greens (same focused cases, post-fix build)

| Case | RED → GREEN | doctest | log |
|---|---|---|---|
| kAdd | 3.46835e+12/7.43978e+28 → pass | 4\|4p\|0f | green-01-kadd.log |
| kEmbedding | 7.61397e+36 → pass | 3\|3p\|0f | green-02-embedding.log |
| kLayerNorm | 25479.8/1.82226 → pass | 4\|4p\|0f | green-03-layernorm.log |
| kSiluAndMul | 0.902845 → pass | 2\|2p\|0f | green-04-siluandmul.log |
| kMoeSiluMul | 0.836215 → pass | 2\|2p\|0f | green-05-moesilumul.log |
| kL2Norm | 8/16 fail → pass | 16\|16p\|0f | green-06-l2norm.log |
| kRmsNormGated (both cases) | 16f+1f → pass | 35\|35p\|0f | green-07-rmsnormgated.log |
| kGdnPostConv | 60f → pass | 200\|200p\|0f | green-08-gdnpostconv.log |
| kMatmulBTQuantGrouped | 30f → pass | 46153\|46153p\|0f | green-09-grouped.log |
| case 13 row-strided | THREW (0 asserted) → refusal asserted | 2\|2p\|0f | green-13-rowstrided.log |
| kQkvSplit (untouched) | RED at base 1.50599e+09 → RED at head 2.95935e+09 | 12053\|12052p\|1f both | red-10-qkvsplit.log / head-qkvsplit.log |

## Commits (branch row/BACKEND-TENSTORRENT-classa-g1, unpushed, tip b823679e2)

| SHA | Subject | Content |
|---|---|---|
| bb14819e6 | fix(BACKEND-TENSTORRENT): widen the class-A commits to f32 destinations | 9 widening sites (3 files) + 3 new issue files |
| a74c86a57 | test(BACKEND-TENSTORRENT): pin the EnsureDevice2D row-strided refusal | case-13 rewrite |
| 4a5242069 | test(BACKEND-TENSTORRENT-QWEN4-EXP): read the add-primed probe at f32 | OUT-OF-SCOPE w3 probe repair (NEEDS_DECISION) |
| b823679e2 | issues(BACKEND-TENSTORRENT): close the class-A widening set with dated resolutions | 2 closures + kAdd partial note |

check-commit-style --range d6a5a409d..HEAD: OK. check-agent-record: OK. check-pr-size --base d6a5a409d: OK
(every explicit path class within budget). agent-preflight --staged before each commit: every gate ok except
check-windows-portability.py — the briefed KNOWN-FAILING host quirk ("injected fake-tool contract failed …
dotnet--NoProfile does not exist", build-windows-release.ps1:39); both scripts are byte-identical to base
(git diff d6a5a409d -- scripts/build-windows-release.ps1 scripts/check-windows-portability.py is empty), not
repaired per the brief. 6 gates SKIP for missing environment arguments (arm/cpu isa, ctest accounting, cuda
fat-gencode, triton AOT, pr-size) — pr-size was run manually with the briefed arguments.

## Issue state at handoff

- The duplicate campaign record (retired by the reconciliation commit; resolution ported to the canonical campaign issue): CLOSED 2026-12-20.
- The duplicate SiluAndMul record (retired likewise): CLOSED 2026-12-20.
- ISSUE-LOCAL-01M9GJ9HTN0WWRN8X7S07DAGJ2 (kAdd): OPEN with a dated PARTIAL resolution — kAdd half fixed and green;
  the kQkvSplit half still reproduces (no widening at ops:2461-2463; 1.50599e+09 at base, 2.95935e+09 at head).
  NOT closed because half its scope still fails; the brief said to close three issues — closing this one would
  have recorded false history.
- ISSUE-LOCAL-01MA9TJT2Q3Z6EYB1GD7V73R9X (kQkvSplit device arm): OPEN, filed with red evidence from this lane.

## Gates (first-run record; superseded by the FINAL numbers section above for the full suite)

### FULL test_tenstorrent_backend (pre-fix rebuild, head tree minus one gdn comment line)

`[doctest] test cases: 141 | 135 passed | 6 failed | 0 skipped` / `assertions: 821640 | 821561 passed | 79 failed`
(full-backend.log, rc=1). The 6 failing cases and every failing assertion line:

| Case (test line) | Failing at | Disposition |
|---|---|---|
| kRelu matches a host F32 reference (:376) | 1 | OUT OF SCOPE, red at base too (see discrepancies) |
| kQkvSplit device path…BF16 envelope (:1569) | 1 | OUT OF SCOPE, red at base too (the brief expected this green; the tree has no widening at ops:2461-2463) |
| kGdnDecode step microbench, opt-in (:6042, ScatterRowsExact refusal thrown) | 1 | dispositioned NOT mine |
| kMatmulBT bf16 BFP8 M=9 repeated warm calls (:15830) | 63 | dispositioned NOT mine |
| kMatmulBT M=9 bfp8 with unsynced staging temporary (:16123) | 7 | dispositioned NOT mine |
| TT-PA-SMALL-WINDOW W1 RAC-seeded sweep, program cache disabled (:16148) | 7 | dispositioned NOT mine |

`batched decode RAC capture-safe` (the flaky one) PASSED this run — no flake to chase. Nothing fails at head that
passed at base: no regression. All ten class-A cases are green; case 13 is green-by-refusal.

### test_qwen4_exp_tt w1/w2/w3 (blast-radius canary)

- w1: `test cases: 3 | 3 passed` / `assertions: 55 | 55 passed | 0 failed` (rc=0) — gate-test_qwen4_exp_tt_w1.log
- w2: `test cases: 4 | 4 passed` / `assertions: 188 | 188 passed | 0 failed` (rc=0) — gate-test_qwen4_exp_tt_w2.log
- w3 REGRESSION found, measured both sides, repaired (see below):
  - at BASE d6a5a409d: `assertions: 48 | 48 passed | 0 failed` (gate-base-w3.log, base build /tmp/tt-g1-base-build)
  - at HEAD pre-repair: `assertions: 48 | 46 passed | 2 failed` (gate-test_qwen4_exp_tt_w3.log first run)
  - at HEAD post-repair: `assertions: 48 | 48 passed | 0 failed` (rc=0)

The w3 regression: `kQwen4ExpPleGate` primes its device arm with an identity `vt::Add` on the f32 score slot and the
probe `RequireDeviceShadow(..., DType::kBF16)` (test_qwen4_exp_tt_w3.cpp:261) read the shadow at the OLD bf16 staging
width — an assertion OF the defect class this campaign fixes. With the mandated kAdd widening the f32 slot commits an
f32 shadow, so the bf16-width read misparsed. The repair reads that ONE call site at the slot's post-commit contract
(kF32); the kRelu-primed probes (:140, :371) and w2's probes are untouched and stay bf16 (kRelu is unwidened).
This repair is OUTSIDE the brief's enumerated scope (scope = case 13 only, test_tenstorrent_backend.cpp); it is its own
commit so the coordinator can revert it independently. NEEDS_DECISION flag raised in the final report.

### test_nemochonk

`test cases: 16 | 16 passed | 0 failed | 0 skipped` / `assertions: 223 | 223 passed | 0 failed` (rc=0) —
gate-test_nemochonk.log.

### FINAL numbers (every gate binary rebuilt from the exact committed-content tree)

| Gate | Summary line | rc |
|---|---|---|
| test_tenstorrent_backend (full) | `test cases: 141 \| 136 passed \| 5 failed \| 0 skipped` + `assertions: 821640 \| 821569 passed \| 71 failed` | 1 (the 5 expected failures below) |
| test_qwen4_exp_tt_w1 | `test cases: 3 \| 3 passed` / `assertions: 55 \| 55 passed \| 0 failed` | 0 |
| test_qwen4_exp_tt_w2 | `test cases: 4 \| 4 passed` / `assertions: 188 \| 188 passed \| 0 failed` | 0 |
| test_qwen4_exp_tt_w3 | `test cases: 3 \| 3 passed` / `assertions: 48 \| 48 passed \| 0 failed` | 0 |
| test_nemochonk | `test cases: 16 \| 16 passed` / `assertions: 223 \| 223 passed \| 0 failed` | 0 |

The final full run's 5 failing cases (assertion lines): kRelu :376 (1, out-of-scope base red), kQkvSplit :1569
(1, out-of-scope base red), kGdnDecode microbench scatter refusal :6042 (1, dispositioned), kMatmulBT M=9 warm
:15830 (63, dispositioned), kMatmulBT unsynced staging :16123 (6, dispositioned). TT-PA-SMALL-WINDOW (:16148)
PASSED this run (it failed the first run — same dispositioned family, run-to-run variation, not chased). The
`batched decode RAC capture-safe` flaky case passed both runs. Nothing fails at head that passed at base.

The first (superseded) full run: `141 \| 135 passed \| 6 failed`, 79 failed assertions — same set plus
TT-PA-SMALL-WINDOW; full-backend.log kept for the record.
