# TT backend unit reds: the tracked disposition (2026-12-20)

Row `BACKEND-TENSTORRENT`. This file is the tracked disposition of the failing
cases in `tests/vt/test_tenstorrent_backend` on the shared P150 at the
`9cca6a3e893` pin (tt-metal install `/tmp/ttmetal-freshen-20261218/`,
firmware 19.15.0, luwen reset ritual). `TRIAGE.md` beside it is the complete
2026-12-20 triage, committed verbatim; its `/tmp` log paths are provenance,
not live links. The four logs beside it are the committed evidence.

## Why this record exists

The failing set was first recorded by the tt-metal pin-advance matrix
(`.agents/evidence/tt-metal-pin-advance-20261218/PROCESS.md`, legs 7-8: 137
cases, 15 failed on the new pin, the same 15 on the old pin; until PR #3640
merges that record and its `01-full-test_tenstorrent_backend-new.log` live on
branch `row/BACKEND-TENSTORRENT-ttmetal-pin-9cca`, and the citations in this
file resolve there, not in this branch's tree). The triage and
its tracked record were owed since: the fresh review of the kRelu f32-shadow
repair (`630b41181` + `c5bad05db`, branch
`row/BACKEND-TENSTORRENT-krelu-f32-dest`) blocked the branch until this
disposition existed and agreed with measurement. The coordinator's earlier
provisional claim ("~126-134 passed, 3 known red") was wrong and is
superseded by everything below; nothing in the claim survives.

## Measured state at `c5bad05db` (2026-12-20)
`dev-full-suite-nosn.log`: **141 cases, 125 passed, 16 failed, 0 skipped;
821,440/821,638 assertions passed, 198 failed; Status FAILURE.** Run under the
lock+ritual,
`TT_METAL_RUNTIME_ROOT` set, non-sanitized build.

Base A/B (`dev-base-subset.log`, `dev-head-subset.log`; base binary
byte-identical to the implementer's recorded `d90061c1`): the persistent reds
fail identically at base `a47d5dd1b`. **The kRelu branch adds no failure and
fixes two.**

## The 16, dispositioned

Delta vs the 2026-12-18 record: **kRelu and kQkvSplit are fixed** by the
branch (red in both pin-advance legs, green at head) — 15 - 2 = 13 persistent
reds; plus **3 intermittents** that passed on 2026-12-18 and fail now,
pre-existing cases, code-identical in `a47d5dd1b..c5bad05db` — 13 + 3 = 16.

| Group | Cases | Class | Owed by |
|---|---|---|---|
| G1 class A, fixed | kRelu; kQkvSplit | bf16 device result committed into an f32 slot | CLOSED `ISSUE-LOCAL-01MA3VX6HBM5DV0ZATE5S6EAD0` (kRelu); kQkvSplit half recorded there |
| G1 class A, remaining | kAdd (2 sub-cases); kEmbedding; kLayerNorm (2 sub-cases); kSiluAndMul; kMoeSiluMul; kL2Norm; kRmsNormGated (2 cases); kGdnPostConv; kMatmulBTQuantGrouped (P==1) | same mechanism, 8 commit sites left: `ops:565, 735, 817, 1284, 1313; gdn:1449, 1651, 94-96; kq:1889-1890` | OPEN `ISSUE-LOCAL-01M9GJ9HTN0WWRN8X7S07DAGJ2` (kAdd), `ISSUE-LOCAL-01MA9P6C57NY9R0HJGX83P891S` (SiluAndMul), `ISSUE-LOCAL-01MA9P6ZVJCFFXBD4EKHPPJCA4` (campaign: the other 8 + the case-13 rewrite) |
| G4 test defect | EnsureDevice2D row-strided upload | the case asserts an upload arm no implementation ever had; the op refuses by design (`residency.cpp:929-931`, documented `README.md:401` of the dflash2 stage-c evidence) | the campaign issue above (test-side rewrite) |
| scatter refusal regression | kGdnStateGather/Scatter | guard `b7ff37948` refuses gapped ids; guard is partial (`residency.cpp:1069`, `:4021`) and production scatters unsorted ids (`qwen3_5.cpp`, `kimi_linear_device.cpp`, `nemotron_h_device.cpp`) | OPEN `ISSUE-LOCAL-01MA9P6NBXB73QZQHX63WC7NBF` |
| program-cache defect | kMatmulBT M=9 warm calls | clean with the cache disabled; cached program replays stale run-args | OPEN `ISSUE-LOCAL-01MA9P6Z3PY9RBX00852G74WRM` |
| intermittents | TT-PA-SMALL-WINDOW RAC-seeded sweep; kMatmulBT M=9 unsynced staging; batched decode RAC capture-safe (`k_ok==total`) | passed 2026-12-18, fail 2026-12-20; RAC capture-safe also fails the base A/B and passes the head focused run, so it is flaky, not a branch regression; the SMALL-WINDOW sweep is the family of `ISSUE-LOCAL-01M7JYJ1WDJJ3M7E23VQCYS6KC` | triaged with the cache-disabled PA issue; the warm-call issue owns the cache mechanism |

## Sanitized lane blocker

The full suite aborts under `address,undefined` (`dev-full-suite.log`): ASan
heap-buffer-overflow, READ of size 2 one byte past an 8192-byte buffer —
`LoadElemF32` (`tenstorrent_residency.cpp:312`) <-
`NhdToTtnnLayoutPrefix` (`tenstorrent_paged.cpp:121`) <- `WarmPagedKvShadow`
(`tenstorrent_paged.cpp:2269`), reached from the RAC capture-safe case
(`test_tenstorrent_backend.cpp:2692`, alloc `:2662`). Pre-existing: both
files byte-unchanged in `a47d5dd1b..c5bad05db`. OPEN
`ISSUE-LOCAL-01MA9P6MM2DKR4YKQ67S9NXJ2T`. Until it closes, the sanitized full
suite cannot run end-to-end and the non-sanitized run stands as the gate
record; a sanitized change to those files must not cite this lane as green.

## Addendum

- 2026-12-20: the kRelu repair (`630b41181` widen, `c5bad05db` narrow
  MulScalar and re-probe the Qwen4-EXP wave fixtures) passed fresh review
  with mutations red->green (removing the MulScalar narrowing: w1
  `MaxAbsDiff 0.375`; forcing the w2 probe to assumed bf16: 5 assertion
  failures). The reviewer verified the base binary byte-identical
  (`d90061c1`) and the 13 persistent reds base-identical. The missing
  records this file closes were the review's blocker and should-fix items.
- 2026-12-20: the class-A campaign fixed the eight remaining G1 sites, the
  kAdd pair, and rewrote the case-13 refusal test (row
  `row/BACKEND-TENSTORRENT-classa-g1`, rebased onto the kRelu merge). Post-
  rebase FULL gate: 141 cases, 136 passed, 5 failed -- kRelu and kQkvSplit are
  GREEN (inherited from the kRelu widening; see the kQkvSplit note below), and
  the 5 are exactly this record's dispositioned/intermittent set: scatter
  refusal, kMatmulBT warm, unsynced staging, RAC capture-safe, SMALL-WINDOW
  sweep. Wave canaries w1/w2/w3 and nemochonk green on the same tree. The
  campaign's dated resolutions live in the canonical issues
  (01MA9P6ZVJCFFXBD4EKHPPJCA4, 01MA9P6C57NY9R0HJGX83P891S, 01M9GJ9HTN0WWRN8X7S07DAGJ2);
  the lane's parallel-filed duplicates were retired and one remainder issue
  was closed as falsified after the rebase. The lane's per-site red/green
  captures, the post-rebase gate logs and the implementer's journal are
  committed beside this file under `lane/`, byte-identical to the runs; the
  resolutions' `/tmp/tt-g1-logs/...` citations are their production paths.
  A fresh reviewer mutated the campaign's guarantees in a scratch copy:
  removing the SiluAndMul widening turned its case red (1.59842e+09 vs tol
  0.05), removing the GdnPostConv widening reproduced the exact recorded 60
  assertion failures, reverting only the inherited kRelu widening turned
  kQkvSplit red at :1569 (proving the inheritance claim behind the falsified
  remainder), and the case-13 rewrite pins the refusal by its message; every
  mutation was restored byte-for-byte and re-ran green.
- 2026-12-20 (correction to the table above): kQkvSplit's disappearance from
  the failing set is INHERITED, not fixed in place -- QkvSplitKernel still
  commits without widening and passes only because the kRelu widening gives
  its packed qkv slot an f32 shadow. A future caller feeding it a bf16 shadow
  reintroduces the defect; the boundary is recorded in the kAdd issue.
- 2026-12-20: the intermittent flip is measured, not assumed: the
  pin-advance full log (`01-full-test_tenstorrent_backend-new.log`) contains
  all three intermittent cases passing on 2026-12-18 under identical case
  names. The sanitized run's magnitudes 1.77/2.52 (kAdd) and 0.90
  (kSiluAndMul) are in `dev-full-suite.log` (:34, :43, :86); the non-sanitized
  run shows the stale-heap magnitudes for those two cases instead
  (1.59691e+38, 1.68173e+38, 2.26034 in `dev-full-suite-nosn.log`), and the
  kL2Norm 0.30 vs tol 0.02 and the 16/60/30-assertion sub-case failures are
  in `dev-full-suite-nosn.log`.
- 2026-12-20 (diagnosis correction): the dispositioned pair's recorded
  mechanism is falsified. The program cache is exonerated for both: the
  scatter case's refusal is a host-side VT_CHECK thrown 40/40 in every cache
  config (it never reaches the device), and the warm-call case reproduces with
  the cache disabled in-suite while staying clean in fresh processes under all
  four per-op cache modes. The stale op is kReshapeAndCache and the stale field
  is device buffer content (RAC-write family), not a run-arg and not an
  address. The production unsorted-id scatter is bit-exact 40/40 x 6 configs;
  the production-reaching concern is cleared and the scatter issue's repair is
  test-side. Two anchors in the original triage are stale in today's tree:
  residency.cpp:1069/:4021 are reservation/staging code, not guard bypasses;
  the only ScatterRowsExact caller is tenstorrent_gdn.cpp:1297. Evidence:
  /tmp/tt-g1-logs/diag-A1.log, diag-B1.log, diag-C3.log, diag-full1.log.
