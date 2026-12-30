ID: ISSUE-LOCAL-01MAV792681SC19NE742PQRC1T
Title: NemoChonk TT W7: the DSA indexer and sparse MQA — CPU-first, then the TT composition
Row: NEW-CANDIDATE-PORTS
State: CLOSED
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-27
Updated: 2026-12-30
Closed: 2026-12-30

## Problem

The W1-W6 waves refuse every DSA sublayer by name on both arms (NemoChonkRefuseDsa, nemochonk_forward.cpp:442-447, fired at :597; the reader skip-account a DSA block whole at nemochonk_weights.cpp:214-222), so the real-weights token gate is blocked at sublayer 5 (the first * in the published schedule) and the W6 Owed names DSA as the next wave. The W7 census verification (evidence nemochonk-tt-w7-census-20261227) shows a DSA block carries 16 attention tensors per sublayer (8 indexer + 4 MQA weights + 4 F32 qscale sidecars, 128 total over sublayers 5,12,21,30,39,48,57,64) that the reader declines, so the refusal is about compute AND data. This wave ports the fork's DSA indexer (indexer.py:570-704) and sparse MQA consumer (sparse_mqa.py:718-813) at fork 16916ca8: CPU arm first with gates runnable now, TT composition (kDsaTopkSelect-style host selection + restricted KV reads) second, the by-name refusals narrowed last; device gates are QUEUED for the next card window (vibe holds the P150).

## Resolution

- 2026-12-27 (stage 1, CPU — this change): the reader un-skips the DSA blocks
  (16 attention tensors per sublayer load through the dense arm; the MoE
  inventory rides the W6 branches; the ledger moves loaded 21,360/deferred
  20,480/skipped 19,021 → 29,832/28,672/2,357, zero-unaccounted preserved, the
  MTP draft's own indexer tensors still kMtp-skipped); the CPU arm serves DSA
  (`NemoChonkDsaIndexer` + `NemoChonkDsaForward`, the fork's ReLU score via
  `kDsaIndexerLogits` AS-IS per the amended spec — the prior implementer's
  NEEDS_DECISION on the activation resolved to the fork's `max(dot, 0)`, and
  the planned activation-mode extension is dropped); the CPU refusal lifts and
  `NemoChonkRefuseDsa` narrows to the TT row (message contract kept, now
  naming the TT arm and this issue). Gates: `test_nemochonk_forward` 25 cases
  | 59,963 assertions (cases 1-5 new, red-first verified; five-mutation set
  red→green with byte-for-byte restores — including the call-site mutation
  that exposed case 5's shape-only coverage hole, now pinned to the double
  reference at a measured 5e-3 tolerance), `test_nemochonk` 19|238,
  `test_model_registry` 24|1299, realckpt case 1 1|77, sanitized
  ASan+UBSan run recorded in the spec Evidence. Stage 2 (the TT composition +
  the device gate list) stays QUEUED with the spec's gate list; the issue
  stays OPEN for that half. Full evidence: spec
  nemochonk-nano-tt-w7-dsa.md ## Evidence (stage 1).
- 2026-12-28 (stage 2a, CPU-side TT composition — this change): the TT
  forward serves the mirrored non-FP8 DSA branch (`DsaTT` in
  nemochonk_tt_forward.cpp, the CPU arm stage-for-stage): the two indexer
  LayerNorms through `kLayerNorm`, the projections through `kMatmulBT`, the
  score through `kDsaIndexerLogits` (the weight fold rides the op's
  `softmax_scale`/`n_head_scale` args), the selection through
  `kDsaTopkSelect`'s recorded host selection, the K|V through
  `kReshapeAndCache` into the flash-cache pages (identity table, this prefill
  owns the cache it wrote) and the consumer through
  `kQwen4ExpQsaGatherAttention`'s paged address mode at compress_ratio 1 —
  restricted reads to the selected positions, the gather-attention pattern,
  whose wrapper guard widened `> 1` to `>= 1` (all three arms read
  ratio-generic; the Qwen4Exp caller unaffected). `NemoChonkRefuseDsa`
  narrows to FP8-flagged DSA sublayers by name, before any DSA weight is
  read; the pinned checkpoint (both flags true) still refuses on TT at
  sublayer 5 until the FP8 arms land. Gates: the two new `test_nemochonk_tt`
  stage-2 cases green — token-exact vs the CPU arm through the host provider
  rig (red-first: the refusal and the un-narrowed message captured at
  /tmp/nk-w7-logs/red-stage2.out; four mutations restored — call-site value
  mutation, cache-write skip, refusal disarm red; the op-arg fold green
  definitionally, by-value coverage in the op gate), full binary 5|63 with
  cases 1-3 on their skip contract, `VT_TT_DISABLE=1` added to the three TT
  registrars so a held card cannot abort the binary at static init; the CPU
  tier unchanged (25|59,963 / 19|238 / 24|1299, realckpt 1|77), sanitized
  forward clean. The stage-2 DEVICE gates (the queued list in the spec's
  ## Gates) stay OPEN with the issue: the card was held all session.
- 2026-12-29 (the W8 change): the narrowed refusal this issue left standing is
  DISCHARGED. The FP8 arms landed (the op's k_scale + the E4M3 K-input kind,
  the UE8M0/row helpers, the CPU and TT arms behind the same flags), the
  `fp8_indexer || fp8_kv_cache` refusal is REMOVED, and the pinned
  checkpoint's DSA sublayers serve end to end: the real-weights CPU-vs-TT
  token gate this issue's stage-2 capstone waited on ran GREEN on the pinned
  artifact (token-exact, 2 steps, 0 mismatches, 2026-12-29, spec
  nemochonk-nano-tt-w8-fp8-arms.md ## Evidence for the measured values and
  the W8 issue ISSUE-LOCAL-01MB04Y08EQVBBVT7FZJRX3PVY for the change).
- 2026-12-30 (stage 2b, the queued device window — this change): the queued
  gate list in the spec's ## Gates RAN on the P150 at head 41e38ae53 under the
  recorded ritual (flock -x $HOME/gpu.lock; luwen reset + 15 s; the
  TT_UMD_LOCK and tt_device shm cleanup; the tt-metal-cache wipe at window
  open; TT_METAL_RUNTIME_ROOT on the pinned install; taskset -c 32-63 per run;
  logs /tmp/nemochonk-tt-w7-logs/, archived in-tree at
  .agents/evidence/nemochonk-tt-w7-stage2b-20261230/). FULL
  test_tenstorrent_backend 146 cases |
  145 passed | 1 failed (assertions 821,760 | 821,759 | 1) — the single
  failure is the dispositioned intermittent, `kTENSTORRENT kMatmulBT M=9 bfp8
  with unsynced staging temporary`'s fresh-per-seq PA arm (`:17208 CHECK(r.
  max_abs < kPaSweepGarbage)`, fresh-per-seq seq=2 max_abs 900.059, garbage
  seqs = [2]/8 — the class-A widening campaign's W20/M=9 seq=2-garbage family
  in .agents/evidence/tt-unit-reds-20261220/lane/NOTES.md; the same case read
  max_abs 1080 at the same seq in the W3 run), while the sibling dispositioned
  cases PASSED this run (bad_reps=0/50 on the failing case's warm leg — the
  unsynced-staging M=9 bfp8 repeated-warm summary at dev-full-backend.log:1890
  — and 0/200 on the sibling warm-repeated M=9 bfp8 leg at
  dev-full-backend.log:1832; the RAC-seeded sweep garbage seqs = []). Canaries
  reproduce the W4 baselines exactly (w1
  3|55, w2 4|188, w3 3|48). test_nemochonk 20|330, test_model_registry
  1299|1299 (24 cases, 1 skipped — its own env gate, skipped in the CPU build
  too), test_nemochonk_forward 32|60,639 — all 0 failed, from the TT-enabled
  build at the window and re-run identical from the CPU build.
  test_nemochonk_tt at HEAD with the card present (no VT_TT_DISABLE): 7 cases |
  101 assertions, 0 failed, 0 SKIPPED — the two W4 device cases ran live and
  the bands measured at the window reproduce every recorded measured table
  (device last-row 5.73583e-4 / 5.23970e-4 / 2.50865e-4 against the 1e-3 band,
  the recorded 5.7e-4 table; host-rig 2.23517e-8 / 1.49012e-8 non-FP8 **,
  3.07336e-8 / 2.23517e-8 FP8 **, 5.96046e-8 the MTP draft, against the 1e-5
  bands), so no assertion was added or tightened and no mutation set is owed.
  The sanitized FULL re-run once at HEAD (ASan+UBSan, VT_POOL_BYPASS=1):
  32|60,639, 0 failed, ZERO findings. The realckpt leg re-ran at HEAD and
  reproduced W8's parity moment exactly (that spec's ## Evidence cited per
  gate, then re-measured): sha256 step 0 all six pins match; the registered
  deferred load-through 4.03 s at 28.1183 GB peak RSS (W8's cold read 77.5 s /
  28.26 GB — the shard page cache was warm from the sha256 read; same
  resident), the census ledger zero-unaccounted over all 60,861 names, the
  streaming window block 7 expert 0 byte-matches, the DSA refusal is GONE on
  BOTH arms at sublayer 5 (case 1 pins first_dsa == 5; case 2 forwards the
  FP8-flagged sublayers on the CPU queue AND the TT queue through the
  registered entry), and the token gate is greedy-token-exact: 2 steps, 0
  mismatches, token ids cpu=[1 2 3 3236 3236] tt=[1 2 3 3236 3236] — W8's ids
  AND argmax gaps reproduced exactly (cpu 0.135765/1.78441, tt 0.172528/
  1.83411), so the MTP commits between W8's run and this HEAD moved no trunk
  byte the parity leg can see; the leg reads 2 cases | 5,041,720 assertions,
  0 failed, peak RSS 105.499 GB. The build re-check DROPS the recorded
  -Wno-error deviations: the TT configure builds clean without them at this
  tree (gcc 16.2.1, exit 0; only the documented gcc-15+ libstdc++
  array-bounds false-positive class remains, demoted in-tree). The W5 ##
  Owed capstone this issue existed to unblock is discharged and measured; the
  issue stays OPEN for the operator to close after review. Full evidence: the
  spec's ## Evidence stage-2b entry. The row-owned issue file had
  self-duplicated at f54dafb74 (the whole file appended to itself, the seam
  mid-line 64); the stage-2b dedupe kept the pre-W8 64-line canonical copy
  plus this entry and dropped the 2026-12-29 W8 entry above, which the
  follow-up records repair restores byte-for-byte from f54dafb74's second
  copy (it also restores the closing period the dedupe dropped from the
  2026-12-28 entry's last line).
- 2026-12-30 (the operator close — this change): the review loop converged and
  the device half is discharged; the State flip rides the landing PR. The
  window (commit 175cb03d7) ran the queued gate list at 41e38ae53 on the P150
  under the recorded ritual: FULL test_tenstorrent_backend 146|145+1 (the 1
  the dispositioned M=9 bfp8 fresh-per-seq PA intermittent, seq=2 max_abs
  900.059), canaries w1 3|55 / w2 4|188 / w3 3|48, test_nemochonk_tt 7|101
  with 0 skipped at the card, TT-tree test_nemochonk 20|330 /
  test_model_registry 1299|1299 / test_nemochonk_forward 32|60,639, a
  sanitized ASan+UBSan FULL 32|60,639 with zero findings, and the realckpt
  leg (sha256 six pins; census zero-unaccounted over 60,861 names; refusal
  gone both arms; the real-weights CPU-vs-TT token gate
  cpu=[1 2 3 3236 3236] = tt=[1 2 3 3236 3236], 2 steps 0 mismatches — the
  W5 ## Owed capstone this issue existed to unblock). The full review
  returned FAIL on three records findings (a dropped unique 2026-12-29
  resolution entry, a misattributed bad_reps value, /tmp-only evidence),
  repaired in be17ed75a; the scoped re-review returned PASS with one LOW
  evidence-pointer finding, repaired in eaf554f06 (the excerpt extended to
  1826-1892 with exact header arithmetic; that repair also falsified the
  finding's 1859 coordinate — `logged:` sits at original 1858, 1859 is
  blank). Durable evidence:
  .agents/evidence/nemochonk-tt-w7-stage2b-20261230/. Residual DSA scope
  stays Owed in the spec's ## Owed: the device (TT) indexer
  score/selection arm (the host-staged default serves today) and the
  fork-parity anchor riding the W6 mxfp8-requant item.
