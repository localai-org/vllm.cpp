ID: ISSUE-LOCAL-01M73J3QJ5CEBP2YS3ESK2ZMSE
Title: Stage C: port the DFlash2 block-diffusion drafter and wire the speculative loop through the captured verify arm
Row: QWEN38-DFLASH2-STAGE-C
State: OPEN
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-11-10
Updated: 2026-12-20
Closed: -

## Problem

Stage B's captured verify arm is speculative-ready but nothing drafts. The bundle's DFlash2 drafter (extra_code/qwen38/dflash2.py, DFlash2Draft/DFlash2Drafter: one 5-layer forward over the target's residual taps producing 8 fixed-shape rows [anchor, MASK x7]) is the missing producer; the modeled win at the bundle's acceptance is ~8.5x on the 6606.84 ms stage-B arm. Owed: W1 obtain/convert/pin the drafter weights (download needs developer go; converter + docs/USAGE.md pin + refuse-by-name), W2 component-validated drafter forward on TT (PCC band vs the bundle reference), W3 the loop through Qwen3_5DenseDecodeGraph (draft -> captured verify replay -> host greedy accept by token-id compare; reject rolls back via the stage-B GDN commit-or-restore; dense driver only), W4 the gate (greedy token identity vs plain decode, STOP on divergence; acceptance/TPOT table vs the stage-B baseline; the host-staging cost the modeled win assumed away must be attributed honestly). Spec: .agents/specs/qwen38-dflash2-stage-c.md

## Resolution

W2 resolution (2026-11-14, the drafter forward on TT):

- SHIPPED: `kDFlashGroupedConv` on TT (src/vt/tenstorrent/tenstorrent_ops.cpp)
  — the DFlash2 draft's grouped dynamic conv had no TT kernel (the drafter
  forward could not run on the P150 at all) — plus the `kIndexCopy` TT
  registration the context-KV append needs. Both are compositions of the
  shared TT primitives; the conv preserves the CPU kernel's
  one-round-per-step structure.
- THE LEVER: `kMatmulBT` on TT passed `F32AccKernelConfig()` only for f32
  outputs; bf16 outputs (every drafter GEMM) ran the ttnn default config
  (LoFi + bf16 partials, the W3 noise map's 2.3e-2 rel_rms per GEMM), while
  the bundle's own CKC is HiFi4 + fp32_dest_acc_en (dflash2.py). Now the
  exactness arm for BOTH output dtypes — parity with the bundle, not tuning.
  Effect on the fc combine: 74 sign-flip-class outliers -> 1.
- THE REFERENCE BUG (the gate's whole gap): the test harness's
  `RefLayerForward` allocated its attention output `o2d` as [B, kH=5120]
  (H-padded) but the o_proj matmul reads it contiguous at [B, kNH*kHD=4096]
  — rows 1..7 of EVERY reference layer corrupted (row 0 matched, rows 1+
  collapsed; the exact signature the gate reported). Fixed to [B, kNH*kHD].
  The ten-stage op-by-op replay (context-free AND with-context, every stage
  PCC >= 0.9995 vs independent fp64) is what moved the suspicion onto the
  reference; the real chain was never the divergence.
- ALSO FIXED in the harness on the way: per-head RoPE, the o_proj K/N
  geometry, the pre_residual_down out-param, bf16 rounding of the conv
  coefficients (the op rounds bf16(b)+bf16(d), not b+d), CombineAuxFeatures'
  PRE-norm contract, a ckv.k OOB read, and a null-CPU-queue crash
  misattributed to "CPU MatmulBT raw-NK segfaults".
- SUBSTRATE (recorded honestly): the pinned tt-metal's f32->bf16 rounding at
  exact half-ulp ties is NEITHER RNE nor consistent-direction (tie 170.5 ulp
  rounds up, tie 207.5 ulp rounds down), so the conv's k = bf16(b + d) can
  land one k-ulp away and flip a cancellation tap. BIT IDENTITY IS
  UNATTAINABLE; the conv gate is the documented operand-magnitude envelope
  (rel_rms 0.0038, maxabs 0.0625 <= 0.1 bound).
- GATE GREEN: `tests/vllm/models/test_qwen38_dflash2_drafter_tt` 451/451
  assertions, EXIT 0, on the pinned drafter weights on the P150: TT 8-row
  block forward vs the corrected bundle reference — per-row PCC
  0.9917..0.9980 (floor 0.98, the bundle's own band, model.py:1132),
  ALL-rows 0.9956 / rel_rms 0.0935; conv envelope PASS; paged attention
  rel_rms 1.7e-07; the CPU arm (device-free) per-layer 0.9876..0.9999; RED
  proof (sign-flipped fc row -> PCC 0.9648 < 0.98) still detects a wrong
  drafter. Evidence: docs/bench-evidence/qwen38-dflash2-stage-c-w2-20261114/
  (FLAT: README.md, gate-final.log). W3 (the loop) is next.

W3 finish (2026-11-15, the drafter-ON OOM root cause + the gate disposition):

- ROOT CAUSE (the Q4_K_M KV-64 drafter-ON crash): CAPACITY, not staging and
  not missing weights. The drafter loads from its pinned safetensors artifact
  (`/mnt/models/qwen38-dflash2-drafter`, log line "DFlash draft loaded from
  safetensors ... shared head from the GGUF target file"); the "SKIPPING the
  MTP drafter head" line is the TARGET's blk.64 nextn tensors (loud, and the
  pinned llama.cpp oracle ignores the same tensors). The exact error is a TT
  DRAM OOM — 178257920 B (the draft's ffn_down [5120,17408] bf16) inside
  EnsureMatmulWeightDevice under the draft trunk's first forward, board at
  99.5% per bank. Measured ledger (VT_TT_STEP_PHASES): the Q4_K_M target at
  KV 64 leaves 5366 MiB free, stable from step 3; the drafter's bf16 trunk
  stages ~3.3 GiB at the first propose plus ~2 GiB of zeros primes and
  scratch retention; the fifth layer's ffn_down lands 6.9 MiB short.
- THE TWO PRIOR LEGS EACH HAD ONLY ONE SHARE ACTIVE: pre-embed base — embed
  shared via the bf16 twin, head bind silently skipped (shared_lm_head null);
  post-embed base — head shared, embed share DECLINED by the dtype-equality
  guard (the draft's bf16 table vs the target's packed q4_K). Both died the
  same way at the same allocation.
- FIX: (1) the W3 share-gate block-quant arm completed and audited
  (BindDflashDraftSharedEmbed accepts a block-quant target table beside a
  float draft table — the TT kEmbedding kernel decodes the packed rows on the
  fly; IsFloat moved to dtype.h/dtype.cpp, the ops.cpp duplicate removed,
  exactly one `if (!same)` guard); both banners fire together (embed
  2542796800 B + head 1042944000 B). (2) VT_TT_WEIGHT_RESIDENCY=bfp8 on every
  drafter-ON leg — the draft's trunk stages as BFP8_B (~1.55 GiB) and the
  wall CLOSES; scope verified: the target's packed keep-quant weights refuse
  bfp8 by name and fall back, the GDN layers never route through
  EnsureMatmulWeightDevice, so the target's numerics are bit-identical and
  the lossless verify keeps the emitted tokens the target's greedy stream.
  (3) VT_DFLASH_DRAFT=1 restored on the drafter-ON legs (the untracked gate
  script had dropped it; the probes were silently running the SELECTOR arm
  and died at the selector's f32 sample-row gather — kIndexSelect refuses f32
  rows — instead of the direct arm).
- VERIFIED PAST THE WALL: direct arm + bfp8 + both shares — the draft's full
  trunk stages, the first propose completes, the verify runs, and the loop
  dies at the NEXT named blocker: `no kernel for op GdnSpecDecode (id 12) on
  device tenstorrent` — the port gap this issue already owed (the conv spec
  op landed; the GDN spec op follows GdnDecodeStepComposed: initial state
  from column num_accepted-1, T sequential composed steps, per-timestep slot
  snapshots).
- GATES: (b) Q4_K_M drafter-OFF, knob defaults — token-ids sha256
  d49c53d23ac5bc4180096b30ebe3fb6990ba6f6eff7d6098760685f9035019ff
  BYTE-IDENTICAL to the recorded stream 3/3 legs, TPOT 6626.97 / 6627.91 /
  6626.89 ms vs the recorded 6607 (0.30%, the same band the G4 reproduction
  recorded). (a)/(c) BLOCKED at the
  verify by the kGdnSpecDecode port gap — the memory wall is closed and the
  draft proposes; the verify's GDN spec segment has no TT kernel. Evidence:
  docs/bench-evidence/qwen38-dflash2-stage-c-w3-20261115/ (w3f-off-*,
  w3f-diag-on-direct.*, w3f-on-probe.*, README.md).

W4 kernel wave (2026-11-15, the fresh-implementer wave: the GDN spec kernel
+ the sampler it uncovered):

- SHIPPED: `kGdnSpecDecode` on Tenstorrent (tenstorrent_gdn.cpp,
  GdnSpecDecodeKernel) — the multi-row GDN decode step the verify's GDN
  segment issues (op id 12, the refusal w3f-diag-on-direct named).
  Composition: initial state from column num_accepted-1 (one exact
  GatherRowsExact in the split shadow geometry — the one-hot matmul
  alternative rounds tf32, measured 2.4e-4), T sequential
  GdnDecodeStepComposed steps per request over contiguous row slices (the
  pure-spec token order), per-timestep state snapshots accumulated device-side
  and landed in ONE split-block ScatterRowsDevice (last-writer-wins = the
  oracle's store order), the bf16-state storage rounding at the snapshot
  boundary (the register chain stays f32 — the oracle's StoreF32 boundary),
  NULL-init requests zero their out rows and store nothing (the oracle's
  :114-115), the captured arm refuses by name (the acceptance metadata has no
  persistent device refresh — the conv spec kernel's named gap; the spec
  verify runs eager, VLLM_CPP_CUDAGRAPH=0). Focused gate RED: the test case
  refuses by name with the kernel absent (w4-gdnspec-red.log). GREEN: 6 sweeps
  vs the CPU f32 oracle — captured shape (Hk16/Hv32, Hk16/Hv48), rolling
  continuation (3 steps, varying nat), mixed seqlens, NULL-init (+ the
  explicit zeroed rows), bf16-state chain, and THE ROLLBACK IDENTITY
  bit-exact: the spec snapshot at column j == the native kGdnDecode chain's
  state after j+1 tokens, out 0/9216 and state 0/1179648 bit mismatches
  (w4-gdnspec-green.log, 4/4 test cases EXIT 0).
- SHIPPED: `kGreedyRejectionSample` on Tenstorrent
  (ISSUE-LOCAL-01M7FTQR1HT8B61DVC00Y5AHZ8) — the by-name refusal that follows
  (id 107): the loop now runs the draft propose, the (S, 9, spec) verify, the
  GDN spec step and the sampler to completion (exit 0, the acceptance
  telemetry live) for the FIRST time on this row.
- FIXED: the bf16 GDN state-cache readback (ISSUE-LOCAL-01M7FSHPRTFND4Q75M5MNBAX3W)
  — EnsureHostBytes' generic tail lost the width-adaptive bf16 arm to
  f4725780b; the kGdnDecode bf16-state arm's final readback was failing on
  the base. Restored + green.
- GATES: (a)/(b) STOP at the token-identity gate — the emitted stream is
  [220, 0, 0, ...] vs the recorded [220, 16, 23066, ...] (the spec's STOP
  condition), and the probe evidence locates the degeneracy UPSTREAM of the
  GDN spec kernels: the conv-spec x stream has NaN at the FIRST call and
  collapses frozen at GDN layer 8+ every step, while the gathered state stays
  real and the received activations are exactly zero
  (ISSUE-LOCAL-01M7FY5W1A91XHV1PZDGZEKR7H owns the bisect; the bfp8
  weight-staging lever is the prime suspect and the no-bfp8 A/B is
  capacity-blocked at KV 32). The acceptance multiple is UNMEASURABLE until
  the divergence lands — a degenerate loop's TPOT (the probe's 9970 ms) is
  not a number. (c) drafter-OFF byte-identity: this wave's rerun on both arms.
  Evidence: docs/bench-evidence/qwen38-dflash2-stage-c-w3-20261115/
  (w4-gdnspec-{red,green}.log, w4-on-probe.*, w4-diag-spec.*,
  w4-nobfp8-probe.*, run-w4-gate.sh).

## W35 (2026-12-20): the W31 hunt chain recovered onto main at pin 9cca6a3e893

`row/QWEN38-DFLASH2-STAGE-C-HUNT-W31-LAND` recovers the 12 unmerged hunt
commits onto `05309ad4c` (class-A widening kept, instruments ported to the
new pin's `ttnn::read_buffer`/`write_buffer`) and re-adjudicates them:
the drafter-ON degeneration is NOT fixed at the new pin (the solo unit
replay fails on main AND the head — the matrix's leg-6 PASS was a
run-shape artifact); the W34 staging-scratch fix lands as correctly
scoped OLD-pin evidence; the pin-advance matrix's 27B anchor FAIL is
stale at current main (passes 147/147 on both trees, both knob states).
The salvage note is adjudicated: the deleted verify-fix branch's f32
`kIndexSelect` arm is NOT ported — the DIRECT arm never reaches the
selector's f32 gather — and is recorded in the row spec's new
`## Owed`. Stage C remains OPEN; evidence in
`docs/bench-evidence/qwen38-dflash2-stage-c-w35-recovery-20261220/`.
