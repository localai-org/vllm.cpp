# SPEC — `NEW-CANDIDATE-PORTS` W2StripeK32 (nemochonk CPU arm): skip joint-zero expert_down rows

- Owning row: `NEW-CANDIDATE-PORTS`.
- Issue: `ISSUE-LOCAL-01MB7RQE19QJS8PV841FCXVNHD`
  (`.agents/issues/NEW-CANDIDATE-PORTS/ISSUE-LOCAL-01MB7RQE19QJS8PV841FCXVNHD.md`).
- Worktree `/home/lu_zero/Sources/vllm.cpp-w2skip`, branch
  `row/NEW-CANDIDATE-PORTS-nemochonk-w2stripek32-cpu`, base `893714d00`
  (`origin/main` at claim).
- Kind: CPU-arm performance feature on the landed nemochonk forward. Bit-identical
  output is the correctness gate; the throughput delta is the reward, not the gate.

## Trigger / problem

The official nemochonk-engine skips W2 (expert_down) weight reads for rows that
are joint-zero after the clamped squared-ReLU gate: 78-86% of rows at decode
C=1, 74-77% at C=32, ~40% at prefill BM=96 (peer burn-vllm page study, verified
file-by-line; the numbers and the scope split live in the issue). Our CPU arm's
`NemoChonkMoeForward` (src/vllm/model_executor/models/nemochonk_forward.cpp)
computes the routed expert down projection densely over every
`moe.expert_hidden_dim` row for every selected expert. Prefill on the pinned
checkpoint measured 0.11 t/s against the llama.cpp floor at 81.45
(ISSUE-LOCAL-01MB5SJJ60Z9KBV0MCZ3YQE985): this DRAM-bound GEMV is the largest
available traffic cut on the arm, and the skip is mathematically exact, so its
gate is BIT-IDENTICAL output, not a tolerance.

## Scope

IN: the routed experts' down projection (`ew.w2`) inside `NemoChonkMoeForward`
on the CPU arm, when the call carries MORE THAN ONE token (the prefill shape;
`tokens == 1` is the decode shape and stays byte-for-byte dense — the decode
application is a later unit once the KV-cache spec lands, per the issue).

OUT (non-goals): the dense FFN's `dense_w2` and the shared expert's
`shared_w2` (the official engine names expert_down; extending the skip to the
dense arms is not in the issue), the TT/device arm, decode, MTP, any GGUF or
quantization surface, any public knob.

## Upstream anchor

The official engine's W2StripeK32 behavior, as documented in the peer study the
issue carries (burn-vllm page study of the nemochonk-engine, verified
file-by-line): after the clamped squared-ReLU gate, partition the W2 reduction
axis into stripes of 32 consecutive intermediate rows; a stripe whose gate
outputs are all exactly zero contributes exactly zero to every down output, so
the kernel reads only active stripes' weights. Upstream is a page study here,
not a pinned source checkout: the behavioral contract (stripe K=32, joint-zero
test on the gate output, skip on read) is what this spec mirrors, and the
numeric contract stays OUR landed moe.py transcription
(`mistral5-vllm-fork` @ 16916ca8, `nvidia/moe.py:195-199,277-453`), which the
skip must not perturb.

## Design

1. **Mask from the gate output.** The routed-expert loop already computes
   `h = Linear(row, ew.w1, 1, latent, inter, dtype)` and then
   `ClampedRelu2InPlace(&h, ...)`. After the gate, every `h[j]` is `>= +0.0f`
   (the dead branch assigns the literal `0.0F`, so `-0.0f` is impossible), and
   `h[j] == 0.0f` is exactly the joint-zero test at the store the down GEMM
   reads.
2. **Stripes of 32.** Partition the `inter` axis into `ceil(inter / 32)`
   stripes of `kW2Stripe = 32` consecutive rows (the tail stripe is
   `min`-clamped, so a non-multiple `inter` is handled, not assumed away). A
   stripe is ACTIVE when any of its `h[j] != 0.0f`. The name is the official
   engine's: W2StripeK32.
3. **Gathered down GEMV.** The down stage becomes a stripe-gated copy of
   `NemoChonkLinear`'s loop shape: per output `d`, accumulate `h[j] *
   w2[d*inter + j]` over stripes ascending and, inside an active stripe, over
   `j` ascending — the dense accumulation order with the exact-zero terms
   removed — then the same `RoundVec(out, dtype)` store the dense
   `Linear()` helper applies.
4. **Bit-identity proof (why this is exact, not a tolerance).** A dropped
   stripe's contribution per output is `+0.0f * w` = `+0.0f` or `-0.0f`
   (`w` finite). Adding `±0.0f` to the running f32 accumulator leaves it
   bit-identical UNLESS the accumulator is `-0.0f` (only `-0.0f + -0.0f` yields
   `-0.0f` in round-to-nearest). The accumulator starts at the literal `0.0F`
   (`+0.0f`), and a `+0.0f` accumulator stays `+0.0f` through any `±0.0f` add,
   so `-0.0f` is unreachable and every dropped term is an exact add-identity.
   The surviving terms keep the dense relative order, and the final
   `RoundVec` reads the same value. All-stripes-inactive gives `+0.0f`, which
   the dense loop also produces (`+0.0f` plus any zero terms). Output is
   therefore bit-identical to the dense path, including under the bf16 store.
5. **Observable seam.** `NemoChonkMoeForward` gains one appended defaulted
   parameter `int64_t* w2_rows_read = nullptr` (existing callers unchanged;
   internal header, `include/vllm.h` untouched). When the skip path runs it
   accumulates the W2 rows the down stage actually read
   (active stripes × 32, tail-clamped); the dense decode path does not write
   it. The test uses it to assert the reduced weight-read count, and a dense
   control asserts it can also read FULL width, so the counter measures the
   mask and not a constant.
6. **Decode exclusion.** The skip is gated on `tokens > 1`. The `tokens == 1`
   call keeps the dense `Linear` literally, so the decode arm is untouched by
   construction, matching the issue's scope split (decode is a later unit once
   the KV-cache spec lands).

## Tests (red-first)

Focused unit in `tests/vllm/models/test_nemochonk_forward.cpp`, one TEST_CASE,
parametrized over `kF32` and `kBF16`:

- Fixture: the tiny config with `moe.expert_hidden_dim` raised to 96 (three
  full stripes), weights from `TinyWeights`, then two variants:
  (a) pristine weights — the dense control;
  (b) stripe-zeroed — `w1` rows of stripes 0 and 2 zeroed in EVERY expert, so
  those stripes' gate outputs are exactly `0.0f` for every token (joint-zero).
- Assertions:
  1. BIT-IDENTITY: `NemoChonkMoeForward(shortcut, T)` (skip path, `T = 3`) is
     `memcmp`-equal to the concatenation of per-token
     `NemoChonkMoeForward(shortcut_row, 1)` calls (the dense path, `tokens ==
     1`) — every op in the MoE stage is row-independent, so this is the dense
     output by construction, on both dtype arms.
  2. REDUCED READS: variant (b) reports exactly `T * top_k * 32` rows read
     (only stripe 1 active); variant (a) reports `T * top_k * 96` (the mask
     reads full width when nothing is joint-zero).
- Red capture: before the implementation the test does not compile — the
  `w2_rows_read` seam does not exist. That compile failure is the recorded red;
  assertion 2 (exact reduced count) is the behavioral red a stub counter cannot
  satisfy.
- Negative mutation: flip one stripe's mask bit in a scratch copy (mark an
  active stripe inactive) → the bit-identity assertion must FAIL on output
  values; restore byte-for-byte and re-verify green.

## Gates

1. Focused unit (this test case), red-first, then green.
2. Full nemochonk CPU tier suites at current baselines: `test_nemochonk`
   (330|330), `test_nemochonk_forward` (60,639 assertions), `test_nemochonk_tt`
   (101|101), `test_model_registry` (1299|1299) — exact names/counts re-derived
   from ctest before the run; no regressions.
3. Records gates: `scripts/agent-issue-index.py --refresh` (generated view stays
   UNTRACKED, removed after), `scripts/check-agent-record.py`,
   `scripts/check-commit-style.py` and the trailer gate over
   `origin/main..HEAD`, `scripts/check-pr-size --base origin/main --head HEAD`.
4. Prefill bench on the pinned checkpoint
   (`/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview`, the W5
   sha256 pin), CPU-only: base `893714d00` vs HEAD, node-3 benchmark reservation
   (CPUs ~96-127), co-tenants checked via `ps` first, node 0/1 avoided while
   peers announce windows; NUMA page spread recorded from
   `/proc/<pid>/numa_maps` (raw + interleave counts). The bench compares
   prefill t/s dense-vs-skip and doubles as the real-weights bit-identity proof:
   the greedy logits from both builds must be byte-identical.

## Risks

- **Mask correctness at boundaries.** A tail stripe (`inter` not a multiple of
  32) must clamp to `inter`, and the mask is per token-expert pair — never
  carried across tokens or experts. Test: the fixture uses full stripes, so a
  clamp bug shows as a wrong row count, not a wrong answer; the real-ckpt
  bit-identity run covers the model's true `inter = 4096` (stripe-aligned).
- **The `-0.0f` subtlety.** The proof rests on `+0.0f` accumulators; a rewrite
  that accumulates into a `-0.0f`-seeded accumulator (e.g. a SIMD reduction
  seeded from a negated value) would break bit-identity. The mutation test and
  the real-ckpt byte comparison both guard this.
- **Measurement discipline.** A CPU bench on a shared box is noise-prone:
  co-tenants checked, NUMA spread recorded, identical build flags and prompt
  set on both sides, wall-clock ratios reported with the raw numbers, no
  ceiling claim (an apparent limit is an open gap, never declared).
- **ABI drift.** The seam is an appended defaulted pointer on an internal
  header; no shared seam (`include/vllm.h`, `vt::FusedChain`,
  `MlpGateUpMethodBase`) changes, so no exception against the shared-seams rule
  is owed.

## Stop conditions

- If the stripe-skip cannot be made bit-identical on the real checkpoint
  (byte-compare fails), STOP-VERIFY: the skip does not land; the finding goes
  back to the issue.
- If the mask design needs a choice the issue does not carry (a different
  stripe width, a cross-token joint mask our per-token GEMV cannot use, a
  public knob), STOP-DECISION, not a silent scope change.
- If the benchmark reservation or the checkpoint is unavailable, the bench leg
  records PENDING with the exact recipe; the code leg still needs its gates.

## Evidence

`.agents/evidence/nemochonk-w2skip-20270101/`: `NOTES.md` (design, red capture,
mutation record, bench table dense-vs-skip with NUMA raw/interleave,
bit-identity proof) and the raw logs beside it.

## Git integration

One pull request for spec and implementation (row answer recorded
2026-11-20; do not ask again for that row). The spec lands ALONE in its own
commit first (`spec(NEW-CANDIDATE-PORTS): ...`), the implementation follows with
the issue file and evidence in the same change set. No push, no PR from this
unit; the operator merges.

## Owed

- Decode-side expert_down skip (the arm decode path waits on the KV-cache
  spec; the issue carries it as a later unit — tracked by the owning issue,
  no new row).
- The dense FFN / shared-expert down arms are NOT owed: the official engine
  names expert_down; if upstream evidence later extends W2StripeK32 there, that
  is a new unit, not silent scope.

## FEATURES judgment

The skip ships default-ON, bit-identical, with no knob, no new refusal and no
new limit. A FEATURES row is owed when "a feature, model, backend, or
quantization surface changes"; none does — the CPU arm serves the same weights
with the same outputs and the same config. The prefill t/s change is a
performance fact this spec's bench records, not a feature surface. Judgment:
NO `docs/FEATURES.md` or `docs/USAGE.md` row for this unit.

## Now

- Lifecycle: ACTIVE (this unit).
- Next: implementation commit (test + seam + skip + issue + evidence), then the
  operator's fresh review; the issue stays OPEN until post-review close.
