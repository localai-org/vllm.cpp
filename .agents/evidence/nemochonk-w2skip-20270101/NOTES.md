# NOTES — W2StripeK32 (nemochonk CPU arm), issue ISSUE-LOCAL-01MB7RQE19QJS8PV841FCXVNHD

Spec: `.agents/specs/nemochonk-nano-w2stripek32-cpu.md` (commit `0b0b1e212`, spec
alone first). Worktree `/home/lu_zero/Sources/vllm.cpp-w2skip`, branch
`row/NEW-CANDIDATE-PORTS-nemochonk-w2stripek32-cpu`, base `893714d00`.

## 1. Design as implemented

- `NemoChonkMoeForward` gains an appended defaulted
  `int64_t* w2_rows_read = nullptr` (internal header; `include/vllm.h` and every
  shared seam untouched; the MTP caller compiles unchanged).
- Anonymous-namespace `ExpertDownStriped` (nemochonk_forward.cpp): after
  `ClampedRelu2InPlace`, stripes of `kW2StripeRows = 32` consecutive
  intermediate rows; a stripe is inactive iff every `h[j]` in it is exactly
  `0.0f`. The down GEMV accumulates per output `d` in the dense ascending-`j`
  order restricted to active stripes, then the same `RoundVec(out, dtype)`
  store. `*w2_rows_read += active stripes x 32` (tail-clamped to `inter`).
- Gate: `tokens > 1` only (prefill). `tokens == 1` (decode) keeps the dense
  `Linear` literally and never writes the counter — the issue's scope split.
- Bit-identity argument (spec §Design 4, restated here because it is the gate):
  `h[j] >= +0.0f` always (the gate's dead branch assigns the literal `0.0F`,
  never `-0.0f`); a dropped term is `±0.0f`; the accumulator starts at `+0.0F`
  so it can never be `-0.0f` (only `-0.0f + -0.0f` yields `-0.0f` under
  round-to-nearest), so each dropped term is an exact add-identity and the
  surviving terms keep the dense relative order. The build compiles with
  `-ffp-contract=off` (verified in the ninja command line), so no FMA
  contraction perturbs the reasoning.

## 2. Red capture (IMP-TEST-FIRST)

Focused test added to `tests/vllm/models/test_nemochonk_forward.cpp`
("NemoChonk prefill expert_down skips joint-zero W2 stripes bit-identically"),
built before the implementation existed:

```
error: too many arguments to function
  'std::vector<float> vllm::NemoChonkMoeForward(const NemoChonkConfig&,
   const NemoChonkBlockWeights&, const std::vector<float>&, int64_t,
   NemoChonkDType)'
test_nemochonk_forward.cpp:1254:36            (ninja exit 1)
```

The seam does not exist on base — the compile failure is the recorded red; the
exact reduced-count assertion in the test is the behavioral red a stub counter
cannot satisfy. The bit-identity half of the test compares the prefill output
against the concat of per-token `tokens == 1` calls (the dense path the skip
never touches); every MoE-stage op is row-independent, so that concat IS the
dense prefill output by construction.

## 3. Two fixture corrections found during green-up (recorded honestly)

- First draft asserted exact full-width counts. Wrong twice over: (a) the
  clamped squared-ReLU zeroes NEGATIVE pre-activations, so random weights leave
  a few exact zeros inside un-zeroed stripes too (pristine read 287/288 rows;
  striped 95/96); (b) the per-token MoE output is `[1, hidden]`, not latent.
  The landed assertions are structural instead: the striped path never reads a
  zeroed stripe (`<= top_k x tokens x 32`), reads strictly less than pristine
  (`pristine > striped`), bit-identity holds under `memcmp` for BOTH fixtures
  in kF32 AND kBF16, and the decode call leaves the counter at its initial
  value (decode stays dense). Final focused result: **1 case, 30/30
  assertions, SUCCESS** (both dtype arms).
- doctest gotchas that shaped the test text: a condition containing
  `memcmp(...)` splits the macro's argument list (compute the bool first), and
  a ternary inside the message args breaks doctest's message-builder chain
  (hoist the tag to a `const char*`).

## 4. Negative mutation (IMP-MUTATE)

Scratch copy of `src/vllm/model_executor/models/nemochonk_forward.cpp`, the
mask builder mutated to mark stripe 1 inactive even when active:

```
stripe_active[s] = (any && s != 1) ? 1 : 0;  // MUTATION: stripe 1 marked inactive
```

Result: the focused unit FAILS ON OUTPUT (not just the counter):

```
test_nemochonk_forward.cpp:1288: ERROR: CHECK( identical ) is NOT correct!
  values: CHECK( false )
  logged: 1prefill output is not bit-identical to the dense path (1)
test cases: 1 | 0 passed | 1 failed ; assertions: 26/30 passed, 4 failed
```

Restored byte-for-byte (`sha256sum -c` OK against the pre-mutation hash),
rebuilt, focused unit green again (30/30).

## 5. Full gates (nemochonk CPU tier)

Configured `-G Ninja -DCMAKE_BUILD_TYPE=Release -DVLLM_CPP_CUDA=OFF
-DVLLM_CPP_METAL=OFF -DVLLM_CPP_VULKAN=OFF -DVLLM_CPP_TRITON=OFF`:

| suite | result |
|---|---|
| `test_nemochonk` | 20 cases, 330/330 assertions, SUCCESS |
| `test_nemochonk_forward` | 33 cases, 60,669/60,669 assertions, SUCCESS (= 60,639 baseline + 30 new) |
| `test_model_registry` | 24 cases, 1299/1299 assertions, 1 skipped (the TT-queue case), SUCCESS |
| `test_nemochonk_tt` | NOT CONFIGURED in this CPU-only build (the target sits behind the TT backend option in tests/CMakeLists.txt and its cases gate on a TT queue at runtime anyway); no regression is possible from this unit on it |

Preflight (`scripts/agent-preflight.sh`): two FAILs, BOTH reproduced on the
pristine base tree (`git archive 893714d00` extracted to /tmp and re-run
there) — pre-existing base/environment drift, not introduced by this unit:

- `upstream-inventory`: "uninventoried upstream architectures moved 0 -> 14" +
  llama.cpp backend list drift (`et` joined). The upstream mirrors on this host
  moved past the recorded inventory; the fix is an operator re-pin, not a code
  change here.
- `test_check_test_registration.HostPortabilityTests.test_every_fetch_content_site_is_pinned_off`:
  `AssertionError: 6 != 3` on base as well.
- The recorded environmental quirk stands: the `pwsh check-windows-portability`
  preflight failure is known-environmental per the task.

## 6. Bench: prefill dense vs skip on the pinned checkpoint

- Artifact: `/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview`
  (4 consolidated shards; the W5 sha256 pin). Real config through the parser:
  dim=3072, 72 sublayers, MoE 512 experts / top-k 10 / inter 4096 / latent 768,
  `weights.dtype = kBF16`.
- Driver: `w2stripek32_bench_driver.cpp` (this dir, EVIDENCE SCRATCH — not
  product code, no reachability claim of its own). It loads the W6 DEFERRED
  residency shape (`LoadNemoChonkSafetensors(config, *owned, owned)`) and
  prefills through `NemoChonkForward` — the exact function the registry CPU arm
  dispatches to (nemochonk_registry.cpp:166 (CPU dispatch)). The registered
  `ModelRegistry::Load` path is not used because its deferred gate needs a
  TENSTORRENT load queue (nemochonk_registry.cpp:102-107 (deferred-load gate)) and node-3 carries no TT
  card; the eager registered load would need ~381 GB and OOM. The forward under
  measurement is identical. Driver gotcha for the record: a partial-archive
  link never pulls `src/vt/cpu/cpu_dsa_indexer.cpp.o`, whose static Registrar
  IS the CPU DsaIndexerLogits kernel the FP8-flagged DSA sublayers route
  through (op_provider refusal at src/vt/op_provider.cpp:657) — the driver
  links that object explicitly (the first bench attempt crashed there; fixed).
- Host: node-3 of the 4-NUMA Ampere-1a box (128 CPUs; node3 = CPUs 96-127),
  pinned with `taskset -c 96-127`; co-tenants at start: `blood` ~1174%,
  `cohort.bin` ~210%, the burn-vllm peer ~95% — floating threads, NOT pinned to
  96-127; both sides measured under the same load, order-reversed (base-a,
  head-a, head-b, base-b) so first-order drift cancels. No node-0/1 work.
- Workload: 16-token prefill, deterministic token ids, 2 runs per invocation.
  Sized down from the peer's BM=96 datum: the single-thread scalar forward runs
  ~14.5 s/token (8-token smoke: 175.9 s → 16-token 233 s, marginal ~7 s/token),
  so BM=96 would be ~35 min per forward per side; 16 tokens keeps the A/B
  inside ~50 min total with two orders.
- NUMA: `/proc/<pid>/numa_maps` raw per-node page counts; NO interleave
  mappings on either side (`mappings_with_interleave=0` everywhere); both runs
  N3-dominant (the pinned node) with N0/N2 file-page residue.

### Results (best per invocation; all raws in the logs)

| leg | run1 | run2 | BEST | prefill t/s | RSS |
|---|---|---|---|---|---|
| base-a (dense) | 242.75 s | 233.06 s | 233.06 s | 0.0687 | 83.1 GB |
| head-a (skip) | 230.57 s | 230.65 s | 230.57 s | 0.0694 | 84.4 GB |
| head-b (skip) | 231.18 s | 229.73 s | 229.73 s | 0.0696 | 84.5 GB |
| base-b (dense) | 232.63 s | 232.10 s | 232.10 s | 0.0689 | 84.5 GB |

Best-vs-best: 233.06 → 229.73 s = **−1.4%** wall-clock (+1.3% t/s); the
head's four runs are 229.7-230.7 s against the base's 232.1-242.8 s, so the
delta is stable in sign but SMALL. No ceiling is claimed; the gap to the
llama.cpp floor (81.45) is the row's open throughput gap.

### BIT-IDENTITY ON REAL WEIGHTS (the gate, green)

All four logits buffers (16 tokens x 262,144 vocab f32) hash to the SAME
sha256 — dense base and skip head are byte-identical on the pinned
checkpoint:

```
ccee95f0be8430d6d38205f84d0c2bc438fdf2353d0a22f062cf52f1de698d90  base-a.logits.f32
ccee95f0be8430d6d38205f84d0c2bc438fdf2353d0a22f062cf52f1de698d90  base-b.logits.f32
ccee95f0be8430d6d38205f84d0c2bc438fdf2353d0a22f062cf52f1de698d90  head-a.logits.f32
ccee95f0be8430d6d38205f84d0c2bc438fdf2353d0a22f062cf52f1de698d90  head-b.logits.f32
```

(`logits-sha.txt` in this dir pins the four hashes.) The two cross-side
cmp checks against the same buffers were RE-RUN on 2027-01-01 during the
review follow-up, because the review found the lines below quoted from no
shipped log; the transcript is now shipped as `logits-cmp.log` in this dir
(cmp exits 0 and prints nothing when byte-identical, so the transcript
records the commands, their exit codes, and the byte sizes):

```
LOGITS CMP base-a vs head-a: BYTE-IDENTICAL
LOGITS CMP base-b vs head-b: BYTE-IDENTICAL
```

### The honest discrepancy with the peer datum (named, not explained away)

The peer study reports ~40% of rows joint-zero at prefill BM=96 and 78-86% at
decode C=1; this unit's per-token stripe-32 mask yields only the measured
−1.4% wall-clock at 16 tokens (§Results: best-vs-best 233.06 → 229.73 s). The traceable hypothesis: the peer numbers read "rows" at a
granularity that amortizes across the chunk differently — either per-ROW
skipping (a row is skipped when its ONE h value is zero for the token, which
the relu makes ~half of all rows even on random data) or a chunk-joint K-stripe
mask on correlated dead rows — while stripe-32 requires all 32 rows zero for
the same token, which random-ish activations almost never produce (the unit
test saw this exact effect at 287/288 pristine rows). Measuring the real
model's stripe-skip rate needs a forward-level counter aggregate (the seam
counts per call and the forward does not aggregate), and the decode-side
row-level skip waits on the KV-cache spec. Both are named next steps on the
row's throughput gap; neither blocks this unit's bit-exact landing.


## 7. Scope discipline

- Decode: untouched (counter never written; `tokens == 1` keeps the dense
  `Linear` call literally).
- Dense FFN (`dense_w2`) and shared expert (`shared_w2`): untouched — the
  official engine names expert_down; spec §Owed records the non-goal.
- Docs: FEATURES judgment recorded in the spec (NO row — no knob, refusal,
  surface, or limit changes; the output is bit-identical). USAGE untouched.
- The official engine's JOINT-chunk form (one W2 read per chunk, stripes
  skipped across the whole chunk at once) is a larger rewrite of the down stage
  into a chunked GEMM; this unit implements the exact skip semantics over the
  landed per-token GEMV, so per-chunk DRAM savings are bounded by what the
  per-token gather captures. Cross-token stripe amortization stays an open perf
  lever on the row's throughput gap, NOT a correctness gap.

## 8. Review follow-up (2027-01-01): the registry-level prefill case (F1)

The fresh review's MEDIUM finding: the only registry-level prefill case lived
in `test_nemochonk_tt.cpp` behind the TT-backend CMake block
(tests/CMakeLists.txt), so the CPU-only build configured no registry-level
prefill and the green tier never demonstrated the skip through the production
registry entry. §5's `NemoChonkForward`-driven bench exercised the same
function the registry dispatches, but a driver is not the registry entry.

Repair: "NemoChonk registry prefill (tokens > 1) reaches the W2 stripe skip on
a CPU queue" in `test_nemochonk_forward.cpp` (the CPU-configured target), on
the existing `nemochonk_test` tiny-checkpoint fixture (`*E`, FP8 flags off,
`expert_hidden_dim` = 3 x 32). It drives `ModelRegistry::Load/Prepare/Forward`
on a CPU queue with three tokens in ONE call — the chain
nemochonk_registry.cpp:166 -> NemoChonkForward -> nemochonk_forward.cpp:989,
whose `tokens > 1` gate takes the striped down stage — and asserts (a) the
prefill logits inside the measured band against `RefForward` (clean gap
3.96e-4 on this fixture; the skip is bit-identical to the dense path, so the
band is the dense path's own band) and (b) the counter observable at the
documented seam: the registry entry passes no counter (the seam's default
argument), so the case calls `NemoChonkMoeForward` on the SAME fixture weights
the registry consumed and asserts prefill advances the counter (`> 0`), the
joint-zero fixture reads strictly less than pristine, and decode leaves the
counter untouched.

Red-first capture (the branch disconnected): scratch copy of
`nemochonk_forward.cpp` with `if (tokens > 1)` -> `if (false)`, compiled with
the build's exact flags, and the resulting `.o` REPLACED INTO A COPY of
`libvllm.a` with `ar r` before linking the test against the copy. The plain
injection route does NOT participate: the link line force-loads `libvllm.a`
whole-archive, so a plainly appended member is shadowed (the reviewer's VOID
lesson); replacing the archive member inside the copy is what makes the
mutation live. Result on the mutated link: the logits band stays GREEN (the
dense call is the skip's exact identity, as the case's own comment predicts)
and the two counter assertions go RED —

```
test_nemochonk_forward.cpp:2686: ERROR: CHECK( pristine_rows > 0 ) is NOT correct!
  values: CHECK( -1 >  0 )
  logged: prefill wrote no counter: rows -1
test_nemochonk_forward.cpp:2689: ERROR: CHECK( pristine_rows > striped_rows ) is NOT correct!
  values: CHECK( -1 >  -1 )
  logged: pristine w2 rows read -1 <= striped -1: the skip does not skip
test cases: 1 | 0 passed | 1 failed ; assertions: 101/103 passed, 2 failed
```

That pair is the case's red-first halves: an output-only case cannot see the
disconnected branch. (The transcript's line numbers are verbatim from the
mutated build's object; the case has since gained the measured-band comment,
so the same asserts sit at :2691/:2694 in the landed file.) The scratch copies
were then removed (the tree never
carried the mutation) and the unmodified target passed the case green:
**1 case, 103/103 assertions, SUCCESS**. Reviewer corroboration on the same
finding: the reviewer's disconnected-branch mutation run recorded 28/30
assertions at `test_nemochonk_forward.cpp:1266` — the same assertion this
case's counter half re-arms at the registry level.
