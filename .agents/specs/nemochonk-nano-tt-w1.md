# NemoChonk TT W1: the first Tenstorrent implementation wave

Row `NEW-CANDIDATE-PORTS`. This wave's issue is
`ISSUE-LOCAL-01MA3VXE262WRVDMNGY4CWK974` (W1-scoped). The W0 config,
registration and tensor-census issue `ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN`
stays OPEN and is not closed by this lane.
Base `45e940730` (the head of `row/NEW-CANDIDATE-PORTS-nemochonk-tt`, PR
#3635, which carries the W0 spec's `## TT backend plan`). This wave is the
first slice of that plan's "First-wave scope".

## TT-Metal pin (recorded before the first line of TT code)

The plan's `### The pin dependency` requires the EXACT installed revision,
read from the install, not the advance target.

| Field | Value |
|---|---|
| Install prefix | `/tmp/ttmetal-freshen-20261218/install` |
| Advance target | `9cca6a3e89` |
| Portability commits on top | 3 (recorded by the advance lane) |
| Source head actually built | `6d4d8323dc5` |
| Version string | `0.85.0-dev20261207+742.6d4d8323dc` |
| Verified from | `/tmp/ttmetal-freshen-20261218/configure.log:1` (`-- Version:`), and the library strings `0.85.0-dev20261207+742.6d4d8323dc` in `lib64/libtt_metal.so` and `lib64/_ttnncpp.so` |
| Runtime root | `TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium` |
| CMake | `CMAKE_PREFIX_PATH=/tmp/ttmetal-freshen-20261218/install/lib64/cmake;/tmp/ttmetal-freshen-20261218/install/share/cmake`, `-DVLLM_CPP_TENSTORRENT=ON` |

The pin is recorded here once and this file is the authority for the wave.
The tree's own pin (`src/vt/tenstorrent/tenstorrent_internal.h`) is advanced
by a different lane, so this wave also carries a local build workaround: the
new install marks `MeshDevice::mesh_command_queue()` deprecated, and three
existing TT sources fail under `-Werror`:
`src/vt/tenstorrent/tenstorrent_keepquant.cpp`,
`src/vt/tenstorrent/tenstorrent_paged.cpp` and
`src/vt/tenstorrent/tenstorrent_residency.cpp` (`tenstorrent_ops.cpp` mentions
it only in comments). The wave builds with
`-DCMAKE_CXX_FLAGS=-Wno-error=deprecated-declarations`, which touches no
tracked file. The deprecation repair belongs to the pin-advance lane, not to
this wave.

## Scope

Text-only decode pieces, in the plan's order. Each piece is gated separately.

1. ONE new TT elementwise registration, `kClampSquareRelu`.
2. The `kSigmoidBiasTopK` k=10 padded-bucket arm (pinned
   `num_experts_per_tok`) and its routed-scale 3.16 normalization.
3. The NoPE MQA decode arm, 16 q / 1 KV, head_dim 256, bf16 KV, on the
   `kPagedAttention` path.
4. The MXFP4 host-dequant arm: the loader's dense bf16 weight through
   `kMatmulBT`. No keep-quant MXFP4 is added.
5. GDP (Householder) is NOT implemented in this wave. It is the named next
   item: the plan calls it a new op, and a Householder product has no TT
   registration or kernel anywhere in the tree. The ceiling for a later wave
   is a CPU-reference Householder unit test plus a TT delta-rule step at
   `num_householder=1` on the existing GDN path; 3-step GDP on TT is the row
   after that.

## Design decisions

- **A new OpId, not `kMoeRelu2`.** `kMoeRelu2` is `relu(x)^2` with a
  one-input signature (`MoeRelu2Fn`). NemoChonk's activation is
  `relu(clamp * tanh(x / clamp))^2`, where `clamp` is the config's
  `squared_relu_tanh_clamp_scale`, and it cannot be composed on TT today:
  the backend has `kRelu` and `kMulScalar` but no elementwise multiply, no
  clamp and no tanh registration. Registering `kMoeRelu2` would either
  change its contract (a clamp it does not have) or push the clamp into a
  caller that cannot express it. `kClampSquareRelu` carries the scalar in its
  own signature, mirroring how `kMulScalar` carries its scalar.
- **Clamp semantics.** `tanh` is the soft clamp: the magnitude never exceeds
  `clamp`. The `relu` is applied BEFORE the square, so a negative input is
  zero rather than a positive square. The `clamp` must be finite and positive.
- **The k=10 arm reuses the existing bucket logic.** `SigmoidBiasTopKKernel`
  already computes `k_bucket = round_up(k, 16)`, selects the 16-slot bucket and
  slices the leading k of the descending order, so the padding experts are
  neither selected nor gathered. The wave adds the arm's test and, if it
  finds a defect, the smallest repair; the test asserts K distinct in-range
  ids, the same selected set as the CPU reference, and that renormalizing the
  unbiased sigmoid weights and scaling by `routed_scale` 3.16 reproduces the
  CPU row.
- **MQA is a test arm, not a kernel change, unless it finds one.** The plan's
  table already accepts 16/1 (`tenstorrent_paged.cpp:1973`) and head_dim 256
  (`d % 32`, `:1171`). NAMED NARROWING: FP8 KV is refused
  (`tenstorrent_paged.cpp:1960-1961`), so the arm is bf16 KV only, while the
  pinned reference config sets `dsa.fp8_kv_cache`.
- **MXFP4 serves through the dense bf16 GEMM.** `DequantMxfp4ToBf16` emits
  bf16, and `kMatmulBTQuantGrouped` refuses anything outside its packed
  encoding set, so no MXFP4 keep-quant path exists or is claimed.

## Upstream anchors

- NemoChonk's `params.json` field `squared_relu_tanh_clamp_scale`
  (`src/vllm/model_executor/models/nemochonk_config.cpp:210-211`).
- `moe.num_experts_per_tok` and `moe.routed_scale` 3.16
  (`nemochonk_config.cpp:218,222`; `tests/fixtures/nemochonk/params.json:47`).
- vLLM `MoeActivation.RELU2_NO_MUL` and the f32 clamp-square-store order
  documented at `include/vt/ops.h` (`MoeRelu2`).
- The MXFP4 dequant contract, `include/vllm/model_executor/model_loader/
  mxfp4_dequant.h:82-110`.

## Tests and gates

| Piece | Test | Gate |
|---|---|---|
| 1 | `kTENSTORRENT kClampSquareRelu matches the tanh-clamp reference` (values, zero, saturation, config clamp 2.5) | `test_tenstorrent_backend` |
| 2 | `kTENSTORRENT kSigmoidBiasTopK k=10 padded-bucket arm matches the CPU reference` | `test_tenstorrent_backend` |
| 3 | `kTENSTORRENT kPagedAttention NoPE MQA decode 16/1 x 256 bf16 KV matches the host MQA reference` | `test_tenstorrent_backend` |
| 4 | `kTENSTORRENT MXFP4 host-dequant weight through kMatmulBT matches the CPU dot` | `test_tenstorrent_backend` |

Build: `cmake -S . -B /tmp/nemochonk-tt-w1-build -DVLLM_CPP_TENSTORRENT=ON
-DCMAKE_PREFIX_PATH=".../lib64/cmake;.../share/cmake" -DVLLM_CPP_WITH_DIARIZATION=OFF
-DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-Wno-error=deprecated-declarations`,
then `cmake --build ... --target test_tenstorrent_backend -j 32`.

Device protocol for every run: `flock -x $HOME/gpu.lock`, `luwen reset` plus a
15 s settle, `rm -f /dev/shm/TT_UMD_LOCK.* /dev/shm/tt_device_*_memory`, a
wiped `~/.cache/tt-metal-cache/*`, source-root CWD and `taskset -c 32-63`.
Logs under `/tmp/nemochonk-tt-w1-logs/`.

Mutation: each piece's guarantee is mutated in a scratch copy and the focused
test must go red, then the tree is restored.

## Evidence

Measured 2026-12-18 on thalia's P150, `flock -x $HOME/gpu.lock`, `luwen reset`
+ 15 s, `taskset -c 32-63` (zone 32-63), runtime root
`/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium`. Logs are under
`/tmp/nemochonk-tt-w1-logs/`.

| Piece | Test | Result |
|---|---|---|
| 1 | `kClampSquareRelu` | GREEN. FIRST run was RED: the bf16 device chain was committed into an f32 destination without a widening, so the readback reinterpreted bf16 pairs as f32 (`max_abs_diff` 1.33e37, saturation slot read 6.25 where 0 belonged). Repair: the `MulScalarKernel`-style `ttnn::typecast(dev_y, FLOAT32)` when the destination is f32, plus `ttnn::square` instead of the self-multiply. |
| 1 mutation | drop the clamp multiply (`relu(dev_y)` instead of `relu(dev_y * clamp)`) | RED: `max_abs_diff` 5.25 (clamp^2 6.25 - 1.0), saturation CHECK 5.25. Restored, rerun GREEN. |
| 2 | `kSigmoidBiasTopK` k=10 | GREEN. No kernel change: `k_bucket = 16` already selects the padded bucket and slices the leading 10, so the padding experts are never gathered. The arm's first RED was the exact-set comparison (the device adds the biased score in bf16, the CPU reference sums in f32: one slot swapped at a 1-ulp difference). The test now asserts the score multisets agree within TWO bf16 ulps, K distinct in-range ids, and every weight equal to sigmoid of its own unbiased logit. |
| 2 mutation | slice the padded bucket (`k_bucket` ids instead of `k`) | RED: `tenstorrent kSigmoidBiasTopK: device returned wrong element count`. Restored, rerun GREEN. |
| 3 | NoPE MQA decode 16/1 x 256, bf16 KV | GREEN at the final 2e-3 band (`wave1-mqa-green-2e3.log`: 1 test case passed, 2 assertions), `max_abs` 5.2e-5 against the local host MQA reference. The trace shows the arm reaches the DEVICE path (`[TT-TRACE] PA calling sdpa_decode`). The band was first 0.05, which a semantic error could not move; it is now 2e-3. FP8 KV stays refused and unclaimed. |
| 3 mutation | swap the `dev_k` / `dev_v` operands of `paged_scaled_dot_product_attention_decode` | First attempt GREEN at the 0.05 band (`wave1-mqa-mutation-red.log`, 2/2 passed; the output shift is ~5.1e-3), which is why the band was tightened. At 2e-3: RED, `max_abs` 0.00511913 (`wave1-mqa-mutation-red-2e3.log`: `CHECK( 0.00511913 < 0.002 )`). Restored byte-for-byte (`cmp` against `HEAD`), rebuilt, rerun GREEN. |
| 4 | MXFP4 host-dequant -> `kMatmulBT` | GREEN, `worst abs err 0.0273438` against the independent f32 dequant dot, well inside the neighbouring bf16 envelope (0.5). No keep-quant MXFP4 path is added or claimed. |
| 4 mutation | halve the bf16 dequant emitter (`F32ToBF16(v * 0.5f)`), leaving the f32 reference intact | RED, `worst` 123.075. Restored. |
| 5 | GDP | NOT IN THIS WAVE (the plan's next item). |

The pin-lane baseline red this wave recorded is REPAIRED on `origin/main`: the
existing `kTENSTORRENT kRelu matches a host F32 reference` failure
(`max_abs_diff` 7.68e31; `ReluKernel` had the same f32-destination/bf16-shadow
widening gap this wave's piece 1 repaired) landed as `44f1d98be` on
2026-12-20, and `ISSUE-LOCAL-01MA3VX6HBM5DV0ZATE5S6EAD0` closed the same day
with the measured root cause, the sentinel probe, and the mutation proof. The
kernel now widens before `CommitDevice2D` when the destination is f32
(`ReluKernel`, `src/vt/tenstorrent/tenstorrent_ops.cpp:573-590`; the typecast
at `:587`). This paragraph replaces the OPEN standing red the first Evidence
run named; later waves gate against the repaired base.

## Risks

- The k=10 arm may find no defect (the bucket path is shared with the existing
  k=6 arm). Then the piece lands as an arm plus a mutation proof, and the spec
  says so instead of claiming a repair.
- The device tests run against a pin that this wave does not own. A failure in
  the pin's own deprecations is a build issue, not a kernel issue, and is
  reported as such.
- The MQA arm may fall back to the host-staged oracle path. The correctness
  assertion still holds; the device-path route is then recorded, not claimed.

## Stop conditions

- A device op whose semantics cannot be determined is left refused and
  recorded. Numerics are never faked.
- A test that cannot distinguish its mutation is returned as a defect of the
  test, not as a pass.
- The GDP piece stops at "not in this wave" if pieces 1-4 are not all green.

## Owed

- GDP/Householder on TT (the plan's new op), and the 3-step GDP arm.
- The DSA layers' named refusal, the model entry, MTP, the vision tower, FP8 KV,
  and MXFP4 keep-quant.
- Production wiring of `kClampSquareRelu` into the NemoChonk FFN. This wave
  registers and tests the op; the model forward that calls it is a parallel
  lane, so the op is unreached from a production entry point at this head and
  the wiring is owned by the NemoChonk forward row.

## Git integration

One pull request carrying this spec, the tests and the implementation (the
repository default; no `developer-preferences.md` exists in this clone).
