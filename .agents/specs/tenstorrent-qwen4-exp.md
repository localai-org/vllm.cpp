# Qwen4-EXP on Tenstorrent (P150) — W0: scope, op survey, refusal, wave plan

Row: `BACKEND-TENSTORRENT-QWEN4-EXP` (not yet in [the backend matrix](../backend-matrix.md);
the work is scoped under `BACKEND-TENSTORRENT` and `MODEL-MM-QWEN4-EXP`).

Issue: ISSUE-LOCAL-01M9FVZV5J4X912W7MFV06GB0C.

## Scope

W0 is a SCOPE + SURVEY + REFUSAL wave. It lands no device forward, no kernel and
no throughput number.

- The Tenstorrent arm does not exist today: no `kTENSTORRENT` branch, no TT
  kernel and no TT test is reachable from the Qwen4-EXP forward.
- W0 enumerates every op the production forward calls, records which of them
  the TT backend registers, and computes the P150 memory fit for the local
  artifacts.
- W0 wires a NAMED refusal at the production entry point, so a Tenstorrent
  queue says which arm is missing and which op it would need first, instead of
  failing inside an op lookup.
- W0 records the wave plan that the later waves execute.

NOT in W0: any device forward, any new TT kernel, any oracle token gate, any
speed measurement.

## Upstream anchors

- vLLM registers nothing for this architecture at the parity pin. The
  algorithm record is [qwen4-exp-flash-next.md](qwen4-exp-flash-next.md); its
  upstream anchors are not restated here.
- Local production entry: `src/vllm/model_executor/models/qwen4_exp_registry.cpp::ForwardQwen4ExpForConditionalGeneration`.
- Local forward: `src/vllm/model_executor/models/qwen4_exp_forward.cpp::Qwen4ExpTextModelForward`.
- The staged-TT-port pattern: [flint-tenstorrent.md](flint-tenstorrent.md).
- The TT op vocabulary: `src/vt/tenstorrent/tenstorrent_ops.cpp` (the
  `Registrar`). The Qwen4 op contracts: `include/vt/ops.h`, implementations in
  `src/vt/ops.cpp`.

## Our baseline

CPU, CUDA and ROCm arms exist. `docs/FEATURES.md:175` records prompt-dependent
generation and no accepted cross-engine comparison. The CPU tokenizer gate
against the llama.cpp oracle is EXACT (PR #3626); generation is a near-tie only.
There is no TT arm at all.

## Device and memory fit

Host `thalia` (aarch64, 128 cores, 4 NUMA nodes), one Blackhole chip,
board type `p150a`, ASIC `94712C24:111071E4`, driver TT-KMD 2.11.1-pre,
`tt-smi` 6.2.1 / pyluwen 0.9.0 / tt_umd 0.9.5. `tt-smi -ls` lists the board as
UMD chip 0 at `/dev/tenstorrent/0`.

**DRAM capacity.** `tt-smi -s` (2026-12-10, under `flock -x $HOME/gpu.lock`)
reports `board_info.dram_status = true`, `dram_speed = 16G` and
`ENABLED_GDDR = 0xff` (all eight GDDR6 interfaces enabled). It does NOT report a
capacity field. The P150a board total is **32 GiB**, the figure the flint
Tenstorrent spec and the backend matrix already use. A ttnn device open that
would read the exact allocatable total is not available in this session:
`env-tt-common.sh` puts `$TT_METAL_HOME` on `PYTHONPATH` while the package root
is `$TT_METAL_HOME/ttnn`, and with the corrected path `import ttnn` fails on the
missing `tracy` module. That is an environment gap, recorded, not a capacity
assumption.

**Checkpoint geometry**, parsed from the GGUF metadata of the smallest complete
local arm (`Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf`, read-only, no download):
41 layers, hidden 2048, 16 attention heads / 2 KV heads, key and value length
256, `full_attention_interval = 4` (10 QSA layers, 31 GDN layers), indexer
4 heads x 128, compress ratio 4, hyper-connection count 4 with lowrank 256,
PLE on 1 layer, 256 experts with 8 routed per token, context length 1,048,576.

**KV per token** (bf16): each QSA layer stores K+V = 2 x (256+256) = 1024
elements and the indexer 4 x 128 = 512, i.e. 3072 B. Ten QSA layers therefore
need **30 KiB per token**: 120 MiB at 4k, 960 MiB at 32k, 30 GiB at the full
1M. The recurrent (GDN) state is a per-layer fixed size (tens of MiB per
sequence), not per token.

**Smallest complete local arm** (the geometry above and the fit below are read
from it): `/mnt/models/unsloth-Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf`
(9,752,076,384 B, sha256 `83f6df72874c45d9340bb44a4de493a20484422035cb1c9b25cbf36d807a9a96`)
and `...-00002-of-00002.gguf` (11,520,258,240 B, sha256
`419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`), 21,272,334,624 B
together. The HuggingFace repo id and revision are NOT recorded: no download was
authorized, so the artifact is pinned here by local path, size and hash only, and
`docs/USAGE.md` is not touched until an arm is reachable.

**Weight arms**, local bytes measured with `stat`:

| Arm | Bytes | GiB | In the TT keep-quant set {Q4_K,Q5_K,Q6_K,Q8_0}? | Fits 32 GiB with KV + scratch? |
|---|---|---|---|---|
| `unsloth/…/Qwen4-35B-A3B-UD-IQ1_S-*` (2 shards) | 21,272,334,624 | 19.81 | no (IQ1_S) | weights yes (~12 GiB left), arm REFUSED by name |
| `unsloth/…/Qwen4-35B-A3B-UD-Q4_K_S-*` (2 shards) | 34,175,766,816 | 31.83 | yes | no (~0.17 GiB left; KV alone fills it at ~5.8k tokens) |
| `unsloth/…/Qwen4-35B-A3B-UD-Q4_K_M-*` (2 shards) | 35,184,587,040 | 32.77 | yes | no, exceeds the card before KV |
| `mudler/…/Qwen4-35B-A3B-APEX-I-Quality.gguf` | 35,431,401,760 | 33.00 | unknown (APEX container) | no, exceeds the card |
| bf16 arm (35B params x 2 B) | ~70,000,000,000 | ~65 | n/a | no, ~2x the card |

**Verdict.** No local arm is both (a) an encoding the TT keep-quant path
registers and (b) small enough to leave room for KV and scratch. The only arm
that fits by size, UD-IQ1_S at 19.81 GiB, is IQ1_S, which
`BACKEND-TENSTORRENT-KEEPQUANT` does not register; the smallest registered
encoding, Q4_K_S, is 31.83 GiB. Even the smallest complete arm's bf16 expansion
is ~2x the card. This is a second, independent blocker beside the missing ops,
and it decides which wave can produce a real device forward.

## Port map

The Qwen4-EXP production forward calls these ops from its own translation units
(`qwen4_exp_forward.cpp`, `qwen4_exp_qsa_block.cpp`, `qwen4_exp_ple_block.cpp`,
`qwen4_exp_moe.cpp`, `qwen4_exp_weights.cpp`). "TT" is the registration in
`tenstorrent_ops.cpp`.

| Op (`vt::`) | `OpId` | Qwen4 call site (first, non-comment) | TT | CPU arm | CUDA arm | ROCm arm |
|---|---|---|---|---|---|---|
| `MatmulBT` | `kMatmulBT` | `qwen4_exp_ple_block.cpp:510` (+8) | YES `tenstorrent_ops.cpp:2583` | `cpu_ops.cpp:4602` | `cuda_matmul.cu:1314` | shared |
| `Add` | `kAdd` | `qwen4_exp_forward.cpp:599` (+1) | YES `:2585` | `cpu_layernorm.cpp:154` | `cuda_layernorm.cu:306` | shared |
| `Embedding` | `kEmbedding` | `qwen4_exp_forward.cpp:494` (+1) | YES `:2589` | `cpu_ops.cpp:4655` | `cuda_ops.cu:4125` | shared |
| `IndexSelect` | `kIndexSelect` | `qwen4_exp_forward.cpp:512` (+2) | YES `:2624` | `cpu_ops.cpp:4723` | `cuda_gdn.cu:6726` | shared |
| `IndexCopy` | `kIndexCopy` | `qwen4_exp_qsa_block.cpp:616` | YES `:2626` | `cpu_ops.cpp:4726` | `cuda_gdn.cu:6729` | shared |
| `RmsNorm` | `kRmsNorm` | `qwen4_exp_qsa_block.cpp:632` (+2) | YES `:2608` | `cpu_ops.cpp:4612` | `cuda_ops.cu:4109` | shared |
| `RopeFromCache` | `kRopeFromCache` | `qwen4_exp_qsa_block.cpp:457` (+2) | YES `:2635` | `cpu_ops.cpp:4667` | `cuda_ops.cu:4149` | shared |
| `ReshapeAndCache` | `kReshapeAndCache` | `qwen4_exp_qsa_block.cpp:492` | YES `:2639` | `cpu_cache.cpp:320` | `cuda_cache.cu:312` | shared |
| `SigmoidGateBf16` | `kSigmoidGateBf16` | `qwen4_exp_qsa_block.cpp:819` | YES `:2675` | `cpu_ops.cpp:4785` | `cuda_glue.cu:511` | shared |
| **`Qwen4ExpGatedResidual`** | `kQwen4ExpGatedResidual` | `qwen4_exp_forward.cpp:630` (+2) | **MISSING** | `cpu_qwen4_exp.cpp:317` | `cuda_qwen4_exp.cu:557` | `rocm_qwen4_exp.hip:556` |
| **`Qwen4ExpGatedResidualWriteBack`** | `kQwen4ExpGatedResidualWriteBack` | `qwen4_exp_forward.cpp:681` (+1) | **MISSING** | `cpu_qwen4_exp.cpp:320` | `cuda_qwen4_exp.cu:560` | `rocm_qwen4_exp.hip:559` |
| **`Qwen4ExpQsaCompress`** | `kQwen4ExpQsaCompress` | `qwen4_exp_qsa_block.cpp:306` (+1) | **MISSING** | `cpu_qwen4_exp_qsa.cpp:366` | `cuda_qwen4_exp_qsa.cu:749` | `rocm_qwen4_exp_qsa.hip:642` |
| **`Qwen4ExpQsaGatherAttention`** | `kQwen4ExpQsaGatherAttention` | `qwen4_exp_qsa_block.cpp:484` (+1) | **MISSING** | `cpu_qwen4_exp_qsa.cpp:369` | `cuda_qwen4_exp_qsa.cu:752` | `rocm_qwen4_exp_qsa.hip:645` |
| **`DsaIndexerLogits`** | `kDsaIndexerLogits` | `qwen4_exp_qsa_block.cpp:391` | **MISSING** | `cpu_dsa_indexer.cpp:184` | `cuda_dsa_indexer.cu:320` | `rocm_dsa_indexer.hip:463` |
| **`DsaTopkSelect`** | `kDsaTopkSelect` | `qwen4_exp_qsa_block.cpp:403` | **MISSING** | `cpu_dsa_indexer.cpp:186` | `cuda_dsa_indexer.cu:322` | `rocm_dsa_indexer.hip:466` |
| **`AttnGateSplit`** | `kAttnGateSplit` | `qwen4_exp_qsa_block.cpp:718` | **MISSING** | `cpu_ops.cpp:4783` | `cuda_glue.cu:508` | `rocm_ops.hip:369` |
| **`MulScalar`** | `kMulScalar` | `qwen4_exp_ple_block.cpp:587` (+1) | **MISSING** | `cpu_ops.cpp:4634` | `cuda_ops.cu:4121` | `rocm_ops.hip:215` |
| **`RmsNormGroup`** | `kRmsNormGroup` | `qwen4_exp_ple_block.cpp:518` (+2) | **MISSING** | `cpu_ops.cpp:4614` | `cuda_rms_norm_group.cu:210` | `rocm_rms_norm_group.hip:220` |
| **`BatchedMatmul`** | `kBatchedMatmul` | `qwen4_exp_ple_block.cpp:549` | **MISSING** | `cpu_ops.cpp:4607` | `cuda_matmul.cu:1316` | `rocm_ops.hip:388` |
| **`Qwen4ExpPleGate`** | `kQwen4ExpPleGate` | `qwen4_exp_ple_block.cpp:560` | **MISSING** | `cpu_qwen4_exp_ple.cpp:250` | `cuda_qwen4_exp_ple.cu:374` | `rocm_qwen4_exp_ple.hip:386` |
| **`Qwen4ExpPleConv`** | `kQwen4ExpPleConv` | `qwen4_exp_ple_block.cpp:609` | **MISSING** | `cpu_qwen4_exp_ple.cpp:247` | `cuda_qwen4_exp_ple.cu:371` | `rocm_qwen4_exp_ple.hip:383` |
| **`VHeadPermute`** | `kVHeadPermute` | `qwen3_5.cpp:3928` (shared GDN block) | **MISSING** | `cpu_ops.cpp:4729` | `cuda_gdn.cu:6732` | `rocm_gdn_state.hip:380` |

Reached through shared seams, not through the Qwen4 TUs: the MoE block
(`RunMoeBlock`, `qwen3_5.cpp`) uses `Matmul`, `MatmulBT`,
`MatmulBTQuantGrouped`, `MoeSiluMul`, `MoeCombine`, `SigmoidBiasTopK`,
`CastBf16`, `CastF32`; the GDN block (`GdnBlockPaged`) uses the registered GDN
chain (`GdnPrefill`, `GdnDecode`, `GdnStateGather`, `GdnStateScatter`,
`GdnPostConv`, `CausalConv1dFwd`, `CausalConv1dUpdate`, `L2Norm`,
`RmsNormGated`, all YES on TT), plus `VHeadPermute` above. The GDN block also
reaches `GdnPackedDecode`, `GdnConvSplit` and `GdnGBeta` on branches this arm
records as not taken (`qwen4_exp_forward.h:208`) or that depend on
`GlueFuseEnabled()`; none of them is registered on TT, so the first device run
must record which branch it actually took rather than assume.

**Thirteen ops are missing on Tenstorrent** (bold rows above): twelve called
directly from the Qwen4 TUs and `VHeadPermute` through the shared GDN block. The
first one the forward reaches is `kQwen4ExpGatedResidual`
(`qwen4_exp_forward.cpp:630`), the attention hyper-connection mix, on the first
layer; a PLE op can precede it only on a layer listed in `ple_layer_ids`.

## Design (W0 refusal)

New additive TU `src/vllm/model_executor/models/qwen4_exp_tt.cpp` and header
`include/vllm/model_executor/models/qwen4_exp_tt.h`:

- `Qwen4ExpTTRequiredOps(const Qwen4ExpParams&)` returns the ordered
  `{vt::OpId, phase}` list the forward needs, in forward order, with the PLE
  group included only when the config has a PLE layer, the QSA group only when
  it has a QSA layer, and the GDN group only when it has a linear-attention
  layer. The order is the forward's, so the first miss is the first op the step
  would actually reach.
- `Qwen4ExpFirstMissingTTOp(needs, registered)` is the pure predicate the test
  drives with a synthetic registration.
- `Qwen4ExpRefuseUnlandedTenstorrent(vt::DeviceType, const Qwen4ExpParams&)` is
  called at the top of the production forward, after the `ModelAs` downcast and
  before any cache or op use. It returns immediately for every non-TT device,
  so CPU, CUDA and ROCm are byte-identical. On a TT queue it throws a message
  that names the model, the device, the first missing op (or, on a build with
  no Tenstorrent kernels linked at all, says exactly that), the row and this
  spec. No forward is faked and no op falls through to a silent host path.

## Tests

`tests/vllm/models/test_qwen4_exp_tt_w0.cpp`:

- The ordered list is the forward's order: a synthetic registration that
  registers everything except `kQwen4ExpGatedResidual` names it; one that
  registers nothing else names the first prologue op; an all-registered set
  returns null. The PLE group appears only for a config with a PLE layer.
- RED-first integration, through `ModelRegistry::Forward` on the tiny GGUF
  fixture (`tests/support/qwen4_exp_gguf_fixture.h`, loaded through the
  registry) with a `kTENSTORRENT` queue: the call must throw the NAMED refusal,
  not an unnamed op-lookup failure. Before the wiring it throws from
  `vt::GetBackend`/op resolution, which is the red. After it, the message names
  the Tenstorrent arm and this spec; when Tenstorrent kernels are linked it
  also names the first missing op.
- Mutation: deleting the call in the production forward turns the integration
  case red; reordering the list turns the ordering case red.

## Gates

- `scripts/agent-preflight.sh` (the host `dotnet` failure is the only expected
  failure), `scripts/check-agent-record.py`, the commit-style and trailer gates,
  and `python3 scripts/agent-pr-body.py --pr <N>` before merge.
- W0 has NO device run and NO measured performance or correctness number. The
  refusal test is device-free.

## Risks

- The QSA group is a fused attention chain with no TT equivalent; whether
  `kQwen4ExpQsaGatherAttention` can be composed from TT primitives or needs a
  new TT kernel is a port decision (W4).
- The memory verdict above: a real device forward needs an encoding the TT
  keep-quant path registers that also fits 32 GiB, which no local arm is today.
- The TT ttnn Python environment in this session is incomplete (`tracy`), so
  device-side measurement needs the C++ build and a working ttnn runtime.

## Wave plan

| Wave | Content | Exit |
|---|---|---|
| W0 | this spec + issue; the survey; the named refusal; the memory fit | refusal test green, no forward claimed |
| W1 | the cheap elementwise/permutation ops composed from TT primitives: `kMulScalar`, `kAttnGateSplit`, `kVHeadPermute` | op-level device-vs-CPU cases |
| W2 | the hyper-connection pair `kQwen4ExpGatedResidual` / `kQwen4ExpGatedResidualWriteBack` and `kRmsNormGroup` | op-level device-vs-CPU cases |
| W3 | the PLE group `kQwen4ExpPleGate`, `kQwen4ExpPleConv`, `kBatchedMatmul` | the PLE block on device vs the CPU golden |
| W4 | the QSA group `kQwen4ExpQsaCompress`, `kDsaIndexerLogits`, `kDsaTopkSelect`, `kQwen4ExpQsaGatherAttention` | one QSA block on device vs the CPU golden; NEEDS_DECISION if a new kernel is unavoidable |
| W5 | one full decoder layer (GDN or QSA) on device | device-vs-CPU layer golden; the memory gate on a fitting artifact |
| W6 | the full forward and the token gate | token-exact vs the CPU arm; the llama.cpp oracle only where it is exact |

## Stop conditions

- Return NEEDS_DECISION if a wave needs a new shared seam or a kernel that does
  not exist (the QSA gather attention is the likely one).
- Return NEEDS_CONTEXT if the TT build or the device cannot run.
- Never claim a forward that was not run, and never report a token or speed
  number from a path that did not execute.

## Outcome (W0)

- The survey found 23 ops called directly from the Qwen4 TUs, 12 of them
  unregistered on Tenstorrent, plus `VHeadPermute` reached through the shared
  GDN block: **13 missing**. The full table is above.
- The refusal landed at the top of
  `ForwardQwen4ExpForConditionalGeneration`, after the `ModelAs` downcast and
  before any cache or op. It is a no-op for CPU, CUDA and ROCm.
- `test_qwen4_exp_tt_w0`: 4 cases, 411 assertions, green.
- Mutation 1 (fresh reviewer's shape): deleting the production call rebuilds
  clean and turns the registry case red -- 3 failed assertions at
  `tests/vllm/models/test_qwen4_exp_tt_w0.cpp:170-173` (none of the named-arm,
  spec-path or no-kernels text is present). Restored byte-for-byte, green again.
- Mutation 2: moving the hyper-connection mix ahead of the PLE group rebuilds
  clean and turns the ordering case red -- `CHECK( conv < gated )` reported
  `7 < 2`. Restored, green.
- Memory verdict: no local arm is both a TT-registered encoding and small
  enough. The IQ1_S arm that fits is refused by name; the Q4_K_S arm that is
  registered is 31.83 GiB.
- The device was reached only for `tt-smi` telemetry under
  `flock -x $HOME/gpu.lock`; no model ran, and no token or speed number is
  reported.

## Owed

- The Tenstorrent arm itself (all six waves above).
- `docs/USAGE.md` weight pins for the arm, once one is reachable; the local
  IQ1_S pin is in this spec by path, size and sha256.
- A TT keep-quant encoding for the arms that actually fit (IQ1_S / IQ2_XXS), or
  a decision that the port waits for a smaller registered-encoding artifact:
  the memory verdict above is the blocker.
- The row itself: `BACKEND-TENSTORRENT-QWEN4-EXP` is not in the backend matrix.
- ISSUE-LOCAL-01M9FVZV5J4X912W7MFV06GB0C owns the arm and is listed here as its
  single `_owed` spec.
