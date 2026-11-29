# SPEC — `NEW-CANDIDATE-PORTS` W2 (inkling2_loop): Tenstorrent P150 forward from resident quantized weights

- Owning row: `NEW-CANDIDATE-PORTS`. Issue: ISSUE-LOCAL-01M8JV2Y5910VH8CHBW6Z3HPWA.
- Worktree `/tmp/inkling2-w2-spec`, branch `row/NEW-CANDIDATE-PORTS-inkling2-w2`, base `ee9c3de77`.
- Kind: SPEC DRAFT ONLY. No implementation, no device runs, no GPU work, no push from this unit.
- The row is verified, not invented: W0 (`inkling2-loop-w0-gguf-types-and-parser.md`) owns the reader/parser,
  W1 (`inkling2-loop-w1-cpu-forward-and-token-gate.md`, in `/tmp/inkling2-w1` at `c85b908ac`) owns the CPU
  forward and explicitly defers "the Tenstorrent arm (W2)" to this spec.
- Per `porting-a-model.md` §0, ask the developer before implementation whether spec and implementation ship in
  one PR. Recommendation: one PR, so the gates and the code they bind are reviewed together.

## Trigger / problem

W1 is census-complete and bit-proven on CPU against llama.cpp `abca69200` for the pinned mainline-layout
GGUFs (`Inkling-2-Mini-UD-Q4_K_M`, `Inkling-2-Mini-UD-Q8_K_XL`). No `inkling2_loop` Tenstorrent arm exists:
a P150 cannot generate a token from either artifact. W2 must make the same graph run on one P150 with the
weights RESIDENT in quantized form and dequantized on device at the point of use, not staged to bf16 as a
whole-model shortcut. The correctness denominator is the W1 per-op census and its token-exact golden; a
faster forward that drifts from that table is not a pass.

## Anchors

- **CPU contract to mirror**: `/tmp/inkling2-w1/.agents/specs/inkling2-loop-w1-cpu-forward-and-token-gate.md`
  (architecture map, F32 buffer rule, packed 48-slot cache amendment, mmla projection tier).
- **Per-op denominator**: `/tmp/inkling2-w1/docs/bench-evidence/new-candidate-inkling2-w1-20261125/focused.log`
  (static op audit and the layer-0 f32 diff tap table). W1's first-bad-op history is part of the bar, not
  a tolerance to renegotiate.
- **Runnable oracle**: `ggml-org/llama.cpp::src/models/inkling2.cpp` per-layer graph (`:290-438`) and
  `src/models/inkling2-loop.cpp::inkling2_loop` loop (`:78-120`) at `abca6920035ed77c1d80eaf23d066e9d3a7c5b23`
  (W1's evidence `oracle-revision.txt`). Golden:
  `tests/parity/goldens/inkling2_loop_gguf_q4km/llamacpp-abca69200.json`, 128 greedy tokens (W1 evidence
  path; absent at this draft's base `ee9c3de77` because W1 has not landed yet — the implementer re-reads
  W1's head and reports drift).
- **TT plugin oracle pin** (secondary, registry `AGENTS.md:287-289`, file `.agents/oracles/vllm-tt-plugin.md`):
  `pin = 6a3482a660bd31b51b49b5079e7050d58a453b05`, `pin_label = main HEAD, 2026-11-24`,
  `gateable = no`, evidence `#3261`. Scope: TT-prefixed architectures from HF weights; explicitly NOT a
  GGUF decode reference. It denominates device architecture behavior where it serves; it does not replace
  the llama.cpp token gate. The `gateable = no` field is a stop condition, not a footnote (below).
- **P150 bring-up template**: `src/vllm/model_executor/models/kolibri1_tt_forward.cpp::ForwardKolibri1TTResidentForward`
  (`:454`), `kolibri1_tt.h::PlanKolibri1TTStaging` (`:96`), `dense_attn::ResidentWeight` (`:343`);
  registration `kolibri1_registry.cpp::REGISTER_VLLM_MODEL` (`:489`); decode capture
  `tenstorrent_capture.cpp::end_trace_capture` (`:88,125`).
- Survey source for the op map below: `/tmp/inkling2-w2-research/REPORT.md` (session-local, not committed).
  Anchors are `file:line` into `/tmp/inkling2-w1` at `c85b908ac`; the implementer re-reads each before use.

## Scope — IN

1. A device-agnostic `REGISTER_VLLM_MODEL` entry for `inkling2_loop`, with `kCPU` → the proven W1 forward,
   `kTENSTORRENT` → a new device-resident forward, and a named refusal for every other device — the
   kolibri1 registration pattern. AUTO selection stays CPU unless the developer approves an arch-allowlist
   change (`platforms/tenstorrent.cpp::TenstorrentPlatform::supports_model_architecture:64-68`); it is not
   silently widened here.
2. The P150 forward: all 24 layers, three passes over looped layers 6-17, 48 slot-indexed caches, AttnRes
   bank mix, controller with `tanh` forget/gain, norms, L2-clipped Q, input-dependent short conv, relative
   bias by distance, sinks, `tau` scaling, gated output, `wo`, post conv, residual rule, routed top-8 MoE
   with f32 router bias and SiTU, f32 lm_head with softcap tanh, greedy sampling — op by op against the W1
   census below.
3. Weight residency: planner computes dtype/bytes per tensor and refuses a plan over the P150's 32 GiB;
   quantized weights stay resident and dequantize on device at use. Byte-verify the mainline-layout
   Q4_K_M before assuming residency parity; the NVFP4 expert sidecar decode
   (`ggml/src/ggml-cpu/quants.c:592-615 @ abca69200`) is part of the same artifact and must be served or
   named owed with a reason. GGUF k-quant arms (`UD-Q4_K_M` first, `UD-Q8_K_XL` second) are standing
   requirements from `porting-a-model.md` §2; the root fork-layout arms stay refused by name as in W1.
4. Cache/slot spec: per-slot KV and conv state under the W1 packed layout (one attention cache owned by
   layer 0, one recurrent state owned by layer 1, disjoint `physical_layer*passes + pass` offsets), plus
   the forward-local block bank. No slot aliasing; trace capture must not churn slot allocation.
5. Shared seams: `vt::FusedChain` for fusion candidates, `layers::MlpGateUpMethodBase` /
   `vt::MergedGemmGroup` for MoE projections, `ModelRegistry::Forward` as the entry. The attention block
   remains a tracked model-local exception exactly as W1 records it; any further exception must be named.
6. A device-gated token-exact test against the llama.cpp golden, with the kolibri1 skip pattern
   (device-presence guard, env var, loud `[SKIP]`), plus per-op gates that carry W1's bit/ULP expectations.

## Op-by-op census — correctness denominator

| W1 op (graph order) | Nearest TT anchor | Verdict | Bar carried from W1 |
|---|---|---|---|
| AttnRes mix (bank×query, 1/3 heads) | `FusedChainKernel` `tenstorrent_ops.cpp:1139`, `AddKernel` `:504`, `MatmulBTKernel` `:140` | NEW composition | bit/ULP of the normalized-source order, eps 1e-6, 1/sqrt(D) scale |
| Loop controller, `tanh` forget/gain | `GdnDecodeKernel` `tenstorrent_gdn.cpp:738`, `SigmoidGateBf16Kernel` `ops.cpp:1657` | NEW; `tanh` only host `paged.cpp:2173` | F32 controller tensors, per-stream state equality |
| RMS norms | `RmsNormKernel` `ops.cpp:767`, `RmsNormGatedKernel` `gdn.cpp:1377` | existing (rank-2 for `kRmsNorm`) | W1 f32 norm tolerance, no gamma for V RMS |
| L2-clipped Q | `L2NormKernel` `gdn.cpp:1348` | existing | W1 `q` tap (rel 0.0067 at layer 0) |
| Short conv, recurrent state | `CausalConv1dFwdKernel` `gdn.cpp:1608`, `...UpdateKernel` `:2398`, `SpecUpdate` `:2786`, `GdnState*` `:1112,:1195` | NEW for input-dependent taps | snapshot-before-conv invariant (W1 in-place bug), f32 history |
| Relative bias by distance | `IndexSelectKernel` `ops.cpp:1567`, `DFlashGroupedConvKernel` `:1424` | NEW | feature index `h*n_rel+rel`, bias `[extent, n_rel]` |
| Sinks | `kPagedAttention` host fallback `paged.cpp:1981-1988` | existing HOST-ONLY; device SDPA falls through `:1933-1937` | W1 sink tap (rel 0.0005); host fallback allowed only with measured cost |
| `tau = 1+α·log(…)` | none | NEW scalar/host math | W1 algebra on full layers only |
| Gated output | `SigmoidGateBf16Kernel` `ops.cpp:1657`, `MoeSiluMulKernel` `:1222` | NEW exact SiTU | W1 `att_raw` tap (after GQA fix rel 1.59) |
| `wo` / projections | `MatmulKernel` `ops.cpp:103`, `MatmulBTKernel` `:140`, `FusedChainKernel` `:1139` | existing | W1 mmla tier for nrc>=2, generic for nrc==1; no FMA drift |
| Post conv | `GdnPostConvKernel` `gdn.cpp:18`, `CausalConv1d*` above | NEW for input-dependent taps | W1 `wo_raw` tap (after conv fix rel 1.2) |
| Residual push/add | `AddKernel` `ops.cpp:504` | existing | exact bank push vs add rule |
| Routed MoE top-8, f32 router bias | `SigmoidBiasTopKKernel` `ops.cpp:2496`, `MoeCombineKernel` `:1256` | existing | W1 `moe` tap (rel 1.82), f32 logits/bias/weights, i32 indices |
| SiTU activation | `SiluAndMulKernel` `ops.cpp:1183`, `MoeSiluMulKernel` `:1222` | NEW — no `SiTU` symbol in tree | W1 activation formula exactly |
| f32 lm_head + softcap tanh | `MatmulBT` `:140` + `F32AccKernelConfig` `:62`, `CastF32Kernel` `:1342`; tanh host `paged.cpp:2173` | matmul existing, softcap NEW on device | W1 f32 unembedding and near-tie class (`tt-matmul-noise` evidence) |
| Greedy sampling | `GreedyArgmaxKernel` `ops.cpp:2369` | existing | token-exact golden |
| Embed / cache fill | `EmbeddingKernel` `ops.cpp:577`, `ReshapeAndCacheKernel` `paged.cpp:1033` | existing | W1 cache row == computed K/V exactly |

Where W1 proved bit-identity the device arm must reproduce those bits; where W1 recorded a ULP/numeric
band the device arm must stay inside that same band. No tolerance is relaxed to accommodate a device
shortcut, and no distributional gate substitutes for token exactness.

## Design decisions and risks

- **Dequant on device, not a whole-model bf16 stage.** Resident quantized weights are the capability;
  dequantizing everything to bf16 at load is the kolibri1 compute model and is explicitly NOT W2's contract.
  Any per-op exception (host-only sink, host softcap, scalar tau) carries its measured cost in the Outcome.
- **DRAM↔DRAM traffic.** 16.6 GB weights, 48 slot KV/conv states and the block bank must fit 32 GiB;
  repeated quantized→bf16 round trips between DRAM and the device are the failure mode. The planner refuses
  an over-budget plan before any allocation; per-op residency is recorded with bytes and reuse count.
- **Keepquant interaction.** `VT_TT_KEEPQUANT_INT8DOT=1` / `INT8DOT=1` and the row-packed Q4_K/Q5_K/Q6_K/Q8_K
  evidence (`tt-staging-footprint README:8-20`) constrain the resident layout. Reuse the proven keepquant
  path where it exists; a new dequant site must not silently reintroduce an FMA-order drift into the W1
  kernel census.
- **The TT oracle is not gateable.** `.agents/oracles/vllm-tt-plugin.md` records `gateable = no`, owed to
  #3261, from HF weights only. It may denominate architecture behavior by source read; it cannot certify a
  GGUF token gate. The llama.cpp `abca69200` golden is the correctness bar.
- **bf16 grid hazard.** `ops.cpp:55-61` upcasts bf16→f32 on commit (per-element error up to ~5, enough to
  flip an argmax). Router and lm_head must request f32 output via `F32AccKernelConfig` (`:62`), as the
  kolibri1 f32-router fix does. No dtype may be wider than W1's contract: a token-exact gate cannot see a
  wider buffer, so each F32 buffer keeps its one-line AGENTS.md reason beside the declaration.
- **Runtime confirmation.** Resolve the engine's config and the selected device path at runtime from the
  pinned artifact before claiming an op ran; source reading alone establishes candidates only.
- **GGUF is a separate translation unit** (`porting-a-model.md` §2). W2 adds a TT path beside the W1 GGUF
  weights arm, not inside it; `docs/USAGE.md` keeps the pinned repo/revision/sha256 rows.

## Tests and gates

1. RED-first per novel mechanism: a hermetic unit gate against an independent reference, then the mutation
   proof (break the guarantee, watch it red, restore byte-for-byte, re-run green). Record the mutations.
2. Per-op table gate: each row above compares against the W1/llama.cpp tap values with the carried bit/ULP
   bar; a NEW kernel is not accepted on "looks equivalent" grounds.
3. Token gate: 128 greedy tokens against `llamacpp-abca69200.json`, identical artifact, prompts, token
   count and sampling; device-presence guard and env var with loud `[SKIP]` (kolibri1 pattern). No partial
   or distributional acceptance.
4. Residency/planner gate: byte-verify resident Q4_K_M, per-tensor dtype/bytes census, and refusal over
   32 GiB with no allocation attempted.
5. Fidelity gate: no wider dtype than W1 on any buffer reached by the device path; each F32 deviation named.
6. Focused gate log and full staged preflight; evidence under `docs/bench-evidence/new-candidate-inkling2-w2-<date>/`.

## Stop conditions

- `gateable = no` on `.agents/oracles/vllm-tt-plugin.md` stops any wave that would claim TT-plugin parity;
  re-open #3261 and measure gateability first. The llama.cpp gate is unaffected.
- Stop with NEEDS_CONTEXT if llama.cpp `abca69200` or the W1 per-op evidence drifts, or if a cited symbol
  is absent at the implementer's re-read.
- Stop with NEEDS_DECISION if a per-op bit/ULP bar cannot be met without changing a W1-proven CPU kernel,
  if the 32 GiB budget cannot hold the resident weights + 48 slots + bank, or if the only available device
  path is whole-model bf16 dequant.
- No implementation, device runs, GPU work or push from this spec-only unit.

## Owed

- Expert streaming: the per-slot routed-expert slices are NOT streamed in this wave. Owning rows
  `ENG-EXPERT-STREAM` (`specs/expert-streaming.md`) and `ENG-EXPERT-STREAM-DEVICE`
  (`specs/expert-stream-device-slots.md`); name which of their waves this arm would need.
- vLLM parity-pin advance past PR #69028 (`inkling2-vllm-pin-advance.md`), still owed and CPU-only-host
  gated (`gateable = no`).
- TT-plugin gateability (#3261), batched decode, `is_varloop` serving overrides, shared-KV variant,
  DSpark and MTP heads, vision tower, HF safetensors loading, root fork-layout GGUF arms.
- Shared-KV / attention-seam exception remains the W1 model-local block; extending `dense_attn::AttnBlock`
  is a separate decision.

## Git integration

One PR carrying spec and implementation is recommended; the developer's answer to the `porting-a-model.md` §0
question is recorded before implementation. Push `row/NEW-CANDIDATE-PORTS-inkling2-w2` to `mine`, PR against
`localai-org/vllm.cpp:main`; the developer merges. This unit pushes nothing.
