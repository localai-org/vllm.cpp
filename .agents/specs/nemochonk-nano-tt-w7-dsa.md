# NemoChonk TT W7: the DSA indexer and sparse MQA — CPU-first, device gates queued

Row `NEW-CANDIDATE-PORTS`. This wave's issue is
`ISSUE-LOCAL-01MAV792681SC19NE742PQRC1T`. The W6 issue
`ISSUE-LOCAL-01MASV05W0Y4ZMSQPRD3NG4ZNZ` carries the dated W7-scoped pointer;
the W5 issue `ISSUE-LOCAL-01MAMMCQYSKN9T6MZR1QKP1B09`, the W4 issue
`ISSUE-LOCAL-01MAK08TZ29YB9WWFA6PJFCCQP` and the census issue
`ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN` are the earlier evidence; the loader
serve half stays owned by `ISSUE-LOCAL-01MA7KVDZ02818NQF353P7S424`. Base
`d2da6120a` (`origin/main`, which carries the landed W1-W5 waves). Branch
`row/NEW-CANDIDATE-PORTS-nemochonk-tt-w7-dsa`, worktree `/tmp/nk-w7`.

**Device constraint governing this spec: the P150 (card 0) is held by another
session's work for a while. Every gate below is CPU-FIRST — runnable now on a
CPU-only host — and the device gates are QUEUED for the next card window. No
device run is an immediate step of this wave.**

## Scope

W1-W6 refuse every DSA sublayer by name on both arms: the forward's
`NemoChonkRefuseDsa` (`nemochonk_forward.cpp:442-447`, fired in the block loop
at `:597`) and the reader's whole-block skip
(`nemochonk_weights.cpp:214-222` — every tensor under a non-`linear_attention`
block is classified, COUNTED against the W0 census, and never read). Both arms
stop at sublayer 5, the first `*` in the published schedule, so the
real-weights token gate (the W5 `## Owed` capstone) has never produced a token.
W6's `## Owed` names DSA as the next wave.

### The census verification (the wave's first work item — DONE, CPU-only, 2026-12-27)

W6's records say the 8 DSA blocks are "skip-accounted EMPTY". The scan
(`.agents/evidence/nemochonk-tt-w7-census-20261227/`, read-only safetensors
header scan over the pinned artifact, 60,861 tensors, no values read) answers
what that means:

- **A DSA block is not empty; its emptiness is a reader policy.** Each of the
  8 DSA sublayers (megatron indices 5, 12, 21, 30, 39, 48, 57, 64) carries 16
  attention tensors (128 total) that `nemochonk_weights.cpp:219-222` declines,
  so the block's HOST STORE is legitimately empty.
- Per DSA sublayer: 8 indexer tensors — `attention.indexer.k_norm.{weight,bias}`
  BF16 [128], `q_input_norm.{weight,bias}` BF16 [3072], `weights_proj.weight`
  BF16 [4, 3072], `wk.weight` BF16 [128, 3072], `wq_b.weight` BF16 [512, 3072],
  `wq_b.qscale_weight` F32 [512, 96] — the W0 census row "DSA indexer tensors
  64 == 8 x 8"; plus 4 MQA weights + 4 F32 qscale sidecars — `wq` BF16
  [4096, 3072] + F32 [4096, 96], `wk`/`wv` BF16 [256, 3072] + F32 [256, 96],
  `wo` BF16 [3072, 4096] + F32 [3072, 128] — the W0 row "attention qscale
  (DSA only) 32 == 8 x 4", with the weights joining the "160 == 40 x 4" row
  alongside the GDP layers'. Each DSA sublayer also carries its full MoE FFN
  inventory (2,048 expert tensors, gate, router_biases, shared/routed-latent/
  shortcut members), all inside the whole-block skip.
- The 8 off-census `attention.indexer.*` tensors live on `mtp_layers.0` (the
  MTP draft's own DSA indexer, incl. one qscale). They belong to the refused
  `kMtp` class, not the trunk DSA census; the per-class counts reconcile
  exactly once excluded. The un-skip below must NOT absorb them.
- **So the refusal is about compute AND data.** DSA support must LOAD the 16
  attention tensors per DSA sublayer (plus the block's MoE inventory for its
  FFN stage) and must COMPUTE the indexer score + top-k + the sparse MQA over
  the selected positions. Both halves are in scope; neither exists today.

IN (each gated separately):

1. The reader un-skip: DSA blocks load (16 attention tensors; the MoE stage
   rides the W6 deferred mechanism), census stays zero-unaccounted, the skip
   counts move by exactly the un-skipped names, the W0 equality is preserved
   class-for-class.
2. The CPU arm's DSA mixer: indexer + top-k + sparse MQA mirroring the fork's
   non-FP8 branch (below), in `nemochonk_forward.cpp` behind the same block
   dispatch, replacing the `:597` refusal on the CPU row only.
3. The TT arm's DSA composition: score/selection staged per the in-tree host
   selection pattern, the consumer restricted reads per the gather-attention
   pattern — the device gates for it are QUEUED, not run in this window.
4. The refusal narrowing, staged with the arms: the CPU refusal lifts when
   work item 2 gates green; the TT refusal narrows to the not-yet-gated parts
   only if its queued gates have not run — a config that reaches a TT DSA
   block before the device gates run still refuses BY NAME with the same
   message contract.

OUT (named, so they are not discovered later): the FP8-indexer arm and the
FP8-KV-cache arm (both `true` at the pin — the fork SERVES them; owed below),
MTP (whose draft layer carries its own DSA indexer — the `mtp_layers.0` 8
tensors stay `kMtp`-skipped), FP8 KV, MXFP4 keep-quant, the mxfp8-requant Owed
item (W6), the vision tower, GGUF k-quants, the engine serve half, any
throughput claim.

## Upstream chain

Primary reference: the Mistral vLLM fork
`mistral/Mistral5-NemoChonk-Preview` @
`16916ca8d880553d3fa46e40715654c1b6d2f2c3`
(`.agents/oracles/mistral5-vllm-fork.md`), read from `/tmp/nemochonk-fork` at
that head (re-verified this session; head prints `16916ca8`). Every cite below
was read in full at that head for this spec.

- `vllm/models/mistral/mistral_large5/nvidia/model.py:526-529`: the mixer
  dispatch — `MistralGDPAttention` takes `(positions, normed,
  qkv_gate_input=linear_input)`; EVERYTHING ELSE is `MistralSparseMQAAttention`
  taking `(linear_input, normed_hidden_states=normed)`: the pre-norm stream
  feeds qkv, the NORMED stream feeds the indexer.
- `nvidia/indexer.py:570-632` `MistralLarge5Indexer.__init__`:
  `n_heads = index_n_heads` (4), `head_dim = index_head_dim` (128),
  `topk_tokens = index_topk` (2048), `is_fp8 = dsa_fp8_indexer` defaulting
  TRUE (`:588`), `weights_scale = head_dim**-0.5 * n_heads**-0.5` (`:625`);
  `q_input_norm = LayerNorm(3072, eps=1e-6)` (`:608` — mean-subtracted,
  BIASED: a LayerNorm, not the trunk RMSNorm), `wq_b` 3072 -> 4 x 128 =
  512 (`:609-615`), `wk_weights_proj` 3072 -> [head_dim=128, n_heads=4]
  MERGED (`:616-623`; the checkpoint consolidates it as the two tensors
  `wk.weight` [128, 3072] and `weights_proj.weight` [4, 3072]),
  `k_norm = LayerNorm(128, eps=1e-6)` (`:624`).
- `indexer.py:657-704` the indexer forward: `q_input_norm` -> `wq_b` ->
  `view(-1, n_heads, head_dim)` (`:658-660`); `wk_weights_proj` split into
  index-k [128] and per-head weights [4] (`:661-662`); the NON-FP8 branch —
  the branch this wave mirrors — is `k = k_norm(k)` (`:685`), `weights *=
  weights_scale` (`:692`), `indexer_op(hidden, q, k, weights)` (`:693`); the
  FP8 branch quantizes q per-token-group of 128 with UE8M0 scales and folds
  the scale into the weights (`:695-704`); the fused-CUDA path additionally
  writes LayerNormed+FP8 K rows of `head_dim + head_dim//128*4` uint8 into the
  self-addressed cache (`:463`, `:664-683`); the cache row is bf16
  `head_dim` wide when not fp8 (`indexer_cache_row`, `:459-464`).
- `csrc/cpu/sgl-kernels/paged_mqa_logits.cpp:118-126` the SCORE: per-head dot CLAMPED TO ZERO before the weight multiply (`dot = std::max(dot, 0.0f)`, :121-123) — a ReLU, corrected 2026-12-27 (the first draft of this spec denied it; three independent surfaces corroborate: DSv3.2's official fp8_index kernel `T.max(logits,0) * q_scale`, the fork's SM100 fused port `s + |s|` == 2*relu at fused_mqa_topk/common.cuh:112-120, and the fork's deep_gemm.py:707-708 "exact since relu commutes with a positive scale")
  anywhere: `score_sum = Σ_h dot(q[t,h,:], k[s,:]) * weight[t,h]`, then
  `logits[t,s] = score_sum * k_scale[s]` (the k_scale term is the FP8 K-cache
  row's scale; in the mirrored non-FP8 branch there is no k_scale).
- `csrc/cpu/sgl-kernels/topk.cpp:650-652,671-690`: the fork's CPU top-k is a
  min-heap over the row tail, hardcoded `kC4Topk = 512`; ties compare
  `lhs.index > rhs.index` on equal scores — the LOWER index survives.
- `vllm/model_executor/layers/sparse_attn_indexer.py:1701-1703`: the fork's
  CPU indexer path ASSERTS `topk_tokens == 512`; the k=2048 the pinned
  checkpoint declares is served on CUDA. The CUDA path is the behavioral
  reference for k=2048; the CPU-path 512 is a harness limit, not a model
  constant.
- `nvidia/sparse_mqa.py:1-19` the consumer contract: the indexer writes
  request-relative token positions into `layer.topk_indices_buffer`
  (`[tokens, topk]` int32, -1 padded); each token's K and V live as one
  `[K | V]` row of an ordinary paged cache; scores use the K half of the
  SELECTED rows and the output is the softmax-weighted sum of the V halves;
  `fp8_ds_mla` rows are 528 bytes with per-128 power-of-two scales (the owed
  FP8-KV arm).
- `sparse_mqa.py:718-813` `MistralSparseMQAAttention`: `qkv_proj` (`:740-749`),
  `scaling = head_dim**-0.5` with the top-level `head_dim` 256 (`:737, :757`),
  `o_proj` (`:759-767`), the indexer on the normed hidden (`:803-810`), the
  backend attention over the selected set (`:780-794`). Shapes from the
  checkpoint: `wq` [4096, 3072] = 16 query heads x 256; `wk`/`wv` [256, 3072]
  = ONE shared KV head x 256 (MQA); `wo` [3072, 4096] = 16 x 256.
- `vllm/transformers_utils/configs/mistral.py:911-916` the remap:
  `index_topk = int(dsa["topk"])` (2048), `index_n_heads` (4),
  `index_head_dim` (128), `dsa_fp8_indexer` default true,
  `index_kv_dtype = "fp8"`; `:618-634` the `dsa.sharing` expansion (72 entries,
  `full` exactly at the 8 DSA positions — the W0 census relation).

Prior art OUTSIDE the tree: rapidtt (`~/Sources/rapidtt`) serves this model.
`docs/engine.md:168`: the indexer projection chain runs FP32 on the SFPU and
the Q·K dots on the matrix engine over MXFP4 inputs (exact); matrix-engine
projections drop the FP32-reference top-k agreement to 499/512 worst-case,
FP32 projections hold 510+/512 (measured). `docs/engine.md:245`: the TT FPU
truncates inputs to 11 bits and aligns-then-rounds each 8-product group, so a
single sum drifts ~3-5e-4 — WHICH CHANGES WHICH ITEMS A TOP-K SELECTS; the
score chain must stay on the FP32 SFPU (or the host) on this substrate.
`engine.md:187` confirms their serving choice `topk = 512` — rapidtt's choice,
not the checkpoint's. Numerics stay fork-mirrored; their ADR-0008 near-tie
divergences would be defects under our bar.

In-tree prior art (verified at base `d2da6120a`):

- `include/vt/ops.h:146-147` `kDsaIndexerLogits` / `kDsaTopkSelect`; `:672-674`
  the logits op computes `sum_h fold[t,h] * ReLU(dot(q[t,h,:], k[s,:]))` over a
  one-key-head MQA cache with per-query `[win_start, win_end)` windows; `:673`
  `kDsaTopkSelect` is all-select-below-k / ties-to-the-lower-index /
  ASCENDING-emission. `ops.h:2239-2255` `DsaIndexerLogitsArgs` carries
  `softmax_scale`, `n_head_scale` and the optional `q_scale`; the unquantized
  arm is what the dots3-note arms run.
  `src/vt/cpu/cpu_dsa_indexer.cpp:74-86` the CPU kernels, registered at
  `:184-185`.
- **The seam does not yet express ML5's score.** `kDsaIndexerLogits` bakes a
  ReLU into the per-head dots (`ops.h:673`); ML5 multiplies the RAW dot by the
  weight (`paged_mqa_logits.cpp:118-126`). Per AGENTS.md "Shared seams" the
  wave's first draft EXTENDED the op with a score-activation mode, on the
  mistaken reading that ML5 multiplies the raw dot. The fork's own code
  clamps to zero (ReLU) at paged_mqa_logits.cpp:121-123 — NemoChonk's
  score IS the ReLU form, so the in-tree op needs NO extension and the
  extension is DROPPED (correction 2026-12-27).
  NemoChonk-private scorer would be the parallel path AGENTS.md forbids; the
  fork's own code clamps to zero (ReLU) at paged_mqa_logits.cpp:121-123 —
  NemoChonk's score IS the ReLU form, so the in-tree op needs NO extension and
  the extension is DROPPED (correction 2026-12-27).
- `src/vt/tenstorrent/tenstorrent_ops.cpp:4020-4046` the TT `kDsaTopkSelect`
  arm is the HOST SELECTION (the device logits are read back once and the
  registered CPU reference decides — the only device top-k at this pin is bf16
  and tie-unspecified; "a device selection is OWED, not silently claimed"),
  registered at `:4476-4479`; the same pattern stages TT
  `kDsaIndexerLogits`. `kMoeRouterTopK` takes the same host selection for the
  same reason (`:4048-4060`) — the W5b MoE-router precedent. `kLayerNorm` IS
  registered on TT (`:4404-4405`), which serves the indexer's two LayerNorms;
  `ops.h:278` and `:1192` the biased LayerNorm contract.
- `src/vt/tenstorrent/tenstorrent_ops.cpp:4077-4090` TT
  `kQwen4ExpQsaGatherAttention`: dense attention over ONLY the gathered rows —
  the device runs the ADDRESS GATHER (one `ttnn::embedding` over the flattened
  cache) so D2H traffic is proportional to the attended set, never kv_len
  (llama.cpp #27739: a sparse MASK over a dense cache costs what dense
  attention costs). `kPagedAttention` is registered on TT at `:4484` with its
  implementation in `src/vt/tenstorrent/tenstorrent_paged.cpp` — the KV-read
  path the sparse MQA consumer restricts.
- The W4 TT arm (`nemochonk_tt_forward.cpp`, the `nemochonk_registry.cpp:106`
  dispatch) is the composition home; the W1 MQA decode arm stays a mechanism
  arm and does not serve DSA (W4 `## Scope` OUT).
- The W6 branch (`83da8a603`, unmerged) carries the DSA-refusal-before-read
  ordering fix (`5fbd24a20`), the per-layer deferred experts, and the W6 issue
  file this branch copies. Merge dependency, below.

## Our baseline

The W6 records (branch `row/NEW-CANDIDATE-PORTS-nemochonk-tt-w6-stream`) are
the starting point: `test_nemochonk_tt` 3 cases 50|50 token-exact synthetic;
realckpt case 1 77|77 with the opt-in load-through leg RUNNING (59.8 s, peak
26.57 GB, census 60,861 with deferred = 20,480 and the 8 DSA-MoE sublayers
skip-accounted whole, zero unaccounted); FULL `test_tenstorrent_backend`
146|143+3 dispositioned; canaries w1 55|55, w2 188|188, w3 48|48;
`test_nemochonk` 238|238, `test_model_registry` 1299|1299,
`test_nemochonk_forward` 59434|59434. Standing items inherited: the
full-suite rule (no regression vs base, the dispositioned set is the only
allowed failures), the W2 `kGdpDeltaRule` q/k host-normalization adaptation,
the staged host carriers (wide-residual scalars, decay/beta, o_norm group RMS,
router post-processing), and the CPU arm's `RoundVec` rounding points as part
of every oracle (`nemochonk_forward.cpp:40` and its block-loop call sites).

## Port map

1. `src/vllm/model_executor/models/nemochonk_weights.cpp`: the un-skip. A DSA
   block's 16 attention tensors load through the existing BF16 + F32-qscale
   dense arm (W6 discovery 1's decode-by-own-dtype reader); its MoE inventory
   joins the deferred bucket the W6 mechanism already carries. The census
   invariant (`loaded + Deferred() + Skipped() == tensor count`) is preserved;
   the DSA skip buckets move by exactly the un-skipped names.
2. `include/vt/ops.h` + `src/vt/cpu/cpu_dsa_indexer.cpp`: the
   `kDsaIndexerLogits` as-is (the baked ReLU is NemoChonk's form)
   in `DsaIndexerLogitsArgs` and both kernels. NO new OpId. NO change to any
   existing call site's behavior.
3. `src/vllm/model_executor/models/nemochonk_forward.cpp`: the CPU DSA mixer —
   LayerNorm(3072) -> wq_b -> per-head q; wk -> index-k -> LayerNorm(128);
   weights_proj -> per-head weights x `weights_scale`; `kDsaIndexerLogits`
   over the causal window; `kDsaTopkSelect` at k=2048; gather the
   selected positions' K|V rows; softmax at 256^-0.5 over the selected set;
   V-weighted sum; wo. Indexer reads the NORMED stream (`model.py:526-529`);
   the block's rounding points mirror the CPU arm's `RoundVec` table.
4. `src/vllm/model_executor/models/nemochonk_tt_forward.cpp`: the TT DSA
   composition — projections through `kMatmulBT`, the two LayerNorms through
   `kLayerNorm`, the score through `kDsaIndexerLogits` (host-staged at this
   pin), the selection through `kDsaTopkSelect` (host), the consumer through
   the gather-attention restricted-read pattern over the `kPagedAttention`
   cache path. Host-staged stages are named in the arm, exactly as W4 named
   its own.
5. `nemochonk_registry.cpp` + the arm files: the staged refusal narrowing (IN
   item 4). `tests/vllm/models/test_nemochonk_tt.cpp`: the `*`-pattern cases.
6. Records: `docs/USAGE.md` and `docs/FEATURES.md` rows change in the same
   change the refusal narrows; the census evidence dir (already committed with
   this spec); the issue chains.

## Tests to port

Upstream defines no NemoChonk DSA unit test and its CPU indexer path is
512-hardcoded (`sparse_attn_indexer.py:1701-1703`), so the oracle is a
naive-double reference written independently in the test (the W2 pattern),
cross-checked against the fork's formulas above. Each gated separately:

| Case | Test | Oracle |
|---|---|---|
| 1 | the indexer score: per-head dot clamped to zero x weight (ReLU), head-summed, causal window, at synthetic shapes | the naive-double loop (W2 pattern), fork formula `paged_mqa_logits.cpp:118-126` incl. the :121-123 clamp |
| 2 | the top-k: k < T, k >= T (all-select), ties (equal scores keep the lower index), -1 padding, ascending emission | `kDsaTopkSelect`'s recorded rule (`ops.h:673`) reconciled against `topk.cpp:671-677` |
| 3 | the sparse MQA block: softmax at 256^-0.5 over ONLY the selected rows, V-weighted sum, wo | the naive-double reference |
| 4 | the census: the DSA-block inventory (16 per sublayer, 128 total, dtype/shape classes, `mtp_layers.0` excluded) asserted against the real index; zero-unaccounted after the un-skip | this spec's committed scan (`.agents/evidence/nemochonk-tt-w7-census-20261227/`) |
| 5 | reachability: a `*`-pattern synthetic config through `ModelRegistry::Forward` — the CPU queue DECODES through DSA blocks; the TT queue's state matches its staged refusal contract | the CPU arm (the W4 harness shape) |

## Gates

Correctness first. **Stage 1 (CPU-first, runnable NOW — this is the wave's
measured core):** cases 1-5 green on CPU; red-first for the new unit gates
(the oracle half lands first and is mutated against, not around); the
mutation set per W4 discipline — at minimum: delete the production DSA call
site (case 5 must go RED), re-arm the reader's whole-block skip (case 4 must
go RED), drop the ReLU clamp (case 1 must go RED), shift the
top-k tie rule (case 2 must go RED) — each with byte-for-byte restores.
FULL CPU tier: `test_nemochonk`, `test_nemochonk_forward`,
`test_model_registry` at their baselines; every DSA-free config's gate lines
unchanged.

**Stage 2 (QUEUED — the next card window; NOT an immediate step).** Card 0
(the P150) is held by another session; a lift notice is expected. At window
open: `rc devices` / the standing lease-and-ritual check, then `flock -x
"$HOME/gpu.lock"`; `luwen reset` + 15 s settle; `/dev/shm/TT_UMD_LOCK.*` +
`tt_device_*_memory` cleanup; `~/.cache/tt-metal-cache/*` wipe; source-root
CWD; `TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/
tt-metalium`; `taskset -c 32-63`. Logs under `/tmp/nemochonk-tt-w7-logs/`.
Queued device gates at the recorded baselines: `test_nemochonk_tt` (the
`*`-pattern case token-exact vs the CPU arm, bands per the W4 policy — loose
first, tightened to the measured table; baseline 3 cases 50|50 grows by the
new cases), FULL `test_tenstorrent_backend` (the dispositioned set is the only
allowed failures; baseline 146|143+3), canaries w1 55|55, w2 188|188, w3
48|48, `test_nemochonk` 238|238, `test_model_registry` 1299|1299,
`test_nemochonk_forward` (59434|59434 on the W6 branch state), sanitized FULL
re-run once at HEAD, and the realckpt leg: sha256 step 0, load-through with
peak RSS + census identical, the DSA refusal gone on BOTH arms at sublayer 5,
and the real-weights CPU-vs-TT token gate this wave exists to unblock (the
W5 `## Owed` capstone). If the window does not open, stage 1 stands as the
wave's measured result and stage 2 remains queued with this gate list — that
is a report, not a pass.

Records gates: `scripts/agent-issue-index.py --refresh`,
`scripts/check-agent-record.py`, `scripts/check-commit-style.py --range
origin/main..HEAD`, `scripts/check-commit-trailers.py --range
origin/main..HEAD`, `scripts/check-pr-size.py --base origin/main --head HEAD`,
`scripts/agent-preflight.sh --staged` (`taskset -c 32-63`; the pwsh quirk is
known and recorded).

Build (stage 1 needs NO device): the plain CPU configure
(`-DVLLM_CPP_TENSTORRENT=OFF` is enough for the CPU tier) plus the TT
configure for the stage-2 window: `-DVLLM_CPP_TENSTORRENT=ON
-DCMAKE_PREFIX_PATH="/tmp/ttmetal-freshen-20261218/install/lib64/cmake;/
tmp/ttmetal-freshen-20261218/install/share/cmake"
-DVLLM_CPP_WITH_DIARIZATION=OFF -DCMAKE_BUILD_TYPE=Release
-DCMAKE_CXX_FLAGS=-Wno-error=deprecated-declarations -Wno-error=cpp` (the W4
recorded deviations; re-check at build time and drop what the pin lane
repaired).

## Checkpoint pin

Unchanged from W5 (`nemochonk-nano-tt-w5-realckpt.md:333-383`):
`mistralai/NemoChonk-Nano-95B-A7B-Preview` @
`9cd610c3f4de49ebdaed5ca745acee74757713d6`, staged at
`/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview`, sha256-pinned
(all six verified 2026-12-24 and re-verified at the W6 load-through). The
census scan this spec commits read the SAME artifact read-only. Step 0 of
every real-checkpoint run re-runs the sha256 verification.

## Dependencies

- The W1-W5 waves are landed on `origin/main` (verified at base `d2da6120a`).
- **The W6 branch merge is a dependency of the DSA implementation**, for three
  reasons: the DSA-refusal ordering fix (`5fbd24a20`) that the un-skip builds
  on, the per-layer deferred experts the DSA MoE stage rides, and the W6
  issue file this branch carries a copy of. If W6 has not merged when
  implementation starts, the coordinator merges or rebases first; this spec's
  base moves with that merge and the entry-state cites are re-verified then.
- The pinned checkpoint (above) for cases 4-5 and the stage-2 real gates.
- The pinned TT-Metal install (Substrate pin) for stage 2 only.
- NO download, NO new hardware authorization. The device window consumes an
  existing fleet device under the standing lease/ritual rules.

## Work breakdown

1. Census evidence (DONE — committed with this spec).
2. The `kDsaIndexerLogits` op AS-IS (the baked ReLU already matches the fork —
   verified against paged_mqa_logits.cpp:121-123): NO new OpId, NO kernel
   change; the CPU forward composes `deepseek_v4::DsaIndexerWeightFold` /
   `DsaIndexerLogits` / `DsaTopkSelect` (the same upstream lines the op wraps —
   the dots3-note composition precedent).
3. The reader un-skip + census movement (case 4).
4. The CPU DSA mixer + the naive-double unit gates + the `*`-pattern
   reachability case (cases 1-3, 5) + the CPU refusal lift.
5. The TT DSA composition (code + named host-staged stages) with its refusal
   state per IN item 4.
6. Stage-2 device window: the queued gate list above, run when the card
   frees; the bands tightened from the measured table.
7. Records: spec `## Evidence`/`## Now` updates at each stage; the W7 issue's
   resolution; the W6 pointer already appended; USAGE/FEATURES rows; index
   refresh.

## Risks / decisions

- **k is 2048, not 512.** The pinned `params.json` `dsa.topk` is 2048 (the
  local parser caps at (0, 2048]); rapidtt serves 512 and the fork's CPU
  kernel hardcodes 512 — both are serving/harness choices. The wave mirrors
  the PIN (2048) and gates smaller k synthetically for speed. The fork's CPU
  512 assert is recorded as a harness limit, never mirrored as a model
  constant.
- **The fork SERVES FP8 here.** `dsa.fp8_indexer`/`dsa.fp8_kv_cache` are true
  at the pin; the fork's served numerics are the FP8 branches
  (`indexer.py:695-704`, `sparse_mqa.py:15-18`). This wave mirrors the
  non-FP8 branches as the REFERENCE semantics (same selection contract, bf16
  cache rows per `indexer.py:464`) and claims NO fork-numerics parity: the
  FP8-indexer and FP8-KV arms are owed, beside the W6 mxfp8-requant item, and
  the real-weights fork-parity anchor waits for them.
- **~~The ReLU seam difference is an extension, not a fork.~~ RESOLVED
  2026-12-27: the fork's score IS the ReLU form** (paged_mqa_logits.cpp:121-123
  `dot = std::max(dot, 0.0f)`, corroborated by DSv3.2's fp8_index kernel, the
  fork's SM100 fused port `s + |s|` == 2·relu, and the fork's deep_gemm.py
  "exact since relu commutes with a positive scale"), so `kDsaIndexerLogits`'s
  baked ReLU needs NO mode extension and the op-extension work item is DROPPED.
  The first draft of this bullet denied the activation; the correction is the
  prior implementer's NEEDS_DECISION finding, re-verified at fork head
  `16916ca8` before implementation.
- **The FP32 mandate is a staging decision on TT.** rapidtt's measurement says
  the FPU's 11-bit truncation flips top-k selections; the TT arm therefore
  stages the score/selection chain per the recorded host-selection pattern and
  claims no device-SFPU execution it has not gated. A device SFPU arm is the
  owed upgrade, gated in a device window.
- **RECORDED ADAPTATION (stage 2a, 2026-12-28): the gather-attention op's
  compress_ratio guard.** `vt::Qwen4ExpQsaGatherAttention`'s wrapper refused
  `compress_ratio <= 1`; the NemoChonk consumer's selection is per-TOKEN, so
  the composition needs ratio 1 (selected block IS selected token). The guard
  widened to `>= 1` — still refusing the unset 0 — after every registered arm
  was read ratio-generic (CPU, TT, CUDA); the Qwen4Exp caller is unaffected
  and the red-before is the stage-2 gate's own red run. No NemoChonk-private
  gather consumer was written (that would be the parallel path AGENTS.md
  forbids).
- **The selection's tie/emission order is reconciled, not assumed.**
  `ops.h:673` records ties-to-lower-index + ascending emission; the fork's
  heap (`topk.cpp:671-677`) must be proven equivalent (or the adaptation
  recorded) before case 2 goes green — the consumer only needs the SET plus
  the -1-padded buffer contract, but the gate pins whatever the implementation
  claims.
- **The un-skip must not weaken a refusal or the census.** Zero-unaccounted
  holds; the `mtp_layers.0` indexer tensors stay `kMtp`-skipped; every
  DSA-free config's behavior is byte-identical (the W6 ordering caution: a
  moved check must be a no-op on every previously runnable config).
- **The DSA MoE stage reuses the existing MoE arm** (shared/routed/shortcut
  exactly as the M/E blocks run them); at the pinned scale it rides the W6
  deferred mechanism. No new MoE path.
- **bf16 rounding points stay part of the oracle** for the new block path.
- The pin is not this wave's; a pin-caused red is reported, never repaired
  silently here.

## Stop conditions

- A semantic difference the naive-double oracle cannot explain is a named
  defect of the first run, not a scope change. Numerics are never faked.
- A mutation that stays GREEN is a coverage hole, not a pass — including the
  production-call-site mutation on the reachability case.
- The census asserts fail on the real index (counts, dtypes, shapes, the
  `mtp_layers.0` exclusion) — STOP at a named gap; the classifier grows only
  with a W0-census-cited anchor.
- This wave does not grow into MTP, the FP8 arms, MXFP4 keep-quant, the
  vision tower, GGUF, or the engine serve; a discovery that forces one is a
  NEEDS_DECISION report, not a silent scope change.
- Fork-materiality (checked, resolved): the fork's DSA implementation is NOT
  materially different from the W4-era assumption — `indexer.py` and
  `sparse_mqa.py` exist at the cited lines with the cited roles. The two
  scope-shaping facts this verification surfaced (k=2048; FP8-served) are
  recorded above rather than hidden. Had the census shown DSA blocks carry NO
  tensors, the wave would have been specced compute-only; it does not — both
  halves are real.

## Substrate pin

The W1 spec is the authority; restated: advance target
`9cca6a3e893c625085ba2b51efc9691eda72841e` (2026-12-18), source head built
`6d4d8323dc5`, install `/tmp/ttmetal-freshen-20261218/install`, runtime root
`TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/
tt-metalium`, tree pin `src/vt/tenstorrent/tenstorrent_internal.h:138` still
names `bfd2468bf19` (the advance lane owns the reconciliation). Stage 1 does
not touch the substrate.

## Git integration

ONE pull request carrying this spec, the issues, the census evidence, the
implementation and the records — the recorded default in
`.agents/developer-preferences.md`. The coordinator may override before the
PR opens; do not ask again for this row.

## Owed

- The FP8-indexer arm: per-token-group-of-128 E4M3 + UE8M0 scales
  (`indexer.py:695-704`, `:92-105`) with a byte-exact gate against the fork's
  own quant on real bytes — the pinned checkpoint SERVES this; it is the
  numerics surface any real-weights fork-parity claim needs. SPECCED W8
  2026-12-29: `.agents/specs/nemochonk-nano-tt-w8-fp8-arms.md` (row-owned
  issue, same change).
- The FP8-KV-cache arm: the `fp8_ds_mla` 528-byte `[K | V]` rows with per-128
  power-of-two scales (`sparse_mqa.py:15-18`) and the decode/prefill split the
  docstring records. SPECCED W8 2026-12-29, same spec and issue as the
  FP8-indexer bullet above.
- The device (TT) indexer score/selection arm: SFPU-FP32 execution replacing
  the host-staged default, gated in a device window (the rapidtt FP32 mandate
  is the bar to beat, `engine.md:168,245`).
- The real-weights fork-parity anchor for DSA numerics (rides the W6
  mxfp8-requant Owed item and the two FP8 arms above).
- Unchanged from W5/W6 and earlier: the engine serve half (the loader-wiring
  issue, which the W1 CPU spec's `## Owed` owns —
  `.agents/specs/nemochonk-nano-w1-cpu-text-forward.md`, the issue's one
  owning spec), MTP (whose draft carries its own
  DSA indexer), MXFP4 keep-quant, the vision tower, GGUF k-quants, EXL3/
  NVFP4/FP8 weight arms, the device o_norm/decay-beta carriers, the
  pinned-scale MoE carrier, the Tekken retention remainder.

## Evidence

The census verification, this session (2026-12-27, CPU-only, read-only):
`.agents/evidence/nemochonk-tt-w7-census-20261227/` — `scan_dsa_headers.py`
(the header-scan script), `scan_dsa_headers.out` (the full listing: pattern,
the 8 DSA sublayer indices, the 16-tensor per-sublayer inventory with
dtype/shape/bytes, the 128 total, the `mtp_layers.0` residue, the W0-census
comparison), `NOTES.md` (the method and the conclusion). Every fork cite in
this spec was read at head `16916ca8` this session; every in-tree cite was read
at base `d2da6120a` this session.

### Stage 1 (CPU) — DONE 2026-12-27

The fork's score-activation question (the prior implementer's NEEDS_DECISION,
recorded in `/tmp/nk-w7-logs/NOTES.md`) resolved as the amendment above: the
fork's score IS the ReLU form; `kDsaIndexerLogits` is used AS-IS; no op
surface changed. Stage-1 results:

- **Census ledger, before → after (the real index's 60,861 names; the W6
  deferred load's buckets).** Before: loaded 21,360 / deferred 20,480 (20
  GDP-MoE blocks x 512 experts x 2 packed weights) / skipped 19,021 (2,357
  MTP+vision + 16,664 DSA-block tensors = 8 sublayers x 2,083). After: loaded
  29,832 / deferred 28,672 (all 28 MoE blocks) / skipped 2,357 (kMtpExpert
  2,048, kMtpOther 33 — the draft's own `attention.indexer.*` stay here —
  kVisionEncoder 272, kVisionProjector 4). Delta: skipped −16,664 = −(8 x
  2,083) exactly the un-skipped names; zero-unaccounted preserved
  (`loaded + Deferred() + Skipped() == 60,861`). The eager CPU policy (closure
  null) reads the same set with deferred = 0 and loaded 58,504. The static W0
  census class counts are name-based and UNCHANGED — realckpt case 1 stays
  77|77.
- **Red-first evidence.** RED-1: with the implementation stashed, the new
  gates do not compile (no `NemoChonkDsaWeights`, no `NemoChonkDsaIndexer`,
  no `bw.dsa`) — the cannot-run state. RED-2 (scratch mutation, restored):
  the pre-W7 reader skip + refusal re-armed — case 4 RED (117 failed ledger
  assertions: the DSA classes counted in `skipped`, the DSA stores empty) and
  case 5 RED (the load refuses the unfilled DSA store: `attention.indexer.
  q_input_norm.weight has 0 values`).
- **Gates (stage 1, CPU-only, at the implementation head).**
  `test_nemochonk_forward` 25 cases | 59,963 assertions, 0 failed (W6 branch
  state: 59,434; +529, all in the W7 cases 1-5 and the strengthened
  loader/registry cases). `test_nemochonk` 19|238, `test_model_registry`
  24|1299, realckpt case 1 1|77 (env `NEMOCHONK_REALCKPT_DIR=/mnt/models-3/
  NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview`) — all unchanged, 0 failed.
  Sanitized (ASan+UBSan, `VLLM_CPP_SANITIZE='address,undefined'`,
  `VT_POOL_BYPASS=1`, the CI job's own env): recorded below when the run
  completes.
- **Mutations (each byte-for-byte restored, each verified RED then GREEN).**
  1. Drop the ReLU clamp (`deepseek_v4_dsa.cpp`, the production score) → case
     1 RED by value (the crafted all-negative-dot fixture scores exactly 0
     under the clamp; the raw-dot form does not) and case 3 RED. The fixture
     needed strengthening: the original random fill produced no
     negative-dot-dominated rows, so the first M1 run red only through case 3.
  2. Top-k ties-to-upper (`deepseek_v4_dsa.cpp` `return a < b` → `a > b`) →
     case 2 RED on the all-tied row (selection indices) and the by-reference
     comparison.
  3. Drop the softmax head_dim**-0.5 (`nemochonk_forward.cpp`) → case 3 RED
     (the consumer output moves; the tolerance is 1e-5 on the kF32 arm).
  4. Delete the production DSA call site (the block loop's mixer ternary → a
     zero vector) → case 5 RED. The FIRST form of this mutation stayed GREEN:
     case 5 originally pinned only shape/finiteness, and a zeroed mixer output
     is finite — exactly the coverage hole the spec's stop condition names. The
     case now pins the registry decode against `RefForward`'s independent DSA
     walk with a MEASURED tolerance (the clean bf16-store gap on the fixture is
     6.1e-4 max; the zeroed-mixer mutation moves the logits 1.7e-2 — 27x — so
     the tolerance is 5e-3) plus a last-row argmax-vs-reference pin.
  5. Re-arm the reader's whole-block DSA skip (`nemochonk_weights.cpp`) → case
     4 RED (the skipped bucket non-empty; the DSA stores empty).
- **Refusal narrowing statement.** On CPU the DSA refusal is GONE: a `*`
  sublayer is loaded, shape-checked (`NemoChonkValidateWeights` names the
  first missing DSA field — the loader contract), and SERVED by
  `NemoChonkForward`; the by-name mechanism refusal (`NemoChonkRefuseDsa`,
  message unchanged, now naming the TT arm and the W7 issue) survives on the
  TT row only and fires before any DSA weight read there (the W6 ordering
  fix). The CPU arm's MoE stage gained the W6 streaming interleave (materialize
  this block's experts before its GEMMs, free after) — required once a
  deferred model's CPU forward walks past the lifted DSA mixer into its MoE
  FFN; the eager policy is byte-identical to W5/W6. The TT refusal narrows to
  "not yet gated on the device" and stays until stage 2. MTP, the vision
  tower, the FP8 arms, MXFP4 keep-quant, GGUF, the engine serve and the
  real-weights token gate stay Owed, unchanged.
- Stage 2 (device window) runs the queued gate list in `## Gates` — QUEUED,
  not run in this window; that is a report, not a pass.

### Stage 2a (the TT composition, CPU-side) — DONE 2026-12-28

The TT forward composes a DSA sublayer stage-for-stage after the CPU arm
(nemochonk_forward.cpp:452-587 mirrored in nemochonk_tt_forward.cpp's
`DsaTT`):

- The indexer: `q_input_norm` and `k_norm` through `kLayerNorm` (registered on
  TT), `wq_b`/`index_wk`/`weights_proj` through `kMatmulBT`; the score through
  `kDsaIndexerLogits` — the weight fold rides the op's own
  `softmax_scale`/`n_head_scale` args (the same product as
  `DsaIndexerWeightFold`, same association, one fewer round trip; `q_scale`
  null = the unquantized arm); the causal window `[0, t+1)` as i32.
- The selection: `kDsaTopkSelect`'s TT arm — the recorded HOST selection
  (tenstorrent_ops.cpp:4020-4049): the logits are read back once and the
  registered CPU reference decides; ties-to-lower-index, ascending, -1 padded.
  A device selection stays Owed.
- The consumer: the step's K|V land in the flash-cache pages through
  `kReshapeAndCache` (`[num_pages, 16, 1, hd]` + the identity page table —
  this prefill step owns the whole cache it wrote; no new KV layout, the
  tree's `dense_attn` page path), and the reads are RESTRICTED to the selected
  positions through `kQwen4ExpQsaGatherAttention`'s PAGED address mode, whose
  one address resolves exactly as `vt::PagedAttention` resolves it. At
  compress_ratio 1 the selected "block" IS the selected token, the expansion
  is the identity, and the always-attended ragged tail is empty at kv_len
  t+1 — exactly the CPU arm's attend-set. The op accumulates f32 and the
  model makes the ONE store rounding at the CPU arm's attn_output point
  (nemochonk_forward.cpp:585) before `wo` (kMatmulBT).
- THE OP-CONTRACT CHANGE THE COMPOSITION NEEDED:
  `vt::Qwen4ExpQsaGatherAttention`'s wrapper guard widened `compress_ratio >
  1` to `>= 1` (src/vt/ops.cpp). The guard's job is refusing the UNSET
  default 0; 1 is the TOKEN granularity the NemoChonk consumer needs. All
  three registered arms already handle 1 (the CPU and TT kernels check
  `> 0` and their expansion/tail are ratio-generic; the CUDA expansion
  resolves `p = ids[..] * CR + s % CR`, the identity at 1), and the Qwen4Exp
  caller (ratio 4) is unaffected. Red-before: the stage-2 gate's red run
  failed on exactly that refusal ("compress_ratio must be > 1, got 1").
- THE RUN RIG: the stage-2 gate drives `ForwardNemoChonkTT` end-to-end on the
  host through the kolibri1 B2Bi census pattern — a host-memory backend in
  the kTENSTORRENT slot plus FORWARDING providers over `vt::OpProvider`
  (priority 100) that resolve the registered CPU reference kernels (the same
  kernels the TT arms' own host-staged stages resolve), and a census counts
  the DSA ops at the call so the reachability property is asserted rather
  than inferred. No device kernel executes; the device gates stay QUEUED.
- `VT_TT_DISABLE=1` (new): skips the three TT static-init registrars' device
  probe (tenstorrent_backend.cpp, tenstorrent_ops.cpp,
  platforms/tenstorrent.cpp). The probe opens and starts the card, and on a
  box whose card is held (this lane's) it aborts the whole binary with a
  UmdException in `map_host_mem_channels` (observed 2026-12-28); under the
  opt-out the `TenstorrentPresent()`-gated device legs keep their skip
  contract and the host-staged tests run.
- Red-first: RED captured at `/tmp/nk-w7-logs/red-stage2.out` — case 4 failed
  on the TT arm's by-name refusal ("...sublayer 0 is DSA... does not serve
  yet") and case 5 on the un-narrowed message (no fp8/indexer/kv tokens).
  Then green. Mutations (each byte-for-byte restored):
  M1 the production call site deleted (the value form: the normed stream
  passes through; a first zero-vector form also red, by SIGSEGV) — case 4 RED
  on tokens + band + all five census checks; M2 the op-arg fold dropped
  (softmax_scale/n_head_scale = 1) — GREEN definitionally: the two scalars
  are global and positive, so every logit of every row rescales by one
  positive constant and the selection cannot move (ops.h:2239-2245 documents
  exactly this property; the by-value coverage lives one level down in the
  op's own gate); M3 the cache write skipped — RED on the band at both steps
  + the ReshapeAndCache census check; M6 the refusal disarmed — case 5 RED
  (the arm served an FP8-flagged config). The stage-1 kernel mutations (the
  ReLU clamp, the top-k tie rule) stay stage-1's evidence: the gate rides the
  registered op and does not re-test the kernel.
- Gates (stage 2a, CPU-only, at the implementation head): the two new
  `test_nemochonk_tt` cases green — steps 0/1 tokens 4/2 on both arms,
  last-row max_abs 2.2e-8 / 1.5e-8 against the 1e-5 band, census minimums
  met; the full `test_nemochonk_tt` binary 5 cases | 63 assertions (cases 1-3
  on their skip contract under `VT_TT_DISABLE`); the CPU tier UNCHANGED —
  `test_nemochonk_forward` 25|59,963, `test_nemochonk` 19|238,
  `test_model_registry` 24|1299, realckpt case 1 1|77
  (`NEMOCHONK_REALCKPT_DIR` on the staged artifact), the sanitized
  ASan+UBSan forward run CLEAN once at the implementation head
  (`VLLM_CPP_SANITIZE='address,undefined'`, `VT_POOL_BYPASS=1`: 25 cases |
  59,963 assertions, 0 failed, zero findings; the run's 6.1e-4 realckpt
  message is that case's recorded bf16 gap, not a finding).
- The refusal narrowed: `NemoChonkRefuseDsa`'s message names the FP8 indexer
  and FP8 KV-cache arms as what remains and keeps the "DSA" and "sublayer <i>"
  tokens (the W4-era case-3 checks hold); the TT forward refuses only a DSA
  sublayer whose config sets either FP8 flag, before any DSA weight is read.
  The pinned checkpoint (both flags true) still refuses on TT — by name, at
  sublayer 5 — until the FP8 arms land (## Owed). Stage 2's device window
  (the queued gate list in ## Gates) is unchanged and still owed.

### Stage 2b (the queued device window) — DONE 2026-12-30

The window ran on this host's P150 at head `41e38ae53` (this worktree's base ==
its HEAD; the branch is `row/NEW-CANDIDATE-PORTS-nemochonk-tt-w7-dsa-stage2b`),
under the ritual: `flock -x $HOME/gpu.lock` held for the sweep, `luwen reset` +
15 s settle and the `/dev/shm/TT_UMD_LOCK.*` + `tt_device_*_memory*` cleanup
before each gate, the `~/.cache/tt-metal-cache/*` wipe at window open,
source-root CWD, `TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/
libexec/tt-metalium`, `taskset -c 32-63` per run. The raw evidence is
archived in-tree at `.agents/evidence/nemochonk-tt-w7-stage2b-20261230/` (the
two sweep scripts, `device-exits*.log`, `sha256-step0.log`, the per-gate logs
or their doctest-summary tails, a `dev-full-backend.log` excerpt, and
NOTES.md with the band table and the pass-1 defect note); the
`/tmp/nemochonk-tt-w7-logs/` originals were session-local and carried the
fuller logs.

- **The overlap reconciliation.** The W8 FP8 wave's parity moment (that spec's
  `## Evidence`) already measured the realckpt leg at the W8-FP8 head; the MTP
  commits between that run and this HEAD (`f54dafb74..41e38ae53`) touch the
  trunk files, so this window RE-MEASURED the leg at HEAD instead of citing it
  — and reproduced W8's numbers exactly (token ids and argmax gaps identical
  to the digit; below). The CPU tier W8 had already measured at HEAD too
  (238|238 → now 330; 1299|1299; 60,189 → now 60,639 with the MTP cases) —
  re-run here anyway, same result.
- **sha256 step 0** (`sha256-step0.log`): all six staged files match the W5
  pins digit-for-digit, exit 0.
- **FULL `test_tenstorrent_backend`** (`dev-full-backend.log`, 45 min):
  146 cases | 145 passed | 1 failed, assertions 821,760 | 821,759 | 1,
  0 skipped. The single failure is the dispositioned intermittent:
  `kTENSTORRENT kMatmulBT M=9 bfp8 with unsynced staging temporary`'s
  fresh-per-seq PA arm — `:17208 CHECK(r.max_abs < kPaSweepGarbage)`,
  fresh-per-seq seq=2 max_abs 900.059, `garbage seqs = [2 ] / 8 swept` — the
  class-A widening campaign's W20/M=9 seq=2-garbage family in the disposition
  record (`.agents/evidence/tt-unit-reds-20261220/lane/NOTES.md`; the W3 run
  read max_abs 1080 at the same seq). The sibling dispositioned cases PASSED
  this run (`bad_reps=0/50` on the failing case's warm leg — the
  unsynced-staging M=9 bfp8 repeated-warm summary at test-file `:17320`,
  `dev-full-backend.log:1890` — and `bad_reps=0/200` on the sibling
  `warm repeated M=9 bfp8` leg at test-file `:17118`,
  `dev-full-backend.log:1832`; the RAC-seeded sweep `garbage seqs = []`).
  This is the stage-2 shape again (146|144|2 at the stage-2 attempt,
  146|145|1 in W8's diag2): the dispositioned set is the only failure set,
  nothing else regressed.
- **Canaries** (`dev-w1.log`, `dev-w2.log`, `dev-w3.log`): w1 3 cases | 55|55,
  w2 4 | 188|188, w3 3 | 48|48 — the W4 baselines reproduce EXACTLY, each log
  closing `[doctest] Status: SUCCESS!` (not the pass-1 `exit=0` lines, which
  the defective capture voids — see the pass-1 defect bullet below).
- **`test_nemochonk_tt` at HEAD, card present** (no `VT_TT_DISABLE`;
  `dev-nemochonk_tt.log`): 7 cases | 101 assertions, 0 failed, 0 SKIPPED — the
  two W4 device cases ran live on the card, the stage-2/2a/MTP host-rig cases
  kept their contracts.
- **The W4 blast-radius CPU tier from the TT-enabled build** (`dev-tt-*.log`,
  and pass 2 after the missing-binaries correction below): `test_nemochonk`
  20|330, `test_model_registry` 24 cases | 1299|1299 (1 skipped — its own env
  gate, skipped identically in the CPU build), `test_nemochonk_forward`
  32|60,639 — all 0 failed; the CPU-build runs (`cpu-*.log`) read the same
  counts.
- **The band table, measured at the window** (the W4 policy: loose first,
  tightened to the measured table — today's measurement lands ON the recorded
  tables, so no assertion was added or tightened and no mutation set is owed):
  the device last-row band reads 5.73583e-4 / 5.23970e-4 / 2.50865e-4 against
  its 1e-3 band (the recorded 5.7e-4 table reproduced; the mutation set moves
  ≥1.2e-2, so the band keeps its separation); the host-rig stage-2 cases read
  2.23517e-8 / 1.49012e-8 (non-FP8 `**`; recorded 2.2e-8/1.5e-8),
  3.07336e-8 / 2.23517e-8 (FP8 `**`; recorded 3.07e-8/2.24e-8) and 5.96046e-8
  (the MTP draft; recorded 6.0e-8) against their 1e-5 bands.
- **The sanitized FULL re-run once at HEAD** (CPU build,
  `VLLM_CPP_SANITIZE='address,undefined'`, `VT_POOL_BYPASS=1`;
  `san-test_nemochonk_forward.log`): 32 | 60,639, 0 failed, ZERO sanitizer
  findings.
- **The realckpt leg at HEAD** — the W5 `## Owed` capstone this wave unblocked
  (`dev-realckpt.log`): the registered deferred load-through 4.03 s at
  28.1183 GB peak RSS (W8's cold read 77.5 s / 28.26 GB — the shard page cache
  was warm from the sha256 read; the RESIDENT is the same), the census ledger
  zero-unaccounted over all 60,861 names asserted against the index-derived
  oracle, the streaming window (block 7, expert 0) byte-matching the eager
  primitive, and the DSA refusal GONE on BOTH arms at sublayer 5 — case 1 pins
  `first_dsa == 5`, case 2 forwards the FP8-flagged sublayers on the CPU queue
  AND the TT queue through the registered entry — with the token gate greedy,
  2 steps, 0 mismatches, token ids `cpu=[1 2 3 3236 3236] tt=[1 2 3 3236
  3236]`, cpu forward 133.6 s, tt forwards 248.7 s / 203.2 s, whole-forward
  peak RSS 105.499 GB. W8's ids AND argmax gaps reproduce to the digit (cpu
  0.135765/1.78441, tt 0.172528/1.83411), so the MTP delta moved no trunk byte
  the parity leg can see. The leg reads 2 cases | 5,041,720 assertions,
  0 failed.
- **The build recipe, deviations re-checked and DROPPED**: the recorded
  `-Wno-error=deprecated-declarations -Wno-error=cpp` flags are NOT needed at
  this tree — the TT configure builds clean without any of them (gcc 16.2.1,
  exit 0; the only warnings are the documented gcc-15+ libstdc++ array-bounds
  false-positive class, already demoted in `cmake/CompilerWarnings.cmake:52`).
  The recipe that ran: `cmake -S . -B <dir> -DVLLM_CPP_TENSTORRENT=ON
  -DCMAKE_PREFIX_PATH="/tmp/ttmetal-freshen-20261218/install/lib64/cmake;/
  tmp/ttmetal-freshen-20261218/install/share/cmake"
  -DVLLM_CPP_WITH_DIARIZATION=OFF -DCMAKE_BUILD_TYPE=Release`, then
  `cmake --build <dir> --target ...`.
- **A pass-1 script defect, recorded honestly**: the first sweep's exit-status
  capture expanded `$?` after a command substitution in the same word, which
  writes 0 regardless of the child's status, and its TT-build CPU-tier leg
  called three binaries that build dir had never built (`taskset: failed to
  execute ...`). The doctest summaries above are the authoritative per-gate
  results; the affected gates were RE-RUN in pass 2 from a corrected script
  (per-command `rc=$?` capture) after building the three targets in the TT
  config. No gate result rests on the defective capture.
- **A records repair this edit carries**: the row-owned issue file had
  self-duplicated at `f54dafb74` (the whole file appended to itself, the seam
  mid-line 64); this window's dedupe kept the pre-W8 64-line canonical copy
  plus the dated stage-2b entry, which dropped the 2026-12-29 W8 resolution
  entry the fused file's second copy carried (and the period on the 12-28
  entry's closing line). The follow-up records repair restores the dropped
  entry byte-for-byte from `f54dafb74`'s second copy and re-adds the period.

Stage 2 of `## Gates` is RUN, not queued. No gate outside the dispositioned
set failed; no repair was needed, so no red-first capture is owed.

## Now

STAGE 2a (the TT composition, CPU-side) DONE 2026-12-28 following stage 1 (CPU) DONE 2026-12-27 on branch
`row/NEW-CANDIDATE-PORTS-nemochonk-tt-w7-dsa` (worktree `/tmp/nk-w7`, stacked
on the W6 streaming head `ece4ca707`, unmerged PR #3656 — W7 merges after
W6). The reader un-skips the DSA blocks (the census ledger moves per
`## Evidence`; the `mtp_layers.0` indexer tensors stay kMtp-skipped), the CPU
arm serves DSA (`NemoChonkDsaIndexer` + `NemoChonkDsaForward` composing the
deepseek_v4 host references — `kDsaIndexerLogits` used AS-IS, the amendment's
ReLU form), and the CPU refusal is lifted; the TT refusal narrows to the
not-yet-device-gated state. Cases 1-5 green, the five-mutation set
red-verified and restored. Stage 2a (the TT composition) DONE 2026-12-28: the
TT forward serves the mirrored non-FP8 DSA branch (`DsaTT`: kLayerNorm +
kMatmulBT projections, `kDsaIndexerLogits` with the op-arg fold, the
`kDsaTopkSelect` host selection, the K|V through `kReshapeAndCache` into the
flash-cache pages and the consumer through `kQwen4ExpQsaGatherAttention`'s
paged address mode at compress_ratio 1 — the wrapper guard widened `> 1` to
`>= 1`), verified token-exact vs the CPU arm through the host provider rig
(test_nemochonk_tt's two stage-2 cases; red-first, four mutations restored),
and the TT refusal narrows to FP8-flagged DSA sublayers by name. Stage 2's
device gates (the queued list in `## Gates`) remain QUEUED for the next card
window — card 0 was held all session (the stage-2 runs go through
`VT_TT_DISABLE=1`, which keeps the binary off the held device) — and remain
the wave's capstone with the FP8 arms and the real-weights token gate. No
push from this session.

STAGE 2b (the queued device window) DONE 2026-12-30 on branch
`row/NEW-CANDIDATE-PORTS-nemochonk-tt-w7-dsa-stage2b` (base == HEAD ==
`41e38ae53`, worktree `/home/lu_zero/Sources/vllm.cpp-stage2b`): the queued
device gate list RAN on the P150 at HEAD under the recorded ritual and the
records carry it (`## Evidence` stage 2b). FULL `test_tenstorrent_backend`
146|145 with the single failure inside the dispositioned M=9/PA
fresh-per-seq intermittent family (the sibling dispositioned cases passed
this run); canaries w1 55|55, w2 188|188, w3 48|48 exact;
`test_nemochonk` 330, `test_model_registry` 1299|1299,
`test_nemochonk_forward` 60,639, `test_nemochonk_tt` 7|101 with 0 skipped at
the card — all 0 failed; the sanitized forward re-run clean with zero
findings; and the realckpt leg re-measured at HEAD reproduces W8's parity
moment to the digit (load 28.12 GB, census zero-unaccounted, the refusal gone
on BOTH arms at sublayer 5, the token gate `cpu=[1 2 3 3236 3236] tt=[1 2 3
3236 3236]`, 2 steps, 0 mismatches, 2|5,041,720, peak RSS 105.5 GB). The
band table reproduced every recorded measured value, so no assertion was
added or tightened. The recorded `-Wno-error` build deviations are DROPPED
(the TT configure builds clean without them at this tree). The W5 `## Owed`
capstone and the stage-2 device gates this issue carried are discharged and
measured; the issue stays OPEN for the operator to close after review. What
remains Owed is unchanged: the device SFPU selection arm, the real-weights
fork-parity anchor (riding the W6 mxfp8-requant item), the engine serve
half, MXFP4 keep-quant, the vision tower, GGUF k-quants. No push from this
session.
