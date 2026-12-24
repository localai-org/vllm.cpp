# NemoChonk TT W5: the real-checkpoint loader lift — the registered factory serves the published checkpoint

Row `NEW-CANDIDATE-PORTS`. This wave's issue is
`ISSUE-LOCAL-01MAMMCQYSKN9T6MZR1QKP1B09` (W5-scoped). The W4 issue
`ISSUE-LOCAL-01MAK08TZ29YB9WWFA6PJFCCQP` carries the dated W5-scoped pointer;
the loader-wiring issue `ISSUE-LOCAL-01MA7KVDZ02818NQF353P7S424` (`_owed`) is
the record this wave discharges the first half of; the parser-gap issue
`ISSUE-LOCAL-01MA7TD6A4NQC9ECJC07RF9RPD` and the W0 census issue
`ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN` are the earlier evidence. Base
`7350b821a` (`origin/main`, which carries the landed W1-W4 waves; the W4
forward entry landed as `8da27f82c`). Branch
`row/NEW-CANDIDATE-PORTS-nemochonk-tt-w5-realckpt`, worktree `/tmp/nk-w5`.

## Scope

W1-W4 registered, composed and reached the TT GDP ladder, and W4 made it
reachable from `ModelRegistry::Forward` — on a SYNTHETIC checkpoint only. No
real NemoChonk weight has ever been read by a production path: the loader
refuses every NemoChonk directory before a shard is opened, the weights reader
refuses a DSA block whole, and the real 95B artifact was still downloading when
W0 pinned it. The artifact is now staged, complete and sha256-verified on this
host. This wave lifts the loader refusal so the registered factory serves the
published checkpoint as far as the landed mechanisms reach — the load-through
leg — and gates the real bytes through the registered entry on both arms.

### Entry state on main (verified at base `7350b821a`)

- The production loader refusal is UNCONDITIONAL on the parsed config:
  `LoadedEngine::FromModelDir` throws `NemoChonkForwardRefusal()` at
  `src/vllm/entrypoints/model_loader.cpp:3599` inside the
  `vllm::IsNemoChonkConfig(config)` guard (`:3589`). It checks NEITHER the
  device NOR the queue NOR the model name — every NemoChonk directory refuses
  on both arms alike. It runs AFTER the params.json parse (`:3558-3565`) and
  `ModelRegistry::Resolve` (`:3575`) and the Tekken v15 binding
  (`:3596-3598`), and BEFORE `LoadShards` (`:3631-3633`) and
  `ModelRegistry::Load` (`:3699`, `:3740`).
- The refusal is NOT load-bearing for CPU serving: nothing above
  `ModelRegistry::Forward` serves NemoChonk on any device today — the throw
  precedes every shard open for BOTH arms. Lifting it changes no served
  behaviour; it changes where the named refusal sits.
- The serve boundary ALREADY refuses by name. `kNemoChonkFactory` wires
  `make_kv_cache = &MakeNemoChonkForCausalLMKVCache`
  (`nemochonk_registry.cpp:166`, defined `:148`), whose body throws
  "the GDP recurrence state and the DSA/KV paging are owed; W1 is the host
  prefill only" (`nemochonk_registry.cpp:150-159`). A lifted directory reaches
  it deterministically: the host load branch (`model_loader.cpp:3694-3727`;
  `is_dense_model = false` and no `stage_on_load`, `nemochonk_registry.cpp:167`)
  constructs the engine at `:3725`, whose `kv_cfg_` member initializer calls
  `MakeKVCacheResolved` (`model_loader.cpp:2352`, the function `:1910-1940`),
  which funnels into `ModelRegistry::MakeKVCache`
  (`src/vllm/model_executor/models/model_registry.cpp:762-766`) and the
  factory hook. The lift's user-visible terminal state therefore exists on
  main already; it is just unreachable behind the earlier throw.
- Device conditionality lives in the registered forward dispatch, not in the
  loader: `ForwardNemoChonkForCausalLM` switches on
  `input.queue.device.type` (`nemochonk_registry.cpp:106`), CPU row unchanged
  (`:108`), TT arm `ForwardNemoChonkTT` (`:111-112`,
  `nemochonk_tt_forward.h:58`), every other device refused by name
  (`:113-121`). A device-conditional loader refusal would duplicate that
  dispatch one level up for no gate benefit; the lift adds none.
- The weights reader refuses a DSA block WHOLE: any tensor whose block is not
  `linear_attention` calls `NemoChonkRefuseDsa(sublayer)`
  (`nemochonk_weights.cpp:199-202`). The real checkpoint carries 8 DSA
  sublayers, so the load leg refuses at the first DSA-block tensor even after
  the loader throw is lifted. The mechanism refusal inside the forward
  (`nemochonk_forward.cpp:597` calling `NemoChonkRefuseDsa`, defined
  `:442-447`) is unchanged by this wave and stays the enforcement point.
- The W0 census is the accounting oracle: `ClassifyNemoChonkTensor` maps every
  published name to one class, including the refused ones (`kDsaIndexer`,
  `kAttentionScale`, `kMtpExpert`, `kMtpOther`, `kVisionEncoder`,
  `kVisionProjector`) — `.agents/specs/nemochonk-nano-w0-config-and-census.md:165-171`,
  with the per-class counts at `:175-196` (DSA indexer 64, DSA-only qscale 32,
  MTP 2,048 + other, vision 272, total 60,861).
- The config-parity pass that the W1 CPU spec `## Owed` names as a
  precondition of this lift
  (`.agents/specs/nemochonk-nano-w1-cpu-text-forward.md:423-428`) has NOT run
  as a pass; only the three review-found gaps landed
  (`ISSUE-LOCAL-01MA7TD6A4NQC9ECJC07RF9RPD`).
- The precedent for removing a stale refusal with its test assertions is
  landed: `NemoChonkWeightsRefusal()` was removed with its one assertion
  (`ISSUE-LOCAL-01MA7TD6A4NQC9ECJC07RF9RPD`, resolution item (a)).

IN (each gated separately):

1. The config-parity pass (the recorded precondition, first): every key of
   `src/vllm/model_executor/models/nemochonk_config.cpp` against
   `vllm/transformers_utils/configs/mistral.py` in the fork at `16916ca8`,
   covering the required, default and allowed value of each. The
   `renorm_strategy`/`use_load_balancing_bias`/`router_bias_space` remap is
   `mistral.py:587-596` (verified at the fork head this session). Each found
   discrepancy becomes a named refusal in this change (the
   `ISSUE-LOCAL-01MA7TD6A4NQC9ECJC07RF9RPD` pattern) or its own row-scoped
   issue; the audit table lands in this spec's `## Evidence`.
2. The loader lift: delete the throw at `model_loader.cpp:3599` and the
   `IsNemoChonkConfig` guard around it (`:3589-3600`), KEEPING the Tekken
   binding (`:3596-3598`), so a NemoChonk directory falls through to the
   generic path: `LoadShards` -> `ModelRegistry::Load`
   (`LoadNemoChonkForCausalLM`, `nemochonk_registry.cpp:66-81`, which reads
   the mmap'd consolidated shards at `:77`) -> the engine ctor -> the BY-NAME
   serve refusal of `MakeNemoChonkForCausalLMKVCache`
   (`nemochonk_registry.cpp:150-159`). `NemoChonkForwardRefusal()`
   (`nemochonk_config.cpp:551`, declared `nemochonk.h:180`) loses its only
   caller (`model_loader.cpp:3599`) and is REMOVED with its assertions
   (`tests/vllm/models/test_nemochonk.cpp:575`, `:723-726`;
   `tests/vllm/models/test_nemochonk_tokenizer.cpp:235`) — the landed
   `NemoChonkWeightsRefusal` removal pattern. The parse-time FromModelDir
   refusals keep their entry and messages (`test_nemochonk.cpp:553`, `:578`,
   `:606`, and the WEIGHTS case). The comment block above the old throw
   (`model_loader.cpp:3576-3588`) is rewritten to state the new terminal
   state.
3. The weights reader's census accounting: the whole-block DSA refusal
   (`nemochonk_weights.cpp:199-202`) becomes an ENUMERATED SKIP — a tensor of
   a refused class is classified, counted, and not read, with the skip set
   asserted against the W0 census counts (zero unaccounted over the real
   index) — for the DSA-block tensors and the outside-`layers` classes the
   reader already skips (MTP, vision). The mechanism refusals stay where they
   are: the forward refuses a DSA sublayer by name
   (`nemochonk_forward.cpp:597`), the registry refuses a non-safetensors
   source by name (`nemochonk_registry.cpp:68-75`), the serve boundary refuses
   the engine step (`nemochonk_registry.cpp:150-159`).
4. `test_nemochonk_realckpt` (new, env-gated on the checkpoint path so CI
   never needs the asset — the `NEMOCHONK_FIXTURE_DIR` shape of
   `tests/CMakeLists.txt:128`): the real-checkpoint gates below.
5. The synthetic FromModelDir lift gate: a DSA-free synthetic NemoChonk
   directory (params.json + the W4 synthetic weight builder, no tokenizer
   files — the binding tolerates a directory that ships neither) driven
   through `LoadedEngine::FromModelDir` past the lifted guard to the NAMED
   serve refusal, extending the landed FromModelDir test pattern
   (`test_nemochonk.cpp:553-720`).
6. The docs rows change in the same change: `docs/USAGE.md:420` and
   `docs/FEATURES.md:233` (the W4 rows say the loader refusal "also stands";
   after this wave they say the loader loads and names the serve boundary,
   with the checkpoint pin and its sha256 verification recorded per
   `.agents/porting-a-model.md` §2.1).

OUT (named, so they are not discovered later):

- The engine serve: NO change to `MakeNemoChonkForCausalLMKVCache`
  (`nemochonk_registry.cpp:148-159`) — the by-name refusal IS the wave's
  terminal state; no KV/GDP paging spec, no scheduler or runner wiring, no
  sampling, no `LoadedEngine` serve of NemoChonk of any kind. Serving needs
  the paged GDP state, the prefill runner and the DSA consumer, and is owed
  (below).
- DSA itself (indexer `indexer.py:522` `MistralIndexerCache`, sparse consumer
  `sparse_mqa.py:718` `MistralSparseMQAAttention`): skipped and enumerated,
  never implemented. The REAL-WEIGHTS TOKEN GATE waits for it: both arms
  refuse at the first DSA sublayer (sublayer 5 in the published
  `M-M-M*EMEMEM*...` schedule, verified from the fixture pattern this
  session), so no real-weights token is claimable this wave.
- MTP (`mtp.py`), FP8 KV (`tests/fixtures/nemochonk/params.json:34`, the
  trunk `dsa.fp8_kv_cache`), MXFP4 keep-quant on TT (the W1 `## Owed`; this
  wave gates the checkpoint's OWN quantization through the EXISTING host
  dequant arm — MXFP8 `qscale_weight` sidecars and MXFP4 experts to bf16),
  the vision tower, GGUF k-quants (refused by name,
  `nemochonk_registry.cpp:68-75`), EXL3/NVFP4/FP8 weight arms (no reader
  exists; the refusal is the registry's non-safetensors arm), and paged
  KV/decode — unchanged from the W1-W4 `## Owed` lists.
- The Tekken tokenizer retention on the engine: the binding runs and its
  result stays discarded (the W0 `## Owed` remainder).
- Any throughput or performance claim. The gate is correctness and
  reachability; no axis number is claimed.

## Upstream chain

Primary reference: the Mistral vLLM fork
`mistral/Mistral5-NemoChonk-Preview` @
`16916ca8d880553d3fa46e40715654c1b6d2f2c3`
(`.agents/oracles/mistral5-vllm-fork.md`, `gateable = no`), read from
`/tmp/nemochonk-fork` at that head (re-verified this session). The forward
anchors are W4's and are unchanged at this head; the ones this wave consumes
were re-read line by line:

- `vllm/models/mistral/mistral_large5/nvidia/model.py:1153-1158`
  `MistralLarge5ForCausalLM.forward`, `gdp.py:684` `MistralGDPAttention`,
  `mlp.py:38-39` `_clamped_relu2` and `mlp.py:103-105`
  `ClampedReLU2FeedForward.forward`, `moe.py:277` `MistralLatentMoE` with
  `:431-432` its forward and `:254` `ClampedReLU2RoutedExperts`,
  `sparse_mqa.py:718` `MistralSparseMQAAttention`, `indexer.py:522`
  `MistralIndexerCache` — the W4 upstream chain, re-verified so this spec's
  skip/refuse decisions name live anchors.
- `vllm/transformers_utils/configs/mistral.py:587-596`: the MoE remap the
  parity pass audits — `use_load_balancing_bias` defaults True (`:587`),
  `router_bias_space` defaults `"score"` (`:588`), `renorm_strategy` defaults
  `"NORMALIZED_SIGMOID"` (`:589`) and maps to `scoring_func`/`norm_topk_prob`
  (`:590-596`).
- Upstream vLLM has NO NemoChonk refusal to mirror: upstream loads the
  checkpoint and serves it. The tree's refusal is W1's staged-slice record,
  and the lift restores upstream's ORDERING — the load completes, and what
  cannot run refuses BY NAME at the boundary that owns it. The refusal
  messages themselves are the tree's naming convention
  (`nemochonk_forward.cpp:443-447`, `nemochonk_registry.cpp:151-159`).

Local chain (verified at base `7350b821a`): the loader guard
`model_loader.cpp:3589-3600`; the host load branch `:3694-3727`; the engine
ctor's `kv_cfg_` initializer `:2352`; `MakeKVCacheResolved` `:1910-1940`;
`ModelRegistry::MakeKVCache` `model_registry.cpp:762-766`; the registered
factory `nemochonk_registry.cpp:66-171` (load `:66-81`, forward dispatch
`:106-121`, serve refusal `:148-159`, `REGISTER_VLLM_MODEL` `:171`); the
weights reader `nemochonk_weights.cpp:199-202`; the forward refusal
`nemochonk_forward.cpp:442-447` fired at `:597`; the census
`.agents/specs/nemochonk-nano-w0-config-and-census.md:163-203`.

## Our baseline

The W4 spec `## Evidence` (`.agents/specs/nemochonk-nano-tt-w4-forward.md:415-491`)
is the starting point, measured 2026-12-24 on the P150: the synthetic gate
TOKEN-EXACT (10, 2, 3) through `ModelRegistry::Load`/`Prepare`/`Forward`, the
last-row logits band at the final 0.001 (worst 5.74e-4), the three-mutation
set RED with byte-for-byte restores, FULL `test_tenstorrent_backend` 146
cases / 143 passed / 3 failed — two the dispositioned intermittents, the third
(`kTENSTORRENT batched decode RAC is capture-safe`, `:2634`) proven
base-carried by 3/3 fresh-base runs, NOT this row's regression — and canaries
w1 `55|55`, w2 `188|188`, w3 `48|48`, `test_nemochonk` `223|223`,
`test_nemochonk_forward` `59094|59094`, `test_model_registry` `1299|1299`.
Standing items this wave inherits:

- The full-suite gate stays "no case regressed vs base, all new cases green,
  every remaining failure named and dispositioned to its owning campaign"
  (`.agents/evidence/tt-unit-reds-20261220/lane/NOTES.md`). The count moves
  with the head, so the gate is the rule, not a number; the wave EXPECTS
  `test_nemochonk` assertion counts to move (the refusal-message assertions
  move with the lift, work item 2).
- The W2 pin adaptation (`kGdpDeltaRule` host-normalizes q/k) and the staged
  host carriers (wide-residual scalars, decay/beta derivation, o_norm group
  RMS, router post-processing) stand as recorded in the W4 `## Owed`.
- The RAC flake belongs to the staging-race owning campaign; this wave's FULL
  run reports, never repairs, it.

## Port map

1. `src/vllm/entrypoints/model_loader.cpp`: the lift (work item 2). The
   smallest possible diff: the guard `:3589-3600` shrinks to the binding
   `:3596-3598`, the comment `:3576-3588` restates the terminal state and
   names the owning issue. NO new refusal in the loader — the serve boundary
   in `nemochonk_registry.cpp:148-159` is the named refusal.
2. `src/vllm/model_executor/models/nemochonk_weights.cpp` +
   `src/vllm/model_executor/models/nemochonk_config.cpp` (census home): the
   reader's class-accounting skip (work item 3), with the skip counts
   validated against `CensusNemoChonk`/`ValidateNemoChonkCensus` so the real
   index gates as zero-unaccounted. A skipped class that the census cannot
   count is a named gap, not a silent skip.
3. `src/vllm/model_executor/models/nemochonk_config.cpp` +
   `include/vllm/model_executor/models/nemochonk.h`: remove
   `NemoChonkForwardRefusal` with its assertions; add whatever named refusals
   the parity pass found.
4. `tests/vllm/models/test_nemochonk.cpp` (and `_tokenizer.cpp`): the moved
   assertions plus the synthetic FromModelDir lift gate.
5. `tests/vllm/models/test_nemochonk_realckpt.cpp` +
   `tests/CMakeLists.txt`: the env-gated real-checkpoint target.
6. NO change to `src/vt/`, NO new OpId or registration, NO change to
   `nemochonk_registry.cpp`'s dispatch or serve refusal, NO change to any pin
   file — unless the real bytes find a defect, and then the smallest repair
   with the mutation proof.

## Tests to port

Upstream defines no NemoChonk loader test (the fork serves through vLLM's
ordinary loader), so the oracle is the tree's own records: the W0 census (the
60,861-name accounting) and the W4 synthetic gate. The new cases, each gated
separately:

| Case | Test | Oracle |
|---|---|---|
| 1 | `FromModelDir` on a synthetic DSA-free directory proceeds past the lifted guard and refuses at the serve boundary BY NAME (the `MakeNemoChonkForCausalLMKVCache` message) | the landed refusal text (`nemochonk_registry.cpp:150-159`) |
| 2 | the real checkpoint loads through `ModelRegistry::Load` (the registered entry): 60,861 tensors enumerated == present, zero unaccounted; the skip classes match the W0 census counts exactly; the loaded host weights are IDENTICAL on a CPU-destined and a TT-destined load | the W0 census table (`nemochonk-nano-w0-config-and-census.md:175-196`) |
| 3 | the first `ModelRegistry::Forward` call on the loaded REAL model refuses at the first DSA sublayer with the BYTE-IDENTICAL message on a CPU queue and a TENSTORRENT queue | the CPU arm's refusal (`nemochonk_forward.cpp:442-447`) |
| 4 | the parity-pass refusals (each found key refuses BY NAME with the fork's mapping cited) | `mistral.py:587-596` at `16916ca8` |
| 5 | `test_nemochonk_tt` re-runs green at the W5 head (the synthetic token-exact gate is untouched by the lift and must stay so) | the W4 recorded bands |

## Gates

Correctness first. This wave's gate proves the REAL CHECKPOINT is served as
far as the landed mechanisms reach — the load-through leg — and that the
refusals beyond it name themselves identically on both arms.

0. Checkpoint identity (step 0 of every real-checkpoint run): sha256 the 4
   shards + `tekken.json` and compare against W0's published LFS table
   (`nemochonk-nano-w0-config-and-census.md:576-582`). Verified 2026-12-24 on
   this host (all six match, ~45 s; recorded in `## Checkpoint pin`); the
   implementer re-runs it as the gate's first step, not as an inherited
   claim.
1. Focused (the wave's own gate): `test_nemochonk_realckpt` cases 2-3 green on
   this host against the staged artifact — the load through the REGISTERED
   entry, the census accounting zero-unaccounted, the refusal identity
   byte-exact across the device dispatch.
2. Focused (the lift's reachability): the synthetic FromModelDir gate (case 1)
   green through the production loader entry, NOT a hand-constructed engine.
3. Mutation of each claimed guarantee (scratch copy, byte-for-byte restore
   after each): (m1) restore the `model_loader.cpp:3599` throw — case 1 goes
   RED on the changed refusal text (the lift is load-bearing); (m2) re-arm
   the reader's whole-block DSA refusal — case 2 goes RED (the accounting
   skip is what the real load exercises); (m3) drop one skipped tensor from
   the accounting — case 2 goes RED on zero-unaccounted; (m4) change the
   forward's DSA refusal index by one — case 3 goes RED on both arms (the
   identity gate measures the refusal, not a caught exception).
4. Config-parity gate: the audit table complete over every
   `nemochonk_config.cpp` key; each discrepancy refused or filed; the
   existing `test_nemochonk` parse-refusal cases stay green.
5. Full: `test_tenstorrent_backend` — no case regressed vs base `7350b821a`;
   the dispositioned set is the only allowed failures. Landing baseline:
   146 cases / 143 passed / 3 failed (all three named above).
6. Blast-radius canaries (the rule, not frozen numbers — the lift moves
   `test_nemochonk` counts by design): `test_qwen4_exp_tt` w1 / w2 / w3 and
   `test_model_registry`, `test_nemochonk_forward`, `test_nemochonk_tt` — no
   regression vs the recorded baseline (w1 `55|55`, w2 `188|188`, w3 `48|48`,
   `1299|1299`, `59094|59094`, `3|50`), all new cases green.
7. Records: `scripts/agent-issue-index.py --refresh`,
   `scripts/check-agent-record.py`, `scripts/check-commit-style.py --range
   origin/main..HEAD`, `scripts/check-commit-trailers.py --range
   origin/main..HEAD`, `scripts/check-pr-size.py --base origin/main --head
   HEAD`, `scripts/agent-preflight.sh --staged`.

Device protocol for the device-needing runs (cases 3's TT leg needs only a
constructed queue — the refusal fires before device work in its block — but
the FULL suite and `test_nemochonk_tt` need the P150): `flock -x
"$HOME/gpu.lock"`; `luwen reset` plus a 15 s settle; `rm -f
/dev/shm/TT_UMD_LOCK.* /dev/shm/tt_device_*_memory`; wipe
`~/.cache/tt-metal-cache/*`; source-root CWD;
`TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/
tt-metalium`; `taskset -c 32-63`. Logs under `/tmp/nemochonk-tt-w5-logs/`.

Build (the W4 recipe with its recorded deviation carried and re-checked at
build time): `cmake -S . -B /tmp/nemochonk-tt-w5-build
-DVLLM_CPP_TENSTORRENT=ON
-DCMAKE_PREFIX_PATH="/tmp/ttmetal-freshen-20261218/install/lib64/cmake;/
tmp/ttmetal-freshen-20261218/install/share/cmake"
-DVLLM_CPP_WITH_DIARIZATION=OFF -DCMAKE_BUILD_TYPE=Release
-DCMAKE_CXX_FLAGS=-Wno-error=deprecated-declarations` plus the
`-Wno-error=cpp` the W4 Evidence recorded
(`nemochonk-nano-tt-w4-forward.md:423-432`); drop either flag in the record
if the pin lane has repaired the named files.

## Checkpoint pin

The artifact is STAGED, COMPLETE and VERIFIED on this host — no download is
needed and none is authorized by this spec. The pin, per
`.agents/porting-a-model.md` §2 and §2.1:

- Repo and revision: `mistralai/NemoChonk-Nano-95B-A7B-Preview` @
  `9cd610c3f4de49ebdaed5ca745acee74757713d6` (the W0 pin,
  `nemochonk-nano-w0-config-and-census.md:25`; the local HF cache
  `refs/main` carries the same commit, read 2026-12-24).
- Local path: `/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview`
  (first-party Mistral release, not a third-party re-quant).
- Files and exact sizes (stat, 2026-12-24): `params.json` 3,908 B —
  BYTE-IDENTICAL to `tests/fixtures/nemochonk/params.json` (`diff` empty);
  `consolidated.safetensors.index.json` 5,169,469 B (60,861 tensors,
  `metadata.total_size` 63,283,851,710); `tekken.json` 33,528,416 B; shards
  `consolidated-00001..00004-of-00004.safetensors` = 19,998,636,842 /
  19,978,548,978 / 19,998,712,196 / 3,314,684,526 B (63,290,582,542 B on
  disk). Structural integrity verified per shard: each file size equals
  8-byte header length prefix + header + max data end, and each header's
  tensor count equals its `weight_map` count (19,285 / 22,578 / 16,962 /
  2,036).
- sha256 (measured 2026-12-24 on this host, all matching W0's published LFS
  table at `nemochonk-nano-w0-config-and-census.md:576-582`):
  `f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e`,
  `6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e`,
  `c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5`,
  `259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54`,
  tekken `27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c`,
  params `71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297`.
- The artifact's OWN quantization is the arm this wave gates: MXFP8
  `qscale_weight` sidecars dequantized at the 1x32 block and MXFP4 routed
  experts with E8M0 `weight_scale`, through the landed host dequant readers
  (`LoadNemoChonkSafetensors`, `nemochonk_weights.cpp:140` per the W0/W1
  records). Quantized arms refused or owed BY NAME: MXFP4 keep-quant on TT
  (W1 `## Owed`), GGUF k-quants (`nemochonk_registry.cpp:68-75`), EXL3 /
  NVFP4 / FP8 weights (no reader; the registry's non-safetensors refusal
  names it), FP8 KV (`params.json:34`).
- Other local artifacts named so a reader knows what they are
  (`.agents/porting-a-model.md` §2.1): the sibling scene dir
  `NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL` is INCOMPLETE (shards 1-3
  16 MB/0 B/0 B) and UNUSABLE; `unsloth-NemoChonk-Nano-95B-A7B-Preview-GGUF`
  (third-party quant, mmproj + MTP Q8_0 GGUFs) belongs to the refused GGUF
  arm; `TandemLLM-NemoChonk-EXL3-H2-MXFP4` (third-party exllamav3 layout) is
  a format the tree has no reader for. None is gated here.
- Host requirement for the real-checkpoint gates, measured 2026-12-24: the
  load needs the 63.3 GB read (1.8 GB/s measured on the shard volume, ~35-60 s
  I/O) plus the dequantized host weights (the MXFP4 experts double their
  bytes to bf16; budget ~100 GB resident) — this host reports 255 GB total /
  220 GB available (`free -g`). A host without that memory cannot run cases
  2-3; that is a stated environment requirement, not a waiver.

## Dependencies

- The W1-W4 waves are landed on `origin/main` (verified at base `7350b821a`:
  the dispatch `nemochonk_registry.cpp:106`, the TT arm
  `nemochonk_tt_forward.cpp`, the serve refusal `:148-159`); no rebase debt.
- The staged checkpoint (above) — present and verified; NO download authority
  is needed or requested by this wave. Downloads remain outside the
  implementer lane's authority generally; nothing here fetches anything.
- The pinned TT-Metal install at `/tmp/ttmetal-freshen-20261218/install`
  (Substrate pin below) for the FULL suite and the synthetic gate re-run.
- The loader-wiring issue `ISSUE-LOCAL-01MA7KVDZ02818NQF353P7S424` is the
  record this wave discharges the LOAD half of; its serve half (the
  end-to-end leg and the DSA consumer) stays OPEN and is NOT a dependency of
  this wave — it is this wave's successor.
- The disposition record `.agents/evidence/tt-unit-reds-20261220/lane/
  NOTES.md` remains the full-suite allowlist.

## Work breakdown

1. The config-parity pass (audit table; refusals for found gaps; the W1 CPU
   spec's Owed bullet discharged in the same change).
2. The loader lift + `NemoChonkForwardRefusal` removal + the moved
   assertions (the smallest diff to `model_loader.cpp`; the comment rewrite).
3. The reader's census-accounting skip with its zero-unaccounted validator.
4. The synthetic FromModelDir lift gate + the four mutations.
5. `test_nemochonk_realckpt` + the real-checkpoint gates on the staged
   artifact (sha256 step 0).
6. FULL suite + canaries on the P150 under the device ritual.
7. Records: this spec's `## Evidence` + `## Now`; the W5 issue's resolution;
   the loader-wiring issue's dated pointer; `docs/USAGE.md:420` and
   `docs/FEATURES.md:233`; the coordination/matrix cells.

## Risks / decisions

- **The lift's terminal state is a REFUSAL, and the spec must not oversell
  it.** After this wave a user entry LOADS the real 95B checkpoint and then
  refuses the engine step by name (`nemochonk_registry.cpp:150-159`); the
  forward refuses the real model's 8 DSA sublayers at the first one. No
  NemoChonk token is generated from a USER entry, and none is claimable until
  the DSA consumer and the serve wiring land. The commit body, PR body and
  docs rows state this remainder explicitly (AGENTS.md "Nothing lands dead"):
  the load-through leg is what lands; the serve leg is owed to
  `ISSUE-LOCAL-01MA7KVDZ02818NQF353P7S424` and `## Owed` below.
- **The 63 GB load before the serve refusal is a deliberate cost.** The
  alternatives — a cheap pre-I/O serve gate in the loader, or skipping the
  refused classes' VALUES lazily — are recorded as the follow-up lane's
  options, not this wave's. The load leg is the point: it is what the
  real-checkpoint gate proves, and the census accounting needs the full read
  path.
- **The census accounting must not weaken a refusal.** Skipping a refused
  class's VALUES is not skipping its ACCOUNTING: every skipped tensor is
  counted against the W0 census, and mutation m2 proves the whole-block
  refusal's removal is what the real load exercises. A tensor the classifier
  calls `kUnknown` on the real index STOPS the gate (a stop condition below),
  it is never silently skipped.
- **The parity pass may find a discrepancy that changes forward semantics on
  real weights** (the three review-found gaps were all real). Each becomes a
  named refusal or a filed issue — never a silent parser widening, and never
  a forward change riding a records wave.
- **The refusal-message assertions move; the parse-time refusals stay.** The
  FromModelDir cases that assert `NemoChonkForwardRefusal`
  (`test_nemochonk.cpp:575`, `test_nemochonk_tokenizer.cpp:235`) are the
  lift's collateral; the parse-time cases (`:553`, `:578`, `:606`, the
  WEIGHTS case) keep their entry and their messages byte-for-byte.
- **The pin is not this wave's.** A pin-caused red is reported against the
  pin-advance lane, never repaired silently here.
- **bf16 rounding points stay part of the oracle** for any code the real
  bytes force the reader arm to touch (`RoundVec`, `nemochonk_forward.cpp:40`
  and its call sites) — the load-through leg must not perturb the synthetic
  gate (case 5 proves it did not).

## Stop conditions

- An unclassifiable tensor (`kUnknown`) on the real index stops the wave at a
  named gap; the classifier grows only with a W0-census-cited anchor, never
  to make a red gate green.
- A reader defect on the real bytes (an MXFP8 sidecar or MXFP4 real-shape
  mismatch) is the smallest repair with the mutation proof; a defect in the
  landed dequant CONTRACT itself is a NEEDS_DECISION report, not a silent
  contract change in a loader wave.
- A parity-pass finding that would change what the forward computes is
  NEEDS_DECISION; a finding that only tightens a refusal is in scope.
- A mutation that stays GREEN is a coverage hole, not a pass.
- The wave does not grow into the engine serve, DSA, MTP, FP8 KV, MXFP4
  keep-quant, the vision tower, or GGUF; a discovery that forces one belongs
  in a NEEDS_DECISION report, not a silent scope change.

## Evidence

All measured 2026-12-24 on the P150 host, worktree `/tmp/nk-w5`, build
`/tmp/nk-w5-build` (`-DVLLM_CPP_TENSTORRENT=ON -DVLLM_CPP_CUDA=OFF`, Release,
`-Wno-error=deprecated-declarations -Wno-error=cpp` both needed).

### Step 0 - checkpoint identity

`sha256sum -c` over the 4 shards + `tekken.json` + `params.json` against the
spec's Checkpoint pin / the W0 LFS table: **all six OK in 69 s**
(`/tmp/nk-w5-logs/step0-sha256.log`). The re-run is the gate's first step per
this spec's Gates 0.

### Work item 1 - the config-parity audit (fork `mistral.py` @ `16916ca8`)

Read line by line against `/tmp/nemochonk-fork` (head `16916ca8`, re-verified).
Every key `ParseNemoChonkParamsJson` reads, with required / default / allowed
value:

| Key | Fork mapping | Pinned value | Verdict |
|---|---|---|---|
| `max_position_embeddings` | `max(mpe or 0, max_seq_len or 128_000)` (:509-513) | 1,048,576 (no `max_seq_len`) | parity; local refuses the `max_seq_len` spelling outright (strict) |
| `layer_naming_convention` | required `megatron` (:520-525) | `megatron` | parity (both refuse others) |
| `ffn_type` | required `squared_relu` (:521) | `squared_relu` | parity (both refuse others) |
| `nope` | required `nope` (:522) | `nope` | parity |
| `squared_relu_tanh_clamp_scale` | -> `activation_tanh_clamp_scale` (:530-532) | 16.0 | parity |
| `hybrid_layer_pattern` | -> `layer_types`/`ffn_layer_types`, `num_hidden_layers = len(layer_types)` (:533-546) | 72 chars | parity; local HfConfig carries the 40-block count |
| `gdp.*` | -> `linear_*` (:565-572); requires equal heads + `mamba2` + softplus (:560-563) | 24/24/128/64/4/3, `mamba2`, softplus, `lower_bound` null | parity; local also REQUIRES the `decay` block (fork falls back to `gdp.decay_lower_bound` when absent) - strict, pinned carries the block |
| `residual.wide_residual` | -> `num_residual_streams` / `wide_residual_max_forget` (:574-576) | 3 / 0.1 | parity |
| `moe.num_experts`, `num_experts_per_tok`, `expert_hidden_dim`, `expert_latent_dim` | -> `n_routed_experts` etc. (:579-582) | 512 / 10 / 4096 / 768 | parity |
| `moe.num_shared_experts` | default 1 (:583) | 1 | parity; local requires (fork defaults) |
| `moe.routed_scale` | default 1.0 (:584) | 3.16 | parity; local requires (fork defaults) |
| `moe.num_expert_groups`, `num_expert_groups_per_tok` | -> `n_group` / `topk_group` (:585-586) | 1 / 1 | **REFUSAL ADDED**: the fork routes the grouped top-k; the NemoChonk router is single-group, so any other value is an unimplemented arm and refuses by name |
| `moe.use_load_balancing_bias` | default True (:587) | true | parity (the router's `None`-bias mirror) |
| `moe.router_bias_space` | config default `score` (:588); model domain `Literal["logit","score"]` (nvidia/moe.py:46) | `score` | **REFUSAL ADDED**: a third value used to fall into the logit branch silently |
| `moe.renorm_strategy` | -> `scoring_func`/`norm_topk_prob` (:589-596) | `NORMALIZED_SIGMOID` | parity on the pinned value; the local refusals of `WEIGHTS` and every other value are the recorded tightening |
| `moe.experts_fake_quant` | the fork never reads it (params-side only) | `mxfp4` | **REFUSAL ADDED**: the reader's routed-expert arm is MXFP4-only; another declared value would be misread |
| `moe.shortcut_moe_pos1`, `expert_latent_rms_norm` | required true (:523-529) | true / true | parity (both refuse false) |
| `moe.first_k_dense_replace`, `route_every_n`, `expert_parallel`, `expert_model_parallel` | ignored by the ML5 remap (first_k_dense_replace is computed from `ffn_layer_types`) | 0 / 1 / 1 / 1 | no-op values, carried in `raw` |
| `dsa.topk` | mapped when truthy (:600-601) | 2048 | parity; the local (0, 2048] cap is local-strict, pinned sits at the cap |
| `dsa.n_heads`, `head_dim`, `norm_eps`, `fp8_indexer`, `fp8_kv_cache` | mapped with defaults (:602-606) | 4 / 128 / 1e-6 / true / true | parity; every fork-defaulted value is present, so the local `Req*` strictness changes nothing |
| `dsa.sharing` | expanded + per-layer default when absent (:618-634) | 72 entries, 8 `full` | parity; local requires exactly n_layers entries (no broadcast), strict |
| `dsa.match_nope` / `rope_head_dim` / `ssmax_scaling` | aliases (:657-681) | true / 0 / false | parity; local requires `match_nope` true (the W0 invariant) |
| `unemb_logits_in_fp32` | -> `head_dtype = float32` (:636-637) | **true** | parity HOLDS: both tree arms already run the head matmul at kF32 unrounded (`nemochonk_forward.cpp:637`, `nemochonk_tt_forward.cpp:596`) |
| `mtp.*` (norm_strategy, dspark, index_share_for_mtp_iteration, ...) | fork's MTP-path refusals (:853-861, :641-644) | megatron / null / absent | owed arm (MTP refused downstream); no parser change this wave |
| `vision_encoder.*` (17 keys, 10 read) | the fork's vision config path | the tower is refused downstream (reader skip + Owed) | owed arm; no parser change |
| `quantization` activation/indexer/KV keys | - | qdynamic_act, qformat_act, BLOCK, quantize_attn_projections, quantize_indexer_q_projection, quantize_kv_a | activation-quant / DSA-FP8-indexer / FP8-KV owed arms; the read keys are validated |
| `kv_sharing`, `lerope`, `yarn`, `ragged_attention`, `softmax_tanh_gating`, `llama_4_scaling`, `q_lora_rank`, `qk_nope_head_dim`, `qk_rope_head_dim`, `kv_lora_rank`, `v_head_dim` | accepted, unused at the pin | null / false | no-op, carried in `raw` |

Findings beyond the spec's named remap: the three refusals above (grouped
routing, router bias space, experts fake quant). None changes what the forward
computes on the pinned checkpoint; each tightens a silent path. The W1 `## Owed`
precondition bullet is discharged.

### Work item 2 - the loader lift

`model_loader.cpp`: the `IsNemoChonkConfig` guard shrank to the Tekken binding
(`LoadNemoChonkTokenizer` still runs before any shard open); the comment
restates the terminal state and names the owning issue. `NemoChonkForwardRefusal`
is removed with its declaration (`nemochonk.h`) and its three assertion sites
(`test_nemochonk.cpp` x4 assertions in 2 cases, `test_nemochonk_tokenizer.cpp`
x2 assertions). The parse-time FromModelDir refusals keep their entry and
messages byte-for-byte (the latent-norm, shortcut-pos1, naming-convention,
ffn-type and renorm cases all still pass).

### Work item 3 - the reader's census accounting

`nemochonk_weights.cpp`: the whole-block DSA refusal and the MTP/vision
refusals became skip+count. `NemoChonkLoadCensus` (on `NemoChonkHostWeights`)
counts every skipped tensor per its W0 census class; the reader's final check
enforces `loaded + skipped == tensor count` (zero unaccounted). `kUnknown`
still refuses by name. The forward's `NemoChonkRefuseDsa`
(`nemochonk_forward.cpp`) and the serve refusal are untouched.

### Work item 4 - the synthetic lift gates

`test_nemochonk.cpp` 19 cases / **238|238** (was 223|223; the moved assertions
plus 4 new cases): the synthetic DSA-free directory through
`LoadedEngine::FromModelDir` refuses with the byte-identical
`MakeNemoChonkForCausalLMKVCache` message (the load-through proof); the `M*`
directory loads (the DSA block skipped) and refuses at the same boundary; the
three parity refusals.

### Work item 5 - the real-checkpoint gate

`test_nemochonk_realckpt` (new target, env-gated on `NEMOCHONK_REALCKPT_DIR`):
case 1 (artifact identity + W0 census over the REAL index) **77|77 green** -
`params.json` byte-identical to the fixture, 60,861 names, per-shard header
counts 19,285 / 22,578 / 16,962 / 2,036, per-class census counts equal to the
committed fixture, `ValidateNemoChonkCensus` green, first DSA sublayer 5. Case
2 (the registered load-through, the accounting-vs-census assertions, and the
both-arms DSA-refusal identity at sublayer 5) is WRITTEN and opt-in.

**THE LOAD LEG IS BLOCKED ON THIS HOST - the wave's one NEEDS_DECISION.** The
real shard headers pin the routed experts at `w1` packed `U8 [4096, 384]` =
4096x768 params; per expert w1+w2 = 6.29 M params; 512 experts x 28 MoE layers
= 90.2 G params. The landed reader materializes every expert as f32
(`DequantMxfp4ToF32` -> `std::vector<float>`), so a full load is **~381 GB
resident anon** (361 GB experts + ~20 GB everything else) plus the 63 GB
reclaimable shard mmap. This host reports 274 GB RAM / 224.7 GB available and
268 GB swap with only 187.6 GB free (87 GB already in use by other sessions;
CommitLimit 402 GB). The spec's Checkpoint pin budgeted "~100 GB resident",
which does not match the landed f32 dequant contract (8x the packed bytes, not
2x). The load leg was NOT run: an attempt would thrash/OOM a shared host. Per
this spec's stop conditions that is a NEEDS_DECISION report, not a silent
contract change in a loader wave; the successor options (bf16 expert storage,
the deferred-expert streaming the Qwen3.6-35B MoE loader uses, or a
big-memory host) are the operator's call. Case 2 stays behind
`NEMOCHONK_REALCKPT_LOAD=1` with the requirement recorded in its file header.

### Gates

Focused, on this host: `test_nemochonk` **238|238** (19 cases; was 223|223,
moved by design), `test_nemochonk_tokenizer` **101|101**, `test_model_registry`
**1299|1299**, `test_nemochonk_forward` **59096|59096** (was 59094; the moved
loader-refusal case), `test_nemochonk_tt` **3 cases / 50|50** under the device
ritual, `test_nemochonk_realckpt` **77|77** + 1 skipped (the opt-in leg).
Canaries and FULL: see the final gate lines in the PR body / the row records.

## Substrate pin

The W1 spec is the authority; restated here so this file stands alone:

| Field | Value |
|---|---|
| Advance target | `9cca6a3e893c625085ba2b51efc9691eda72841e` (`origin/main`, 2026-12-18, `v0.85.0-dev20261207-739-g9cca6a3e893`; `.agents/evidence/tt-metal-pin-advance-20261218/PROCESS.md:20`) |
| Portability commits on top | 3; source head actually built `6d4d8323dc5` |
| Version string | `0.85.0-dev20261207+742.6d4d8323dc` |
| Install prefix | `/tmp/ttmetal-freshen-20261218/install` |
| Runtime root | `TT_METAL_RUNTIME_ROOT=/tmp/ttmetal-freshen-20261218/install/libexec/tt-metalium` |
| Tree pin | `src/vt/tenstorrent/tenstorrent_internal.h:138` still names `bfd2468bf19`; the advance lane owns the reconciliation |

## Git integration

One pull request carrying this spec, the issues and the implementation — the
recorded default in `.agents/developer-preferences.md` (`## Git integration`,
"one PR for spec and implementation"). The coordinator may override before the
PR opens; do not ask again for this row.

## Owed

- The serve half of the loader wiring: the engine step for NemoChonk (the
  paged GDP recurrence state, the prefill-runner arm that drives the
  cacheless forward, sampling) — owned by the loader-wiring issue, which the
  W1 CPU spec's `## Owed` owns
  (`.agents/specs/nemochonk-nano-w1-cpu-text-forward.md:400-428`, the issue's
  one owning spec); the serve refusal
  (`nemochonk_registry.cpp:150-159`) stays the terminal state until it lands.
- THE REAL-WEIGHTS TOKEN GATE: a greedy-decode token gate on the pinned 95B
  checkpoint through the registered entry, CPU vs TT — blocked by the DSA
  consumer (both arms refuse at sublayer 5, the first `*` in the published
  schedule); it lands with the DSA wave, on
  this spec's pinned artifact. The W1 CPU spec's "end-to-end leg on real
  weights" Owed bullet resolves into THIS line (the download it was pending
  is staged and pinned above).
- THE REAL-WEIGHTS LOAD LEG (the registered load-through of the FULL 60,861
  tensors, this wave's case 2/3): BLOCKED on capacity, not on behavior — the
  landed f32 expert materialization needs ~381 GB resident (measured from the
  real shard headers, `## Evidence`), which this 274 GB host cannot hold. The
  test cases are written and opt-in (`NEMOCHONK_REALCKPT_LOAD=1`); landing the
  leg needs either a big-memory host or a storage-contract change (bf16
  experts, or the deferred-expert streaming the Qwen3.6-35B MoE loader uses) —
  an operator decision, recorded in the W5 issue.
- DSA on TT (indexer `indexer.py:522` + sparse consumer `sparse_mqa.py:718`),
  MTP, FP8 KV (`params.json:34`), MXFP4 keep-quant, the vision tower, GGUF
  k-quants, EXL3/NVFP4/FP8 weight arms, and paged KV/decode — unchanged from
  the W1-W4 `## Owed` lists.
- The device o_norm carrier, the device decay/beta arm, and the pinned-scale
  MoE carrier — unchanged from the W3/W4 `## Owed`.
- The Tekken tokenizer retention on the engine (the W0 `## Owed` remainder):
  the binding runs at `model_loader.cpp:3596-3598` and its result stays
  discarded.

## Now

The W5 lift LANDED its code and its synthetic + identity/census gates
(2026-12-24): the loader guard is lifted to the Tekken binding,
`NemoChonkForwardRefusal` is gone with its assertions, the reader skips and
census-counts the owed classes (zero unaccounted), the config-parity pass
landed three named refusals, and `test_nemochonk_realckpt` case 1 is green on
the staged artifact (77|77; sha256 re-verified, all six OK). Gate lines:
test_nemochonk 238|238, tokenizer 101|101, model_registry 1299|1299,
nemochonk_forward 59096|59096, nemochonk_tt 3 cases 50|50, realckpt 77|77 (+1
skipped opt-in leg); canaries w1/w2/w3 and FULL at the recorded baselines.
ONE NEEDS_DECISION is open: the real-weights LOAD leg is capacity-blocked
(~381 GB resident vs 224.7 GB available; `## Evidence` has the arithmetic) —
the operator picks between a big-memory host and a storage-contract change.
The wave is back with the operator for that call; the serve half stays owed to
the loader-wiring issue.
