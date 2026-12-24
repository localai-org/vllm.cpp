ID: ISSUE-LOCAL-01MAMMCQYSKN9T6MZR1QKP1B09
Title: NemoChonk TT W5: lift the real-checkpoint loader refusal so the registered factory serves the published checkpoint
Row: NEW-CANDIDATE-PORTS
State: OPEN
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-24
Updated: 2026-12-24
Closed: -

## Problem

The fifth Tenstorrent wave of the NemoChonk TT plan lifts the real-checkpoint loader refusal. W4 made the staged GDP ladder reachable from ModelRegistry::Forward on a synthetic checkpoint (token-exact vs the CPU arm); the production loader still throws NemoChonkForwardRefusal() unconditionally at src/vllm/entrypoints/model_loader.cpp:3589-3600 before any shard is opened, the weights reader refuses a DSA block whole (src/vllm/model_executor/models/nemochonk_weights.cpp:200-204), and no real checkpoint has ever been loaded. The published artifact is staged locally at /mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview (mistralai/NemoChonk-Nano-95B-A7B-Preview @ 9cd610c3f4de49ebdaed5ca745acee74757713d6; 60,861 tensors over 63,283,851,710 tensor bytes in 4 shards; params.json byte-identical to tests/fixtures/nemochonk/params.json; all 4 shard sha256s and tekken.json verified 2026-12-24 against the published LFS table recorded in .agents/specs/nemochonk-nano-w0-config-and-census.md:576-582). IN: remove the unconditional throw (keep the Tekken binding; the serve boundary is the existing by-name MakeNemoChonkForCausalLMKVCache refusal the engine ctor reaches through kv_cfg_); make the weights reader enumerate and skip the DSA/MTP/vision census classes with counts asserted against the W0 census (zero unaccounted) instead of refusing the block whole, the mechanism refusal staying at the forward; gate the real checkpoint through the registered entry (ModelRegistry::Load, then Forward's DSA refusal identity at sublayer 3 on CPU and TT); run the config-parity pass of nemochonk_config.cpp against fork mistral.py at 16916ca8 that the W1 CPU spec ## Owed names as a precondition of this lift. A real-weights token gate stays impossible until the DSA consumer lands - both arms refuse DSA at sublayer 3 (nemochonk_forward.cpp:597) and the engine serve boundary refuses (paged GDP state and the prefill runner are owed) - so it stays Owed with those pieces. Spec: .agents/specs/nemochonk-nano-tt-w5-realckpt.md.

## Resolution

2026-12-24 (the fresh implementer run, branch
`row/NEW-CANDIDATE-PORTS-nemochonk-tt-w5-realckpt`): the loader lift, the
reader's census accounting and the config-parity pass LANDED; the real-weights
LOAD leg is BLOCKED on capacity and stays in this issue.

- Step 0 re-run: all 4 shard sha256s + `tekken.json` + `params.json` OK in 69 s
  against the W0 LFS table (`/tmp/nk-w5-logs/step0-sha256.log`).
- The lift: `model_loader.cpp` guard shrank to the Tekken binding;
  `NemoChonkForwardRefusal` removed with its assertions; the serve boundary
  (`MakeNemoChonkForCausalLMKVCache`) is the untouched terminal state.
- The census accounting: `nemochonk_weights.cpp` skips and counts DSA blocks /
  MTP / vision per W0 class (`NemoChonkLoadCensus`), zero unaccounted enforced
  in the reader; `kUnknown` still refuses; the forward's DSA refusal and the
  serve refusal untouched.
- The config-parity pass (fork @ `16916ca8`): audit table in the spec's
  `## Evidence`; three named refusals added (grouped MoE routing
  `mistral.py:585-586`, router bias space domain `nvidia/moe.py:46`, experts
  fake-quant arm); `unemb_logits_in_fp32=true` parity verified (both arms run
  the head matmul kF32).
- Gates on this host: `test_nemochonk` 238|238, `test_nemochonk_tokenizer`
  101|101, `test_model_registry` 1299|1299, `test_nemochonk_forward` 59096|59096,
  `test_nemochonk_tt` 3 cases / 50|50 (device ritual),
  `test_nemochonk_realckpt` case 1 (identity + W0 census on the REAL index)
  77|77, canaries w1 55|55 / w2 188|188 / w3 48|48, FULL `test_tenstorrent_backend`
  at the recorded dispositioned baseline.
- **BLOCKED (NEEDS_DECISION to the operator):** the full real-weights
  load-through (this issue's registered-load leg) needs ~381 GB resident with
  the landed f32 expert materialization (90.2 G expert params x 4 B, from the
  real shard headers: `w1` packed `U8 [4096, 384]`, 512 experts x 28 layers)
  against 224.7 GB available + 187.6 GB free swap here; the spec's ~100 GB
  budget does not match that contract. NOT run — an attempt would thrash/OOM a
  shared host. Cases are written and opt-in (`NEMOCHONK_REALCKPT_LOAD=1`);
  landing the leg needs a big-memory host or a storage-contract change (bf16
  experts / deferred-expert streaming), which is this issue's next decision.
  The forward-refusal identity at sublayer 5 on REAL weights rides the same
  blocked leg.
