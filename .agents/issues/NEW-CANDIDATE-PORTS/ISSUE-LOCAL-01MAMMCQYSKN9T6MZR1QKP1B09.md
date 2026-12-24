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

-
