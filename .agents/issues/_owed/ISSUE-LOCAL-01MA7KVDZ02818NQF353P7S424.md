ID: ISSUE-LOCAL-01MA7KVDZ02818NQF353P7S424
Title: NemoChonk: the loader is not wired to the W1 CPU text forward
Row: -
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-19
Updated: 2026-12-20
Closed: -

## Problem

Nothing above `ModelRegistry::Forward` reaches `NemoChonkForward` (`src/vllm/model_executor/models/nemochonk_forward.cpp`) on row `NEW-CANDIDATE-PORTS`. The production entry point `LoadedEngine::FromModelDir` throws `NemoChonkForwardRefusal()` for every NemoChonk model directory whose tokenizer binding succeeds (the binding runs first inside the same guard since `c68008bfb`) at `src/vllm/entrypoints/model_loader.cpp:3589-3600` (`:3581-3592` at `3faf26b83`). That throw follows the params.json parse and `ModelRegistry::Resolve` and precedes every shard open and `ModelRegistry::Load`. W1 added the consolidated safetensors reader `LoadNemoChonkSafetensors` and the CPU text forward behind the registered factory (`src/vllm/model_executor/models/nemochonk_registry.cpp`). Two records were stale at `3faf26b83` as a result. The comment above the throw said that the factory behind the registration refuses by name as well, and the factory reads the layout. The refusal message at `src/vllm/model_executor/models/nemochonk_config.cpp:498-506` said that the FORWARD is not implemented in this build, and the CPU forward exists and is verified on synthetic configs. The rule `Nothing lands dead` in `AGENTS.md` lets a staged slice land unreached only when the commit body and the pull request body name what is unreached, the row ID that owns the wiring and the issue that tracks it, and the row's spec lists it under `## Owed`. The spec `.agents/specs/nemochonk-nano-w1-cpu-text-forward.md` listed no such entry. Consequence: a user who reached the refusal read that no forward exists, and the record did not name the hop that is owed. One change on 2026-12-19 corrected the records. The message states that the CPU text forward exists for synthetic configs and that this loader is not wired to it. The comment above the throw states what the factory refuses. The W1 spec lists this hop under `## Owed`. The refusal stays. The forward refuses the 8 DSA sublayers by name, the weight loader refuses a DSA block whole (`src/vllm/model_executor/models/nemochonk_weights.cpp:199-202`), and the end-to-end leg on the real checkpoint is pending, so a load that passes this throw can only refuse later. This issue stays OPEN and tracks the wiring: lift the `FromModelDir` refusal after the real-weights end-to-end leg and the DSA consumer land.

2026-12-19: a second request rides on the same refusal. Before the `FromModelDir` refusal is lifted, run a config-parity pass of `src/vllm/model_executor/models/nemochonk_config.cpp` against `vllm/transformers_utils/configs/mistral.py` in the Mistral fork at `16916ca8`, covering the required, default and allowed value of every key. Three parser discrepancies were found one at a time by review after W1, and each was found by reading one key against the fork rather than by a pass over all of them. The latest two, `moe.renorm_strategy` and `moe.use_load_balancing_bias`, are closed by `ISSUE-LOCAL-01MA7TD6A4NQC9ECJC07RF9RPD`. The same request is listed under `## Owed` in `.agents/specs/nemochonk-nano-w1-cpu-text-forward.md`. The wiring request above is unchanged, and this issue stays OPEN.

## Resolution

-
