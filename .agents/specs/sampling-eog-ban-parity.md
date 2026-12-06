# SAMPLE-CORE slice: opt-in llama.cpp EOG-ban parity for `ignore_eos`

Issue: ISSUE-LOCAL-01M969Q1M1GK8RHDVKC6KFTMJY
Row: SAMPLE-CORE (roadmap C7, sampling controls)

## Scope

Make the two primary upstreams' conflicting `ignore_eos` semantics selectable:

- DEFAULT — vLLM semantics (byte-neutral today): `ignore_eos` guards the
  stop-check only; EOG tokens remain fully samplable. Unchanged.
- OPT-IN — llama.cpp parity: when `ignore_eos` is set AND the parity knob is
  active, every EOG token gets a `-inf` logit bias at the sampling seam.

Out of scope: changing any default-path byte, the OpenAI protocol surface, or
any checker.

## Upstream anchors

- vLLM `vllm/sampling_params.py:670-692` (`update_from_generation_config` @
  pin a7c23ac96d): `ignore_eos` excludes eos ids from the stop sets only; the
  sampler's logits are untouched.
- llama.cpp stock master `common/common.cpp:1364-1376` (NOT fork-specific —
  the kolibri campaign's "fork-specific" attribution was wrong; the kolibri
  oracle build llama.cpp PR #32891 behaves like stock): under `ignore_eos`,
  every EOG token gets a `-inf` bias inserted into the active biases
  (`logit_bias_eog`), i.e. after logits, before sampling.

## Design

The seam mirrors llama.cpp's MECHANISM, not just its outcome: llama.cpp
inserts the ban into the active per-token biases, so we insert it into
`SamplingParams::logit_bias` — the same map the engine already feeds to
`apply_logit_bias` (sampler.cpp:435, after min_tokens, before penalties).

Where: `InputProcessor::UpdateFromGenerationConfig`
(src/vllm/v1/engine/input_processor.cpp:176-209) — the unit that already
resolves `ignore_eos` and owns the engine's EOG set:
`generation_config_eos_ids_` = primary eos + secondary generation-config eos
ids (config.json / generation_config.json / tokenizer_config fallback). That
set is the tree's counterpart of llama.cpp's `is_eog` (eos + GGUF eog flags):
a HF-side checkpoint carries exactly these ids as end-of-generation.

Knob: env `VT_SAMPLING_LLAMACPP_EOG_BAN=1` (tree's existing parity-knob
pattern, cf. `VT_FLINT_KEEP_QUANT`, `VT_CPU_QUANT_REPACK`). Read once in the
InputProcessor constructor. Default OFF. Any value != "1" is OFF.

Guard: apply only when `params.ignore_eos == true`. The EOG ids already enter
`all_stop_token_ids` regardless of `ignore_eos` (min_tokens masking) — that
path is untouched.

- `apply_logit_bias` adds the bias; adding `-inf` to any finite logit yields
  `-inf`, so the token can never win an argmax and is masked in sampling.
- Byte-neutrality: knob OFF (or `ignore_eos` unset) leaves `params.logit_bias`
  untouched; the only mutation is inside the engine's per-request copy
  (`process_inputs` takes `params` BY VALUE), never the caller's.

## Risks

- A user-supplied `logit_bias` on the same request: our insert overwrites a
  user bias for an EOG id under the knob. llama.cpp has the same precedence
  (its eog insert lands in `logit_bias_eog` and wins). Mirrors upstream.
- `logit_bias` values surface nowhere user-visible beyond sampling (the
  response echoes the REQUEST field, not the resolved copy).

## Tests

RED-first (hermetic, no model weights):

1. `tests/vllm/v1/test_input_processor.cpp`: with `ignore_eos=true` and the
   knob ON, `process_inputs` resolves `logit_bias` containing `-inf` for
   every EOG id; knob OFF (default) injects NOTHING (byte-neutrality);
   `ignore_eos=false` with knob ON injects nothing. RED = knob behavior does
   not exist.
2. `tests/vllm/v1/sample/test_sampler.cpp`: the observable seam — greedy
   top-1 IS the EOG id: with an empty bias map the sampler returns the EOG
   id (vLLM default, passes today); with `-inf` at the EOG id the sampler
   returns the next-ranked token. Mutation-verify: reverting the injection in
   (1) reds the parity case; deleting the `-inf` entry in (2) reds the ban
   case.

## Gates

Focused: the two test binaries. Full: ctest on the affected suites +
`scripts/agent-preflight.sh --staged`. No tolerance tuning.

## Kolibri wiring

The kolibri1.1 24-gate's 6 `ignore_eos` legs diverge because the oracle bans
EOG. With `VT_SAMPLING_LLAMACPP_EOG_BAN=1` in the gate config those legs flip
to exact. Verified on a kolibri-branch worktree rebased onto this branch
(main-based), `flock -w 7200 /tmp/bigmodel.lock`, MemAvailable >= 100 GB
pre-check, timeout-wrapped.

## Stop conditions

NEEDS_DECISION if the seam placement conflicts with a vLLM-version-pinned
upstream contract. It does not: vLLM has no knob and no EOG bias anywhere;
this is an explicitly opt-in secondary-oracle parity mode.

## Git integration

One pull request (repository default).
