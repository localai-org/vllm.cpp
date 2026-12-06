ID: ISSUE-LOCAL-01M969Q1M1GK8RHDVKC6KFTMJY
Title: SAMPLE-CORE: opt-in llama.cpp EOG-ban parity for ignore_eos (VT_SAMPLING_LLAMACPP_EOG_BAN)
Row: SAMPLE-CORE
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-06
Updated: 2026-12-06
Closed: -

## Problem

The two primary upstreams disagree on ignore_eos semantics. vLLM (vllm/sampling_params.py:670-692 @ pin, v1/engine/input_processor.py) guards ONLY the stop-check; EOG tokens stay fully samplable. llama.cpp stock master common/common.cpp:1364-1376 (NOT fork-specific) inserts a -inf logit bias for every EOG token under ignore_eos (logit_bias_eog), banning EOG from sampling. The kolibri1.1 24-gate's 6 ignore_eos legs (test_kolibri11_paged_engine VT_PROBE_MODE=chat_ignore_eos) diverge exactly because the oracle build (llama.cpp PR #32891) bans EOG. We need both behaviors selectable: vLLM semantics by default (byte-neutral), llama.cpp parity via the opt-in knob.

## Resolution

-
