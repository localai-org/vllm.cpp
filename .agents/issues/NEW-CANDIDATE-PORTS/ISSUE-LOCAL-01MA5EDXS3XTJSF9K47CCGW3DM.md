ID: ISSUE-LOCAL-01MA5EDXS3XTJSF9K47CCGW3DM
Title: main build-test-cpu red: the second stale supported-arch consumer in test_model_loader_gguf
Row: NEW-CANDIDATE-PORTS
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-18
Updated: 2026-12-18
Closed: -

## Problem

tests/vllm/test_model_loader_gguf.cpp:282 pins the full sorted supported-architecture dict_keys text for the Gemma4ForCausalLM refusal, but NemoChonkForCausalLM registered in W0 is absent from it, so CHECK_THROWS_WITH_AS sees a DIFFERENT exception. PR #3639 reconciled only tests/vllm/models/test_model_registry.cpp (63 entries across both ledgers and the dict_keys text); this second consumer was left at 62, so build-test-cpu stays red. Fix: insert 'NemoChonkForCausalLM' at its sorted position without weakening the assertion.

## Resolution

-
