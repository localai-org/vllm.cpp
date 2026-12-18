ID: ISSUE-LOCAL-01MA5EDXS3XTJSF9K47CCGW3DM
Title: main build-test-cpu red: the second stale supported-arch consumer in test_model_loader_gguf
Row: NEW-CANDIDATE-PORTS
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-18
Updated: 2026-12-18
Closed: 2026-12-18

## Problem

tests/vllm/test_model_loader_gguf.cpp:282 pins the full sorted supported-architecture dict_keys text for the Gemma4ForCausalLM refusal, but NemoChonkForCausalLM registered in W0 is absent from it, so CHECK_THROWS_WITH_AS sees a DIFFERENT exception. PR #3639 reconciled only tests/vllm/models/test_model_registry.cpp (63 entries across both ledgers and the dict_keys text); this second consumer was left at 62, so build-test-cpu stays red. Fix: insert 'NemoChonkForCausalLM' at its sorted position without weakening the assertion.

## Resolution

2026-12-18: fixed in this branch. Inserted 'NemoChonkForCausalLM' at its sorted position in the dict_keys pin at tests/vllm/test_model_loader_gguf.cpp:293 (the assertion stays exact and full). Tree-wide sweep: the only other full/partial arch-list pins are in tests/vllm/models/test_model_registry.cpp, already reconciled at f97a68b5 (#3639: kSortedArchs, kExampleConfigArchitectures and the dict_keys text, count 63); every other SupportedArchs() consumer is a membership check that tolerates additions. GREEN after (thalia aarch64, taskset -c 32-127): test_model_loader_gguf 16 cases / 71 assertions, test_model_registry 24 cases / 1299 assertions (1 skipped), test_nemochonk 9 cases / 178 assertions, all 0 failed.
