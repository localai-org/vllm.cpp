ID: ISSUE-LOCAL-01MA4266PPZM4QBV77WYTYRVTS
Title: main build-test-cpu red: the NemoChonk registration was not reconciled into test_model_registry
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

The NemoChonk W0 landing (NEW-CANDIDATE-PORTS) registered NemoChonkForCausalLM in nemochonk_registry.cpp without updating tests/vllm/models/test_model_registry.cpp, so build-test-cpu fails test_model_registry on every PR: :125 REQUIRE(registrations.size() == 62) (actual 63), :242 REQUIRE(supported.size() == 62), :450 CHECK_FALSE(registration.info.has_inner_state), :580 CHECK_FALSE(registration.info.is_hybrid), :970 REQUIRE(supported.size() == kExampleConfigArchitectures.size()), and :1034 the unknown-arch message now lists NemoChonkForCausalLM. The address,undefined and thread sanitizer lanes run the same suite and fail on the same assertions. The registration's flags are semantically correct (32 GDP mixers interleaved with DSA and full attention = hybrid, and the GDP recurrence = inner state, the same shape Inkling2LoopForConditionalGeneration and OlalaForCausalLM declare), so the stale test expectations are the defect, not the registration.

## Resolution

Resolved 2026-12-18 on row NEW-CANDIDATE-PORTS. tests/vllm/models/test_model_registry.cpp now reconciles the NemoChonkForCausalLM registration: the registration and sorted-architecture counts are 63, both ledgers (kSortedArchs and kExampleConfigArchitectures) list NemoChonkForCausalLM in byte order, the oracle-message dict_keys does too, and the property test asserts has_inner_state=true plus is_hybrid=true for it (the blanket inner-state exception and a dedicated hybrid branch, the Inkling2LoopForConditionalGeneration/OlalaForCausalLM shape). The registration flags were NOT weakened: 32 GDP mixers interleaved with DSA and full attention are hybrid, and the GDP recurrence is inner state. RED before: test_model_registry failed at :125 (63 != 62), :242, :450 (CHECK_FALSE(has_inner_state) saw true), :580 (CHECK_FALSE(is_hybrid) saw true), :970 and :1034; 24 cases, 5 failed, 729 assertions, 6 failed. GREEN after on thalia aarch64 (taskset -c 32-127): 24 cases, 24 passed, 1 skipped, 1299 assertions, 0 failed. The address,undefined lane I configured exactly as ci.yml does and the thread lane are both green on the same target with no sanitizer finding (0 ASan/UBSan errors, 0 TSan race warnings), so their red was the same stale assertions and not a memory or race defect. All 7 registry-related ctest targets pass (test_model_registry, test_nano_nemotron_vl_registry, test_cohere2_moe_registry, test_gemma4_registry_e2e, test_qwen3vl_registry_e2e, test_attn_backend_registry, test_registry_downcast_refusal).
