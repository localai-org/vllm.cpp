ID: ISSUE-LOCAL-01MA4266PPZM4QBV77WYTYRVTS
Title: main build-test-cpu red: the NemoChonk registration was not reconciled into test_model_registry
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

The NemoChonk W0 landing (NEW-CANDIDATE-PORTS) registered NemoChonkForCausalLM in nemochonk_registry.cpp without updating tests/vllm/models/test_model_registry.cpp, so build-test-cpu fails test_model_registry on every PR: :125 REQUIRE(registrations.size() == 62) (actual 63), :242 REQUIRE(supported.size() == 62), :450 CHECK_FALSE(registration.info.has_inner_state), :580 CHECK_FALSE(registration.info.is_hybrid), :970 REQUIRE(supported.size() == kExampleConfigArchitectures.size()), and :1034 the unknown-arch message now lists NemoChonkForCausalLM. The address,undefined and thread sanitizer lanes run the same suite and fail on the same assertions. The registration's flags are semantically correct (32 GDP mixers interleaved with DSA and full attention = hybrid, and the GDP recurrence = inner state, the same shape Inkling2LoopForConditionalGeneration and OlalaForCausalLM declare), so the stale test expectations are the defect, not the registration.

## Resolution

-
