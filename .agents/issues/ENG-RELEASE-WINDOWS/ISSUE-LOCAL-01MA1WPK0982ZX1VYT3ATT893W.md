ID: ISSUE-LOCAL-01MA1WPK0982ZX1VYT3ATT893W
Title: The Windows MSVC lanes red on a C4244 fnv narrowing and a constant VT_CHECK in kolibri1
Row: ENG-RELEASE-WINDOWS
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-17
Updated: 2026-12-17
Closed: 2026-12-17

## Problem

The windows-msvc-cpu job on main fails under /W4 /WX before linking. MSVC reports C4244 at src/vllm/model_executor/models/kolibri1_tt_forward.cpp:131 for assigning the int64_t FNV mix (hash ^ i) * 16777619u to the uint32_t StageDump hash, and C4127 at src/vllm/model_executor/models/kolibri1_registry.cpp:163 for the VT_CHECK on the constexpr kolibri11::kSparseSink and kSparseRecent pair. Each warning is fatal as C2220, so the native Windows lanes never reach their tests. Both diagnostics are captured live in main-era CI run 49854085468, job windows-msvc-cpu, pulled 2026-12-16.

## Resolution

The StageDump position hash now narrows the loop index inside the uint32_t domain — `(hash ^ static_cast<uint32_t>(i)) * 16777619u` — and the constant sparse-window guard is a static_assert with the same message. Red before: main-era CI run 49854085468 (job windows-msvc-cpu, pulled 2026-12-16) reports error C2220 / warning C4244 at kolibri1_tt_forward.cpp:131,25 and error C2220 / warning C4127 at kolibri1_registry.cpp:163,5 (re-read via gh); the new focused regression unittest failed with 4 failures on this tree before the source edit. Green after: python3 -m unittest tests.scripts.test_check_windows_portability.WindowsPortabilityCheckerTest.test_real_tree_closes_observed_msvc_source_warnings passes, and the full tests.scripts.test_check_windows_portability suite passes 106/106. Mutating the hash mix back to `hash = (hash ^ i) * 16777619u;` makes the focused unittest fail twice before the source is restored, and mutating the sparse-window guard back to VT_CHECK makes it fail twice again; both restores are byte-identical. Both edited translation units also pass `g++ -std=c++20 -fsyntax-only` with the production include roots (include, src, third_party). No behavior change is intended: the hash value is provably identical because the assigned uint32_t depends only on the low 32 bits of the mix (XOR is bitwise and the low 32 bits of the FNV product depend only on the low 32 bits of its operands), and the sparse-window condition is a compile-time constant that already holds, so the static_assert never changes what runs.
