ID: ISSUE-LOCAL-01MA1WPK0982ZX1VYT3ATT893W
Title: The Windows MSVC lanes red on a C4244 fnv narrowing and a constant VT_CHECK in kolibri1
Row: ENG-RELEASE-WINDOWS
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-17
Updated: 2026-12-17
Closed: -

## Problem

The windows-msvc-cpu job on main fails under /W4 /WX before linking. MSVC reports C4244 at src/vllm/model_executor/models/kolibri1_tt_forward.cpp:131 for assigning the int64_t FNV mix (hash ^ i) * 16777619u to the uint32_t StageDump hash, and C4127 at src/vllm/model_executor/models/kolibri1_registry.cpp:163 for the VT_CHECK on the constexpr kolibri11::kSparseSink and kSparseRecent pair. Each warning is fatal as C2220, so the native Windows lanes never reach their tests. Both diagnostics are captured live in main-era CI run 49854085468, job windows-msvc-cpu, pulled 2026-12-16.

## Resolution

As-intended-to-verify: the StageDump position-hash narrows i to its low 32 bits in the uint32_t domain, which is value-identical because the assigned hash only depends on the low 32 bits of the mix, and the constant sparse-window assertion becomes a static_assert evaluated at compile time. The regression test gains forbidden-map entries and assertNotIn tokens for both sites, fails when the sources are mutated back, and the full Windows portability suite plus g++ -std=c++20 -fsyntax-only on both edited translation units pass.
