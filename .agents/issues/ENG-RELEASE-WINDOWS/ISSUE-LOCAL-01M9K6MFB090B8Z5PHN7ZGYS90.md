ID: ISSUE-LOCAL-01M9K6MFB090B8Z5PHN7ZGYS90
Title: The Windows MSVC lanes red on conversion and shadow warnings in olala and inkling2
Row: ENG-RELEASE-WINDOWS
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-11
Updated: 2026-12-11
Closed: 2026-12-11

## Problem

The windows-msvc-cpu and windows-msvc-vulkan jobs on main fail under /W4 /WX before linking. MSVC reports C4244 for int64_t group ids passed to BlockTableForGroup in olala_paged.cpp and inkling2_loop_paged.cpp, C4244 for assigning the double rms_norm_eps to Inkling2LoopParams::eps, and C4458 for two range variables named p inside the inkling2 loop lambda. Each warning is fatal as C2220, so the native Windows lanes never reach their tests.

## Resolution

The group ids now use the int type that MultiKvCacheIndex::BlockTableForGroup takes, the double RMS epsilon is narrowed explicitly at the parameter boundary, and the two key/value pointer loops use names that do not hide the lambda capture. Red before: current main job 149901823726 reports C4244 at olala_paged.cpp:160-161 and inkling2_loop_paged.cpp:195-197, C4244 at inkling2_loop_gguf_weights.cpp:273, and C4458 at inkling2_loop_paged.cpp:576-577; the new focused regression unittest failed with 5 failures on this tree before the source edit. Green after: python3 -m unittest tests.scripts.test_check_windows_portability.WindowsPortabilityCheckerTest.test_real_tree_closes_observed_msvc_source_warnings passes, and the full tests.scripts.test_check_windows_portability suite passes 106/106. Mutating `kv_group` back to `int64_t` makes the focused unittest fail once, and restoring the source returns it to green. The three edited translation units also pass `g++ -std=c++20 -fsyntax-only` with the production include roots. No behavior change is intended: the resolved group ids, epsilon value, and pointer arithmetic are unchanged.
