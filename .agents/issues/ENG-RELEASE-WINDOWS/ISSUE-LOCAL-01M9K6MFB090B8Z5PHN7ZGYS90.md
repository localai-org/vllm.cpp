ID: ISSUE-LOCAL-01M9K6MFB090B8Z5PHN7ZGYS90
Title: The Windows MSVC lanes red on conversion and shadow warnings in olala and inkling2
Row: ENG-RELEASE-WINDOWS
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-11
Updated: 2026-12-11
Closed: -

## Problem

The windows-msvc-cpu and windows-msvc-vulkan jobs on main fail under /W4 /WX before linking. MSVC reports C4244 for int64_t group ids passed to BlockTableForGroup in olala_paged.cpp and inkling2_loop_paged.cpp, C4244 for assigning the double rms_norm_eps to Inkling2LoopParams::eps, and C4458 for two range variables named p inside the inkling2 loop lambda. Each warning is fatal as C2220, so the native Windows lanes never reach their tests.

## Resolution

-
