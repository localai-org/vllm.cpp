ID: ISSUE-LOCAL-01MA7Q2E2060ZP3TQ1FA8J2Y5S
Title: NemoChonk tests include <unistd.h> and call getpid instead of the test tree's portable process id
Row: NEW-CANDIDATE-PORTS
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-19
Updated: 2026-12-19
Closed: 2026-12-19

## Problem

`tests/vllm/models/test_nemochonk.cpp:22` includes `<unistd.h>` and names its three temporary directories with `::getpid()` (`:432`, `:454`, `:482`). `tests/vllm/models/test_nemochonk_forward.cpp:24` includes `<unistd.h>` and names its temporary shard with `::getpid()` (`:897`). Line numbers are those of `b257600c3`. `tests/support/process_id.h` is the designated helper for the whole test tree. Its header states that `<unistd.h>` does not compile under MSVC, that this shape takes both `windows-msvc-*` lanes down as issue #603 did, and that new tests include it. Commit `b257600c3` added the three calls and one include, and commit `953d77e32` added the other include. Consequence: the two `windows-msvc-*` lanes cannot compile either test. Fix: both tests include `support/process_id.h`, name their temporary paths with `vllm_test::ProcessId()`, and no longer include `<unistd.h>`.

## Resolution

2026-12-19: fixed in this branch. `tests/vllm/models/test_nemochonk.cpp` includes `support/process_id.h` (`:8`) and names its five temporary directories with `vllm_test::ProcessId()` (`:479`, `:504`, `:532`, `:561`, `:590`). `tests/vllm/models/test_nemochonk_forward.cpp` includes the same helper (`:26`) and names its temporary shard with `vllm_test::ProcessId()` (`:904`). Neither file includes `<unistd.h>` or calls `::getpid()`. Two of the five directories in the first file belong to test cases that another issue of the same date adds (ISSUE-LOCAL-01MA7Q2ET6RHE1KRS94Y785PP7). Evidence on thalia (aarch64, GCC 16.2.1, Release, `taskset -c 32-127`, run from the repository root), in `build` and in `build-sanitize` (`VLLM_CPP_SANITIZE=address,undefined`). GREEN: `test_nemochonk` passes 14 of 14 cases and 208 of 208 assertions, and `test_nemochonk_forward` passes 17 of 17 cases and 59094 of 59094 assertions, with no sanitizer output. Concurrency: 8 concurrent processes of `test_nemochonk` under one `taskset -c 32-127`, in 5 rounds per build directory, gave 80 of 80 passing processes. No `windows-msvc-*` lane ran on this host. The claim for those lanes rests on the header of `tests/support/process_id.h` and on the absence of `<unistd.h>` and `::getpid()` in both files.
