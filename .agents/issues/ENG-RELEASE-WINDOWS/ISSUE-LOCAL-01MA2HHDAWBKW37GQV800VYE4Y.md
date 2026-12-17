ID: ISSUE-LOCAL-01MA2HHDAWBKW37GQV800VYE4Y
Title: test_openai_api_server.exe fast-fails before its first output line on both Windows lanes: 0xC0000409 at startup, and the #584 case localiser cannot read a count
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

Since commit `d290401de` cleared the last two MSVC /WX diagnostics (the
era-2 repair), both windows-msvc lanes compile the release binary set clean
and then die in the focused-test gate at the FIRST executable:
`build-pr-windows-{cpu,vulkan}\tests\Release\test_openai_api_server.exe`
(inputs re-read from the raw job logs with `gh`, both at PR #3632's merge-head
candidate `c636c4bb6`):

- `windows-msvc-cpu`, ci run `50055350562`, job `154312045447`, 2026-12-17;
- `windows-msvc-vulkan`, same run, job `154312045357`, 2026-12-17;
- the same signature on row-branch run `49854085468` (2026-12-16) and,
  verified oldest, on main schedule run `37207966810` (2026-10-04).

```
[localiser] <exe> failed; re-running it one test case per process to name the case (#584)
[localiser] could not read a test-case count from <exe>; nothing to enumerate
build-windows-release.ps1:39  throw "$Program exited with status $exitCode"
<exe> exited with status -1073740791        (= 0xC0000409, STATUS_STACK_BUFFER_OVERRUN)
```

The exit code of the plain run is `-1073740791`. The regime is a
**pre-print death**: reading both 2026-12-17
job logs line-by-line, between the last MSBuild line and the localiser
banner the plain `Invoke-Checked` run of the exe contributes NO log lines at
all -- not even doctest's version banner. The older regime that #584 and the
`windows-584-case-localiser` instrument describe was different: the plain
run there still printed the version banner and 33 server ingress lines and
died in case 56/57/59 (`LoadedEngine` lifetime, `rc=-1073740791`). Now the
process dies before doctest's argument handling can print anything: the
localiser's own count child -- `Invoke-DoctestProcess` with
`--count --order-by=file --no-intro`, which runs no test case -- produces no
`[doctest] ... filters: N` line either, so the instrument answers "nothing to
enumerate". 0xC0000409 is the shared `__fastfail` status (the #584 record
already notes it is not evidence of a literal overrun but of any fail-fast:
`abort()`, `std::terminate`, CRT invalid-parameter, /GS). The death is
therefore located in static initialization or the earliest CRT/main path,
before doctest prints anything on any route. A missing DLL at launch is
excluded by the exit code itself: launcher failure exits `-1073741515`
(0xC0000135), not `-1073740791`.

## CI history, measured with `gh` on 2026-12-17

Both lanes run `test_openai_api_server.exe` FIRST in `$focusedTests`
(`scripts/build-windows-release.ps1`, unchanged list since at least the
last-green head), so a green lane means this exe passed:

- Last green, verified through per-job conclusions of the scheduled main runs
  (their own logs are past the 90-day retention and answer HTTP 410):
  `34930428099` (09-15), `35033054248` (09-15), `35056889071`,
  `35102171985`, `35141178569`, `35159914036` (all 09-16), `35183361218`,
  `35284013609` (09-17), `35307833717` and `35347372943` (09-18, the last
  at 12:56Z, main head `58c986eb`) -- windows-msvc-cpu `success`. At
  `58c986eb` the focused list already puts `test_openai_api_server.exe`
  first (verified from the tree at that SHA), so the full 76-case suite,
  `LoadedEngine` cases included, passed there.
- Between 2026-09-18 evening and 2026-12-11 every observed windows-msvc-cpu
  run fails BEFORE the exe gate: C2220 sets (gemma3 on 09-18's first-red run
  `35383541618`, then successive /WX generations in olala, inkling2,
  kolibri1...), or the Windows portability checker on vendored ggml
  (`36775123590`, 2026-09-30). The exe gate was masked the whole time, so
  the startup failure could not be reported by any lane; it became visible
  again only when the era-1/era-2 repairs paid the compile debt down.
- First observed run of the current signature (clean compile and the exe
  actually invoked): schedule run `37207966810`, 2026-10-04, main head
  `1db19f7fd` -- `exe failed ... could not read a test-case count ...
  -1073740791`. Every clean-compile windows run sampled since then
  reproduces it identically at least through `50055350562`
  (2026-12-17; e.g. `39667596083` 10-21, `44748123416` 11-20, and the
  12-16/12-17 runs named above).
- Regression window for the startup death: main commits
  `58c986eb..1db19f7fd` = 2026-09-18 to 2026-10-04, 595 commits, dominated
  by the System-1 decision-model registration wave (CLM, GLINER25, XOR,
  TEV1, LAYA, NIMBLE, mimo-v2, cohere2-moe, nano-nemotron-vl, muse-glimmer),
  each adding static registry objects and model translation units that
  `test_openai_api_server` links wholesale. The fault is Windows-specific
  (the Linux `build-test-cpu` lane, which runs the same test via ctest, is
  `success` on the 2026-12-17 head, run `50055350562`), and because the
  death precedes all doctest output the existing #584 instrument is
  structurally blind to it -- it needs the count child to survive.

## Resolution

-

This is the record for the investigation; the repair needs its own diagnosis
step (static-init locator or per-translation-unit isolation on a Windows
runner) and its operator decision, because the evidence implicates product
code in the startup path and not the lane or the harness. The class has an
in-tree precedent from the same period: the Tenstorrent registrar's static
initializer probes device availability before main and crashes in dependent
builds (`.agents/issues/BACKEND-TENSTORRENT/ISSUE-LOCAL-01M4D5W0HSEPNP26AT30CEP874.md`,
2026-10-08); the Windows lane's build links the CPU/Vulkan backends only, so
that object is not the cause here, but a static-registration initializer that
runs real work in a build variant is what the regression window was full of.
