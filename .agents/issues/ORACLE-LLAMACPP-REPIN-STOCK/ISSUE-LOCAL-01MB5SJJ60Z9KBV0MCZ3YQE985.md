ID: ISSUE-LOCAL-01MB5SJJ60Z9KBV0MCZ3YQE985
Title: llama-cpp-nemochonk oracle is stale: PR #35028 is merged mainline, not an open draft
Row: ORACLE-LLAMACPP-REPIN-STOCK
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-31
Updated: 2026-12-31
Closed: -

## Problem

The oracle record and the AGENTS.md registry line frame llama.cpp PR #35028 as an open draft that no released llama.cpp defines. False since 2026-12-17 22:02 UTC: the PR is MERGED (its merge commit 80ca635e IS the record pin), Nano 95B-A7B and Flash 422B-A24B are supported in mainline, the first release carrying it is b13465 (Dec 18), and MTP-in-GGUF landed via #35052 (3ea58b1). gateable stays no only because OUR side has not yet built/run a quant-matched comparison - which is now unblocked and owed, not impossible.

## Resolution

-
