ID: ISSUE-LOCAL-01M8QN2JZQ0KZTEZ988B8SBZDB
Title: cb_eval comparator captures are not the pinned token arithmetic; re-adjudicate the U3 engine against the 14147 golden
Row: MODEL-TEXT-kolibri-1-1-kolibri1-1-for-causal-lm
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-01
Updated: 2026-12-01
Closed: -

## Problem

decode-flash-chain-comparator-20261201.txt and the 2026-12-01 PROCESS entry claim the pinned/tapped binary itself generates 9224, 46, 543 where the golden records 14147. That claim is false: cb_eval_dump6 sets cp.cb_eval (cb_eval_dump6.cpp:47) and callback-eval node-split graph execution perturbs the arithmetic enough to flip j=2; the pinned capture binary and the tap binary both produce 14147 under the recorded server recipe (see golden-provenance-revalidation-20261201.txt). The add-norm fix (d44362f7d) leaves the engine matching the cb_eval-mode arithmetic (543) instead of the pinned server arithmetic (14147), so the U3 exact-token gate fails against the VALID golden: raw probe j=2 got=543 want=14147.

## Resolution

-
