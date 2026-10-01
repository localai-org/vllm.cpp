ID: ISSUE-LOCAL-01M3TZZXRSG958K18BZKC6J44B
Title: Seven stale checker-line citations left by the restructure and two retirements - owed_issues(), the duplicate-issue refusal, check_row_contracts and the canonical-reference pass
Row: ENG-RECORD-CONFLICT-SURFACES
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-10-01
Updated: 2026-12-18
Closed: -

## Problem

At the original repair base, seven of the citation gate's dangling instances sat outside both the #3354 family and the checker-restore family. They needed three different repairs, and two named instruments the tree had retired.

Symbol conversions are used where the target exists in current upstream main: `scripts/check-agent-record.py::check_row_contracts` is where the `CLAIM-*` owner requirement lives, cited at line 1785 from `.agents/claims/CLAIM-MODEL-DSV4-EXL3.md`; and `scripts/check-agent-record.py::check_canonical_issue_references` is the pass whose behaviour ISSUE-LOCAL-01M2TR7N06G9EF8J2QVWVM49W7 describes.

Retired instruments are repaired as retirement prose rather than instrument swaps: the record checker's backlog reader `owed_issues()`, cited at lines 2002-2017 and 2012-2014 from `.agents/specs/ltx25-completion-scope.md`, was removed by the local-issue-authority cutover (`a9f6186c2`), and its successor in `scripts/issue_records.py` reads stable issue identities rather than the bare numbers those measurements counted, so naming the successor would change the subject; and the duplicate-issue refusal, cited at lines 1437-1441 and 1437-1442 from two specs, was removed by W6 (`7dc2ef1ea`) together with the live issue index it protected.

At the original repair base these seven instances were red-first evidence. Current upstream main carries the restored checker, so the line numbers are inside the file again but still do not name the instruments the prose describes. The repair remains necessary as citation correctness, not as a claim that the original line-bound failure still reproduces.

## Rebased verification, 2026-12-18

After the rebase onto current upstream main, the numeric citations for these seven instances are absent. Live checker symbols use the symbol convention, retired instruments use prose, and the changed archive/record pairs remain byte-equal where the frozen-evidence contract requires it.

## Resolution

-
