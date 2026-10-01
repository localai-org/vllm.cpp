ID: ISSUE-LOCAL-01M3TZZWZBKWSJKGSV6NYQEQW5
Title: The #1033 row, its record and its spec cite check_table_shapes at a checker line the restructure moved - four instances convert to the symbol convention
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

The citation gate resolves every `check-agent-record.py` line citation in the tree against the tracked checker. At the original repair base `fce36733b`, the checker was 1270 lines and the gate listed eighteen dangling instances. Four of them were one claim: `check_table_shapes` was cited at line 1292 from the frozen archive row for #1033, twice more from ISSUE-GH-1033 (its Title and the Frozen archive evidence quote), and once from `.agents/specs/gate-issue-index-table-shape.md`.

The claim was true when written, but no line number stayed correct across the checker restructure. At the original repair base the symbol sat at line 1105 on main while the reviewed restructure defined it at line 2028. Current upstream main carries the restored restructure and defines `check_table_shapes` at line 2028. The durable repair is therefore the repository's symbol convention (`citation-anchor-freshness.md`, option 4): all four instances cite `scripts/check-agent-record.py::check_table_shapes` rather than a line number.

The archive row and the record's Title and its quote move together and stay byte-equal, because the frozen-evidence contract compares them; the spec carries the same conversion. At the original repair base the gate listed the four instances before the repair and none after it.

## Rebased verification, 2026-12-18

After the rebase onto current upstream main, the numeric citations are absent and the symbol citation resolves. The change remains record/prose only; it does not claim that the original red-first line-bound failure still reproduces on the restored checker.

## Resolution

-
