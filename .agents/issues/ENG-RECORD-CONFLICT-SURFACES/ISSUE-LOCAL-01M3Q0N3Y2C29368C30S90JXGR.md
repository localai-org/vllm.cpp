ID: ISSUE-LOCAL-01M3Q0N3Y2C29368C30S90JXGR
Title: The #2317 row and its record cite check-agent-record.py line 1973, a stale anchor for the retired INDEX_PREAMBLE pin
Row: ENG-RECORD-CONFLICT-SURFACES
State: OPEN
Kind: record
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-09-29
Updated: 2026-12-18
Closed: -

## Problem

The frozen archive is a file of anchors, not only words. Row 898 - the #2317 row for ENG-RECORD-CONFLICT-SURFACES - cites `scripts/check-agent-record.py` line 1973 as the home of `INDEX_PREAMBLE`, and ISSUE-GH-2317 repeats the citation in its Title and Frozen archive evidence quote.

The row was true when written. Measured 2026-08-29 at `df024dce4`, line 1973 was the opening line of `INDEX_PREAMBLE`, the multiline constant that pinned the archive preamble. W6 (`7dc2ef1ea`) later retired the live index and the constant with it. Current upstream main carries no `INDEX_PREAMBLE`, so the citation no longer names the mechanism it describes.

At the original repair base the checker was 1253 lines, so line 1973 was also outside the file and the citation gate reported the archive row plus both record instances. Current upstream main carries a restored 2481-line checker, so that original line-bound failure no longer reproduces; line 1973 now exists but is unrelated row-contract code. The repair is still needed because the anchor is semantically false.

All three instances move in lockstep to retirement prose: the checker of the day pinned the expected preamble as `INDEX_PREAMBLE`; W6 retired the live index and that pin with it; correcting the preamble is now an edit to the archive and nothing else. The record's quote stays byte-equal to the archive row, which the frozen-evidence contract requires, and the pair moves in one commit because neither ordering has a valid intermediate state.

## Rebased verification, 2026-12-18

After the rebase onto current upstream main, no `INDEX_PREAMBLE` occurrence exists in `scripts/check-agent-record.py`; line 1973 is row-contract code rather than the retired constant. The branch removes the numeric citation rather than re-pointing it, because no current line carries the retired mechanism.

## Resolution

-
