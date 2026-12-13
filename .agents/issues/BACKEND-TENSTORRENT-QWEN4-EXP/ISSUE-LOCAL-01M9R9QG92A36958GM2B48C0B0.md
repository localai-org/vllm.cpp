ID: ISSUE-LOCAL-01M9R9QG92A36958GM2B48C0B0
Title: GDN decode state commit runs a full-cache indexed_fill pass before an in-place copy
Row: BACKEND-TENSTORRENT-QWEN4-EXP
State: OPEN
Kind: perf
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-13
Updated: 2026-12-13
Closed: -

## Problem

At the production decode geometry (B=1, one state slot, Hv=48, Dv=Dk=128) the GDN decode state commit scatters the step's rows through ttnn::indexed_fill over the WHOLE state cache and then copies that result back into the served shadow: four device passes over the slot row where two suffice. The slot set is the whole cache in index order, so the scatter pass rewrites every slot only to hand the bytes to a copy that rewrites them again.

## Resolution

-
