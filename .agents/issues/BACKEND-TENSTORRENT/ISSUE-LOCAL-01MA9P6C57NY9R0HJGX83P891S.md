ID: ISSUE-LOCAL-01MA9P6C57NY9R0HJGX83P891S
Title: SiluAndMulKernel commits a bf16 device result into an f32 destination slot
Row: BACKEND-TENSTORRENT
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-20
Updated: 2026-12-20
Closed: 2026-12-20

## Problem

SiluAndMulKernel (tenstorrent_ops.cpp:1257-1282) leaves the device result in bf16 and CommitDeviceLogical2D copies it into an f32 host slot, so the upper half of the f32 row is stale host heap. Measured at c5bad05db: kSiluAndMul red, max_abs_diff 0.90 vs tol 0.05 (dev-full-suite-nosn.log). Class A of the 2026-12-20 triage; the fix pattern is the destination-dtype typecast used by ClampSquareReluKernel (:610-616) and MulScalarKernel (:2518-2522). Red on both tt-metal pins; first recorded by the pin-advance matrix leg 7.

## Resolution

- 2026-12-20: fixed by the class-A campaign (row/BACKEND-TENSTORRENT-classa-g1,
  the campaign's widening commit). SiluAndMulKernel typecasts the bf16 tile result to FLOAT32
  beside the commit when out.dtype == kF32. Measured on the P150: focused
  kSiluAndMul red CHECK(0.902845 < 0.05) NOT correct -> green 2|2|0
  (/tmp/tt-g1-logs/red-04-siluandmul.log, green-04-siluandmul.log); green in the
  full gate at the rebased head (141 | 136 passed | 5 failed, this case absent
  from the failing set, /tmp/tt-g1-logs/full-backend-rebased.log); canaries w1
  55|55, w2 188|188, w3 48|48, nemochonk 223|223. The class-A lane's
  duplicate record for this site (filed against a base that predated this
  issue) is retired in this same change; its resolution text is ported here.
