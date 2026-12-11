ID: ISSUE-LOCAL-01M9KEWA23TQAWDSXDV55XYGF3
Title: KeepQuantWordShadows retains every borrowed-mmap weight shadow for the process lifetime
Row: -
State: OPEN
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-11
Updated: 2026-12-11
Closed: -

## Problem

P150 2026-12-11: after ONE 27B forward KeepQuantWordShadows held 9273 entries / 3.321 GiB keyed by borrowed-mmap host pointers; unmapping the GgufFile returned 0.000 GiB, and a second mapping at a different address doubled it to 18546 entries / 6.643 GiB. UnregisterHostBuffer is the only dropper and mmap-borrowed weights never pass through Backend::Free. Values are unaffected (two forwards bit-identical).

## Resolution

-
