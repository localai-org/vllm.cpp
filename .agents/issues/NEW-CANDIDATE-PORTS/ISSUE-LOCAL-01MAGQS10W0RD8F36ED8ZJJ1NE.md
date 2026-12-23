ID: ISSUE-LOCAL-01MAGQS10W0RD8F36ED8ZJJ1NE
Title: NemoChonk TT W2: the GDP/Householder delta-rule op, its CPU-reference unit gate, and the num_householder=1 arm on the existing GDN path
Row: NEW-CANDIDATE-PORTS
State: OPEN
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-23
Updated: 2026-12-23
Closed: -

## Problem

The second Tenstorrent implementation wave of the NemoChonk TT plan, scoped at the ceiling the W1 TT spec records (.agents/specs/nemochonk-nano-tt-w1.md ## Scope, item 5): ONE new TT registration for the Householder-expanded gated delta rule (the plan's named new op, .agents/specs/nemochonk-nano-w0-config-and-census.md ## TT backend plan), its CPU-reference unit gate, and a TT delta-rule step at num_householder=1 on the existing GDN path. The 3-step GDP arm at the pinned shapes stays the row after this one, exactly as the W1 spec stages it. W1 wave issue ISSUE-LOCAL-01MA3VXE262WRVDMNGY4CWK974 landed pieces 1-4 green with mutations (see that spec ## Evidence); the W0 census issue ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN stays OPEN. Production wiring of kClampSquareRelu stays owned by the NemoChonk forward row and is not this wave's scope.

## Resolution

-
