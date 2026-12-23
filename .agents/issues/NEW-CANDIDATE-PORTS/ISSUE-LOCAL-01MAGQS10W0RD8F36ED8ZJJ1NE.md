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

- 2026-12-23 (branch `row/NEW-CANDIDATE-PORTS-nemochonk-tt-w2`, base
  `5f1e4477e29`): all three scoped pieces implemented red-first by the fresh
  implementer. Red: the unit gate refused by name at the missing registration
  (`no kernel for op GdpDeltaRule (id 162) on device tenstorrent`,
  `8d910b74d`). Green: the `kGdpDeltaRule` TT kernel + registrar
  (`278ca0538`) at out `max_abs` 7.7e-4 / state 3.7e-3 vs the naive `double`
  oracle, band 0.005, placement-variant datasets (2b) live; the H=1 arm
  through `kGdnDecode` vs `NemoChonkGdpRecurrence` (`bc5f429bb`) green with
  no defect found (out 9.31e-9 / state 3.0e-8, band 1e-4) — the composition
  proof the spec's Risks anticipated. One pin adaptation recorded: this
  pin's `chunk_gated_delta_rule` refuses `use_qk_l2norm=true`
  (`TT_FATAL !use_qk_l2norm`), so the op host-normalizes q/k f32 (eps 1e-6)
  before the bf16 upload; caller-visible semantics unchanged. Gate details,
  mutation rows, and the FULL-suite/canary legs record in the spec's
  `## Evidence`. The 3-step GDP arm stays W3; production wiring of
  `kClampSquareRelu` stays the forward row's.
-
- 2026-12-23 (branch `row/NEW-CANDIDATE-PORTS-nemochonk-tt-w3`, base
  `4a1ad711e`): the ladder's next row is scoped — the W3 spec
  (`.agents/specs/nemochonk-nano-tt-w3.md`, issue
  `ISSUE-LOCAL-01MAJ36YPB4VZNKFK93HQRDJ1M`) takes the 3-step GDP arm this
  file's Problem and first Resolution entry leave W3: the full GDP mixer
  composition at the pinned `num_householder=3` shapes through the
  `kGdpDeltaRule` seam this wave registered and gated. This issue stays OPEN
  until its own owed wiring (a production caller for `kGdpDeltaRule`) lands,
  per that entry.
