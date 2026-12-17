ID: ISSUE-LOCAL-01MA30Q9BX390J0VB2SEE755Z7
Title: checker defect: oracle evidence accepted only #N though the records rule admits ISSUE-LOCAL
Row: NEW-CANDIDATE-PORTS
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-17
Updated: 2026-12-17
Closed: 2026-12-17

## Problem

scripts/check-oracle-pins.py accepted only ^#\d+$ for the evidence field of a gateable = no oracle record. AGENTS.md makes the tracked local issue the authority and GitHub an optional mirror, and the Records section enumerates four canonical reference forms (ISSUE-GH-<number>, ISSUE-LOCAL-<ULID>, #<number>, issues/<number>). Both NemoChonk W0 oracles are gateable = no and their owing issue is local (ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN), so the checker refused the honest record and pushed a writer toward a fabricated #N. Found in flow while pinning those two oracles; the checker is repaired in the same branch (ISSUE_REF also accepts ISSUE-GH-<n> and ISSUE-LOCAL-<ULID>, with a case in tests/scripts/test_check_oracle_pins.py pinning the local form).

## Resolution

Resolved 2026-12-17 on the NemoChonk W0 branch (row NEW-CANDIDATE-PORTS). scripts/check-oracle-pins.py's ISSUE_REF now accepts ISSUE-GH-<n> and ISSUE-LOCAL-<ULID> in addition to #<n>, matching the four canonical reference forms AGENTS.md enumerates, so a gateable = no oracle can cite its local owing issue. tests/scripts/test_check_oracle_pins.py pins the local form (RED against the old regex, GREEN after) and .agents/oracles/README.md's evidence description is updated. Evidence: test_check_oracle_pins green; check-oracle-pins.py green over .agents/oracles/ in this branch.
