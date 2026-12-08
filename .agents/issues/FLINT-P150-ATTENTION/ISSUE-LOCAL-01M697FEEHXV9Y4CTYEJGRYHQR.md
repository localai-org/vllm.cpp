ID: ISSUE-LOCAL-01M697FEEHXV9Y4CTYEJGRYHQR
Title: Flint TT dense-MLP gate/up staging produces allocation-order-dependent outliers on the P150
Row: FLINT-P150-ATTENTION
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-10-31
Updated: 2026-12-08
Closed: 2026-12-08

## Problem

The W2 record (docs/bench-evidence/flint-tt-w2-20261025/report.md section 3, reading 2) measured the dense gate_proj as an outlier generator on device: TT sum -14168 vs CPU +15.3, 20x the CPU stream energy, with silu mostly suppressing the damage (ff re-converges to -0.4%). The FLINT-P150-ATTENTION row re-hit this while wiring device attention: the full-model W0 band is ALLOCATION-ORDER-SENSITIVE — functionally neutral changes to DBuf lifetimes in flint_tt.cpp (scoping ao_dev/aoout_dev to the attention else-block, or staging three per-layer scalars at build) moved the host-shadow arm's first-token rel_rms between 2.683e-1 and 7.224e-1, and moved the device-attention arm between 4.825e-1 and 3.068 — with the attention legs themselves healthy (single-layer probe 64/64 per-head slices under 1/10 of the W2-derived band; layer-0 stage sums q/k/v/attn_out/ao match the host arm within 0.4%). Attention sits downstream of the same ln/dense-MLP staging every layer, so no model-level band gate can hold while the dense-MLP outliers persist. This blocks stage-2 adoption of FLINT-P150-ATTENTION (spec stop condition). Next lever, per W2: chase the dense gate/up STAGING with the W1 methodology, then re-run this row's model gate.

## Resolution

RESOLVED 2026-12-08 (record reconciliation). This issue described the same
defect its sibling issue `ISSUE-LOCAL-01M6BQY53TJ3PPEVT7DT472HQP`
(FLINT-TT-DENSE-MLP-STAGING, CLOSED 2026-11-02) attributed and repaired:
the dense gate/up/down staging's down matmul downloaded through a borrowed
pool block, and `EnsureHostBytes`
(src/vt/tenstorrent/tenstorrent_residency.cpp) picked the host write width
from the slot's registered capacity instead of the shadow's dtype. The
landed fix is f4725780b on main, which writes the shadow's own dtype and
demotes the capacity to a size check. The band this issue said no
model-level gate could hold now holds under BOTH arms at the stage-2 gate
(docs/bench-evidence/flint-p150-stage2-gate-20261101/README.md,
2026-11-03): host arm rel_rms 2.198e-1 / max_abs 3.335e+1, device-attention
arm rel_rms 2.200e-1 / max_abs 3.956e+1, both inside the 0.50 / 64.0
drift-tolerant fence with 3/3 reps bit-identical before and after the
adoption flip, and device attention is ADOPTED default-ON (the
`VT_FLINT_TT_DEVICE_ATTN=0` opt-out stays reachable). Stage-2 adoption of
this row is unblocked; the named residual (the stage-2 README's
unpinned-arms finding: the device-attention model-level distance is
history-dependent) stays named, owed at the pool/slot-sequence level.
