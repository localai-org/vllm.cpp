ID: ISSUE-LOCAL-01MAJ36YPB4VZNKFK93HQRDJ1M
Title: NemoChonk TT W3: the 3-step GDP mixer arm at the pinned shapes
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

The third Tenstorrent implementation wave of the NemoChonk TT plan, taking the ladder rung the W1 TT spec records and the W2 spec leaves W3 (.agents/specs/nemochonk-nano-tt-w2.md ## Scope OUT and ## Owed): the 3-step GDP arm at the pinned shapes — the full GDP mixer composition (conv, decay, beta, the Householder recurrence, o_norm, wo over the 24 heads at qk 128 / v 64) at the pinned num_householder=3, composed through the kGdpDeltaRule registration and the GDN-family ops the W1 and W2 waves landed. W2 registered and gated the kGdpDeltaRule op (H=1 and H=3 synthetic shapes); W3 proves the composition the op serves, at the shapes the pinned checkpoint runs. The model entry, the 8 DSA layers' TT refusal, MTP, FP8 KV, MXFP4 keep-quant, and the vision tower stay in the W1 spec's ## Owed. Spec: .agents/specs/nemochonk-nano-tt-w3.md. Evidence base: ISSUE-LOCAL-01MAGQS10W0RD8F36ED8ZJJ1NE (W2, OPEN until its owed wiring lands) and ISSUE-LOCAL-01MA3VXE262WRVDMNGY4CWK974 (W1).

## Resolution

-
