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

- 2026-12-23 (implementation, this branch, base `4a1ad711e`): the three gated
  arms landed test-only in `tests/vt/test_tenstorrent_backend.cpp` (548
  lines): the `kGdpDeltaRule` pinned-shape unit arm (H=3, 24 heads, qk 128 /
  v 64, varlen, both state forms), the data-level placement-variant arm, and
  the 3-step mixer composition arm at T=1 and T=9 against
  `NemoChonkGdpForward` through the existing `kMatmulBT` / `kCausalConv1dFwd`
  / `kGdpDeltaRule` registrations, with the decay/beta derivation and o_norm
  host-staged per the spec's decisions (f32, the GDN op-input convention,
  `ops.h:4189`). Red-first captured (the unwired composition stub diverged at
  0.309/0.734). Focused green 5 cases / 180 assertions at the tightened
  bands: unit worst out 2.45e-4 / state 2.66e-3 at 0.005; placement deltas
  1.74e-2..3.10e-2 all above the band; composition final 2.09e-3 (T=1) /
  4.08e-3 (T=9) at 0.01 with the conv stage bit-exact and the recurrence
  stage at 5.4e-4. The three-mutation set each RED with byte-for-byte
  restores and green reruns (decay-every-step 2.83e-2/3.41e-1; q-read-first
  5.25e-2 with the state unchanged; conv swap 2.53/3.56). FULL
  `test_tenstorrent_backend` 146 cases / 144 passed / 2 failed, both named in
  the disposition record (the TT-PA-SMALL-WINDOW fresh-per-seq intermittent
  and the class-A campaign's `kMatmulBT M=9 bfp8` unsynced-staging red,
  NOTES :152); canaries w1 55/55, w2 188/188, w3 48/48, `test_nemochonk`
  223/223, all exact. The wave's first green attempt failed on a
  gate-scaffold bug (the o_norm weight indexed by absolute group, out of
  bounds at T>1) that the composition stage table localized; fixed and
  recorded in the spec's Evidence. No device defect found at the pinned
  widths; the op, its kernel and its registration are untouched. The staged
  carriers stay Owed; the issue stays OPEN until the work lands through
  merge.

- 2026-12-24 (scope pointer, W4-scoped): the entry wave that consumes this
  composition is filed as ISSUE-LOCAL-01MAK08TZ29YB9WWFA6PJFCCQP (W4: the TT
  forward entry behind the registered NemoChonkForCausalLM factory), with its
  spec at .agents/specs/nemochonk-nano-tt-w4-forward.md. This issue stays
  OPEN per its Resolution: its owed carriers (the device o_norm carrier and
  the device decay/beta arm) are owed to the W4 spec's ## Owed until they
  land, and the issue closes when its own work lands through merge.
