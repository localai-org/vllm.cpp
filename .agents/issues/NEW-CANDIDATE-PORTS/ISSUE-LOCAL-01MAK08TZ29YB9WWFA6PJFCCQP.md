ID: ISSUE-LOCAL-01MAK08TZ29YB9WWFA6PJFCCQP
Title: NemoChonk TT W4: the TT forward entry behind the registered NemoChonkForCausalLM factory
Row: NEW-CANDIDATE-PORTS
State: OPEN
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-24
Updated: 2026-12-24
Closed: -

## Problem

The fourth Tenstorrent implementation wave of the NemoChonk TT plan, and the wave that makes the staged GDP ladder reachable from production. W1 registered and gated four TT pieces (kClampSquareRelu, the kSigmoidBiasTopK k=10 padded-bucket arm, the NoPE MQA decode arm, the MXFP4 dense arm); W2 landed kGdpDeltaRule with its unit gate and the H=1 arm; W3 composed the 3-step GDP mixer at the pinned shapes. None of it is reachable from a production entry point: every piece lives behind tests/vt/test_tenstorrent_backend.cpp, and W3's ## Owed names 'the TT NemoChonk forward is the entry wave's' while W1's ## Owed names 'Production wiring of kClampSquareRelu into the NemoChonk FFN ... owned by the NemoChonk forward row'. The registered forward (src/vllm/model_executor/models/nemochonk_registry.cpp:86 ForwardNemoChonkForCausalLM) dispatches to the CPU NemoChonkForward unconditionally - no queue-device branch exists. W4 adds the TT forward arm: the ModelRegistry::Forward device dispatch (the kolibri1_registry.cpp:466 pattern), a new nemochonk_tt_forward TU composing the GDP chain per the W3 scaffold's proven recipe (kMatmulBT -> kCausalConv1dFwd -> host decay/beta -> kGdpDeltaRule -> host o_norm -> kMatmulBT), the first production kClampSquareRelu callers (dense FFN and MoE experts), and the 8 DSA sublayers refused BY NAME in the TT arm. The gate is PRODUCTION REACHABILITY: a tiny synthetic NemoChonk config decoding through ModelRegistry::Forward with a TENSTORRENT queue, token-exact (or a ratified distributional gate) against the CPU arm on the same synthetic checkpoint. MTP, FP8 KV, MXFP4 keep-quant and the vision tower stay Owed; the LoadedEngine::FromModelDir loader refusal stays until the real-weights end-to-end leg and the DSA consumer land (ISSUE-LOCAL-01MA7KVDZ02818NQF353P7S424). Spec: .agents/specs/nemochonk-nano-tt-w4-forward.md. Evidence base: ISSUE-LOCAL-01MAJ36YPB4VZNKFK93HQRDJ1M (W3), ISSUE-LOCAL-01MAGQS10W0RD8F36ED8ZJJ1NE (W2), ISSUE-LOCAL-01MA3VXE262WRVDMNGY4CWK974 (W1), ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN (W0 census, OPEN).

## Resolution

- 2026-12-24 (implementer, P150): LANDED as implementation-landed-awaiting-review. The dispatch is in
  (`ForwardNemoChonkForCausalLM` switches on the queue device, the `kolibri1_registry.cpp:464`
  shape; commits `81db8dffb` red-first, `b98366814` the arm), the arm is
  `nemochonk_tt_forward.{h,cpp}` mirroring `NemoChonkForward` stage for stage, and the gate
  `test_nemochonk_tt` (3 cases / 50 assertions) is GREEN: greedy decode token-exact (10, 2, 3)
  through `ModelRegistry::Load`/`Prepare`/`Forward` on a TENSTORRENT queue vs the CPU queue of the same
  registration, last-row logits max_abs 5.7e-4 at the final 0.001 band. The three-mutation set is RED
  with byte-for-byte restores: deleting the TT dispatch branch (case 1 falls to the by-name refusal),
  kClampSquareRelu -> plain relu (token flip + max_abs 1.2e-2..5.8e-2), conv outputs -> raw projections
  (max_abs 1.4e-3..5.3e-3). The FIRST production kClampSquareRelu callers are wired (dense FFN, routed
  experts, shared expert), and a `*` pattern refuses identically on both arms (same
  `NemoChonkRefuseDsa` call). CPU tier unchanged: `test_nemochonk` 223|223,
  `test_nemochonk_forward` 59094|59094, `test_model_registry` 1299|1299. The loader entry stays
  refused (`FromModelDir`, ISSUE-LOCAL-01MA7KVDZ02818NQF353P7S424) - reachability here is
  `ModelRegistry::Forward`. Owed moved to the spec ## Owed unchanged (device o_norm and decay/beta
  carriers, DSA on TT, pinned-scale MoE, MTP/FP8 KV/MXFP4 keep-quant/vision/GGUF). Red, green,
  mutation and FULL values: the spec ## Evidence; logs /tmp/nk-w4-logs/.

- 2026-12-24 (spec author): W5-scoped successor filed as
  `ISSUE-LOCAL-01MAMMCQYSKN9T6MZR1QKP1B09` — lift the real-checkpoint loader
  refusal so the registered factory serves the published checkpoint
  (`/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview`, sha256-verified
  against W0's published LFS table). This issue's reachability claim
  (`ModelRegistry::Forward` on the synthetic gate) stands as landed on
  `origin/main` (`8da27f82c`, with the records commits `93e97ea45` and
  `7350b821a`); the loader wiring stays with
  `ISSUE-LOCAL-01MA7KVDZ02818NQF353P7S424` until the real-weights end-to-end leg
  and the DSA consumer land.
