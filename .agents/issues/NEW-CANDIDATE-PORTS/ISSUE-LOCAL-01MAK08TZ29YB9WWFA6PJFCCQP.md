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

-
