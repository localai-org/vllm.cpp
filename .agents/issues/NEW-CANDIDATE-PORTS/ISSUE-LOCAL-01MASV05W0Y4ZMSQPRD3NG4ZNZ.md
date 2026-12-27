ID: ISSUE-LOCAL-01MASV05W0Y4ZMSQPRD3NG4ZNZ
Title: W6: per-layer deferred expert streaming unblocks the NemoChonk real-weights load leg
Row: NEW-CANDIDATE-PORTS
State: OPEN
Kind: feature
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-26
Updated: 2026-12-26
Closed: -

## Problem

The W5 lift landed with the real-weights LOAD leg capacity-blocked: the all-at-once f32 expert materialization needs ~381 GB resident (90.2 G expert params x 4 B + ~20 GB) against this host's ~225 GB (spec nemochonk-nano-tt-w5-realckpt.md ## Evidence). The operator chose the storage-contract solution: per-layer deferred expert streaming mirroring the Qwen3.5 deferred-expert mechanism (qwen3_5.cpp:9476-9482 MaterializeAllDeferredExperts fallback vs the :9506-9518 per-layer interleave), with rapidtt's host-RAM expert residency as prior art (contract only; our dequant math stays vLLM-mirrored token-exact). Spec: .agents/specs/nemochonk-nano-tt-w6-stream.md. Gate: the opt-in load-through leg runs on THIS host with peak RSS recorded under ~200 GB, census identical to W5, DSA-refusal identity on real weights; FULL + canaries unchanged.

## Resolution

- 2026-12-26: LANDED on `row/NEW-CANDIDATE-PORTS-nemochonk-tt-w6-stream`
  (red-first: the deferred unit gate failed on the missing mode at
  `4947f69b8`, then the reader/interleave/registry landed). The
  load-through leg runs on this host: duration 59.8 s, peak RSS 26.57 GB
  (asserted < 200 GB), census identical to W5 (deferred bucket 20,480
  packed expert names, skipped classes byte-equal, zero unaccounted over
  60,861), streaming window byte-identical to the eager primitive on
  repeat, both-arms DSA refusal byte-identical at sublayer 5.
  `test_nemochonk_tt` 3|50 token-exact with the TT arm deferred;
  `test_nemochonk` 238|238 and `test_model_registry` 1299|1299 (CPU arm
  untouched). sha256 step 0 re-verified (all six). Two real-bytes reader
  gaps fixed on the way (the BF16 + F32-qscale dense arm; the DSA block
  read-before-refuse ordering) plus one latent ledger bug
  (`accounting.loaded` had no writer). One NEW Owed item recorded in the
  spec: the fork-faithful mxfp8-requant of the BF16 + F32-qscale pairs
  (model.py:915), owed before or with the real-weights token gate.
  Full evidence: spec nemochonk-nano-tt-w6-stream.md ## Evidence.
- 2026-12-27 (spec author): W7-scoped successor filed as
  `ISSUE-LOCAL-01MAV792681SC19NE742PQRC1T` — the DSA indexer + sparse MQA
  wave this issue's `## Owed` names ("DSA support (next wave — the refusal
  blocks the token gate beyond sublayer 5)"). The W7 census verification ran
  first (evidence `nemochonk-tt-w7-census-20261227`): a DSA block is not
  empty in the checkpoint — 16 attention tensors per sublayer (128 total),
  skip-accounted whole by the reader — so W7 both un-skips the load and
  computes the indexer + sparse MQA. CPU-first gates; device gates queued for
  the next card window. This dated pointer was re-applied on the W6 target
  version during the W7 rebase.
