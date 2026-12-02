# Resolution — ISSUE-LOCAL-01M8TBA3XW1Y284PBJTYV8PWXS (falsified, 2026-12-02)

Falsification date: 2026-12-02. Adjudicated by the ENG-CHUNKED-PREFILL seam lane; the
tree falsifies the defect this issue describes.

## Evidence

1. **The T5 runner-level fixture (seam commit dca788a16).** The fixture runs TWO
   sequential 10-token chunked prefills on one runner, records every forward input,
   and asserts each field reassembles byte-for-field to the unchunked path.
   66/66 assertions GREEN. No repair exists because no defect reproduces: the
   chunk continuation does not corrupt state across sequential requests on the
   runner the seam ships.

2. **The M-dispatch explanation.** The only chunked-vs-unchunked bitwise difference
   on the kolibri-1.1 path is MatmulBTQuant's GEMM/GEMV dispatch by M. A 4-token
   chunk and a 5-token whole prompt take different projection code paths, so the
   per-row prefill arithmetic differs at 1-2 ULP between chunkings BY DESIGN, not
   by corruption.

3. **The corrected interpretation.** The reported "standalone-exact prompt flipping
   mid-battery" compared two different arithmetics: the standalone measurements ran
   UNCHUNKED (UB=0) while the battery ran CHUNKED (VT_PROBE_UBATCH=512, plan (1,4)).
   A prompt that is exact under one dispatch can flip under the other — that is the
   ULP tie cascade this lane is chasing (see PROCESS.md 2026-12-02 waves), not
   cross-request state corruption on the sparse-kv-source + recurrent cache path.

4. **Direction of convergence.** The oracle golden (llamacpp-pr32891-5f4d22289.json)
   was captured CHUNKED (server checkpoint split 1/4 per the 2026-12-02 rule pin),
   so the CHUNKED engine configuration is the one that should converge toward the
   oracle denominator.

## Falsified claims

- "The chunked-prefill continuation corrupts state across sequential requests on
  the kolibri-1.1 hybrid cache path" — falsified by dca788a16 (66/66 green,
  field-for-field reassembly assertion).
- "6/24 vs 7/24 evidences a chunk regression from corruption" — reclassified as
  the projection-dispatch ULP lever; the comparison of the two dispatches against
  the chunked oracle denominator is owned by the lane's ULP ladder, not by an
  issue.
