# TT anchor re-capture: the 27B pair and its b10451 gap (2026-12-18)

Row `BACKEND-TENSTORRENT`, issue `ISSUE-LOCAL-01MA4S1DCJ3YQV29QXXK3NETXE`.
Host thalia. This is the minimal evidence subset for the 27B keep-quant TT
gate re-capture; the raw oracle logit dumps are ~350 MB and are not committed.

## Contents

| File | What it is |
|---|---|
| `b10451-validation.txt` | the b10451 oracle's identity, build recipe, artifact hash, and result |
| `wrong-binary-build-info.txt` | why the rejecting binary was not b10451 (build 7050, shadowed `libllama.so.0`) |
| `b10451-load-run-excerpt.txt` | `n_layer = 64`, `n_layer_all = 65`, and `ORACLE_RC=0`, trimmed from the full load log |
| `b10451-neartie-script.log` | the pinned gap script over the **committed** TT ids: reproduces the old 62-mnat array at all 256 cells |
| `neartie-gap-newids-b10451.log` | the same script over the **re-captured** ids, with its command line: max 88 mnats at (11,5), 8 non-zero cells |
| `tt-dump-b10451-excerpt.txt` | the TT capture's dumped-ids line and its gate summary |
| `27b-tt-regate-b10451pair.log` | the re-gate on the new pair: 16/16 PASS, 147/147 assertions, 0 forward-divergent |

The full load log and the full TT dump log are kept outside the tree at
`/tmp/tt-anchor-recapture/repair/oracle/validate/b10451-load-run.log` and
`/tmp/tt-anchor-recapture/repair/27b-tt-dump-b10451.log`.

## Non-evidence, recorded as dispositions

- `/tmp/tt-anchor-recapture/repair/27b-tt-marginprobe-head.log` (`VT_MARGIN_PROBE=1`): DISCARDED. The
  per-step probe perturbs the executed path and its token sequence disagrees
  with the kept sampler dump; no number from it is cited.
- `/tmp/tt-anchor-recapture/repair/27b-cpu-anchor-measure.log`: CPU diagnostic only, not committable
  evidence. It reached the anchor loop through an uncommitted
  `VT_GATE_MEASURE_CPU` bypass that is absent from the tree, and its probe
  source was never committed.

## Reproducing the gap derivation

The oracle is llama.cpp b10451 (commit `10bf611e`, CPU-only) at
`/tmp/b10451-build`; the raw-f32 dump reader is the scratch
`/tmp/b10451-tools/llamacpp_dump`. The dumps were regenerated into
`/tmp/tt-anchor-b2` from the committed re-captured ids and the committed
prompts, then the pinned script ran:

```sh
LD_LIBRARY_PATH=/tmp/b10451-build/bin /tmp/b10451-tools/llamacpp_dump \
  /mnt/models/unsloth-qwen3.8-27B-gguf/Qwen3.8-27B-Q4_K_M.gguf /tmp/tt-anchor-b2 16 16 32
python3 scripts/qwen3-neartie-gap-llamacpp-oracle.py \
  --golden-dir /tmp/tt-anchor-b2 --oracle-dir /tmp/tt-anchor-b2 \
  --our-ids our_ids.i32 --max-tokens 16 --topk 20 --greedy-prefix ""
```

Its `neartie_gap_mnats.npy` equals the committed
`tests/parity/goldens/qwen38_gguf_q4km_27b/neartie_gap_mnats_tenstorrent_capture.npy`
bit-for-bit (`numpy.array_equal`), with the same 8 non-zero cells
(32, 61, 8, 60, 14, 62, 88, 72 mnats) and the same 88-mnat maximum at (11,5).
