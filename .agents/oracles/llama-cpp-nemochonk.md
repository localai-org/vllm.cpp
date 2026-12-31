# `llama-cpp-nemochonk` — the mainline llama.cpp nemochonk record

A scoped llama.cpp record for the `nemochonk` architecture: mainline
llama.cpp has carried it since PR #35028 merged 2026-12-17 (first release
b13465, Dec 18; built-in MTP-in-GGUF via #35052, `3ea58b1`). Nano
95B-A7B and Flash 422B-A24B are supported with vision, DSA/sparse
attention and MTP, tested upstream on real weights (Metal + CUDA). This
record does not replace the stock [`llama-cpp`](llama-cpp.md) floor, does
not outrank vLLM, and is never a mirror source. One file holds one pin,
so the nemochonk-specific scope keeps its own record.

```oracle-pin
id = llama-cpp-nemochonk
role = secondary
upstream = https://github.com/ggml-org/llama.cpp
scope = the nemochonk architecture only: its GGUF conversion, text graph, vision tower, DSA/sparse attention and the MTP head, as PR #35028 (merged) plus #35052 (MTP-in-GGUF) carry them
pin = 80ca635e13fe0baadbb82861e5937b0400ce7ba2
pin_label = merged-pr-35028
pinned_on = 2026-12-18
gateable = no
evidence = ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN
```

## Status

- [ggml-org/llama.cpp PR #35028](https://github.com/ggml-org/llama.cpp/pull/35028)
  by ngxson MERGED on 2026-12-17; the pin above is the merge commit on master,
  `80ca635e1`, which release b13465 (2026-12-18) first carries. MTP-in-GGUF
  landed via #35052 (`3ea58b1`, 2026-12-18), also inside b13465. Upstream's
  own real-weight tests pass on Metal and CUDA (chat, tool calls, OCR;
  Nano decode 25.40 tok/s baseline, 28.64 with MTP). An earlier draft of
  this record pinned the PR head `56489a56` (17:27Z), which is 4.5h OLDER
  than the merge (22:02Z): a peer cross-check flagged it and the commit
  metadata was re-verified against llama.cpp's own history. The mudler APEX
  GGUF README documents `80ca635e1` as its conversion point ("converted
  with llama.cpp at 80ca635e1, where PR #35028 was merged; use that commit
  or later").
- A second attempt, PR #35025, existed; #35028 is the one that landed, so
  the merge commit above is the pin.
- Community GGUF builds of NemoChonk exist (the AtomicChat builds), converted
  at a 2048-token cap and carrying no vision tower, no MTP and no sparse
  attention; the official `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`
  MXFP4 build and the Flash shards are the full-mechanism artifacts.
- `gateable = no` here: no quant-matched build or run is recorded on THIS
  host against our CPU arm — upstream's runs are theirs, not a floor we
  measured. Correction 2026-12-31 (ISSUE-LOCAL-01MB5SJJ60Z9KBV0MCZ3YQE985):
  the record's earlier "open draft, no released llama.cpp defines it"
  framing was stale — mainline support is the fact since b13465 — and the
  quant-matched CPU/GGUF floor comparison is now UNBLOCKED and owed
  (build b13465+ on the aarch64 host, official or converted GGUF, node-3
  benchmark reservation).

## Why the `llama-cpp` file cannot carry this pin

`scripts/check-oracle-pins.py` admits exactly one ` ```oracle-pin ` block per
file, so one file holds one revision. The `llama-cpp` record is deliberately
the stock release floor pinned elsewhere, and this record carries the
nemochonk-specific scope and role. Folding this pin into that record would
quietly change what the floor means for every measurement already taken
against it. Two records therefore say two different true things.
