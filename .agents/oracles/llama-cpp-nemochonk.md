# `llama-cpp-nemochonk` — the llama.cpp draft that tries to read NemoChonk

A scoped llama.cpp record for the `nemochonk` architecture, admitted for one
narrow reason: no released llama.cpp can name it, so the stock
[`llama-cpp`](llama-cpp.md) pin has nothing to say about this model. It does
not replace that oracle, it does not outrank vLLM, and it is never a mirror
source. The open draft is the only llama.cpp reference that exists.

```oracle-pin
id = llama-cpp-nemochonk
role = secondary
upstream = https://github.com/ggml-org/llama.cpp
scope = the nemochonk architecture only: its GGUF conversion and its text graph, as far as PR #35028 carries them (text-only, no vision tower, no MTP, no sparse attention)
pin = 80ca635e13fe0baadbb82861e5937b0400ce7ba2
pin_label = merged-pr-35028
pinned_on = 2026-12-18
gateable = no
evidence = ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN
```

## Status

- [ggml-org/llama.cpp PR #35028](https://github.com/ggml-org/llama.cpp/pull/35028)
  by ngxson MERGED on 2026-12-17; the pin above is the merge commit on master,
  `80ca635e1`. An earlier draft of this record pinned the PR head
  `56489a56` (17:27Z), which is 4.5h OLDER than the merge (22:02Z): a peer
  cross-check flagged it and the commit metadata was re-verified against
  llama.cpp's own history. The mudler APEX GGUF README documents `80ca635e1`
  as its conversion point ("converted with llama.cpp at 80ca635e1, where PR
  #35028 was merged; use that commit or later"). A run against the model is
  still unmeasured on both sides, so gateable stays no.
- A second attempt, PR #35025, existed; #35028 is the one that landed, so
  the merge commit above is the pin.
- Community GGUF builds of NemoChonk exist (the AtomicChat builds), converted
  at a 2048-token cap and carrying no vision tower, no MTP and no sparse
  attention. A build that drops three of the model's mechanisms is a partial
  denominator at best; state which side ran what before quoting any ratio.
- `gateable = no` here: no build or run of this draft is recorded on this
  host, and this session did not make one. The local issue
  `ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN` owes the measurement.

## Why the `llama-cpp` file cannot carry this pin

`scripts/check-oracle-pins.py` admits exactly one ` ```oracle-pin ` block per
file, so one file holds one revision. The `llama-cpp` record is deliberately the
stock release floor, and an open draft is not something a user can get today.
Folding a draft head into that record would quietly change what the floor means
for every measurement already taken against it. Two records therefore say two
different true things.
