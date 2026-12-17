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
scope = the nemochonk architecture only: its GGUF conversion and its text graph, as far as the open draft carries them (text-only, no vision tower, no MTP, no sparse attention)
pin = 56489a569ded577e5420cedb839c47f0b338a17a
pin_label = pr-35028-draft
pinned_on = 2026-12-17
gateable = no
evidence = ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN
```

## Status

- [ggml-org/llama.cpp PR #35028](https://github.com/ggml-org/llama.cpp/pull/35028)
  by ngxson is an OPEN DRAFT. The pin above is the tested commit, `56489a56`.
  A draft head moves, so the SHA identifies it and the PR number does not.
- A second attempt, PR #35025, exists. It is not the pin: two attempts mean
  neither is "the" llama.cpp for this model until one lands.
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
