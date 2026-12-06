# Oracle: llama.cpp master `2ed8d0971` (b2303), the flint v1.1 pin

A third llama.cpp record, in the same shape as
[`llama-cpp-flint`](llama-cpp-flint.md) (which stays pinned to PR #30928 /
v1.0 — DO NOT advance it; `scripts/check-oracle-pins.py` admits one pin per
file). The v1.0 head `1b44e3077` predates the v1.1 container: the published
`unsloth-flint-v1.1-GGUF` BF16 split carries `expert_shared_count = 2` and a
rewritten 44-sliding/5-full layer schedule, and master tip `2ed8d0971` loads it
cleanly where the v1.0 head is unmeasured on it. This pin denominates the
FLINT v1.1 lane only. It does not replace the [`llama-cpp`](llama-cpp.md)
oracle, it does not outrank vLLM, and it is never a mirror source.

## Provenance

ggml-org/llama.cpp master tip `2ed8d0971` ("moe-cache : pipelined direct I/O
reads of the uploaded experts #33698"), build string `b2303-2ed8d0971`
(GNU 16.2.1, Linux aarch64, CPU Release, GGML_NATIVE=ON, OpenMP on — flags
copied from the inkling build cache). `src/models/flint.cpp` at that tip was
last touched by `a38695013`. The v1.1 architecture string is unchanged
(`flint`), so this is a REVISION advance of the same architecture oracle, not a
new one; the v1.0 pin stays for the v1.0 gates already measured against it.

## The artifact

`/mnt/models/unsloth-flint-v1.1-GGUF/BF16/`, a 3-shard llama.cpp split
(metadata-only shard 1: 0 tensors, all 57 KV pairs; shards 2/3 carry the 779
tensors, ~79.6 GB total). sha256, one per shard:

| shard | bytes | sha256 |
|---|---|---|
| `flint-v1.1-BF16-00001-of-00003.gguf` | 5.2 MB | `a02c23de03ac28ab058f556e2fb56ab81278b6117bfbc020a55e70b0e33ca75d` |
| `flint-v1.1-BF16-00002-of-00003.gguf` | 47.3 GB | `3037b74fc5dca5213ffb5e8d97ae4b9ac1602271ef154a45d2bbf485c17f27f1` |
| `flint-v1.1-BF16-00003-of-00003.gguf` | 28.6 GB | `08ac388031fee4a80320115bec0f69bde4b0d67d11d9806aa6bf8b7b2d685cf6` |

## Load recipe

```sh
bin/llama-cli -m /mnt/models/unsloth-flint-v1.1-GGUF/BF16/flint-v1.1-BF16-00001-of-00003.gguf \
  -ngl 0 -p '<prompt>' -n 128 --temp 0 --seed 42 -st -no-cnv
```

Timeout-wrap every load (80 GB bf16; pre-check MemAvailable >= 100 GB).
Shards auto-discovered from the `-NNNNN-of-MMMMM` name. Current master
renamed the old `--no-cnv`/`--no-conversation` flag pair; `-st`
(`--single-turn`) gives the one-shot completion path the goldens use.

## hparams dump (print_info, from the verified load)

```
arch           = flint
n_embd         = 2048   n_embd_out = 2048
n_layer        = 49     n_layer_all = 49
n_head         = 32     n_head_kv = 4     n_embd_head_k/v = 128/128
n_embd_k_gqa   = 512    n_embd_v_gqa = 512
n_swa          = 513    is_swa_any = 1    (hybrid sliding/full, 44 SWA + 5 full)
n_ff           = 6144
n_expert       = 256    n_expert_used = 6
flint.expert_gating_func = 2
flint.expert_feed_forward_length        = 512
flint.expert_shared_feed_forward_length = 1024
flint.expert_shared_count               = 2
flint.leading_dense_block_count         = 2
flint.expert_weights_norm = true         flint.expert_weights_scale = 1.0
flint.attention.layer_norm_rms_epsilon  = 1e-6
flint.rope.freq_base      = 10000.0
flint.attention.sliding_window_pattern / rope_pattern = arr[bool,49], equal
```

```oracle-pin
id = llama-cpp-flint-v11
role = secondary
upstream = https://github.com/ggml-org/llama.cpp
scope = the flint v1.1 container (expert_shared_count=2, 44/5 sliding schedule): its split-GGUF load and the CPU GGUF floor the v1.1 token gate replays against
pin = 2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737
pin_label = b2303-2ed8d0971
pinned_on = 2026-12-06
gateable = yes
evidence = docs/bench-evidence/flint-v11-oracle-load-20261206/report.md
```

**`gateable = yes` for metadata + load, as of 2026-12-06.** The pin BUILDS and
RUNS the v1.1 container on the local aarch64 box (198 GB free, pre-checked):
no refusal, no missing key, greedy generation at temp 0 is coherent reasoning
(prompt 3.1 t/s, generation 1.1 t/s, not a benchmark denominator). The WEIGHT
LEVEL is still owed: a token gate on this container from vllm.cpp's CPU port
is the CPU port wave's denominator work and is NOT claimed by this pin. The
oracle greedy goldens captured for it live with the lane record
(`/tmp/flint-v11-lane/goldens/`); the tracked evidence report under
`docs/bench-evidence/flint-v11-oracle-load-20261206/` carries the load and
census. Untracked working logs stay out of the tree.
