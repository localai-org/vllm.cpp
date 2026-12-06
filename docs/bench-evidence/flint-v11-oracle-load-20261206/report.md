# flint v1.1 oracle load evidence — 2026-12-06

Denominator bring-up for the FLINT v1.1 lane. Oracle: llama.cpp master tip
`2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737` (build string
`b2303-2ed8d0971`, GNU 16.2.1, Linux aarch64, CPU Release,
`GGML_CUDA=OFF GGML_VULKAN=OFF GGML_BLAS=OFF GGML_BACKEND_DL=OFF
GGML_NATIVE=ON GGML_OPENMP=ON`), pinned in
[`.agents/oracles/llama-cpp-flint-v11.md`](../../../.agents/oracles/llama-cpp-flint-v11.md).

## What was run

```sh
bin/llama-cli -v -m /mnt/models/unsloth-flint-v1.1-GGUF/BF16/flint-v1.1-BF16-00001-of-00003.gguf \
  -ngl 0 -p 'The capital of France is' -n 32 --temp 0 -st
```

Host: local aarch64 box, 256 GB RAM, MemAvailable 198 GB pre-checked
(>= 100 GB gate). `load-verbose.log` in this directory is the full run.

## Result

- No refusal: `general.architecture = flint` accepted; 57 KV pairs / 779
  tensors merged from the 3-shard split; shards auto-discovered; ~35-60 s
  mmap load.
- Greedy generation (temp 0) is coherent reasoning ([Start thinking] /
  Analyze the Request / ...). Rates: prompt 3.1 t/s, generation 1.1 t/s —
  the box's near-single-thread default path, NOT a benchmark denominator.

## Census (from the log's kv dump)

`n_embd 2048`, `n_layer 49`, heads 32/4, head_dim 128, `n_swa 513` with
`is_swa_any = 1` (44 SWA + 5 full layers, `sliding_window_pattern` ==
`rope_pattern`, both `arr[bool,49]`), `n_ff 6144`, experts 256/6,
`expert_feed_forward_length 512`, `expert_shared_feed_forward_length 1024`,
`expert_shared_count 2`, `leading_dense_block_count 2`,
`expert_gating_func 2` (sigmoid), `expert_weights_norm true`, scale 1.0,
`rms_eps 1e-6`, `rope.freq_base 10000`, context 262144, vocab 150144,
`split.count 3`, `split.tensors.count 779`, shard 1 carries 0 tensors.

## What this does NOT evidence

The weight level: no vllm.cpp token gate against this oracle yet. The oracle
greedy goldens for that gate are captured per prompt
(`/tmp/flint-v11-lane/goldens/golden-N-raw.log`, temp 0, seed 42, `-st`,
`-n 128`) and are the CPU port wave's denominator.
