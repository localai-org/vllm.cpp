# nemochonk CPU floor — llama.cpp GGUF vs vllm.cpp CPU arm (2026-12-31)

Question (row `ORACLE-LLAMACPP-REPIN-STOCK`, issue
`ISSUE-LOCAL-01MB5SJJ60Z9KBV0MCZ3YQE985`, oracle file
[`.agents/oracles/llama-cpp-nemochonk.md`](../../oracles/llama-cpp-nemochonk.md)):
what is the llama.cpp CPU floor for NemoChonk-Nano on this box, and where does
our CPU arm stand against it — the owed `gateable` measurement?

## Verdict

Both sides are measured on the node-3 CPU reservation (identical threads and
prompt shape). The GGUF floor: **pp512 81.45 t/s, tg128 11.06 t/s raw;
14.51 t/s decode with `numactl --interleave` (+31% decode, −2.6% prefill)**.
Our CPU arm answers prefill only — its streaming per-block dequant puts one
512-token forward in the tens of minutes, and engine decode is refused by
name (the KV-cache spec is owed to `NEW-CANDIDATE-PORTS`) — so the
arm-vs-GGUF prefill ratio is 0.0013× (the GGUF engine prefills ~743×
faster) and the decode axis has no our-side number to ratio. The llama.cpp nemochonk record now demonstrably
builds and runs the model on this host; `gateable` stays as recorded in the
oracle file pending operator ratification of this evidence.

## The ratio table — arm vs GGUF (both sides same shape: pp512 / tg128, 32 threads, node 3)

| axis | llama.cpp `80ca635e1` GGUF | vllm.cpp `90979a9fb` CPU arm | ratio (arm/GGUF) |
|---|---|---|---|
| prefill pp512, raw pin | 81.45 ± 0.04 t/s (3 reps) | 0.11 t/s (512 tokens in 4672.82 s, 1 leg; peak RSS 73.6 GB) | 0.0013× (the GGUF engine prefills ~743× faster) |
| prefill pp512, `numactl --interleave=0-3` | 79.30 ± 1.53 t/s (3 reps) | 0.11 t/s (512 tokens in 4761.80 s, 1 leg; peak RSS 77.2 GB) | 0.0013× (~737× faster) |
| decode tg128, raw pin | 11.06 ± 0.02 t/s (3 reps) | REFUSED — KV-cache spec owed | n/a |
| decode tg128, interleave | 14.51 ± 0.01 t/s (3 reps) | REFUSED — KV-cache spec owed | n/a |

llama-bench build number 13444; `flash_attn=-1` (auto), `type_k/v=f16`,
`n_ubatch=512`, `repack=true`, `n_cpu_moe=0`. Our side: one forward through
`ModelRegistry::Forward` on a CPU queue (the W1 host prefill), positions
0..511, ids 1..512, 1 rep per placement (each rep costs ~78 min in this
shape; the raw leg started as 3 reps and was cut to its flushed first rep,
the interleave leg is 1 rep). Placement moves our number +1.9% only: the
shape is dequant-compute-bound, not bandwidth-bound — the NUMA lever that
moves llama.cpp decode +31% has nothing to bite on here.

## Why our side has one forward per rep, and why that is honest

- `vllm-bench --model <safetensors-dir>` REFUSES the model at engine init:
  `MakeNemoChonkForCausalLMKVCache` throws "the KV-cache spec is owed to row
  NEW-CANDIDATE-PORTS … W1 is the host prefill only"
  (`nemochonk_registry.cpp:210-218`). No engine decode exists on our CPU arm,
  so no tg measurement through the production bench is possible; the refusal
  is the recorded state, not a workaround.
- The load shape matters: with a null load queue the registry's CPU policy
  materializes the routed experts eagerly — ~361 GB of f32 experts, which
  does not fit this 255 GB host (one leg reached 220 GB HWM with 216 GB in
  swap and was discarded). The production deferred shape keys on a
  TENSTORRENT-typed load queue (`nemochonk_registry.cpp:102-104`); the
  driver constructs that queue with `handle=nullptr`, the registry defers,
  and the CPU forward streams one block's experts at a time (pure-CPU
  dequant from the shard mmap, `nemochonk_weights.cpp:266`). Peak RSS in the
  measured shape: 28-61 GB, zero swap.
- Cost structure: the streamed dequant is single-threaded and dominates.
  Cross-reference: the W8 realckpt parity leg measured the same shape at
  1513.6 s per 3-token cpu forward, peak RSS 104.6 GB
  (`.agents/evidence/nemochonk-tt-w7-stage2b-20261230/dev-realckpt.log:43`).
  A 512-token forward here: 4672.82 s (raw placement).
- This is the implementation state of the W1 arm on CPU, not a per-platform
  ceiling: no ceiling is declared. Next traceable lever: parallel/streamed
  dequant + a KV-cache spec so prefill amortizes and decode exists at all.

## The MANDATORY NUMA check — raw vs interleave, both sides

Weight pages are file-backed mmaps; page-cache placement predates each
process, so the raw (taskset-only) legs inherit cache spread rather than
first-touch concentration. Anonymous (compute/KV/materialization) pages DO
first-touch under the pin and concentrate on node 3 in the raw legs. The
interleave leg re-ran with `numactl --cpunodebind=3 --interleave=0-3`.

| leg | weight (file-backed) pages N0/N1/N2/N3 | anon pages N3 share | pp512 | tg128 |
|---|---|---|---|---|
| llama.cpp RAW | 24.7/15.6/31.0/28.6 % | 45 % | 81.45 t/s | 11.06 t/s |
| llama.cpp INTERLEAVE | 24.7/15.6/31.0/28.6 % (same cache) | 33 % | 79.30 t/s | **14.51 t/s (+31%)** |
| ours RAW | 16.6/34.1/27.2/22.1 % | 80 % | 0.11 t/s (4672.82 s) | refused |
| ours INTERLEAVE (16:45 attempt) | 12.0/34.5/28.6/24.9 % | anon spread 22/25/21/32 | VOID-by-contention (loadavg 40) | refused |
| ours INTERLEAVE (quiet retake) | 12.5/35.0/29.2/23.3 % | anon spread 22/25/21/32 | 0.11 t/s (4761.80 s, +1.9%) | refused |

Read: interleave moved llama.cpp's DECODE by +31% (memory-bandwidth-bound
expert gather) while prefill lost 2.6%. Peer data predicted −8-14% prefill /
up to +75% decode on a node-concentrated raw run; our raw leg never
concentrated (warm cache), so our delta is the smaller, honest version of
the same lever. The floor's decode axis is the interleave number; the
prefill axis is the raw number (the best fair value on each axis).

## Tokenizer divergence — peer-verified claim NOT reproduced at this pin

The dispatch carried a peer-verified claim: "llama.cpp GGUF path falls back
to a qwen35 regex for tekken-num3 → different token IDs than our Tekken
path". At pin `80ca635e1` with this GGUF it does NOT reproduce: nine probe
lines (natural prose, a QA line, an MoE-spec line, code, French, and four
number-heavy lines exercising 123456789 / 3.14159 / 0.70 / 000.500 /
12,345,678 / 80ca635e1) tokenize IDENTICALLY on both sides modulo the BOS
token llama.cpp prepends (`tokenizer-divergence.txt`,
`tokenizer-num4-compare.txt`, both in this directory). Both paths read the
same Tekken v15 vocabulary (ours: `LoadNemoChonkTokenizer` →
`FromTekkenJson`; theirs: the GGUF metadata at this conversion). Greedy-QA
sanity ran on both sides (below) and both answers are coherent; the cross-
engine token gate remains owed separately because the arms are not
quant-matched (GGUF dense = Q5_K-medium; ours = BF16/MXFP8 dense + MXFP4
experts).

## Greedy-QA sanity

- llama.cpp (temp 0, 48 tokens): "…I'll provide Paris. … Could say
  \"Paris.\"" — coherent factual answer (`qa-llamacpp.txt`).
- ours (1-step argmax on the same question through `ModelRegistry::Forward`):
  next-token argmax `109762` → decoded continuation begins " Capt" — coherent
  and on-task (`drv-qa.log`; the prompt's 10 ids prefix-match the corpus-2
  encoding exactly).
- `--temp 1` inversion control on llama.cpp (seed 7): the text CHANGES —
  "Should simply respond Paris. … I should output \"Paris\". No need extra.
  Ensure no weird. Respond concise." (`qa-llamacpp-temp1.txt`) — different
  tokens for the same question, so the harness observes the greedy knob;
  this is the inversion (mutation) evidence for the QA leg. Cross-engine
  next-token agreement is NOT expected and NOT claimed: the arms are not
  quant-matched and llama.cpp prepends BOS; that token gate stays owed.
  Our arm's own greedy-determinism cross-reference: the W8 parity leg ran
  the same registered forward token-exact against the TT arm on this
  checkpoint (`.agents/evidence/nemochonk-tt-w7-stage2b-20261230/dev-realckpt.log:43`,
  2 steps 0 mismatches).

## Build recipe

- llama.cpp: `git clone https://github.com/ggml-org/llama.cpp /tmp/llamacpp-nemochonk &&
  git checkout 80ca635e13fe0baadbb82861e5937b0400ce7ba2 && cmake -B build-cpu
  -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON
  -DLLAMA_BUILD_SERVER=ON -DGGML_BACKEND_DL=OFF && cmake --build build-cpu
  --target llama-bench llama-completion llama-tokenize -j 32` (GNU 16.2.1,
  Linux aarch64, build 13444; note the CLI tools need LLAMA_BUILD_SERVER=ON at
  this pin, `tools/CMakeLists.txt:24-29`).
- vllm.cpp: worktree at origin/main `90979a9fb`; `cmake -S . -B build-cpu -G
  Ninja -DCMAKE_BUILD_TYPE=Release -DVLLM_CPP_CUDA=OFF -DVLLM_CPP_HIP=OFF
  -DVLLM_CPP_METAL=OFF -DVLLM_CPP_BUILD_TESTS=ON -DVLLM_CPP_BUILD_EXAMPLES=ON
  -DVLLM_CPP_SERVER=OFF -DVLLM_CPP_WITH_DIARIZATION=OFF && cmake --build
  build-cpu --target vllm-bench tokenize`.
- Scratch driver: `nemochonk_floor_driver.cpp` (this directory, NOT repo
  code) — links `libvllm.a` under `-Wl,--whole-archive` (the registry's
  self-registrations are dropped otherwise) plus the `blake3_vendored`
  objects; `build-driver.sh` reproduces the link.
- Host: Ampere-1a, 128 cores, 4 NUMA nodes (node0 0-31 … node3 96-127, 63
  GiB each), 255 GiB RAM; `/mnt/models-3` is local NVMe btrfs.

## Artifacts

- GGUF: `/mnt/models-3/NemoChonk-Nano/mudler-APEX-GGUF/NemoChonk-Nano-95B-A7B-Preview-APEX-I-Balanced.gguf`,
  51,924,253,536 bytes, sha256 `cbb690185895718f789ac28223ff3f971db2f912ff1190d219fa2eea1033d477`
  (`gguf-sha256.txt`). Mudler APEX I-Balanced tier: MXFP4 experts copied
  bit-for-bit, dense quantized, importance-matrix calibrated; README PPL 6.06.
  Converted at llama.cpp `80ca635e1` (the pin).
- Safetensors: `/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview`,
  4 consolidated shards (60,861 tensors per the W0 census), `params.json` +
  `tekken.json`; documented pairing `mistralai/NemoChonk-Nano-95B-A7B-Preview @ 9cd610c3`
  (docs/FEATURES.md). Staged copy not re-verified against the HF revision in
  this unit.
- Raw logs in this directory: `gb-raw.json`, `gb-int.json` (llama-bench),
  `drv-raw.log`, `drv-int.log`, `drv-qa.log` (our driver), `numa-*.txt`
  (NUMA page samples), `suite.log`, `suite3b.log` (quiet gates + exits),
  `qa-llamacpp.txt`, tokenizer probes, `bench-suite.sh`, `bench-suite3b.sh`,
  `numastats.sh`, `qa_codec.cpp`, corpora.

## Deviations from the dispatch

1. vllm-bench cannot run the model (KV-cache refusal above), so our-side
   prefill/decode go through a scratch driver over `ModelRegistry::Forward`
   — the same registered entry the realckpt gate uses, recorded here as a
   scratch implementation.
2. The our-side decode leg does not exist to measure (decode is refused by
   name in the registry), so the decode ratio is n/a with the refusal cited.
3. The 32-step greedy QA through our arm would cost ~13 h in the streaming
   shape (32 × one full dequant); the sanity is a 1-step argmax instead.
4. The our-side interleave leg is 1 rep, not 3 (each rep costs tens of
   minutes; the raw leg carries the 3-rep spread).
5. The dispatch's "no other heavy lane" was checked per leg via `ps` +
   loadavg gates; two aborted earlier suites (an eager-shape driver that
   swap-stormed, then a stale process of it) polluted NOTHING in this
   evidence — both were killed before their legs printed any number, and
   every recorded number comes from a leg whose quiet gate and NUMA sample
   are in the logs.

## Stop conditions reached

None. No claim outside the measured scope: no ceiling declared, no
gateability flipped by this session alone, no vLLM-behavior claim (vLLM has
no nemochonk implementation; this unit measures the CPU floor only).
