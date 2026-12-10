# llama.cpp `8e821c7` BUILDS and RUNS the local Qwen4 APEX artifact on CPU, 9 December 2026

Gateability evidence for the `llama-cpp-qwen4exp` secondary oracle
([`../../.agents/oracles/llama-cpp-qwen4exp.md`](../../.agents/oracles/llama-cpp-qwen4exp.md)),
re-measured after the pin moved from `035e2273` to
`8e821c7292c94a291e9b8e8ae4b4bf0debcb0e5b`.

**This is not a floor, not a comparison, and carries no timing claim.** No
vllm.cpp arm ran in this file's own measurements (the token gate is in
[`qwen4exp-cpu-token-gate-20261209.md`](qwen4exp-cpu-token-gate-20261209.md)),
and nothing here may be quoted as a performance number. Every llama.cpp floor
in this tree is still owed by
[#1003](https://github.com/mudler/vllm.cpp/issues/1003).

Date: 2026-12-09 (developer session date). The host clock read
`2026-12-10T05:2xZ` during the runs; the timestamps in the commands below are
the host clock, UTC.

## What ran

CPU only. No GPU lease was taken and no fleet device was touched, because this
build uses no CUDA toolkit and no device.

| Fact | Value |
|---|---|
| host | `thalia`, aarch64 (Ampere-1a), 128 CPUs |
| CPU set for every run | `taskset -c 32-63` (32 of 128) |
| governor on that set | `performance` |
| build parallelism | `-j 8` |
| memory | 255 GiB total |
| compiler | GNU 16.2.1, CMake 4.3.5, Release |
| date | 2026-12-09 |

## Identity, asserted on the tree and not only the commit

The source came from the developer's LOCAL llama.cpp object database at
`/home/lu_zero/Sources/llama.cpp`. No network fetch was made.

```sh
git -C /home/lu_zero/Sources/llama.cpp worktree add \
  /tmp/llamacpp-qwen4exp-master 8e821c7292c94a291e9b8e8ae4b4bf0debcb0e5b --detach
```

A worktree at a detached exact SHA is the same tree as the object, and this was
asserted rather than assumed:

| Check | Command | Result |
|---|---|---|
| the worktree is the pin | `git rev-parse HEAD` | `8e821c7292c94a291e9b8e8ae4b4bf0debcb0e5b` |
| nothing is modified | `git status --porcelain \| wc -c` | `0` |
| the pin is on upstream master | `git rev-parse origin/master` (local ref) | `8e821c7292c94a291e9b8e8ae4b4bf0debcb0e5b` |
| it carries the qwen4 work | `git merge-base --is-ancestor 74e7f4465 8e821c729` | rc=0 |
| the qwen4 pre-tokenizer is present | `git grep -n '"qwen4"' 8e821c729 -- src/llama-vocab.cpp` | `src/llama-vocab.cpp:2586: tokenizer_pre == "qwen4")` |
| fused hyper-connection tensors are handled | `git grep -n 'hc_attn_down_inject' 8e821c729 -- src/models/qwen4exp.cpp` | `src/models/qwen4exp.cpp:261`, `:523`, `:656`, and the `build_hc_mix` body at `:366-424` |

The pinned commit is `2026-12-06T18:30:23+01:00`, subject
`HIP: implement a dpp path for warp_prefix_inclusive_sum (#32867)`. The qwen4
support this gate needs is `74e7f4465` (`model: qwen4 (#33626)`), an ancestor,
not the pin itself: the pin is a later master commit chosen for being complete
in the local object DB.

## Build recipe

```sh
cd /tmp/llamacpp-qwen4exp-master
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
  -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON
cmake --build build -j 8 --target llama-cli llama-tokenize llama-completion llama-server
```

`GGML_NATIVE` resolved to the host's Ampere-1a feature set
(`-mcpu=ampere1a+crc+dotprod+i8mm+nosve+nosme`), which is this box's build, not a
portable one. The four binaries and the two shared objects, by sha256:

| Binary | sha256 |
|---|---|
| `build/bin/llama-cli` | `303c936d3aa6cb391f7154348a4e65ccb81c0a571873cae56dc7369c27577658` |
| `build/bin/llama-tokenize` | `a91666bee258c8d44da3bafa4f139170be47688bd69929dbf8ded38775bb0113` |
| `build/bin/llama-completion` | `259c1509e700f224d92dca9b2ff1f2949a7c471aaf66691b0b81a64efaf7bf4b` |
| `build/bin/llama-server` | `907b6852fcc348dc1b8fb06990f095a272fd6f7717bb79dabdb237a1de2e4c42` |
| `build/bin/libllama.so` | `d14ea7b1d9f05fa19d5b983f2d690e2170a21e76cb620ff2e2e63c8aca935625` |
| `build/bin/libllama-common.so` | `17743c390135dbaf548728408507e0dbd1773c26eab0a05ccc8a97e5fdc58b48` |

Every run sets `LD_LIBRARY_PATH=/tmp/llamacpp-qwen4exp-master/build/bin`. The
host carries another `libllama-common.so`, and the binaries segfault against it.

## The artifact, and the run

`/mnt/models/mudler-Qwen4-35B-A3B-APEX-GGUF/Qwen4-35B-A3B-APEX-I-Quality.gguf`,
33,790.0 MiB, sha256
`9e69a092e044afaceb7121d71c875c2750b7c48bf6d38b21aebb84cbb4c06638`.

```sh
LD_LIBRARY_PATH=/tmp/llamacpp-qwen4exp-master/build/bin \
  taskset -c 32-63 build/bin/llama-completion \
  -m /mnt/models/mudler-Qwen4-35B-A3B-APEX-GGUF/Qwen4-35B-A3B-APEX-I-Quality.gguf \
  -p "The capital of France is" -n 16 --temp 0 --top-k 1 --seed 0 \
  -t 32 -ngl 0 -c 512 --no-conversation --no-warmup
```

It loads (no pre-tokenizer error, no missing-tensor error) and answers with
coherent greedy text:

```
The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome.
```

`--no-conversation` is on `llama-completion` only in this revision; `llama-cli`
rejects it and applies a chat template, so the raw-completion tool is the one a
token gate must drive.

**The file's MTP tail is ignored, by both engines, and that is not a silent
layer loss.** `llama.cpp` prints `model has unused tensor blk.40.* -- ignoring`
for every tensor of the last block, `nextn.*` included: the file has 41 blocks
and the MTP head is block 40. vllm.cpp makes the same choice explicitly,
`num_hidden_layers = block_count - nextn_predict_layers`
(`src/vllm/model_executor/models/qwen4_exp_gguf_weights.cpp:114-124`). Both
sides run the same 40-layer text model.

## What this establishes, and what it does not

It establishes that the new pin BUILDS and RUNS a complete local Qwen4 artifact
on CPU, which is what `AGENTS.md` "Measure gateability" requires before the
record may say `gateable = yes`. It does not establish a number, a floor, or a
ratio: one prompt, one repetition, 16 tokens, 32 threads, no clock window, no
contention control. The 32-token cross-engine comparison is a separate file and
is a correctness gate, not a benchmark.
