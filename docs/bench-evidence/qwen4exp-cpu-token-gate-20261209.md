# Qwen4-EXP CPU token gate against llama.cpp `8e821c7`: NOT token-exact, and every divergence is a near-tie, 9 December 2026

Correctness gate for `MODEL-MM-QWEN4-EXP`
([spec](../../.agents/specs/qwen4-exp-flash-next.md)). It compares the vllm.cpp
greedy decode of the APEX Qwen4 GGUF with the `llama-cpp-qwen4exp` secondary
oracle at its new pin
`8e821c7292c94a291e9b8e8ae4b4bf0debcb0e5b`
([record](../../.agents/oracles/llama-cpp-qwen4exp.md),
[gateability evidence](oracle-llamacpp-qwen4exp-8e821c7-20261209.md)).

**No timing is claimed.** Both sides are 32-thread CPU runs on the same artifact
and nothing here is a throughput or latency number, so no idle gate and no clock
window were taken. The governor on `taskset -c 32-63` is `performance`.

Date: 2026-12-09 (developer session date; the host clock read
`2026-12-10T05:0xZ` during the runs).

## The two arms

| | vllm.cpp | llama.cpp |
|---|---|---|
| revision | `row/MODEL-MM-QWEN4-EXP-token-gate` at `2c0e339ea`, `origin/main` | `8e821c7292c94a291e9b8e8ae4b4bf0debcb0e5b` |
| binary | `/tmp/qwen4-gate/build/libvllm.so.0.0.3` (Release) + the ABI client in the appendix | `/tmp/llamacpp-qwen4exp-master/build/bin/llama-server` (Release, `GGML_NATIVE=ON`, sha256 `907b6852fcc348dc1b8fb06990f095a272fd6f7717bb79dabdb237a1de2e4c42`) |
| artifact | `Qwen4-35B-A3B-APEX-I-Quality.gguf`, sha256 `9e69a092…4c06638` | the same file |
| entry point | `vllm_engine_load` + `vllm_complete_tokens` (public ABI, `include/vllm.h`) | `POST /completion`, the native endpoint, which applies NO chat template |
| prompt | the recorded token ids, fed PRE-TOKENIZED | the prompt text, tokenized by its own tokenizer |
| sampling | temperature 0, top-k 1, top-p 1.0, min-p 0.0, repetition penalty 1.0, 32 tokens | the same, seed 0, `cache_prompt=false` |
| host | `thalia`, aarch64 Ampere-1a, 128 CPUs, both arms `taskset -c 32-63` | the same |

The prompt ids are the ones the production tokenizer produces on APEX
(`examples/tokenize`). The oracle is fed text rather than ids because the native
endpoint takes text; that is equivalent only because the tokenizer gate below is
EXACT, and the oracle's `tokens_evaluated` (5, 12, 15) equals each prompt's id
count.

## Tokenizer gate: PASS, exact on all three

`llama-tokenize` at the new pin, `-f` with the exact bytes and `--no-escape` for
p2 and p3, against the recorded vllm.cpp ids:

| Prompt | vllm.cpp | llama.cpp `8e821c7` | Verdict |
|---|---|---|---|
| p1 `The capital of France is` | `760 6511 314 9338 369` | `760 6511 314 9338 369` | MATCH |
| p2 `  Ünïcode 日本語\t\ttabs\r\nnewline  ` | `220 158347 36328 1787 220 247359 197 3139 3325 317 86133 256` | the same 12 ids | MATCH |
| p3 `def f(x):\n    return x ** 2 + 1\n` | `727 281 2007 1590 198 262 460 830 2972 220 17 478 220 16 198` | the same 15 ids | MATCH |

This is the qwen4 pre-tokenizer arm at `src/llama-vocab.cpp:2586` with
`ignore_merges = true`; the old pin threw
`unknown pre-tokenizer type: 'qwen4'` on the same file.

## Generation gate: FAIL, not token-exact

Greedy, 32 tokens, no chat template, same prompt. Each row's ids are the full
32-token sequences; `div@i` is the first index (0-based) whose id differs.

| Prompt | First divergence | Oracle token | vllm.cpp token | Oracle logprob | vllm.cpp token's logprob (rank) | Gap |
|---|---|---|---|---|---|---|
| p1 | `div@5` | `9564` `' Germany'` | `9338` `' France'` | -1.6929 | -2.2293 (4) | **0.5364 nats** (1.71x) |
| p2 | `div@11` | `87` `'x'` | `84` `'u'` | -1.3426 | -1.4948 (2) | **0.1523 nats** (1.16x) |
| p3 | `div@13` | `17` `'2'` | `16` `'1'` | -0.9505 | -1.1217 (2) | **0.1713 nats** (1.19x) |

The gap is `logprob(oracle argmax) - logprob(the token vllm.cpp chose)`, read
from the oracle's `top_logprobs` at that position. Every one is a near-tie: the
vllm.cpp token is the oracle's rank 2 or rank 4, within 0.54 nats of its argmax.

The decoded continuations, to show the divergence is text-level and not an id
bookkeeping artifact:

- p1 oracle: ` Paris. The capital of Germany is Berlin. …`
  vllm.cpp: ` Paris. The capital of France is not London. …`
- p2 oracle: ` \\n   \\r   \\r\\n   \\x0b …`
  vllm.cpp: ` \n   \r   \r\n   \u2028 …`
- p3 oracle: `def g(x):\n    return x ** 3 - 2 * x + 1\n…`
  vllm.cpp: `def g(x):\n    return x ** 3 - 1\ndef h(x):\n…`

**Verdict: NOT token-exact.** Three of three prompts diverge inside 32 tokens,
and the three first divergences are near-ties rather than hard disagreements.

## What this does and does not identify

It does not identify a cause. It narrows the shape: a hard structural error in
the forward would usually put vllm.cpp on a token the oracle gives near-zero
probability, and none of the three does. That is consistent with the ~0.3%
prefill hidden-state residual tracked by
[#2547](https://github.com/mudler/vllm.cpp/issues/2547), but this run did not
measure the hidden state and does not attribute the flips to it.

One limitation is load-bearing: **vllm.cpp exposes no logprobs through this ABI**,
so only the oracle's distribution is visible. We can say the oracle's margin at
each divergence is small; we cannot say what vllm.cpp's own margin was.

## Reproducing

The oracle ids come from `llama-server` at the pin with:

```json
{"prompt": "<text>", "n_predict": 32, "temperature": 0, "top_k": 1,
 "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "presence_penalty": 0.0,
 "frequency_penalty": 0.0, "seed": 0, "return_tokens": true,
 "cache_prompt": false, "n_probs": 8}
```

posted to `http://127.0.0.1:<port>/completion` with
`LD_LIBRARY_PATH=/tmp/llamacpp-qwen4exp-master/build/bin` and
`taskset -c 32-63`. The ids are the response's `tokens`, the gaps its
`completion_probabilities[i].top_logprobs`.

The vllm.cpp ids come from the appendix client, built with

```sh
gcc -O2 -I/tmp/qwen4-gate/include qwen4_ids.c -L/tmp/qwen4-gate/build -lvllm \
  -Wl,-rpath,/tmp/qwen4-gate/build -o qwen4_ids
LD_LIBRARY_PATH=/tmp/qwen4-gate/build taskset -c 32-63 ./qwen4_ids <APEX.gguf>
```

Both sides were run more than once: the oracle prefix is identical across three
server runs (8, 16 and 32 tokens), and the vllm.cpp sequences are identical
across two runs.

## Appendix: the ABI client

It uses only `include/vllm.h`; it is not part of the tree.

```c
#include "vllm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int run(vllm_engine* e, const char* name, const int32_t* ids, int n) {
  vllm_sampling_params sp = vllm_sampling_params_default();
  sp.temperature = 0.0f; sp.top_k = 1; sp.top_p = 1.0f; sp.min_p = 0.0f;
  sp.max_tokens = 32; sp.repetition_penalty = 1.0f;
  int32_t out_ids[64]; int32_t n_out = 0;
  vllm_completion c; memset(&c, 0, sizeof c);
  vllm_status st = vllm_complete_tokens(e, ids, n, &sp, out_ids, 64, &n_out, &c);
  if (st != VLLM_OK) { printf("%s ERROR %d %s\n", name, (int)st, vllm_last_error()); return 1; }
  printf("%s ids=", name);
  for (int i = 0; i < n_out; ++i) printf("%s%d", i ? ", " : "[", out_ids[i]);
  printf("]\n%s text=\"%s\"\n", name, c.text ? c.text : "");
  vllm_completion_free(&c);
  return 0;
}

int main(int argc, char** argv) {
  vllm_model_params mp = vllm_model_params_default();
  mp.model_path = argv[1]; mp.device = 1; /* cpu */
  vllm_engine* e = NULL;
  if (vllm_engine_load(&mp, &e) != VLLM_OK) {
    fprintf(stderr, "load failed %s\n", vllm_last_error()); return 1;
  }
  int rc = 0;
  { int32_t a[] = {760, 6511, 314, 9338, 369}; rc |= run(e, "p1", a, 5); }
  { int32_t a[] = {220, 158347, 36328, 1787, 220, 247359, 197, 3139, 3325, 317, 86133, 256}; rc |= run(e, "p2", a, 12); }
  { int32_t a[] = {727, 281, 2007, 1590, 198, 262, 460, 830, 2972, 220, 17, 478, 220, 16, 198}; rc |= run(e, "p3", a, 15); }
  vllm_engine_free(e);
  return rc;
}
```

It prints the engine's own warnings besides: the KV pool fell back to 256
blocks, `max_model_len` was reduced from 1048576 to 2720, and `max_num_seqs`
was clamped to 1 for this architecture. None of them changes the sampled ids,
which is why the gate is still a gate.
