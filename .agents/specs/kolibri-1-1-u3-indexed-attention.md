# SPEC — `MODEL-TEXT-kolibri-1-1-kolibri1-1-for-causal-lm` U3: NVFP4 round, lightning indexer and the top-2048 sparse attention

- Owning row: `MODEL-TEXT-kolibri-1-1-kolibri1-1-for-causal-lm`. Issue: ISSUE-LOCAL-01M89VXP4MQ8C9PWDZ36N3YC38.
- Worktree `/tmp/kolibri11-u3`, branch `row/MODEL-TEXT-kolibri-1-1-u3-indexed-attention`, base `c85b908ac`.
- Kind: model port, CPU arm, wave W3 of `docs/bench-evidence/kolibri11-assessment-20261123/ASSESSMENT.md:212-224`. One PR carries spec and implementation (repository default).

## Trigger / problem

U1 and U2 landed (`f3cd90f8e`, `c5af7acbd`, `28007b445`): the 1.1 file loads, the dense prefix and the shared-KV groups are plumbed. The 1.1 forward is still refused by name: `RefuseKolibri11SparseForward` (`src/vllm/model_executor/models/kolibri1_registry.cpp:417-424`, called at `:432`). No `round_nvfp4`, `lightning_indexer` or `top_k_mask` op exists. `vt::PagedAttentionArgs` (`include/vt/ops.h:2014-2050`) carries no mask field. The 1.1 fields `indexer_top_k`, pool size, sink and local token counts and `kv_cache_qat` are not parsed (`kolibri1_registry.cpp:99-140`).

## Upstream anchors (oracle)

- **Primary reference, vLLM:** implements nothing for `kolibri1_1` at the pin (`ASSESSMENT.md:176-180`). No behavior of this unit comes from vLLM.
- **Secondary oracle, llama.cpp PR #32891 head `5f4d22289`** (unmerged; scratch implementation): `src/models/kolibri1.cpp`, read with `git -C /home/lu_zero/Sources/llama.cpp show 5f4d22289:src/models/kolibri1.cpp`. The graph is `build_attn_sparse` (`:252-345`), the mask builder is in `set_input` (`:142-243`), the pool is at `:360-382`, and the NVFP4 round is `ggml_compute_forward_round_nvfp4` in `ggml/src/ggml-cpu/ops.cpp`. The converter is `conversion/kolibri1.py`. Built at `/tmp/llamacpp-kolibri11-32891-build`.
- **Golden source:** the GGUF `Kolibri-1.1-Q4_K_M.gguf`, 45,508,762,048 B, sha256 `ee511452dceb9171e9b2b7c2e585327dbf097b5852fdd2ffbdc4ee1223d1ab10`, arch string `kolibri1` with `indexer_top_k > 0`. Captures are committed as `tests/parity/goldens/kolibri11_gguf_q4km/llamacpp-pr32891-5f4d22289.json` (24 runs: six prompts in four modes, 128 greedy tokens), with the oracle report under `docs/bench-evidence/kolibri11-u3-oracle-20261125/`.

## Hazards

- The oracle PR is unmerged. Its revision is pinned by commit, and every golden is recorded as produced by a scratch implementation. If the PR is rebased, its tokens may change; the golden file is then re-captured and this spec records the relation.
- One raw prompt loops (`The capital of France is`, a Question and Answer pattern). It is kept in the golden set and compared as the oracle produced it.
- The model's chat template carries reasoning preservation. Chat-mode goldens were captured with that template as the GGUF carries it.

## Scope

IN:

- The NVFP4 round op on CPU: groups of 16, `scale = e4m3_rne(max(amax/6, 2^-9))`, value `e2m1_rne(x/scale)·scale` saturated at 6, f32 in and out. Reuse the E2M1 lookup and the E4M3 round at `src/vt/cpu/cpu_ops.cpp:952-954, 971, 1248-1264`.
- The lightning-indexer score for the routing heads (12 query heads from the first KV head at head_dim 128) and top-k selection over `min(2048, n_kv)`, composed from `kDsaIndexerLogits` and `kDsaTopkSelect` (`include/vt/ops.h:146-147, 669-680`).
- The candidate mask builder: 8 sink cells and 128 recent cells always kept, so a mask width of 2184.
- The block pool for long contexts: 1024 blocks of 16, active when `n_kv > 16384`, on indexer layers 4, 14, 19 and 29.
- A kept-token mask carried into `vt::PagedAttention` through `vt::PagedAttentionArgs`, honored by the CPU kernel (`src/vt/cpu/cpu_paged_attn.cpp:195`).
- Parsing and validation of the 1.1 fields, refusing by name any value other than top-k 2048, block size 16, 1024 blocks, 8 sink, 128 recent and `kv_cache_qat` true, as the PR's converter does.
- Removal of `RefuseKolibri11SparseForward` for the GGUF path, with `test_kolibri1.cpp` and `test_kolibri1_gguf.cpp` expectations updated.
- `docs/USAGE.md` and `docs/FEATURES.md`.

OUT: the Tenstorrent arm; batched sequences (refused by name); the 1.1 safetensors loader (stays refused by name, `kolibri1_registry.cpp:394-399`); the U5 and U6 units (paged NVFP4 KV, batching, `include/vllm.h` surface); upstream GPU tests, which do not exist for this arch.

## Design decisions

- **Rounding order mirrors the oracle.** Keys are rounded before caching, and the block key is `round(mean(round(keys)))`. Training averaged before rounding; the oracle does not. This unit follows the executable oracle and records the deviation.
- **The KV cache stores the rounded values, not packed NVFP4.** Every rounded value is an E2M1 level times an E4M3 scale, a product of at most four mantissa bits, so it is exact in bf16 in the existing cache with the scale folded in. No new cache dtype is introduced.
- **The mask is a shared-seam extension.** `vt::PagedAttentionArgs` gains an optional per-sequence kept-token mask. `dense_attn::AttnBlock` cannot express it, so the attention call site passes it explicitly.
- **One sequence.** Sink and recent cells map to positions for `max_num_seqs = 1`; a batched request is refused by name.
- **f32 arithmetic mirrors ggml's per-op SIMD accumulation structure, transcribed from the pinned source; a plain sequential or double-accumulate sum is a different arithmetic path (2026-11-26).** The MoE router's ffn_norm was already ULP-clean, but a plain sequential f32 dot missed 94 of 384 logits at 1e-6. `ggml_vec_dot_f32` in the pinned PR (`ggml/src/ggml-cpu/vec.cpp:11`) accumulates four NEON partial lanes with FMA, reduces as `(a0+a1)+(a2+a3)`, then adds scalar leftovers; transcribing that order made the full biased-logit vector ULP-clean. The same rule holds for every remaining f32 op in this unit and applies to the Inkling lane's f32 paths: each vec implementation has its own partial-lane structure — four-lane FMA here, block-partial int8 sums in the quantized dots — and parity requires transcribing it from the pinned source, not approximating it with a sequential sum.
- **The oracle's quantized dots are an EXISTING shared seam, not a new unit (2026-11-26).** `vt::MatmulBT` dispatches block-quant weights to `MatmulBTQuant`, whose CPU kernels (`src/vt/cpu/cpu_quant_dot*.cpp`, `cpu_quant_act.cpp`) implement ggml-parity Q4_K/Q6_K × Q8_K vec_dot with block-partial int8 sums — the same mechanism the Inkling W1 wave uses. A diagnostic kept `blk.4.attn_k.weight` in its stored Q4_K type and fed the oracle's own f32 activation through `vt::MatmulBT`; the result matched the oracle's raw K at ULP level (`max=1.49e-8`, `mean=2.5e-9`), versus `9.4e-4 / 2.2e-4` for a sequential f32 dot. The kolibri1 forward reaches this seam via keep-quant weight loading (`RouteGgufTensor` / `OwnGgufQuantBlocks`) plus f32 activations; no new vt kernel is required and no kernels are merged between lanes.
- **The exact-gate denominator is the CHUNKED oracle capture (coordinator ruling 2026-12-02).** The golden (`llamacpp-pr32891-5f4d22289.json`, 14147 at j=2 of the raw prompt) was captured by llama-server with chunked prefill (the server checkpoint 1/4 split at llama-server defaults; U3SPLIT-instrumented tap build, PROCESS.md 2026-12-02). The established rule that exact-parity comparisons pin the oracle's serving batch shape selects the chunked capture: the ladder config is `VT_PROBE_UBATCH=512` (plan (1,4)) on the engine side. The engine reproduces the UNCHUNKED oracle tokens exactly (0/24 vs the chunked golden at UB=0, after the flash S-recurrence fix), which proves unchunked fidelity as a separate verified property and does not satisfy the chunked denominator. Unchunked fidelity is kept as UB=0 test evidence; no near-tie ratification was involved or requested.
- **The gate feeds token ids** and compares exactly, as the Inkling and olala gates do.

## Tests (TDD)

1. **Red, reach:** `tests/parity/test_kolibri11_paged_engine.cpp` loads the pinned GGUF through `LoadedEngine::FromModelDir` and generates from the first golden prompt. It fails today with the sparse-forward refusal. Capture under `docs/bench-evidence/kolibri11-u3-oracle-20261125/red.txt`.
2. **Red, unit:** `tests/vllm/models/test_kolibri11_indexer.cpp`: the NVFP4 round against hand values including ties-to-even and saturation; the indexer score against a small f32 reference; top-k with a tie; the mask builder's candidate, sink and recent sets; the block pool on a synthetic sequence longer than 16384.
3. **Green:** the ops, the config validation, the mask seam, and the forward, in that order.
4. **Exact gate:** every run in the golden file matches token for token in all four modes, with EOS-honouring runs compared as a prefix up to their stop.
5. **Reach mutation** (reviewer): with the mask call site or the registry row deleted in a scratch copy, the gate turns red.
6. Tests skip with exit 77 when the model is absent.

## Gates / evidence

- Build: `cmake -S . -B /tmp/build-kolibri11-u3 -G Ninja -DCMAKE_BUILD_TYPE=Release -DVLLM_CPP_CUDA=OFF -DVLLM_CPP_TENSTORRENT=OFF`.
- Focused: `test_kolibri11_indexer`, `test_kolibri11_paged_engine`, `test_kolibri1`, `test_kolibri1_gguf`. Log to `docs/bench-evidence/kolibri11-u3-oracle-20261125/focused.log`.
- Memory: record peak RSS per run; the GGUF is 45.5 GB.
- Full gate: `scripts/agent-preflight.sh --staged`; `python3 scripts/check-agent-record.py --report`.
- Reference rate for later benchmark rows: about 17.9 t/s at 32 threads on this host, short context (oracle report).

## Risks / decisions

- **Top-k tie rule is not verified.** The oracle's `ggml_top_k` returns indices in no particular order and its CPU tie rule was not located. vllm.cpp uses `kDsaTopkSelect` (ties to the lower index, ascending emission). If the gate diverges at a position where the 2048th and 2049th scores tie, that is the first suspect.
- **The pool path is not exercised by the goldens.** The golden prompts are far shorter than 16384 tokens, so the block pool is covered only by the synthetic unit test until a long-context capture exists.
- **Host memory: measured 149.4 GB bf16 master copy, not a dequantize-on-use path (2026-11-25).** The dispatch assumed the existing GGUF weight path kept stored types and dequantized on use. It does not: `LoadKolibri1FromGguf` (`src/vllm/model_executor/models/kolibri1_gguf_weights.cpp:320-425`) eagerly dequantizes the whole stacked expert tower to bf16 (`DequantGgufRowToBf16`, :403-415) and allocates a separate bf16 owned copy per expert (`OwnExpert`/`OwnBf16RowSlice`, :53-132). From the pinned Q4_K_M walk (`docs/bench-evidence/kolibri11-u1-20261123/walk-q4_k_m.txt`): `ffn_gate_exps`/`ffn_up_exps` [2560,512,384] and `ffn_down_exps` [512,2560,384] = 3,932,160 elements/expert; 384 experts x 48 expert-bearing layers (layers 0-1 are the 1.1 dense prefix) x 3,932,160 x 2 B = **144,955,146,240 B (144.96 GB)** for experts, plus ~0.39 GB shared experts, ~3.41 GB attention and ~0.66 GB embeddings = **~149.4 GB (139 GiB)** resident, 2.49x the 60 GB lane ceiling and above the 104 GB available on this host (two other lanes active). Peak during load is higher because the whole-tower `gate_dq`/`up_dq`/`down_dq` vectors coexist with the per-expert copies. The coordinator ruled that rewriting this path is a separate unit, not U3. On 2026-11-25 the coordinator granted `U3 GATE WINDOW OPEN`: for model-loaded test and gate runs only the 60 GB ceiling is waived to **170 GB peak RSS**, with this recorded reason (the developer enabled a 256 GB NVMe swap file, host availability ~197 GB, and the eager bf16 master is the existing path, not U3's change). Every model-loading command is serialized with the other lane through `flock -w 7200 /tmp/bigmodel.lock`.
- **Record repair:** `kolibri-1-1-u2-w2-dense-prefix-and-shared-kv.md:131-134` still reads "no implementation yet" although U2 landed. This change moves its `## Now` to landed, as a record edit riding the change that touches the same row.

## Stop conditions

Stop with `NEEDS_DECISION` if the gate diverges at an index whose cause is the rounding-order deviation or the tie rule, or if the mask needs a change outside `vt::PagedAttentionArgs` and the CPU kernel. Stop with `NEEDS_CONTEXT` if an anchor has drifted. Do not stop at a correctable test failure. Do not touch the Tenstorrent backend, other worktrees, or the vLLM pin. Do not push anywhere but `mine`; no merge.

## Owed

- The Tenstorrent arm of U3.
- Batched sequences with sink and recent mapping per request.
- The 1.1 safetensors loader; U5 and U6.
- A long-context golden that exercises the block pool.
- The training rounding order (mean before rounding), as a recorded deviation.
- Speed measurement at the end: keep-quant matmuls with f32 activations may be faster or slower than the bf16 master path; measure TPOT and record it.
- Batched block-quant matmul in `vt::MatmulBTBatch`: it refuses block-quant weights, so the U3 keep-quant path requires `VT_KOLIBRI1_BATCH_GEMV=0`. U3 runs `max_num_seqs=1` and is not blocked, but any future batched user of the same seam is.
- [ISSUE-LOCAL-01M8A4WPJ7KV6F2PX7QCNR5TNN](../issues/_owed/ISSUE-LOCAL-01M8A4WPJ7KV6F2PX7QCNR5TNN.md): dequantize on demand for the kolibri1 GGUF weight path (rowless; this spec is its single reference). Its reason is now BOTH parity (the oracle's quantized-dot arithmetic) and memory: stored-type loading also removes the ~149 GB bf16 master copy measured earlier, so the parity fix and the memory fix are the same change.
- [ISSUE-LOCAL-01M8MF8KGV1MD6VJDM5YMVS6XA](../issues/_owed/ISSUE-LOCAL-01M8MF8KGV1MD6VJDM5YMVS6XA.md): shared-KV consumers (kv_source_map != l) read their own never-written KV buffer — exactly-zero attn_out at L9/14/34/39/44/49 (rowless; this spec is its single reference; fixed in-flow 2026-11-29, see the issue).

## Now

ACTIVE — spec written before implementation on `/tmp/kolibri11-u3`.

## Git integration

One PR carrying spec + implementation; push `row/MODEL-TEXT-kolibri-1-1-u3-indexed-attention` to `mine`; open the PR against `localai-org/vllm.cpp:main`; the developer merges.
