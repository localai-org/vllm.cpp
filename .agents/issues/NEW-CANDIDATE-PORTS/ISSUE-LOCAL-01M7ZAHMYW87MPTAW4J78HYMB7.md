ID: ISSUE-LOCAL-01M7ZAHMYW87MPTAW4J78HYMB7
Title: NEW-CANDIDATE-PORTS W2 (olala): pin the two secondary oracles (author transformers code + OVHai-LLM/llama.cpp fork) and write the architecture map; then the forward port waves
Row: NEW-CANDIDATE-PORTS
State: OPEN
Kind: task
GitHub: 3582
Mirror: SYNCED
Availability: FULL
Created: 2026-11-21
Updated: 2026-11-29
Closed: -

## Problem

W1 landed (GGUF census-validated loader arm; forward refuses by name). W2 needs the oracle decision recorded: vLLM registers no olala arm at any pin, so per AGENTS.md the port runs against secondary oracles: (1) the model author's own HF transformers custom code OVHaiLLM/Olala-v1.0-mini-7A1B @ f781f12498adc9bdd71b7dd59d1311434369c684 (modeling_olala.py 2350 lines + configuration_olala.py; Apache-2.0; 6.77B params, bf16 model.safetensors 13.6 GB) — the behavior reference; (2) the author's llama.cpp fork OVHai-LLM/llama.cpp branch olala-master @ bd20ca9b471fdcb3f03b75f82d3cf575414bc573 (src/models/olala.cpp; CPU/Metal/CUDA kernels MAMBA3_MIMO + GEODESIC) — the GGUF quant-matched floor for the q5_k_m/q6_k/q8_0-safe2 arms (the published GGUFs REQUIRE this fork; upstream llama.cpp refuses olala). Both get .agents/oracles records with gateable=no and the owing measurement issue. W2 spec maps the architecture from modeling_olala.py: OlalaMonoBlock per layer = mixer (M: OlalaMamba3MimoFast mamba3-mimo with ssm_* tensors; V: OlalaDifferentialTensorProductAttentionV2 with attn_* tensors, sliding window 32768, softcap 150) + OlalaGeodesicNorm (geo_* scalars) + OlalaMoE (sigmoid gate ffn_gate_inp+exp_probs_b, top-6 of 256, latent experts ffn_latent_* + ffn_*_exps, shared ffn_*_shexp); globals token_embd/output [151936,1536]. Forward port waves follow the qwen3.5 shape; gates = unit parity vs the transformers reference per op, then a greedy token gate vs the llama.cpp fork on the same GGUF.

## Resolution

- 2026-11-21 (b940a11bf, PR #3583): both oracles pinned, both records written,
  the architecture map landed. `olala-transformers`
  (OVHaiLLM/Olala-v1.0-mini-7A1B @ f781f12498adc9bdd71b7dd59d1311434369c684) at
  .agents/oracles/olala-transformers.md; `llama-cpp-olala`
  (OVHai-LLM/llama.cpp, olala-master @ bd20ca9b471fdcb3f03b75f82d3cf575414bc573)
  at .agents/oracles/llama-cpp-olala.md; both `gateable = no`, measurement owed
  here. Map: .agents/specs/new-candidate-ports-olala-w2.md (MonoBlock =
  mixer + mixer_proj + geodesic mixer + MoE + geodesic mlp; V at
  4,9,14,19,24,29,34 agreeing across author config, GGUF KV and the W1 walk;
  W2a/W2b/W2c wave breakdown with stop conditions; token-gate design = greedy
  vs llama-cpp-olala on the same GGUF).
- 2026-11-29 (pin re-verification, this unit): both SHAs re-checked against the
  live upstreams with no weights downloaded — f781f124… resolves on the HF repo
  (commit "added contributors list", 2026-11-21), bd20ca9b… resolves on branch
  `olala-master` of the fork. Pins stand; no re-pin needed.
- Forward waves landed beyond this issue's scope: W2b skeleton, W2c-1/2/3
  per-op units, W2d exact bf16 greedy token gate (2026-11-22, six ids EXACT vs
  the llama-cpp-olala golden), W2f production paged decode wiring
  (2026-11-23) — tracked in the W2 spec's `## Now` sections, not re-recorded
  here.
- STAYS OPEN: the `gateable = no` measurement is still owed for both oracles
  (transformers run on the bf16 safetensors checkpoint; the q6_k quant-matched
  token gate) and both need model weights whose download needs developer
  authorization (AGENTS.md: no downloads without authority). The bf16-exact
  token gate above does not substitute for either.
