# `mistral5-vllm-fork` — Mistral's own vLLM fork for Mistral Large 5 / NemoChonk

The model author's vLLM fork,
[mistral/Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview).
It is where vLLM implements this architecture today: upstream
[vLLM](https://github.com/vllm-project/vllm) at the active parity pin registers no
`MistralLarge5` arm, so where the fork serves, the answer it produces is vLLM's
answer for Mistral 5.

Two revisions must never be confused.

- The FORK head studied here is `16916ca8d880553d3fa46e40715654c1b6d2f2c3`. The
  fork is one squashed commit of its own, so the head is the whole of it.
- The WHEEL pin `5443de9e975463966b139b7d0432f074b3f0cfc2` is the UPSTREAM vLLM
  base commit the fork was built from. It does not exist in the fork's history,
  so `git log` in the fork will never find it. Quote the two separately or a
  reader will chase a missing object.

```oracle-pin
id = mistral5-vllm-fork
role = secondary
upstream = https://github.com/mistral/Mistral5-NemoChonk-Preview
scope = the Mistral Large 5 / NemoChonk (MistralLarge5ForCausalLM, MistralLarge5ForConditionalGeneration) architecture only: the params.json config remap, the hybrid M/*/-/E layer-pattern parser, the DSA indexer + FP8 KV cache, the GDP (Gated DeltaProduct) mixer with Householder factors, the 512-expert MXFP4 latent MoE with shared experts, the 3-stream wide residual, the MTP block and the Pixtral-style vision tower
pin = 16916ca8d880553d3fa46e40715654c1b6d2f2c3
pin_label = Mistral5-NemoChonk-Preview head 16916ca8
pinned_on = 2026-12-17
gateable = no
evidence = ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN
```

## Gateability

`gateable = no` on this hardware (host `thalia`, aarch64, CPU-only). What is
runnable anywhere is the Python-only half: the params.json/config remap
(`vllm/transformers_utils/configs/mistral.py::_remap_mistral_large5_args`), the
layer-pattern parser
(`vllm/models/mistral/common/layer_pattern.py::parse_hybrid_layer_pattern`,
`::blocks_of_sublayers`, `::get_ml5_layer_specs`), the weight-name mapping
(`vllm/models/mistral/mistral_large5/nvidia/model.py::map_ml5_weight_name`) and
the Tekken tokenizer. The forward is not: the tree carries only an `nvidia/`
implementation with Triton and CUDA kernels, and its README states Blackwell
and Hopper. A source read is not a run, so the flag stays `no` until a GPU lease
builds it and generates a token. The local issue
`ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN` owes that measurement.

## Notes for the port

- The pattern is a 72-character sublayer string on this checkpoint. `M` (GDP)
  and `*` (DSA) are mixers and open a block; `-` (dense) and `E` (MoE) attach to
  the preceding mixer. Counts: 32 `M`, 8 `*`, 28 `E`, 4 `-`, 40 blocks.
- `_remap_mistral_large5_args` sets `num_hidden_layers = len(layer_types)` (40),
  while `params.json` says `n_layers: 72`. Both are true: one counts blocks, the
  other counts sublayers.
- It refuses `nope != "nope"`, `gdp.n_v_heads != gdp.n_qk_heads`,
  `gdp.output_gate != "mamba2"`, a non-softplus decay, a non-`megatron` naming
  convention, a non-`squared_relu` FFN and a MoE whose
  `shortcut_moe_pos1`/`expert_latent_rms_norm` are not true.
- The checkpoint directory has no `config.json`; the fork reads Mistral's
  `params.json` (and `tekken.json`), which is why our loader needs a named
  params.json path rather than the generic HF config parse.
