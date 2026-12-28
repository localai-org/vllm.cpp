# W8 MTP census verification — 2026-12-28 (spec-author lane, CPU-only)

The W8 spec's first work item, run before any code, mirroring the W7 census
method. Question: what does the NemoChonk MTP draft head actually contain, and
does the fork's implementation (`mtp.py` @ `16916ca8`) reconcile with it?

Method: read-only safetensors header scan (`scan_mtp_headers.py`). No tensor
VALUES were read. Checkpoint: the W0/W5/W7-pinned artifact
`/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview`
(rev `9cd610c3f4de49ebdaed5ca745acee74757713d6`), 60,861 tensors over 4
shards; this scan reads only the `^mtp` names.

Result (full listing in `scan_mtp_headers.out`):

- 2,081 MTP tensors, reconciling EXACTLY with the W7 census ledger's refusal
  buckets: `kMtpExpert` 2,048 (512 experts x 4: `w1.weight` U8 [4096, 384] +
  `w1.weight_scale` U8 [4096, 24], `w2.weight` U8 [768, 2048] +
  `w2.weight_scale` U8 [768, 128] — the same packed-FP8 latent-expert shapes a
  trunk MoE block carries) + `kMtpOther` 33.
- The 33 `kMtpOther`:
  - `mtp_linear.weight` BF16 [3072, 6144] + `mtp_linear.qscale_weight` F32
    [3072, 192] — the Eagle input projection `[H, 2H]` (concat(norm_e(embed),
    norm_h(hidden)) -> H), at TOP level, not under `mtp_layers.0`.
  - `mtp_norm_e.weight` [3072] + `mtp_norm_h.weight` [3072] — the megatron
    input pair (params.json `mtp.norm_strategy == "megatron"`).
  - `mtp_norm.weight` [3072] — the draft's final norm.
  - `mtp_layers.0.attention.{wq,wk,wv,wo}` + their 4 F32 qscale sidecars — the
    MQA consumer, byte-identical in shape to a trunk DSA sublayer's
    (`wq` [4096, 3072], `wk`/`wv` [256, 3072], `wo` [3072, 4096]).
  - `mtp_layers.0.attention.indexer.*` — the draft's OWN DSA indexer, 8
    tensors, byte-identical to a trunk DSA sublayer's (the W7 census's
    "off-census residue", here listed in full).
  - `attention_norm.weight` + `ffn_norm.weight` [3072] — the two residual
    norms. NO `attention_connection`/`ffn_connection` tensors and NO GDP mixer
    tensors exist under `mtp_layers.0`: the draft layer is a plain
    fused-add-residual SparseMQA + latent-MoE block, without the wide
    residual or the mixer.
  - The MoE FFN inventory: `gate.weight` BF16 [512, 3072] + `router_biases`
    F32 [512]; `routed_expert_up_proj` [3072, 768] / `routed_expert_norm`
    [768] / `routed_expert_down_proj` [768, 3072]; `shared_experts.{w1,w2}` +
    qscale (4); `shortcut_moe_pre_norm.weight` [3072] (params.json
    `mtp.shortcut_moe == true`).
- NO `mtp_layers.0.embed_tokens` / `mtp_layers.0.lm_head` and no top-level
  `mtp.*` embedding/output tensors: the draft shares the target's
  embed_tokens and lm_head, exactly as the fork documents
  (`mtp.py:434-437`, `load_weights` returns them as shared).
- params.json `mtp` group (byte-identical to
  `tests/fixtures/nemochonk/params.json`): `n_layers` 1, `depth` 3,
  `norm_strategy` "megatron", `is_moe` true, `shortcut_moe` true,
  `ragged_attention` null, `target_activation_layers` "-1", `dspark` null,
  `dsa` {topk 2048, n_heads 4, head_dim 128, rope_head_dim 0, match_nope
  true, ssmax_scaling false, norm_eps 1e-06, sharing null, fp8_indexer true,
  fp8_kv_cache false}.

Reconciliation against the fork @ `16916ca8` (`mtp.py`,
`transformers_utils/configs/mistral.py:849-963`): every field the fork reads
is present with the value it expects — `n_layers` 1 (one decoder layer,
`mtp_layers.0`), megatron -> `mtp_norm_e`/`mtp_norm_h` present, `is_moe` ->
the MistralLatentMoE inventory, `shortcut_moe` -> the shortcut pre-norm, the
`dsa` block -> the indexer tensors with `fp8_indexer` qscale sidecars,
`n_predict` 1 -> a single shared module. No checkpoint tensor lacks a reader,
and no fork-read tensor is absent. The STOP CONDITIONS in the W8 spec
(a materially different fork implementation, or no MTP block) do NOT fire.

Conclusion for the spec: the draft head is a W7 DSA sublayer shape (indexer +
sparse MQA) joined to a W5 latent-MoE FFN inventory, minus the GDP mixer and
the wide residual, plus the Eagle projection/norm front matter, sharing the
target's embed/lm_head. The only genuinely new numerics surface is the Eagle
input projection and the draft-step/verify loop itself.

Lane environment notes (2026-12-28, this host):

- Preflight `--staged` needs `PATH=/usr/share/pwsh-7.6:$PATH` on this box:
  `/usr/bin/pwsh` is the Gentoo dotnet-exec wrapper, and its child-process
  resolution breaks `check-windows-portability.py`'s injected fake-tool
  contract (`dotnet--NoProfile does not exist`); the native aarch64 pwsh ELF
  in `/usr/share/pwsh-7.6` passes. The prior sessions' recorded recipe
  (`.agents/evidence/eng-chunked-prefill-20261128/PROCESS.md:227`) is the
  same prefix.
- The operator role claim is PER WORKTREE: claiming in the shared checkout
  leaves the worktree session `UNDECLARED` and the preflight role gate red.
  Claim from inside the worktree before `--staged`.
- Full staged preflight wall clock on this box: ~1,300-1,600 s
  (`taskset -c 32-63`), consistent with the PROCESS.md record above.
