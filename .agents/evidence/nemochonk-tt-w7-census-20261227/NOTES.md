# W7 DSA census verification — 2026-12-27 (spec-author lane, CPU-only)

The W7 spec's first work item, run before any code. Question: W6's records say
the 8 DSA blocks are "skip-accounted EMPTY" — what does a DSA block actually
contain, and what must DSA support load vs compute?

Method: read-only safetensors header scan (`scan_dsa_headers.py`). The
safetensors format stores an 8-byte little-endian u64 header length at offset 0
followed by a JSON header (tensor name -> dtype/shape/data_offsets). No tensor
VALUES were read. Checkpoint: the W0/W5-pinned artifact
`/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview`
(rev `9cd610c3f4de49ebdaed5ca745acee74757713d6`), 60,861 tensors over 4 shards.

Result (full listing in `scan_dsa_headers.out`):

- The 8 DSA sublayers sit at megatron indices 5, 12, 21, 30, 39, 48, 57, 64
  (`params.json` `hybrid_layer_pattern`, byte-identical to
  `tests/fixtures/nemochonk/params.json`).
- A DSA block is NOT empty in the checkpoint and its emptiness is a READER
  policy: `nemochonk_weights.cpp:219-222` classifies, COUNTS and skips every
  tensor under a non-`linear_attention` block, so the block's host store is
  legitimately empty (the W6 "skip-accounted EMPTY" wording).
- Per DSA sublayer the reader declines 16 attention tensors (128 total):
  - indexer, 8 per sublayer (64 trunk total, == the W0 census row
    "DSA indexer tensors 64 == 8 x 8"): `attention.indexer.k_norm.{weight,bias}`
    BF16 [128]; `q_input_norm.{weight,bias}` BF16 [3072];
    `weights_proj.weight` BF16 [4, 3072]; `wk.weight` BF16 [128, 3072];
    `wq_b.weight` BF16 [512, 3072]; `wq_b.qscale_weight` F32 [512, 96].
  - MQA consumer, 4 weights + 4 qscale sidecars per sublayer (the W0 census
    "attention qscale (DSA only) 32 == 8 x 4"; the wq/wk/wv/wo weights join the
    160 == 40 x 4 row with the GDP layers'): `wq.weight` BF16 [4096, 3072] +
    F32 [4096, 96]; `wk.weight`/`wv.weight` BF16 [256, 3072] + F32 [256, 96];
    `wo.weight` BF16 [3072, 4096] + F32 [3072, 128].
  - Each DSA sublayer also carries its full MoE FFN inventory (2,048 expert
    tensors, gate, router_biases, 4 shared-expert, 3 routed-latent, 2 shortcut,
    norms/connections) — all part of the whole-block skip.
- Off-census residue explained: 8 additional `attention.indexer.*` tensors live
  on `mtp_layers.0` (the MTP draft's own DSA indexer, incl. one
  `wq_b.qscale_weight`). They belong to the refused `kMtp` class, not the trunk
  DSA census; the per-class counts reconcile exactly once they are excluded.
- Shape reading against the fork @ `16916ca8`: `wq_b` [512, 3072] ==
  `index_n_heads` 4 x `index_head_dim` 128 (`mistral.py:911-913`);
  `weights_proj` [4, 3072] is the consolidated split of the fork's merged
  `wk_weights_proj` (`indexer.py:616-623`, head_dim + n_heads columns); the
  MQA `wq` [4096, 3072] is 16 query heads x top-level `head_dim` 256, `wk`/`wv`
  [256, 3072] is ONE shared KV head x 256 (MQA), `wo` [3072, 4096] matches
  16 x 256 (`sparse_mqa.py:737-767`).

Conclusion for the spec: DSA support must LOAD 16 attention tensors per DSA
sublayer (plus un-skip the block's MoE inventory for its FFN stage) and must
COMPUTE the indexer (score: per-head dot ReLU-clamped, per the amended spec — fork paged_mqa_logits.cpp:121-123) + top-k (2048) + sparse MQA over the
selected positions. The refusal is about compute AND data: both halves are
missing today, and both are in scope for W7.
