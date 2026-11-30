# vt-flash-order — the ggml-flash-order arm of vt::PagedAttention (KERNEL-ATTN-PAGED)

Shared-seam unit for the kolibri11-u3 attention-core fp order (issue
ISSUE-LOCAL-01M8MYQZRAX0KV2SV497RT2MRR, row KERNEL-ATTN-PAGED; worktree
row/KERNEL-ATTN-PAGED-ggml-flash-order off main ee9c3de77).

- DEFECT (from /tmp/kolibri11-u3 sparse-layer-set-20261129.txt): the oracle
  computes attention through ggml CPU flash_attn_ext (GGML_PREC_F32, F16 K/V,
  ggml-cpu/ops.cpp:8858-9076 f16_one_chunk @ 5f4d22289) while the default
  vt::PagedAttention body is a two-pass softmax — fp-noise-scale divergence
  (rel 2.1e-5 at (L13,pos1) with bitwise-exact inputs) that flips greedy
  tokens at depth.
- CHANGE: ADDITIVE `PagedAttentionArgs::ggml_flash_order` (default false =
  byte-identical two-pass body, untouched) + the arm branch in
  cpu_paged_attn.cpp mirroring ggml's accumulation order: Q rounded to the
  F16 vec-dot grid BEFORE the dot (:8933-8934,8972), ggml's softcap fold
  (scale/=cap, cap*tanhf, :8915-8925,8998-9000), per-key ONLINE softmax
  M/S/VKQ with ms/vs (:9004-9034), typed widen V mad (:9024-9032), ggml sink
  block AFTER the key loop (:9038-9053), final 1/S (:9064-9065). Same paged
  jmin..jmax walk; page-major pages slice reused. CPU-only; no provider
  refusal extended (uniform_spec_query_len routing pattern).
- RED-FIRST: tests/vt/test_ops_paged_attn_ggml_flash_order.cpp failed to
  COMPILE pre-arm ("no member named ggml_flash_order") — red-compile.log.
- GREEN: 4 cases / 16 assertions (red-compile.log, arm-green.log):
  (1) INERTNESS default == the transcribed two-pass body byte-for-byte;
  (2) ARM == GgmlFlashOrderRef (the scalar transcription of ggml's order)
      byte-for-byte, over F16 KV, F32 KV, intersecting sliding window, and
      the ggml softcap fold (a different fold than the default body's —
      pinned separately); (3) DISCRIMINATOR arm != default on the same
      fixture (the F16 query rounding plus the online rescale sequence).
- SIBLING INERTNESS: test_ops_paged_attn, _dtype, _neon,
  test_ops_dflash_paged_block_attn, test_paged_attn_route all RC=0
  unchanged.
- MUTATION: `S = S*ms + vs` -> `S = S + vs` in the arm => arm test REDS
  4/4 cases, 4 assertions (mutation-red.log); restored BYTE-FOR-BYTE (cmp
  clean) => 16/16 green again.
- HONEST SCOPE: the reference is the scalar f32 sequential transcription of
  ggml's order (the NEON widened-lane scalar order). A live-oracle bit-proof
  of ggml's SIMD lane grouping (vec.cpp ggml_vec_dot_f16) and the consumer
  rewiring (kolibri1 setting the field per model) are the follow-up wave,
  like the quant seam. The W1 flash harness named by the dispatch does not
  exist on this host (/tmp worktrees searched); the transcription IS the
  reference per the dispatch's METHOD clause.
- PREFLIGHT: agent-preflight.sh --staged RC=0 (preflight-staged.log; first
  run failed role-undeclared — helper claimed under KERNEL-ATTN-PAGED, not a
  checker change). No push.
