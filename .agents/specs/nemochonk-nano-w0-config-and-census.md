# SPEC — `NEW-CANDIDATE-PORTS` W0 (NemoChonk / Mistral 5 Nano): params.json config, registration, tensor census, forward refusal

- Owning row: `NEW-CANDIDATE-PORTS` (candidate-model parent row).
- Issue: `ISSUE-LOCAL-01MA2SPB8X8400JB2K9JQ04ZKN` (`.agents/issues/NEW-CANDIDATE-PORTS/`).
- Worktree `/tmp/nemochonk-w0`, branch `row/NEW-CANDIDATE-PORTS-nemochonk-w0`, base `60f8401cd` (`origin/main`).

## Trigger / problem

Mistral 5 Nano (NemoChonk) is a 95B-total / 7B-active hybrid decoder in Mistral's
native Megatron-style layout. The released directory carries `params.json`
instead of `config.json`, `tekken.json`, and four `consolidated-*.safetensors`
shards whose index lists 60,861 tensors over 63,283,851,710 bytes. No row owns
it, and this tree cannot even parse its config: `FromModelDir` looks for
`config.json` (with named fallbacks for `cua-s1-forms.json` and
`rl_agent_config.json`, `src/vllm/entrypoints/model_loader.cpp:3491-3507`), there
is no NemoChonk registration, and nothing records what the checkpoint contains.
W0 is the parse-only wave: parse `params.json` into a typed `NemoChonkConfig`,
validate the invariants later waves rely on, register the architecture, census
the published index against the hybrid pattern, and refuse the forward by name.
W0 adds no runtime kernel and runs no model.

## Artifact (pinned)

- HF `mistralai/NemoChonk-Nano-95B-A7B-Preview`, repo commit
  `9cd610c3f4de49ebdaed5ca745acee74757713d6`.
- `params.json` (3.8 KB), `tekken.json` (Tekken v15, 262,144 vocab),
  `consolidated.safetensors.index.json` (5,169,469 bytes, 60,861 tensors,
  `metadata.total_size` 63,283,851,710), shards `consolidated-00001..00004`.
- The committed metadata copy used for this census is the local read-only
  `/tmp/nemochonk-census/` (index + params.json + shard headers), not a
  re-download; `tools/nemochonk-index-census.py` regenerates and checks the
  fixture from any local copy of the index.
- License: Mistral 5 Ecosystem Open-Weight License (modified MIT, MaaS and
  >$1B/12-month revenue carve-outs; internal test/evaluate/benchmark use is
  explicitly exempt).

## Upstream anchors

- HF checkpoint: `mistralai/NemoChonk-Nano-95B-A7B-Preview` @
  `9cd610c3f4de49ebdaed5ca745acee74757713d6` (`params.json`, index).
- Secondary oracle `mistral5-vllm-fork`: `github.com/mistral/Mistral5-NemoChonk-Preview`
  @ `16916ca8d880553d3fa46e40715654c1b6d2f2c3` (`.agents/oracles/mistral5-vllm-fork.md`),
  `gateable = no` on this hardware. The studied anchors are
  `vllm/models/mistral/common/layer_pattern.py::parse_hybrid_layer_pattern`
  (each character is a sublayer; `M`/`*` are mixers and open a block; `-`/`E`
  attach to the preceding mixer; `blocks_of_sublayers` maps each sublayer to its
  block), `vllm/transformers_utils/configs/mistral.py::_remap_mistral_large5_args`
  (the params.json -> vLLM field remap: `num_hidden_layers = len(layer_types)`,
  `layer_types`, `ffn_layer_types`, the GDP and MoE field mapping), and
  `tests/models/mistral/test_mistral_large5.py` (the config/pattern tests).
- Secondary oracle `llama-cpp-nemochonk`: ggml-org/llama.cpp PR #35028 @
  `80ca635e13fe0baadbb82861e5937b0400ce7ba2` (the PR #35028 merge commit; an earlier record pinned the draft head `56489a56`, superseded after a peer cross-check re-verified the commit metadata) (`.agents/oracles/llama-cpp-nemochonk.md`),
  `gateable = no` (open draft, text-only, no run recorded here).

## Scope

IN:

1. `NemoChonkConfig` + `ParseNemoChonkParams` (header and TU), a strict
   Mistral-native `params.json` parser with the invariants below.
2. One arch registration `REGISTER_VLLM_MODEL(nemochonk, "NemoChonkForCausalLM", ...)`
   in its own TU, following the `mistral_registry.cpp` seam.
3. A `params.json` config fallback in `FromModelDir`, reached only when
   `config.json` is absent and the file is a NemoChonk params file, plus the
   refuse-at-the-forward-boundary message (the maxwell/olala/inkling2 shape).
4. A tensor-census classifier over the index's tensor names, a validator against
   the parsed config, and a committed small fixture generated from the real
   index (`tools/nemochonk-index-census.py` regenerates it).
5. The factory's loader-facing refusal for the Mistral-native consolidated
   safetensors layout (no weight-map reader in W0).
6. CPU tests for the parser, the schedule, the census and the refusals,
   registered with `vllm_cpp_add_test`; the upstream config/pattern tests that
   apply are ported.

OUT (W1+, named so they are not discovered later): the forward and every kernel
it needs, the weight loader and name map, MXFP4/FP8 arms, GDP recurrence,
DSA indexer and sparse consumer, MoE router/experts, wide residual, MTP, the
vision tower and image span, the chat template and the reasoning/tool-call
parsers (the Tekken v15 tokenizer binding itself is planned above), paged KV,
any GPU or TT leg, and any performance number. W0 touches no `vt::` kernel.

## Design

### Config struct and parser

`include/vllm/model_executor/models/nemochonk.h` declares
`NemoChonkConfig` with the scalar groups (`dim`, `n_layers`, `head_dim`,
`hidden_dim`, `n_heads`, `n_kv_heads`, `vocab_size`, `max_position_embeddings`,
`rope_theta`, `norm_eps`, `tied_embeddings`, `nope`, `ffn_type`,
`squared_relu_tanh_clamp_scale`, `layer_naming_convention`) plus nested
`dsa`, `moe`, `gdp`, `residual`, `mtp`, `vision_encoder` and `quantization`
groups, the resolved `NemoChonkSchedule`, and `nlohmann::json raw` (the whole
file, so nothing is silently dropped). `src/.../nemochonk_config.cpp` parses it;
`NemoChonkHfConfig` maps it onto the shared `HfConfig`; `IsNemoChonkParamsFile`
peeks for the Mistral-native signature; `NemoChonkForwardRefusal` is the
boundary message.

Mapped `HfConfig` fields mirror `_remap_mistral_large5_args`: `model_type =
"nemochonk"`, `architectures = {"NemoChonkForCausalLM"}`, `hidden_size = dim`,
`num_hidden_layers =` the number of mixer blocks (40, `len(layer_types)`; the
72-sublayer count stays in `NemoChonkConfig::n_layers`), `vocab_size`,
`num_attention_heads`, `num_key_value_heads`, `head_dim`, `rope_theta`,
`rms_norm_eps`, `max_position_embeddings`, `intermediate_size = hidden_dim`,
`num_experts`, `num_experts_per_tok`, `moe_intermediate_size`,
`linear_num_*`/`linear_*_head_dim`/`linear_conv_kernel_dim` from `gdp`,
`layer_types` = the 40 mixer types, and `raw` = the params JSON.

**Architecture string.** `params.json` carries no `architectures` key. The fork
registers `MistralLarge5ForCausalLM` and `MistralLarge5ForConditionalGeneration`.
W0 registers the TEXT name `NemoChonkForCausalLM`: our port is text-first and
the checkpoint's vision tower/MTP are W1+ scope, and the wrapper name would
promise a multimodal forward nothing serves. The choice is recorded in the
refusal message and the spec so the next wave can reconcile it with the fork.

### Invariants validated at parse time

- Top-level keys are STRICT: any key outside the exact 37 the pinned file
  carries is refused BY NAME (a future checkpoint field is loud, not ignored).
- `nope == "nope"`; `n_layers == len(hybrid_layer_pattern) == 72`.
- Schedule: symbol counts `M` 32 / `E` 28 / `*` 8 / `-` 4; `E` and `-` only
  after a mixer and at most one FFN per mixer; `dsa.sharing` has `n_layers`
  entries from `{off, shared, full}`, every `full`/`shared` sits on a `*`, and
  `full` positions on the pinned file are `[5, 12, 21, 30, 39, 48, 57, 64]`.
- `dsa.topk` in `(0, 2048]`, `dsa.n_heads > 0`, `dsa.head_dim > 0`,
  `dsa.match_nope` true; `dsa.rope_head_dim` and `dsa.norm_eps` are REQUIRED
  fields (no optional default: the pinned file carries both in the trunk and the
  MTP group, and a missing one is refused by name); `mtp.dsa.topk` in
  `(0, 2048]`.
- `gdp.n_qk_heads == gdp.n_v_heads`, `output_gate == "mamba2"`,
  decay activation `"softplus"`, `num_householder >= 1` (the fork's own three
  requirements plus the Householder depth).
- `moe.num_experts > 0`, `0 < per_tok <= num_experts`, positive hidden/latent
  dims, `renorm_strategy` non-empty, shared experts `>= 0`.
- `quantization.block_size_in == 32`, `block_size_out == 1`,
  `qformat_weight == "fp8_e4m3"`, `use_ue8m0_for_qscales` true.
- `residual.wide_residual.num_residuals >= 1`, retention init in `(0,1]`,
  max_forget in `[0,1)`; `vision_encoder.num_hidden_layers > 0`.
- `n_heads * head_dim` (4096) != `dim` (3072) is EXPECTED (16 x 256 Q heads over a
  3072-wide model, 1 KV head); it is recorded, not fatal, exactly as
  `olala_gguf_config.cpp` records its tpa-rank product.

### Registration and refusal

`src/.../nemochonk_registry.cpp` is a new TU with one `REGISTER_VLLM_MODEL`
line (the `mistral_registry.cpp` seam: no shared-array edit). Its factory's
`load_weights` throws `NemoChonkWeightsRefusal()`, naming the consolidated
Mistral safetensors layout as unread. The production `FromModelDir` path
parses `params.json` (via the fallback), calls `ModelRegistry::Resolve(config)`
so the registration is reached, and then throws `NemoChonkForwardRefusal()`
BEFORE any shard is opened. W0 therefore has one reached refusal (the
boundary) and one staged refusal (the factory), and the factory one is listed
under Owed.

### Tensor census

`NemoChonkTensorClass ClassifyNemoChonkTensor(const std::string& name)` maps a
published tensor name to one class (`kEmbedding`, `kOutput`, `kFinalNorm`,
`kWideResidualReadout`, `kAttentionWeight`, `kAttentionScale`, `kDsaIndexer`,
`kGdpMixer`, `kAttentionNorm`, `kAttentionConnection`, `kFfnNorm`,
`kFfnConnection`, `kDenseFfn`, `kMoeExperts`, `kMoeRouter`, `kMoeSharedExpert`,
`kMoeRoutedLatent`, `kMoeShortcut`, `kMtpExpert`, `kMtpOther`, `kVisionEncoder`,
`kVisionProjector`, `kUnknown`). `CensusNemoChonk(names)` counts classes and
records the per-layer kind sets and the populated layer indices.
`ValidateNemoChonkCensus(config, census)` checks the config-derived relations:

| Relation | Value on the pinned checkpoint |
|---|---|
| GDP layers (`attention.decay.A_log`) | 32 == `M` count |
| DSA indexer layers (`attention.indexer.wq_b.weight`) | 8 == `*` count == `full` sharing positions |
| MoE layers (`experts.0.w1.weight`) | 28 == `E` count |
| dense FFN layers (`ffn.ffn.w1.weight`) | 4 == `-` count |
| populated `layers.N` indices | 44 == 40 mixers + 4 dense |
| routed expert tensors (`w1/w2` + scales) | 57,344 == 28 x 512 x 4 |
| MTP expert tensors | 2,048 == 512 x 4 |
| vision encoder tensors | 272 == 30 x 9 + `ln_pre` + `patch_conv` |
| attention weights `wq/wk/wv/wo` | 160 == 40 x 4 |
| attention qscale (DSA only) | 32 == 8 x 4 |
| GDP mixer tensors | 288 == 32 x 9 |
| DSA indexer tensors | 64 == 8 x 8 |
| attention/ffn wide-residual connections | 120 + 96 |
| shared expert tensors | 112 == 28 x 4 |
| MoE router (`gate` + `router_biases`) | 56 == 28 x 2 |
| routed latent (`up`/`down`/`norm`) | 84 == 28 x 3 |
| MoE shortcut (`pre_norm` + reader) | 56 == 28 x 2 |
| dense squared-ReLU FFN | 16 == 4 x 4 |
| global tensors | 4 (`tok_embeddings`, `output`, `norm`, readout) |
| total | 60,861 |

The committed fixture `tests/fixtures/nemochonk/nemochonk-index-census.json`
holds the source pin, the per-layer suffix inventories, the layer-index sets,
the expert counts, the vision layout and the global names. The test expands it
into the full 60,861-name multiset, runs the classifier, and asserts the table.
It never commits the 5 MB index. `tools/nemochonk-index-census.py --index
<path>` regenerates/validates the fixture from a local index copy.

### In-flow repair: the oracle pin checker's issue reference

`scripts/check-oracle-pins.py:172` accepts only `^#\d+$` for the `evidence` of a
`gateable = no` oracle, while AGENTS.md makes the tracked local issue the
authority and GitHub an optional mirror (`.agents/issues/...`,
`ISSUE-LOCAL-<ULID>`). Both new oracles here are `gateable = no` and their owing
issue is local, so the checker refuses the honest record and would push a writer
toward a fabricated `#N`. This is the checker disagreeing with the policy it
enforces, found in flow, so it is repaired in flow: `ISSUE_REF` also accepts
`ISSUE-GH-<n>` and `ISSUE-LOCAL-<ULID>`, a case in
`tests/scripts/test_check_oracle_pins.py` pins the local form (RED against the
old regex, GREEN after), and `.agents/oracles/README.md`'s one-line description
of `evidence` is updated. No other checker behavior changes. The defect and its
resolution are tracked by `ISSUE-LOCAL-01MA30Q9BX390J0VB2SEE755Z7` (filed and
closed by this branch).

## Component map (verified study facts)

Closest existing implementations, by symbol:

- DSA indexer: `vt::kDsaIndexerLogits` / `vt::kDsaTopkSelect`
  (`include/vt/ops.h`), `glm5_next_dsa.h` (GLM-5 DSA bridge), plus the Qwen4
  Exp QSA block (`qwen4_exp_qsa.h`, `qwen4_exp_qsa_block.h`).
- GDP mixer: the GDN/KDA substrate `vt::kGdnPrefill` / `kGdnDecode` /
  `kKdaGatedDeltaRule` (`include/vt/ops.h:101-106`) and the TT GDN kernel
  (`src/vt/tenstorrent/tenstorrent_gdn.cpp`).
- MoE: `vt::kMoeRouterTopK` / `vt::kSigmoidBiasTopK` (`include/vt/ops.h`) and
  the grouped `MatmulBTQuantGrouped` TT op; `qwen4_exp_moe.h:60-63` records the
  routed-expert composition.
- MTP: `qwen3_5_mtp.h:25-40` (`Qwen3_5MTPWeights`) and the dflash2 selector.
- MXFP4: `BlockMXFP4` (`src/vt/cpu/cpu_quant_blocks.h:341-345`, 17-byte block),
  `VecDotMXFP4Q8_0` (`src/vt/cpu/cpu_quant_dot.cpp:1108`), the loader
  `src/vllm/model_executor/model_loader/mxfp4_dequant.cpp`. There is NO
  Tenstorrent keep-quant MXFP4 path.
- Vision: `qwen3_vl_vision.cpp` / `gemma4_vision.cpp`; there is no Pixtral
  tower path.
- Tokenizer: the Tekken regex already exists (`src/vllm/tokenizer/tokenizer.cpp:39-46`,
  dispatched at `:513`).

Two census claims CORRECTED against the tree:

1. There is no Householder / delta-product code anywhere in `src/`, `include/`
   or `tests/` (a tree-wide search returns nothing). TRUE: the GDP is genuinely
   new math, not a re-parameterized GDN.
2. Kolibri-style sparse/indexed attention DOES exist in this tree
   (`include/vllm/model_executor/models/kolibri1_sparse.h`, `kSparseSink = 8`
   and `kSparseRecent = 128`). An earlier claim that no sparse attention
   existed here was WRONG, and the indexer port must read that file.

## Risks / decisions

The family is XL overall. The top three risks are the GDP mixer (Householder
delta-product recurrence, new math), the DSA indexer plus sparse attention
consumer, and MXFP4 on Tenstorrent (no keep-quant path exists). W0 touches
none of them: it parses, registers, censuses and refuses.

Other decisions: `num_hidden_layers` is the 40 mixer blocks in `HfConfig` and
72 sublayers in `NemoChonkConfig` (both recorded, so a reader cannot confuse
them). The `E` MoE tensors are stored under the preceding mixer's index and the
`-` dense FFN under its own, which is what the index shows; W0 validates the
counts, not a name map. The strict top-level key set is the pinned file's, so a
new checkpoint field is refused by name rather than ignored.

## Tests / gates

1. `tests/vllm/models/test_nemochonk.cpp` (red first, then green):
   - parses the pinned params values (a committed params fixture or the real
     file when mounted; the fixture keeps CI hermetic);
   - hybrid pattern: counts, `E`/`-` placement, an unexpected symbol, two FFNs
     after one mixer, and a leading FFN are refused (ports of the fork's
     `parse_hybrid_layer_pattern` behaviors);
   - `dsa.sharing` length and full positions; `nope` refusal; `topk > 2048`
     refusal; `dsa.match_nope` false, `dsa.n_heads` 0, `dsa.head_dim` 0, a
     missing `dsa.rope_head_dim`/`dsa.norm_eps`, an empty
     `moe.renorm_strategy` and `moe.num_shared_experts` -1 each assert their
     exact named refusal (one mutated field at a time from the committed
     fixture, with the unmutated parse as the control); `gdp` head mismatch;
     unknown top-level key refused BY NAME;
   - `NemoChonkHfConfig` field mapping; `NemoChonkForwardRefusal()` names the
     model, the row and the issue.
   - census: the fixture expands to 60,861 names; class counts match the
     table; an unknown name is reported; a wrong count throws.
2. Mutation proof: flip one expected count (e.g. MoE layers 28 -> 27) or
   rename one suffix in the fixture and show the gate goes RED, then restore
   the file byte-for-byte and re-run GREEN.
3. `scripts/agent-preflight.sh` at the start and before the final commit
   (known environmental gaps: dotnet host, test_check_test_registration).
4. `check-commit-style.py --range origin/main..HEAD`,
   `check-commit-trailers.py`, `check-agent-record.py`, and
   `agent-issue-index.py --refresh` when the issue tool asks.

## Evidence

- This spec's census table, computed from the pinned index (60,861 names) by
  the committed tool; the fixture is the committed record.
- The parsed params values are the pinned file's, quoted above.
- No performance evidence: W0 runs nothing.
- Public documents: registering `NemoChonkForCausalLM` makes
  `scripts/check-supported-models.py` require a supported-arch row, so W0 adds
  one row to `docs/FEATURES.md` (checkpoint, gate, no speed) and a parse-status
  row to `docs/USAGE.md` (architecture, refusal, weights repo). The checkpoint
  weights are documented by repo AND revision, and no arm is claimed loadable.
- The `ENG-MOE-LOADSTREAM` roadmap anchor `model_loader.cpp:2673` moved to
  `:2674` because the new include shifted the file; the citation was repaired,
  never the anchor baseline.

## Stop conditions

- `NEEDS_DECISION` if the parser cannot express a field the census needs
  (none was hit: the census needs `n_layers`, the pattern, `num_experts`,
  `vision_encoder.num_hidden_layers`, `mtp.dsa.topk` and `dsa.sharing`, all
  expressible).
- The census is mutation-capable without the full checkpoint because the index
  is metadata only; weights are never needed (no limit to document).
- Any AGENTS rule that cannot be satisfied locally is reported exactly.

## Tokenizer plan

Scope: the tokenizer and entrypoint plumbing for this checkpoint. It ships
`tekken.json` (Tekken v15) and NO `tokenizer.json` and no chat template. The
file is 32 MB and is never committed. The plan is: load Tekken v15 on CPU, map
its specials, reserve the image span ids, and refuse the chat template and the
reasoning/tool-call parsers BY NAME until the fork's parser sources are
mirrored.

### Artifact facts (read from the pinned `tekken.json`)

- `config.version` is `"v15"`; `config.default_vocab_size` 262,144 =
  1,000 special tokens + 261,144 BPE entries.
- Id layout (mistral-common `Tekkenizer`): a SPECIAL token's id is its `rank`
  (0-999) and a regular token's id is `default_num_special_tokens + rank`
  (`.../tokens/tokenizers/tekken.py`, `encode`: `t + n_special`; `_decode_all`:
  `t - n_special`). So `<unk>` 0, `<s>` (BOS) 1, `</s>` (EOS) 2,
  `[IMG]` 10, `[PAD]` 11, `[IMG_BREAK]` 12, `[IMG_END]` 13.
- `vocab[i].token_bytes` is base64 over RAW bytes; the first 256 entries are the
  single bytes (mistral-common asserts `i >= 256 or merge == bytes([i])`).
- `config.pattern` is the pre-tokenizer regex, and it is NOT the tree's
  `kTekkenRegex` (`src/vllm/tokenizer/tokenizer.cpp:43`). Its number
  alternative is
  `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}` (right-aligned groups of
  three), where `kTekkenRegex` carries single-codepoint `\p{N}`. Example:
  `"1234"` splits `123|4` under `kTekken` and `1|234` under v15.

### Upstream anchors

- `tekken.json` @ `9cd610c3f4de49ebdaed5ca745acee74757713d6` (pattern, vocab,
  specials, `image` config).
- mistral-common `Tekkenizer` (`tokens/tokenizers/tekken.py`): the id layout,
  the single-byte prefix assertion, the `<SPECIAL_n>` filler for an undefined
  special rank.
- Fork `mistral5-vllm-fork` @ `16916ca8`: `vllm/tokenizers/mistral.py`
  (`encode(text, bos=add_special_tokens, eos=False)`; `apply_chat_template`),
  and the parser sources named under Refusals.

### Design

- `tok::Tokenizer::FromTekkenJson(path)` reads the file into the SAME engine
  `FromHfJson` uses (`vocab_`, `added_tokens_`, `merge_ranks_`,
  `SplitPattern`). Regular entries become byte-level tokens (raw bytes mapped
  through the GPT-2 bytes-to-unicode bijection) at id `1000 + rank`; specials
  become special added tokens at id `rank`. The BPE merge table is DERIVED, not
  read: `tekken.json` has no merge list, and tiktoken's merge priority is the
  rank of the merged bytes, so for every token every split whose two halves are
  both in the vocabulary is inserted at that token's rank. That is exact
  because a pair determines its concatenation.
- The v15 pattern gets its own scanner arm, `SplitPattern::kTekkenV15`, which
  is `kTekken` plus right-aligned number grouping. The arm is ADDITIVE:
  `kTekken`, `kGpt4o`, `kLlama3` and the rest stay byte-identical, and their
  tests are unchanged. It is needed because the seam cannot represent the v15
  pattern at all; leaving it unrepresented would refuse the real checkpoint.
- `EncodeWithSpecialTokens` prepends BOS and appends nothing, mirroring the
  fork's `encode(..., bos=add_special_tokens, eos=False)`.
- Image reservation: `vision_encoder.image_token_id` (10),
  `image_break_token_id` (12) and `image_end_token_id` (13) are parsed into
  `NemoChonkVisionConfig`, and the tokenizer binding asserts that the Tekken
  specials with those texts resolve to exactly those ids. The image span
  itself is W1+.
- Entry point: the `FromModelDir` NemoChonk branch loads the binding BEFORE the
  forward refusal, so the production path reaches it. The result is discarded
  until W1 keeps it on the engine.

### Measured against the real artifact (not committed)

The 32 MB `tekken.json` from the local census copy loads in 2.7 s with a
213 MB peak RSS. `VocabSize` 262144, BOS 1, EOS 2, pattern `kTekkenV15`. On a
sample corpus the ids are IDENTICAL to mistral-common's `Tekkenizer` over the
same file: `Hello world` 21424 7451, `1234` 1049 16557, `12345` 1690 20500,
`123456` 9768 17635, `The quick brown fox.` 2599 15327 47938 142486 1046,
`hello\n\nworld` 35909 1266 51482.

One known divergence is RECORDED, not repaired. Our engine matches a special
token's TEXT in `Encode` (HF added-token semantics), so `"[IMG]"` encodes to
`{10}`; mistral-common's `Tekkenizer.encode` matches no special in text and
returns `111942, 1093`. The specials must stay added tokens because
`TokenText`/`Decode`/`IsSpecial` (and so `skip_special_tokens`) read them
there, and the image span inserts ids programmatically rather than matching
text. Making the pre-pass configurable would change shared tokenizer
semantics, which this wave does not do.

### Tests

`tests/vllm/models/test_nemochonk_tokenizer.cpp` over the small committed
fixture `tests/fixtures/nemochonk/tekken-mini.json` (the real v15 pattern, all
256 single bytes, a merge-closed handful of multi-byte tokens, the pinned
special ranks): the special ids and the BOS policy, the right-aligned split,
merge-based encode, byte fallback on an incomplete UTF-8 sequence, the decode
round trip, the named version/pattern refusals, the image-id cross-check and
the chat-template refusal, and the `FromModelDir` reach (a mutated `[IMG]`
rank makes the production path report the tokenizer error instead of the
forward refusal).

Mutation proof, as run: making the digit take greedy (3 from the start
instead of right-aligned) reddens three split assertions; disabling the
params/tokenizer id agreement reddens the two reach assertions. The tree was
restored byte-for-byte after each (`cmp`) and the gate is green again.

### Refusals (named, not discovered later)

The checkpoint publishes no chat template, and the fork carries the chat
template, reasoning parser and tool-call parser in:
`vllm/tokenizers/mistral.py` (`apply_chat_template`),
`vllm/parser/mistral.py`, `vllm/reasoning/mistral_reasoning_parser.py` and
`vllm/tool_parsers/mistral_tool_parser.py`. `NemoChonkChatTemplateRefusal()`
names them; mirroring them is the next item. Its production wiring (the chat
path) is owed until the forward opens.

## Owed

- The factory-level weights refusal is unreached while the boundary refusal
  stands; the boundary is W0's production refusal, and the factory refusal is
  reached when the forward boundary opens. Row `NEW-CANDIDATE-PORTS`.
- The forward, weight loader, MXFP4/FP8 arms, GDP, DSA, MoE, wide residual,
  MTP and vision are W1+.
- The tokenizer binding now loads Tekken v15, but its result is discarded at
  the W0 forward boundary and `NemoChonkChatTemplateRefusal()` has no chat-path
  caller yet; both are kept by the wave that opens the forward. Row
  `NEW-CANDIDATE-PORTS`.
- A token-exact gate against a primary oracle is blocked until the Mistral
  fork or another reference runs on this hardware; both secondary oracles are
  `gateable = no` here.
- `docs/USAGE.md` weights documentation is owed when a wave makes the model
  loadable; W0 loads nothing.

## Git integration

One pull request carrying the spec, the records and the implementation (the
`NEW-CANDIDATE-PORTS` row claim answer; no `developer-preferences.md` exists in
this clone, so the repository default of one pull request applies).

## Now

W0 in progress on branch `row/NEW-CANDIDATE-PORTS-nemochonk-w0`, worktree
`/tmp/nemochonk-w0`, base `60f8401cd`.
