# W9 stage 3 — DESIGN NOTE (2027-01-02)

Worktree `/home/lu_zero/Sources/vllm.cpp-w9wave`, branch
`row/NEW-CANDIDATE-PORTS-nemochonk-tt-w9-device-fp8`, HEAD `3972602f2`.
Spec `.agents/specs/nemochonk-nano-tt-w9-device-fp8.md` ## Work breakdown
item 4 (stage 3, the decode-side FP8-direct consumer). The spec stands; this
note is the design record, not a spec edit.

## 1. What decode and prefill actually are, on both sides

**The fork** (`sparse_mqa.py:14-16`, `:585-592`, re-read this session at
`16916ca8`): every token's K|V is written as ONE 528-byte FP8 row at cache
update. The consumer splits BY STEP KIND, on the metadata the engine carries
(`attn_metadata.prefill`, `num_fp8_tokens`):

- **Decode** (`prefill is None`): `triton_sparse_mqa_fp8_fwd` — the batch's
  decode queries each gather their selected rows FROM THE WHOLE CACHE and
  consume the FP8 bytes directly. Kernel shape: q `[s_q, H, 256]` bf16, kv
  `[T_rows, 1, 528]` uint8, indices `[s_q, 1, K]` — **S decode queries
  against T cached rows, S ≠ T**. Math (`_compute_fp8_tile`,
  `sparse_mqa_triton.py`): per-128-group factored dots on the RAW E4M3
  bytes — `qk = (dot(q0,k0)·sk0 + dot(q1,k1)·sk1)·scale`, the V accumulate
  `acc += dot((p·sv).to(bf16), v)` — online softmax, bf16 store.
- **Prefill** (chunks with enough queries): `triton_sparse_mqa_fp8_gather_bf16`
  gathers the chunk's selected rows ONCE into a bf16 workspace, then the bf16
  kernel runs on it. Per-query host-side dequant, amortized over the chunk's
  queries.
- A mixed batch runs BOTH consumers in one forward (the fp8 kernel slice +
  the workspace chunks).

Numerically the two arms are equivalent: every E4M3 byte times a power-of-two
scale is exact in bf16, so the fork's own comment ("power-of-two scales keep
its bf16 matmuls exact", `sparse_mqa.py:9-11`) holds — the split is a
WORK-AMPLITUDE design (amortize dequant over many queries), not a numerics
one.

**Our tree at stage-2 HEAD** (all read this session):

- The arms have NO cache carrier. `nemochonk_registry.cpp:117-121` refuses
  cache-driven calls by name ("paged KV and decode are owed",
  `ISSUE-LOCAL-01MA3MHP2TKAS0MR48QRSSS2Q1`); every step recomputes the grown
  prefix (the rig's own comment, `test_nemochonk_tt.cpp:139-142`). A decode
  step therefore CANNOT be a cache-driven single-token call in this tree —
  that is the engine-serve debt, not this stage.
- The CPU arm's consumer (`nemochonk_forward.cpp:716-769`) dequantizes the
  selected rows per query through the bf16 workspace (`DequantFp8DsMlaRow`)
  — the fork's PREFILL design, at EVERY shape, including the last token of a
  grown-prefix forward. The task binds this arm UNCHANGED; verified: there is
  no separate CPU decode path to change (one consumer loop; query t reads the
  same `kv_rows` bytes every other query reads, `:724-769`).
- The TT arm's consumer (stage 2, `nemochonk_tt_forward.cpp:698-788`)
  composes the packed 1040 B rows and consumes them AS BYTES through
  `kDsaSparseSdpa` — FP8-direct already — but ALWAYS at the S == T shape:
  every query of the forward is served by ONE batched call over the same
  staged set. The decode SHAPE of the op (S queries < T staged rows, the
  fork's decode kernel's shape) has NO production call site, and the pin
  kernel's plan selector has never executed it on a card (stage-2's recorded
  plan shapes: S=12/T=12 and S=64/T=64; S=1 is UNMEASURED at the pin+3
  install).

## 2. The design decision: (a) paged-cache gather + decode-inside vs
(b) the sdpa consumer's decode shape

**(b) wins, on the spec's parity-first rule.**

- (a) would stage the packed rows into a paged FP8 cache layout and gather
  selected rows into a decode consumer that decodes inside. It needs a paged
  FP8 row cache — a carrier the tree refuses (`nemochonk_registry.cpp:117`)
  — and a SECOND consumer surface with its own numerics to reconcile. No
  production call site can reach it; it lands dead by construction.
- (b) reuses the ONE seam the stage-1 probe EXECUTED and stage 2 landed: the
  same registered op, at the shape the fork's decode kernel defines (S decode
  queries, T staged rows, per-query indices into the whole set — the op
  contract already separates kv `[T, row_bytes]` from indices `[S, topk]`,
  and the wrapper, the CPU reference, and the TT kernel are all shape-generic
  in S vs T today; only the CALL SITES never produce S ≠ T). The CPU
  reference IS the parity oracle the band measures against — one numeric
  model, no second surface.
- The fork itself splits CONSUMERS, not row formats: decode kernel vs
  workspace+bf16 kernel, same 528-byte rows. Our mirror: two op identities
  over the same composed rows. The row bytes the decode query consumes are
  THE SAME composed buffer the prefill queries consume (no requant at read —
  the scale-window rules stay enforced at the cache-write call sites and the
  read inherits the written bytes structurally).

## 3. The decode classification (where "this forward carries decode
queries" comes from)

The fork reads it from the engine metadata (`attn_metadata.prefill`,
`num_fp8_tokens`). Our registry input carries the same classification shape
ALREADY: `v1::CommonAttentionMetadata.num_computed_tokens_cpu`
(`include/vllm/v1/attention/backend.h:119-122`, "number of tokens computed
before this step" — upstream's decode-step field). The NemoChonk TT dispatch
has `input` in scope (`nemochonk_registry.cpp:171-174`) and ignores it today.

Design: the TT dispatch derives
`decode_query_count = tokens - num_computed_tokens_cpu.back()` when the
metadata carries it (single-sequence W1: one request), validates
`0 <= decode_query_count <= tokens`, and passes it into
`ForwardNemoChonkTT` → the TT decoder → `DsaTT`. Absent metadata (every
existing caller: the default-constructed `attn_meta{}`) → 0 → the stage-2
behavior, bit-for-bit. The CPU dispatch stays untouched (its arm is bound
unchanged; its one consumer serves every query, which IS the parity
definition). The non-FP8 TT branch ignores the count (the fork's bf16 cache
has no consumer split to mirror — `self.kernel` is the bf16 kernel for both
step kinds); only the FP8 branch splits.

Placement convention: the decode queries are the LAST
`decode_query_count` tokens of the forward — the grow-by-one step's newest
token(s). Recorded adaptation: the fork's own mixed batch lists decode
tokens FIRST (`fp8 = slice(num_fp8_tokens)`), an artifact of its scheduler's
batch assembly; our W1 forward is single-sequence, where the decode query of
a step is its newest token. The semantics ("the tokens computed before this
step") is upstream's own field.

## 4. The composition split (DsaTT's FP8 branch)

With `D = decode_query_count`, `P = tokens - D`:

- `P > 0`: the stage-2 batched consumer call serves queries `[0, P)` —
  q `[heads, P, 768]` (the same zero-latent framing), kv = the FULL composed
  row buffer `[tokens, 1040]`, indices rows `[0, P)`. Each query's selection
  is causal by the indexer's windows, so staging the extra rows changes
  nothing it reads; at D = 0 this is today's call, byte-identical.
- `D > 0`: the NEW decode consumer call serves queries `[P, tokens)` —
  q `[heads, D, 768]`, kv = the SAME composed buffer (the written bytes,
  inherited, no requant), indices rows `[P, tokens)`. S ≤ T structurally.
- Outputs concatenate in token order into `attn`; the downstream wo is
  unchanged. D = tokens (every query decode) skips the batched call; D = 0
  skips the decode call.

## 5. The seam: `kDsaSparseSdpaDecode`

A distinct OpId, appended before `kCount` (no id shifts), SAME signature
(`DsaSparseSdpaFn`) — one consumer identity per fork kernel, which is what
makes the decode path census-visible (stage 2's red pattern needs a
distinguishable tag; a shape-keyed rig tag would detect a shape, not a call
site).

- **Wrapper** (`ops.cpp`): the stage-2 validation shared verbatim (the row
  geometry identity, the v_dim ≡ 0 mod 512 rule, the producer preconditions,
  the per-row scale window — the skip-the-floor mutation's detector stays
  armed on the decode path because the rows are the SAME bytes), plus the
  decode-shape contract `seq <= tokens` (the decode arm's queries attend a
  staged context at least as large — the fork's decode kernel reads the
  cache its steps wrote). Messages keep the `dsa_sparse_sdpa:` prefix.
- **CPU reference** (`cpu_dsa_sparse_sdpa.cpp`): the stage-2 kernel body,
  registered under BOTH ids. The numeric model is the PIN OP'S contract (the
  card runs the same vendor entry at the decode shape), not the fork Triton
  kernel's association — recorded, with the fork's factored-dot math quoted
  in §1, because the TT arm executes the pin op, never the fork kernel. The
  parity gate is vs the CPU arm within the measured band; the association
  differences land inside it (stage-2's band class: the bf16 q staging and
  the bf16 output store).
- **TT kernel** (`tenstorrent_sparse_sdpa.cpp`): the same staging body
  (bf16 q bits verbatim, kv bytes verbatim, indices u32 reinterpret,
  `transformer::sparse_sdpa(v_dim 512, SCALED_FP8)`), registered under both
  ids. The kernel was already shape-generic in S vs T.

## 6. The rig case (red-first)

Case 6 drives the PRODUCTION registry entry on the host-provider rig (the
`HostTTGuard` priority-100 forwarders), the realckpt pattern: one loaded
model, forwarded on a CPU queue (the CPU arm) and on a host-TT queue (the TT
arm). FP8-flagged `**` config at the proven mapping dims (head_dim 256,
dsa.head_dim 128, both DSA blocks), the checkpoint fixture the
`test_nemochonk_forward.cpp` registry case built for the same dims.

- Step 0 (prefill): `ModelRegistry::Forward` with the default metadata —
  D = 0, the stage-2 path.
- Steps 1..k (decode): the grown prefix + `num_computed_tokens_cpu =
  {prefix_len_before}` — the fork's decode classification.
- The gate: last-row tokens exact CPU-vs-TT at every step; the band
  MEASURED loose-first then tightened (NOT the probe's 1% bar).
- The census (the stage-2 red pattern): `DsaSparseSdpaDecode >= 2·decode
  steps` (two DSA blocks per step), `DsaSparseSdpa >= 2·(1 + decode steps)`,
  and the dequant fallback stays ZERO on the FP8-flagged path
  (`ReshapeAndCache == 0`, `QsaGatherAttention == 0`).

**The red, and why it compiles on the pre-change tree**: the case references
only symbols that exist at stage-2 HEAD (`ModelForwardInput`,
`num_computed_tokens_cpu`, the string census tag
`"DsaSparseSdpaDecode"`). On the pre-change tree the TT dispatch ignores the
metadata, the decode queries are served by the batched prefill consumer, and
the decode case is RED on `CensusDelta("DsaSparseSdpaDecode") == 0` with
parity and band still green — exactly stage-2 case 5c's shape ("the sdpa
census absent — parity green; the census is the detector"). The dequant
fallback's census teeth (`ReshapeAndCache`/`QsaGatherAttention`) stay zero
because the stage-2 byte path already serves the whole forward; the decode
case's fallback detector is the decode consumer's OWN census delta.

## 7. Mutations (focused gate, sha-verified byte-for-byte restores)

1. **Corrupt a composed row's scale slot** (`ComposePackedScaledFp8Row`, V
   scales ×2 — in-window so it flows through): the decode case band RED.
2. **Skip the decode FP8-direct call site** (the composition's decode branch
   falls through to the batched consumer for every query): the decode case
   census RED (`DsaSparseSdpaDecode 0 >= 4`), parity still green — the
   prefill consumer is numerically equivalent, which is WHY the census is
   the detector.

## 8. On-card shapes owed to the queued window owner

The decode TT kernel executes the same vendor op at NEW plan shapes. Every
shape the CPU-first work demands on card (TinyConfig `**`, n_heads 8,
topk 8, v_dim 512, K_DIM 768, 1040 B rows, bf16 q):

| shape | S (queries) | T (staged rows) | notes |
|---|---|---|---|
| recorded stage-2 | 12 | 12 | executed green twice under ritual |
| recorded stage-1 probe | 64 | 64 | fp8 q family |
| **NEW decode** | 1 | 13 | the rig case's decode steps, T = 12+1 |
| **NEW decode** | 1 | 14 | second decode step, T = 13+1 |

S=1 with T>S is unproven at the pin (`select_plan` keyed a crash on an
uncovered shape once already, and the stage-2 datum resolved that crash to a
ritual artifact — the shape itself served green twice). The window owner
gates these shapes; nothing in this stage assumes them.

## 9. Reachability statement

The decode consumer's production call site is `DsaTT`'s FP8 branch decode
call, reached from `ModelRegistry::Forward` (the production registry entry)
through the TT dispatch's metadata-derived classification. The rig case IS
the reachability case (the stage-2 precedent: the FP8 `**` fixture is the
tiny-checkpoint reachability case). What remains unreached is the
ENGINE-side cache-driven decode step — a real single-token call against a
carried cache — which stays Owed to `ISSUE-LOCAL-01MA3MHP2TKAS0MR48QRSSS2Q1`
(refused by name at `nemochonk_registry.cpp:117`); the commit body names it.

## 10. CPU-arm verification (bound unchanged)

The CPU arm has ONE consumer (`nemochonk_forward.cpp:716-769`); its decode
query t = T-1 reads the same `kv_rows` bytes the batched loop reads — there
is no separate CPU decode path, so there is nothing to change and nothing
that CAN diverge. The parity gate exercises exactly that loop on the decode
steps: the CPU side of every comparison IS the fork-prefill-design consumer
reading the written rows. The registry's CPU dispatch ignores the decode
classification (byte-identical baselines hold: `test_nemochonk` 330|330,
`test_nemochonk_forward` 60,772|60,772, `test_model_registry` 1299|1299,
growing only by new cases).

## 11. Stop-condition check

No stop condition fires at design time: the decode shape needs no numerics
the TT row geometry cannot express (the op contract is shape-generic and the
stage-1 probe validated the scale application exactly); the parity question
is a measurement (the band, loose-first), and the re-anchor decision belongs
to the operator only if that measurement fails everywhere.
