# W9 stage 4 — NOTES (2027-01-02, CPU-first)

## Work breakdown item 5 (stage 4, the real-weights fork-parity anchor).

The spec's stage-4 leg ("the real-weights anchor leg in a QUEUED device
window") ran CPU-first: the OUR-ARMS half of the anchor — the W8 arms'
fp8_ds_mla cache-row quant/dequant numerics (`vt::WriteFp8DsMlaRow`,
`vt::DequantFp8DsMlaRow`, `fp8_kv.h`) against the FORK's own reference on the
same fixture bytes — is landed and green. The DEVICE half of the leg (the TT
kernel's numerics compared on the card) stays QUEUED with the device window
and is recorded in the spec ## Owed; no card was taken (CPU-only: a CPU-only
build dir, a CPU queue, no TT-linked binary run, no UMD open).

## The anchor's two sides and the bytes they see

- OUR side: the arm's own writer + reader on the captured bytes. The fixture
  input is the f32 K/V latent rows the CPU arm produced at its FP8 cache-write
  site (`NemoChonkDsaForward`, nemochonk_forward.cpp) during one 16-token
  prefill of the PINNED checkpoint (`mistralai/NemoChonk-Nano-95B-A7B-Preview`
  @ `9cd610c3f4de49ebdaed5ca745acee74757713d6`, the W5 pin, staged at
  `/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview`).
- FORK side: the fork's own reference paths, executed on CPU through the
  Triton interpreter (`TRITON_INTERPRET=1`) at the fork pin `/tmp/nemochonk-fork`
  @ `16916ca8d880553d3fa46e40715654c1b6d2f2c3` (2026-12-17 "NEMOCHONK!!";
  `git diff HEAD` empty over the reference directory):
  `write_fp8_rows` (`sparse_mqa_fp8_cache.py`, the engine's cache-write entry,
  called by `do_kv_cache_update` at `sparse_mqa.py:536-543` with
  `scale_floor=self.fp8_kv_cache_scale_floor`), and
  `triton_sparse_mqa_fp8_gather_bf16` (`sparse_mqa_triton.py:1036`, the fork's
  prefill dequant, called at `sparse_mqa.py:630-634`).
- The anchor floor is the arm's EFFECTIVE cache-write floor
  (`Fp8DsMlaEffectiveScaleFloor(0.0)` = 2^-23, the recorded stage-1 lift) on
  BOTH sides. The fork engine's own default on this checkpoint is 0.0 (the
  pinned params.json carries no `fp8_kv_cache_scale_floor`; the fork resolves
  `or 0.0`, `transformers_utils/configs/mistral.py:607-608`) — the lift's
  measured profile on real bytes is a context table below, not a gate.

## Why the interpreter needs three runner-level shims (fork files byte-unmodified)

The fork's kernels are Triton; this host is CPU-only, and the fork's own
`vllm.triton_utils` disables Triton here (no active GPU driver → placeholder
stubs, `vllm/triton_utils/importing.py` HAS_TRITON gate), which would make
`@triton.jit` a no-op. The runner (`fork_runner.py`) therefore loads the two
reference files standalone (importlib; only `vllm.triton_utils` and
`vllm.utils.platform_utils` are imported, both satisfiable) and binds the REAL
triton under that dotted name, then records three fidelity shims, each
restoring CUDA-kernel semantics the numpy interpreter lacks:

1. scalar-typing shim: the interpreter passes FLOAT kernel args as python
   floats; the fork kernel's `amax_floor.to(tl.float32)`
   (`sparse_mfp8_cache.py:54`) would AttributeError. Wrapped fp32 the way the
   CUDA path types scalar args.
2. encode shim (`cast_impl`): the interpreter executes f32→float8e4nv as
   numpy `astype(uint8)` — TRUNCATION. The CUDA kernel compiles
   `.to(tl.float8e4nv)` to `cvt.rn.satfinite.e4m3x2.f32` (RNE, saturating).
   The shim routes the cast through torch's RNE conversion.
3. encode shim (`create_fp_to_fp`): `.to(tl.float8e4nv)` from f32 routes
   through `create_fp_to_fp` (triton `language/semantic.py:827`), whose
   `_convert_float` truncates at rounding None. Same torch RNE route.
   The bf16 STORE (`(vals*scale).to(tl.bfloat16)`, the gather kernel) goes
   through `cast_impl`'s bf16 branch, whose `_convert_float(..., None)`
   also truncates; the `cast_impl` shim covers it with torch's RNE.

Fidelity evidence, measured this session: on a 20,015-value sweep
(`encode_check.*`), torch's e4m3fn encode == ml_dtypes' == our
`F32ToF8E4M3` everywhere in [-448, 448]; the only 191 mismatches are
out-of-domain |v| > 448 inputs (torch's NaN code vs satfinite's 0x7E), which
are unreachable through the fork kernel because its own
`tl.clamp(x * quant_scale, -448.0, 448.0)` bounds the encode input to exactly
that domain — the same clamp our `QuantE4m3Ue8m0Groups` carries.

## The smoke that validated the machinery (synthetic bytes, pre-capture)

Adversarial fixture (ties 1.0625/1.1875, ±448 boundary, subnormals, ±0.0,
1e-30, 57344, lognormal spread; `kv.bin`) and a 16-token randomized fixture
(`kv16.bin`), both floors. After the shims: fork rows == our rows BYTE-FOR-BYTE
and fork dequant == our dequant BYTE-FOR-BYTE (`smoke.fork-*.bin`,
`smoke.our-*.bin`). Before the shims the interpreter's truncating encode
produced 31 one-step-lower bytes on the 512-byte fixture (positions recorded
in the session log), which is precisely the fidelity gap the shims remove.

## The capture (real weights, pinned checkpoint)

- Build: `/tmp/w9s4-cpu-build`, `VLLM_CPP_TENSTORRENT=OFF`, Release, Ninja —
  a CPU-only build so NO TT-linked binary runs (the W9 brief's constraint;
  the TT-enabled build's static-init probes tt-metalium at startup — the
  first capture attempt died there, `run.log` of that attempt is superseded
  by `capture-run.log` from the CPU-only binary).
- Scratch, never committed: the dump hook in `nemochonk_forward.cpp`
  (env `VT_W9S4_DUMP`; one record per DSA-mixer call: [tokens, hd] u64, the
  f32 K rows, the f32 V rows, the produced 528-byte rows) and the scratch
  driver `test_nemochonk_w9s4_capture` (eager `FromSafetensors` load — no TT
  device anywhere; a CPU queue; 16 prompt tokens, ids 1000+i*97). Both were
  restored byte-for-byte after the capture: `nemochonk_forward.cpp` sha
  `6d21b548…2a316` matches the pre-capture snapshot (`capture-scratch.sh`
  holds the apply/restore recipe; the file's pre-capture sha256 is in the
  session record and reproduced by the restore run).
- The realckpt EAGER shape is the W5-measured one (the 63.3 GB shard read +
  the dequantized host weights). Measured this run: the capture (build of the
  CPU-only tree excluded) completed in under 6 minutes wall on this host —
  the eager load plus the 16-token prefill, warm page cache, all cores —
  against the W8 parity-moment's 25.2-minute CPU forward on the TT-ritual
  shape (32 pinned cores, cold cache). No RSS was asserted by the scratch
  driver (the W5/W6 records carry the load's RSS gates; this run re-reads
  the same readers unchanged).
- The dump: 8 records = the real schedule's 8 DSA sublayers, 16 tokens each
  (`kv-dump.bin`, 329,856 bytes), hd 256 — the FP8 write path fired on the
  real config (`params.json:34` `fp8_kv_cache: true`) exactly where the arms
  own it.
- The fixture: records 0 and 7 (the first and the last DSA sublayer), 32
  tokens, per-token [K f32 (256) | V f32 (256)] pairs —
  `tests/fixtures/nemochonk/fp8-cache-realckpt-w9s4-kv.bin`, sha256
  `f895237c783d8137e01fba96690e5566dfd510cf8e5b3d30212612e6ff675ccc`.
  A first extraction with a wrong layout ([all K][all V] per record instead
  of per-token pairs) produced goldens whose bytes still matched our quant
  (both sides saw identical bytes) but were not the real (K, V) pairs the
  anchor names; the layout was fixed before anything landed, and every sha
  below is the corrected fixture's (the wrong-layout goldens
  sha `c27954a3…`/`a62712c4…` are superseded and not referenced anywhere).

## The anchor gate

`tests/vt/test_fp8_kv_fork_anchor.cpp` (its own suite, `test_fp8_kv_fork_anchor`,
so the four named CPU tiers keep their exact counts): reads the fixture input
and the fork goldens from `tests/fixtures/nemochonk/fp8-cache-realckpt-w9s4-*`,
runs `vt::WriteFp8DsMlaRow` + `vt::DequantFp8DsMlaRow` at the arm's effective
floor, and holds the 528-byte rows and the 512-slot bf16 dequant BYTE-FOR-BYTE
against the fork reference on the same bytes, for every fixture token — all
32 of them (records 0 and 7, the first and the last DSA sublayer). Scope:
the cache-row quant/dequant numerics only — not the attention math (stage-1/2
recorded) and not the TT kernel (spec ## Owed).

## Red-first record (green-first on real bytes, discharged by mutation)

The anchor case was NEW and ran GREEN first (`anchor-green.log`: 1 case |
39 assertions, 0 failed) — the W8 codec already mirrors the fork formula
bit-exactly on real bytes, exactly as the W8 unit gates predicted. The
red-first obligation is discharged by mutation, each with a sha-verified
byte-for-byte restore (`mut-presha.txt`: fp8_kv.h
`4b87b37d…2f4b17`; both restores re-verified `OK` and both restore runs
re-green):

| mutation | where | anchor result |
|---|---|---|
| MUT1: the UE8M0 scale round-UP removed (the exponent trick rounds DOWN instead: `bits + 0x007FFFFF` dropped) | fp8_kv.h `Ue8m0ScaleFromAmax` | RED 32/39: rows diverge (first at payload byte 0), scale slots included — the byte-parity guarantee is detected (`mut1-scale-rounddown.log`) |
| MUT2: the dequant reads the K-half scale slots for the V half (`part_scales = scales`, the W8 historical bug) | fp8_kv.h `DequantFp8DsMlaRow` | RED on the DEQUANT ALONE: rows stay byte-identical (0 row failures), 5 tokens' dequant diverge — the dequant guarantee is independently detected (`mut2-dequant-halfscale.log`) |

## The divergence profile (the wave's numeric-summary artifact)

Measured on the FULL dump — all 8 DSA sublayers, 128 real tokens, 512
scale slots — and on the 32-token fixture, at the arm's effective floor
2^-23 on both sides:

| measurement | result |
|---|---|
| quant parity, our rows vs fork rows, 128 real tokens | **0 divergent bytes** — byte-identical (sha256 `7f93d6f1e3c35066…`, both sides) |
| quant parity, 32-token fixture | **0 divergent bytes** (sha256 `49fddb53ffbf3ba2…`, both sides) |
| dequant parity, 32-token fixture, our reader vs the fork gather kernel | **0 divergent bf16 slots** (sha256 `dc499cde90e96ecf…`, both sides) |
| the 2^-23 floor lift vs the fork engine's default 0.0, on real bytes | **byte-identical rows** — the lift is INERT on every real group this checkpoint produces: 512/512 scale slots are powers of two, ZERO zero-slots, the observed scale range is [2^-10 (0x3a800000), 2^-1], comfortably inside the pin window {0} ∪ [2^-23, 2^7] |
| scale-slot diff positions between our quant and the fork reference | none — no scale slot, no payload byte, and no dequant slot diverges at any token |

Interpretation, recorded so the next reader does not re-derive it: the
stage-1 lift remains a LIVE pin-window obligation (the pin kernel validates
nothing and would flush a below-floor scale to a silent zero), but on the
pinned checkpoint's REAL DSA activations the smallest group amax sits ~13
octaves above the floor, so the lift changes no byte today. The synthetic
probe's 225/512 below-floor groups were a swept-table artifact of extreme
inputs, not a real-weights profile.

## Recipes

- Fork runner: `fork_runner.py <kv.bin> <prefix> --floor F [--skip-deq]`
  under `/tmp/ttvllm-venv` (torch 2.11.0+cu130, triton 3.6.0,
  `TRITON_INTERPRET=1`), fork checkout `/tmp/nemochonk-fork` @ `16916ca8`.
  The committed `fork_runner.py` reproduces the smoke byte-exactly from the
  committed `kv.bin` (`smoke-rewritten.*` in this directory: rows
  `fd2691c4…`, dequant `e3737efa…`).
- Our side: `probe.cpp` (scratch, header-only consumer of `fp8_kv.h` — not a
  tree file): `probe <kv.bin> <prefix> <floor>`.
- Fixture extraction: `extract_fixture.py kv-dump.bin --take 0 7 --out kv.bin`
  (per-token K|V pairs).
- Capture: `capture-scratch.sh apply` → run
  `NEMOCHONK_REALCKPT_DIR=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview
  VT_W9S4_DUMP=<out> /tmp/w9s4-cpu-build/tests/test_nemochonk_w9s4_capture`
  → `capture-scratch.sh restore` (the restore half is sha-verified; the
  scratch hook and driver were REMOVED before this change landed — the tree
  carries no capture code).
- Divergence table: `divergence_profile.py` (evidence script, not a gate).

## Gates

- **The CPU tiers stay EXACT** (this host, the CPU-only build
  `/tmp/w9s4-cpu-build`, `VLLM_CPP_TENSTORRENT=OFF` — the change touches no
  device code, and the anchor suite is its own binary): `test_nemochonk`
  **330|330**, `test_nemochonk_forward` **60,772|60,772**,
  `test_model_registry` **1299|1299**, `test_ops_dsa_indexer` **2474|2474** —
  each at its stage-3 baseline count. The new anchor suite read
  `test_fp8_kv_fork_anchor` **39|39** green at the landing (the landing
  case read 16 of the fixture's 32 token-rows), and re-greens after each
  mutation restore. The records fix (this session) widens the case to all
  32 token-rows and the suite re-greens at the grown count, **71|71**
  (CPU-only build, same recipe).
- **Records gates** (run before the stage-4 commit, on the staged change):
  `agent-issue-index.py --refresh` (the generated index stays UNTRACKED),
  `check-agent-record.py`, `check-commit-style.py --range origin/main..HEAD`,
  `check-commit-trailers.py --range origin/main..HEAD`, and
  `check-pr-size.py --base origin/main --head HEAD` — all green (results in
  the session record; `records-gates.log` in this directory).
- **Staged preflight** (PART A): green except the recorded environmental
  pwsh failure (`check-windows-portability.py` fails byte-identically on the
  clean tree — `dotnet--NoProfile`, the stage-3 NOTES' named environmental
  failure); tree-compiles 845/845. The PART A commit is
  `b2a658958` and its message records this.
