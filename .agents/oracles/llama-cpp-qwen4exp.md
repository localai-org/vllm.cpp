# Oracle: `ggml-org/llama.cpp` at `8e821c7`, the llama.cpp that knows `qwen4exp`

A scoped, second llama.cpp record, admitted for one narrow reason. When it was
admitted it was the only llama.cpp that converted or loaded the `qwen4exp`
architecture. That support is now in upstream master, and the pin moved there on
2026-12-09, while the stock release this project pins as its llama.cpp floor
still cannot name the architecture. The `MODEL-MM-QWEN4-EXP` speed gate needs a
llama.cpp denominator on the identical artifact. It does not replace the
[`llama-cpp`](llama-cpp.md) oracle, it does not outrank vLLM, and it is never a
mirror source.

## Why the `llama-cpp` file cannot carry this pin

`scripts/check-oracle-pins.py` admits exactly one ` ```oracle-pin ` block per
file, so one file holds one revision. That is not an accident of the checker.
The `llama-cpp` pin is deliberately **stock upstream release** `b10451`, because
the floor that oracle supplies is *"the CPU and GGUF k-quant speed and memory
numbers a user can actually get today"*. An open pull request is not something a
user can get today. Folding a PR head into that record would quietly change what
the floor means for every measurement already taken against it.

Two llama.cpp records therefore say two different true things. `llama-cpp` says
what a release does. This file says what one exact master commit does, for one
architecture, and nothing else.

## Scope, and what this oracle may not do

Use it ONLY as a llama.cpp denominator and reference for the `qwen4exp`
architecture: the GGUF conversion in `conversion/qwen4exp.py`, the graph in
`src/models/qwen4exp.cpp`, the architecture and hyper-parameter registration, and
the CPU and GGUF k-quant speed and memory numbers those produce on a `qwen4exp`
checkpoint.

For every other path, including CPU and GGUF k-quant floors generally, the oracle
is [`llama-cpp`](llama-cpp.md) at its own stock pin. Where vLLM or vLLM-Omni
implements the behavior, that is the reference and this is not, exactly as
`AGENTS.md` section "When vLLM has no implementation" requires.

## The PRIOR pin, `035e2273`, verified rather than relayed (superseded 2026-12-09)

Everything in this section and the next two describes the pin this record held
from 2026-08-27 to 2026-12-09. It is kept because its argument for recording an
object id rather than a branch name is still the reason the pin below is a
40-character SHA. The current pin, and the measurement that moved it, are in
[Why the pin stayed at `035e2273`, and why it moved](#why-the-pin-stayed-at-035e2273-and-why-it-moved).

Measured on 27 August 2026 from refs and objects, never from a working tree. The
developer's local llama.cpp checkout is dirty and was deliberately not read. Every
command below ran against a fresh bare repository in a scratch directory whose
only remote is `https://github.com/ggml-org/llama.cpp`.

| Claim | Command | Result |
|---|---|---|
| the PR's live head | `git ls-remote origin 'refs/pull/27742/*'` | `6c5afc86ae84448ae4d744e357017e2c490ad9c3` at `refs/pull/27742/head` |
| the pinned object still exists | `git fetch --depth 1 origin 035e2273...` | rc=0, the object is servable |
| the PR is unmerged | `git merge-base --is-ancestor 035e2273... origin/master` | **rc=1** |
| the live head is unmerged too | `git merge-base --is-ancestor 6c5afc86... origin/master` | **rc=1** |
| no released llama.cpp has it | `git grep -il qwen4exp b10451` | **rc=1**, nothing tree-wide |
| that grep is not itself broken | the same grep for `qwen3vl` at `b10451` | rc=0, three or more files |
| the converter is present at the pin | `git cat-file -e 035e2273...:conversion/qwen4exp.py` | rc=0, 11037 bytes |

`origin/master` was `d7a2074112d27649303fa107eb8c94db1ee435f3` when those ran, and
`b10451` resolved to `10bf611e533d81f739128304991c5e133c6aebd8`, which is the
`llama-cpp` pin.

The `b10451` line is the reason this record exists at all. The released tag this
project pins as its llama.cpp floor cannot name the architecture, so the floor
oracle has nothing to say about this model, and a second scoped record is the only
honest way to have a llama.cpp denominator here.

## #2060 was STALE AT BIRTH, which is why a pin is a SHA (2026-08-27; superseded)

[#2060](https://github.com/mudler/vllm.cpp/issues/2060) names `035e2273` as the
head of #27742. It was not. `035e2273` had stopped being the head almost four
hours before the issue was written. Measured from the forge rather than recalled:

| Fact | Command | Result |
|---|---|---|
| when #2060 was created | `gh issue view 2060 --json createdAt` | `2026-08-27T07:53:09Z` |
| when `6c5afc86` was committed | `gh api repos/ggml-org/llama.cpp/commits/6c5afc86 --jq .commit.committer.date` | `2026-08-27T03:58:12Z` |
| when `035e2273` was committed | `gh api repos/ggml-org/llama.cpp/commits/035e2273 --jq .commit.committer.date` | `2026-08-26T15:09:53Z` |

The branch reached `6c5afc86` **3 h 55 m before #2060 existed**, and it had not
moved by the time this was written: `gh api repos/ggml-org/llama.cpp/pulls/27742
--jq .head.sha` returned `6c5afc86...`, open and unmerged. Nothing drifted while
the issue sat.
The issue was written against a SHA that was read at some earlier moment, and by
the time it was filed that SHA was thirteen commits behind. Nothing in this
section has been re-checked against the forge since; the pin below is no longer
that PR head in any case.

The 12 h 48 m that separates the last two rows above is the span between the two
COMMITS. It says nothing about how long the issue waited.

A head that was already wrong when somebody wrote it down is a stronger argument
for a recorded object id than a head that moves afterwards. A moving head is at
least visible: you fetch, you see a new object, you decide what to do. A stale
transcription is invisible, and every measurement taken against the name
`#27742` inherits the error without a signal. The pin below is a 40-character
object id for that reason.

The gap between the two objects is a clean fast-forward, measured and not
assumed: `git merge-base --is-ancestor 035e2273... 6c5afc86...` returns rc=0, and
`git log 6c5afc86...035e2273...` is empty, so nothing was force-pushed away and
the pinned object is still on the branch.

The thirteen commits, oldest first:

```
cfbdc0a llama: save and restore the qwen4exp indexer KV cache
d22d2be llama: make the qwen4exp PLE n-gram history per context and serialise it
d4a943f qwen4exp: tidy comments and simplify image token read
0ac4b18 qwen4exp: support a quantized KV cache in the QSA attention path
c52ed2a llama: give qwen4exp a large-graph node budget
6a69a0c qwen4exp: drop an unused variable that breaks -Werror builds
ef9fa1b quantize: dequantize and quantize large tensors in row bands
5674c73 llama: segment the qwen4exp fused QKV for tensor split
24ea62d llama: fix the qwen4exp PLE history seq_rm(-1) iterator invalidation and the fatal-warning build
0b19188 qwen4exp: include llama-impl.h explicitly for llama_mul_mat_hadamard
213df58 convert: fix the qwen4exp lint and type-check failures
fbe1773 llama: give the qwen4exp indexer cache its own tensor names
6c5afc8 qwen4exp: double the Q split granularity for tensor parallelism
```

Those are subjects, not diffs, and one of them overstates: `24ea62d` ends "and
the fatal-warning build" while its diff carries no such hunk. What that commit
actually changes, and why the count of `-Werror` fixes below is one rather than
two, is measured in [Why the pin stayed at `035e2273`, and why it moved](#why-the-pin-stayed-at-035e2273-and-why-it-moved).

Read this section before quoting a number. A measurement taken against "the PR"
with no head SHA is not reproducible, and at thirteen commits in under thirteen
hours the name `#27742` on its own identifies nothing. The same rule now applies
to the name "qwen4exp master": the pin below is the only identifier.

## Why the pin stayed at `035e2273`, and why it moved

The build evidence was measured at `035e2273`. That is the whole reason. The
`git archive`, the 247 translation units, the 228 `qwen4exp` strings in
`libllama.so` and the recorded `mem_size` warning all describe that object, in
[the build evidence file](../../docs/bench-evidence/oracle-llamacpp-qwen4exp-pr27742-build-20260827.md).
A pin whose evidence was measured at another revision is not a pin. It is a
number beside a paragraph that measured something else.

Say plainly what is NOT the reason, because the next reader will want to advance
this pin and needs the real cost. Advancing to `6c5afc86` breaks no anchor in
this tree. Each row below was measured on 27 August 2026:

| Checked | Result |
|---|---|
| the three `conversion/qwen.py` anchors in [`../specs/qwen4-exp-flash-next.md`](../specs/qwen4-exp-flash-next.md) (`:365`, `:387-388`, `:438`) | they resolve at stock `b10451`, which that spec states itself, so no head of #27742 can stale them |
| `conversion/qwen.py` across the two revisions | BYTE-IDENTICAL, blob `cdba8a63e9c919232e2ec80e88b01afec7967dc4` at both |
| `conversion/qwen4exp.py:19`, the class declaration that spec reads at the PR | `class Qwen4ExpTextModel(_Qwen35MRopeMixin, _LinearAttentionVReorderBase)` at both revisions |
| `modify_tensors` carries no `hc_norm` branch | true at both: `hc_norm` does not occur anywhere in that file at either revision |
| `fbe1773` and `5674c73`, which touch tensor naming and the QKV layout | `src/` files only, and no anchor in this tree cites `src/` |

Advancing would also GAIN one `-Werror` build fix, `6a69a0c`, which removes the
exact `mem_size` warning this pin's build evidence records. `24ea62d` is not a
second one, although its subject says "and the fatal-warning build". Measured in
a fresh bare clone of `ggml-org/llama.cpp` rather than read off that subject, its
diff at this revision touches one file, `src/llama-memory-hybrid-idx.cpp`, in two
hunks: an iterator-invalidation repair in `ple_hist_rm`, and the `n_toks` bound in
`ple_hist_state_read` tightened from the literal `64` to `LLAMA_MAX_PLE_NGRAM - 1`.
The `mem_size` line was already gone by then, three commits earlier:
`git show <rev>:src/models/qwen4exp.cpp | grep -c mem_size` returns 1 at
`6a69a0c~1` and 0 at `6a69a0c`.

So the hold was a choice to keep the pin and its evidence pointing at one object.
It was not a claim that advancing was unsafe. **The pin moved on 2026-12-09**, in a
change that re-measured the build and the run at the new object
([the new evidence](../../docs/bench-evidence/oracle-llamacpp-qwen4exp-8e821c7-20261209.md)),
and this section's reason for `035e2273` went away with the old evidence.

The move was forced rather than taken for freshness. `035e2273` cannot load any
complete local Qwen4 artifact: the GGUF declares `tokenizer.ggml.pre = qwen4` and
that pin knows only `qwen35`, so it aborts with `unknown pre-tokenizer type:
'qwen4'`, and the file stores the fused `blk.0.hc_attn_down_inject.weight` where
the pin wants the separate `hc_attn_down.weight`. A pin that cannot open the
artifact is not a denominator for it, whatever its evidence says.

The new pin is `8e821c7292c94a291e9b8e8ae4b4bf0debcb0e5b`, a master commit whose
tree carries both repairs. It was resolved from the developer's LOCAL object
database, not fetched: the commit and its whole tree are present, `git status
--porcelain` in a detached worktree of it is empty, and `74e7f4465` (`model:
qwen4`, #33626) is an ancestor. The exact SHA is in the record because
`origin/master` is a moving ref and would identify nothing tomorrow.

## Gateability

### At the current pin, `8e821c7` (2026-12-09, CPU)

| Half | Result |
|---|---|
| BUILDS | **yes**, from the local object database: a detached worktree at the exact SHA with `git status --porcelain` 0 bytes, CPU Release `-DLLAMA_CURL=OFF -DGGML_NATIVE=ON -j 8`, and the four binaries' sha256 recorded |
| RUNS | **yes**: `llama-completion` loaded `Qwen4-35B-A3B-APEX-I-Quality.gguf` (33,790.0 MiB, sha256 `9e69a092…4c06638`) and greedily generated 16 coherent tokens: `The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome.` |
| MEASURES | no: no timing claim, one prompt, one repetition, 32 threads |

That is `gateable = yes` at the new pin, and the run half is recorded rather
than assumed: the artifact loaded with no pre-tokenizer and no missing-tensor
error, and the text is coherent. The file's MTP tail (`blk.40`) is reported
unused by llama.cpp, and vllm.cpp subtracts the same tail
(`num_hidden_layers = block_count - nextn_predict_layers`), so both sides run the
same 40-layer text model. Full recipe and binary hashes:
[the build/run evidence](../../docs/bench-evidence/oracle-llamacpp-qwen4exp-8e821c7-20261209.md).

**The GB10 arm was NOT re-measured at the move, and the re-measure is OWED
(2026-12-14).** The 29 August CUDA rows below were MEASURED at the prior pin
`035e2273` on the 2026-08-27 `rc run -d dgx:gpu0` lease, and they stay labelled
that way, kept as history. The two pins differ materially in the qwen4exp
paths, measured against a local object database that carries both:
`src/models/qwen4exp.cpp` differs by 862 insertions / 529 deletions, including
the fused `hc_attn_down_inject` tensor read that replaced the separate
`hc_attn_down` read; `conversion/qwen4exp.py` differs by 162 insertions / 127 deletions,
including MTP export support and additional registered architecture classes;
and `035e2273` is not an ancestor of `8e821c72`, because the PR branch was
squashed away upstream, so the objects share no history. A binary built by the
(in-tree, re-pinned) `scripts/qwen4exp-llamacpp-build-cuda.sh` at `8e821c72`
is therefore not the binary [the ladder-arm evidence
file](../../docs/bench-evidence/qwen4exp-llamacpp-ladder-arm-20260829.md)
describes. `dgx:gpu0` is not reachable from the host that repaired the scripts,
so the GB10 re-measure of BOTH arm halves, build and run, at `8e821c72` is owed
to run under an `rc` lease on `dgx:gpu0` when one is next available, recorded in
[`ISSUE-LOCAL-01M9T9YF9AER0X55K5FY18Y84P`](../issues/MODEL-MM-QWEN4-EXP/ISSUE-LOCAL-01M9T9YF9AER0X55K5FY18Y84P.md).
The refresh also covers `scripts/qwen4exp-llamacpp-ladder.sh`, whose display
strings (lines 6, 589, 708) still name `035e2273` and stay as they are until
the re-measure, because updating them now would stamp an unmeasured pin.
Until it lands, no number from the CUDA column of the table below is evidence
about the current pin. The HIP column is in the same position: measured at
`035e2273`, not re-measured at the move, and part of the history below.

Everything below this line was measured at the PRIOR pin `035e2273` and is kept
as history.

**Both halves had been attempted on every arm the gate used at `035e2273`, and the
build half is measured on CUDA and on HIP as well as on CPU.** The 27 August
record below stands as the CPU-only measurement; the 29 August rows are the GB10
arm; the 13 September rows are the `gfx1151` arm.

| Half | 27 Aug, CPU, x86_64 dev host | 29 Aug, CUDA, `dgx:gpu0` GB10 | 13 Sep, HIP, `strix:gpu0` gfx1151 |
|---|---|---|---|
| BUILDS | yes, fresh `git archive`, 247 translation units, 228 `qwen4exp` strings in `libllama.so` | **yes**, fresh `--depth 1` fetch by SHA into an empty directory, `git rev-parse HEAD` asserted equal to the pin, `git status --porcelain` **0 bytes**, `nvcc` 13.0.88, 142 `.cu.o` and **142 `sm_121a`** cubins with 142 objects scanned, 68 `qwen4exp` strings in `libllama.so` | **yes, unpatched**, same fetch-by-SHA and same two assertions, ROCm 7.2.4 / HIP `7.2.53211`, `-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151`, **270** `gfx1151` strings in `libggml-hip.so`, 76 `qwen4exp` strings in `libllama.so`, `ldd` resolving `libamdhip64.so.7` |
| RUNS | not attempted, no artifact | **yes**: `llama-server` loaded `Qwen3.8-Flash-Next-UD-IQ1_S` and answered `/v1/completions` with 64 coherent greedy tokens | **yes**: same artifact, `/health` in 40 s from a LOCAL copy, `/v1/completions` answered " Paris.", and **31 `llama-bench` processes across four leases with 0 failures** |
| MEASURES | no | no number worth quoting, by that record's own statement | **yes — the first quotable figure from this oracle**, `25.877 tok/s`, median of 12 legs, spread 1.734% |

Configure prints `Replacing 121 in CMAKE_CUDA_ARCHITECTURES with 121a`, and the
cubin histogram independently agrees: every one of the 142 ELF names in
`cubin.log` reads `sm_121a`, none reads `sm_121`. A recipe that asks for `121`
therefore gets the architecture-specific `sm_121a` the GB10 wants, and the
artifact says so as well as the configure log. An earlier draft of this record
transcribed the histogram as `sm_121`, which made the strongest of the two legs
say nothing. The CUDA build recipe, the binary hashes and the identity chain are in
[the ladder-arm evidence file](../../docs/bench-evidence/qwen4exp-llamacpp-ladder-arm-20260829.md).

**The artifact that blocked the run half is no longer the blocker.** On
27 August `UD-IQ1_S` held 3.3 GiB of 67.56 GiB and its shard 1 was a 10 MiB
fragment. All seven `unsloth/Qwen3.8-Flash-Next-GGUF` quants are now staged
complete, and `UD-IQ1_S` has its first LOCAL sha256, three shards for three
against the values the spec records from the Hub. The 10,946,624-byte first
shard is the split boundary and not a fragment: every one of the seven arms has
one of exactly that size, with a different hash, and each arm's shards sum to
the published total.

**A lease cannot reach the staged quants where they are staged**, and that is
measured rather than assumed. `/workspace` inside an `rc` job is
`//192.168.68.102/Data[/rc]`, the `rc/` SUBFOLDER of the share;
`/mnt/nas_share/checkpoints` is a SIBLING of `rc/`, and inside the job
`/mnt/nas_share` does not exist and `/workspace/..` is `/`. `UD-IQ1_S` was
therefore copied to `/workspace/q4exp-bench/UD-IQ1_S/`. `orin` sees neither
path.

**At `035e2273`, `gateable = yes` as of 29 August 2026.** The run half is recorded rather than
assumed. `llama-server` at `035e2273` loaded the staged `UD-IQ1_S` GGUF on
`dgx:gpu0` with `-ngl 99`, answered `/health` after 990 s, and returned 64
tokens to `/v1/completions` that begin " Paris." for the prompt "The capital of
France is". `/props` reports `"build_info":"b1-035e227"` and
`"model_ftype":"IQ1_S - 1.5625 bpw"`, so the server that answered is provably
the binary built at the pinned object. [#2060](https://github.com/mudler/vllm.cpp/issues/2060)
is discharged. The flag in the pin block now rests on the `8e821c7` measurement
above, not on this paragraph.

**Gateable is not measured.** The flag says the oracle runs. It says nothing
about any number, and this run deliberately produced none worth quoting: one
prompt, one repetition, five prompt tokens, a 4,096-token context, one slot, no
clock window and no contention control. Do not promote a timing out of that
evidence file.

**That sentence still governs the 29 August CUDA evidence file, and it no longer
governs this oracle as a whole.** A denominator WAS taken on `gfx1151` on
13 September 2026 — 12 legs of `llama-bench -p 0 -n 64 -ngl 99 -r 3`, a 6-leg
predecessor population in a separate lease agreeing to 0.743%, every binary
sha256 asserted before it ran, and the tensor placement read out of the loader
rather than assumed — in
[the gfx1151 denominator file](../../docs/bench-evidence/qwen4exp-llamacpp-denominator-gfx1151-20260913.md).
Two things that record carries are load-bearing for anyone reaching for it.
**Its SM-clock window does not meet the 5% ceiling** (39.1% pooled), because a
lease cannot pin an AMD clock and the window is not decode-only, so a delta
below about 10% is not established by that figure alone. And **`-ngl 99` on this
board leaves 27,465.95 MiB of weights in a CPU buffer while reporting
`49/49 layers offloaded`**; forcing full `ROCm0` residency with `-ot .*=ROCm0`
was measured at 1.95 tok/s, 13x slower, so the hybrid split is this oracle's
production configuration on `gfx1151` and not a fallback to be corrected.

**A number from this oracle is still not a RATIO.** `MODEL-MM-QWEN4-EXP` has no
declared token-exact gate on ROCm. **The clause that followed used to read "and no
primary oracle that could define one", and it is FALSE.** vLLM implements
`qwen4_exp` in full at the active parity pin `e126687a9a` — `vllm/models/qwen4_exp/`,
both an `nvidia/` and an `amd/` backend, with `Qwen4ExpForConditionalGeneration`
registered at `vllm/model_executor/models/registry.py:580` — and the row's spec
reconciled onto it on 2026-09-01
([`../specs/qwen4-exp-flash-next.md`](../specs/qwen4-exp-flash-next.md) `:85`).
The primary oracle can define token-exact; what it has not done on this fleet is
RUN, for the three reasons the owning issue now names. The gap is owned by
[`ISSUE-LOCAL-01M2D6MV5RNSSM2GZVZKCZA4EG`](../issues/MODEL-MM-QWEN4-EXP/ISSUE-LOCAL-01M2D6MV5RNSSM2GZVZKCZA4EG.md). Every llama.cpp floor in this tree is still owed by
[#1003](https://github.com/mudler/vllm.cpp/issues/1003), and the
`MODEL-MM-QWEN4-EXP` ladder itself has not run.

**A third fidelity fact, from the run.** `/props` reports
`"modalities":{"vision":false,"video":false,"audio":false}`: this denominator
serves TEXT ONLY, and `MODEL-MM-QWEN4-EXP` is a multimodal port whose scope
includes the image and video path. An arm that runs a vision tower does strictly
more work per request. State which side ran what, or the ratio measures a
configuration difference.

**The harness that will use this oracle is
`scripts/qwen4exp-llamacpp-ladder.sh`**, with
`tests/scripts/test_qwen4exp_llamacpp_ladder.py` as its proof. It walks the
published online-serving grid (c = 1, 2, 4, 8, 16, 32 at 1,024 in / 128 out,
three repetitions) and issues every timed request through the pinned
`vllm bench serve` with the flag sequence
`online_gate.build_client_command` builds — asserted against it, warmups and
per-leg corpus partitions included — so both arms are measured by one instrument.
The build and the decode proof are `scripts/qwen4exp-llamacpp-build-cuda.sh` and
`scripts/qwen4exp-llamacpp-decode-proof.sh`, in the tree rather than beside their
own output.

**One thing `035e2273` does NOT print, and a harness must not assume.**
`llama-server` at `035e2273` reports no KV cache size: the decode proof's server
log is the complete unfiltered output and carries no `KV self size` line, no
`llama_kv_cache:` sizing line and no allocation summary, and `/props` carries no
KV bytes. The ladder therefore refuses to run until a `KV_BYTES_PER_TOKEN`
measured on a leased load is supplied
([#2261](https://github.com/mudler/vllm.cpp/issues/2261)). A guard that defaults
that term to zero is not a guard on this oracle.

### What this section said on 27 August, and why it no longer does

Recorded as history, in the past tense, because it is superseded. On 27 August
2026 this record read `gateable = no`. Both halves had been attempted and only
one had a result: the CPU-only build at `035e2273` succeeded from a fresh
`git archive`, per the tree-assertion rule in [`llama-cpp.md`](llama-cpp.md),
with its recipe and binary hash in
[the 27 August build evidence file](../../docs/bench-evidence/oracle-llamacpp-qwen4exp-pr27742-build-20260827.md);
the RUN half had no artifact to attempt, because `UD-IQ1_S` held 3.3 GiB of
67.56 GiB with a 10 MiB first shard and loading a truncated shard measures a
truncated file rather than an oracle.

That paragraph used to stand here in the present tense — "the flag says `no`,
and it keeps saying `no` until somebody records a load and a generation" — about
forty lines below a heading that already read `gateable = yes`. Somebody has
since recorded that load and that generation, on 29 August, in the rows above.
The reasoning was right and is kept: a build is not a run, and
`llama-model.cpp` compiling proves the architecture is declared rather than that
its graph produces coherent text. Only the verdict changed.

## The fidelity fact every comparison against this oracle must carry

Recorded against the #27742 head. It has NOT been re-measured at `8e821c7`, so
re-check it before reporting a long-context ratio at the new pin.

#27742 is **mask-only**. ggml-org/llama.cpp#27739 records, with the mechanism
named, that a sparse mask over a dense cache costs what dense attention costs
under CUDA flash attention. `flash_attn_mask_to_KV_max` scans backwards and stops
at the first tile that is not all `-inf`, so a mask that keeps any late key pays
for the whole dense prefix ahead of it.

This bears on how a benchmark is REPORTED, not on whether it runs. At long context
a decode-speed win over this denominator is partly an artifact of their mask
approach and not purely our gather's merit. The short-context and
high-concurrency comparisons are unaffected. State which side ran what, exactly as
[`llama-cpp.md`](llama-cpp.md) already requires for the `blk.64` tensors that pin
silently ignores. Otherwise the ratio measures a configuration difference and reads
as a performance one.

## Pin

```oracle-pin
id = llama-cpp-qwen4exp
role = secondary
upstream = https://github.com/ggml-org/llama.cpp
scope = the qwen4exp architecture, its GGUF conversion, its graph, and the CPU and GGUF k-quant floors on a qwen4exp checkpoint, which no released llama.cpp defines
pin = 8e821c7292c94a291e9b8e8ae4b4bf0debcb0e5b
pin_label = master-8e821c7
pinned_on = 2026-12-09
gateable = yes
evidence = docs/bench-evidence/oracle-llamacpp-qwen4exp-8e821c7-20261209.md
```
