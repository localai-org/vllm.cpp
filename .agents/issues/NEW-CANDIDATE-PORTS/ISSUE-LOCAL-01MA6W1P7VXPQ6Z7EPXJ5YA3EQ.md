ID: ISSUE-LOCAL-01MA6W1P7VXPQ6Z7EPXJ5YA3EQ
Title: build-test-cpu red: the NemoChonk norm-order control reads past two weight tensors
Row: NEW-CANDIDATE-PORTS
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-19
Updated: 2026-12-19
Closed: 2026-12-19

## Problem

At head 953d77e32 of pull request #3638, CI job build-test-cpu (run 50454078947) aborts test_nemochonk_forward: stl_vector.h reports Assertion '__n < this->size()' failed for a float vector, then test_nemochonk_forward.cpp:994 reports FATAL ERROR: test case CRASHED: SIGABRT in the case "NemoChonk MoE combine latent norm order and shared expert mirror the double path". The read is in the negative control of that test case, not in the product code. tests/vllm/models/test_nemochonk_forward.cpp:1021-1025 normalizes the MoE output, a [tokens, dim] tensor, with the 4-entry routed_expert_norm weight over config.dim columns, so RefRmsNorm reads norm[4..7]. The same statement then passes routed_expert_up_proj, 32 values, to RefLinear as an 8 by 8 matrix, so RefLinear reads up[32..63]. The arm64 lane passes because the two reads are undefined behavior that stays silent without libstdc++ hardening. The product NemoChonkMoeForward reads the norm in bounds and applies it before the up projection, as moe.py:326 and moe.py:450-451 of the Mistral fork at 16916ca8 define. Fix: compute the after-up arm in bounds on a latent as wide as the hidden, where the same norm weight applies on both sides of up and the order is the only difference.

## Resolution

2026-12-19: fixed in this branch. The after-up control at tests/vllm/models/test_nemochonk_forward.cpp now runs on a second tiny config whose expert_latent_dim equals dim. There the same routed_expert_norm weight applies on both sides of the up projection, so the order is the only difference between the two arms. The control compares the product output with up(norm(combine)) and with norm(up(combine)). The product code is unchanged: NemoChonkMoeForward reads the norm in bounds and applies it before the up projection, as moe.py:326 and moe.py:450-451 of the Mistral fork at 16916ca8 define. Evidence on an aarch64 host with GCC 16.2.1, Release, taskset -c 32-127, run from the repository root. Release build with -D_GLIBCXX_ASSERTIONS: before the fix, SIGABRT with the stl_vector.h:1272 assertion '__n < this->size()' failed for a float vector and test_nemochonk_forward.cpp:994 FATAL ERROR: test case CRASHED, 10 of 15 cases run; after, 15 of 15 cases and 58915 of 58915 assertions. VLLM_CPP_SANITIZE=address,undefined lane: before, AddressSanitizer heap-buffer-overflow, READ of size 4, in RefRmsNorm at test_nemochonk_forward.cpp:598 from :1022, 0 bytes after the 16-byte routed_expert_norm allocation; after, 15 of 15 and 58915 of 58915 with no detector output. Normal build: 15 of 15 and 58915 of 58915. test_nemochonk 9 of 9 cases and 178 assertions, test_model_registry 24 of 24 and 1299, test_model_loader_gguf 16 of 16 and 71, in all three builds. Mutation proofs, each restored byte-for-byte: reverting the fix reproduces the SIGABRT and the ASan report. A scratch copy of the product that normalizes after the up projection turns the gate RED with 2 of 15 cases and 85 assertions failing, 24 of them on the square-latent control, where no out-of-bounds read is involved.
