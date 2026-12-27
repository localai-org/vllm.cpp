ID: ISSUE-LOCAL-01MAVJ89VQ829K098YWWCE76FS
Title: the NemoChonk dense BF16 arm loads misaligned uint16 on odd safetensors payloads
Row: NEW-CANDIDATE-PORTS
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-27
Updated: 2026-12-27
Closed: 2026-12-27

## Problem

DenseToF32 (nemochonk_weights.cpp:58) reinterpret_casts the safetensors mmap byte pointer to const uint16_t* for the BF16 branch. The safetensors payload starts at 8 + header_len bytes into the file, and the header length is arbitrary - on the synthetic tiny fixture it is 12,407, an ODD base, so EVERY tensor's uint16 load is misaligned. UBSan reports 'load of misaligned address ... for type const short unsigned int' on the very first tok_embeddings load of any build with alignment checks; the W7 stage-1 sanitized run (ASan+UBSan lane) failed on it via the pre-existing W6 tiny deferred-reader case reading attention.q_conv1d.weight. The load is latent UB: it works on this fleet's x86_64/AArch64 but can trap on strict-alignment targets and is wrong under C++ object rules regardless. Found during the W7 DSA stage-1 gates; fixed in the same flow per AGENTS.md.

## Resolution

- 2026-12-27 (found and fixed in the same flow, the W7 stage-1 gates): the
  BF16 branch of `DenseToF32` now reads each uint16 through a 2-byte memcpy
  from the byte pointer instead of a `reinterpret_cast<const uint16_t*>` of
  the mmap data — the compiler lowers it to the same load, so the produced
  f32 values are bit-identical (`test_nemochonk_forward` 25 cases | 59,963
  assertions, 0 failed, unchanged). The sanitizer lane then reruns clean:
  `ctest -R nemochonk_forward` on the `VLLM_CPP_SANITIZE='address,undefined'`
  build with the CI job's env (`VT_POOL_BYPASS=1`,
  `ASAN_OPTIONS=detect_leaks=1:strict_string_checks=1`,
  `UBSAN_OPTIONS=print_stacktrace=1`) — 100% passed, zero findings
  (2026-12-27). Closed by the fix landing.
