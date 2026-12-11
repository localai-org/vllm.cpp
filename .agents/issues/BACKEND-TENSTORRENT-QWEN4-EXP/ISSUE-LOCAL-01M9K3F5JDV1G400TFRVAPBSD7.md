ID: ISSUE-LOCAL-01M9K3F5JDV1G400TFRVAPBSD7
Title: W6 Qwen4 TT harness sizes the paged KV cache for K only, so the V scatter corrupts the host heap
Row: BACKEND-TENSTORRENT-QWEN4-EXP
State: CLOSED
Kind: bug
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-11
Updated: 2026-12-11
Closed: 2026-12-11

## Problem

tests/vllm/models/test_qwen4_exp_tt_w6.cpp allocated one K region (n_blocks*kBlock*Hkv*Dh uint16) for the fused [num_blocks, K|V, block_size, Hkv, Dh] cache that dense_attn::KvSlice slices, while the engine sizes the same group through FullAttentionSpec (2x for K+V). vt::tenstorrent::ReshapeAndCacheKernel's V memcpy therefore wrote a whole page past the host vector: ASan reported a 1024-byte heap-buffer-overflow at tenstorrent_paged.cpp:1117, 0 bytes after a 49152-byte region allocated at test_qwen4_exp_tt_w6.cpp:267. The release build aborted later with SIGSEGV in free() (invalid pointer) inside a HostTensor destructor, after boundary 3 of the DRAM probe. Fix: allocate the two regions and set page_size_bytes to the full K+V page.

## Resolution

2026-12-11: tests/vllm/models/test_qwen4_exp_tt_w6.cpp now allocates 2*kBlock*Hkv*Dh uint16 per block and sets page_size_bytes to the full K+V page. ASan: the 1024-byte heap-buffer-overflow at tenstorrent_paged.cpp:1117 is gone and the memory-peak case completes (42 boundaries, peak 6.320 GiB used, 25.512 GiB headroom); the release build completes with no SIGSEGV. The full 41-layer TT-vs-CPU forward completes and the first token matches (id 760).
