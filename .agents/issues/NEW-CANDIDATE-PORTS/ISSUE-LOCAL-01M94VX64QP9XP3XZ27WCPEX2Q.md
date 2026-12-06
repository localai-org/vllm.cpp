ID: ISSUE-LOCAL-01M94VX64QP9XP3XZ27WCPEX2Q
Title: FLINT v1.1: split-GGUF loader acceptance and the llama-cpp-flint-v11 oracle pin
Row: NEW-CANDIDATE-PORTS
State: CLOSED
Kind: task
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-06
Updated: 2026-12-06
Closed: 2026-12-06

## Problem

The published unsloth-flint-v1.1-GGUF BF16 container is a 3-shard split whose shard 1 is metadata-only (0 tensors, 57 KVs; all 779 tensors in shards 2/3) and whose hparams differ from the v1.0 container the flint-gguf-arm row gated (expert_shared_count=2, 44-sliding/5-full schedule). The loader's split merge and the flint arch arm were never proven on that layout, and the lane had no pinned oracle: llama.cpp master tip 2ed8d0971 loads the container cleanly, the v1.0 pin (1b44e3077) predates it. Also owed: oracle greedy goldens for the future CPU token gate.

## Resolution

2026-12-06: loader acceptance measured GREEN on the published container. tests/vllm/models/test_flint_v11_split_gguf.cpp 123 assertions pass through GgufFile::Open + FlintHfConfigFromGguf + ParseFlintParams (57 KVs / 779 tensors merged from the metadata-only-shard-1 3-shard split). Oracle pinned: .agents/oracles/llama-cpp-flint-v11.md (2ed8d0971, gateable=yes for metadata+load, evidence docs/bench-evidence/flint-v11-oracle-load-20261206/report.md; check-oracle-pins.py green). Goldens captured: /tmp/flint-v11-lane/goldens/goldens-v11.json (4 prompts, temp 0, seed 42). Weight-level token gate stays owed to the CPU port wave.
