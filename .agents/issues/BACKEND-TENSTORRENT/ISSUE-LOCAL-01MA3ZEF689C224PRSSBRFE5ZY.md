ID: ISSUE-LOCAL-01MA3ZEF689C224PRSSBRFE5ZY
Title: Advance the tt-metal pin to 9cca6a3e89
Row: BACKEND-TENSTORRENT
State: OPEN
Kind: chore
GitHub: -
Mirror: PENDING
Availability: FULL
Created: 2026-12-18
Updated: 2026-12-18
Closed: -

## Problem

Advance the frozen tt-metal pin from bfd2468bf19 to 9cca6a3e893 (731 upstream commits, SFPI 8.4.0 -> 8.6.0, tt-umd v0.9.17-129 -> v0.9.19-6) and re-gate the TT backend on the new stack. Evidence: .agents/evidence/tt-metal-pin-advance-20261218.md. The row branch row/BACKEND-TENSTORRENT-ttmetal-advance exists for it: it adapts vllm.cpp to the 9cca6a3e893 APIs (MeshDevice::mesh_command_queue() -> explicit uint8_t cq_id) and re-records the Qwen3.5-0.8B TT anchor pairs on the new pin. Pin branch vllm-cpp-pin/20261218 in /tmp/ttmetal-freshen-20261218/src carries the local portability patches; nothing is pushed. Owed: developer ratification of the anchor re-record before the pin swap.

## Resolution

-
