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

Advance the frozen tt-metal pin from bfd2468bf19 to 9cca6a3e893 (731 upstream commits, SFPI 8.4.0 -> 8.6.0, tt-umd v0.9.17-129 -> v0.9.19-6) and re-gate the TT backend on the new stack. Evidence: .agents/evidence/tt-metal-pin-advance-20261218/PROCESS.md. The swap branch row/BACKEND-TENSTORRENT-ttmetal-pin-9cca carries the pin swap; the adapt branch row/BACKEND-TENSTORRENT-ttmetal-advance adapted vllm.cpp to the 9cca6a3e893 APIs (MeshDevice::mesh_command_queue() -> explicit uint8_t cq_id) and re-recorded the Qwen3.5-0.8B TT anchor pairs on the new pin. Pin branch vllm-cpp-pin/20261218 in /tmp/ttmetal-freshen-20261218/src carries the local portability patches; nothing is pushed. The anchor re-record was ratified by the developer on 2026-12-18 (see Resolution).

## Resolution

- 2026-12-18: the anchor re-record is ratified by the developer
  (`.agents/evidence/tt-metal-pin-advance-20261218/PROCESS.md`, "Ratified by the
  developer 2026-12-18"), so it is no longer owed. The pin swap is carried by
  row/BACKEND-TENSTORRENT-ttmetal-pin-9cca; the adapt branch
  row/BACKEND-TENSTORRENT-ttmetal-advance held the API adaptation and the
  re-record.
