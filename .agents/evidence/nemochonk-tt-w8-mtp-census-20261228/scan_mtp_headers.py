#!/usr/bin/env python3
"""Read-only safetensors HEADER scan of the pinned NemoChonk checkpoint's MTP
tensors (the W8 spec-author census, 2026-12-28).

No tensor VALUES are read: the safetensors container stores an 8-byte
little-endian u64 header length at offset 0 followed by a JSON header mapping
tensor name -> dtype/shape/data_offsets. This script reads only that header on
each of the four shards and prints every name matching ^mtp.

Checkpoint: the W0/W5/W7-pinned artifact
/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview
(rev 9cd610c3f4de49ebdaed5ca745acee74757713d6).
"""

import json
import struct

BASE = "/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview"
SHARDS = [f"{BASE}/consolidated-{i:05d}-of-00004.safetensors" for i in (1, 2, 3, 4)]


def main() -> None:
    rows = []
    for path in SHARDS:
        with open(path, "rb") as f:
            length = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(length))
        for name, entry in header.items():
            if name.startswith("mtp"):
                rows.append((name, entry["dtype"], entry["shape"]))

    experts = [r for r in rows if ".experts." in r[0]]
    other = [r for r in rows if ".experts." not in r[0]]
    print(f"total mtp tensors: {len(rows)}")
    print(f"  experts (.experts.): {len(experts)}")
    print(f"  other: {len(other)}")
    print()
    print("=== the non-expert inventory (all names, dtype, shape) ===")
    for name, dtype, shape in sorted(other):
        print(f"{name:58s} {dtype:8s} {shape}")
    print()
    print("=== the expert inventory, summarized ===")
    shapes = {}
    for _, dtype, shape in experts:
        key = f"{dtype} {shape}"
        shapes[key] = shapes.get(key, 0) + 1
    for key, count in sorted(shapes.items()):
        print(f"{key:28s} x {count}")
    first = sorted(name for name, _, _ in experts)[0]
    last = sorted(name for name, _, _ in experts)[-1]
    print(f"first expert name: {first}")
    print(f"last expert name:  {last}")


if __name__ == "__main__":
    main()
