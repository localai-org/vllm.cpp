#!/usr/bin/env python3
"""W7 census verification: enumerate the NemoChonk checkpoint's DSA-block tensors.

Read-only safetensors header scan. The safetensors format stores an 8-byte
little-endian u64 header length at offset 0, followed by a JSON header whose
keys are tensor names and whose values carry dtype/shape/data_offsets.
No tensor VALUES are read; only headers.

Output:
  - every tensor under a DSA sublayer's `attention.` prefix, grouped by
    sublayer, with dtype+shape+nbytes
  - the per-class counts compared against the W0 census fixture
Run: python3 /tmp/nk-w7-logs/scan_dsa_headers.py
"""
import json
import os
import struct
import sys
from collections import Counter, defaultdict

CKPT = "/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview"
SHARDS = [f"consolidated-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
FIXTURE = "/tmp/nk-w7/tests/fixtures/nemochonk/params.json"


def read_header(path):
    with open(path, "rb") as fh:
        (hlen,) = struct.unpack("<Q", fh.read(8))
        return json.loads(fh.read(hlen))


def dsa_sublayers(params):
    pattern = params["hybrid_layer_pattern"]
    # Megatron sublayers; `*` marks a DSA (sparse MQA + indexer) sublayer.
    return [i for i, c in enumerate(pattern) if c == "*"], pattern


def main():
    with open(os.path.join(CKPT, "params.json")) as fh:
        params = json.load(fh)
    idx_dsa, pattern = dsa_sublayers(params)
    print(f"hybrid_layer_pattern: {pattern}")
    print(f"DSA sublayers (megatron indices): {idx_dsa}")
    print(f"count: {len(idx_dsa)}")

    tensors = {}  # name -> (dtype, shape, nbytes, shard)
    total = 0
    for shard in SHARDS:
        hdr = read_header(os.path.join(CKPT, shard))
        meta = hdr.pop("__metadata__", None)
        for name, info in hdr.items():
            shape = info["shape"]
            dt = info["dtype"]
            s, e = info["data_offsets"]
            tensors[name] = (dt, shape, e - s, shard)
            total += 1
    print(f"\ntotal tensors across shards: {total}")

    dsa_attn = defaultdict(list)
    other_prefix = Counter()
    for name, (dt, shape, nb, shard) in sorted(tensors.items()):
        parts = name.split(".")
        if parts[0] == "layers" and len(parts) > 2 and parts[1].isdigit():
            sub = int(parts[1])
            rest = ".".join(parts[2:])
            if sub in idx_dsa:
                if rest.startswith("attention."):
                    dsa_attn[sub].append((rest, dt, shape, nb))
                    continue
                other_prefix[f"layers.{sub}.{rest.split('.')[0]}"] += 1

    print("\n=== DSA sublayer attention tensors (per sublayer) ===")
    grand = 0
    for sub in sorted(dsa_attn):
        entries = dsa_attn[sub]
        grand += len(entries)
        print(f"\n-- sublayer {sub} ({len(entries)} tensors) --")
        for rest, dt, shape, nb in entries:
            print(f"  {rest:55s} {dt:8s} {str(shape):22s} {nb:>12,} B")
    print(f"\nDSA attention tensor total: {grand}")
    print(f"non-attention tensors on DSA sublayers: {dict(other_prefix)}")

    # Compare against the W0 census expectations (committed fixture).
    try:
        with open(FIXTURE) as fh:
            fx = json.load(fh)
        fx_pattern = fx["hybrid_layer_pattern"]
        fx_dsa = [i for i, c in enumerate(fx_pattern) if c == "*"]
        print(f"\nfixture pattern DSA sublayers: {fx_dsa}")
        print(f"fixture == checkpoint params.json: {fx_pattern == pattern}")
    except OSError as exc:
        print(f"\nfixture read failed: {exc}")

    # W0 census expectations from nemochonk-nano-w0-config-and-census.md:
    # DSA indexer 64, DSA-only qscale 32.
    indexer = [n for n in tensors if ".attention.indexer." in n]
    indexer_qscale = [n for n in indexer if n.endswith(".qscale_weight")]
    nonindex_attn = [n for n in tensors
                     if ".attention." in n and ".attention.indexer." not in n
                     and n.split(".")[1].isdigit() and int(n.split(".")[1]) in idx_dsa]
    print(f"\nattention.indexer.* tensors: {len(indexer)} (W0 census: 64)")
    print(f"indexer qscale sidecars: {len(indexer_qscale)} (W0 census: 32)")
    print(f"non-indexer DSA attention tensors: {len(nonindex_attn)}")
    for n in sorted(nonindex_attn)[:40]:
        dt, shape, nb, _ = tensors[n]
        print(f"  {n:64s} {dt:8s} {str(shape):22s} {nb:>12,} B")


if __name__ == "__main__":
    sys.exit(main())
