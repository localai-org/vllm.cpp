#!/usr/bin/env python3
"""W9 stage-4 fixture extraction from the capture dump.

The capture dump (written by the scratch hook in nemochonk_forward.cpp) is a
sequence of records, one per DSA-mixer call in forward order:

  u64 tokens, u64 head_size, tokens*head_size f32 K rows,
  tokens*head_size f32 V rows, tokens*(2*h + (h/128)*8) u8 fork rows

This tool lists the records and extracts a subset as the stage-4 anchor
fixture (the K+V f32 input bytes the anchor feeds OUR quant and, through the
fork runner, the fork reference).
"""
import argparse
import struct
import sys


def records(dump_path):
    data = open(dump_path, 'rb').read()
    off = 0
    idx = 0
    while off < len(data):
        if off + 16 > len(data):
            print(f'trailing {len(data)-off} bytes at record {idx}',
                  file=sys.stderr)
            break
        tokens, hd = struct.unpack_from('<QQ', data, off)
        row_bytes = 2 * hd + (hd // 128) * 8
        rec = 16 + tokens * hd * 4 * 2 + tokens * row_bytes
        if off + rec > len(data):
            print(f'record {idx} truncated', file=sys.stderr)
            break
        yield idx, tokens, hd, off, rec
        off += rec
        idx += 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dump')
    p.add_argument('--list', action='store_true')
    p.add_argument('--take', type=int, nargs='*', default=None,
                   help='record indices to extract')
    p.add_argument('--out', default=None, help='kv.bin output path')
    args = p.parse_args()

    chosen = {}
    for idx, tokens, hd, off, rec in records(args.dump):
        if args.list:
            print(f'record {idx}: tokens={tokens} hd={hd} bytes={rec}')
        if args.take and idx in args.take:
            data = open(args.dump, 'rb').read()[off:off + rec]
            chosen[idx] = (tokens, hd, data)

    if args.take and args.out:
        total = 0
        with open(args.out, 'wb') as f:
            for idx in args.take:
                tokens, hd, data = chosen[idx]
                body = data[16:]
                k_bytes = tokens * hd * 4
                k = body[:k_bytes]
                v = body[k_bytes:2 * k_bytes]
                # per-token K|V pairs: the anchor test reads token t as
                # K=f32[2t*hd .. (2t+1)*hd), V=f32[(2t+1)*hd .. (2t+2)*hd)
                for tok in range(tokens):
                    f.write(k[tok * hd * 4:(tok + 1) * hd * 4])
                    f.write(v[tok * hd * 4:(tok + 1) * hd * 4])
                total += tokens
        print(f'wrote {args.out}: {total} tokens '
              f'({total * 2 * hd} f32) from records {args.take}')


if __name__ == '__main__':
    main()
