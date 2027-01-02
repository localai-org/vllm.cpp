#!/usr/bin/env python3
"""W9 stage-4 divergence profile: our arm's cache-row bytes vs the fork's own
reference on the SAME captured real-checkpoint K/V bytes, and the measured
profile of the arms' 2^-23 floor lift vs the fork engine's default 0.0 floor.

Inputs (all in one directory, --dir):
  kv.bin          the fixture input, 16*N tokens x [K f32 (256) | V f32 (256)]
  our-rows.bin    our arm's rows from the C++ probe (floor given by --our-floor)
  fork-*.bin      the fork runner's rows (prefix.fork-rows.bin per floor)
Writes the divergence table to stdout; the stage-4 evidence NOTES records it.

This is an evidence script, not a gate: the gate is the C++ anchor case.
"""
import argparse
import json
import struct


def rows_of(path, tokens):
    data = open(path, 'rb').read()
    assert len(data) == tokens * 528, (path, len(data), tokens * 528)
    return data


def deq_diff(a_path, b_path, tokens):
    a = open(a_path, 'rb').read()
    b = open(b_path, 'rb').read()
    assert len(a) == len(b) == tokens * 512 * 2
    worst = 0.0
    n = 0
    for i in range(tokens * 512):
        xa = struct.unpack('<e' if False else '<H', a[i*2:i*2+2])[0]
        xb = struct.unpack('<H', b[i*2:i*2+2])[0]
        if xa != xb:
            n += 1
            fa = struct.unpack('<f', struct.pack('<I', (xa & 0x8000) << 16 | (xa & 0x7fff) << 13))[0]
            fb = struct.unpack('<f', struct.pack('<I', (xb & 0x8000) << 16 | (xb & 0x7fff) << 13))[0]
            worst = max(worst, abs(fa - fb))
    return n, worst


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', required=True)
    p.add_argument('--tokens', type=int, required=True)
    p.add_argument('--our-floor', type=float, required=True,
                   help='the floor the probe used for our-rows.bin')
    p.add_argument('--fork-floor-arm', required=True,
                   help='prefix of the fork run at the SAME floor as the probe')
    p.add_argument('--fork-floor-default', required=True,
                   help='prefix of the fork run at the engine default 0.0')
    p.add_argument('--json-out', default=None)
    args = p.parse_args()
    d = args.dir
    t = args.tokens
    our = rows_of(f'{d}/our-rows.bin', t)
    fork_arm = rows_of(f'{d}/{args.fork_floor_arm}.fork-rows.bin', t)
    fork_def = rows_of(f'{d}/{args.fork_floor_default}.fork-rows.bin', t)

    def byte_diff(a, b):
        return sum(1 for i in range(len(a)) if a[i] != b[i])

    def scale_slots(row_bytes):
        out = []
        for tok in range(t):
            row = row_bytes[tok*528:(tok+1)*528]
            out.append(struct.unpack('<4f', row[512:528]))
        return out

    our_s = scale_slots(our)
    arm_s = scale_slots(fork_arm)
    def_s = scale_slots(fork_def)
    slots_lifted = sum(1 for a, b in zip(def_s, our_s)
                       for x, y in zip(a, b) if x != y)
    table = {
        'tokens': t,
        'our_floor': args.our_floor,
        'our_vs_fork_same_floor': {
            'byte_diffs': byte_diff(our, fork_arm),
            'scale_slot_diffs': sum(1 for a, b in zip(our_s, arm_s)
                                    for x, y in zip(a, b) if x != y),
            'byte_exact': our == fork_arm,
        },
        'fork_default_floor_vs_arm_floor': {
            'byte_diffs': byte_diff(fork_def, fork_arm),
            'scale_slots_changed': slots_lifted,
            'scale_slot_total': t * 4,
            'rows_whose_scales_all_changed':
                sum(1 for a, b in zip(def_s, our_s)
                    if all(x != y for x, y in zip(a, b))),
        },
    }
    print(json.dumps(table, indent=1))
    if args.json_out:
        open(args.json_out, 'w').write(json.dumps(table, indent=1) + '\n')


if __name__ == '__main__':
    main()
