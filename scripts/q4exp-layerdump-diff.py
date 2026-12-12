#!/usr/bin/env python3
"""Join two `VT_Q4EXP_LAYER_DUMP` directories and attribute the error per layer.

WHY THIS EXISTS. `VT_Q4EXP_LAYER_FP` prints summary statistics per tap (L1 norm,
max, eight random projections). Those say THAT two arms differ and roughly how
much, but `rel_proj` is an estimate: it is the worst of eight linear functionals,
not the norm of the difference. `VT_Q4EXP_LAYER_DUMP` writes the tap bytes
themselves, so this tool can compute the exact `rel_rms` at every layer boundary
and split the total into one increment per layer -- which is what separates a
localized defect (one layer jumps) from accumulation (every layer adds a share).

THE JOIN IS EXACT AND REFUSES AMBIGUITY. Every file name carries
`(step, layer, tag, dtype, n)`. Rows are joined on `(step, layer, tag)` and the
two sides must agree on `dtype` and `n`: a join that infers the element width
from the file size is how two dumps of different dtypes compare as garbage
without either side saying so. An empty directory, a duplicate key, and a
truncated file are each a refusal and not an empty table.

THE METRICS, and what each is for:
  rel       sqrt(sum (a-b)^2 / sum a^2) over the whole tensor. The value the
            model-level gates report.
  e_in/e_out  the L2 norm of the difference at the layer's input and output.
  d(e^2)    e_out^2 - e_in^2: this layer's share of the error ENERGY. It is the
            per-layer increment a random walk would hold constant and a
            localized defect would spike. Negative only when the incoming error
            cancels, which is reported as measured, not clamped.
  scale     sqrt(d(e^2)) / ||out||: the increment relative to what the layer
            produced, the fair per-layer relative measure (a layer that
            multiplies the signal by 4 must not be charged for that here).

`--layer-cap X` exits 1 when any layer's `scale` exceeds X, so a spec's per-layer
hard failure is executable rather than prose.
"""
from __future__ import annotations

import argparse
import math
import os
import re
import statistics
import struct
import sys

NAME = re.compile(r"^step(-?\d+)_L([+-]\d+)_(.+)_(bf16|f16|f32)_n(\d+)\.bin$")
WIDTH = {"bf16": 2, "f16": 2, "f32": 4}


class Refused(Exception):
    pass


def parse_dir(path):
    rows = {}
    if not os.path.isdir(path):
        raise Refused("%s is not a directory" % path)
    for name in sorted(os.listdir(path)):
        m = NAME.match(name)
        if not m:
            continue
        step, layer, tag, dtype, n = m.groups()
        key = (int(step), int(layer), tag)
        if key in rows:
            raise Refused("duplicate key %r in %s" % (key, path))
        rows[key] = (dtype, int(n), os.path.join(path, name))
    if not rows:
        raise Refused("%s holds zero dump files. An empty join reads like two "
                      "agreeing arms; it is not one." % path)
    return rows


def f16_to_f32(h):
    s = (h >> 15) & 1
    e = (h >> 10) & 0x1F
    m = h & 0x3FF
    if e == 0:
        val = m * 2.0 ** -24
    elif e == 31:
        val = float("inf") if m == 0 else float("nan")
    else:
        val = (1.0 + m / 1024.0) * 2.0 ** (e - 15)
    return -val if s else val


def read_values(dtype, n, path):
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) != n * WIDTH[dtype]:
        raise Refused("%s is %d bytes, expected %d (%d x %s)"
                      % (path, len(raw), n * WIDTH[dtype], n, dtype))
    if dtype == "f32":
        return struct.unpack("%df" % n, raw)
    u = struct.unpack("%dH" % n, raw)
    if dtype == "f16":
        return [f16_to_f32(h) for h in u]
    # bf16 is the top half of an f32.
    return [struct.unpack("f", struct.pack("I", h << 16))[0] for h in u]


def compare(a, b):
    va = read_values(*a)
    vb = read_values(*b)
    if len(va) != len(vb):
        raise Refused("element count differs")
    sum_a2 = 0.0
    sum_d2 = 0.0
    max_d = 0.0
    for x, y in zip(va, vb):
        sum_a2 += x * x
        dd = x - y
        sum_d2 += dd * dd
        max_d = max(max_d, abs(dd))
    rel = math.sqrt(sum_d2 / sum_a2) if sum_a2 > 0 else float("inf")
    return dict(n=len(va), sum_a2=sum_a2, sum_d2=sum_d2, max_d=max_d, rel=rel,
                e=math.sqrt(sum_d2))


def join(base, other):
    A = parse_dir(base)
    B = parse_dir(other)
    only_a = sorted(set(A) - set(B))
    only_b = sorted(set(B) - set(A))
    if only_a or only_b:
        raise Refused("the two dumps do not cover the same taps: %d only in "
                      "base, %d only in other (e.g. %r / %r)"
                      % (len(only_a), len(only_b), only_a[:2], only_b[:2]))
    for key in A:
        if A[key][0] != B[key][0] or A[key][1] != B[key][1]:
            raise Refused("%r has dtype/n %r vs %r"
                          % (key, A[key][:2], B[key][:2]))
    return A, B


def layer_rows(A, B, stage):
    inputs = {}
    for key in A:
        if key[2] == "in":
            inputs[(key[0], key[1])] = compare(A[key], B[key])
    rows = []
    for key in sorted(A, key=lambda k: (k[0], k[1])):
        if key[2] != stage:
            continue
        r = compare(A[key], B[key])
        e_in = inputs.get((key[0], key[1]), {}).get("e", 0.0)
        sig = math.sqrt(r["sum_a2"])
        inc = r["e"] ** 2 - e_in ** 2
        rows.append(dict(layer=key[1], rel=r["rel"], e_in=e_in, e_out=r["e"],
                         inc=inc, max_d=r["max_d"], sig=sig,
                         scale=math.sqrt(max(0.0, inc)) / sig if sig > 0 else 0.0))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base", help="the reference dump (the CPU arm)")
    ap.add_argument("other", help="the dump under test (the TT arm)")
    ap.add_argument("--stage", default="s.mlp",
                    help="the layer-boundary tap to attribute (default s.mlp)")
    ap.add_argument("--layer-cap", type=float, default=None,
                    help="fail when any layer's increment relative to its own "
                         "output exceeds this")
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args(argv)

    try:
        A, B = join(a.base, a.other)
        rows = layer_rows(A, B, a.stage)
        taps = []
        for key in A:
            if key[2] == "out":
                continue
            r = compare(A[key], B[key])
            taps.append((r["rel"], key, r["max_d"]))
    except Refused as exc:
        print("REFUSED: %s" % exc, file=sys.stderr)
        return 2

    print("joined taps: %d" % len(A))
    print("%-6s %-8s %12s %12s %12s %12s %12s %12s"
          % ("layer", "stage", "rel_rms", "e_in", "e_out", "d(e^2)", "scale",
             "max|d|"))
    for r in rows:
        print("%-6d %-8s %12.6g %12.6g %12.6g %12.6g %12.6g %12.6g"
              % (r["layer"], a.stage, r["rel"], r["e_in"], r["e_out"], r["inc"],
                 r["scale"], r["max_d"]))

    if len(rows) >= 2:
        incs = [r["inc"] for r in rows[1:]]
        mults = [rows[i]["e_out"] ** 2 / rows[i]["e_in"] ** 2
                 for i in range(1, len(rows)) if rows[i]["e_in"] > 0]
        print()
        print("summary over %d %s boundaries:" % (len(rows), a.stage))
        print("  final rel_rms    %.6g" % rows[-1]["rel"])
        print("  final e          %.6g" % rows[-1]["e_out"])
        if incs:
            mean = sum(incs) / len(incs)
            print("  d(e^2) mean      %.6g" % mean)
            print("  d(e^2) max       %.6g at layer %d"
                  % (max(incs), rows[1:][incs.index(max(incs))]["layer"]))
        if mults:
            print("  energy multiplier per layer: median %.4g, min %.4g, max %.4g"
                  % (statistics.median(mults), min(mults), max(mults)))
        local = []
        for i in range(1, len(rows)):
            nb = [rows[j]["inc"] for j in range(max(1, i - 2),
                                               min(len(rows), i + 3)) if j != i]
            med = statistics.median(nb) if nb else 0.0
            if med > 0:
                local.append((rows[i]["inc"] / med, rows[i]["layer"]))
        if local:
            worst = max(local)
            print("  worst local increment outlier: %.2fx at layer %d"
                  % (worst[0], worst[1]))

    print()
    print("top taps by rel_rms (every stage):")
    taps.sort(reverse=True)
    for rel, key, max_d in taps[:a.top]:
        print("  L%-3d %-10s rel %-12.6g max|d| %.6g" % (key[1], key[2], rel, max_d))

    if a.layer_cap is not None:
        over = [r for r in rows if r["scale"] > a.layer_cap]
        if over:
            print()
            print("LAYER CAP FAILED: %d of %d layers exceed scale %.6g:"
                  % (len(over), len(rows), a.layer_cap), file=sys.stderr)
            for r in over:
                print("  L%d scale %.6g" % (r["layer"], r["scale"]),
                      file=sys.stderr)
            return 1
        print()
        print("layer cap OK: every layer's scale is <= %.6g" % a.layer_cap)
    return 0


if __name__ == "__main__":
    sys.exit(main())
