#!/usr/bin/env python3
"""The layer-dump comparator joins exactly and refuses what it cannot join.

`scripts/q4exp-layerdump-diff.py` turns two `VT_Q4EXP_LAYER_DUMP` directories
into the per-layer attribution table (spec tenstorrent-qwen4-exp.md, W6). Its
numbers are only worth the join behind them, so the cases below pin:

  * the exact metric on a hand-computed pair (f32, so no dtype rounding enters),
  * the bf16 decode, which is the dtype every stream tap actually carries,
  * the refusals: an empty directory, a truncated blob, a key present on one
    side only, and a dtype/n disagreement. Each of these otherwise prints a
    short table that reads exactly like two agreeing arms,
  * the per-layer cap, which is the spec's hard per-layer failure made
    executable: its exit code is the gate, not its prose.
"""
from __future__ import annotations

import importlib.util
import math
import pathlib
import struct
import sys
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "q4exp-layerdump-diff.py"
_spec = importlib.util.spec_from_file_location("q4exp_layerdump_diff", SCRIPT)
q4ld = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(q4ld)


def f32_bits(x):
    return struct.unpack("I", struct.pack("f", x))[0]


def blob(directory, step, layer, tag, dtype, values):
    pathlib.Path(directory).mkdir(parents=True, exist_ok=True)
    if dtype == "f32":
        raw = struct.pack("%df" % len(values), *values)
    elif dtype == "bf16":
        # Truncating the low 16 bits is exact for these test values.
        raw = b"".join(struct.pack("H", f32_bits(v) >> 16) for v in values)
    else:
        raise AssertionError(dtype)
    name = "step%d_L%+03d_%s_%s_n%d.bin" % (step, layer, tag, dtype, len(values))
    with open(pathlib.Path(directory) / name, "wb") as f:
        f.write(raw)


def boundary(directory, layer, out, e_in=None):
    """One layer's `in` and `s.mlp` blobs, f32."""
    blob(directory, 0, layer, "in", "f32", e_in if e_in is not None else out)
    blob(directory, 0, layer, "s.mlp", "f32", out)


class TheJoin(unittest.TestCase):
    def test_exact_metric_on_a_hand_computed_pair(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            boundary(a, 0, [1.0, 2.0, 3.0, 4.0])
            boundary(b, 0, [1.0, 2.0, 3.0, 5.0])
            rows = q4ld.layer_rows(*q4ld.join(a, b), "s.mlp")
        self.assertEqual(len(rows), 1)
        # The one differing element is 1, the reference energy 1+4+9+16 = 30.
        self.assertAlmostEqual(rows[0]["rel"], math.sqrt(1.0 / 30.0), places=6)
        self.assertAlmostEqual(rows[0]["max_d"], 1.0, places=6)

    def test_bf16_is_the_top_half_of_f32(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            blob(a, 0, 0, "in", "bf16", [1.0, 2.0, -4.0])
            blob(b, 0, 0, "in", "bf16", [1.0, 2.0, -4.0])
            A, B = q4ld.join(a, b)
            r = q4ld.compare(A[(0, 0, "in")], B[(0, 0, "in")])
        self.assertEqual(r["sum_d2"], 0.0)
        self.assertAlmostEqual(r["rel"], 0.0)

    def test_the_increment_is_the_layer_share(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            # Layer 0: input exact, output off by 3.
            boundary(a, 0, [1.0, 1.0], e_in=[0.0, 0.0])
            boundary(b, 0, [1.0, 4.0], e_in=[0.0, 0.0])
            # Layer 1: the input already carries that 3, the output is off by 4.
            boundary(a, 1, [0.0, 0.0], e_in=[1.0, 1.0])
            boundary(b, 1, [0.0, 4.0], e_in=[1.0, 4.0])
            rows = q4ld.layer_rows(*q4ld.join(a, b), "s.mlp")
        self.assertAlmostEqual(rows[0]["inc"], 9.0)
        self.assertAlmostEqual(rows[1]["inc"], 16.0 - 9.0)


class TheRefusals(unittest.TestCase):
    def test_an_empty_directory_is_refused(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            blob(a, 0, 0, "in", "f32", [1.0])
            with self.assertRaises(q4ld.Refused):
                q4ld.join(a, b)

    def test_a_missing_key_is_refused(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            boundary(a, 0, [1.0])
            boundary(a, 1, [1.0])
            boundary(b, 0, [1.0])
            with self.assertRaises(q4ld.Refused):
                q4ld.join(a, b)

    def test_a_dtype_disagreement_is_refused(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            blob(a, 0, 0, "in", "f32", [1.0])
            blob(b, 0, 0, "in", "bf16", [1.0])
            with self.assertRaises(q4ld.Refused):
                q4ld.join(a, b)

    def test_a_truncated_blob_is_refused(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            blob(a, 0, 0, "in", "f32", [1.0, 2.0])
            blob(b, 0, 0, "in", "f32", [1.0, 2.0])
            path = pathlib.Path(b) / "step0_L+00_in_f32_n2.bin"
            path.write_bytes(path.read_bytes()[:5])
            A, B = q4ld.join(a, b)
            with self.assertRaises(q4ld.Refused):
                q4ld.compare(A[(0, 0, "in")], B[(0, 0, "in")])


class TheCap(unittest.TestCase):
    def test_the_cap_is_the_exit_code(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            boundary(a, 0, [1.0, 1.0], e_in=[0.0, 0.0])
            boundary(b, 0, [1.0, 2.0], e_in=[0.0, 0.0])
            # inc = 1, ||out|| = sqrt(2), scale = 0.707.
            self.assertEqual(q4ld.main([a, b, "--layer-cap", "0.5"]), 1)
            self.assertEqual(q4ld.main([a, b, "--layer-cap", "0.9"]), 0)


if __name__ == "__main__":
    unittest.main()
