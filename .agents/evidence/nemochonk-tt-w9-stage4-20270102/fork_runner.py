#!/usr/bin/env python3
"""W9 stage-4 fork runner: the FORK's own reference cache-row writer and
dequantizer, run on CPU through the Triton interpreter, on fixture bytes.

Fork pin: /tmp/nemochonk-fork @ 16916ca8
(vllm/models/mistral/mistral_large5/nvidia/sparse_mqa_fp8_cache.py, the
`write_fp8_rows` engine entry the fork's do_kv_cache_update calls at
sparse_mqa.py:536-543; sparse_mqa_triton.py `triton_sparse_mqa_fp8_gather_bf16`,
the prefill dequant the fork's forward runs at sparse_mqa.py:630-634).

The two reference files are loaded STANDALONE through importlib: their only
vllm imports are `vllm.triton_utils` and `vllm.utils.platform_utils`, both
importable in this venv, while the `vllm.models` package chain is not (the
venv's transformers predates the fork's pixtral symbols). This runner fakes
only the dotted parent packages in sys.modules; the reference code itself is
byte-unmodified.

Inputs:  raw f32 [tokens, 256] K rows then V rows (our arm's Linear outputs).
Outputs: <prefix>.fork-rows.bin  — tokens x 528 fp8_ds_mla rows
         <prefix>.fork-rows.sha  — sha256 of the rows
         <prefix>.fork-deq.bin   — the fork gather kernel's bf16 dequant of
         THOSE rows (tokens x 512 bf16, identity row indices).
"""
import argparse
import hashlib
import importlib.util
import os
import sys
import types

os.environ.setdefault("TRITON_INTERPRET", "1")

sys.path.insert(0, "/tmp/nemochonk-fork")

import numpy as np  # noqa: E402
import torch  # noqa: E402

FORK = "/tmp/nemochonk-fork"
CACHE_PY = (FORK + "/vllm/models/mistral/mistral_large5/nvidia/"
            "sparse_mqa_fp8_cache.py")
TRITON_PY = (FORK + "/vllm/models/mistral/mistral_large5/nvidia/"
             "sparse_mqa_triton.py")
PKG = "vllm.models.mistral.mistral_large5.nvidia"


def load_reference(path: str, name: str, deps: dict):
    """Load one fork reference file standalone, stubbing its parent package."""
    stub = types.ModuleType(PKG)
    stub.__path__ = []
    sys.modules.setdefault(PKG, stub)
    for dotted, module in deps.items():
        sys.modules[dotted] = module
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    sys.modules[PKG + "." + name.split(".")[-1]] = module
    return module


def real_triton_utils():
    """A synthetic `vllm.triton_utils` exposing the REAL triton.

    This host is CPU-only: the fork's vllm triton_utils finds no active GPU
    driver and exports TritonPlaceholder stubs (importing.py's HAS_TRITON
    gate), under which `@triton.jit` is a no-op. The interpreter needs the
    real module, so the runner binds the real triton under the dotted name
    the fork files import; the reference files themselves stay byte-unmodified.
    """
    import triton
    import triton.language as tl
    module = types.ModuleType("vllm.triton_utils")
    module.triton = triton
    module.tl = tl
    module.LOG2E = 1.4426950408889634
    module.LOGE2 = 0.6931471805599453
    return module


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("input_bin")
    p.add_argument("out_prefix")
    p.add_argument("--floor", type=float, default=0.0,
                   help="fp8_kv_cache_scale_floor as the fork engine passes it")
    p.add_argument("--tokens", type=int, default=None)
    p.add_argument("--skip-deq", action="store_true")
    args = p.parse_args()

    tu = real_triton_utils()
    sys.modules["vllm.triton_utils"] = tu

    # Interpreter shim (runner-level, fork files untouched): the interpreter's
    # `_implicit_cvt` passes FLOAT kernel arguments through as python floats,
    # while the CUDA path types them fp32 — the fork kernel's
    # `amax_floor.to(tl.float32)` (sparse_mqa_fp8_cache.py:54) then dies with
    # AttributeError under TRITON_INTERPRET=1. Wrap floats the way the CUDA
    # path types them (fp32 scalars), so the interpreter sees the same value
    # the GPU kernel sees.
    import triton.language as tl
    import triton.runtime.interpreter as interp

    _orig_cvt = interp._implicit_cvt

    def _implicit_cvt(arg):
        if isinstance(arg, float):
            handle = interp.TensorHandle(np.array([arg], dtype=np.float32),
                                         tl.float32)
            return tl.tensor(handle, tl.float32)
        return _orig_cvt(arg)

    interp._implicit_cvt = _implicit_cvt

    # Second interpreter shim (runner-level, fork files untouched): the
    # interpreter's `cast_impl` executes f32 -> float8e4nv as numpy
    # `astype(uint8)` (TRUNCATION) and f32 -> bf16 through `_convert_float`
    # with rounding None (mantissa truncation). The CUDA kernels the fork
    # compiles instead round-to-nearest-even — `cvt.rn.satfinite.e4m3x2.f32`
    # for the encode, `cvt.rn` for the bf16 store — so the interpreter is NOT
    # fork-faithful on either store without this shim. The shim routes both
    # casts through torch's RNE conversions. Verified 2027-01-02 on a 20k-value
    # sweep: torch's e4m3fn encode == ml_dtypes' == our codec (F32ToF8E4M3)
    # everywhere in [-448, 448] — the kernel's own clamp bounds the encode
    # input to exactly that domain, so the out-of-domain saturation difference
    # (torch's NaN code vs satfinite's 0x7E) is unreachable through the fork
    # kernel. Record the two shims in the evidence NOTES beside the recipe.
    _ib = interp.InterpreterBuilder
    _orig_cast_impl = _ib.cast_impl

    def _cast_impl(self, src, dst_type):
        s, d = src.dtype.scalar, dst_type.scalar
        if s == tl.float32 and d == tl.float8e4nv:
            t = torch.from_numpy(np.ascontiguousarray(src.data)).to(
                torch.float8_e4m3fn)
            return interp.TensorHandle(
                t.view(torch.uint8).numpy().reshape(src.data.shape), d)
        if s == tl.float32 and d == tl.bfloat16:
            t = torch.from_numpy(np.ascontiguousarray(src.data)).to(
                torch.bfloat16)
            return interp.TensorHandle(
                t.view(torch.uint16).numpy().reshape(src.data.shape), d)
        return _orig_cast_impl(self, src, dst_type)

    _ib.cast_impl = _cast_impl

    # Third shim: `.to(tl.float8e4nv)` from f32 routes through
    # `create_fp_to_fp` (triton/language/semantic.py:827, the is_fp8 branch),
    # not `cast_impl`, and the interpreter's `_convert_float` truncates when
    # the rounding mode is the default None. Same torch RNE route as the
    # cast_impl shim above.
    _orig_fp_to_fp = _ib.create_fp_to_fp

    def _fp_to_fp(self, src, dst_type, rounding_mode=None):
        s, d = src.dtype.scalar, dst_type.scalar
        if s == tl.float32 and d == tl.float8e4nv:
            t = torch.from_numpy(np.ascontiguousarray(src.data)).to(
                torch.float8_e4m3fn)
            return interp.TensorHandle(
                t.view(torch.uint8).numpy().reshape(src.data.shape), d)
        return _orig_fp_to_fp(self, src, dst_type, rounding_mode)

    _ib.create_fp_to_fp = _fp_to_fp

    cache_mod = load_reference(
        CACHE_PY, "w9s4_sparse_mqa_fp8_cache",
        {"vllm.triton_utils": tu})
    write_fp8_rows = cache_mod.write_fp8_rows
    FP8_ROW_BYTES = cache_mod.FP8_ROW_BYTES
    HEAD = cache_mod._HEAD_SIZE
    assert (HEAD, FP8_ROW_BYTES) == (256, 528), (HEAD, FP8_ROW_BYTES)

    raw = np.fromfile(args.input_bin, dtype="<f4")
    total = raw.size
    assert total % (2 * HEAD) == 0, f"need K+V rows of {HEAD}, got {total} f32"
    tokens = args.tokens or total // (2 * HEAD)
    assert total == 2 * tokens * HEAD, f"{total} f32 is not {tokens} K+V rows"
    # per-token K|V pairs: token t is rows [2t, 2t+1) of the fixture
    pairs = raw.reshape(tokens, 2, HEAD)
    k = torch.from_numpy(pairs[:, 0, :].copy())
    v = torch.from_numpy(pairs[:, 1, :].copy())
    assert k.stride(-1) == 1 and v.stride(-1) == 1

    cache = torch.full((1, tokens, FP8_ROW_BYTES), 0xAB, dtype=torch.uint8)
    slot = torch.arange(tokens, dtype=torch.int64)
    write_fp8_rows(k, v, cache, slot, scale_floor=args.floor)
    rows = cache[0]
    rows.numpy().tofile(args.out_prefix + ".fork-rows.bin")
    digest = hashlib.sha256(rows.numpy().tobytes()).hexdigest()
    with open(args.out_prefix + ".fork-rows.sha", "w") as f:
        f.write(digest + "\n")
    print(f"fork rows: {tokens} x {FP8_ROW_BYTES} -> "
          f"{args.out_prefix}.fork-rows.bin (floor {args.floor!r}) sha {digest[:16]}")

    if args.skip_deq:
        return
    triton_mod = load_reference(
        TRITON_PY, "w9s4_sparse_mqa_triton",
        {"vllm.triton_utils": tu,
         "vllm.utils.platform_utils":
             importlib.import_module("vllm.utils.platform_utils"),
         PKG + ".sparse_mqa_fp8_cache": cache_mod})
    gather_bf16 = triton_mod.triton_sparse_mqa_fp8_gather_bf16
    kv = rows.reshape(tokens, 1, FP8_ROW_BYTES).clone()
    idx = torch.arange(tokens, dtype=torch.int32)
    out = gather_bf16(kv, idx)
    # bf16 has no numpy dtype: dump the raw bits as uint16.
    out.reshape(tokens, 2 * HEAD).contiguous().view(torch.uint16).numpy().tofile(
        args.out_prefix + ".fork-deq.bin")
    print(f"fork dequant: {tokens} x {2 * HEAD} bf16 -> "
          f"{args.out_prefix}.fork-deq.bin sha "
          f"{hashlib.sha256(out.contiguous().view(torch.uint16).numpy().tobytes()).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
