#!/usr/bin/env python3
"""Census the published NemoChonk (Mistral 5 Nano) tensor index.

The real `consolidated.safetensors.index.json` is 5 MB and is never committed.
This tool reads a local copy, derives the compact census fixture the CPU test
expands back into the full tensor-name multiset, and can validate an index
against the committed fixture:

    python3 tools/nemochonk-index-census.py --index /path/to/index.json --check \
        tests/fixtures/nemochonk/nemochonk-index-census.json
    python3 tools/nemochonk-index-census.py --index /path/to/index.json --write \
        tests/fixtures/nemochonk/nemochonk-index-census.json

The fixture records the source pin, the per-layer tensor suffix inventories,
the layer index sets, the expert counts, the vision layout and the global
names. It is metadata only: no weight byte is read.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
REVISION = "9cd610c3f4de49ebdaed5ca745acee74757713d6"

GDP_SUFFIXES = {
    "attention.decay.A_log",
    "attention.decay.dt_bias",
    "attention.k_conv1d.weight",
    "attention.o_norm.weight",
    "attention.q_conv1d.weight",
    "attention.v_conv1d.weight",
    "attention.w_beta.weight",
    "attention.w_decay.weight",
    "attention.wo_gate.weight",
}
ATTN_WEIGHT_SUFFIXES = {
    "attention.wq.weight",
    "attention.wk.weight",
    "attention.wv.weight",
    "attention.wo.weight",
}
ATTN_SCALE_SUFFIXES = {
    "attention.wq.qscale_weight",
    "attention.wk.qscale_weight",
    "attention.wv.qscale_weight",
    "attention.wo.qscale_weight",
}

LAYER_RE = re.compile(r"layers\.(\d+)\.(.*)\Z", re.S)

# The class of every tensor name, by exact structure. This is an independent
# implementation of the rule the C++ classifier states, so a disagreement
# between the two is a real finding rather than a restatement.
def classify(name: str) -> str:
    if name == "tok_embeddings.weight":
        return "embedding"
    if name == "output.weight":
        return "output"
    if name == "norm.weight":
        return "final_norm"
    if name == "wide_residual_readout.read_logit":
        return "wide_residual_readout"
    m = LAYER_RE.match(name)
    if m:
        rest = m.group(2)
        if rest.startswith("experts."):
            return "moe_experts"
        if rest.startswith("attention.indexer."):
            return "dsa_indexer"
        if rest in GDP_SUFFIXES:
            return "gdp_mixer"
        if rest in ATTN_WEIGHT_SUFFIXES:
            return "attention_weight"
        if rest in ATTN_SCALE_SUFFIXES:
            return "attention_scale"
        if rest == "attention_norm.weight":
            return "attention_norm"
        if rest.startswith("attention_connection."):
            return "attention_connection"
        if rest == "ffn_norm.weight":
            return "ffn_norm"
        if rest.startswith("ffn_connection."):
            return "ffn_connection"
        if rest.startswith("ffn.ffn."):
            return "dense_ffn"
        if rest in ("gate.weight", "router_biases"):
            return "moe_router"
        if rest.startswith("shared_experts."):
            return "moe_shared_expert"
        if rest.startswith("routed_expert_"):
            return "moe_routed_latent"
        if rest.startswith("shortcut_moe"):
            return "moe_shortcut"
        return "unknown"
    if name.startswith("mtp_layers."):
        return "mtp_expert" if ".experts." in name else "mtp_other"
    if name.startswith("mtp_"):
        return "mtp_other"
    if name.startswith("vision_encoder."):
        return "vision_encoder"
    if name.startswith(
        ("vision_language_adapter.", "patch_merger.", "pre_mm_projector_norm.")
    ):
        return "vision_projector"
    return "unknown"


def layer_group(rest_suffixes: set[str]) -> str:
    has_experts = any(s.startswith("experts.") for s in rest_suffixes)
    has_indexer = any(s.startswith("attention.indexer.") for s in rest_suffixes)
    has_gdp = bool(rest_suffixes & GDP_SUFFIXES)
    has_ffn = any(s.startswith("ffn.ffn.") for s in rest_suffixes)
    if has_experts and has_indexer:
        return "dsa_moe"
    if has_experts and has_gdp:
        return "gdp_moe"
    if has_gdp:
        return "gdp_only"
    if has_ffn:
        return "dense_ffn"
    raise ValueError(f"unclassified layer with {sorted(rest_suffixes)[:4]}...")


def census(index: dict) -> dict:
    weight_map: dict[str, str] = index["weight_map"]
    names = sorted(weight_map)
    layers: dict[int, set[str]] = collections.defaultdict(set)
    for name in names:
        m = LAYER_RE.match(name)
        if m:
            layers[int(m.group(1))].add(m.group(2))
    groups: dict[str, dict] = {}
    for idx, suffixes in layers.items():
        groups.setdefault(layer_group(suffixes), {"indices": [], "suffixes": []})
        groups[layer_group(suffixes)]["indices"].append(idx)
    for group in groups.values():
        group["indices"].sort()
        group["suffixes"] = sorted(layers[group["indices"][0]])
        for idx in group["indices"]:
            if sorted(layers[idx]) != group["suffixes"]:
                raise ValueError(f"layer {idx} differs from its group inventory")
    mtp = {
        "prefix": "mtp_layers.0",
        "non_expert_suffixes": [],
        "num_experts": 0,
        "expert_suffixes": [],
    }
    for name in names:
        if not name.startswith("mtp_layers."):
            continue
        rest = name[len("mtp_layers.0."):]
        m = re.match(r"experts\.(\d+)\.(.*)\Z", rest)
        if m:
            mtp["num_experts"] = max(mtp["num_experts"], int(m.group(1)) + 1)
            if m.group(2) not in mtp["expert_suffixes"]:
                mtp["expert_suffixes"].append(m.group(2))
        elif rest not in mtp["non_expert_suffixes"]:
            mtp["non_expert_suffixes"].append(rest)
    mtp["expert_suffixes"].sort()
    mtp["non_expert_suffixes"].sort()
    vision = {"layers": 0, "layer_suffixes": [], "top_level": []}
    for name in names:
        if not name.startswith("vision_encoder."):
            continue
        rest = name[len("vision_encoder."):]
        m = re.match(r"transformer\.layers\.(\d+)\.(.*)\Z", rest)
        if m:
            vision["layers"] = max(vision["layers"], int(m.group(1)) + 1)
            if m.group(2) not in vision["layer_suffixes"]:
                vision["layer_suffixes"].append(m.group(2))
        elif rest not in vision["top_level"]:
            vision["top_level"].append(rest)
    vision["layer_suffixes"].sort()
    vision["top_level"].sort()
    globals_ = [
        n
        for n in names
        if "." not in n.split(".")[0]
        and not n.startswith(("layers.", "mtp_", "vision_", "patch_merger.", "pre_mm_"))
    ]
    singletons: dict[str, list[str]] = {}
    for name in names:
        if name in globals_ or name.startswith(
            ("layers.", "mtp_layers.", "vision_encoder.")
        ):
            continue
        prefix, _, rest = name.partition(".")
        singletons.setdefault(prefix, []).append(rest)
    for value in singletons.values():
        value.sort()
    prefix_counts = collections.Counter(n.split(".")[0] for n in names)
    class_counts = collections.Counter(classify(n) for n in names)
    return {
        "source": {
            "repo": REPO,
            "revision": REVISION,
            "index_file": "consolidated.safetensors.index.json",
        },
        "tensor_count": len(names),
        "total_size": index["metadata"]["total_size"],
        "prefix_counts": dict(sorted(prefix_counts.items())),
        "class_counts": dict(sorted(class_counts.items())),
        "layer_groups": {k: groups[k] for k in sorted(groups)},
        "mtp": mtp,
        "vision_encoder": vision,
        "globals": sorted(globals_),
        "singleton_prefixes": dict(sorted(singletons.items())),
    }


def expand(fixture: dict) -> list[str]:
    """The full tensor-name multiset the fixture stands for (metadata only)."""
    names: list[str] = list(fixture["globals"])
    for group in fixture["layer_groups"].values():
        for idx in group["indices"]:
            # The expert tensors are expanded from the expert counts below, so
            # the recorded inventory's one expert example is not emitted twice.
            names.extend(
                f"layers.{idx}.{s}"
                for s in group["suffixes"]
                if not s.startswith("experts.")
            )
    moe_layers = sorted(
        set(fixture["layer_groups"]["gdp_moe"]["indices"])
        | set(fixture["layer_groups"]["dsa_moe"]["indices"])
    )
    for idx in moe_layers:
        names.extend(
            f"layers.{idx}.experts.{e}.{s}"
            for e in range(fixture["mtp"]["num_experts"])
            for s in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")
        )
    mtp = fixture["mtp"]
    names.extend(f"{mtp['prefix']}.{s}" for s in mtp["non_expert_suffixes"])
    names.extend(
        f"{mtp['prefix']}.experts.{e}.{s}"
        for e in range(mtp["num_experts"])
        for s in mtp["expert_suffixes"]
    )
    vis = fixture["vision_encoder"]
    names.extend(f"vision_encoder.{s}" for s in vis["top_level"])
    names.extend(
        f"vision_encoder.transformer.layers.{i}.{s}"
        for i in range(vis["layers"])
        for s in vis["layer_suffixes"]
    )
    for prefix, suffixes in fixture["singleton_prefixes"].items():
        names.extend(f"{prefix}.{s}" for s in suffixes)
    return sorted(names)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, help="local index JSON path")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", help="write the fixture here")
    action.add_argument("--check", help="validate this fixture against the index")
    args = parser.parse_args(argv)
    index = json.loads(Path(args.index).read_text())
    measured = census(index)
    if args.write:
        Path(args.write).parent.mkdir(parents=True, exist_ok=True)
        Path(args.write).write_text(json.dumps(measured, indent=1, sort_keys=True) + "\n")
        print(f"wrote {args.write}: {measured['tensor_count']} tensors")
        return 0
    committed = json.loads(Path(args.check).read_text())
    if committed != measured:
        for key in sorted(set(committed) | set(measured)):
            if committed.get(key) != measured.get(key):
                print(f"census differs at {key!r}", file=sys.stderr)
        return 1
    expanded = expand(committed)
    real = sorted(index["weight_map"])
    if expanded != real:
        missing = sorted(set(real) - set(expanded))[:5]
        extra = sorted(set(expanded) - set(real))[:5]
        print(f"expansion differs: missing {missing} extra {extra}", file=sys.stderr)
        return 1
    print(f"census OK: {len(real)} tensors, {len(committed['class_counts'])} classes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
