"""Stage 4: Idempotent anchored llama-quantize tensor-type generator for Param2 (bailingmoe2)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .schemas import (
    INDIC_LANGS,
    VALID_TENSOR_TYPES,
    validate_router_stats_input,
    validate_tensor_type_manifest_output,
)

ANCHOR_PIN_TYPE = "Q6_K"
COLD_THRESHOLD_INDIC_SHARE = 0.005

# Verified tensor-level ggml_type tuples: (gate_up_type, down_type)
PROFILES: dict[str, dict[str, Any]] = {
    "P1": {
        "label": "conservative",
        "bucket_types": {
            "DENSE_GUARD": {"gate_up": "Q4_K", "down": "Q5_K"},
            "MODERATE": {"gate_up": "Q4_K", "down": "Q4_K"},
            "SPARSE_COLD": {"gate_up": "Q3_K", "down": "Q4_K"},
        },
    },
    "P2": {
        "label": "balanced",
        "bucket_types": {
            "DENSE_GUARD": {"gate_up": "Q4_K", "down": "Q4_K"},
            "MODERATE": {"gate_up": "Q3_K", "down": "Q4_K"},
            "SPARSE_COLD": {"gate_up": "IQ3_S", "down": "Q3_K"},
        },
    },
    "P3": {
        "label": "aggressive_8gb",
        "bucket_types": {
            "DENSE_GUARD": {"gate_up": "Q3_K", "down": "Q4_K"},
            "MODERATE": {"gate_up": "IQ3_S", "down": "Q3_K"},
            "SPARSE_COLD": {"gate_up": "IQ2_S", "down": "IQ3_XXS"},
        },
    },
    "P4": {
        "label": "ultra_edge",
        "bucket_types": {
            "DENSE_GUARD": {"gate_up": "IQ3_S", "down": "Q3_K"},
            "MODERATE": {"gate_up": "IQ2_S", "down": "IQ3_XXS"},
            "SPARSE_COLD": {"gate_up": "IQ2_XS", "down": "IQ2_S"},
        },
    },
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize(vec: list[float]) -> list[float]:
    tot = sum(vec)
    if tot <= 0.0:
        return [0.0] * len(vec)
    return [v / tot for v in vec]


def get_anchor_tensor_names() -> list[str]:
    """Return the exact 107 non-expert, non-norm anchor tensor names for Param2 (bailingmoe2)."""
    names = [
        "output.weight",
        "token_embd.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
    ]
    for blk in range(21):
        names.append(f"blk.{blk}.attn_qkv.weight")
        names.append(f"blk.{blk}.attn_output.weight")
    for blk in range(1, 21):
        names.append(f"blk.{blk}.ffn_gate_shexp.weight")
        names.append(f"blk.{blk}.ffn_up_shexp.weight")
        names.append(f"blk.{blk}.ffn_down_shexp.weight")
    return names


def classify_layer_bucket(gguf_blk: int, cold_count: int) -> tuple[str, bool]:
    edge_guarded = gguf_blk in (1, 20)
    if edge_guarded or cold_count <= 4:
        return "DENSE_GUARD", edge_guarded
    if cold_count <= 12:
        return "MODERATE", edge_guarded
    return "SPARSE_COLD", edge_guarded


def _format_rule(tensor_name: str, ggml_type: str) -> str:
    if ggml_type not in VALID_TENSOR_TYPES:
        raise ValueError(f"Unsupported tensor-level ggml_type: {ggml_type}")
    return f"^{re.escape(tensor_name)}$={ggml_type}"


def run_tensor_type_gen(router_stats_path: Path, out_dir: Path) -> dict[str, Any]:
    raw_bytes = router_stats_path.read_bytes()
    raw = json.loads(raw_bytes.decode("utf-8"))
    validate_router_stats_input(raw)

    n_layers: int = raw["n_layers"]
    n_exp: int = raw["num_experts"]
    weights: dict[str, list[list[float]]] = raw["weight_sums"]

    layers_info: list[dict[str, Any]] = []
    for li in range(n_layers):
        gguf_blk = li + 1
        indic_w = [sum(weights[lg][li][e] for lg in INDIC_LANGS) for e in range(n_exp)]
        p_indic = _normalize(indic_w)
        cold_count = sum(1 for p in p_indic if p < COLD_THRESHOLD_INDIC_SHARE)
        bucket, edge_guarded = classify_layer_bucket(gguf_blk, cold_count)
        layers_info.append({
            "router_layer_idx": li,
            "gguf_blk": gguf_blk,
            "cold_indic_experts": cold_count,
            "edge_guarded": edge_guarded,
            "bucket": bucket,
        })

    anchor_names = get_anchor_tensor_names()
    if len(anchor_names) != 107:
        raise ValueError(f"Expected 107 anchor tensors, got {len(anchor_names)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    profiles_out: dict[str, dict[str, Any]] = {}

    for pid in sorted(PROFILES.keys()):
        cfg = PROFILES[pid]
        lines = [_format_rule(name, ANCHOR_PIN_TYPE) for name in anchor_names]
        routed_count = 0
        for row in layers_info:
            blk = row["gguf_blk"]
            bt = cfg["bucket_types"][row["bucket"]]
            lines.append(_format_rule(f"blk.{blk}.ffn_gate_exps.weight", bt["gate_up"]))
            lines.append(_format_rule(f"blk.{blk}.ffn_up_exps.weight", bt["gate_up"]))
            lines.append(_format_rule(f"blk.{blk}.ffn_down_exps.weight", bt["down"]))
            routed_count += 3

        recipe_name = f"tensor_types_{pid}.txt"
        recipe_bytes = ("\n".join(lines) + "\n").encode("utf-8")
        (out_dir / recipe_name).write_bytes(recipe_bytes)
        profiles_out[pid] = {
            "label": cfg["label"],
            "recipe_file": recipe_name,
            "recipe_sha256": _sha256_bytes(recipe_bytes),
            "anchor_rule_count": len(anchor_names),
            "routed_rule_count": routed_count,
            "rule_count": len(lines),
            "bucket_types": cfg["bucket_types"],
        }

    bucket_counts = {
        b: sum(1 for row in layers_info if row["bucket"] == b)
        for b in ("DENSE_GUARD", "MODERATE", "SPARSE_COLD")
    }
    manifest = {
        "schema_version": "iter_01.tensor_type_manifest.v1",
        "source_router_stats_file": router_stats_path.name,
        "source_router_stats_sha256": _sha256_bytes(raw_bytes),
        "anchor_pin_type": ANCHOR_PIN_TYPE,
        "anchored_tensor_count": len(anchor_names),
        "routed_expert_tensor_count": 60,
        "hard_pruning_enabled": False,
        "regex_matching_mode": "anchored_exact_per_tensor",
        "cold_threshold_indic_weight_share": COLD_THRESHOLD_INDIC_SHARE,
        "bucket_counts": bucket_counts,
        "layers": layers_info,
        "profiles": profiles_out,
    }
    validate_tensor_type_manifest_output(manifest)
    (out_dir / "tensor_type_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8", newline="\n"
    )

    md = [
        "# iter_01 — Anchored Layer-Wise Tensor-Type Recipes (P1–P4)",
        "",
        f"- **Source `router_stats.json` SHA-256:** `{manifest['source_router_stats_sha256'][:16]}...`",
        f"- **Anchor pinning:** `{len(anchor_names)}` tensors pinned to **`{ANCHOR_PIN_TYPE}`** (`output.weight`, `token_embd.weight`, `blk.0.ffn_*`, `blk.0..20.attn_*`, `blk.1..20.ffn_*_shexp`)",
        "- **Routed experts:** `60` fused 3D tensors (`blk.1..20.ffn_{gate,up,down}_exps.weight`), **hard pruning disabled**",
        "- **Regex mode:** `^<escaped_name>$=<GGML_TYPE>` (verified 1:1 in `llama-quantize --dry-run` build 13747)",
        f"- **Bucket counts:** `DENSE_GUARD={bucket_counts['DENSE_GUARD']}`, `MODERATE={bucket_counts['MODERATE']}`, `SPARSE_COLD={bucket_counts['SPARSE_COLD']}`",
        "",
        "## Profile Matrix `(gate/up, down)`",
        "",
        "| Profile | Label | DENSE_GUARD | MODERATE | SPARSE_COLD | Rules | SHA-256 |",
        "|---|---|---|---|---|---:|---|",
    ]
    for pid in sorted(profiles_out.keys()):
        p = profiles_out[pid]
        bt = p["bucket_types"]
        md.append(
            f"| `{pid}` | `{p['label']}` | `({bt['DENSE_GUARD']['gate_up']}, {bt['DENSE_GUARD']['down']})` | "
            f"`({bt['MODERATE']['gate_up']}, {bt['MODERATE']['down']})` | "
            f"`({bt['SPARSE_COLD']['gate_up']}, {bt['SPARSE_COLD']['down']})` | "
            f"{p['rule_count']} | `{p['recipe_sha256'][:12]}...` |"
        )
    md.extend([
        "",
        "## Layer Bucketing (`blk.1..blk.20`)",
        "",
        "| GGUF Block | Cold Indic Experts (<0.5%) | Edge Guarded | Bucket |",
        "|---:|---:|---|---|",
    ])
    for row in layers_info:
        md.append(
            f"| `blk.{row['gguf_blk']}` | {row['cold_indic_experts']} | `{row['edge_guarded']}` | `{row['bucket']}` |"
        )
    (out_dir / "tensor_type_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    return manifest
