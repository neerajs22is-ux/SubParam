"""Strict pure-Python JSON schema validators for the iter_01 CPU-only pipeline."""

from __future__ import annotations

import math
import re
from typing import Any

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
INDIC_LANGS = ("bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te")
ROMAN_LANGS = ("bn_roman", "hi_roman", "kn_roman", "ta_roman")
VALID_TENSOR_TYPES = frozenset({
    "Q8_0", "Q6_K", "Q5_K", "Q4_K", "Q3_K", "Q2_K", "Q2_0",
    "IQ4_NL", "IQ4_XS", "IQ3_S", "IQ3_XXS", "IQ2_S", "IQ2_XS", "IQ2_XXS",
})
REQUIRED_PROFILE_IDS = ("P1", "P2", "P3", "P4")
VALID_LAYER_BUCKETS = frozenset({"DENSE_GUARD", "MODERATE", "SPARSE_COLD"})


class SchemaValidationError(ValueError):
    """Raised when an input or output artifact violates its strict JSON contract."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise SchemaValidationError(msg)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_router_stats_input(data: dict[str, Any]) -> None:
    _require(isinstance(data, dict), "router_stats must be a JSON object")
    for k in ("n_layers", "num_experts", "counts", "weight_sums"):
        _require(k in data, f"router_stats missing required key: {k}")
    n_layers = data["n_layers"]
    n_exp = data["num_experts"]
    _require(isinstance(n_layers, int) and n_layers == 20, f"expected n_layers=20, got {n_layers}")
    _require(isinstance(n_exp, int) and n_exp == 64, f"expected num_experts=64, got {n_exp}")
    for field in ("counts", "weight_sums"):
        mat_map = data[field]
        _require(isinstance(mat_map, dict) and len(mat_map) > 0, f"{field} must be non-empty dict")
        for req_g in (*INDIC_LANGS, "en"):
            _require(req_g in mat_map, f"{field} missing required group: {req_g}")
        for g, mat in mat_map.items():
            _require(isinstance(mat, list) and len(mat) == n_layers, f"{field}[{g}] must have {n_layers} layers")
            for li, row in enumerate(mat):
                _require(isinstance(row, list) and len(row) == n_exp, f"{field}[{g}][{li}] must have {n_exp} experts")
                for ei, val in enumerate(row):
                    _require(_is_num(val) and float(val) >= 0.0, f"{field}[{g}][{li}][{ei}] invalid value: {val}")


def validate_router_pareto_output(data: dict[str, Any]) -> None:
    _require(isinstance(data, dict), "router_pareto output must be a dict")
    req = (
        "schema_version", "source_sha256", "n_layers", "num_experts",
        "hard_pruning_enabled", "renormalization_guard", "entropy_by_group",
        "cross_lingual_jaccard_top16", "cold_tail_overlap", "pareto_frontier",
        "tier_assignments",
    )
    for k in req:
        _require(k in data, f"router_pareto missing key: {k}")
    _require(SHA256_RE.match(str(data["source_sha256"])) is not None, "invalid source_sha256")
    _require(data["hard_pruning_enabled"] is False, "hard_pruning_enabled must be False (tiering only)")
    _require(len(data["tier_assignments"]) == 20 * 64, "tier_assignments must cover all 1280 experts")
    seen_slots: set[tuple[int, int]] = set()
    for row in data["tier_assignments"]:
        slot = (row["layer"], row["expert"])
        _require(slot not in seen_slots, f"duplicate expert slot: {slot}")
        seen_slots.add(slot)
        _require(0 <= row["layer"] < 20 and 0 <= row["expert"] < 64, f"slot out of range: {slot}")
        _require(row["tier"] in ("T0_HOT", "T1_WARM", "T2_COOL", "T3_COLD"), f"invalid tier: {row['tier']}")
        _require(_is_num(row["indic_share"]) and _is_num(row["en_share"]), "non-finite share")
    _require(len(data["pareto_frontier"]) >= 3, "pareto_frontier must have >= 3 operating points")
    for pt in data["pareto_frontier"]:
        _require(_is_num(pt["est_total_gb"]) and pt["est_total_gb"] > 0, "invalid est_total_gb")
        _require(pt["hard_pruned_experts"] == 0, "hard_pruned_experts must be 0 to prevent router collapse")


def validate_imatrix_manifest_output(data: dict[str, Any]) -> None:
    _require(isinstance(data, dict), "imatrix_manifest must be a dict")
    req = (
        "schema_version", "seed", "corpus_file", "corpus_sha256",
        "total_blocks", "total_bytes", "by_group",
        "en_control_corpus_file", "en_control_sha256", "en_control_bytes",
        "matched_budget_ratio_en_vs_indic",
    )
    for k in req:
        _require(k in data, f"imatrix_manifest missing key: {k}")
    _require(SHA256_RE.match(str(data["corpus_sha256"])) is not None, "invalid corpus_sha256")
    _require(SHA256_RE.match(str(data["en_control_sha256"])) is not None, "invalid en_control_sha256")
    _require(isinstance(data["total_blocks"], int) and data["total_blocks"] > 0, "total_blocks must be > 0")
    _require(isinstance(data["total_bytes"], int) and data["total_bytes"] > 0, "total_bytes must be > 0")
    _require(isinstance(data["en_control_bytes"], int) and data["en_control_bytes"] > 0, "en_control_bytes must be > 0")
    ratio = data["matched_budget_ratio_en_vs_indic"]
    _require(_is_num(ratio) and 0.85 <= float(ratio) <= 1.15, f"matched_budget_ratio_en_vs_indic out of [0.85, 1.15]: {ratio}")
    for lg in (*INDIC_LANGS, *ROMAN_LANGS, "en"):
        _require(lg in data["by_group"] and data["by_group"][lg]["blocks"] > 0, f"missing/empty script group: {lg}")


def validate_tensor_type_manifest_output(data: dict[str, Any]) -> None:
    _require(isinstance(data, dict), "tensor_type_manifest must be a dict")
    req = (
        "schema_version", "source_router_stats_sha256", "anchor_pin_type",
        "anchored_tensor_count", "routed_expert_tensor_count",
        "hard_pruning_enabled", "layers", "profiles",
    )
    for k in req:
        _require(k in data, f"tensor_type_manifest missing key: {k}")
    _require(SHA256_RE.match(str(data["source_router_stats_sha256"])) is not None, "invalid source_router_stats_sha256")
    _require(data["anchor_pin_type"] == "Q6_K", f"anchor_pin_type must be Q6_K, got {data['anchor_pin_type']}")
    _require(data["anchored_tensor_count"] == 107, f"anchored_tensor_count must be 107, got {data['anchored_tensor_count']}")
    _require(data["routed_expert_tensor_count"] == 60, f"routed_expert_tensor_count must be 60, got {data['routed_expert_tensor_count']}")
    _require(data["hard_pruning_enabled"] is False, "hard_pruning_enabled must be False (tiering only)")

    layers = data["layers"]
    _require(isinstance(layers, list) and len(layers) == 20, "layers must contain 20 entries (blk.1..blk.20)")
    seen_blks: set[int] = set()
    for row in layers:
        blk = row.get("gguf_blk")
        _require(isinstance(blk, int) and 1 <= blk <= 20 and blk not in seen_blks, f"invalid or duplicate gguf_blk: {blk}")
        seen_blks.add(blk)
        _require(row.get("bucket") in VALID_LAYER_BUCKETS, f"invalid layer bucket: {row.get('bucket')}")
        _require(isinstance(row.get("edge_guarded"), bool), "edge_guarded must be bool")
        _require(isinstance(row.get("cold_indic_experts"), int) and 0 <= row["cold_indic_experts"] <= 64, "invalid cold_indic_experts")

    profiles = data["profiles"]
    _require(isinstance(profiles, dict), "profiles must be a dict")
    for pid in REQUIRED_PROFILE_IDS:
        _require(pid in profiles, f"profiles missing required profile: {pid}")
        prof = profiles[pid]
        _require(SHA256_RE.match(str(prof.get("recipe_sha256", ""))) is not None, f"{pid} invalid recipe_sha256")
        _require(prof.get("rule_count") == 167, f"{pid} rule_count must be 167, got {prof.get('rule_count')}")
        bucket_types = prof.get("bucket_types", {})
        for bname in VALID_LAYER_BUCKETS:
            pair = bucket_types.get(bname)
            _require(isinstance(pair, dict), f"{pid} missing bucket_types[{bname}]")
            for role in ("gate_up", "down"):
                tname = pair.get(role)
                _require(tname in VALID_TENSOR_TYPES, f"{pid} invalid ggml_type '{tname}' in {bname}.{role}")


def validate_ifeval_output(data: dict[str, Any]) -> None:
    _require(isinstance(data, dict), "ifeval output must be a dict")
    for k in (
        "schema_version", "source_samples_sha256", "n_prompts", "n_constraints",
        "prompt_level_strict_pct", "inst_level_strict_pct", "prompt_ci95",
        "inst_ci95", "unimplemented_constraints", "by_constraint_type",
    ):
        _require(k in data, f"ifeval output missing key: {k}")
    _require(SHA256_RE.match(str(data["source_samples_sha256"])) is not None, "invalid source_samples_sha256")
    _require(data["unimplemented_constraints"] == [], f"unimplemented constraints: {data['unimplemented_constraints']}")
    _require(0.0 <= data["prompt_level_strict_pct"] <= 100.0, "prompt_level_strict_pct out of bounds")
    _require(0.0 <= data["inst_level_strict_pct"] <= 100.0, "inst_level_strict_pct out of bounds")
