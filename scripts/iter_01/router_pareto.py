"""Stage 1: Router entropy, cross-lingual affinity, cold-tail overlap & mixed-precision Pareto frontier."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

from .schemas import (
    INDIC_LANGS,
    ROMAN_LANGS,
    validate_router_pareto_output,
    validate_router_stats_input,
)

# Param2-17B-A2.4B-Thinking parameter geometry (verified from config.json)
NON_EXPERT_PARAMS_B = 1.32
ROUTED_EXPERT_PARAMS_B = 16.09
PARAMS_PER_EXPERT_M = (ROUTED_EXPERT_PARAMS_B * 1000.0) / 1280.0
NON_EXPERT_BPW = 5.5

# Mixed-precision profiles (ZERO hard pruning: prevents sigmoid router renormalization collapse)
PARETO_PROFILES = [
    {
        "name": "P0_Uniform_Q4_K_M_baseline",
        "description": "Community baseline: uniform Q4_K_M across all 1,280 routed experts",
        "bpw": {"T0_HOT": 4.84, "T1_WARM": 4.84, "T2_COOL": 4.84, "T3_COLD": 4.84},
        "quant_types": {"T0_HOT": "Q4_K_M", "T1_WARM": "Q4_K_M", "T2_COOL": "Q4_K_M", "T3_COLD": "Q4_K_M"},
        "kl_risk": "baseline",
    },
    {
        "name": "P1_Conservative_Indic_Mix",
        "description": "Hot Indic Q5_K_M, warm Q4_K_M, cool Q3_K_M, cold-tail Q2_K (zero pruning)",
        "bpw": {"T0_HOT": 5.50, "T1_WARM": 4.50, "T2_COOL": 3.40, "T3_COLD": 2.60},
        "quant_types": {"T0_HOT": "Q5_K_M", "T1_WARM": "Q4_K_M", "T2_COOL": "Q3_K_M", "T3_COLD": "Q2_K"},
        "kl_risk": "very_low",
    },
    {
        "name": "P2_Balanced_Indic_Mix",
        "description": "Hot Indic Q4_K_M, warm Q3_K_M, cool IQ3_XS, cold-tail IQ2_S (zero pruning)",
        "bpw": {"T0_HOT": 4.60, "T1_WARM": 3.40, "T2_COOL": 3.10, "T3_COLD": 2.35},
        "quant_types": {"T0_HOT": "Q4_K_M", "T1_WARM": "Q3_K_M", "T2_COOL": "IQ3_XS", "T3_COLD": "IQ2_S"},
        "kl_risk": "low",
    },
    {
        "name": "P3_Aggressive_8GB_Laptop",
        "description": "Hot Indic Q4_K_S, warm IQ3_XS, cool IQ2_M, cold-tail IQ2_XS (zero pruning; pre-cliff)",
        "bpw": {"T0_HOT": 4.30, "T1_WARM": 3.10, "T2_COOL": 2.65, "T3_COLD": 2.15},
        "quant_types": {"T0_HOT": "Q4_K_S", "T1_WARM": "IQ3_XS", "T2_COOL": "IQ2_M", "T3_COLD": "IQ2_XS"},
        "kl_risk": "moderate_pre_cliff",
    },
    {
        "name": "P4_Ultra_Edge_Indic_Tiered",
        "description": "Hot Indic Q3_K_M, warm IQ2_M, cool IQ2_XS, cold-tail IQ2_XXS (near KL cliff; requires imatrix)",
        "bpw": {"T0_HOT": 3.40, "T1_WARM": 2.65, "T2_COOL": 2.15, "T3_COLD": 1.95},
        "quant_types": {"T0_HOT": "Q3_K_M", "T1_WARM": "IQ2_M", "T2_COOL": "IQ2_XS", "T3_COLD": "IQ2_XXS"},
        "kl_risk": "high_near_cliff",
    },
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _norm_entropy(vec: list[float]) -> float:
    tot = sum(vec)
    if tot <= 0.0:
        return 0.0
    max_h = math.log(len(vec))
    h = 0.0
    for v in vec:
        if v > 0.0:
            p = v / tot
            h -= p * math.log(p)
    return h / max_h


def _normalize(vec: list[float]) -> list[float]:
    tot = sum(vec)
    if tot <= 0.0:
        return [0.0] * len(vec)
    return [v / tot for v in vec]


def run_router_pareto(router_stats_path: Path, out_dir: Path) -> dict[str, Any]:
    raw = json.loads(router_stats_path.read_text(encoding="utf-8"))
    validate_router_stats_input(raw)

    n_layers: int = raw["n_layers"]
    n_exp: int = raw["num_experts"]
    counts: dict[str, list[list[float]]] = raw["counts"]
    weights: dict[str, list[list[float]]] = raw["weight_sums"]
    groups = sorted(counts.keys())

    entropy_by_group: dict[str, dict[str, Any]] = {}
    for g in groups:
        c_ents = [_norm_entropy(counts[g][li]) for li in range(n_layers)]
        w_ents = [_norm_entropy(weights[g][li]) for li in range(n_layers)]
        entropy_by_group[g] = {
            "count_entropy_mean": round(statistics.mean(c_ents), 4),
            "count_entropy_min": round(min(c_ents), 4),
            "weight_entropy_mean": round(statistics.mean(w_ents), 4),
            "weight_entropy_per_layer": [round(x, 4) for x in w_ents],
        }

    focus_langs = [*INDIC_LANGS, "en"]
    top16: dict[str, list[set[int]]] = {}
    for lg in focus_langs:
        top16[lg] = [
            set(sorted(range(n_exp), key=lambda e, r=weights[lg][li]: r[e], reverse=True)[:16])
            for li in range(n_layers)
        ]

    jaccard_matrix: dict[str, dict[str, float]] = {}
    indic_vs_indic_vals: list[float] = []
    indic_vs_en_vals: list[float] = []
    for a in focus_langs:
        jaccard_matrix[a] = {}
        for b in focus_langs:
            j = statistics.mean(
                len(top16[a][li] & top16[b][li]) / max(1, len(top16[a][li] | top16[b][li]))
                for li in range(n_layers)
            )
            jaccard_matrix[a][b] = round(j, 4)
            if a in INDIC_LANGS and b in INDIC_LANGS and a < b:
                indic_vs_indic_vals.append(j)
            elif a in INDIC_LANGS and b == "en":
                indic_vs_en_vals.append(j)

    eps = 1e-6
    expert_rows: list[dict[str, Any]] = []
    cold_all_indic = 0
    cold_indic_hot_en = 0
    cold_per_layer: list[int] = []

    for li in range(n_layers):
        indic_w = [sum(weights[lg][li][e] for lg in INDIC_LANGS) for e in range(n_exp)]
        roman_w = [sum(weights[lg][li][e] for lg in ROMAN_LANGS if lg in weights) for e in range(n_exp)]
        en_w = weights["en"][li]
        math_w = weights.get("domain:math", weights["en"])[li]

        p_indic = _normalize(indic_w)
        p_roman = _normalize(roman_w)
        p_en = _normalize(en_w)
        p_math = _normalize(math_w)

        layer_cold = 0
        edge_mult = 1.15 if li in (0, n_layers - 1) else 1.0

        for e in range(n_exp):
            is_cold_indic = p_indic[e] < 0.005
            is_hot_en = p_en[e] > 0.015
            if is_cold_indic:
                layer_cold += 1
                cold_all_indic += 1
                if is_hot_en:
                    cold_indic_hot_en += 1

            affinity = math.log2((p_indic[e] + eps) / (p_en[e] + eps))
            importance = edge_mult * max(p_indic[e], 0.60 * p_roman[e], 0.50 * p_math[e], 0.25 * p_en[e])
            expert_rows.append({
                "layer": li,
                "expert": e,
                "indic_share": round(p_indic[e], 6),
                "roman_share": round(p_roman[e], 6),
                "en_share": round(p_en[e], 6),
                "math_share": round(p_math[e], 6),
                "affinity_log2_indic_vs_en": round(affinity, 3),
                "importance_score": round(importance, 6),
                "cold_indic_lt_0_5pct": is_cold_indic,
                "english_only_candidate": is_cold_indic and is_hot_en,
            })
        cold_per_layer.append(layer_cold)

    ranked = sorted(expert_rows, key=lambda r: (-r["importance_score"], r["layer"], r["expert"]))
    n_total = len(ranked)
    tier_counts = {"T0_HOT": 0, "T1_WARM": 0, "T2_COOL": 0, "T3_COLD": 0}
    for rank_idx, row in enumerate(ranked):
        frac = rank_idx / n_total
        if row["cold_indic_lt_0_5pct"] and row["math_share"] <= 0.02:
            tier = "T3_COLD"
        elif frac < 0.15:
            tier = "T0_HOT"
        elif frac < 0.60:
            tier = "T1_WARM"
        elif frac < 0.85:
            tier = "T2_COOL"
        else:
            tier = "T3_COLD"
        row["rank"] = rank_idx + 1
        row["tier"] = tier
        tier_counts[tier] += 1

    tier_assignments = sorted(ranked, key=lambda r: (r["layer"], r["expert"]))

    bf16_gb = 34.30
    non_exp_gb = (NON_EXPERT_PARAMS_B * 1e9 * NON_EXPERT_BPW) / (8.0 * 1e9)
    pareto_frontier: list[dict[str, Any]] = []
    for prof in PARETO_PROFILES:
        exp_gb = sum(
            (tier_counts[t] * PARAMS_PER_EXPERT_M * 1e6 * prof["bpw"][t]) / (8.0 * 1e9)
            for t in tier_counts
        )
        total_gb = non_exp_gb + exp_gb
        avg_exp_bpw = sum(tier_counts[t] * prof["bpw"][t] for t in tier_counts) / n_total
        hot_gb = non_exp_gb + sum(
            (tier_counts[t] * PARAMS_PER_EXPERT_M * 1e6 * prof["bpw"][t]) / (8.0 * 1e9)
            for t in ("T0_HOT", "T1_WARM")
        )
        pareto_frontier.append({
            "profile": prof["name"],
            "description": prof["description"],
            "quant_types": prof["quant_types"],
            "avg_expert_bpw": round(avg_exp_bpw, 3),
            "est_total_gb": round(total_gb, 2),
            "est_hot_resident_gb": round(hot_gb, 2),
            "reduction_vs_bf16_pct": round((1.0 - total_gb / bf16_gb) * 100.0, 2),
            "hard_pruned_experts": 0,
            "kl_risk": prof["kl_risk"],
        })

    result = {
        "schema_version": "iter_01.router_pareto.v1",
        "source_file": str(router_stats_path.name),
        "source_sha256": _sha256(router_stats_path),
        "n_layers": n_layers,
        "num_experts": n_exp,
        "hard_pruning_enabled": False,
        "renormalization_guard": "All 64 routed experts retained per layer (>= IQ2_XXS/IQ2_XS) to prevent sigmoid router renormalization collapse.",
        "summary": {
            "mean_indic_vs_indic_jaccard_top16": round(statistics.mean(indic_vs_indic_vals), 4),
            "mean_indic_vs_en_jaccard_top16": round(statistics.mean(indic_vs_en_vals), 4),
            "cross_lingual_separation_ratio": round(
                statistics.mean(indic_vs_indic_vals) / max(1e-9, statistics.mean(indic_vs_en_vals)), 3
            ),
            "tier_counts": tier_counts,
        },
        "entropy_by_group": entropy_by_group,
        "cross_lingual_jaccard_top16": jaccard_matrix,
        "cold_tail_overlap": {
            "threshold_indic_weight_share": 0.005,
            "total_cold_indic_experts": cold_all_indic,
            "total_cold_indic_pct": round(100.0 * cold_all_indic / n_total, 2),
            "cold_indic_but_hot_en_experts": cold_indic_hot_en,
            "cold_per_layer": cold_per_layer,
        },
        "pareto_frontier": pareto_frontier,
        "tier_assignments": tier_assignments,
    }
    validate_router_pareto_output(result)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "router_pareto.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    md = [
        "# iter_01 — Router Pareto Analysis & Mixed-Precision Tiering",
        "",
        f"- **Source SHA-256:** `{result['source_sha256'][:16]}...` | **Hard pruning:** `False` (zero router renormalization collapse)",
        f"- **Cross-lingual top-16 Jaccard:** Indic↔Indic **`{result['summary']['mean_indic_vs_indic_jaccard_top16']}`** vs Indic↔EN **`{result['summary']['mean_indic_vs_en_jaccard_top16']}`** (**`{result['summary']['cross_lingual_separation_ratio']}×`** separation)",
        f"- **Cold-tail (<0.5% Indic weight share):** **`{cold_all_indic} / 1280` ({result['cold_tail_overlap']['total_cold_indic_pct']}%)**, of which **`{cold_indic_hot_en}`** are English-hot (>1.5% EN share)",
        f"- **Tier split (all 1,280 experts retained):** `T0_HOT={tier_counts['T0_HOT']}`, `T1_WARM={tier_counts['T1_WARM']}`, `T2_COOL={tier_counts['T2_COOL']}`, `T3_COLD={tier_counts['T3_COLD']}`",
        "",
        "## Mixed-Precision Pareto Frontier (Pre-KL-Cliff Estimates vs 34.30 GB bf16)",
        "",
        "| Profile | Avg Expert BPW | Est. Total GB | Est. Hot-Resident GB | Reduction vs bf16 | Hard Pruned | KL Risk |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for pt in pareto_frontier:
        md.append(
            f"| `{pt['profile']}` | {pt['avg_expert_bpw']:.2f} | **{pt['est_total_gb']:.2f} GB** | "
            f"{pt['est_hot_resident_gb']:.2f} GB | {pt['reduction_vs_bf16_pct']:.1f}% | "
            f"{pt['hard_pruned_experts']} | `{pt['kl_risk']}` |"
        )
    (out_dir / "router_pareto.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return result
