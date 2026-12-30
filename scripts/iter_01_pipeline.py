#!/usr/bin/env python3
"""
Idempotent, CPU-only iter_01 pipeline with strict JSON schema validation.

Stages:
  1. Router Pareto analysis & mixed-precision tiering (zero hard pruning)
  2. Stratified multi-script Indic imatrix + matched-budget EN control corpus assembly
  3. Deterministic regex/AST IFEval strict grading (prompt_level_strict & inst_level_strict)
  4. Anchored llama-quantize tensor-type recipe generation (107 Q6_K anchors + 60 routed tensors)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from iter_01.build_imatrix_corpus import build_imatrix_corpus
from iter_01.grade_ifeval import run_grade_ifeval
from iter_01.router_pareto import run_router_pareto
from iter_01.tensor_type_gen import run_tensor_type_gen

sys.stdout.reconfigure(encoding="utf-8")


def _file_hashes(out_dir: Path) -> dict[str, str]:
    names = [
        "router_pareto.json",
        "router_pareto.md",
        "indic_imatrix_corpus.txt",
        "en_imatrix_corpus.txt",
        "imatrix_manifest.json",
        "ifeval_strict.json",
        "ifeval_strict.md",
        "tensor_types_P1.txt",
        "tensor_types_P2.txt",
        "tensor_types_P3.txt",
        "tensor_types_P4.txt",
        "tensor_type_manifest.json",
        "tensor_type_summary.md",
    ]
    return {n: hashlib.sha256((out_dir / n).read_bytes()).hexdigest() for n in names if (out_dir / n).exists()}


def main() -> None:
    p = argparse.ArgumentParser(description="Run idempotent CPU-only iter_01 pipeline.")
    p.add_argument("--router-stats", default=str(ROOT / "results" / "a100_baseline" / "router_stats.json"))
    p.add_argument("--tier-f", default=str(ROOT / "evals" / "tier_F.jsonl"))
    p.add_argument("--bf16-samples", default=str(ROOT / "results" / "a100_baseline" / "bf16_samples.jsonl"))
    p.add_argument("--out-dir", default=str(ROOT / "results" / "iter_01"))
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Running router Pareto & mixed-precision tiering...", flush=True)
    pareto = run_router_pareto(Path(args.router_stats), out_dir)
    print(
        f"  -> OK | Indic-Indic Jaccard={pareto['summary']['mean_indic_vs_indic_jaccard_top16']} vs "
        f"Indic-EN={pareto['summary']['mean_indic_vs_en_jaccard_top16']} "
        f"({pareto['summary']['cross_lingual_separation_ratio']}x) | "
        f"cold={pareto['cold_tail_overlap']['total_cold_indic_experts']}/1280 "
        f"(en_hot={pareto['cold_tail_overlap']['cold_indic_but_hot_en_experts']})",
        flush=True,
    )

    print("[2/4] Assembling stratified Indic + matched-budget EN imatrix corpora...", flush=True)
    im = build_imatrix_corpus(Path(args.tier_f), out_dir)
    print(
        f"  -> OK | indic={im['total_blocks']} blocks / {im['total_bytes']} B | "
        f"en={im['en_control_blocks']} blocks / {im['en_control_bytes']} B "
        f"(ratio={im['matched_budget_ratio_en_vs_indic']:.4f})",
        flush=True,
    )

    print("[3/4] Grading 300 saved bf16 IFEval outputs (strict regex/AST)...", flush=True)
    ifev = run_grade_ifeval(Path(args.tier_f), Path(args.bf16_samples), out_dir)
    print(
        f"  -> OK | prompt_level_strict={ifev['prompt_level_strict_pct']:.2f}% "
        f"({ifev['prompt_level_strict_passed']}/{ifev['n_prompts']}) | "
        f"inst_level_strict={ifev['inst_level_strict_pct']:.2f}% "
        f"({ifev['inst_level_strict_passed']}/{ifev['n_constraints']})",
        flush=True,
    )

    print("[4/4] Generating anchored llama-quantize tensor-type recipes (P1-P4)...", flush=True)
    tt = run_tensor_type_gen(Path(args.router_stats), out_dir)
    bc = tt["bucket_counts"]
    print(
        f"  -> OK | anchors={tt['anchored_tensor_count']} ({tt['anchor_pin_type']}) | "
        f"routed={tt['routed_expert_tensor_count']} | "
        f"DENSE_GUARD={bc['DENSE_GUARD']} MODERATE={bc['MODERATE']} SPARSE_COLD={bc['SPARSE_COLD']}",
        flush=True,
    )

    hashes = _file_hashes(out_dir)
    (out_dir / "artifact_checksums.json").write_text(
        json.dumps(hashes, indent=2, sort_keys=True), encoding="utf-8", newline="\n"
    )
    print(f"[done] All 4 stages schema-validated ({len(hashes)} artifacts) -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
