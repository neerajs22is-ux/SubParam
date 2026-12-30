"""Stage 2: Assemble deterministic, stratified multi-script calibration corpus for Indic imatrix."""

from __future__ import annotations

import hashlib
import json
import random
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from .schemas import INDIC_LANGS, ROMAN_LANGS, validate_imatrix_manifest_output

SEED = 42
QUOTA_PER_INDIC_LANG = 40
QUOTA_PER_ROMAN_LANG = 25
QUOTA_EN = 80


def _norm_block(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(text.strip().split()))


def _format_item_block(it: dict[str, Any]) -> str:
    raw_txt = it["prompt"]
    if it.get("choices"):
        raw_txt = f"{raw_txt} " + " | ".join(str(c) for c in it["choices"][:4])
    return _norm_block(raw_txt)


def _build_matched_en_corpus(
    en_items: list[dict[str, Any]],
    target_bytes: int,
) -> tuple[list[str], dict[str, int]]:
    pool = sorted(en_items, key=lambda x: x["id"])
    rng = random.Random(f"{SEED}:imatrix:en_control")
    rng.shuffle(pool)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in pool:
        by_task[it["task"]].append(it)
    task_names = sorted(by_task.keys())

    low_bytes = int(target_bytes * 0.96)
    high_bytes = int(target_bytes * 1.03)
    picked: list[str] = []
    seen_hashes: set[str] = set()
    by_task_counts: dict[str, int] = defaultdict(int)
    cur_bytes = 1  # trailing "\n"

    idx = 0
    while cur_bytes < low_bytes:
        progressed = False
        for tn in task_names:
            if idx < len(by_task[tn]):
                progressed = True
                clean = _format_item_block(by_task[tn][idx])
                h = hashlib.sha256(clean.encode("utf-8")).hexdigest()
                if not clean or h in seen_hashes:
                    continue
                sep = 2 if picked else 0
                add_bytes = sep + len(clean.encode("utf-8"))
                if cur_bytes + add_bytes > high_bytes:
                    continue
                seen_hashes.add(h)
                picked.append(clean)
                by_task_counts[tn] += 1
                cur_bytes += add_bytes
                if cur_bytes >= target_bytes:
                    break
        if not progressed or cur_bytes >= target_bytes:
            break
        idx += 1

    return picked, dict(sorted(by_task_counts.items()))


def build_imatrix_corpus(tier_f_path: Path, out_dir: Path) -> dict[str, Any]:
    items = [json.loads(ln) for ln in tier_f_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_lang[str(it["lang"])].append(it)

    quotas: dict[str, int] = {
        **{lg: QUOTA_PER_INDIC_LANG for lg in INDIC_LANGS},
        **{lg: QUOTA_PER_ROMAN_LANG for lg in ROMAN_LANGS},
        "en": QUOTA_EN,
    }

    selected_blocks: list[str] = []
    seen_hashes: set[str] = set()
    by_group_stats: dict[str, dict[str, int]] = {}

    for lg in sorted(quotas.keys()):
        pool = sorted(by_lang.get(lg, []), key=lambda x: x["id"])
        rng = random.Random(f"{SEED}:imatrix:{lg}")
        rng.shuffle(pool)
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in pool:
            by_task[it["task"]].append(it)
        task_names = sorted(by_task.keys())

        picked: list[str] = []
        idx = 0
        target_n = quotas[lg]
        while len(picked) < target_n:
            progressed = False
            for tn in task_names:
                if idx < len(by_task[tn]) and len(picked) < target_n:
                    clean = _format_item_block(by_task[tn][idx])
                    h = hashlib.sha256(clean.encode("utf-8")).hexdigest()
                    if clean and h not in seen_hashes:
                        seen_hashes.add(h)
                        picked.append(clean)
                    progressed = True
            if not progressed:
                break
            idx += 1

        selected_blocks.extend(picked)
        b_bytes = sum(len(b.encode("utf-8")) for b in picked)
        b_words = sum(len(b.split()) for b in picked)
        by_group_stats[lg] = {"blocks": len(picked), "bytes": b_bytes, "words": b_words}

    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = out_dir / "indic_imatrix_corpus.txt"
    corpus_text = "\n\n".join(selected_blocks) + "\n"
    corpus_bytes = corpus_text.encode("utf-8")
    corpus_path.write_bytes(corpus_bytes)
    corpus_sha = hashlib.sha256(corpus_bytes).hexdigest()

    en_blocks, en_by_task = _build_matched_en_corpus(by_lang.get("en", []), target_bytes=len(corpus_bytes))
    en_corpus_path = out_dir / "en_imatrix_corpus.txt"
    en_corpus_text = "\n\n".join(en_blocks) + "\n"
    en_corpus_bytes = en_corpus_text.encode("utf-8")
    en_corpus_path.write_bytes(en_corpus_bytes)
    en_corpus_sha = hashlib.sha256(en_corpus_bytes).hexdigest()

    ratio = len(en_corpus_bytes) / max(1, len(corpus_bytes))
    manifest = {
        "schema_version": "iter_01.imatrix_manifest.v2",
        "seed": SEED,
        "source_suite": tier_f_path.name,
        "corpus_file": corpus_path.name,
        "corpus_sha256": corpus_sha,
        "total_blocks": len(selected_blocks),
        "total_bytes": len(corpus_bytes),
        "total_words": sum(v["words"] for v in by_group_stats.values()),
        "by_group": by_group_stats,
        "en_control_corpus_file": en_corpus_path.name,
        "en_control_sha256": en_corpus_sha,
        "en_control_blocks": len(en_blocks),
        "en_control_words": sum(len(b.split()) for b in en_blocks),
        "en_control_bytes": len(en_corpus_bytes),
        "en_control_by_task": en_by_task,
        "matched_budget_ratio_en_vs_indic": round(ratio, 4),
    }
    validate_imatrix_manifest_output(manifest)
    (out_dir / "imatrix_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8", newline="\n"
    )
    return manifest
