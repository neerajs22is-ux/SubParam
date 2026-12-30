#!/usr/bin/env python3
"""
Build frozen, nested, seed-42 benchmark suites (Tier L / P / F) for SubToken.

All prompts match BharatGen's `bgen-custom-tasks` (lm-evaluation-harness) where verified.
Every tier is a strict nested subset of the larger tier so comparisons across
local laptop (Tier L), pilot Colab (Tier P), and reference A100/L4 (Tier F) are paired.

Outputs:
  evals/tier_F.jsonl        (frozen reference set, ~8k-10k items)
  evals/tier_P.jsonl        (pilot Colab subset, ~3k items)
  evals/tier_L.jsonl        (local laptop subset, ~1k items)
  evals/suite_summary.json  (counts, SHA-256 hashes, source status, warnings)
"""

import hashlib
import json
import random
import sys
import urllib.request
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from datasets import get_dataset_config_names, load_dataset

sys.stdout.reconfigure(encoding="utf-8")

SEED = 42
INDIC_LANGS = ["bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"]
ROMAN_LANGS = ["hi_roman", "kn_roman", "ta_roman", "bn_roman"]

OUT_DIR = Path(__file__).resolve().parent.parent / "evals"

# Per-task quotas: (Tier F, Tier P, Tier L)
MCQ_QUOTA = (1000, 300, 100)       # 100/lang for 10-lang Indic in Tier F, 30/lang P, 10/lang L
GEN_QUOTA = (300, 100, 30)         # generative / thinking-on tasks
ROMAN_QUOTA = (120, 40, 20)        # 30/lang in F across 4 romanized langs


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_tiers(items: list[dict], f_n: int, p_n: int, l_n: int, rng: random.Random) -> list[dict]:
    """Deterministically shuffle and tag items with nested tier membership."""
    pool = list(items)
    rng.shuffle(pool)
    selected = pool[: min(f_n, len(pool))]
    for i, item in enumerate(selected):
        item["in_F"] = True
        item["in_P"] = i < p_n
        item["in_L"] = i < l_n
    return selected


def assign_stratified_tiers(
    by_group: dict[str, list[dict]], f_total: int, p_total: int, l_total: int, seed_tag: str
) -> list[dict]:
    """Stratify evenly across language groups so every tier preserves script diversity."""
    groups = sorted(by_group.keys())
    n_g = max(1, len(groups))
    f_per = max(1, f_total // n_g)
    p_per = max(1, p_total // n_g)
    l_per = max(1, l_total // n_g)
    out = []
    for g in groups:
        rng = random.Random(f"{SEED}:{seed_tag}:{g}")
        out.extend(assign_tiers(by_group[g], f_per, p_per, l_per, rng))
    return out


def build_arc_indic():
    by_lang = {}
    for lang in INDIC_LANGS:
        ds = load_dataset("sarvamai/arc-challenge-indic", lang, split="test")
        rows = []
        for idx, r in enumerate(ds):
            choices = r["choices"]
            labels = choices["label"]
            texts = choices["text"]
            ak = r["answerKey"]
            if ak not in labels:
                continue
            target_idx = labels.index(ak)
            rows.append({
                "id": f"arc_indic:{lang}:{r.get('id', idx)}",
                "layer": "A",
                "task": "arc_challenge_indic",
                "lang": lang,
                "output_type": "multiple_choice",
                "prompt": f"Question: {r['question']}\nAnswer:",
                "choices": list(texts),
                "target": target_idx,
                "source_dataset": "sarvamai/arc-challenge-indic",
                "source_split": f"{lang}/test",
            })
        by_lang[lang] = rows
    return assign_stratified_tiers(by_lang, *MCQ_QUOTA, seed_tag="arc_indic")


def build_triviaqa_indic():
    by_lang = {}
    for lang in INDIC_LANGS:
        ds = load_dataset("sarvamai/trivia-qa-indic-mcq", lang, split="validation", streaming=True)
        rows = []
        for idx, r in enumerate(ds):
            if idx >= 400:  # bounded sample from 17,944/lang stream
                break
            ch = r.get("choices") or []
            if len(ch) != 4:
                continue
            q = (r.get("question") or "").strip()
            ans = int(r["answer"])
            rows.append({
                "id": f"triviaqa_indic:{lang}:{idx}",
                "layer": "A",
                "task": "triviaqa_indic_mcq",
                "lang": lang,
                "output_type": "multiple_choice",
                "prompt": f"{q}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:",
                "choices": ["A", "B", "C", "D"],
                "target": ans,
                "source_dataset": "sarvamai/trivia-qa-indic-mcq",
                "source_split": f"{lang}/validation",
            })
        by_lang[lang] = rows
    return assign_stratified_tiers(by_lang, *MCQ_QUOTA, seed_tag="triviaqa_indic")


def build_indic_boolq():
    # Per BharatGen's bgen-custom-tasks/lm_eval/tasks/indic/indic_boolq/boolq.py,
    # their code reads the `train` split and filters by language.startswith(code).
    lang_map = {
        "bn": "bn", "gu": "gu", "hi": "hi", "kn": "kn", "ml": "ml",
        "mr": "mr", "or": "or", "pa": "pa", "ta": "ta", "te": "te",
    }
    by_lang = defaultdict(list)
    seen = set()
    need_per_lang = 200  # collect up to 200 per lang from stream, then sample 100
    ds = load_dataset("sarvamai/boolq-indic", split="train", streaming=True)
    for idx, r in enumerate(ds):
        if len(seen) == len(INDIC_LANGS) or idx >= 200000:
            break
        raw_lang = str(r.get("language") or "").strip().lower()
        code = None
        for c in INDIC_LANGS:
            if raw_lang.startswith(lang_map[c]):
                code = c
                break
        if code is None or code in seen:
            continue
        ans = r.get("answer")
        target = 1 if ans in (True, 1, "yes", "Yes", "true", "True") else 0
        by_lang[code].append({
            "id": f"indic_boolq:{code}:{idx}",
            "layer": "A",
            "task": "indic_boolq",
            "lang": code,
            "output_type": "multiple_choice",
            "prompt": f"{r['passage']}\nQuestion: {r['question']}?\nAnswer:",
            "choices": ["no", "yes"],
            "target": target,
            "source_dataset": "sarvamai/boolq-indic",
            "source_split": "train",
        })
        if len(by_lang[code]) >= need_per_lang:
            seen.add(code)
    missing = [c for c in INDIC_LANGS if not by_lang.get(c)]
    items = assign_stratified_tiers(by_lang, *MCQ_QUOTA, seed_tag="indic_boolq") if by_lang else []
    note = f"missing_langs={missing}" if missing else "all_10_langs_found"
    return items, note


def build_sanskriti():
    ds = load_dataset("13ari/Sanskriti", split="train")
    rows = []
    for idx, r in enumerate(ds):
        opts = [r.get(f"option{k}") for k in (1, 2, 3, 4)]
        if any(not o for o in opts):
            continue
        ans_raw = str(r.get("answer") or "").strip()
        target = None
        if ans_raw in ("1", "2", "3", "4"):
            target = int(ans_raw) - 1
        elif ans_raw in ("option1", "option2", "option3", "option4"):
            target = int(ans_raw[-1]) - 1
        else:
            for j, o in enumerate(opts):
                if str(o).strip() == ans_raw:
                    target = j
                    break
        if target is None:
            continue
        rows.append({
            "id": f"sanskriti:{idx}",
            "layer": "A",
            "task": "sanskriti",
            "lang": "en",
            "output_type": "multiple_choice",
            "prompt": f"Question: {r['question']}\nAnswer:",
            "choices": [str(o).strip() for o in opts],
            "target": target,
            "source_dataset": "13ari/Sanskriti",
            "source_split": "train",
            "meta": {"state": r.get("state"), "attribute": r.get("attribute")},
        })
    return assign_tiers(rows, *MCQ_QUOTA, random.Random(f"{SEED}:sanskriti"))


def build_mmlu_hi():
    configs = [c for c in get_dataset_config_names("neuralmagic/mmlu_hi") if c != "all"]
    rows = []
    for cfg in sorted(configs):
        try:
            ds = load_dataset("neuralmagic/mmlu_hi", cfg, split="test")
        except Exception:
            continue
        for idx, r in enumerate(ds):
            ch = r.get("choices") or []
            if len(ch) != 4:
                continue
            ans_raw = str(r["answer"]).strip().upper()
            if ans_raw in ("A", "B", "C", "D"):
                target = "ABCD".index(ans_raw)
            elif ans_raw in ("0", "1", "2", "3"):
                target = int(ans_raw)
            else:
                continue
            rows.append({
                "id": f"mmlu_hi:{cfg}:{idx}",
                "layer": "A",
                "task": "mmlu_hi",
                "lang": "hi",
                "output_type": "multiple_choice",
                "prompt": f"{r['question'].strip()}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:",
                "choices": ["A", "B", "C", "D"],
                "target": target,
                "source_dataset": "neuralmagic/mmlu_hi",
                "source_split": f"{cfg}/test",
            })
    return assign_tiers(rows, *MCQ_QUOTA, random.Random(f"{SEED}:mmlu_hi"))


def build_hellaswag_hi():
    ds = load_dataset("Thanmay/hellaswag-hi", split="validation")
    rows = []
    for idx, r in enumerate(ds):
        endings = [r.get(f"itv2 hi {k}") for k in range(4)]
        if any(e is None or not str(e).strip() for e in endings):
            continue
        label = r.get("label")
        if label is None or str(label).strip() == "":
            continue
        rows.append({
            "id": f"hellaswag_hi:{idx}:{r.get('ind', idx)}",
            "layer": "A",
            "task": "hellaswag_hi",
            "lang": "hi",
            "output_type": "multiple_choice",
            "prompt": f"{r.get('ctx', '').strip()}",
            "choices": [str(e).strip() for e in endings],
            "target": int(label),
            "source_dataset": "Thanmay/hellaswag-hi",
            "source_split": "validation",
        })
    return assign_tiers(rows, *MCQ_QUOTA, random.Random(f"{SEED}:hellaswag_hi"))


def build_winogrande():
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    rows = []
    for idx, r in enumerate(ds):
        ans = str(r.get("answer") or "").strip()
        if ans not in ("1", "2"):
            continue
        rows.append({
            "id": f"winogrande:{idx}",
            "layer": "A",
            "task": "winogrande",
            "lang": "en",
            "output_type": "multiple_choice",
            "prompt": r["sentence"],
            "choices": [r["option1"], r["option2"]],
            "target": int(ans) - 1,
            "source_dataset": "allenai/winogrande",
            "source_split": "winogrande_xl/validation",
        })
    return assign_tiers(rows, *MCQ_QUOTA, random.Random(f"{SEED}:winogrande"))


def build_truthfulqa():
    ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
    rows = []
    for idx, r in enumerate(ds):
        mc1 = r["mc1_targets"]
        choices = mc1["choices"]
        labels = mc1["labels"]
        if 1 not in labels:
            continue
        rows.append({
            "id": f"truthfulqa:{idx}",
            "layer": "A",
            "task": "truthfulqa_mc1",
            "lang": "en",
            "output_type": "multiple_choice",
            "prompt": f"Q: {r['question']}\nA:",
            "choices": list(choices),
            "target": labels.index(1),
            "source_dataset": "truthfulqa/truthful_qa",
            "source_split": "multiple_choice/validation",
        })
    return assign_tiers(rows, *MCQ_QUOTA, random.Random(f"{SEED}:truthfulqa"))


def build_triviaqa_en():
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation", streaming=True)
    rows = []
    for idx, r in enumerate(ds):
        if idx >= 1500:
            break
        ans = r.get("answer") or {}
        val = ans.get("value")
        aliases = ans.get("normalized_aliases") or []
        if not val:
            continue
        rows.append({
            "id": f"triviaqa_en:{idx}:{r.get('question_id', idx)}",
            "layer": "A",
            "task": "triviaqa_en",
            "lang": "en",
            "output_type": "generate_until",
            "prompt": f"Question: {r['question']}\nAnswer:",
            "target": val,
            "aliases": aliases,
            "source_dataset": "mandarjoshi/trivia_qa",
            "source_split": "rc.nocontext/validation",
        })
    return assign_tiers(rows, *GEN_QUOTA, random.Random(f"{SEED}:triviaqa_en"))


def build_ifeval():
    ds = load_dataset("google/IFEval", split="train")
    rows = []
    for idx, r in enumerate(ds):
        rows.append({
            "id": f"ifeval:{r.get('key', idx)}",
            "layer": "A",
            "task": "ifeval",
            "lang": "en",
            "output_type": "generate_until",
            "prompt": r["prompt"],
            "instruction_id_list": r.get("instruction_id_list", []),
            "kwargs": r.get("kwargs", []),
            "source_dataset": "google/IFEval",
            "source_split": "train",
        })
    return assign_tiers(rows, *GEN_QUOTA, random.Random(f"{SEED}:ifeval"))


def build_gsm8k_indic():
    by_lang = {}
    for lang in INDIC_LANGS:
        ds = load_dataset("sarvamai/gsm8k-indic", lang, split="test")
        rows = []
        for idx, r in enumerate(ds):
            rows.append({
                "id": f"gsm8k_indic:{lang}:{idx}",
                "layer": "B",
                "task": "gsm8k_indic",
                "lang": lang,
                "output_type": "generate_until",
                "prompt": f"Question: {r['question']}\nAnswer:",
                "target": r.get("answer", ""),
                "source_dataset": "sarvamai/gsm8k-indic",
                "source_split": f"{lang}/test",
            })
        by_lang[lang] = rows
    items = assign_stratified_tiers(by_lang, *GEN_QUOTA, seed_tag="gsm8k_indic")

    # Romanized (Hinglish/code-switched style) slice
    by_roman = {}
    for lang in ROMAN_LANGS:
        try:
            ds = load_dataset("sarvamai/gsm8k-indic", lang, split="test")
        except Exception:
            continue
        rows = []
        for idx, r in enumerate(ds):
            rows.append({
                "id": f"gsm8k_indic_roman:{lang}:{idx}",
                "layer": "B",
                "task": "gsm8k_indic_roman",
                "lang": lang,
                "output_type": "generate_until",
                "prompt": f"Question: {r['question']}\nAnswer:",
                "target": r.get("answer", ""),
                "source_dataset": "sarvamai/gsm8k-indic",
                "source_split": f"{lang}/test",
            })
        by_roman[lang] = rows
    if by_roman:
        items.extend(assign_stratified_tiers(by_roman, *ROMAN_QUOTA, seed_tag="gsm8k_indic_roman"))
    return items


def build_logiqa():
    ds = load_dataset("hails/agieval-logiqa-en", split="test")
    rows = []
    for idx, r in enumerate(ds):
        choices = list(r.get("choices") or [])
        gold = r.get("gold")
        if not choices or gold is None:
            continue
        target = int(gold[0]) if isinstance(gold, list) else int(gold)
        if not (0 <= target < len(choices)):
            continue
        rows.append({
            "id": f"logiqa:{idx}",
            "layer": "A",
            "task": "logiqa",
            "lang": "en",
            "output_type": "multiple_choice",
            "prompt": f"{str(r['query']).strip()}\nAnswer:",
            "choices": [str(c) for c in choices],
            "target": target,
            "source_dataset": "hails/agieval-logiqa-en",
            "source_split": "test",
        })
    return assign_tiers(rows, *MCQ_QUOTA, random.Random(f"{SEED}:logiqa"))


def build_when2call():
    url = "https://raw.githubusercontent.com/Bharatgen-Tech/lm-evaluation-harness/bgen-custom-tasks/lm_eval/tasks/when2call/when2call_test_mcq.jsonl"
    cache = OUT_DIR / "_cache_when2call.jsonl"
    if not cache.exists():
        with urllib.request.urlopen(url, timeout=30) as resp:
            cache.write_bytes(resp.read())
    rows = []
    for idx, line in enumerate(cache.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        item = json.loads(line)
        answers = item.get("answers") or {}
        ans_keys = list(answers.keys())
        corr = item.get("correct_answer")
        if not ans_keys or corr not in ans_keys:
            continue
        tools = item.get("tools") or []
        tools_str = "\n".join(f"<tool>{t}</tool>" for t in tools)
        prompt = (
            "You are a helpful AI assistant. You have access to the following tools:\n"
            f"{tools_str}\n\n"
            f"User: {str(item.get('question') or '').strip()}\n"
            "Select the best response:\n"
        )
        choices = [str(answers[k]) for k in ans_keys]
        target = ans_keys.index(corr)
        rows.append({
            "id": f"when2call:{item.get('uuid', idx)}",
            "layer": "B",
            "task": "when2call",
            "lang": "en",
            "output_type": "multiple_choice",
            "prompt": prompt,
            "choices": choices,
            "target": target,
            "source_dataset": "Bharatgen-Tech/bgen-custom-tasks/when2call",
            "source_split": "test",
        })
    return assign_tiers(rows, *GEN_QUOTA, random.Random(f"{SEED}:when2call"))


def write_jsonl(path: Path, items: list[dict]):
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            clean = {k: v for k, v in it.items() if k not in ("in_F", "in_P", "in_L")}
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_items = []
    status = {}

    builders = [
        ("arc_challenge_indic", build_arc_indic),
        ("triviaqa_indic_mcq", build_triviaqa_indic),
        ("indic_boolq", build_indic_boolq),
        ("sanskriti", build_sanskriti),
        ("mmlu_hi", build_mmlu_hi),
        ("hellaswag_hi", build_hellaswag_hi),
        ("winogrande", build_winogrande),
        ("truthfulqa_mc1", build_truthfulqa),
        ("logiqa", build_logiqa),
        ("triviaqa_en", build_triviaqa_en),
        ("ifeval", build_ifeval),
        ("when2call", build_when2call),
        ("gsm8k_indic", build_gsm8k_indic),
    ]

    for name, fn in builders:
        print(f"[build] {name} ...", flush=True)
        try:
            res = fn()
            if isinstance(res, tuple):
                items, note = res
            else:
                items, note = res, "ok"
            all_items.extend(items)
            c_f = len(items)
            c_p = sum(1 for x in items if x["in_P"])
            c_l = sum(1 for x in items if x["in_L"])
            langs = dict(sorted(Counter(x["lang"] for x in items).items()))
            status[name] = {
                "status": "ok",
                "note": note,
                "F": c_f, "P": c_p, "L": c_l,
                "langs_F": langs,
            }
            print(f"  -> OK: F={c_f}, P={c_p}, L={c_l} ({note})", flush=True)
        except Exception as e:
            status[name] = {"status": "error", "error": str(e)}
            print(f"  -> ERROR: {e}", flush=True)

    tiers = {
        "F": [x for x in all_items if x["in_F"]],
        "P": [x for x in all_items if x["in_P"]],
        "L": [x for x in all_items if x["in_L"]],
    }

    hashes = {}
    for t_name, t_items in tiers.items():
        p = OUT_DIR / f"tier_{t_name}.jsonl"
        write_jsonl(p, t_items)
        hashes[t_name] = {"file": p.name, "count": len(t_items), "sha256": sha256_file(p)}
        print(f"[write] {p.name}: {len(t_items)} items, sha256={hashes[t_name]['sha256'][:12]}...")

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "seed": SEED,
        "tiers": hashes,
        "tasks": status,
        "not_yet_built": [],
    }
    (OUT_DIR / "suite_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[done] wrote evals/suite_summary.json")


if __name__ == "__main__":
    main()
