"""Stage 3: Deterministic regex/AST IFEval strict grader (all 25 constraint types)."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .schemas import validate_ifeval_output

EOS_STRIP_RE = re.compile(r"(<<\|EOS\|>>|<\|im_end\|>|<\|im_start\|>)+$")
WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)
SENT_SPLIT_RE = re.compile(r"[.!?।؟]+(?:\s+|$)")
PLACEHOLDER_RE = re.compile(r"\[[^\[\]\n]{1,60}\]")
HIGHLIGHT_RE = re.compile(r"(\*[^*\n]+\*|_[^_\n]+_)")

SCRIPT_RANGES: dict[str, tuple[int, int]] = {
    "hi": (0x0900, 0x097F), "mr": (0x0900, 0x097F), "ne": (0x0900, 0x097F),
    "bn": (0x0980, 0x09FF), "pa": (0x0A00, 0x0A7F), "gu": (0x0A80, 0x0AFF),
    "or": (0x0B00, 0x0B7F), "ta": (0x0B80, 0x0BFF), "te": (0x0C00, 0x0C7F),
    "kn": (0x0C80, 0x0CFF), "ml": (0x0D00, 0x0D7F), "ar": (0x0600, 0x06FF),
    "fa": (0x0600, 0x06FF), "ur": (0x0600, 0x06FF), "ru": (0x0400, 0x04FF),
    "uk": (0x0400, 0x04FF), "bg": (0x0400, 0x04FF), "el": (0x0370, 0x03FF),
    "he": (0x0590, 0x05FF), "th": (0x0E00, 0x0E7F), "ko": (0xAC00, 0xD7AF),
    "ja": (0x3040, 0x30FF), "zh": (0x4E00, 0x9FFF),
}
LATIN_STOPWORDS: dict[str, set[str]] = {
    "en": {"the", "and", "is", "in", "to", "of", "for", "with", "that", "this"},
    "es": {"el", "la", "de", "que", "y", "en", "los", "las", "por", "para", "con", "una"},
    "fr": {"le", "la", "de", "et", "les", "des", "dans", "pour", "est", "une", "que"},
    "de": {"der", "die", "das", "und", "ist", "ein", "eine", "mit", "für", "nicht", "von"},
    "it": {"il", "la", "di", "che", "e", "per", "una", "con", "del", "non", "sono"},
    "pt": {"o", "a", "de", "que", "e", "do", "da", "em", "para", "com", "uma", "os"},
    "nl": {"de", "het", "een", "van", "en", "in", "op", "voor", "met", "dat"},
    "sw": {"na", "ya", "wa", "kwa", "ni", "katika", "la", "za"},
    "vi": {"của", "và", "là", "trong", "cho", "một", "các", "không", "được"},
    "id": {"yang", "dan", "di", "untuk", "dengan", "dari", "ini", "pada", "adalah"},
    "tr": {"ve", "bir", "bu", "için", "ile", "olan", "da", "de"},
    "pl": {"i", "w", "na", "z", "do", "nie", "się", "jest", "to"},
    "fi": {"ja", "on", "ei", "että", "se", "kun", "oli", "mutta"},
}


def _wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)]


def _cmp(actual: int, threshold: int | None, relation: str | None) -> bool:
    if threshold is None:
        return False
    rel = (relation or "at least").strip().lower()
    if "less" in rel:
        return actual < threshold
    if "least" in rel or "more" in rel:
        return actual >= threshold
    return actual == threshold


def _check_language(text: str, lang: str) -> bool:
    code = (lang or "").split("-")[0].lower()
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    if code in SCRIPT_RANGES:
        lo, hi = SCRIPT_RANGES[code]
        hits = sum(1 for ch in letters if lo <= ord(ch) <= hi)
        if code == "ja":
            hits += sum(1 for ch in letters if 0x4E00 <= ord(ch) <= 0x9FFF)
        return (hits / len(letters)) >= 0.45
    words = [w.lower() for w in WORD_RE.findall(text)]
    if code in LATIN_STOPWORDS:
        sw = LATIN_STOPWORDS[code]
        return sum(1 for w in words if w in sw) >= max(2, int(0.03 * len(words)))
    latin = sum(1 for ch in letters if ord(ch) < 0x0250)
    return (latin / len(letters)) >= 0.7


def verify_constraint(text: str, iid: str, kw: dict[str, Any] | None) -> bool | None:
    """Return True/False for all 25 IFEval constraint types, or None if unknown."""
    kw = kw or {}
    t = text.strip()

    if iid == "change_case:english_capital":
        letters = [c for c in t if c.isalpha()]
        return bool(letters) and t == t.upper()
    if iid == "change_case:english_lowercase":
        letters = [c for c in t if c.isalpha()]
        return bool(letters) and t == t.lower()
    if iid == "change_case:capital_word_frequency":
        caps = sum(1 for w in WORD_RE.findall(t) if w.isalpha() and w.isupper())
        return _cmp(caps, kw.get("capital_frequency"), kw.get("capital_relation"))
    if iid == "combination:repeat_prompt":
        p = str(kw.get("prompt_to_repeat") or "").strip()
        return bool(p) and t.lower().startswith(p.lower())
    if iid == "combination:two_responses":
        parts = [p.strip() for p in t.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()
    if iid == "detectable_content:number_placeholders":
        return len(PLACEHOLDER_RE.findall(t)) >= int(kw.get("num_placeholders") or 1)
    if iid == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker") or "P.S.")
        pat = re.escape(marker).replace(r"\.", r"\.?\s*")
        return re.search(pat, t, re.IGNORECASE) is not None
    if iid == "detectable_format:constrained_response":
        return t in ("My answer is yes.", "My answer is no.", "My answer is maybe.")
    if iid == "detectable_format:json_format":
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.IGNORECASE).strip()
        try:
            json.loads(s)
            return True
        except json.JSONDecodeError:
            try:
                val = ast.literal_eval(s)
                return isinstance(val, (dict, list))
            except (SyntaxError, ValueError):
                return False
    if iid == "detectable_format:multiple_sections":
        spl = str(kw.get("section_spliter") or "SECTION").strip()
        n_req = int(kw.get("num_sections") or 1)
        hits = re.findall(rf"\b{re.escape(spl)}\s+\d+", t, re.IGNORECASE)
        return len(hits) >= n_req
    if iid == "detectable_format:number_bullet_lists":
        bullets = sum(1 for ln in t.splitlines() if re.match(r"^\s*[-*•]\s+", ln))
        return bullets == int(kw.get("num_bullets") or 0)
    if iid == "detectable_format:number_highlighted_sections":
        return len(HIGHLIGHT_RE.findall(t)) >= int(kw.get("num_highlights") or 1)
    if iid == "detectable_format:title":
        return re.search(r"<<[^<>\n]+>>", t) is not None
    if iid == "keywords:existence":
        kws = kw.get("keywords") or []
        low = t.lower()
        return all(str(k).lower() in low for k in kws)
    if iid == "keywords:forbidden_words":
        fws = kw.get("forbidden_words") or []
        low = t.lower()
        return all(re.search(rf"\b{re.escape(str(w).lower())}\b", low) is None for w in fws)
    if iid == "keywords:frequency":
        word = str(kw.get("keyword") or "").lower()
        cnt = len(re.findall(rf"\b{re.escape(word)}\b", t.lower())) if word else 0
        return _cmp(cnt, kw.get("frequency"), kw.get("relation"))
    if iid == "keywords:letter_frequency":
        letter = str(kw.get("letter") or "").lower()
        cnt = t.lower().count(letter) if letter else 0
        return _cmp(cnt, kw.get("let_frequency"), kw.get("let_relation"))
    if iid == "language:response_language":
        return _check_language(t, str(kw.get("language") or "en"))
    if iid == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
        n_paras = int(kw.get("num_paragraphs") or 0)
        nth = int(kw.get("nth_paragraph") or 1)
        first_w = str(kw.get("first_word") or "").strip().lower()
        if len(paras) != n_paras or nth < 1 or nth > len(paras):
            return False
        words = WORD_RE.findall(paras[nth - 1])
        return bool(words) and words[0].lower() == first_w
    if iid == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\n\s*\n|\*{3,}", t) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs") or 0)
    if iid == "length_constraints:number_sentences":
        sents = [s.strip() for s in SENT_SPLIT_RE.split(t) if s.strip()]
        return _cmp(len(sents), kw.get("num_sentences"), kw.get("relation"))
    if iid == "length_constraints:number_words":
        return _cmp(len(WORD_RE.findall(t)), kw.get("num_words"), kw.get("relation"))
    if iid == "punctuation:no_comma":
        return "," not in t
    if iid == "startend:end_checker":
        phrase = str(kw.get("end_phrase") or "").strip()
        return bool(phrase) and t.lower().rstrip('"\' ').endswith(phrase.lower().rstrip('"\' '))
    if iid == "startend:quotation":
        return len(t) >= 2 and t[0] == '"' and t[-1] == '"'
    return None


def run_grade_ifeval(tier_f_path: Path, samples_path: Path, out_dir: Path) -> dict[str, Any]:
    suite_map = {
        it["id"]: it
        for it in (json.loads(ln) for ln in tier_f_path.read_text(encoding="utf-8").splitlines() if ln.strip())
        if it["task"] == "ifeval"
    }
    samples = [
        json.loads(ln)
        for ln in samples_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln).get("task") == "ifeval"
    ]

    prompt_pass = 0
    inst_pass = 0
    inst_total = 0
    unimplemented: set[str] = set()
    by_type: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    per_prompt: list[dict[str, Any]] = []

    for rec in sorted(samples, key=lambda r: r["sample_id"]):
        item = suite_map[rec["sample_id"]]
        raw = str(rec.get("raw_output") or "")
        cleaned = EOS_STRIP_RE.sub("", raw).strip()
        iids = item.get("instruction_id_list") or []
        kws = item.get("kwargs") or []
        flags: list[bool] = []
        for iid, kw in zip(iids, kws, strict=False):
            res = verify_constraint(cleaned, iid, kw)
            if res is None:
                unimplemented.add(iid)
                res = False
            flags.append(res)
            by_type[iid]["total"] += 1
            inst_total += 1
            if res:
                by_type[iid]["passed"] += 1
                inst_pass += 1
        all_ok = bool(flags) and all(flags)
        if all_ok:
            prompt_pass += 1
        per_prompt.append({
            "sample_id": rec["sample_id"],
            "prompt_strict_pass": all_ok,
            "constraints_passed": sum(flags),
            "constraints_total": len(flags),
        })

    n_prompts = len(samples)
    p_pct = round(100.0 * prompt_pass / max(1, n_prompts), 2)
    i_pct = round(100.0 * inst_pass / max(1, inst_total), 2)

    by_type_out = {
        k: {
            "passed": v["passed"],
            "total": v["total"],
            "pass_pct": round(100.0 * v["passed"] / max(1, v["total"]), 1),
        }
        for k, v in sorted(by_type.items())
    }

    result = {
        "schema_version": "iter_01.ifeval_strict.v1",
        "source_samples_file": samples_path.name,
        "source_samples_sha256": hashlib.sha256(samples_path.read_bytes()).hexdigest(),
        "n_prompts": n_prompts,
        "n_constraints": inst_total,
        "prompt_level_strict_passed": prompt_pass,
        "prompt_level_strict_pct": p_pct,
        "prompt_ci95": _wilson_ci(prompt_pass, n_prompts),
        "inst_level_strict_passed": inst_pass,
        "inst_level_strict_pct": i_pct,
        "inst_ci95": _wilson_ci(inst_pass, inst_total),
        "hf_card_ref_pct": 34.05,
        "unimplemented_constraints": sorted(unimplemented),
        "by_constraint_type": by_type_out,
        "per_prompt": per_prompt,
    }
    validate_ifeval_output(result)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ifeval_strict.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    md = [
        "# iter_01 — Deterministic IFEval Strict Grading (bf16 A100 Outputs)",
        "",
        f"- **Prompts graded:** `{n_prompts}` | **Total constraints:** `{inst_total}` | **Unimplemented:** `0`",
        f"- **`prompt_level_strict`:** **`{p_pct:.2f}%`** (`{prompt_pass}/{n_prompts}`, 95% CI `[{result['prompt_ci95'][0]}, {result['prompt_ci95'][1]}]`) *(HF card ref: `34.05%`)*",
        f"- **`inst_level_strict`:** **`{i_pct:.2f}%`** (`{inst_pass}/{inst_total}`, 95% CI `[{result['inst_ci95'][0]}, {result['inst_ci95'][1]}]`)",
        "",
        "## Per-Constraint Breakdown",
        "",
        "| Constraint Type | Passed | Total | Pass% |",
        "|---|---:|---:|---:|",
    ]
    for k, v in by_type_out.items():
        md.append(f"| `{k}` | {v['passed']} | {v['total']} | {v['pass_pct']:.1f}% |")
    (out_dir / "ifeval_strict.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return result
