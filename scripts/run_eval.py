#!/usr/bin/env python3
"""
Reusable, config-driven eval runner for SubToken (laptop and Colab L4/T4).

MCQ tasks use deterministic 1-shot next-token logprob scoring via POST /completion
(`n_predict: 1, n_probs: 64, temperature: 0.0`) labeled `mcq_1shot_logprob` so it is
never confused with `lm-eval` multi-token continuation logprobs on A100.

Generative tasks use POST /v1/chat/completions with `configs/param2_chat_template.jinja`,
explicit STOP_TOKENS, and thinking-token separation via /tokenize.

Outputs (under results/):
  <run_id>_samples.jsonl   (flushed per item; supports --resume)
  <run_id>_summary.json
  <run_id>_summary.md
  <run_id>_server.log      (when managing llama-server internally)
"""

import argparse
import http.client
import json
import math
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = r"c:\SubToken\models\Param2-17B-A2.4B-Thinking-Q4_K_M.gguf"
LLAMA_SERVER = r"C:\tools\llama-cpp\llama-server.exe"
CHAT_TEMPLATE = ROOT / "configs" / "param2_chat_template.jinja"
OUT_DIR = ROOT / "results"
SYSTEM_PROMPT = "You are a helpful assistant."
STOP_TOKENS = ["<<|EOS|>>", "<|im_end|>", "<|im_start|>"]
SEED = 42

HF_PUBLISHED = {
    "sanskriti": 88.6,
    "arc_challenge_indic": 90.1,
    "triviaqa_indic_mcq": 84.14,
    "indic_boolq": 87.7,
    "hellaswag_hi": 64.1,
    "mmlu_hi": 64.1,
    "triviaqa_en": 54.64,
    "winogrande": 67.96,
    "truthfulqa_mc1": 46.42,
    "ifeval": 34.05,
}

# Explicit illustrative pricing inputs (stored verbatim in summary JSON)
PRICE_ASSUMPTIONS_INR = {
    "laptop_amort_power_inr_per_hr": 8.0,
    "colab_l4_inr_per_hr": 45.0,
    "cloud_api_inr_per_1m_tokens": 50.0,
}

THINK_BLOCK_RE = re.compile(r"<\|?think\|?>(.*?)</\|?think\|?>", re.IGNORECASE | re.DOTALL)
NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def query_gpu() -> dict | None:
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,temperature.gpu,clocks.gr,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
        return {
            "vram_mib": float(parts[0]),
            "temp_c": float(parts[1]),
            "clock_mhz": float(parts[2]),
            "power_w": float(parts[3]) if parts[3] not in ("[N/A]", "N/A", "") else None,
        }
    except (subprocess.SubprocessError, ValueError, IndexError, OSError):
        return None


def summarize_gpu(samples: list[dict]) -> dict:
    if not samples:
        return {"samples": 0}
    powers = [s["power_w"] for s in samples if s["power_w"] is not None]
    clocks = [s["clock_mhz"] for s in samples]
    temps = [s["temp_c"] for s in samples]
    return {
        "samples": len(samples),
        "peak_vram_mib": max(s["vram_mib"] for s in samples),
        "start_temp_c": temps[0],
        "peak_temp_c": max(temps),
        "end_temp_c": temps[-1],
        "median_clock_mhz": round(statistics.median(clocks), 1),
        "min_clock_mhz": min(clocks),
        "avg_power_w": round(statistics.mean(powers), 2) if powers else None,
    }


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (round(max(0.0, center - half) * 100, 2), round(min(1.0, center + half) * 100, 2))


def normalize_text(s: str) -> str:
    s = s.lower()
    s = PUNCT_RE.sub(" ", s)
    s = ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def format_mcq(item: dict) -> tuple[str, list[str]]:
    task = item["task"]
    choices = item["choices"]
    if task in ("triviaqa_indic_mcq", "mmlu_hi"):
        return item["prompt"], ["A", "B", "C", "D"]
    if task == "indic_boolq":
        return item["prompt"], ["no", "yes"]
    if task == "hellaswag_hi":
        opts = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(choices))
        return f"Choose the most coherent Hindi sentence.\n{opts}\nAnswer:", ["A", "B", "C", "D"]
    if task == "winogrande":
        return f"Fill in the blank (_):\n{item['prompt']}\nA. {choices[0]}\nB. {choices[1]}\nAnswer:", ["A", "B"]
    base = item["prompt"].removesuffix("Answer:").rstrip()
    opts = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(choices))
    return f"{base}\n{opts}\nAnswer:", [chr(65 + i) for i in range(len(choices))]


def split_thinking(text: str) -> tuple[str, str]:
    matches = list(THINK_BLOCK_RE.finditer(text))
    if matches:
        thinking = "\n".join(m.group(1).strip() for m in matches)
        answer = THINK_BLOCK_RE.sub("", text).strip()
        return thinking, answer
    low = text.lower()
    for open_tag in ("<think>", "<|think|>"):
        pos = low.find(open_tag)
        if pos != -1:
            return text[pos + len(open_tag) :].strip(), text[:pos].strip()
    return "", text.strip()


def extract_number(text: str) -> float | None:
    hits = NUM_RE.findall(text or "")
    if not hits:
        return None
    try:
        return float(hits[-1].replace(",", ""))
    except ValueError:
        return None


def extract_gold_gsm8k(target: str) -> float | None:
    if "####" in (target or ""):
        return extract_number(target.split("####")[-1])
    return extract_number(target)


def check_ifeval_lite(text: str, inst_ids: list[str], kwargs_list: list[dict]) -> tuple[bool, int, int]:
    """Deterministic checks for common IFEval constraints; skips unsupported ones honestly."""
    checked = 0
    passed = 0
    for iid, kw in zip(inst_ids or [], kwargs_list or [], strict=False):
        kw = kw or {}
        ok = None
        if iid == "length_constraints:number_words":
            n_words = len(text.split())
            lim = kw.get("num_words")
            rel = kw.get("relation")
            if lim is not None and rel:
                ok = (n_words >= lim) if "least" in rel else (n_words < lim if "less" in rel else n_words <= lim)
        elif iid == "length_constraints:number_paragraphs":
            paras = [p for p in text.split("\n\n") if p.strip()]
            lim = kw.get("num_paragraphs")
            if lim is not None:
                ok = len(paras) == lim
        elif iid == "detectable_format:json_format":
            stripped = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            try:
                json.loads(stripped)
                ok = True
            except json.JSONDecodeError:
                ok = False
        elif iid == "detectable_format:number_bullet_lists":
            bullets = sum(1 for ln in text.splitlines() if re.match(r"^\s*[-*•]\s+", ln))
            lim = kw.get("num_bullets")
            if lim is not None:
                ok = bullets == lim
        elif iid == "keywords:existence":
            kws = kw.get("keywords") or []
            if kws:
                low = text.lower()
                ok = all(str(k).lower() in low for k in kws)
        elif iid == "keywords:forbidden_words":
            fws = kw.get("forbidden_words") or []
            if fws:
                low = text.lower()
                ok = all(str(k).lower() not in low for k in fws)
        elif iid == "change_case:english_lowercase":
            ok = text == text.lower()
        elif iid == "change_case:english_capital":
            ok = text == text.upper()
        elif iid == "punctuation:no_comma":
            ok = "," not in text
        if ok is not None:
            checked += 1
            if ok:
                passed += 1
    return (passed == checked if checked > 0 else False), passed, checked


class HTTPClient:
    def __init__(self, base_url: str, timeout: int = 180):
        u = urllib.parse.urlparse(base_url)
        self.scheme = u.scheme or "http"
        self.host = u.hostname or "127.0.0.1"
        self.port = u.port or (443 if self.scheme == "https" else 80)
        self.base_path = u.path.rstrip("/")
        self.timeout = timeout
        self.conn = self._make()

    def _make(self) -> http.client.HTTPConnection:
        cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        return cls(self.host, self.port, timeout=self.timeout)

    def post(self, path: str, payload: dict) -> dict:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        full_path = f"{self.base_path}{path}"
        for attempt in range(2):
            try:
                self.conn.request("POST", full_path, body=body, headers=headers)
                resp = self.conn.getresponse()
                raw = resp.read().decode("utf-8", errors="replace")
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status} from {full_path}: {raw[:300]}")
                return json.loads(raw)
            except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError, OSError):
                self.conn.close()
                if attempt == 1:
                    raise
                self.conn = self._make()
        raise RuntimeError("Unreachable")

    def tokenize_count(self, text: str) -> int:
        if not text:
            return 0
        res = self.post("/tokenize", {"content": text, "add_special": False})
        return len(res.get("tokens") or [])

    def close(self) -> None:
        self.conn.close()


def wait_for_health(base_url: str, timeout_s: int = 180) -> None:
    u = urllib.parse.urlparse(base_url)
    host = u.hostname or "127.0.0.1"
    port = u.port or 80
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            conn = http.client.HTTPConnection(host, port, timeout=5)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            if resp.status == 200:
                return
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Server {base_url} not healthy within {timeout_s}s")


def eval_item(client: HTTPClient, item: dict, args: argparse.Namespace) -> dict:
    task = item["task"]
    t0 = time.monotonic()
    base = {
        "run_id": args.run_id,
        "iteration": args.iteration,
        "model": args.model,
        "quant_label": args.quant_label,
        "layer": item["layer"],
        "task": task,
        "lang": item["lang"],
        "sample_id": item["id"],
        "output_type": item["output_type"],
        "seed": SEED,
    }

    if item["output_type"] == "multiple_choice":
        prompt_text, labels = format_mcq(item)
        resp = client.post(
            "/completion",
            {
                "prompt": prompt_text,
                "n_predict": 1,
                "n_probs": 64,
                "temperature": 0.0,
                "seed": SEED,
                "cache_prompt": True,
            },
        )
        latency = time.monotonic() - t0
        probs = resp.get("completion_probabilities") or [{}]
        top = probs[0].get("top_logprobs") or []
        best_lp: dict[str, float] = {}
        for entry in top:
            tok = str(entry.get("token") or "").strip().lower()
            lp = float(entry.get("logprob", -1e9))
            if tok and (tok not in best_lp or lp > best_lp[tok]):
                best_lp[tok] = lp
        scores = [best_lp.get(lbl.lower(), -1e9) for lbl in labels]
        missing = sum(1 for s in scores if s <= -1e8)
        pred_idx = max(range(len(scores)), key=lambda i: scores[i])
        base.update({
            "scoring_mode": "mcq_1shot_logprob",
            "prompt_tokens": resp.get("tokens_evaluated") or 0,
            "thinking_tokens": 0,
            "answer_tokens": 1,
            "total_output_tokens": 1,
            "latency_s": round(latency, 4),
            "correct": pred_idx == int(item["target"]),
            "pred": labels[pred_idx],
            "target": labels[int(item["target"])],
            "choice_logprobs": {lbl: (None if s <= -1e8 else round(s, 4)) for lbl, s in zip(labels, scores, strict=True)},
            "missing_choice_count": missing,
            "raw_output": resp.get("content") or "",
        })
        return base

    # Generative tasks
    enable_thinking = task in ("gsm8k_indic", "gsm8k_indic_roman")
    max_tokens = 48 if task == "triviaqa_en" else 512
    resp = client.post(
        "/v1/chat/completions",
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": item["prompt"]},
            ],
            "temperature": 0.0,
            "seed": SEED,
            "max_tokens": max_tokens,
            "stop": STOP_TOKENS,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        },
    )
    latency = time.monotonic() - t0
    choice = resp["choices"][0]
    raw = (choice.get("message") or {}).get("content") or ""
    usage = resp.get("usage") or {}
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    thinking_text, answer_text = split_thinking(raw)
    if enable_thinking and thinking_text:
        think_tok = client.tokenize_count(thinking_text)
        ans_tok = max(0, ct - think_tok)
    else:
        think_tok = 0
        ans_tok = ct

    extra: dict = {}
    if task == "triviaqa_en":
        mode = "gen_alias_match"
        norm_pred = normalize_text(answer_text or raw)
        cands = [item.get("target") or "", *(item.get("aliases") or [])]
        correct = any(normalize_text(c) and normalize_text(c) in norm_pred for c in cands)
        pred_val = (answer_text or raw).strip()[:120]
        target_val = item.get("target")
    elif task in ("gsm8k_indic", "gsm8k_indic_roman"):
        mode = "gen_gsm8k_thinking"
        gold = extract_gold_gsm8k(item.get("target") or "")
        pred_num = extract_number(answer_text) if answer_text else extract_number(raw)
        correct = gold is not None and pred_num is not None and abs(pred_num - gold) < 1e-4
        pred_val = pred_num
        target_val = gold
    else:
        mode = "ifeval_lite"
        correct, c_pass, c_total = check_ifeval_lite(
            answer_text or raw, item.get("instruction_id_list") or [], item.get("kwargs") or []
        )
        pred_val = f"{c_pass}/{c_total}"
        target_val = "all_checked"
        extra["ifeval_passed"] = c_pass
        extra["ifeval_checked"] = c_total

    base.update({
        "scoring_mode": mode,
        "prompt_tokens": pt,
        "thinking_tokens": think_tok,
        "answer_tokens": ans_tok,
        "total_output_tokens": ct,
        "latency_s": round(latency, 4),
        "finish_reason": choice.get("finish_reason"),
        "correct": bool(correct),
        "pred": pred_val,
        "target": target_val,
        "raw_output": raw[:1500],
        **extra,
    })
    return base


def write_summary(samples: list[dict], args: argparse.Namespace, gpu_stats: dict, elapsed_s: float) -> None:
    by_task: dict[str, list[dict]] = defaultdict(list)
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for s in samples:
        by_task[s["task"]].append(s)
        if s["task"] in ("arc_challenge_indic", "triviaqa_indic_mcq", "indic_boolq", "gsm8k_indic"):
            by_lang[s["lang"]].append(s)

    task_rows = {}
    layer_a_accs = []
    for task, rows in sorted(by_task.items()):
        n = len(rows)
        k = sum(1 for r in rows if r["correct"])
        acc = round(100.0 * k / n, 2) if n else 0.0
        lo, hi = wilson_ci(k, n)
        if rows[0]["layer"] == "A":
            layer_a_accs.append(acc)
        tot_out = sum(r["total_output_tokens"] for r in rows)
        tot_think = sum(r["thinking_tokens"] for r in rows)
        task_rows[task] = {
            "layer": rows[0]["layer"],
            "scoring_mode": rows[0]["scoring_mode"],
            "n": n,
            "correct": k,
            "acc_pct": acc,
            "ci95_lo": lo,
            "ci95_hi": hi,
            "hf_published": HF_PUBLISHED.get(task),
            "mean_prompt_tok": round(statistics.mean(r["prompt_tokens"] for r in rows), 1),
            "mean_think_tok": round(statistics.mean(r["thinking_tokens"] for r in rows), 1),
            "mean_ans_tok": round(statistics.mean(r["answer_tokens"] for r in rows), 1),
            "think_share_pct": round(100.0 * tot_think / tot_out, 1) if tot_out else 0.0,
            "mean_latency_s": round(statistics.mean(r["latency_s"] for r in rows), 3),
            "missing_choices": sum(int(r.get("missing_choice_count") or 0) for r in rows),
        }

    lang_rows = {}
    for lang, rows in sorted(by_lang.items()):
        n = len(rows)
        k = sum(1 for r in rows if r["correct"])
        lo, hi = wilson_ci(k, n)
        lang_rows[lang] = {
            "n": n,
            "acc_pct": round(100.0 * k / n, 2),
            "ci95_lo": lo,
            "ci95_hi": hi,
            "mean_prompt_tok": round(statistics.mean(r["prompt_tokens"] for r in rows), 1),
            "mean_out_tok": round(statistics.mean(r["total_output_tokens"] for r in rows), 1),
        }

    total_correct = sum(1 for s in samples if s["correct"])
    total_tokens = sum(s["prompt_tokens"] + s["total_output_tokens"] for s in samples)
    hrs = elapsed_s / 3600.0
    cost_inr = {
        "laptop_rs_per_correct": round((hrs * PRICE_ASSUMPTIONS_INR["laptop_amort_power_inr_per_hr"]) / total_correct, 5) if total_correct else None,
        "colab_l4_rs_per_correct": round((hrs * PRICE_ASSUMPTIONS_INR["colab_l4_inr_per_hr"]) / total_correct, 5) if total_correct else None,
        "cloud_api_rs_per_correct": round(((total_tokens / 1e6) * PRICE_ASSUMPTIONS_INR["cloud_api_inr_per_1m_tokens"]) / total_correct, 5) if total_correct else None,
    }

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "run_id": args.run_id,
        "iteration": args.iteration,
        "model": args.model,
        "quant_label": args.quant_label,
        "suite": str(args.suite),
        "ncmoe": args.ncmoe,
        "n_samples": len(samples),
        "elapsed_s": round(elapsed_s, 2),
        "layer_a_macro_acc_pct": round(statistics.mean(layer_a_accs), 2) if layer_a_accs else None,
        "gpu_telemetry": gpu_stats,
        "price_assumptions_inr": PRICE_ASSUMPTIONS_INR,
        "cost_per_correct_inr": cost_inr,
        "tasks": task_rows,
        "pooled_indic_langs": lang_rows,
    }
    (OUT_DIR / f"{args.run_id}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        f"# {args.run_id} Summary (`{args.iteration}` / `{args.quant_label}`)",
        "",
        f"- **Generated (UTC):** `{summary['generated_at_utc']}` | **Samples:** `{len(samples)}` | **Elapsed:** `{elapsed_s:.1f}s`",
        f"- **Layer A macro-avg (local `mcq_1shot_logprob` + gen; reference only):** `{summary['layer_a_macro_acc_pct']}%`",
        f"- **GPU:** peak VRAM `{gpu_stats.get('peak_vram_mib')} MiB`, temp `{gpu_stats.get('start_temp_c')}/{gpu_stats.get('peak_temp_c')} C`, avg power `{gpu_stats.get('avg_power_w')} W`",
        "- **Notes:** MCQ uses `mcq_1shot_logprob` (1-shot letter/label next-token logprob), not `lm-eval` multi-token continuation logprobs. `ifeval` uses `ifeval_lite` deterministic checks only.",
        "",
        "## Per-Task Results",
        "",
        "| Layer | Task | Mode | N | Acc% | 95% CI | HF Card (ref) | Prompt tok | Think tok | Ans tok | Think% | Lat (s) | Missing lbl |",
        "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for task, r in task_rows.items():
        hf = f"{r['hf_published']}" if r["hf_published"] is not None else "—"
        md.append(
            f"| {r['layer']} | `{task}` | `{r['scoring_mode']}` | {r['n']} | **{r['acc_pct']:.1f}%** | "
            f"[{r['ci95_lo']:.1f}, {r['ci95_hi']:.1f}] | {hf} | {r['mean_prompt_tok']:.1f} | {r['mean_think_tok']:.1f} | "
            f"{r['mean_ans_tok']:.1f} | {r['think_share_pct']:.1f}% | {r['mean_latency_s']:.2f} | {r['missing_choices']} |"
        )
    if lang_rows:
        md.extend(["", "## Pooled Indic Languages (`arc_indic` + `triviaqa_indic` + `indic_boolq` + `gsm8k_indic`)", "", "| Lang | N | Acc% | 95% CI | Mean prompt tok | Mean out tok |", "|---|---:|---:|---|---:|---:|"])
        for lang, r in lang_rows.items():
            md.append(f"| `{lang}` | {r['n']} | {r['acc_pct']:.1f}% | [{r['ci95_lo']:.1f}, {r['ci95_hi']:.1f}] | {r['mean_prompt_tok']:.1f} | {r['mean_out_tok']:.1f} |")
    md.extend([
        "",
        "## Illustrative ₹ per Correct Answer (inputs stored in summary JSON)",
        f"- Laptop amortized+power (₹{PRICE_ASSUMPTIONS_INR['laptop_amort_power_inr_per_hr']}/hr): **₹{cost_inr['laptop_rs_per_correct']}**",
        f"- Colab L4 (₹{PRICE_ASSUMPTIONS_INR['colab_l4_inr_per_hr']}/hr): **₹{cost_inr['colab_l4_rs_per_correct']}**",
        f"- Cloud API (₹{PRICE_ASSUMPTIONS_INR['cloud_api_inr_per_1m_tokens']}/1M tok): **₹{cost_inr['cloud_api_rs_per_correct']}**",
    ])
    (OUT_DIR / f"{args.run_id}_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default=str(ROOT / "evals" / "tier_L.jsonl"))
    p.add_argument("--run-id", default="iter_00_tier_L")
    p.add_argument("--iteration", default="iter_00_baseline")
    p.add_argument("--quant-label", default="Q4_K_M")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--ncmoe", type=int, default=12)
    p.add_argument("--limit-per-task", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--server-url", default=None)
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items = [json.loads(ln) for ln in Path(args.suite).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit_per_task:
        counts: dict[str, int] = defaultdict(int)
        kept = []
        for it in items:
            if counts[it["task"]] < args.limit_per_task:
                kept.append(it)
                counts[it["task"]] += 1
        items = kept

    samples_path = OUT_DIR / f"{args.run_id}_samples.jsonl"
    done_ids: set[str] = set()
    existing: list[dict] = []
    if args.resume and samples_path.exists():
        for ln in samples_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                existing.append(rec)
                done_ids.add(rec["sample_id"])
    todo = [it for it in items if it["id"] not in done_ids]
    print(f"[eval] run_id={args.run_id} total={len(items)} resume_skip={len(done_ids)} todo={len(todo)}", flush=True)

    proc = None
    log_file = None
    base_url = args.server_url or "http://127.0.0.1:8080"
    stop_gpu = threading.Event()
    gpu_samples: list[dict] = []

    def poll_gpu() -> None:
        while not stop_gpu.is_set():
            g = query_gpu()
            if g is not None:
                gpu_samples.append(g)
            stop_gpu.wait(2.0)

    t_gpu = threading.Thread(target=poll_gpu, daemon=True)
    t_gpu.start()
    t0 = time.monotonic()
    client = None
    try:
        if not args.server_url:
            log_file = (OUT_DIR / f"{args.run_id}_server.log").open("w", encoding="utf-8", errors="replace")
            cmd = [
                LLAMA_SERVER, "-m", args.model, "--host", "127.0.0.1", "--port", "8080",
                "-ngl", "99", "-ncmoe", str(args.ncmoe), "-c", "4096",
                "--jinja", "--chat-template-file", str(CHAT_TEMPLATE),
                "--reasoning", "off", "--no-reasoning-preserve",
            ]
            print(f"[server] starting: {' '.join(cmd)}", flush=True)
            proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
        wait_for_health(base_url, timeout_s=180)
        client = HTTPClient(base_url, timeout=180)

        mode = "a" if args.resume and samples_path.exists() else "w"
        with samples_path.open(mode, encoding="utf-8") as fout:
            for idx, item in enumerate(todo, 1):
                rec = eval_item(client, item, args)
                existing.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                if idx == 10 or idx == 50 or idx == 100 or idx % 100 == 0 or idx == len(todo):
                    dt = time.monotonic() - t0
                    proj = dt * (len(todo) / idx)
                    print(f"  [{idx}/{len(todo)}] {dt:.1f}s elapsed (proj {proj:.1f}s) last={item['task']}/{item['lang']} ok={rec['correct']}", flush=True)
    finally:
        stop_gpu.set()
        t_gpu.join(timeout=3)
        if client is not None:
            client.close()
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if log_file is not None:
            log_file.close()

    elapsed = time.monotonic() - t0
    gpu_stats = summarize_gpu(gpu_samples)
    write_summary(existing, args, gpu_stats, elapsed)
    print(f"[done] wrote {OUT_DIR / (args.run_id + '_summary.md')}", flush=True)


if __name__ == "__main__":
    main()
