#!/usr/bin/env python3
"""
Phase 2 / Gate 0: Deterministic two-stage thinking-budget sweep on local Q4_K_M.

Why two-stage client-side enforcement instead of llama-server --reasoning-budget?
Our 4-item tracer proved llama-server's --reasoning-budget 64 was silently bypassed
because Param2 emits <|THINK|>...</|THINK|> tags (320 thinking tok emitted!).

Two-stage enforcement on a SINGLE warm llama-server (cache_prompt=True, q4_0 KV):
  - budget == 0:  prefill `<think>\\n</think>\\n` (no thinking), generate answer.
  - budget == -1: unrestricted generation up to max_tokens.
  - budget > 0:   Stage 1 stops at `</|THINK|>`, `</think>`, or exact `n_predict=budget`.
                  If thinking budget exhausted, injects close tag + handoff message,
                  then Stage 2 generates the final answer (`n_predict = max(96, max_tokens - s1_tok)`).

Outputs:
  results/iter_03_reasoning_budget.json
  results/iter_03_reasoning_budget.md
  results/iter_03_reasoning_budget_samples.jsonl
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from run_eval import (
    CHAT_TEMPLATE,
    DEFAULT_MODEL,
    LLAMA_SERVER,
    OUT_DIR,
    PRICE_ASSUMPTIONS_INR,
    SEED,
    STOP_TOKENS,
    SYSTEM_PROMPT,
    HTTPClient,
    extract_gold_gsm8k,
    extract_number,
    query_gpu,
    split_thinking,
    summarize_gpu,
    wilson_ci,
)

BUDGET_MESSAGE = "Time is up. Write the final numeric answer clearly."
THINK_CLOSE_STOPS = ["</|THINK|>", "</think>"]
NUM_ANY_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for_health_or_exit(
    base_url: str, proc: subprocess.Popen, log_path: Path, timeout_s: int = 180
) -> None:
    deadline = time.monotonic() + timeout_s
    port = int(base_url.rsplit(":", 1)[-1])
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = ""
            if log_path.exists():
                tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:])
            raise RuntimeError(f"llama-server exited early (rc={rc}):\n{tail}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            if resp.status == 200:
                return
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(0.75)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s")


class GPUPoller:
    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            snap = query_gpu()
            if snap is not None:
                snap["t"] = time.monotonic()
                self.samples.append(snap)
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        snap = query_gpu()
        if snap is not None:
            snap["t"] = time.monotonic()
            self.samples.append(snap)
        self._thread.start()

    def stop(self) -> list[dict]:
        self._stop.set()
        self._thread.join(timeout=3)
        return self.samples


def load_gsm8k_slice(suite_path: Path, limit_per_task: int | None) -> list[dict]:
    items: list[dict] = []
    counts: dict[str, int] = {}
    with suite_path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            task = row.get("task")
            if task not in ("gsm8k_indic", "gsm8k_indic_roman"):
                continue
            if limit_per_task is not None and counts.get(task, 0) >= limit_per_task:
                continue
            counts[task] = counts.get(task, 0) + 1
            items.append(row)
    return items


def build_prompt(user_prompt: str, enable_thinking: bool) -> str:
    prefix = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    return prefix if enable_thinking else f"{prefix}<think>\n</think>\n"


def gold_in_text(text: str, gold: float | None) -> bool:
    if gold is None or not text:
        return False
    for m in NUM_ANY_RE.findall(text):
        try:
            if abs(float(m.replace(",", "")) - gold) < 1e-4:
                return True
        except ValueError:
            pass
    return False


def run_one_item(
    client: HTTPClient,
    item: dict,
    budget: int,
    max_tokens: int,
    temperature: float,
    seed: int,
) -> dict:
    t0 = time.monotonic()
    base_prompt = build_prompt(item["prompt"], enable_thinking=(budget != 0))
    budget_hit = False

    if budget == 0 or budget == -1:
        resp = client.post(
            "/completion",
            {
                "prompt": base_prompt,
                "n_predict": max_tokens,
                "temperature": temperature,
                "seed": seed,
                "stop": STOP_TOKENS,
                "cache_prompt": True,
            },
        )
        content = resp.get("content") or ""
        pt = int(resp.get("tokens_evaluated") or 0)
        ct = int(resp.get("tokens_predicted") or 0)
        stopped_limit = bool(resp.get("stopped_limit"))
        finish_reason = "length" if stopped_limit else "stop"
        if budget == 0:
            think_text, ans_text = "", content
            think_tok, ans_tok = 0, ct
        else:
            think_text, ans_text = split_thinking(content)
            if think_text:
                think_tok = client.tokenize_count(think_text)
                ans_tok = max(0, ct - think_tok)
            else:
                think_tok, ans_tok = 0, ct
    else:
        # Stage 1: hard cap thinking tokens
        r1 = client.post(
            "/completion",
            {
                "prompt": base_prompt,
                "n_predict": budget,
                "temperature": temperature,
                "seed": seed,
                "stop": THINK_CLOSE_STOPS + STOP_TOKENS,
                "cache_prompt": True,
            },
        )
        s1_text = r1.get("content") or ""
        pt = int(r1.get("tokens_evaluated") or 0)
        s1_tok = int(r1.get("tokens_predicted") or 0)
        stop_word = r1.get("stopping_word") or ""
        stopped_eos = bool(r1.get("stopped_eos"))
        stopped_limit = bool(r1.get("stopped_limit"))

        if stop_word in THINK_CLOSE_STOPS:
            # Model finished thinking naturally before budget expired
            close_tag = stop_word
            stage2_prompt = f"{base_prompt}{s1_text}{close_tag}\n"
            s2_cap = max(96, max_tokens - s1_tok)
        elif stopped_eos or stop_word in STOP_TOKENS:
            # Model answered & stopped directly inside stage 1
            stage2_prompt = None
            s2_cap = 0
        else:
            # Budget exhausted: force close thinking tag & request final answer
            budget_hit = bool(stopped_limit or s1_tok >= budget)
            close_tag = "</|THINK|>" if "<|THINK|>" in s1_text else "</think>"
            stage2_prompt = f"{base_prompt}{s1_text}\n{BUDGET_MESSAGE}\n{close_tag}\n"
            s2_cap = max(96, max_tokens - s1_tok)

        if stage2_prompt is not None:
            r2 = client.post(
                "/completion",
                {
                    "prompt": stage2_prompt,
                    "n_predict": s2_cap,
                    "temperature": temperature,
                    "seed": seed,
                    "stop": STOP_TOKENS,
                    "cache_prompt": True,
                },
            )
            s2_text = r2.get("content") or ""
            s2_tok = int(r2.get("tokens_predicted") or 0)
            finish_reason = "length" if r2.get("stopped_limit") else "stop"
            think_text = s1_text
            ans_text = s2_text
            think_tok = s1_tok
            ans_tok = s2_tok
            ct = s1_tok + s2_tok
            content = f"{s1_text}{close_tag}\n{s2_text}"
        else:
            finish_reason = "stop"
            think_text, ans_text = split_thinking(s1_text)
            if think_text:
                think_tok = client.tokenize_count(think_text)
                ans_tok = max(0, s1_tok - think_tok)
            else:
                think_tok, ans_tok = 0, s1_tok
            ct = s1_tok
            content = s1_text

    lat = time.monotonic() - t0
    gold = extract_gold_gsm8k(item.get("target") or "")
    pred_num = extract_number(ans_text) if ans_text.strip() else extract_number(content)
    correct = gold is not None and pred_num is not None and abs(pred_num - gold) < 1e-4

    return {
        "budget": budget,
        "task": item["task"],
        "lang": item["lang"],
        "sample_id": item["id"],
        "seed": seed,
        "temperature": temperature,
        "prompt_tokens": pt,
        "thinking_tokens": think_tok,
        "answer_tokens": ans_tok,
        "total_output_tokens": ct,
        "budget_hit": budget_hit,
        "finish_reason": finish_reason,
        "latency_s": round(lat, 4),
        "correct": bool(correct),
        "gold_in_answer": gold_in_text(ans_text or content, gold),
        "pred": pred_num,
        "target": gold,
        "raw_answer_preview": (ans_text or content).strip()[:200],
    }


def summarize_bucket(rows: list[dict], avg_power_w: float | None, elapsed_s: float) -> dict:
    n = len(rows)
    k = sum(1 for r in rows if r["correct"])
    k_gin = sum(1 for r in rows if r["gold_in_answer"])
    acc = round(100.0 * k / n, 2) if n else 0.0
    lo, hi = wilson_ci(k, n)
    think_avg = round(statistics.mean(r["thinking_tokens"] for r in rows), 1) if n else 0.0
    ans_avg = round(statistics.mean(r["answer_tokens"] for r in rows), 1) if n else 0.0
    tot_avg = round(statistics.mean(r["total_output_tokens"] for r in rows), 1) if n else 0.0
    trunc = sum(1 for r in rows if r.get("finish_reason") == "length")
    hits = sum(1 for r in rows if r.get("budget_hit"))
    tot_out = sum(r["total_output_tokens"] for r in rows)
    tot_lat = sum(r["latency_s"] for r in rows)
    eff_tps = round(tot_out / tot_lat, 2) if tot_lat > 0 else 0.0
    energy_j = round(avg_power_w * elapsed_s, 1) if avg_power_w is not None else None
    j_per_ans = round(energy_j / n, 1) if energy_j is not None and n else None
    j_per_correct = round(energy_j / k, 1) if energy_j is not None and k else None
    inr_per_hr = PRICE_ASSUMPTIONS_INR["laptop_amort_power_inr_per_hr"]
    inr_per_correct = round((elapsed_s / 3600.0) * inr_per_hr / k, 5) if k else None
    return {
        "n": n,
        "correct": k,
        "acc_pct": acc,
        "gold_in_ans_pct": round(100.0 * k_gin / n, 2) if n else 0.0,
        "ci95": [lo, hi],
        "think_tok_avg": think_avg,
        "ans_tok_avg": ans_avg,
        "total_tok_avg": tot_avg,
        "think_share_pct": round(100.0 * think_avg / tot_avg, 1) if tot_avg > 0 else 0.0,
        "budget_hits": hits,
        "trunc_count": trunc,
        "effective_tok_s": eff_tps,
        "elapsed_s": round(elapsed_s, 2),
        "avg_power_w": avg_power_w,
        "energy_j_total": energy_j,
        "j_per_answer": j_per_ans,
        "j_per_correct": j_per_correct,
        "inr_per_correct_laptop": inr_per_correct,
    }


def write_markdown(report: dict, md_path: Path) -> None:
    lines = [
        "# iter_03 — Phase 2 (Gate 0): Deterministic Two-Stage Thinking-Budget Sweep",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        f"- **Model:** `{report['model']}` (`-ngl {report['ngl']} -ncmoe {report['ncmoe']} -ctk {report['kv_type']} -ctv {report['kv_type']} -fa on -lm auto`)",
        "- **Enforcement:** Two-stage `/completion` hard cap (`</|THINK|>` / `</think>` aware; fixes silent bypass of `--reasoning-budget` on Param2)",
        f"- **Slice:** `{report['suite']}` (`gsm8k_indic`: {report['counts'].get('gsm8k_indic', 0)}, `gsm8k_indic_roman`: {report['counts'].get('gsm8k_indic_roman', 0)})",
        f"- **Max completion tokens:** `{report['max_tokens']}`",
        "",
        "| Budget | Combined Acc | 95% CI | Gold-in-Ans | `gsm8k_indic` | `gsm8k_roman` | Think/Ans/Tot tok | CapHits | Trunc | Eff tok/s | Avg W | J/ans | J/correct | INR/correct |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in report["budgets"]:
        c = b["combined"]
        g_ind = b["by_task"].get("gsm8k_indic", {})
        g_rom = b["by_task"].get("gsm8k_indic_roman", {})
        b_lbl = "∞ (-1)" if b["budget"] == -1 else str(b["budget"])
        lines.append(
            f"| `{b_lbl}` | **{c['acc_pct']:.2f}%** | [{c['ci95'][0]:.1f}, {c['ci95'][1]:.1f}] | {c['gold_in_ans_pct']:.1f}% "
            f"| {g_ind.get('acc_pct', 0.0):.1f}% | {g_rom.get('acc_pct', 0.0):.1f}% "
            f"| {c['think_tok_avg']:.1f} / {c['ans_tok_avg']:.1f} / {c['total_tok_avg']:.1f} "
            f"| {c['budget_hits']} | {c['trunc_count']} | {c['effective_tok_s']:.1f} "
            f"| {c['avg_power_w'] if c['avg_power_w'] is not None else '—'} "
            f"| {c['j_per_answer'] if c['j_per_answer'] is not None else '—'} "
            f"| {c['j_per_correct'] if c['j_per_correct'] is not None else '—'} "
            f"| {c['inr_per_correct_laptop'] if c['inr_per_correct_laptop'] is not None else '—'} |"
        )
    if report.get("pass3_summary"):
        p = report["pass3_summary"]
        lines += [
            "",
            f"### Reliability Check (`pass^3`, budget=`{p['budget']}`, temp=`{p['temperature']}`, n=`{p['n']}` items)",
            f"- `pass@1`: **{p['pass_at_1_pct']:.1f}%** | `pass^3` (all 3 seeds correct): **{p['pass_pow_3_pct']:.1f}%** ({p['all_3_correct']}/{p['n']})",
        ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--suite", default=str(ROOT / "evals" / "tier_L.jsonl"))
    ap.add_argument("--budgets", default="0,64,128,192,256,-1")
    ap.add_argument("--limit-per-task", type=int, default=None)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--ncmoe", type=int, default=12)
    ap.add_argument("--kv-type", default="q4_0")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--pass3-limit", type=int, default=10, help="Items for pass^3 on best budget (0 to skip)")
    args = ap.parse_args()

    budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]
    items = load_gsm8k_slice(Path(args.suite), args.limit_per_task)
    counts: dict[str, int] = {}
    for it in items:
        counts[it["task"]] = counts.get(it["task"], 0) + 1
    print(f"Loaded {len(items)} items: {counts} | budgets={budgets}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    samples_path = OUT_DIR / "iter_03_reasoning_budget_samples.jsonl"
    json_path = OUT_DIR / "iter_03_reasoning_budget.json"
    md_path = OUT_DIR / "iter_03_reasoning_budget.md"
    samples_path.write_text("", encoding="utf-8")

    port = pick_free_port()
    log_path = OUT_DIR / "iter_03_server.log"
    cmd = [
        LLAMA_SERVER,
        "-m", args.model,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", str(args.ngl),
        "-ncmoe", str(args.ncmoe),
        "-c", "2048",
        "-ctk", args.kv_type,
        "-ctv", args.kv_type,
        "-fa", "on",
        "-lm", "auto",
        "--chat-template-file", str(CHAT_TEMPLATE),
        "--no-reasoning-preserve",
    ]
    results: list[dict] = []
    pass3_summary = None

    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
        client: HTTPClient | None = None
        try:
            wait_for_health_or_exit(f"http://127.0.0.1:{port}", proc, log_path, timeout_s=180)
            client = HTTPClient(f"http://127.0.0.1:{port}", timeout=180)

            for budget in budgets:
                print(f"\n=== Budget {budget} (warm port {port}) ===", flush=True)
                poller = GPUPoller(interval_s=0.5)
                poller.start()
                t0 = time.monotonic()
                rows: list[dict] = []
                with samples_path.open("a", encoding="utf-8") as sf:
                    for idx, item in enumerate(items, 1):
                        r = run_one_item(client, item, budget, args.max_tokens, temperature=0.0, seed=SEED)
                        rows.append(r)
                        sf.write(json.dumps(r, ensure_ascii=False) + "\n")
                        sf.flush()
                        if idx % 10 == 0 or idx == len(items):
                            k_so_far = sum(1 for x in rows if x["correct"])
                            print(
                                f"  [{idx}/{len(items)}] acc={100*k_so_far/idx:.1f}% "
                                f"last={r['task']} thk={r['thinking_tokens']} ans={r['answer_tokens']} "
                                f"hit={r['budget_hit']} fin={r['finish_reason']} ok={r['correct']}",
                                flush=True,
                            )
                elapsed_s = time.monotonic() - t0
                gpu_sum = summarize_gpu(poller.stop())
                avg_w = gpu_sum.get("avg_power_w")
                combined = summarize_bucket(rows, avg_w, elapsed_s)
                by_task = {
                    t: summarize_bucket([x for x in rows if x["task"] == t], avg_w, elapsed_s)
                    for t in sorted(counts)
                }
                results.append({"budget": budget, "combined": combined, "by_task": by_task, "gpu": gpu_sum})
                print(
                    f"  DONE b={budget}: acc={combined['acc_pct']:.2f}% (gold_in={combined['gold_in_ans_pct']:.1f}%) "
                    f"tok={combined['think_tok_avg']:.1f}/{combined['ans_tok_avg']:.1f}/{combined['total_tok_avg']:.1f} "
                    f"hits={combined['budget_hits']} trunc={combined['trunc_count']} "
                    f"avgW={avg_w} J/ans={combined['j_per_answer']} elapsed={elapsed_s:.1f}s",
                    flush=True,
                )

            unres = next((r for r in results if r["budget"] == -1), None)
            if args.pass3_limit > 0 and unres is not None:
                base_acc = unres["combined"]["acc_pct"]
                cands = [r for r in results if r["budget"] >= 0 and r["combined"]["acc_pct"] >= base_acc - 2.0]
                pick = min(cands, key=lambda r: r["budget"]) if cands else unres
                best_b = pick["budget"]
                mini = items[: args.pass3_limit]
                print(f"\n=== pass^3 reliability check: budget={best_b}, n={len(mini)}, 3 seeds ===", flush=True)
                all_ok = 0
                tot_trials = 0
                ok_trials = 0
                for item in mini:
                    hits = []
                    for seed in (42, 43, 44):
                        r = run_one_item(client, item, best_b, args.max_tokens, temperature=0.6, seed=seed)
                        hits.append(r["correct"])
                        tot_trials += 1
                        if r["correct"]:
                            ok_trials += 1
                    if all(hits):
                        all_ok += 1
                pass3_summary = {
                    "budget": best_b,
                    "temperature": 0.6,
                    "n": len(mini),
                    "all_3_correct": all_ok,
                    "pass_at_1_pct": round(100.0 * ok_trials / tot_trials, 2) if tot_trials else 0.0,
                    "pass_pow_3_pct": round(100.0 * all_ok / len(mini), 2) if mini else 0.0,
                }
                print(f"  pass^3 summary: {pass3_summary}", flush=True)
        finally:
            if client is not None:
                client.close()
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

    report = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "model": args.model,
        "suite": args.suite,
        "counts": counts,
        "ngl": args.ngl,
        "ncmoe": args.ncmoe,
        "kv_type": args.kv_type,
        "max_tokens": args.max_tokens,
        "price_assumptions_inr": PRICE_ASSUMPTIONS_INR,
        "budgets": results,
        "pass3_summary": pass3_summary,
    }
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(report, md_path)
    print(f"\nSaved:\n  {json_path}\n  {md_path}\n  {samples_path}", flush=True)


if __name__ == "__main__":
    main()
