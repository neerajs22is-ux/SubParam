#!/usr/bin/env python3
"""
Single llama-server.exe session running:
  Step 1: Multilingual smoke test + <think> tag leakage check (--reasoning off)
  Step 3: Indic tokenizer fertility & token tax across evals/tier_F.jsonl via /tokenize

Outputs:
  results/iter_00_smoke.json
  results/iter_00_fertility.json
  results/iter_00_fertility.md
  results/iter_00_server.log
"""

import argparse
import http.client
import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
MODEL = r"c:\SubToken\models\Param2-17B-A2.4B-Thinking-Q4_K_M.gguf"
LLAMA_SERVER = r"C:\tools\llama-cpp\llama-server.exe"
CHAT_TEMPLATE = ROOT / "configs" / "param2_chat_template.jinja"
STOP_TOKENS = ["<<|EOS|>>", "<|im_end|>", "<|im_start|>"]
SYSTEM_PROMPT = "You are a helpful assistant."
HOST = "127.0.0.1"
PORT = 8080
OUT_DIR = ROOT / "results"
TIER_F = ROOT / "evals" / "tier_F.jsonl"
BENCH_JSON = OUT_DIR / "iter_00_bench.json"

SMOKE_PROMPTS = [
    ("en", "Explain in two sentences why the sky appears blue."),
    ("hi", "भारत की राजधानी क्या है और इसके दो प्रमुख ऐतिहासिक स्मारक कौन से हैं? दो वाक्यों में उत्तर दें।"),
    ("kn", "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಯಾವುದು? ಒಂದು ವಾಕ್ಯದಲ್ಲಿ ಉತ್ತರಿಸಿ."),
    ("ta", "தமிழ்நாட்டின் தலைநகரம் எது? ஒரு வாக்கியத்தில் பதில் அளிக்கவும்."),
    ("en_arith", "Compute 17 * 24 + 19."),
]

THINK_RE = re.compile(r"<\|?/?think\|?>", re.IGNORECASE)


def pick_best_ncmoe(cli_ncmoe: int | None) -> int:
    if cli_ncmoe is not None:
        return cli_ncmoe
    if BENCH_JSON.exists():
        data = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
        if data.get("best_ncmoe") is not None:
            return int(data["best_ncmoe"])
    return 20


def wait_for_health(timeout_s: int = 180) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            conn = http.client.HTTPConnection(HOST, PORT, timeout=5)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            conn.close()
            if resp.status == 200:
                print(f"[server] healthy: {body.strip()}", flush=True)
                return
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(1.5)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s")


def post_json(conn: http.client.HTTPConnection, path: str, payload: dict) -> tuple[http.client.HTTPConnection, dict]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
    for attempt in range(2):
        try:
            conn.request("POST", path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status} from {path}: {raw[:400]}")
            return conn, json.loads(raw)
        except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError):
            conn.close()
            if attempt == 1:
                raise
            conn = http.client.HTTPConnection(HOST, PORT, timeout=180)
    raise RuntimeError("Unreachable")


def run_smoke(conn: http.client.HTTPConnection, ncmoe: int) -> tuple[http.client.HTTPConnection, dict, list[str]]:
    print("[step 1] Running smoke tests (temp=0, seed=42, max_tokens=256, enable_thinking=false, custom template)...", flush=True)
    results = []
    failures = []
    for name, prompt in SMOKE_PROMPTS:
        payload = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "seed": 42,
            "max_tokens": 256,
            "stop": STOP_TOKENS,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.monotonic()
        conn, data = post_json(conn, "/v1/chat/completions", payload)
        latency_s = time.monotonic() - t0
        choice = data["choices"][0]
        msg = choice.get("message", {})
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        usage = data.get("usage") or {}
        timings = data.get("timings") or {}
        leak_content = bool(THINK_RE.search(content)) or "<think" in content.lower() or "<|think" in content.lower()
        leak_reasoning = bool(reasoning.strip()) or bool(THINK_RE.search(reasoning))
        rec = {
            "id": name,
            "prompt": prompt,
            "finish_reason": choice.get("finish_reason"),
            "latency_s": round(latency_s, 3),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "predicted_per_second": timings.get("predicted_per_second"),
            "prompt_per_second": timings.get("prompt_per_second"),
            "think_tag_in_content": leak_content,
            "reasoning_content_nonempty": leak_reasoning,
            "reasoning_content": reasoning,
            "content": content,
        }
        results.append(rec)
        print(
            f"  [{name}] finish={rec['finish_reason']} pt={rec['prompt_tokens']} ct={rec['completion_tokens']} "
            f"lat={rec['latency_s']}s think_leak={leak_content} reasoning_nonempty={leak_reasoning} | "
            f"content={content[:120]!r}",
            flush=True,
        )
        if rec["finish_reason"] != "stop":
            failures.append(f"{name}: finish_reason={rec['finish_reason']} (expected stop)")
        if leak_content:
            failures.append(f"{name}: think tag leaked into content")
        if name == "en_arith" and "427" not in content:
            failures.append(f"{name}: expected '427' in content")
        if name in ("hi", "kn", "ta") and not content.strip():
            failures.append(f"{name}: empty content")
        if name == "ta" and "<சந்தி>" in content:
            failures.append(f"{name}: degenerated to '<சந்தி>'")

    out = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "model": MODEL,
        "ncmoe": ncmoe,
        "server_flags": (
            f"-ngl 99 -ncmoe {ncmoe} -c 4096 --jinja --chat-template-file {CHAT_TEMPLATE} "
            "--reasoning off --no-reasoning-preserve"
        ),
        "stop_tokens": STOP_TOKENS,
        "system_prompt": SYSTEM_PROMPT,
        "checks_passed": len(failures) == 0,
        "failures": failures,
        "results": results,
    }
    smoke_path = OUT_DIR / "iter_00_smoke_fixed.json"
    smoke_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[step 1] wrote {smoke_path} | checks_passed={out['checks_passed']}", flush=True)
    if failures:
        for f_msg in failures:
            print(f"  [FAIL] {f_msg}", flush=True)
    return conn, out, failures


def run_fertility(conn: http.client.HTTPConnection) -> tuple[http.client.HTTPConnection, dict]:
    print("[step 3] Probing /tokenize response shape...", flush=True)
    conn, probe = post_json(conn, "/tokenize", {"content": "hello world", "add_special": False})
    if "tokens" not in probe or not isinstance(probe["tokens"], list):
        raise RuntimeError(f"Unexpected /tokenize response shape: {probe}")
    print(f"  probe OK: 'hello world' -> {len(probe['tokens'])} tokens", flush=True)

    items = [json.loads(line) for line in TIER_F.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"[step 3] Tokenizing {len(items)} items from tier_F.jsonl...", flush=True)

    by_lang = defaultdict(lambda: {"n": 0, "tokens": 0, "words": 0, "chars": 0})
    by_task_lang = defaultdict(lambda: {"n": 0, "tokens": 0, "words": 0, "chars": 0})

    t_start = time.monotonic()
    for i, item in enumerate(items, 1):
        text = item["prompt"]
        conn, res = post_json(conn, "/tokenize", {"content": text, "add_special": False})
        ntok = len(res["tokens"])
        nword = max(1, len(text.split()))
        nchar = len(text)
        lang = item["lang"]
        task = item["task"]

        for bucket in (by_lang[lang], by_task_lang[(task, lang)]):
            bucket["n"] += 1
            bucket["tokens"] += ntok
            bucket["words"] += nword
            bucket["chars"] += nchar

        if i == 100:
            dt = time.monotonic() - t_start
            proj = dt * (len(items) / 100.0)
            print(f"  [100/{len(items)}] {dt:.2f}s elapsed (projected total {proj:.1f}s)", flush=True)
        elif i % 1000 == 0:
            print(f"  [{i}/{len(items)}] {time.monotonic() - t_start:.1f}s elapsed", flush=True)

    elapsed = time.monotonic() - t_start
    print(f"[step 3] Finished tokenizing {len(items)} items in {elapsed:.1f}s", flush=True)

    def finalize(b: dict) -> dict:
        return {
            "n_prompts": b["n"],
            "total_tokens": b["tokens"],
            "total_words": b["words"],
            "total_chars": b["chars"],
            "tokens_per_word": round(b["tokens"] / b["words"], 4),
            "tokens_per_char": round(b["tokens"] / max(1, b["chars"]), 4),
            "mean_tokens_per_prompt": round(b["tokens"] / max(1, b["n"]), 2),
        }

    lang_stats = {k: finalize(v) for k, v in sorted(by_lang.items())}
    en_tpw = lang_stats.get("en", {}).get("tokens_per_word")
    for v in lang_stats.values():
        v["tax_vs_en_tpw"] = round(v["tokens_per_word"] / en_tpw, 3) if en_tpw else None

    task_stats = {}
    for (task, lang), b in sorted(by_task_lang.items()):
        task_stats.setdefault(task, {})[lang] = finalize(b)

    # Parallel-task ratios vs Hindi (for Indic-only tasks) and vs English (if present)
    for task, lmap in task_stats.items():
        ref_key = "en" if "en" in lmap else ("hi" if "hi" in lmap else None)
        ref_tpw = lmap[ref_key]["tokens_per_word"] if ref_key else None
        for lang, st in lmap.items():
            st["ref_lang"] = ref_key
            st["tax_vs_ref_tpw"] = round(st["tokens_per_word"] / ref_tpw, 3) if ref_tpw else None
            st["tax_vs_ref_mean_tok"] = (
                round(st["mean_tokens_per_prompt"] / lmap[ref_key]["mean_tokens_per_prompt"], 3)
                if ref_key and lmap[ref_key]["mean_tokens_per_prompt"]
                else None
            )

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "model": MODEL,
        "source_suite": str(TIER_F),
        "n_items": len(items),
        "elapsed_s": round(elapsed, 2),
        "by_lang": lang_stats,
        "by_task": task_stats,
    }

    json_path = OUT_DIR / "iter_00_fertility.json"
    md_path = OUT_DIR / "iter_00_fertility.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# iter_00_baseline: Param2 Tokenizer Fertility & Indic Token Tax",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Model:** `{MODEL}`",
        f"- **Items tokenized:** `{len(items)}` from `evals/tier_F.jsonl` in `{elapsed:.1f}s`",
        "",
        "## Aggregate by Language (note: task mix differs between `en` and Indic slices)",
        "",
        "| lang | prompts | total tokens | total words | tokens/word | tokens/char | mean tok/prompt | tax vs `en` (tok/word) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lang, st in sorted(lang_stats.items(), key=lambda kv: kv[1]["tokens_per_word"], reverse=True):
        lines.append(
            f"| `{lang}` | {st['n_prompts']} | {st['total_tokens']} | {st['total_words']} | "
            f"{st['tokens_per_word']:.4f} | {st['tokens_per_char']:.4f} | {st['mean_tokens_per_prompt']:.1f} | "
            f"{st['tax_vs_en_tpw'] if st['tax_vs_en_tpw'] is not None else '—'}× |"
        )

    for task in ("arc_challenge_indic", "triviaqa_indic_mcq", "indic_boolq", "gsm8k_indic", "gsm8k_indic_roman"):
        if task not in task_stats:
            continue
        lines.extend([
            "",
            f"## Parallel Task: `{task}` (tax vs `hi`)",
            "",
            "| lang | prompts | tokens/word | mean tok/prompt | mean-tok ratio vs `hi` | tok/word ratio vs `hi` |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for lang, st in sorted(task_stats[task].items(), key=lambda kv: kv[1]["mean_tokens_per_prompt"], reverse=True):
            rm = f"{st['tax_vs_ref_mean_tok']:.3f}×" if st["tax_vs_ref_mean_tok"] is not None else "—"
            rt = f"{st['tax_vs_ref_tpw']:.3f}×" if st["tax_vs_ref_tpw"] is not None else "—"
            lines.append(
                f"| `{lang}` | {st['n_prompts']} | {st['tokens_per_word']:.4f} | {st['mean_tokens_per_prompt']:.1f} | {rm} | {rt} |"
            )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[step 3] wrote {json_path} and {md_path}", flush=True)
    return conn, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ncmoe", type=int, default=None)
    parser.add_argument("--smoke-only", action="store_true", help="Skip Step 3 fertility scan")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ncmoe = pick_best_ncmoe(args.ncmoe)
    log_path = OUT_DIR / ("iter_00_server_fixed.log" if args.smoke_only else "iter_00_server.log")

    cmd = [
        LLAMA_SERVER,
        "-m", MODEL,
        "--host", HOST,
        "--port", str(PORT),
        "-ngl", "99",
        "-ncmoe", str(ncmoe),
        "-c", "4096",
        "--jinja",
        "--chat-template-file", str(CHAT_TEMPLATE),
        "--reasoning", "off",
        "--no-reasoning-preserve",
    ]
    print(f"[server] starting: {' '.join(cmd)}", flush=True)
    log_file = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    conn = None
    failures: list[str] = []
    try:
        wait_for_health(timeout_s=180)
        conn = http.client.HTTPConnection(HOST, PORT, timeout=180)
        conn, _, failures = run_smoke(conn, ncmoe)
        if not args.smoke_only:
            conn, _ = run_fertility(conn)
    finally:
        if conn is not None:
            conn.close()
        if proc.poll() is None:
            print(f"[server] terminating pid={proc.pid}...", flush=True)
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        log_file.close()
        print("[server] stopped.", flush=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
