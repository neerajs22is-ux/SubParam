#!/usr/bin/env python3
"""
All-in-one A100 bf16 baseline session for SubToken (single load, resumable).

Captures everything that requires true 32 GB bf16 so only ONE A100 session is needed:
  Phase 1: Exact lm-eval-style bf16 evaluation (multi-token continuation log-likelihood
           for MCQ; greedy generation for triviaqa_en, ifeval, gsm8k_indic[_roman]).
  Phase 2: Router activation profiling via Param2MoEGate forward hooks across all
           languages + domain buckets (Rung 2 Go/No-Go skew diagnostics).
  Phase 3: Teacher top-16 final-token logits on a stratified calibration set (for
           later L4 proxy validation and optional recovery distillation).

Use --dry-run to execute all 3 phases locally on CPU with a tiny mock MoE model.
"""

import argparse
import json
import math
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.stdout.reconfigure(encoding="utf-8")

SEED = 42
SYSTEM_PROMPT = "You are a helpful assistant."
NUM_EXPERTS = 64
TOP_K = 6

HF_PUBLISHED = {
    "sanskriti": 88.6,
    "arc_challenge_indic": 90.1,
    "triviaqa_indic_mcq": 84.14,
    "indic_boolq": 87.7,
    "hellaswag_hi": 64.1,
    "mmlu_hi": 64.1,
    "triviaqa_en": 54.64,
    "logiqa": 52.35,
    "winogrande": 67.96,
    "truthfulqa_mc1": 46.42,
    "ifeval": 34.05,
}

THINK_BLOCK_RE = re.compile(r"<\|?think\|?>(.*?)</\|?think\|?>", re.IGNORECASE | re.DOTALL)
NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


class MockParam2MoEGate(nn.Module):
    """Matches Param2MoEGate.forward -> (topk_idx, topk_weight, logits)."""

    def __init__(self, hidden: int = 32, num_experts: int = NUM_EXPERTS, top_k: int = TOP_K):
        super().__init__()
        self.proj = nn.Linear(hidden, num_experts, bias=False)
        self.top_k = top_k

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.proj(x)
        probs = F.softmax(logits, dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-9)
        return topk_idx, topk_w, logits


MockParam2MoEGate.__name__ = "Param2MoEGate"


class MockCausalLM(nn.Module):
    def __init__(self, vocab: int = 256, hidden: int = 32):
        super().__init__()
        torch.manual_seed(SEED)
        self.emb = nn.Embedding(vocab, hidden)
        self.gates = nn.ModuleList([MockParam2MoEGate(hidden), MockParam2MoEGate(hidden)])
        self.head = nn.Linear(hidden, vocab)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **_kw):
        h = self.emb(input_ids)
        flat = h.view(-1, h.shape[-1])
        for gate in self.gates:
            gate(flat)
        logits = self.head(h)
        return type("Out", (), {"logits": logits})()

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 16, **_kw) -> torch.Tensor:
        cur = input_ids
        for _ in range(min(max_new_tokens, 24)):
            out = self.forward(cur)
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            cur = torch.cat([cur, nxt], dim=1)
        return cur


class MockTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        raw = text.encode("utf-8", errors="ignore")[:512]
        return [b % 255 + 1 for b in raw] or [1]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        vals = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
        if skip_special_tokens:
            vals = [v for v in vals if v != 0]
        return bytes((v - 1) % 256 for v in vals if v > 0).decode("utf-8", errors="ignore")

    def apply_chat_template(self, messages, add_generation_prompt: bool = True, enable_thinking: bool = False, **_kw) -> str:
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
            if not enable_thinking:
                parts.append("<think>\n</think>\n")
        return "".join(parts)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (round(max(0.0, center - half) * 100, 2), round(min(1.0, center + half) * 100, 2))


def normalize_text(s: str) -> str:
    return " ".join(ARTICLES_RE.sub(" ", PUNCT_RE.sub(" ", s.lower())).split())


def split_thinking(text: str) -> tuple[str, str]:
    matches = list(THINK_BLOCK_RE.finditer(text))
    if matches:
        return "\n".join(m.group(1).strip() for m in matches), THINK_BLOCK_RE.sub("", text).strip()
    low = text.lower()
    for tag in ("<think>", "<|think|>"):
        pos = low.find(tag)
        if pos != -1:
            return text[pos + len(tag) :].strip(), text[:pos].strip()
    return "", text.strip()


def extract_number(text: str) -> float | None:
    hits = NUM_RE.findall(text or "")
    if not hits:
        return None
    try:
        return float(hits[-1].replace(",", ""))
    except ValueError:
        return None


def get_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def build_prompt_for_chat(tokenizer, user_prompt: str, enable_thinking: bool) -> str:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
    try:
        txt = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if not enable_thinking and "<think>" not in txt.split("assistant")[-1]:
        txt = txt + "<think>\n</think>\n"
    return txt


@torch.no_grad()
def score_continuation(model, tokenizer, device, prefix: str, continuation: str) -> tuple[float, int]:
    """Exact sum of log-probabilities of continuation tokens conditioned on prefix."""
    p_ids = tokenizer.encode(prefix, add_special_tokens=True) if prefix else []
    c_ids = tokenizer.encode(continuation, add_special_tokens=False)
    if not c_ids:
        return (-1e9, len(p_ids))
    if p_ids:
        full_ids = p_ids + c_ids
        start = len(p_ids)
    else:
        bos = getattr(tokenizer, "bos_token_id", None)
        full_ids = ([bos] if bos is not None else [c_ids[0]]) + (c_ids if bos is not None else c_ids[1:])
        start = 1
        c_ids = full_ids[1:]
    if len(full_ids) < 2:
        return (-1e9, len(full_ids))
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    logits = model(inp).logits[0]  # (seq, vocab)
    log_probs = F.log_softmax(logits[start - 1 : start - 1 + len(c_ids)].float(), dim=-1)
    tgt = torch.tensor(c_ids, dtype=torch.long, device=device)
    total_lp = log_probs.gather(-1, tgt.unsqueeze(-1)).sum().item()
    return float(total_lp), len(p_ids)


def mcq_pairs(item: dict) -> list[tuple[str, str]]:
    task = item["task"]
    prompt = item["prompt"]
    choices = item["choices"]
    if task == "winogrande" and "_" in prompt:
        before, after = prompt.split("_", 1)
        return [(f"{before}{c}", after) for c in choices]
    if task == "hellaswag_hi":
        return [("", c) for c in choices]
    return [(prompt, f" {c}") for c in choices]


@torch.no_grad()
def score_continuations_batch(
    model, tokenizer, device, pairs: list[tuple[str, str]], batch_size: int = 16, max_batch_tokens: int = 2048
) -> list[tuple[float, int]]:
    """Exact right-padded batched continuation log-likelihoods with dynamic token-budget cap."""
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    bos = getattr(tokenizer, "bos_token_id", None)

    encoded: list[tuple[list[int], int, list[int], int]] = []
    for prefix, cont in pairs:
        p_ids = tokenizer.encode(prefix, add_special_tokens=True) if prefix else []
        c_ids = tokenizer.encode(cont, add_special_tokens=False)
        if not c_ids:
            encoded.append(([], 0, [], len(p_ids)))
            continue
        if p_ids:
            full_ids = p_ids + c_ids
            start = len(p_ids)
        else:
            full_ids = ([bos] if bos is not None else [c_ids[0]]) + (c_ids if bos is not None else c_ids[1:])
            start = 1
            c_ids = full_ids[1:]
        if len(full_ids) < 2:
            encoded.append(([], 0, [], len(full_ids)))
            continue
        encoded.append((full_ids, start, c_ids, len(p_ids)))

    results: list[tuple[float, int]] = [(-1e9, 0)] * len(pairs)
    valid_idxs = sorted((i for i, e in enumerate(encoded) if e[0]), key=lambda i: len(encoded[i][0]))
    for i, e in enumerate(encoded):
        if not e[0]:
            results[i] = (-1e9, e[3])

    pos = 0
    cap_bs = max(1, batch_size)
    while pos < len(valid_idxs):
        chunk: list[int] = []
        max_len = 0
        while pos < len(valid_idxs) and len(chunk) < cap_bs:
            cand = valid_idxs[pos]
            cand_len = len(encoded[cand][0])
            new_max = max(max_len, cand_len)
            if chunk and (len(chunk) + 1) * new_max > max_batch_tokens:
                break
            chunk.append(cand)
            max_len = new_max
            pos += 1
        inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        for row_i, orig_i in enumerate(chunk):
            seq = encoded[orig_i][0]
            inp[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[row_i, : len(seq)] = 1
        logits = model(inp, attention_mask=mask, use_cache=False).logits  # (B, L, V)
        for row_i, orig_i in enumerate(chunk):
            _seq, start, c_ids, p_len = encoded[orig_i]
            lp = F.log_softmax(logits[row_i, start - 1 : start - 1 + len(c_ids)].float(), dim=-1)
            tgt = torch.tensor(c_ids, dtype=torch.long, device=device)
            total_lp = lp.gather(-1, tgt.unsqueeze(-1)).sum().item()
            results[orig_i] = (float(total_lp), p_len)
    return results


def get_eos_ids(tokenizer) -> list[int]:
    """Collect all valid end-of-turn / EOS token IDs (<<|EOS|>> + <|im_end|>)."""
    ids: list[int] = []
    unk_id = getattr(tokenizer, "unk_token_id", None)
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        ids.append(eos)
    elif isinstance(eos, list):
        ids.extend(int(x) for x in eos if isinstance(x, int))
    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(conv):
        for tok in ("<|im_end|>", "<<|EOS|>>"):
            tid = conv(tok)
            if isinstance(tid, int) and tid >= 0 and tid != unk_id and tid not in ids:
                ids.append(tid)
    return ids


@torch.no_grad()
def generate_batch(
    model, tokenizer, device, prompts: list[str], max_new_tokens: int, use_cache: bool = True
) -> list[tuple[int, str, int]]:
    """Left-padded batched greedy generation. Returns (prompt_tokens, raw_text, output_tokens)."""
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    eos_ids = get_eos_ids(tokenizer)
    eos_arg = eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else None)
    seqs = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    max_len = max(len(s) for s in seqs)
    inp = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
    for r, s in enumerate(seqs):
        inp[r, max_len - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
        mask[r, max_len - len(s) :] = 1
    gen_ids = model.generate(
        inp,
        attention_mask=mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=use_cache,
        eos_token_id=eos_arg,
        pad_token_id=pad_id,
    )
    out: list[tuple[int, str, int]] = []
    eos_set = set(eos_ids)
    for r, s in enumerate(seqs):
        tail = gen_ids[r, max_len:]
        if eos_set:
            cut = None
            for idx_t, val in enumerate(tail.tolist()):
                if val in eos_set:
                    cut = idx_t + 1
                    break
            if cut is not None:
                tail = tail[:cut]
        raw = tokenizer.decode(tail, skip_special_tokens=False)
        out.append((len(s), raw, int(tail.shape[0])))
    return out


def build_gen_record(item: dict, pt: int, raw: str, ct: int, tokenizer, elapsed_s: float, args) -> dict:
    task = item["task"]
    enable_thinking = task in ("gsm8k_indic", "gsm8k_indic_roman")
    thinking_txt, answer_txt = split_thinking(raw)
    th_tok = len(tokenizer.encode(thinking_txt, add_special_tokens=False)) if (enable_thinking and thinking_txt) else 0
    ans_tok = max(0, ct - th_tok)
    if task == "triviaqa_en":
        norm_p = normalize_text(answer_txt or raw)
        cands = [item.get("target") or "", *(item.get("aliases") or [])]
        correct = any(normalize_text(c) and normalize_text(c) in norm_p for c in cands)
        mode = "gen_alias_match"
    elif task in ("gsm8k_indic", "gsm8k_indic_roman"):
        gold_str = item.get("target") or ""
        gold = extract_number(gold_str.split("####")[-1] if "####" in gold_str else gold_str)
        pred_num = extract_number(answer_txt or raw)
        correct = gold is not None and pred_num is not None and abs(pred_num - gold) < 1e-4
        mode = "gen_gsm8k_thinking"
    else:
        correct = False  # official IFEval scoring runs via lm-eval on Colab
        mode = "gen_ifeval_raw"
    return {
        "run_id": args.run_id,
        "iteration": "iter_00_bf16_ref",
        "model": args.model if not args.dry_run else "mock-param2-moe",
        "layer": item["layer"],
        "task": task,
        "lang": item["lang"],
        "sample_id": item["id"],
        "output_type": item["output_type"],
        "seed": SEED,
        "scoring_mode": mode,
        "prompt_tokens": pt,
        "thinking_tokens": th_tok,
        "answer_tokens": ans_tok,
        "total_output_tokens": ct,
        "latency_s": round(elapsed_s, 4),
        "correct": bool(correct),
        "acc_norm_correct": bool(correct),
        "raw_output": raw[:1200],
    }


def run_phase1(model, tokenizer, device, items: list[dict], out_dir: Path, args) -> list[dict]:
    samples_path = out_dir / "bf16_samples.jsonl"
    done_ids: set[str] = set()
    existing: list[dict] = []
    if args.resume and samples_path.exists():
        for ln in samples_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing.append(r)
                done_ids.add(r["sample_id"])
    todo = [it for it in items if it["id"] not in done_ids]
    print(f"[phase 1] total={len(items)} resume_skip={len(done_ids)} todo={len(todo)}", flush=True)
    mode = "a" if args.resume and samples_path.exists() else "w"
    t0 = time.monotonic()
    mcq_todo = [it for it in todo if it["output_type"] == "multiple_choice"]
    gen_todo = [it for it in todo if it["output_type"] != "multiple_choice"]
    done_cnt = 0

    with samples_path.open(mode, encoding="utf-8") as fout:
        # Batched MCQ continuation log-likelihoods
        bs_mcq = max(1, args.mcq_batch_size)
        for i0 in range(0, len(mcq_todo), max(1, bs_mcq // 4)):
            chunk = mcq_todo[i0 : i0 + max(1, bs_mcq // 4)]
            flat_pairs: list[tuple[str, str]] = []
            spans: list[tuple[int, int]] = []
            for it in chunk:
                ps = mcq_pairs(it)
                spans.append((len(flat_pairs), len(flat_pairs) + len(ps)))
                flat_pairs.extend(ps)
            tb = time.monotonic()
            flat_res = score_continuations_batch(
                model, tokenizer, device, flat_pairs, batch_size=bs_mcq, max_batch_tokens=args.max_batch_tokens
            )
            dt_per = (time.monotonic() - tb) / max(1, len(chunk))
            for it, (a, b) in zip(chunk, spans, strict=True):
                item_res = flat_res[a:b]
                raw_lps = [r[0] for r in item_res]
                conts = [p[1] for p in flat_pairs[a:b]]
                norm_lps = [lp / max(1, len(c.encode("utf-8"))) for lp, c in zip(raw_lps, conts, strict=True)]
                pt = max((r[1] for r in item_res), default=0)
                pred_raw = max(range(len(raw_lps)), key=lambda i: raw_lps[i])
                pred_norm = max(range(len(norm_lps)), key=lambda i: norm_lps[i])
                tgt = int(it["target"])
                rec = {
                    "run_id": args.run_id, "iteration": "iter_00_bf16_ref",
                    "model": args.model if not args.dry_run else "mock-param2-moe",
                    "layer": it["layer"], "task": it["task"], "lang": it["lang"],
                    "sample_id": it["id"], "output_type": it["output_type"], "seed": SEED,
                    "scoring_mode": "lm_eval_continuation_ll",
                    "prompt_tokens": pt, "thinking_tokens": 0, "answer_tokens": 0, "total_output_tokens": 0,
                    "latency_s": round(dt_per, 4),
                    "correct": pred_raw == tgt, "acc_norm_correct": pred_norm == tgt,
                    "pred": pred_raw, "target": tgt,
                }
                existing.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_cnt += 1
            fout.flush()
            if done_cnt % 128 < len(chunk) or done_cnt == len(mcq_todo):
                print(f"  [phase 1 mcq] {done_cnt}/{len(mcq_todo)} ({time.monotonic() - t0:.1f}s)", flush=True)

        # Batched generative tasks grouped by (max_new_tokens, enable_thinking)
        by_cfg: dict[tuple[int, bool], list[dict]] = defaultdict(list)
        for it in gen_todo:
            is_think = it["task"] in ("gsm8k_indic", "gsm8k_indic_roman")
            max_new = (48 if it["task"] == "triviaqa_en" else 512) if not args.dry_run else 12
            by_cfg[(max_new, is_think)].append(it)
        gen_done = 0
        bs_gen = max(1, args.gen_batch_size)
        for (max_new, is_think), grp in sorted(by_cfg.items()):
            for i0 in range(0, len(grp), bs_gen):
                chunk = grp[i0 : i0 + bs_gen]
                prompts = [build_prompt_for_chat(tokenizer, it["prompt"], enable_thinking=is_think) for it in chunk]
                tb = time.monotonic()
                outs = generate_batch(
                    model, tokenizer, device, prompts, max_new_tokens=max_new, use_cache=not args.no_gen_cache
                )
                dt_per = (time.monotonic() - tb) / max(1, len(chunk))
                for it, (pt, raw, ct) in zip(chunk, outs, strict=True):
                    rec = build_gen_record(it, pt, raw, ct, tokenizer, dt_per, args)
                    existing.append(rec)
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    gen_done += 1
                fout.flush()
                print(f"  [phase 1 gen] {gen_done}/{len(gen_todo)} (max_new={max_new}, think={is_think}, {time.monotonic() - t0:.1f}s)", flush=True)

    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in existing:
        by_task[r["task"]].append(r)
    summary_tasks = {}
    layer_a_accs = []
    flags = []
    for task, rows in sorted(by_task.items()):
        n = len(rows)
        k = sum(1 for r in rows if r["correct"])
        k_norm = sum(1 for r in rows if r.get("acc_norm_correct", r["correct"]))
        acc = round(100.0 * k / n, 2)
        acc_n = round(100.0 * k_norm / n, 2)
        lo, hi = wilson_ci(k, n)
        hf = HF_PUBLISHED.get(task)
        gap = round(acc - hf, 2) if hf is not None else None
        if gap is not None and abs(gap) > 3.0:
            flags.append(f"{task}: {acc}% vs HF {hf}% (gap {gap:+.2f} pt)")
        if rows[0]["layer"] == "A":
            layer_a_accs.append(acc)
        summary_tasks[task] = {
            "layer": rows[0]["layer"], "n": n, "acc_pct": acc, "acc_norm_pct": acc_n,
            "ci95": [lo, hi], "hf_published": hf, "gap_vs_hf": gap,
            "mean_think_tok": round(statistics.mean(r["thinking_tokens"] for r in rows), 1),
            "mean_ans_tok": round(statistics.mean(r["answer_tokens"] for r in rows), 1),
        }
    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "run_id": args.run_id,
        "layer_a_macro_acc_pct": round(statistics.mean(layer_a_accs), 2) if layer_a_accs else None,
        "tasks": summary_tasks,
        "reproduction_flags_gt_3pt": flags,
    }
    (out_dir / "bf16_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = [
        f"# A100 bf16 Baseline Summary (`{args.run_id}`)", "",
        f"- **Layer A macro-avg:** `{summary['layer_a_macro_acc_pct']}%` | **Samples:** `{len(existing)}`",
        "", "| Layer | Task | N | Acc% | AccNorm% | 95% CI | HF Card | Gap |",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ]
    for task, r in summary_tasks.items():
        hf = f"{r['hf_published']}" if r["hf_published"] is not None else "—"
        gap = f"{r['gap_vs_hf']:+.1f}" if r["gap_vs_hf"] is not None else "—"
        md.append(f"| {r['layer']} | `{task}` | {r['n']} | {r['acc_pct']:.1f}% | {r['acc_norm_pct']:.1f}% | [{r['ci95'][0]:.1f}, {r['ci95'][1]:.1f}] | {hf} | {gap} |")
    if flags:
        md.extend(["", "## Reproduction Flags (> 3 pt vs HF card)", *[f"- {f}" for f in flags]])
    (out_dir / "bf16_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return existing


@torch.no_grad()
def run_phase2_router(model, tokenizer, device, items: list[dict], out_dir: Path, per_group: int, resume: bool = False) -> None:
    if resume and (out_dir / "router_stats.json").exists():
        print("[phase 2] --resume: router_stats.json already exists; skipping.", flush=True)
        return
    gates = [m for m in model.modules() if type(m).__name__ == "Param2MoEGate"]
    if not gates:
        raise RuntimeError("No Param2MoEGate modules found in model — check architecture/transformers version.")
    print(f"[phase 2] Hooking {len(gates)} Param2MoEGate layers...", flush=True)

    counts: dict[str, list[list[int]]] = {}
    weight_sums: dict[str, list[list[float]]] = {}
    active_group = [""]
    hooks = []

    def make_hook(layer_idx: int):
        def hook(_mod, _inp, out):
            g = active_group[0]
            if not g or not isinstance(out, tuple) or len(out) < 2:
                return
            topk_idx, topk_w = out[0].detach().view(-1).cpu(), out[1].detach().view(-1).float().cpu()
            c = torch.bincount(topk_idx, minlength=NUM_EXPERTS)[:NUM_EXPERTS]
            w = torch.zeros(NUM_EXPERTS, dtype=torch.float32)
            w.scatter_add_(0, topk_idx.clamp(0, NUM_EXPERTS - 1), topk_w)
            for e in range(NUM_EXPERTS):
                counts[g][layer_idx][e] += int(c[e].item())
                weight_sums[g][layer_idx][e] += float(w[e].item())
        return hook

    for li, gate in enumerate(gates):
        hooks.append(gate.register_forward_hook(make_hook(li)))

    groups: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        if len(groups[it["lang"]]) < per_group:
            groups[it["lang"]].append(it)
        if it["task"] in ("gsm8k_indic", "gsm8k_indic_roman") and len(groups["domain:math"]) < per_group:
            groups["domain:math"].append(it)
        elif it["task"] == "when2call" and len(groups["domain:tool_calling"]) < per_group:
            groups["domain:tool_calling"].append(it)
        elif it["task"] == "sanskriti" and len(groups["domain:cultural"]) < per_group:
            groups["domain:cultural"].append(it)

    try:
        for g, g_items in sorted(groups.items()):
            counts[g] = [[0] * NUM_EXPERTS for _ in gates]
            weight_sums[g] = [[0.0] * NUM_EXPERTS for _ in gates]
            active_group[0] = g
            for it in g_items:
                ids = tokenizer.encode(it["prompt"][:1024], add_special_tokens=True)[:256]
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                model(inp, use_cache=False)
            print(f"  [phase 2] group={g} ({len(g_items)} prompts)", flush=True)
    finally:
        for h in hooks:
            h.remove()

    # Diagnostics: normalized entropy, top-16 Jaccard vs en/hi, cold experts (< 0.5% Indic traffic)
    norm_ent: dict[str, float] = {}
    top16_sets: dict[str, list[set[int]]] = {}
    max_h = math.log(NUM_EXPERTS)
    for g, mat in counts.items():
        ents = []
        tsets = []
        for row in mat:
            tot = sum(row)
            if tot == 0:
                continue
            p = [x / tot for x in row]
            ents.append(-sum(pi * math.log(pi + 1e-12) for pi in p) / max_h)
            tsets.append(set(sorted(range(NUM_EXPERTS), key=lambda e: row[e], reverse=True)[:16]))
        norm_ent[g] = round(statistics.mean(ents), 4) if ents else 1.0
        top16_sets[g] = tsets

    def mean_jaccard(g1: str, g2: str) -> float | None:
        if g1 not in top16_sets or g2 not in top16_sets:
            return None
        vals = [len(a & b) / max(1, len(a | b)) for a, b in zip(top16_sets[g1], top16_sets[g2], strict=False)]
        return round(statistics.mean(vals), 4) if vals else None

    pairs = [("hi", "en"), ("kn", "hi"), ("ta", "hi"), ("kn", "en"), ("ta", "en"), ("domain:math", "en")]
    overlap = {f"{a}_vs_{b}": mean_jaccard(a, b) for a, b in pairs if mean_jaccard(a, b) is not None}

    indic_keys = [k for k in counts if k in ("bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te")]
    cold_per_layer = []
    for li in range(len(gates)):
        agg = [sum(counts[k][li][e] for k in indic_keys) for e in range(NUM_EXPERTS)]
        tot = sum(agg)
        cold = [e for e in range(NUM_EXPERTS) if tot > 0 and (agg[e] / tot) < 0.005]
        cold_per_layer.append(len(cold))

    mean_ent = round(statistics.mean(norm_ent.values()), 4) if norm_ent else 1.0
    go_signal = "GO (strong skew / potential pruning)" if mean_ent < 0.85 else "MIXED/WEAK (favor mixed-precision over pruning)"

    stats = {
        "n_layers": len(gates), "num_experts": NUM_EXPERTS,
        "norm_entropy": norm_ent, "mean_norm_entropy": mean_ent,
        "top16_jaccard_overlap": overlap,
        "cold_experts_lt_0_5pct_indic_per_layer": cold_per_layer,
        "rung2_signal": go_signal,
        "counts": counts, "weight_sums": weight_sums,
    }
    (out_dir / "router_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    md = [
        "# Router Activation Profile (Rung 2 Diagnostics)", "",
        f"- **Layers hooked:** `{len(gates)}` (`Param2MoEGate`, 64 experts, top-6)",
        f"- **Mean normalized entropy:** `{mean_ent}` (`1.0` = uniform) → **{go_signal}**",
        f"- **Cold experts (<0.5% Indic traffic) per layer:** `{cold_per_layer}`",
        "", "## Top-16 Expert Jaccard Overlap", "",
        *[f"- `{k}`: `{v}`" for k, v in overlap.items()],
        "", "## Normalized Entropy by Group", "",
        *[f"- `{g}`: `{v}`" for g, v in sorted(norm_ent.items())],
    ]
    (out_dir / "router_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[phase 2] mean_entropy={mean_ent} signal={go_signal}", flush=True)


@torch.no_grad()
def run_phase3_teacher(model, tokenizer, device, items: list[dict], out_dir: Path, calib_limit: int, resume: bool = False) -> None:
    if resume and (out_dir / "teacher_calib_top16.pt").exists():
        print("[phase 3] --resume: teacher_calib_top16.pt already exists; skipping.", flush=True)
        return
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_lang[it["lang"]].append(it)
    selected: list[dict] = []
    langs = sorted(by_lang.keys())
    idx = 0
    while len(selected) < min(calib_limit, len(items)):
        added = False
        for lg in langs:
            if idx < len(by_lang[lg]) and len(selected) < calib_limit:
                selected.append(by_lang[lg][idx])
                added = True
        if not added:
            break
        idx += 1

    print(f"[phase 3] Capturing top-16 teacher logits on {len(selected)} stratified prompts...", flush=True)
    top_vals = []
    top_ids = []
    index_path = out_dir / "teacher_calib_index.jsonl"
    with index_path.open("w", encoding="utf-8") as fout:
        for i, it in enumerate(selected):
            ids = tokenizer.encode(it["prompt"][:1024], add_special_tokens=True)[:256]
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            logits = model(inp, use_cache=False).logits[0, -1, :].float()
            vals, tids = torch.topk(logits, k=16)
            top_vals.append(vals.to(torch.float16).cpu())
            top_ids.append(tids.to(torch.int32).cpu())
            fout.write(json.dumps({
                "row": i, "sample_id": it["id"], "task": it["task"],
                "lang": it["lang"], "prompt_tokens": len(ids),
            }) + "\n")
    torch.save(
        {"top16_values": torch.stack(top_vals), "top16_ids": torch.stack(top_ids)},
        out_dir / "teacher_calib_top16.pt",
    )
    print(f"[phase 3] Saved teacher_calib_top16.pt ({len(selected)} rows)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="bharatgenai/Param2-17B-A2.4B-Thinking")
    p.add_argument("--suite", default="evals/tier_F.jsonl")
    p.add_argument("--output-dir", default="./a100_out")
    p.add_argument("--run-id", default="iter_00_bf16_a100")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit-per-task", type=int, default=None)
    p.add_argument("--router-samples-per-group", type=int, default=60)
    p.add_argument("--calib-limit", type=int, default=300)
    p.add_argument("--mcq-batch-size", type=int, default=8)
    p.add_argument("--max-batch-tokens", type=int, default=2048, help="Cap B*L so vocab=128k fp32 logits fit 40GB A100")
    p.add_argument("--gen-batch-size", type=int, default=8)
    p.add_argument("--no-gen-cache", action="store_true", help="Disable KV cache in model.generate if needed")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = [json.loads(ln) for ln in Path(args.suite).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit_per_task:
        seen: dict[str, int] = defaultdict(int)
        filtered = []
        for it in items:
            if seen[it["task"]] < args.limit_per_task:
                filtered.append(it)
                seen[it["task"]] += 1
        items = filtered

    if args.dry_run:
        print("[init] --dry-run: using MockCausalLM (2 Param2MoEGate layers, CPU)", flush=True)
        model = MockCausalLM().eval()
        tokenizer = MockTokenizer()
        device = torch.device("cpu")
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"[init] Loading {args.model} in bfloat16...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
        tokenizer.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(
            args.model, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto"
        )
        model.eval()
        device = get_device(model)

    # Run fast, high-value bf16-only captures FIRST (router stats + teacher logits, ~3 min),
    # then run full Phase 1 eval so even a mid-run disconnect never loses Phases 2 & 3.
    run_phase2_router(model, tokenizer, device, items, out_dir, args.router_samples_per_group, resume=args.resume)
    run_phase3_teacher(model, tokenizer, device, items, out_dir, args.calib_limit, resume=args.resume)
    run_phase1(model, tokenizer, device, items, out_dir, args)
    print(f"[done] All 3 phases finished -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
