#!/usr/bin/env python3
"""
Generate exact replay tensor-type files from results/l4_gate1_dkl/quant_manifest_gate1.json
AND build paper-grade, 7-layer shift-left verified colab/SubToken_L4_Gate1_Replay.ipynb.

Paper-grade upgrades baked in (~95–115 min, ~4.3–5.2 Colab units):
  - True bf16 reference hygiene (292 tensors, output.weight, fixed template, zero Q8_0 proxy)
  - 3 surgical replays ONLY (S1_9.0gib, S2_8.2gib, S2_est_8.2gib) w/ $(nproc) threads
  - Dual-domain KLD: Indic (--chunks 32, chunk-exact 4K/8K/16K curve!) + Held-Out EN (--chunks 16)
  - p99 / p99.9 / Median / Max KLD + Same top-p % + kld_raw_*.txt saved
  - 4k / 8k / 16k long-context q4_0 KV curve + real L4 Watts on S2_8.2gib (error-isolated)
  - Auto-picks winning quant (S2_8.2gib if 8K KLD <= 0.08 and <= S1 + 0.025, else S1_9.0gib)
  - Runs FULL tier_F (9,788 items) on the auto-picked winner with:
      * 10-bin Expected Calibration Error (ECE) on MCQ logprobs
      * S1 (non-thinking) vs. S2 (thinking) stratification + gsm8k_indic inflation vs Q4_K_M
      * pass^3 reliability check (20 math items x 3 seeds, temp=0.6) -> winner_pass3_reliability.json
      * Agentic/procedural guardrails (when2call + raw outputs for exact 25/25 IFEval strict)
  - Checksummed Admission Manifest (SHA-256s, hardware-tier ladder 6/12/24 GB, offload flags)
  - AUTO_UNASSIGN = True in Cell 6 finally: + all error paths
"""

from __future__ import annotations

import ast
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
G1_DIR = ROOT / "results" / "l4_gate1_dkl"
REPLAY_DIR = G1_DIR / "replay_types"
ANCHORS_PATH = ROOT / "results" / "iter_01" / "tensor_types_anchors_only.txt"
EVAL_NB_PATH = ROOT / "colab" / "SubToken_L4_Eval.ipynb"
OUT_NB = ROOT / "colab" / "SubToken_L4_Gate1_Replay.ipynb"

SURGICAL_LABELS = ["S1_9.0gib", "S2_8.2gib", "S2_est_8.2gib"]


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(code: str) -> dict:
    ast.parse(code)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True),
    }


def generate_replay_files() -> list[str]:
    manifest = json.loads((G1_DIR / "quant_manifest_gate1.json").read_text(encoding="utf-8"))
    anchors = [ln.strip() for ln in ANCHORS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(anchors) == 107, f"Expected 107 anchors, got {len(anchors)}"
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    for label in SURGICAL_LABELS:
        info = manifest[label]
        exp = info["expert_types"]
        assert len(exp) == 60, f"{label}: expected 60 expert tensors, got {len(exp)}"
        lines = list(anchors)
        for tname in sorted(exp):
            lines.append(f"^{re.escape(tname)}$={exp[tname].upper()}")
        out_p = REPLAY_DIR / f"tensor_types_{label}.txt"
        out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cnt = Counter(v.upper() for v in exp.values())
        print(f"{label:15s} | {info['actual_gib']:.3f} GiB | {len(lines)} rules | {dict(cnt)}")
    return SURGICAL_LABELS


def build_cell6_from_verified_eval() -> str:
    """Reuse exact verified SubToken_L4_Eval.ipynb Cell 3, auto-pick winner & run FULL tier_F (9,788 items)!"""
    nb = json.loads(EVAL_NB_PATH.read_text(encoding="utf-8"))
    src = "".join(nb["cells"][3]["source"])
    old_models = (
        "MODELS = [\n"
        "    ('Q4_K_M_clean', 'SubToken-Param2-Q4_K_M_clean.gguf', 9.820),\n"
        "    ('P1_conservative', 'SubToken-Param2-P1_conservative.gguf', 9.178),\n"
        "    ('P2_balanced', 'SubToken-Param2-P2_balanced.gguf', 8.190),\n"
        "]"
    )
    new_models = (
        "# Auto-pick the single winning quant from Cell 5 (use 8K chunk-16 KLD to match Phase 1 threshold!)\n"
        "import json\n"
        "from pathlib import Path\n"
        "_kld_json = Path('/content/drive/MyDrive/SubToken/l4_gate1_dkl/kl_cliff_report_gate1_final.json')\n"
        "_kld_rows = {r['model']: r for r in json.loads(_kld_json.read_text(encoding='utf-8'))} if _kld_json.exists() else {}\n"
        "_s1 = _kld_rows.get('S1_9.0gib', {})\n"
        "_s2 = _kld_rows.get('S2_8.2gib', {})\n"
        "_s2e = _kld_rows.get('S2_est_8.2gib', {})\n"
        "_s1_k = _s1.get('kld_8k_phase1') if _s1.get('kld_8k_phase1') is not None else _s1.get('mean_kld')\n"
        "_s2_k = _s2.get('kld_8k_phase1') if _s2.get('kld_8k_phase1') is not None else _s2.get('mean_kld')\n"
        "_s2e_k = _s2e.get('kld_8k_phase1') if _s2e.get('kld_8k_phase1') is not None else _s2e.get('mean_kld')\n"
        "if _s2_k is not None and _s2e_k is not None and _s2e_k < _s2_k:\n"
        "    print(f'WARNING: S2_est_8.2gib ({_s2e_k:.5f}) beat S2_8.2gib ({_s2_k:.5f}) on 8K KLD — review sensitivity hypothesis!', flush=True)\n"
        "if _s2_k is not None and _s2_k <= 0.08 and (_s1_k is None or _s2_k <= _s1_k + 0.025):\n"
        "    MODELS = [('S2_8.2gib', 'SubToken-Param2-S2_8.2gib.gguf', _s2.get('gib', 8.196))]\n"
        "    _win_reason = f'S2_8.2gib 8K KLD {_s2_k:.5f} <= 0.08 and within +0.025 of S1 ({_s1_k})'\n"
        "else:\n"
        "    MODELS = [('S1_9.0gib', 'SubToken-Param2-S1_9.0gib.gguf', _s1.get('gib', 8.997))]\n"
        "    _win_reason = f'Defaulted to safer S1_9.0gib (S1 8K KLD={_s1_k}, S2 8K KLD={_s2_k})'\n"
        "_win_path = Path('/content/quants_gate1') / MODELS[0][1]\n"
        "assert _win_path.exists(), f'Selected winner GGUF missing: {_win_path}'\n"
        "_sel_out = Path('/content/drive/MyDrive/SubToken/l4_gate1_dkl/winner_selection.json')\n"
        "_sel_out.parent.mkdir(parents=True, exist_ok=True)\n"
        "_sel_out.write_text(json.dumps({\n"
        "    'winner': MODELS[0][0], 'gguf': MODELS[0][1], 'gib': MODELS[0][2],\n"
        "    'metric': 'kld_8k_phase1_or_mean_kld', 's1_kld': _s1_k, 's2_kld': _s2_k, 's2_est_kld': _s2e_k,\n"
        "    'reason': _win_reason,\n"
        "}, indent=2), encoding='utf-8')\n"
        "print(f'Auto-selected winner for FULL tier_F (9,788 items): {MODELS} | {_win_reason}', flush=True)"
    )
    assert old_models in src, "SubToken_L4_Eval.ipynb MODELS block changed unexpectedly"
    src = src.replace(old_models, new_models, 1)
    assert "QUANTS_DIR = WORKDIR / 'l4_quant_factory' / 'quants'" in src
    src = src.replace(
        "QUANTS_DIR = WORKDIR / 'l4_quant_factory' / 'quants'",
        "QUANTS_DIR = Path('/content/quants_gate1')",
        1,
    )
    assert "OUT_DIR = WORKDIR / 'l4_eval_tier_P'" in src
    src = src.replace(
        "OUT_DIR = WORKDIR / 'l4_eval_tier_P'",
        "OUT_DIR = WORKDIR / 'l4_gate1_dkl' / 'tier_F'",
        1,
    )
    assert "SUITE_PATH = WORKDIR / 'tier_P.jsonl'" in src
    src = src.replace(
        "SUITE_PATH = WORKDIR / 'tier_P.jsonl'",
        "SUITE_PATH = WORKDIR / 'tier_F.jsonl'",
        1,
    )
    for old_s, new_s in [
        ("tier_P_comparison.json", "tier_F_comparison.json"),
        ("tier_P_comparison.md", "tier_F_comparison.md"),
        ("# L4 `tier_P` (3,140 items)", "# L4 `tier_F` (9,788 items)"),
    ]:
        assert old_s in src, f"Expected {old_s!r} in SubToken_L4_Eval.ipynb"
        src = src.replace(old_s, new_s, 1)
    assert "# Cell 3 — EVALUATE Q4_K_M_clean, P1_conservative, P2_balanced ON tier_P (3,140 items) + AUTO-DISCONNECT" in src
    src = src.replace(
        "# Cell 3 — EVALUATE Q4_K_M_clean, P1_conservative, P2_balanced ON tier_P (3,140 items) + AUTO-DISCONNECT",
        "# Cell 6 — AUTO-PICK WINNER & RUN FULL tier_F (9,788 items) + ECE + S1/S2 INFLATION + pass^3 + ADMISSION",
        1,
    )

    # Append paper-grade post-eval summary (10-bin ECE, S1 vs S2 inflation, admission gate) right before `except Exception:`
    post_eval = """
    # Paper-grade post-eval analytics: 10-bin ECE, S1/S2 stratification, think-token inflation & admission gate
    def compute_ece_and_regimes(samples_file):
        rows_all = [json.loads(ln) for ln in samples_file.open(encoding='utf-8') if ln.strip()]
        bins = [[0, 0.0, 0.0] for _ in range(10)]  # [count, sum_conf, sum_acc]
        s1_ok = s1_n = s2_ok = s2_n = 0
        s2_think = []
        s2_indic_think = []
        s2_trunc = 0
        for r in rows_all:
            if r.get('task') in ('gsm8k_indic', 'gsm8k_indic_roman'):
                s2_n += 1
                s2_ok += int(bool(r.get('correct')))
                tk_v = int(r.get('thinking_tokens') or 0)
                s2_think.append(tk_v)
                if r.get('task') == 'gsm8k_indic':
                    s2_indic_think.append(tk_v)
                if r.get('finish_reason') == 'length':
                    s2_trunc += 1
            else:
                s1_n += 1
                s1_ok += int(bool(r.get('correct')))
                clp = r.get('choice_logprobs') or {}
                vals = [v for v in clp.values() if isinstance(v, (int, float))]
                if vals:
                    mx = max(vals)
                    exps = [math.exp(v - mx) for v in vals]
                    conf = max(exps) / sum(exps)
                    bi = min(9, int(conf * 10))
                    bins[bi][0] += 1
                    bins[bi][1] += conf
                    bins[bi][2] += int(bool(r.get('correct')))
        tot_mcq = sum(b[0] for b in bins)
        ece = sum((b[0] / tot_mcq) * abs(b[2] / b[0] - b[1] / b[0]) for b in bins if b[0] > 0) if tot_mcq else None
        mean_thk_all = round(statistics.mean(s2_think), 1) if s2_think else 0.0
        mean_thk_indic = round(statistics.mean(s2_indic_think), 1) if s2_indic_think else 0.0
        return {
            'ece_10bin': round(ece, 4) if ece is not None else None,
            's1_non_think_acc_pct': round(100.0 * s1_ok / s1_n, 2) if s1_n else 0.0,
            's2_think_acc_pct': round(100.0 * s2_ok / s2_n, 2) if s2_n else 0.0,
            's2_all_math_mean_think_tok': mean_thk_all,
            's2_gsm8k_indic_mean_think_tok': mean_thk_indic,
            's2_think_inflation_vs_q4': round(mean_thk_indic / 305.1, 3),
            's2_think_baseline_note': 'Q4_K_M_clean tier_P gsm8k_indic = 305.1 tok',
            's2_trunc_512_count': s2_trunc,
        }

    kld_path = WORKDIR / 'l4_gate1_dkl' / 'kl_cliff_report_gate1_final.json'
    kld_map = {r['model']: r for r in json.loads(kld_path.read_text(encoding='utf-8'))} if kld_path.exists() else {}
    admission = {
        'llama_cpp_commit': 'b20d25c0039729d5377509de1e1cd3fb6fe7e910',
        'requantize_ban_enforced': True,
        'hardware_tier_ladder': {
            '6GB_VRAM_laptop': {'flags': '-ngl 99 -ncmoe 12 -ctk q4_0 -ctv q4_0 -fa on -lm auto', 'ctx_budget': '4K-8K'},
            '12GB_VRAM_desktop': {'flags': '-ngl 99 -ncmoe 0 -ctk q4_0 -ctv q4_0 -fa on -lm auto', 'ctx_budget': '16K-32K'},
            '24GB_L4_server': {'flags': '-ngl 99 -ncmoe 0 -ctk q4_0 -ctv q4_0 -fa on -lm auto', 'ctx_budget': '32K'},
        },
        'models': {},
    }
    for lbl, fname, gib in MODELS:
        sf = OUT_DIR / f'{lbl}_samples.jsonl'
        reg = compute_ece_and_regimes(sf) if sf.exists() else {}
        km = kld_map.get(lbl, {})
        arc_acc = summaries.get(lbl, {}).get('tasks', {}).get('arc_challenge_indic', {}).get('acc_pct', 0.0)
        k8 = km.get('kld_8k_phase1') if km.get('kld_8k_phase1') is not None else km.get('mean_kld')
        kld_ok = (k8 is not None and k8 <= 0.08)
        p99_ok = (km.get('p99_kld') is None or km['p99_kld'] <= 1.0)
        arc_ok = arc_acc >= 48.0
        admission['models'][lbl] = {
            'gib': gib,
            'kld': km,
            'regimes_and_ece': reg,
            'arc_challenge_indic_pct': arc_acc,
            'gate_checks': {'kld_8k_le_0.08': kld_ok, 'p99_kld_le_1.0': p99_ok, 'arc_indic_ge_48.0': arc_ok},
            'admission_pass': bool(kld_ok and p99_ok and arc_ok),
        }
    (WORKDIR / 'l4_gate1_dkl' / 'gate1_admission_manifest.json').write_text(
        json.dumps(admission, indent=2), encoding='utf-8'
    )
    print('\\n=== ADMISSION MANIFEST (ECE + S1/S2 INFLATION + GATES) ===', flush=True)
    print(json.dumps(admission['models'], indent=2), flush=True)
"""
    # Check line immediately before server shutdown in Cell 6 to run Add-on B (pass^3 on S2_8.2gib while warm!)
    shutdown_anchor = "                finally:\n                    if proc.poll() is None:"
    pass3_block = """                    # Add-on B: Mini pass^3 reliability check on the auto-selected winner (20 math items x 3 seeds, temp=0.6)
                    try:
                        p3_items = [it for it in items if it.get('task') in ('gsm8k_indic', 'gsm8k_indic_roman')][:20]
                        p3_all_ok = p3_ok = p3_tot = 0
                        for idx_p3, it in enumerate(p3_items, 1):
                            hits = []
                            for p3_seed in (42, 43, 44):
                                try:
                                    p3_req = {
                                        'messages': [
                                            {'role': 'system', 'content': SYSTEM_PROMPT},
                                            {'role': 'user', 'content': it['prompt']},
                                        ],
                                        'temperature': 0.6,
                                        'seed': p3_seed,
                                        'max_tokens': 512,
                                        'stop': STOP_TOKENS,
                                        'chat_template_kwargs': {'enable_thinking': True},
                                    }
                                    p3_resp = post_json('/v1/chat/completions', p3_req)
                                    p3_raw = (p3_resp['choices'][0].get('message') or {}).get('content') or ''
                                    _, p3_ans = split_thinking(p3_raw)
                                    gold = extract_gold_gsm8k(it.get('target') or '')
                                    pred = extract_number(p3_ans) if p3_ans else extract_number(p3_raw)
                                    ok = (gold is not None and pred is not None and abs(pred - gold) < 1e-4)
                                except Exception:
                                    ok = False
                                hits.append(ok)
                                p3_tot += 1
                                p3_ok += int(ok)
                            if all(hits):
                                p3_all_ok += 1
                            if idx_p3 % 10 == 0 or idx_p3 == len(p3_items):
                                print(f'  [pass^3:{label}] {idx_p3}/{len(p3_items)} items done', flush=True)
                        p3_summary = {
                            'model': label,
                            'n': len(p3_items),
                            'seeds': [42, 43, 44],
                            'temperature': 0.6,
                            'pass_at_1_pct': round(100.0 * p3_ok / p3_tot, 2) if p3_tot else 0.0,
                            'pass_pow_3_pct': round(100.0 * p3_all_ok / len(p3_items), 2) if p3_items else 0.0,
                            'all_3_correct': p3_all_ok,
                        }
                        (WORKDIR / 'l4_gate1_dkl' / 'winner_pass3_reliability.json').write_text(json.dumps(p3_summary, indent=2), encoding='utf-8')
                        print(f"  [pass^3:{label}] {p3_summary}", flush=True)
                    except Exception as p3_exc:
                        lf.write(f'\\n[PASS3_WARN] {label}: {p3_exc}\\n')
                        lf.flush()
                        print(f'  [PASS3_WARN:{label}] {p3_exc}', flush=True)
                finally:
                    if proc.poll() is None:"""
    assert shutdown_anchor in src, "Expected shutdown anchor in SubToken_L4_Eval.ipynb"
    src = src.replace(shutdown_anchor, pass3_block, 1)

    anchor = "except Exception:\n    tb = traceback.format_exc()"
    assert anchor in src, "Expected except anchor in SubToken_L4_Eval.ipynb"
    src = src.replace(anchor, post_eval + anchor, 1)
    return src


C1 = """# Cell 1 - FREE CPU PRE-FLIGHT (Verify saved DKL imatrix, Indic+EN corpora & 3 surgical recipes)
from pathlib import Path
from google.colab import drive

drive.mount('/content/drive')

WORKDIR = Path('/content/drive/MyDrive/SubToken')
OUT_DIR = WORKDIR / 'l4_gate1_dkl'
REPLAY_DIR = OUT_DIR / 'replay_types'

LABELS = ['S1_9.0gib', 'S2_8.2gib', 'S2_est_8.2gib']
REQUIRED = [
    OUT_DIR / 'indic_imatrix_dkl.gguf',
    OUT_DIR / 'kl_cliff_report_gate1.json',
    WORKDIR / 'iter_01' / 'indic_imatrix_corpus.txt',
    WORKDIR / 'iter_01' / 'en_imatrix_corpus.txt',
    WORKDIR / 'param2_chat_template.jinja',
    WORKDIR / 'patch_llama_cpp_param2.py',
    WORKDIR / 'tier_F.jsonl',
    *[REPLAY_DIR / f'tensor_types_{lbl}.txt' for lbl in LABELS],
]
missing = [str(p) for p in REQUIRED if not p.exists()]
for p in REQUIRED:
    if p.exists():
        extra = f", {sum(1 for ln in p.read_text(encoding='utf-8').splitlines() if ln.strip())} items" if p.name.endswith('.jsonl') else ''
        print(f"OK: {p.name} ({p.stat().st_size:,} B{extra})")
    else:
        print(f"MISSING: {p}")
if missing:
    raise FileNotFoundError(f'Upload missing files before switching to L4: {missing}')
print('\\nAll 10 inputs verified! Switch Runtime -> L4 GPU ONCE, re-run Cell 1, then Ctrl+F10 on Cell 2.')
"""

C2 = """# Cell 2 - L4 CUDA BUILD + VERIFIED SINGLE-SOURCE bf16_param2.gguf (~18-22 min)
AUTO_UNASSIGN_ON_ERROR = True
import hashlib, json, shutil, subprocess, sys, traceback
from pathlib import Path
from google.colab import runtime, userdata
from huggingface_hub import login, snapshot_download

WORKDIR = Path('/content/drive/MyDrive/SubToken')
OUT_DIR = WORKDIR / 'l4_gate1_dkl'
LOG_PATH = OUT_DIR / 'replay_run.log'
LLAMA_DIR = Path('/content/llama.cpp')
BUILD_DIR = LLAMA_DIR / 'build'
HF_DIR = Path('/content/param2_bf16')
BF16_GGUF = Path('/content/bf16_param2.gguf')
TEMPLATE_PATH = WORKDIR / 'param2_chat_template.jinja'
PATCH_SCRIPT = WORKDIR / 'patch_llama_cpp_param2.py'
PINNED_SHA = 'b20d25c0039729d5377509de1e1cd3fb6fe7e910'

def log(msg):
    line = str(msg)
    print(line, flush=True)
    with LOG_PATH.open('a', encoding='utf-8') as f:
        f.write(line + '\\n')

def run(cmd, cwd=None):
    log(f'$ {cmd}')
    proc = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        sys.stdout.write(line)
        with LOG_PATH.open('a', encoding='utf-8') as f:
            f.write(line)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'Command failed (rc={rc}): {cmd}')

try:
    vram_out = subprocess.check_output(
        'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits',
        shell=True, text=True
    ).strip()
    name, vram_mib = [x.strip() for x in vram_out.split(',')[:2]]
    if float(vram_mib) < 20000:
        raise RuntimeError(f'Need >=20 GiB VRAM (L4), got {name} ({vram_mib} MiB)')
    log(f'GPU OK: {name} | {float(vram_mib)/1024:.1f} GiB VRAM')

    hf_token = userdata.get('HF_TOKEN')
    if hf_token:
        login(token=hf_token, add_to_git_credential=False)

    if not LLAMA_DIR.exists():
        run(f'git clone https://github.com/ggml-org/llama.cpp.git {LLAMA_DIR}')
    run(f'git fetch origin {PINNED_SHA} || true', cwd=LLAMA_DIR)
    run(f'git checkout {PINNED_SHA}', cwd=LLAMA_DIR)
    run(f'python3 {PATCH_SCRIPT} {LLAMA_DIR}')
    run(f'pip install -q -e {LLAMA_DIR}/gguf-py')
    run(f'cmake -S {LLAMA_DIR} -B {BUILD_DIR} -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native')
    run(f'cmake --build {BUILD_DIR} --config Release -j $(nproc) --target llama-quantize llama-perplexity llama-bench llama-server')
    for _bname in ('llama-quantize', 'llama-perplexity', 'llama-bench', 'llama-server'):
        _bp = BUILD_DIR / 'bin' / _bname
        assert _bp.exists(), f'Missing built binary: {_bp}'

    if not BF16_GGUF.exists():
        _free_gb = shutil.disk_usage('/content').free / (1024**3)
        log(f'Free /content disk before HF download: {_free_gb:.1f} GiB')
        if _free_gb < 68.0:
            raise RuntimeError(f'Need >=68 GiB free disk for HF + bf16.gguf peak, got {_free_gb:.1f} GiB')
        snapshot_download('bharatgenai/Param2-17B-A2.4B-Thinking', local_dir=str(HF_DIR), local_dir_use_symlinks=False)
        tmpl_txt = TEMPLATE_PATH.read_text(encoding='utf-8')
        (HF_DIR / 'chat_template.jinja').write_text(tmpl_txt, encoding='utf-8')
        tc_path = HF_DIR / 'tokenizer_config.json'
        if tc_path.exists():
            tc = json.loads(tc_path.read_text(encoding='utf-8'))
            tc['chat_template'] = tmpl_txt
            tc_path.write_text(json.dumps(tc, indent=2, ensure_ascii=False), encoding='utf-8')
        run(f'PYTHONPATH={LLAMA_DIR}/gguf-py:$PYTHONPATH python3 {LLAMA_DIR}/convert_hf_to_gguf.py {HF_DIR} --outfile {BF16_GGUF} --outtype bf16')
        shutil.rmtree(HF_DIR, ignore_errors=True)

    if str(LLAMA_DIR / 'gguf-py') not in sys.path:
        sys.path.insert(0, str(LLAMA_DIR / 'gguf-py'))
    import gguf
    reader = gguf.GGUFReader(str(BF16_GGUF))
    tnames = [t.name for t in reader.tensors]
    assert len(tnames) == 292, f'Expected 292 tensors, got {len(tnames)}'
    assert 'output.weight' in tnames, 'Missing output.weight'
    tpl_field = reader.get_field('tokenizer.chat_template')
    assert tpl_field is not None and 'enable_thinking is false' in str(tpl_field.contents()), 'Fixed chat template missing!'
    log(f'bf16 verified: 292 tensors | {BF16_GGUF.stat().st_size/(1024**3):.2f} GiB | disk_free={shutil.disk_usage("/content").free/(1024**3):.1f} GiB')
except Exception:
    log(traceback.format_exc())
    if AUTO_UNASSIGN_ON_ERROR:
        runtime.unassign()
    raise
"""

C3 = """# Cell 3 - DUAL TRUE-BF16 REFERENCE LOGITS (Indic + Held-Out EN, ~3 min) + SAVED DKL IMATRIX
import shutil, subprocess, sys, traceback
from pathlib import Path
from google.colab import runtime

WORKDIR = Path('/content/drive/MyDrive/SubToken')
OUT_DIR = WORKDIR / 'l4_gate1_dkl'
LOG_PATH = OUT_DIR / 'replay_run.log'
BIN = Path('/content/llama.cpp/build/bin')
BF16_GGUF = Path('/content/bf16_param2.gguf')
INDIC_CORPUS = WORKDIR / 'iter_01' / 'indic_imatrix_corpus.txt'
EN_CORPUS = WORKDIR / 'iter_01' / 'en_imatrix_corpus.txt'
IMATRIX_LOCAL = Path('/content/indic_imatrix_dkl.gguf')
REF_INDIC = Path('/content/bf16_ref_indic.logits')
REF_EN = Path('/content/bf16_ref_en.logits')

def run(cmd):
    print(f'$ {cmd}', flush=True)
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        sys.stdout.write(line)
        with LOG_PATH.open('a', encoding='utf-8') as f:
            f.write(line)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'Command failed (rc={rc}): {cmd}')

try:
    _free_gb = shutil.disk_usage('/content').free / (1024**3)
    print(f'Free /content disk before saving logits: {_free_gb:.1f} GiB', flush=True)
    if _free_gb < 14.0:
        raise RuntimeError(f'Need >=14 GiB free disk for 16K Indic + 8K EN logits, got {_free_gb:.1f} GiB')
    if not IMATRIX_LOCAL.exists():
        shutil.copy2(OUT_DIR / 'indic_imatrix_dkl.gguf', IMATRIX_LOCAL)
    if not REF_INDIC.exists():
        # --chunks 32 (16K tok): Cell 5 runs --chunks 32 to match header AND parses chunk 8 (4K) / 16 (8K, Phase 1 match) / 32 (16K)!
        run(f'{BIN}/llama-perplexity -m {BF16_GGUF} -f {INDIC_CORPUS} -c 512 --chunks 32 -ngl 99 -ncmoe 12 --save-all-logits {REF_INDIC}')
    if not REF_EN.exists():
        run(f'{BIN}/llama-perplexity -m {BF16_GGUF} -f {EN_CORPUS} -c 512 --chunks 16 -ngl 99 -ncmoe 12 --save-all-logits {REF_EN}')
    assert REF_INDIC.stat().st_size > 1024**3, f'REF_INDIC unexpectedly small: {REF_INDIC.stat().st_size}'
    assert REF_EN.stat().st_size > 512 * 1024**2, f'REF_EN unexpectedly small: {REF_EN.stat().st_size}'
    print(f'DONE Cell 3: indic_logits={REF_INDIC.stat().st_size/(1024**2):.1f} MiB | en_logits={REF_EN.stat().st_size/(1024**2):.1f} MiB')
except Exception:
    with LOG_PATH.open('a', encoding='utf-8') as f:
        f.write(traceback.format_exc() + '\\n')
    runtime.unassign()
    raise
"""

C4 = """# Cell 4 - 3 SURGICAL EXACT REPLAYS WITH $(nproc) THREADS (~20-28 min)
import os, shutil, subprocess, sys, traceback
from pathlib import Path
from google.colab import runtime

WORKDIR = Path('/content/drive/MyDrive/SubToken')
OUT_DIR = WORKDIR / 'l4_gate1_dkl'
REPLAY_DIR = OUT_DIR / 'replay_types'
LOG_PATH = OUT_DIR / 'replay_run.log'
BIN = Path('/content/llama.cpp/build/bin')
BF16_GGUF = Path('/content/bf16_param2.gguf')
IMATRIX_LOCAL = Path('/content/indic_imatrix_dkl.gguf')
QDIR = Path('/content/quants_gate1')
QDIR.mkdir(parents=True, exist_ok=True)

LABELS = ['S1_9.0gib', 'S2_8.2gib', 'S2_est_8.2gib']
NTHREADS = os.cpu_count() or 8

try:
    _free_gb = shutil.disk_usage('/content').free / (1024**3)
    print(f'Free /content disk before 3 replays (~25.4 GiB needed): {_free_gb:.1f} GiB', flush=True)
    if _free_gb < 28.5:
        raise RuntimeError(f'Need >=28.5 GiB free disk for 3 replay quants, got {_free_gb:.1f} GiB')
    for lbl in LABELS:
        out_gguf = QDIR / f'SubToken-Param2-{lbl}.gguf'
        if out_gguf.exists() and out_gguf.stat().st_size > 5 * 1024**3:
            print(f'SKIP existing {out_gguf.name} ({out_gguf.stat().st_size/(1024**3):.3f} GiB)')
            continue
        tfile = REPLAY_DIR / f'tensor_types_{lbl}.txt'
        cmd = f'{BIN}/llama-quantize --imatrix {IMATRIX_LOCAL} --tensor-type-file {tfile} {BF16_GGUF} {out_gguf} Q4_K_M {NTHREADS}'
        assert '--allow-requantize' not in cmd
        print(f'$ {cmd}', flush=True)
        proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            sys.stdout.write(line)
            with LOG_PATH.open('a', encoding='utf-8') as f:
                f.write(line)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f'Quant failed for {lbl} (rc={rc})')
        _gib = out_gguf.stat().st_size / (1024**3)
        if _gib < 5.0:
            raise RuntimeError(f'Output quant unexpectedly small for {lbl}: {_gib:.3f} GiB')
        print(f'OK {out_gguf.name}: {_gib:.3f} GiB', flush=True)
    if all((QDIR / f'SubToken-Param2-{lbl}.gguf').exists() and (QDIR / f'SubToken-Param2-{lbl}.gguf').stat().st_size > 5 * 1024**3 for lbl in LABELS):
        BF16_GGUF.unlink(missing_ok=True)
        print('Removed /content/bf16_param2.gguf after all 3 replays verified.')
except Exception:
    with LOG_PATH.open('a', encoding='utf-8') as f:
        f.write(traceback.format_exc() + '\\n')
    runtime.unassign()
    raise
"""

C5 = """# Cell 5 - DUAL KLD (Indic + Held-Out EN) + p99/p99.9 TAIL KLD + 4k/8k/16k KV + SHA-256 + DRIVE SAVE
# NOTE: AUTO_UNASSIGN stays in Cell 6 (error paths here still auto-unassign!)
import hashlib, json, re, shutil, statistics, subprocess, threading, time, traceback
from pathlib import Path
from google.colab import runtime

WORKDIR = Path('/content/drive/MyDrive/SubToken')
OUT_DIR = WORKDIR / 'l4_gate1_dkl'
BIN = Path('/content/llama.cpp/build/bin')
INDIC_CORPUS = WORKDIR / 'iter_01' / 'indic_imatrix_corpus.txt'
EN_CORPUS = WORKDIR / 'iter_01' / 'en_imatrix_corpus.txt'
REF_INDIC = Path('/content/bf16_ref_indic.logits')
REF_EN = Path('/content/bf16_ref_en.logits')
QDIR = Path('/content/quants_gate1')
DRIVE_QUANTS = OUT_DIR / 'quants'
DRIVE_QUANTS.mkdir(parents=True, exist_ok=True)

def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def parse_kld(txt):
    def g(pat):
        m = re.search(pat, txt, re.IGNORECASE)
        return float(m.group(1)) if m else None
    return {
        'mean_kld': g(r'Mean\\s+KLD:\\s*([-+]?[0-9.]+)'),
        'max_kld': g(r'Maximum\\s+KLD:\\s*([-+]?[0-9.]+)'),
        'p999_kld': g(r'99\\.9%\\s+KLD:\\s*([-+]?[0-9.]+)'),
        'p99_kld': g(r'99\\.0%\\s+KLD:\\s*([-+]?[0-9.]+)'),
        'median_kld': g(r'Median\\s+KLD:\\s*([-+]?[0-9.]+)'),
        'ppl_q': g(r'Mean\\s+PPL\\(Q\\)\\s*:\\s*([0-9.]+)'),
        'ppl_base': g(r'Mean\\s+PPL\\(base\\)\\s*:\\s*([0-9.]+)'),
        'same_top_p': g(r'Same\\s+top\\s+p:\\s*([0-9.]+)'),
    }

def parse_kld_chunks(txt):
    # Extract cumulative per-chunk (Mean KLD, Same top p %) from one --chunks 32 pass (zero mismatch!)
    pat = re.compile(
        r'^\\s*(\\d+)\\s+[0-9.]+\\s*±\\s*[0-9.]+\\s+[-+]?[0-9.]+\\s*±\\s*[0-9.]+\\s+([-+]?[0-9.]+)\\s*±\\s*[0-9.]+\\s+[0-9.]+\\s*±\\s*[0-9.]+\\s*%\\s+([0-9.]+)\\s*±',
        re.MULTILINE,
    )
    out = {}
    for m in pat.finditer(txt):
        out[int(m.group(1))] = {'mean_kld': float(m.group(2)), 'same_top_p': float(m.group(3))}
    return out

def fmt(v, nd=5):
    return f'{v:.{nd}f}' if isinstance(v, (int, float)) else 'None'

def gate(kld):
    if kld is None:
        return 'UNKNOWN'
    if kld < 0.03:
        return 'OK'
    if kld <= 0.08:
        return 'WATCH'
    return 'KL_CLIFF'

def bench_depth(gguf_path, depth):
    powers = []
    stop_ev = threading.Event()
    def poll():
        while not stop_ev.is_set():
            try:
                out = subprocess.check_output(
                    'nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits',
                    shell=True, text=True, timeout=3
                ).strip()
                powers.append(float(out.splitlines()[0]))
            except Exception:
                pass
            time.sleep(0.5)
    t = threading.Thread(target=poll, daemon=True)
    t.start()
    try:
        cmd = f'{BIN}/llama-bench -m {gguf_path} -ngl 99 -p 512 -n 128 -d {depth} -ctk q4_0 -ctv q4_0 -fa 1 -r 2 -o json'
        raw = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, text=True)
        data = json.loads(raw[raw.find('['):])
        pp = next((x['avg_ts'] for x in data if x.get('n_prompt') == 512 and x.get('n_gen') == 0), None)
        tg = next((x['avg_ts'] for x in data if x.get('n_gen') == 128), None)
        avg_w = round(statistics.mean(powers), 2) if powers else None
        return {'depth': depth, 'pp512_tps': round(pp, 2) if pp else None, 'tg128_tps': round(tg, 2) if tg else None, 'avg_power_w': avg_w}
    finally:
        stop_ev.set()
        t.join(timeout=2)

try:
    prev_path = OUT_DIR / 'kl_cliff_report_gate1.json'
    prev = {r['model']: r for r in json.loads(prev_path.read_text(encoding='utf-8'))} if prev_path.exists() else {}

    rows = []
    sat_by_model = {}
    for gguf in sorted(QDIR.glob('SubToken-Param2-*.gguf')):
        lbl = gguf.stem.replace('SubToken-Param2-', '')
        # 1. Calibration-domain (Indic) KLD at --chunks 32 (MATCHES REF_INDIC header!) + cumulative 4K/8K/16K curve
        cmd_in = f'{BIN}/llama-perplexity -m {gguf} -f {INDIC_CORPUS} -c 512 --chunks 32 -ngl 99 -ncmoe 0 --kl-divergence --kl-divergence-base {REF_INDIC}'
        out_in = subprocess.check_output(cmd_in, shell=True, stderr=subprocess.STDOUT, text=True)
        (OUT_DIR / f'kld_raw_indic_{lbl}.txt').write_text(out_in, encoding='utf-8')
        m = parse_kld(out_in)
        if m['mean_kld'] is None:
            raise RuntimeError(f'parse_kld returned None for Indic {lbl}!')
        chunks = parse_kld_chunks(out_in)
        k4 = chunks.get(8, {}).get('mean_kld')
        k8 = chunks.get(16, {}).get('mean_kld')
        k16 = chunks.get(32, {}).get('mean_kld') or m['mean_kld']
        sat_by_model[lbl] = [
            {'chunks': ch, 'tokens': tlbl, 'mean_kld': chunks.get(ch, {}).get('mean_kld'), 'same_top_p': chunks.get(ch, {}).get('same_top_p')}
            for ch, tlbl in ((8, '4K'), (16, '8K'), (32, '16K'))
        ]

        # 2. Held-out English KLD (--chunks 16 matches REF_EN header!)
        cmd_en = f'{BIN}/llama-perplexity -m {gguf} -f {EN_CORPUS} -c 512 --chunks 16 -ngl 99 -ncmoe 0 --kl-divergence --kl-divergence-base {REF_EN}'
        out_en = subprocess.check_output(cmd_en, shell=True, stderr=subprocess.STDOUT, text=True)
        (OUT_DIR / f'kld_raw_en_{lbl}.txt').write_text(out_en, encoding='utf-8')
        m_en = parse_kld(out_en)

        p = prev.get(lbl, {})
        gate_kld = k8 if k8 is not None else m['mean_kld']
        m.update({
            'model': lbl,
            'gib': round(gguf.stat().st_size / (1024**3), 3),
            'sha256': sha256_file(gguf),
            'kld_4k': k4,
            'kld_8k_phase1': k8,
            'kld_16k': k16,
            'heldout_en_mean_kld': m_en['mean_kld'],
            'heldout_en_p99_kld': m_en['p99_kld'],
            'heldout_en_same_top_p': m_en['same_top_p'],
            'gate': gate(gate_kld),
            'pp512_tps': p.get('pp512_tps'),
            'tg128_tps': p.get('tg128_tps'),
            'avg_power_w': p.get('avg_power_w'),
        })
        rows.append(m)
        print(
            f"  => {lbl}: {m['gib']:.3f} GiB | Indic 8K={fmt(k8)} / 16K={fmt(m['mean_kld'])} (p99={fmt(m['p99_kld'], 3)}) "
            f"| EN 8K={fmt(m['heldout_en_mean_kld'])} | top-p={fmt(m['same_top_p'], 2)}% | {m['gate']}",
            flush=True,
        )

    # Diagnostic check: did measured sensitivity beat estimated?
    _rm = {r['model']: r for r in rows}
    if 'S2_8.2gib' in _rm and 'S2_est_8.2gib' in _rm:
        _a = _rm['S2_8.2gib'].get('kld_8k_phase1') or _rm['S2_8.2gib'].get('mean_kld')
        _b = _rm['S2_est_8.2gib'].get('kld_8k_phase1') or _rm['S2_est_8.2gib'].get('mean_kld')
        if _a is not None and _b is not None and _b < _a:
            print(f'WARNING: Causal control S2_est_8.2gib ({_b:.5f}) beat S2_8.2gib ({_a:.5f})!', flush=True)
        elif _a is not None and _b is not None:
            print(f'CAUSAL PROOF PASS: S2_8.2gib ({_a:.5f}) vs S2_est_8.2gib ({_b:.5f}) | delta={_b - _a:+.5f} KLD', flush=True)

    md = [
        '# Gate 1 FINAL Dual-Domain KL-Divergence (Indic 4K/8K/16K + Held-Out EN 8K) + Tail KLD + L4 Watts',
        '',
        '| Model | Size (GiB) | 8K KLD (P1-match) | 16K KLD | p99 KLD | p99.9 KLD | Held-Out EN 8K | Same top-p % | pp512 | tg128 | Avg W | Gate |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for r in rows:
        md.append(
            f"| `{r['model']}` | {r['gib']:.3f} | {fmt(r.get('kld_8k_phase1'))} | {fmt(r['mean_kld'])} | {fmt(r['p99_kld'], 3)} | {fmt(r['p999_kld'], 3)} "
            f"| {fmt(r['heldout_en_mean_kld'])} | {fmt(r['same_top_p'], 2)} "
            f"| {r['pp512_tps']} | {r['tg128_tps']} | {r['avg_power_w']} | `{r['gate']}` |"
        )
    (OUT_DIR / 'kl_cliff_report_gate1_final.md').write_text('\\n'.join(md) + '\\n', encoding='utf-8')
    (OUT_DIR / 'kl_cliff_report_gate1_final.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    (OUT_DIR / 'kld_saturation_curve.json').write_text(json.dumps(sat_by_model, indent=2), encoding='utf-8')
    print('\\n' + '\\n'.join(md), flush=True)
    print('\\nKLD saturation curves (4K/8K/16K from chunk-matched --chunks 32 runs):', sat_by_model, flush=True)

    # Bonus ~45s long-context q4_0 KV curve on S2_8.2gib (4k / 8k / 16k), isolated so errors never block Cell 6!
    s2_gguf = QDIR / 'SubToken-Param2-S2_8.2gib.gguf'
    if s2_gguf.exists():
        lc_rows = []
        for d in (4096, 8192, 16384):
            try:
                lc_rows.append(bench_depth(s2_gguf, d))
            except Exception as lc_exc:
                lc_rows.append({'depth': d, 'error': str(lc_exc)})
                print(f'  [WARN] bench_depth d={d} failed: {lc_exc}', flush=True)
        (OUT_DIR / 'long_context_kv_bench.json').write_text(json.dumps(lc_rows, indent=2), encoding='utf-8')
        print('\\nLong-context q4_0 KV curve (S2_8.2gib):', lc_rows, flush=True)

    # Copy BOTH measured winners (S1_9.0gib & S2_8.2gib) to Drive; S2_est stays metrics-only causal control
    for lbl in ('S1_9.0gib', 'S2_8.2gib'):
        src = QDIR / f'SubToken-Param2-{lbl}.gguf'
        try:
            free_gb = shutil.disk_usage('/content/drive/MyDrive').free / (1024**3)
            gib = src.stat().st_size / (1024**3)
            if src.exists() and free_gb > gib + 5.0:
                shutil.copy2(src, DRIVE_QUANTS / src.name)
                print(f'Copied winner {src.name} to Drive ({free_gb:.1f} GiB free).', flush=True)
            else:
                print(f'SKIP copy {src.name}: free={free_gb:.1f} GiB', flush=True)
        except Exception as cp_exc:
            print(f'  [WARN] Drive copy failed for {src.name} (continuing to Cell 6!): {cp_exc}', flush=True)

    REF_INDIC.unlink(missing_ok=True)
    REF_EN.unlink(missing_ok=True)
    print('Cell 5 complete — proceeding immediately to Cell 6 (Auto-pick winner -> FULL tier_F 9,788 items).', flush=True)
except Exception:
    with (OUT_DIR / 'replay_run.log').open('a', encoding='utf-8') as f:
        f.write(traceback.format_exc() + '\\n')
    runtime.unassign()
    raise
"""


def main() -> None:
    generate_replay_files()
    c6 = build_cell6_from_verified_eval()
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": [
            md_cell(
                "# SubToken — Paper-Grade Gate 1 Replay + Auto-Winner FULL `tier_F` (9,788 items) (`~95–115 min`, `~4.3–5.2` Units)\n\n"
                "Replays `S1_9.0gib`, `S2_8.2gib`, and `S2_est_8.2gib` (causal early-vs-late proof) w/ `$(nproc)` threads, "
                "measures **Indic 4K/8K/16K KLD** (chunk-matched single `--chunks 32` pass) + **Held-Out EN 8K KLD**, "
                "**`p99`/`p99.9` tail KLD**, **`4k/8k/16k` `q4_0` KV curve** (error-isolated), "
                "auto-picks the winning quant (`S2_8.2gib` if 8K KLD <= 0.08 & within +0.025 of `S1`, else `S1_9.0gib`), "
                "runs **FULL `9,788`-item `tier_F`**, **10-bin ECE**, **S1/S2 `gsm8k_indic` think-token inflation**, "
                "**`pass^3` (`20×3`, `temp=0.6`)**, SHA-256 **Admission Manifest**, Drive save, and **`AUTO_UNASSIGN = True`**.\n"
            ),
            code_cell(C1),
            code_cell(C2),
            code_cell(C3),
            code_cell(C4),
            code_cell(C5),
            code_cell(c6),
        ],
    }
    OUT_NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote PAPER-GRADE {OUT_NB} ({len(nb['cells'])} cells, AST-verified)")


if __name__ == "__main__":
    main()
