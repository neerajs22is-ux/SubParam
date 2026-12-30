#!/usr/bin/env python3
"""Generate SUPERCHARGED colab/SubToken_L4_Gate1_DKL.ipynb (nbformat=4, AST-verified).

Includes:
  - Single-source bf16_param2.gguf lineage (SHA-256 locked, zero --allow-requantize)
  - Degrade-one llama-imatrix --dkl-probe --probe-chunks 2 on Indic+romanized corpus
  - 5-point Pareto Frontier + 1 causal ablation:
      S1_9.0gib (measured), S2_8.2gib (measured), S2_est_8.2gib (estimated ablation),
      S3_7.5gib (measured), S4_6.8gib (measured)
  - Layer-by-layer chosen ggml_type heatmap vs cold-expert counts
  - KLD cliff report + L4 llama-bench (q4_0 KV, pp512/tg128) + real nvidia-smi Watts
  - Copy OK/WATCH GGUFs to Drive (>= 5 GiB buffer) + AUTO_UNASSIGN = True
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "colab" / "SubToken_L4_Gate1_DKL.ipynb"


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


C1 = """# Cell 1 - FREE CPU PRE-FLIGHT (Mount Drive & Verify Inputs)
import hashlib
from pathlib import Path
from google.colab import drive

drive.mount('/content/drive')

WORKDIR = Path('/content/drive/MyDrive/SubToken')
OUT_DIR = WORKDIR / 'l4_gate1_dkl'
OUT_DIR.mkdir(parents=True, exist_ok=True)

REQUIRED = [
    WORKDIR / 'iter_01' / 'indic_imatrix_corpus.txt',
    WORKDIR / 'iter_01' / 'tensor_types_anchors_only.txt',
    WORKDIR / 'param2_chat_template.jinja',
    WORKDIR / 'patch_llama_cpp_param2.py',
    WORKDIR / 'tier_P.jsonl',
]
missing = [str(p) for p in REQUIRED if not p.exists()]
for p in REQUIRED:
    if p.exists():
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        print(f'OK: {p.name} ({p.stat().st_size:,} B, sha256={h}...)')
    else:
        print(f'MISSING: {p}')
if missing:
    raise FileNotFoundError(f'Upload missing files before switching to L4: {missing}')
print('\\nAll 5 inputs verified. Switch Runtime -> L4 GPU ONCE, re-run Cell 1, then run Cells 2-5.')
"""

C2 = """# Cell 2 - L4 PRE-FLIGHT, CUDA BUILD (incl. llama-bench), PATCH & SINGLE-SOURCE bf16_param2.gguf
AUTO_UNASSIGN_ON_ERROR = True
import hashlib, json, shutil, subprocess, sys, traceback
from pathlib import Path
from google.colab import runtime, userdata
from huggingface_hub import login, snapshot_download

WORKDIR = Path('/content/drive/MyDrive/SubToken')
OUT_DIR = WORKDIR / 'l4_gate1_dkl'
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT_DIR / 'run.log'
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
    run(f'cmake --build {BUILD_DIR} --config Release -j $(nproc) --target llama-imatrix llama-quantize llama-perplexity llama-bench llama-server')

    if not BF16_GGUF.exists():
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
        log('Removed /content/param2_bf16 to free disk.')

    h = hashlib.sha256()
    with BF16_GGUF.open('rb') as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b''):
            h.update(chunk)
    digest = h.hexdigest()
    lineage = {'file': str(BF16_GGUF), 'bytes': BF16_GGUF.stat().st_size, 'sha256': digest, 'llama_cpp_sha': PINNED_SHA}
    (OUT_DIR / 'bf16_lineage.json').write_text(json.dumps(lineage, indent=2), encoding='utf-8')
    free_gb = shutil.disk_usage('/content').free / (1024**3)
    log(f'bf16 locked: {BF16_GGUF.stat().st_size/(1024**3):.2f} GiB | sha256={digest[:16]}... | disk_free={free_gb:.1f} GiB')
except Exception:
    log(traceback.format_exc())
    if AUTO_UNASSIGN_ON_ERROR:
        runtime.unassign()
    raise
"""

C3 = """# Cell 3 - DEGRADE-ONE --dkl-probe IMATRIX + bf16_ref.logits
import shutil, subprocess, sys, traceback
from pathlib import Path
from google.colab import runtime

WORKDIR = Path('/content/drive/MyDrive/SubToken')
OUT_DIR = WORKDIR / 'l4_gate1_dkl'
LOG_PATH = OUT_DIR / 'run.log'
BIN = Path('/content/llama.cpp/build/bin')
BF16_GGUF = Path('/content/bf16_param2.gguf')
CORPUS = WORKDIR / 'iter_01' / 'indic_imatrix_corpus.txt'
IMATRIX_DKL = Path('/content/indic_imatrix_dkl.gguf')
REF_LOGITS = Path('/content/bf16_ref.logits')

def run(cmd):
    print(f'$ {cmd}', flush=True)
    with LOG_PATH.open('a', encoding='utf-8') as f:
        f.write(f'$ {cmd}\\n')
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        sys.stdout.write(line)
        with LOG_PATH.open('a', encoding='utf-8') as f:
            f.write(line)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'Command failed (rc={rc}): {cmd}')

try:
    if not IMATRIX_DKL.exists():
        run(f'{BIN}/llama-imatrix -m {BF16_GGUF} -f {CORPUS} -o {IMATRIX_DKL} --output-format gguf -c 512 --chunks 128 -ngl 99 -ncmoe 12 --dkl-probe --probe-chunks 2')
        shutil.copy2(IMATRIX_DKL, OUT_DIR / IMATRIX_DKL.name)
    if not REF_LOGITS.exists():
        run(f'{BIN}/llama-perplexity -m {BF16_GGUF} -f {CORPUS} -c 512 --chunks 16 -ngl 99 -ncmoe 12 --save-all-logits {REF_LOGITS}')
    print(f'DONE Cell 3: imatrix={IMATRIX_DKL.stat().st_size/1e6:.1f} MB | logits={REF_LOGITS.stat().st_size/(1024**2):.1f} MiB')
except Exception:
    with LOG_PATH.open('a', encoding='utf-8') as f:
        f.write(traceback.format_exc() + '\\n')
    runtime.unassign()
    raise
"""

C4 = """# Cell 4 - SUPERCHARGED 5-QUANT FRONTIER + CAUSAL ABLATION + SENSITIVITY HEATMAP
import json, re, shutil, subprocess, sys, traceback
from pathlib import Path
from google.colab import runtime

WORKDIR = Path('/content/drive/MyDrive/SubToken')
OUT_DIR = WORKDIR / 'l4_gate1_dkl'
LOG_PATH = OUT_DIR / 'run.log'
BIN = Path('/content/llama.cpp/build/bin')
BF16_GGUF = Path('/content/bf16_param2.gguf')
IMATRIX_DKL = Path('/content/indic_imatrix_dkl.gguf')
ANCHORS = WORKDIR / 'iter_01' / 'tensor_types_anchors_only.txt'
QDIR = Path('/content/quants_gate1')
QDIR.mkdir(parents=True, exist_ok=True)

# Cold-expert counts from results/a100_baseline/router_report.md (layers 1..20)
COLD_COUNTS = {
    1: 0, 2: 11, 3: 4, 4: 3, 5: 3, 6: 3, 7: 9, 8: 7, 9: 13, 10: 16,
    11: 19, 12: 13, 13: 14, 14: 9, 15: 4, 16: 11, 17: 9, 18: 17, 19: 9, 20: 21,
}

# (label, target_size, scoring_mode)
TARGETS = [
    ('S1_9.0gib', '9.0gib', 'measured'),
    ('S2_8.2gib', '8.2gib', 'measured'),
    ('S2_est_8.2gib', '8.2gib', 'estimated'),  # Causal ablation: measured vs heuristic
    ('S3_7.5gib', '7.5gib', 'measured'),
    ('S4_6.8gib', '6.8gib', 'measured'),
]

def run_capture(cmd):
    print(f'$ {cmd}', flush=True)
    lines = []
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        sys.stdout.write(line)
        lines.append(line)
        with LOG_PATH.open('a', encoding='utf-8') as f:
            f.write(line)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'Command failed (rc={rc}): {cmd}')
    return ''.join(lines)

try:
    free_gb = shutil.disk_usage('/content').free / (1024**3)
    if free_gb < 45.0:
        raise RuntimeError(f'Need >=45 GiB free disk for 5 quants, got {free_gb:.1f} GiB')

    manifest = {}
    for label, tsize, scoring in TARGETS:
        out_gguf = QDIR / f'SubToken-Param2-{label}.gguf'
        if out_gguf.exists():
            print(f'SKIP existing {out_gguf.name}')
            continue
        cmd = (
            f'{BIN}/llama-quantize --imatrix {IMATRIX_DKL} '
            f'--tensor-type-file {ANCHORS} '
            f'--target-size {tsize} --target-scoring {scoring} '
            f'{BF16_GGUF} {out_gguf} Q4_K_M'
        )
        out = run_capture(cmd)
        (OUT_DIR / f'quant_log_{label}.txt').write_text(out, encoding='utf-8')
        exp_types = dict(re.findall(r'(blk\\.\\d+\\.ffn_(?:gate|up|down)_exps\\.weight).*?converting to\\s+(\\S+)', out))
        manifest[label] = {
            'target_size': tsize,
            'scoring': scoring,
            'actual_gib': round(out_gguf.stat().st_size / (1024**3), 3),
            'bytes': out_gguf.stat().st_size,
            'expert_types': exp_types,
        }
    (OUT_DIR / 'quant_manifest_gate1.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    # Layer-by-layer sensitivity vs cold-expert count table (S2_8.2gib vs S2_est_8.2gib)
    md = [
        '# Sensitivity vs. Cold-Expert Count (blk.1..20, 8.2 GiB)',
        '',
        '| Layer | Cold (<0.5% Indic) | S2 `measured` (gate/up/down) | S2 `estimated` (gate/up/down) |',
        '|---:|---:|---|---|',
    ]
    m_exp = manifest.get('S2_8.2gib', {}).get('expert_types', {})
    e_exp = manifest.get('S2_est_8.2gib', {}).get('expert_types', {})
    for lyr in range(1, 21):
        mt = '/'.join(m_exp.get(f'blk.{lyr}.ffn_{k}_exps.weight', '-') for k in ('gate', 'up', 'down'))
        et = '/'.join(e_exp.get(f'blk.{lyr}.ffn_{k}_exps.weight', '-') for k in ('gate', 'up', 'down'))
        md.append(f'| `blk.{lyr}` | {COLD_COUNTS[lyr]}/64 | `{mt}` | `{et}` |')
    (OUT_DIR / 'sensitivity_vs_router.md').write_text('\\n'.join(md) + '\\n', encoding='utf-8')
    print('\\n' + '\\n'.join(md))

    if all((QDIR / f'SubToken-Param2-{lbl}.gguf').exists() for lbl, _, _ in TARGETS):
        BF16_GGUF.unlink(missing_ok=True)
        print('Removed /content/bf16_param2.gguf after verifying all 5 sensitivity quants.')
except Exception:
    with LOG_PATH.open('a', encoding='utf-8') as f:
        f.write(traceback.format_exc() + '\\n')
    runtime.unassign()
    raise
"""

C5 = """# Cell 5 - KLD CLIFF REPORT + L4 LLAMA-BENCH (q4_0 KV + WATTS) + SAVE PASSING GGUFs + AUTO_UNASSIGN
AUTO_UNASSIGN = True
import json, re, shutil, statistics, subprocess, threading, time, traceback
from pathlib import Path
from google.colab import runtime

WORKDIR = Path('/content/drive/MyDrive/SubToken')
OUT_DIR = WORKDIR / 'l4_gate1_dkl'
BIN = Path('/content/llama.cpp/build/bin')
CORPUS = WORKDIR / 'iter_01' / 'indic_imatrix_corpus.txt'
REF_LOGITS = Path('/content/bf16_ref.logits')
QDIR = Path('/content/quants_gate1')
DRIVE_QUANTS = OUT_DIR / 'quants'
DRIVE_QUANTS.mkdir(parents=True, exist_ok=True)

def parse_kld(txt):
    def g(pat):
        m = re.search(pat, txt, re.IGNORECASE)
        return float(m.group(1)) if m else None
    return {
        'mean_kld': g(r'Mean\\s+KLD:\\s*([-+]?[0-9.]+)'),
        'max_kld': g(r'Maximum\\s+KLD:\\s*([-+]?[0-9.]+)'),
        'ppl_q': g(r'Mean\\s+PPL\\(Q\\)\\s*:\\s*([0-9.]+)'),
        'ppl_base': g(r'Mean\\s+PPL\\(base\\)\\s*:\\s*([0-9.]+)'),
        'same_top_p': g(r'Same\\s+top\\s+p:\\s*([0-9.]+)'),
    }

def bench_with_watts(gguf_path):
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
        cmd = f'{BIN}/llama-bench -m {gguf_path} -ngl 99 -p 512 -n 128 -d 4096 -ctk q4_0 -ctv q4_0 -fa 1 -r 2 -o json'
        raw = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, text=True)
        data = json.loads(raw[raw.find('['):])
        pp = next((x['avg_ts'] for x in data if x.get('n_prompt') == 512 and x.get('n_gen') == 0), None)
        tg = next((x['avg_ts'] for x in data if x.get('n_gen') == 128), None)
        avg_w = round(statistics.mean(powers), 2) if powers else None
        return round(pp, 2) if pp else None, round(tg, 2) if tg else None, avg_w
    except Exception:
        return None, None, None
    finally:
        stop_ev.set()
        t.join(timeout=2)

def gate(kld):
    if kld is None:
        return 'UNKNOWN'
    if kld < 0.03:
        return 'OK'
    if kld <= 0.08:
        return 'WATCH'
    return 'KL_CLIFF'

try:
    rows = []
    for gguf in sorted(QDIR.glob('SubToken-Param2-*.gguf')):
        label = gguf.stem.replace('SubToken-Param2-', '')
        cmd = f'{BIN}/llama-perplexity -m {gguf} -f {CORPUS} -c 512 --chunks 16 -ngl 99 -ncmoe 0 --kl-divergence --kl-divergence-base {REF_LOGITS}'
        print(f'$ {cmd}', flush=True)
        out = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, text=True)
        (OUT_DIR / f'kld_raw_{label}.txt').write_text(out, encoding='utf-8')
        m = parse_kld(out)
        if m['mean_kld'] is None:
            print(f'WARN: parse_kld returned None for {label}; check kld_raw_{label}.txt')
        pp, tg, avg_w = bench_with_watts(gguf)
        m.update({
            'model': label,
            'gib': round(gguf.stat().st_size / (1024**3), 3),
            'gate': gate(m['mean_kld']),
            'pp512_tps': pp,
            'tg128_tps': tg,
            'avg_power_w': avg_w,
        })
        rows.append(m)
        drive_free_gb = shutil.disk_usage('/content/drive/MyDrive').free / (1024**3)
        if m['gate'] in ('OK', 'WATCH') and drive_free_gb > m['gib'] + 5.0:
            shutil.copy2(gguf, DRIVE_QUANTS / gguf.name)
            print(f'Copied {gguf.name} to Drive ({drive_free_gb:.1f} GiB free)')

    md = [
        '# Gate 1 SUPERCHARGED KL-Divergence + L4 Telemetry Report',
        '',
        '| Model | Size (GiB) | Mean KLD | Max KLD | PPL(Q) | PPL(base) | Same top-p % | pp512 | tg128 | Avg W | Gate |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for r in rows:
        lbl = r['model']
        md.append(
            f"| `{lbl}` | {r['gib']:.3f} | {r['mean_kld']} | {r['max_kld']} "
            f"| {r['ppl_q']} | {r['ppl_base']} | {r['same_top_p']} "
            f"| {r['pp512_tps']} | {r['tg128_tps']} | {r['avg_power_w']} | `{r['gate']}` |"
        )
    (OUT_DIR / 'kl_cliff_report_gate1.md').write_text('\\n'.join(md) + '\\n', encoding='utf-8')
    (OUT_DIR / 'kl_cliff_report_gate1.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print('\\n' + '\\n'.join(md))
    REF_LOGITS.unlink(missing_ok=True)
finally:
    if AUTO_UNASSIGN:
        print('Auto-unassigning L4 runtime to protect Colab compute units...')
        runtime.unassign()
"""

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "cells": [
        md_cell(
            "# SubToken — Phase 3 (Gate 1 SUPERCHARGED): `--dkl-probe` Frontier + Causal Ablation + Telemetry\n\n"
            "Single-source `bf16_param2.gguf` lineage, 107 `Q6_K` anchors, 5-point frontier "
            "(`S1_9.0gib`, `S2_8.2gib`, `S2_est_8.2gib` causal ablation, `S3_7.5gib`, `S4_6.8gib`), "
            "layer-by-layer sensitivity heatmap vs cold-expert counts, L4 `q4_0` KV `llama-bench` + "
            "real `nvidia-smi` Watts, and `AUTO_UNASSIGN = True`.\n"
        ),
        code_cell(C1),
        code_cell(C2),
        code_cell(C3),
        code_cell(C4),
        code_cell(C5),
    ],
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote SUPERCHARGED {OUT} ({len(nb['cells'])} cells, AST-verified)")
