#!/usr/bin/env python3
"""
Local speed, VRAM, RAM, and GPU thermal sweep for Param2 Q4_K_M using llama-bench.exe.

Sweeps -ncmoe in [20, 16, 14, 12] to find the fastest VRAM/RAM split that fits on
an RTX 4050 Laptop (6140 MiB VRAM) / 15.7 GB DDR5 RAM without OOM. Stops lowering
-ncmoe on first non-zero exit (e.g., OOM).

Outputs:
  results/iter_00_bench.json
  results/iter_00_bench.md
"""

import ctypes
import ctypes.wintypes
import json
import statistics
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

MODEL = r"c:\SubToken\models\Param2-17B-A2.4B-Thinking-Q4_K_M.gguf"
LLAMA_BENCH = r"C:\tools\llama-cpp\llama-bench.exe"
NCMOE_SWEEP = [20, 16, 14, 12]
OUT_DIR = Path(__file__).resolve().parent.parent / "results"


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_peak_ws_mb(pid: int) -> float | None:
    if sys.platform != "win32":
        return None
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid)
    if not handle:
        return None
    try:
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / (1024 * 1024)
        return None
    finally:
        k32.CloseHandle(handle)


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
        line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "vram_mib": float(parts[0]),
            "temp_c": float(parts[1]),
            "clock_mhz": float(parts[2]),
            "power_w": float(parts[3]) if parts[3] not in ("[N/A]", "N/A", "") else None,
        }
    except (subprocess.SubprocessError, ValueError, IndexError, OSError):
        return None


def summarize_samples(samples: list[dict], peak_ws_mb: float | None) -> dict:
    if not samples:
        return {"samples": 0, "peak_ram_mb": round(peak_ws_mb, 1) if peak_ws_mb else None}
    vrams = [s["vram_mib"] for s in samples]
    temps = [s["temp_c"] for s in samples]
    clocks = [s["clock_mhz"] for s in samples]
    powers = [s["power_w"] for s in samples if s["power_w"] is not None]
    return {
        "samples": len(samples),
        "start_temp_c": temps[0],
        "peak_temp_c": max(temps),
        "end_temp_c": temps[-1],
        "peak_vram_mib": max(vrams),
        "median_clock_mhz": round(statistics.median(clocks), 1),
        "min_clock_mhz": min(clocks),
        "max_clock_mhz": max(clocks),
        "avg_power_w": round(statistics.mean(powers), 2) if powers else None,
        "peak_ram_mb": round(peak_ws_mb, 1) if peak_ws_mb else None,
    }


def run_one(ncmoe: int) -> dict:
    cmd = [
        LLAMA_BENCH,
        "-m", MODEL,
        "-ngl", "99",
        "-ncmoe", str(ncmoe),
        "-p", "512",
        "-n", "128",
        "-r", "2",
        "-o", "json",
    ]
    print(f"[bench] ncmoe={ncmoe}: {' '.join(cmd)}", flush=True)
    stop_event = threading.Event()
    samples: list[dict] = []
    peak_ws = [0.0]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    def poll():
        while not stop_event.is_set():
            g = query_gpu()
            if g is not None:
                samples.append(g)
            ws = get_process_peak_ws_mb(proc.pid)
            if ws is not None and ws > peak_ws[0]:
                peak_ws[0] = ws
            stop_event.wait(1.0)

    t = threading.Thread(target=poll, daemon=True)
    t.start()
    t0 = time.monotonic()
    stdout, stderr = proc.communicate()
    elapsed = time.monotonic() - t0
    stop_event.set()
    t.join(timeout=3)

    telem = summarize_samples(samples, peak_ws[0] if peak_ws[0] > 0 else None)
    entry = {
        "ncmoe": ncmoe,
        "returncode": proc.returncode,
        "elapsed_s": round(elapsed, 2),
        "telemetry": telem,
        "pp512_tps": None,
        "pp512_std": None,
        "tg128_tps": None,
        "tg128_std": None,
        "raw_bench": None,
        "stderr_tail": "\n".join((stderr or "").splitlines()[-15:]),
    }

    if proc.returncode == 0 and stdout.strip():
        try:
            data = json.loads(stdout)
            entry["raw_bench"] = data
            for row in data:
                if row.get("n_prompt") == 512 and row.get("n_gen") == 0:
                    entry["pp512_tps"] = round(float(row["avg_ts"]), 2)
                    entry["pp512_std"] = round(float(row.get("stddev_ts", 0.0)), 2)
                elif row.get("n_gen") == 128 and row.get("n_prompt") == 0:
                    entry["tg128_tps"] = round(float(row["avg_ts"]), 2)
                    entry["tg128_std"] = round(float(row.get("stddev_ts", 0.0)), 2)
        except json.JSONDecodeError as e:
            entry["parse_error"] = str(e)
            entry["stdout_tail"] = "\n".join(stdout.splitlines()[-20:])
    return entry


def write_markdown(path: Path, report: dict) -> None:
    base = report.get("baseline_gpu") or {}
    lines = [
        "# iter_00_baseline: Local llama-bench `-ncmoe` Sweep",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Model:** `{report['model']}`",
        f"- **llama-bench:** `{report['llama_bench']}`",
        f"- **Baseline GPU:** VRAM `{base.get('vram_mib')} MiB`, Temp `{base.get('temp_c')} C`, Clock `{base.get('clock_mhz')} MHz`, Power `{base.get('power_w')} W`",
        f"- **Selected best `-ncmoe`:** `{report.get('best_ncmoe')}`",
        "",
        "| ncmoe | status | pp512 tok/s | tg128 tok/s | peak VRAM (MiB) | peak RAM (MiB) | start/peak temp (C) | med/min clock (MHz) | avg power (W) | elapsed (s) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["runs"]:
        t = r["telemetry"]
        status = "OK" if r["returncode"] == 0 else f"ERR({r['returncode']})"
        pp = f"{r['pp512_tps']:.2f} ± {r['pp512_std']:.2f}" if r["pp512_tps"] is not None else "—"
        tg = f"{r['tg128_tps']:.2f} ± {r['tg128_std']:.2f}" if r["tg128_tps"] is not None else "—"
        ram = f"{t.get('peak_ram_mb'):.0f}" if t.get("peak_ram_mb") else "—"
        temp = f"{t.get('start_temp_c', '—')}/{t.get('peak_temp_c', '—')}"
        clk = f"{t.get('median_clock_mhz', '—')}/{t.get('min_clock_mhz', '—')}"
        pwr = f"{t.get('avg_power_w')}" if t.get("avg_power_w") is not None else "—"
        lines.append(
            f"| {r['ncmoe']} | {status} | {pp} | {tg} | {t.get('peak_vram_mib', '—')} | {ram} | {temp} | {clk} | {pwr} | {r['elapsed_s']:.1f} |"
        )
    for r in report["runs"]:
        if r["returncode"] != 0 and r["stderr_tail"]:
            lines.extend(["", f"### Failure tail (`ncmoe={r['ncmoe']}`)", "```", r["stderr_tail"], "```"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline_gpu = query_gpu()
    print(f"[baseline] GPU: {baseline_gpu}", flush=True)

    runs = []
    for n in NCMOE_SWEEP:
        res = run_one(n)
        runs.append(res)
        print(
            f"  -> rc={res['returncode']} pp512={res['pp512_tps']} tg128={res['tg128_tps']} "
            f"peak_vram={res['telemetry'].get('peak_vram_mib')}MiB "
            f"peak_ram={res['telemetry'].get('peak_ram_mb')}MiB "
            f"peak_temp={res['telemetry'].get('peak_temp_c')}C "
            f"elapsed={res['elapsed_s']}s",
            flush=True,
        )
        if res["returncode"] != 0:
            print(f"[stop] ncmoe={n} failed; stopping sweep before lower values.", flush=True)
            break

    ok_runs = [r for r in runs if r["returncode"] == 0 and r["tg128_tps"] is not None]
    best = max(ok_runs, key=lambda r: r["tg128_tps"])["ncmoe"] if ok_runs else None

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "model": MODEL,
        "llama_bench": LLAMA_BENCH,
        "baseline_gpu": baseline_gpu,
        "best_ncmoe": best,
        "runs": runs,
    }
    json_path = OUT_DIR / "iter_00_bench.json"
    md_path = OUT_DIR / "iter_00_bench.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(md_path, report)
    print(f"[done] best_ncmoe={best} | wrote {json_path} and {md_path}", flush=True)
    if best is None:
        sys.exit(1)


if __name__ == "__main__":
    main()
