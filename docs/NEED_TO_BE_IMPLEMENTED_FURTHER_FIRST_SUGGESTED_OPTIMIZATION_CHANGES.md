# Need to be implemented further - first suggested optimization changes

**Saved:** 2026-12-29  
**Source:** Master Plan v1.1 (`SubToken-Param2-Edge-RL`), linked from [PLAN.md](file:///c:/SubToken/PLAN.md)  
**Target Model:** `bharatgenai/Param2-17B-A2.4B-Thinking` (Apache 2.0, `bailingmoe2`, 22 Indian languages + English)  
**Remaining Compute Budget:** `~365` Colab units = `~133.8` L4 hours at observed `2.73 units/hr` (`165.06` left on Account 1 + `~200` on Account 2)  
**Local Hardware:** NVIDIA RTX 4050 Laptop (6 GB VRAM, 15.7 GB RAM, `C:\tools\llama-cpp\` build `13747`)  
**Status:** Saved snapshot for future implementation (no Phase 2+ runs launched yet).

---

## Exact Phased-Out Execution Plan

| Phase | Name | Compute / Cost | What We Do (Exact Deliverables) | Exit Gate |
|---|---|---:|---|---|
| **0 & 1** | **Locked Baselines** *(DONE)* | `34.94` units *(spent)* | `bf16` `9,788`-item ref (`results/a100_baseline/`), router map (`2.183×` Indic↔Indic vs Indic↔EN), `teacher_calib_top16.pt`, `iter_01` (`25/25` `IFEval` grader, `167/167` anchored `Q6_K` rules), local `q4_0` KV bench (`+20.6%` tok/s, `-498 MiB`), L4 QuantFactory (`bf16_param2.gguf`, EN vs Indic `imatrix` `+37.8%` harder, `P1` `-42.1%` KLD), L4 `tier_P` (`9,420/9,420` items). | Verified & locked. |
| **2** | **Gate 0: Zero-Training Verbosity-Tax Cut** *(FIRST TO RUN)* | **₹0** (local RTX 4050, ~15 min) | Build & run `scripts/iter_03_reasoning_budget_sweep.py` on `Q4_K_M` (`-ngl 99 -ncmoe 12 -ctk q4_0 -ctv q4_0 -fa on -lm auto`, `cache_prompt: True`). Sweep `--reasoning-budget` ∈ `[64, 128, 192, 256, -1]` (plus `--reasoning-budget-message`) on `gsm8k_indic` + `gsm8k_indic_roman`. Log `nvidia-smi power.draw`, `pass@1`, **`pass^3`** consistency, `trunc_count`, `J/answer`, `₹/answer`. | Smallest budget with `<= 1 pt` drop vs `-1` + real measured Watts. |
| **3** | **Gate 1: Sensitivity-Optimal Quant** *(NEXT)* | `~4–6` L4 hrs (`~11–16` units) | Run `llama-imatrix --dkl-probe` on Indic+romanized corpus + `llama-quantize --target-size ... --target-scoring measured` (keep `107` `Q6_K` anchors + `FP32` routers so `blk.9..12, 18..19` stay protected). Check `llama_vocab` EOG rule (`special_eos_id` warning). Enforce strict KL gate (`OK < 0.03`, `WATCH 0.03–0.08`, hard stop `> 0.08`) **before** `tier_P` eval (`pick_free_port()`, `q4_0` KV, `AUTO_UNASSIGN = True`). Note implicit quantization regularization gains (`IFEval`, `logiqa`, `gsm8k_indic_roman`). | `~7.5–8.5 GiB` matches/beats `Q4_K_M_clean` on `arc_challenge_indic` (`50.7%`) & Layer A (`50.76%`). |
| **4** | **Crown Jewel #1: Skeleton-Only RLVR / GRPO** | `~50–70` L4 hrs (`~135–190` units) | Freeze `16.1B` routed experts in **4-bit NF4** (`bitsandbytes`, `~8.5 GB` VRAM on 1× L4). Train **BF16 DoRA/LoRA** strictly on the **`1.05B` always-on skeleton** (attention + 2 shared experts + router biases). **Mandatory 2-hr Canary (`~5.5` units)** first: verify `< 20 GiB` VRAM, 0 `NaN`s, monotonic reward, and full LoRA merge → `292`-tensor GGUF round-trip. Rewards: `gsm8k_indic`, `gsm8k_indic_roman` (`17.5% → 45%+`), `when2call` (`22% → 45%+`, JSON/AST schema verifier), `IFEval` (`60% → 70%+`, 25/25 exact grader), thinking-length/repetition penalty (`305 → ~90` tok), KL anchor to `teacher_calib_top16.pt`, zero-think fast-path calibration, optional TPE tune if plateau. | Beats `bf16` & `Q4_K_M_clean` on `tier_P` + `pass^k`, `<= 120` avg think tokens. |
| **5** | **Crown Jewel #2: Shared-Expert Self-Speculative Drafter** | `~35–50` L4 hrs (`~95–135` units, gated) | KL-distill the exact same **`1.05B` always-resident skeleton** into a zero-extra-RAM dual-mode lossless drafter (drafts on skeleton, verifies on full 64-expert model; target `40% → 70–80%` acceptance, `1.8–2.5×` edge decode speedup when cold experts sit in RAM/SSD). | Lossless greedy parity + measured tok/s & `J/answer` win on RTX 4050. |
| **6** | **Final Proof, Edge Demo & Reserve** | `~15–25` L4 hrs (`~40–68` units) | Full `tier_F` (`9,788` items) + multi-seed ablations (isolated & stacked vs `bf16` / `Q4_K_M_clean`). 4k–32k RULER/LongBench sanity check (Attention Sinks/recent-window check if needed). Optional Rung 4 edge demo (`<= 4.5 GB` peak resident on 8 GB laptop/phone; evaluate un-fused 4,096-byte `pread`, `F_NOCACHE=1`, or `.jns` layout *only after* weights win). Record real `nvidia-smi` / wall-socket Watts. | Reproducible headline frontier + real measured power. |
| **7** | **Open-Source Release & Optional Tooling** | **₹0** | Ship `bf16_lineage.json`, `quant_manifest.json`, `artifact_checksums.json`, `NOTICE`, Apache 2.0 attribution + `SubToken-Param2-...` naming compliance (`bharatgen.com/licence/#names`), VRAM Ladder chart, frontier plots, lightweight CI (`ruff` + `unittest` + schema checks), optional MCP/OpenAI manifest. Only build a thin Go proxy (`sync.Pool`, `errgroup`, `pprof`, `-race`, PGO, fuzzing) *after* flagship weights beat `bf16`. | Public HF + GitHub release. |

---

## Explicit Skip List (Do Not Spend Credits or Time Here)
- **Looped Transformers / Dory 2.0 stack:** Weight-tied looping, `dory2.num_loops`, `last_loop` KV, GDP, NoPE, Squared-ReLU, FLA/TileLang, NEAT packing, FSDP2, CP, PR `#32766`, Cascade-3 / Neutrino 2 (wrong architecture; discards sunk Param2 baselines).
- **Custom KV-Cache Compression Codecs:** KVBits (`arXiv:2612.40502`), cyclic slice, direct compressed-space attention, `0x6400` bitcast, MiniCache SLERP, KVTC, PiedPiperKV (`arXiv:2612.15818`), KIVI, SnapKV, H2O, StreamingLLM, DiffKV, KVQuant, UL-SMF (Param2 GQA 8-head KV in `q4_0` is already `~330 MB` at 32k; weights dominate by `25–30×`).
- **Mismatched Runtime/Hardware Targets:** Engram/PLE fact tables, Blackwell NVFP4 / Basalt, native MTP head, NPU prefill, Apple Metal 4, OctaQuanta/Gauss8D, vision towers / ChartQA / DocVQA / MathVista (text-only Param2 on Ada `sm_89`).
- **Abliteration / Refusal Surgery:** DiM, MPOA, ARA, SOM, J-Space, Heretic 2.0, OBLITERATUS, Millrace AI (hurts BharatGen/enterprise credibility; zero accuracy/cost win).
- **Policy / Legal Tooling:** TRACE Act (H.R. 11301), FEOC, Model-Weight KYC tooling (clean Apache 2.0 SHA-256 lineage suffices).
- **Premature Go Micro-Optimizations & VC Decks:** `unsafe.String`, `fieldalignment`, false sharing, BCE, mid-stack inlining, `go/ast` slicing (no Go codebase yet); GTM/VC pitch decks (`PLAN.md` Principle #6: weights beat decks).

---

## Estimated Watt & Energy-per-Answer Savings
*(Observed: disk sizes, `tok/s`, `think/ans` tokens, RTX 4050 `iter_00` avg power `37.19 W`. Modeled: GPU TDPs — Gate 0 & Phase 6 will replace estimates with real `nvidia-smi power.draw` / wall-meter readings.)*

### 1. Peak Power (Watts) — Hardware Class Shift
| Setup | Footprint | GPU TDP (modeled) | Watt Savings vs. `bf16` A100 |
|---|---|---:|---:|
| **`bf16` Baseline** (A100-SXM4-40GB) | `34.30 GiB` | `~300–400 W` | — |
| **SubToken on 1× L4** *(Gate 1 + Crown Jewel #1)* | `~7.5–8.5 GiB` | **`72 W`** | **`~228–328 W` (`76–82%` lower)** |
| **SubToken on RTX 4050 Laptop** *(`-ncmoe 12`)* | `~8.2–9.8 GiB` | **`~37–45 W`** *(observed `37.19 W` avg in `iter_00`)* | **`~255–355 W` (`85–90%` lower)** |
| **Phase 4 Phone / Edge SoC** *(hot/cold tiering)* | `<= 4.5 GB` RAM | **`~5–8 W`** | **`~292–395 W` (`97–98%` lower)** |

### 2. Energy per Answer (`Joules = Watts × Seconds`) — Compounding Multipliers
- **On 1× L4 (`72 W` TDP):**
  - `Q4_K_M_clean` (`351` tok @ `121.1 tok/s`, *observed*): `2.90 s × 72 W` ≈ **`209 J / answer`** (`0.058 Wh`).
  - After **Gate 0 + Gate 1 + Crown Jewel #1** (`351 → ~136` tok @ `~130 tok/s`): `~1.05 s × 72 W` ≈ **`75 J / answer`** (**`~2.8×` / `-64%`**).
  - After **Crown Jewel #2** (`1.8–2.5×` draft speedup, *target*): **`~30–42 J / answer`** (**`~5.0–7.0×` / `-80% to -86%` vs `Q4_K_M_clean` on L4**).
- **On Local RTX 4050 (`~37–45 W` load, same laptop):**
  1. `q4_0` KV (`40.05 → 48.32 tok/s`, *observed*): **`-17%`** energy/answer.
  2. Thinking cut (`351 → ~136` tok, *target*): **`-61%`** energy/answer.
  3. Self-speculative drafter (`1.8–2.5×`, *target*): **`-44% to -60%`** energy/answer.
  - **Stacked:** **`~5.6× to 7.8×` (`-82% to -87%`) less energy per answer** on the exact same GPU.
- **End-to-End vs. A100 `bf16` (`300–400 W` TDP):** estimated **`~20× to 35×` (`~95–97%`) lower energy per answer** *(inferred until Gate 0/6 wall-meter measurements)*.

---

## Standing Operating Rule
- **Ambition ×100 + Ruthless Filter:** Only execute work that moves a headline, publishable needle (accuracy vs. `bf16`, `2–3×` token/cost/energy cut, or sub-8 GB / edge speed). Every multi-hour L4 run requires a 2-hour canary + immutable held-out `tier_F` eval + `AUTO_UNASSIGN = True`.
