# SubToken: Open-source efficiency stack for Indic MoE models

Status: Master Plan v1.1 active (Phase 0 & Phase 1 baselines locked and verified; see `PROGRESS.md` and `docs/NEED_TO_BE_IMPLEMENTED_FURTHER_FIRST_SUGGESTED_OPTIMIZATION_CHANGES.md`). Items marked (verify) are not confirmed from a primary source. Numbers in "Headroom math" are estimates from the published config until measured.

## Goal
Make an Indian open-weight model (first target: BharatGen `Param2-17B-A2.4B-Thinking`, Apache-2.0, MoE, 22 Indian languages) dramatically cheaper to run (resident memory, tokens per answer, tok/s, rupees per correct answer) while staying within a pre-registered accuracy bound on Param's own benchmarks. Everything open source: code, configs, per-sample logs, weights where the license allows.

Ambition: publish a public, reproducible efficiency frontier for Param2 that goes far past the only existing artifact (community Q4_K_M), improved iteration by iteration, with every step's results attached.

## Principles
1. Open by default: public repo, permissive license, pinned versions and seeds.
2. Claims match measurements. Confidence intervals and negative results are reported. No headline number without its eval run attached.
3. Instrument first: every experiment emits the logging spec below. No log, no result.
4. One lever at a time, then stacked; isolate each lever's contribution.
5. Pre-register the metric and threshold before looking at results.
6. No app or product work for now.
7. Respect BharatGen's licence and naming rules for derivatives (`bharatgen.com/licence/#names`, read before naming any release).

## Competitive baseline (what exists, verified on Hugging Face 2026-12-28)
- Community GGUF Q4_K_M (militresearch 1,368 downloads; arunmcops 600; brevitech 403; 0 likes, 0 discussions), MLX 4-bit, 4/8-bit safetensors (tens of downloads).
- Standard Q4_K_M at ~4.84 bits per weight (bpw): 10.54 GB vs 34.30 GB bf16 (69% smaller). One quant level, no benchmark scores, no per-language results, no bf16 comparison, validation = 4 smoke prompts. Even "non-thinking" prompts emitted a `<think>` block in their report.
- This is `iter_00_baseline`: the bar everything is measured against. The community is not a competitor to attack; we cite and credit it.

## Headroom math (estimates from published config; replace with measurements)
Parameter split (approx.): routed experts ~16.1B (~92.5%), shared experts ~0.5B, attention + dense layer + embeddings ~0.8B. Total ~17.4B; active ~2.4B per token.

| Experts at (bpw) | Approx. size | Reduction vs bf16 |
|---|---|---|
| 4.84 (today) | 10.5 GB | 69% |
| ~3.5 | 7.6 GB | ~78% |
| ~2.5 | 5.4 GB | ~84% |
| ~2.0 | 4.8 GB | ~86% |
| ~1.6 | 3.9 GB | ~89% |

Rest of model assumed ~4.5 bpw. Below ~2 bpw quality usually collapses; Param2's small experts (2048-wide) may tolerate it worse than the huge experts where 2-bit has worked. Unknown until measured.
Other levers: per-expert mixed precision; language-aware expert pruning (needs routing skew); tiering (always-resident part is ~1.3B params, ~0.7 GB at ~4.5 bpw, hot-expert cache on top, misses cost latency); tokens (cost = tokens x cost per token, so a 2-3x thinking-token cut plus ~1.5x cheaper tokens could mean ~3-4.5x cheaper per answer, a hope not a result); KV cache is minor here (GQA with 8 KV heads, ~43 KB/token fp16, ~1.4 GB at 32k).
Decode speed is roughly memory bandwidth divided by active bytes per token; fewer bits per active weight means more tok/s.

## Iteration scheme ("100 iterations", literal)
- Every change is a git-tagged iteration `iter_NN_<short_name>` with one results row: resident memory, disk size, tokens per correct answer (thinking vs answer), tok/s, TTFT, per-language and aggregate accuracy with 95% CIs, rupees per correct answer.
- `iter_00_baseline` = community Q4_K_M re-evaluated by us. Each iteration records its delta vs the previous iteration and vs bf16.
- A generated frontier chart (accuracy bound vs memory, tokens, cost) is updated from the logs automatically. Not hand-edited.
- Weight bits hit a floor near ~2 bpw; the compounding comes from stacking memory x tokens x speed, not from bits alone.
- Candidate claim template (only if it holds): "~N% smaller than bf16, M x fewer tokens per correct answer, within X points of bf16 on Param's own benchmarks, every iteration reproducible."

## Resources
- Compute: Colab (2 accounts, ~400 units total) for bf16 work (32 GB weights need an A100-class GPU); local RTX 4050 6 GB VRAM / 15.7 GB RAM for GGUF inference with expert offload and speed measurements.
- Model: `bharatgenai/Param2-17B-A2.4B-Thinking` (21 layers: 1 dense + 20 MoE, 64 routed experts top-6, 2 shared, vocab 128k, 32k context; transformers 4.52.3 pin, custom code, HF gate=auto). Param2-Embedding-1.4B later.
- Official baselines to reproduce (thinking=false, zero-shot, lm-eval-harness): see BENCHMARKS.md (v2) for Layer A (Param's 11 official tasks), Layer B (production stress tests: JSON/tool calling, thinking-on math, Hinglish/grounded extraction), tiers (`L` ~1k local, `P` ~3k pilot, `F` ~8k–10k frozen reference, `X` expanded), and sample-size math. IndicParam and BhashaBench-Multi are optional extras.
- Reference ideas: hot/cold expert tiering and NVMe streaming (LookAtMyQuant, Janas-LLM); looped depth (Dory 2.0) is out of scope for now.

## Phase 0: Facts before building
- [x] Read the Param2 model card: architecture, license, official scores.
- [x] Check llama.cpp support: community GGUF exists via the `bailingmoe2` mapping plus a patch script. Rung 1 reframed to validation.
- [x] Assess the community port: individual account, low engagement, no accuracy data (baseline section above).
- [~] Prior-art check: NLLB-200 expert pruning (arXiv:2212.09811) exists, cite it, do not claim it. Verify the other arXiv IDs from search summaries; still to search: Indic quantization, thinking-length compression, MoE offload.
- [x] Read BharatGen's naming/licence page (`bharatgen.com/licence/#names`, verified 2026-12-29): Apache 2.0 permanent, commercial/fine-tuning/sharing allowed. Must keep license, copyright notice, `NOTICE`, and mark changed files. **Naming rule:** give our release its own name—do NOT start it with `BharatGen`, `Param`, `Patram`, `Shrutam`, or `Sooktam`; state provenance (e.g., "compressed from BharatGen Param2-17B-A2.4B-Thinking"); do not imply endorsement. Logo/partnership requires `contact@bharatgen.com`. (`SubToken-...` complies.)
- [x] Chased BharatGen's eval configs (2026-12-29): found `Bharatgen-Tech/lm-evaluation-harness` (branch `bgen-custom-tasks`) and `Bharatgen-Tech/evalscope` (branch `feat/indic-language-benchmarks`) with exact prompts/datasets for `arc-challenge-indic`, `trivia-qa-indic-mcq`, `indic_boolq`, `gsm8k-indic` (incl. `*_roman`), `bhashabenchv1`, and `when2call`. Updated `BENCHMARKS.md`. Also noted `Bharatgen-Tech/vllm-param`, `transformers-param2`, and `llama.cpp` (no custom Param2 branch there).
- [ ] Reproduce 2-3 published benchmark scores in bf16 on Colab. A gap beyond noise = harness bug until explained.
- [ ] Local smoke test: community Q4_K_M on the RTX 4050 / 15.7 GB RAM with expert offload; record tok/s and resident memory.

## Rung 1: Honest baseline (validation, not porting)
- Re-evaluate the community Q4_K_M and produce our own Q8/Q6/Q5/Q4/Q3 quants, each scored per language and benchmark vs bf16 with CIs. First published per-language accuracy table for Param2 quants.
- Check the community patch for gaps (chat template, thinking-tag handling, tokenizer) and upstream fixes if real.
- Deliverable: `iter_00` .. `iter_05` results, GGUFs with model cards including eval tables.

## Rung 2: Named technique (expert-level compression)
- Step 1 (cheap, decides direction): log router activations per expert per layer on text in each language, code and math. Quantify skew (entropy, per-language top-k overlap). Note Param2's Phase 2/3 pretraining had only 62.5B Indic tokens of 8.08T, so skew is plausible but unproven.
- Per-expert mixed precision driven by activation frequency and sensitivity; compare English vs Indic calibration data for every method (GPTQ/AWQ/HQQ first; heavier methods such as QTIP/AQLM only if justified and supported for `param2moe`).
- If skew exists: language-set expert pruning or offload; measure accuracy and memory. If routing is near-uniform: mixed precision only.
- Tiering: attention + shared experts + hot-expert cache resident, cold experts streamed; measure latency cost of misses.
- Deliverable: method write-up, code, compressed checkpoints, reproducible scripts.

## Hardened Plan v2 (Phase 1 execution, 2026-12-29)
Informed by `iter_01` router analysis and binary inspection of `Param2-17B-A2.4B-Thinking-Q4_K_M.gguf` (`bailingmoe2`, 292 tensors):
1. **Layer-wise `--tensor-type-file` (no hard pruning):** In `bailingmoe2` GGUFs, routed experts are fused 3D tensors `blk.{1..20}.ffn_{gate,up,down}_exps.weight` with shape `(2048, 2048, 64)` (`60` tensors). `llama-quantize --tensor-type-file` therefore operates per layer, not per individual expert. All 107 non-expert anchor tensors (`output.weight`, `token_embd.weight`, `blk.0.ffn_{gate,up,down}.weight`, `blk.{0..20}.attn_{qkv,output}.weight`, `blk.{1..20}.ffn_{gate,up,down}_shexp.weight`) are deterministically pinned to `Q6_K`, while MoE layers `L=1..20` are bucketed into `DENSE_GUARD`, `MODERATE`, and `SPARSE_COLD` across profiles `P1`–`P4` with zero hard expert pruning.
2. **Single-source-of-truth `bf16.gguf` lineage:** Never re-quantize `Q4_K_M` (`--allow-requantize` degrades quality). Convert Param2 bf16 once to `/content/bf16_param2.gguf` on Colab with normalized `eos_token_id` / `special_eog_ids` (`<<|EOS|>>` and `<|im_end|>`) and embedded `configs/param2_chat_template.jinja`. Every candidate GGUF (`Q4_K_M_clean`, `Q3_K_M_en_im`, `Q3_K_M_indic_im`, `P1`–`P4`) derives strictly from that checksummed `bf16_param2.gguf`.
3. **Matched-budget calibration ablation:** Compare English-only (`en_imatrix_corpus.txt`) vs stratified Indic+romanized (`indic_imatrix_corpus.txt`) importance matrices at identical byte/chunk budgets (`-c 512`) so imatrix gains are isolated cleanly.
4. **KL-divergence cliff gate before full L4 evals:** Measure `--kl-divergence` vs the `bf16` reference logits (`OK < 0.03`, `WATCH 0.03–0.08`, `KL_CLIFF > 0.08`) on every quantized build before spending L4 compute on Layer A/B accuracy runs.
5. **Separate KV-cache quantization benchmarks:** Measure KV cache quant (`f16` vs `q8_0` vs `q4_0` via `-ctk`/`-ctv`) and load mode (`-lm auto` vs `-lm none`) independently from weight quantization.

## Rung 3: Token cut (promoted; likely largest multiplier)
- Measure thinking vs answer tokens per language and task (verbose thinking observed in a community smoke test; needs our own measurement).
- Levers: thinking-budget caps, prompt or decoding controls for shorter reasoning, early-stop heuristics, light fine-tuning only if cheap.
- Report accuracy vs thinking-token curve per language.

## Phase 3.5: LoRA turbochargers (optional, gated)
- Parked behind Phases 1–3 zero-training sweeps (quantization, mixed precision, KV cache, and token-cut controls).
- Go/no-go gate: only evaluate if zero-training levers leave meaningful headroom against the pre-registered target and remaining Colab credit budget justifies it. Specific configurations will be selected after Phase 3 results are measured.

## Master Plan v1.1 — `SubToken-Param2-Edge-RL` (2026-12-29, Phased ×100 Ambition & 133-L4-Hour Budget)
*(Release naming note: v1 shipped as **`SubParam`** — `SubParam-9G-dKL` = `S1_9.0gib`, `SubParam-Max` = `Q4_K_M_clean`; historical `SubToken-Param2` references below preserve exact script/artifact provenance.)*
> Saved standalone snapshot: **"Need to be implemented further - first suggested optimization changes"** → [NEED_TO_BE_IMPLEMENTED_FURTHER_FIRST_SUGGESTED_OPTIMIZATION_CHANGES.md](file:///c:/SubToken/docs/NEED_TO_BE_IMPLEMENTED_FURTHER_FIRST_SUGGESTED_OPTIMIZATION_CHANGES.md)

Supersedes `PLAN_V0_1.md` and v1.0. Reconciles our real measured budget (**`~365` Colab units = `~133.8` L4 hours** at observed `2.73 units/hr`; `165.06` left on Account 1 + `~200` on Account 2) with our `tier_P` forensics (`Q4_K_M_clean` `50.76%` Layer A / `17.5%` `gsm8k_indic_roman` / `22.0%` `when2call` / `60.0%` `IFEval` strict / `86.9%` thinking bloat; `P1` `50.94%` Layer A / `66.0%` `IFEval` strict, but `arc_challenge_indic` `-9.4 pt` from frequency-based layer cuts) and our full 7-section optimization audit.

### Exact Phased Execution Plan (End-to-End)

#### Phase 0 & 1 — Completed & Verified Baselines (`34.94` Colab units spent — LOCKED)
- [x] **Single A100 `bf16` reference (`results/a100_baseline/`, `26.39` units):** `9,788/9,788` items, `router_stats.json` (`2.183×` Indic↔Indic vs Indic↔EN top-16 Jaccard; `202/1280` cold `<0.5%` Indic), `teacher_calib_top16.pt` (300 rows).
- [x] **CPU-only `iter_01` pipeline (`scripts/iter_01_pipeline.py`, ₹0):** Pareto router analysis, matched-budget Indic (`451 KB`) vs EN (`436 KB`) imatrix corpora, 25/25 exact `IFEval` AST/regex grader (`bf16` `33.67%` vs HF card `34.05%`), anchored `167/167` `tensor_types_P1..4.txt` (107 `Q6_K` anchors + FP32 routers, zero hard pruning).
- [x] **Local RTX 4050 KV-cache & load-mode bench (`results/iter_02_local_kv_bench.md`, ₹0):** `q4_0` KV (`-ctk q4_0 -ctv q4_0 -fa on`) cut RAM **`-498 MiB`** and boosted decode **`40.05 → 48.32 tok/s` (`+20.6%`)**; `-lm auto` required (`-lm none` hits `mmq.cu:311` crash).
- [x] **Colab L4 QuantFactory (`results/l4_quant_factory/`, `5.63` units):** single-source `bf16_param2.gguf` (`32.45 GiB`, SHA-256 locked, `bos=2, eos=3, eot=22`), `bf16` `imatrix` PPL (EN `4.6705` vs Indic **`6.4349` = `+37.8%` harder**), 7 quants + KLD cliff report (`P1` `-42.1%` Mean KLD vs `Q4_K_M_clean`, `P4` `6.21 GiB` `-80.9%` vs `bf16`), L4 KV bench (`q4_0` `-75%` KV RAM, `122.59 → 121.10 tok/s`).
- [x] **Colab L4 `tier_P` 3-model eval (`results/l4_eval_tier_P/`, `2.16` units + `0.76` port-8080 retry):** `9,420/9,420` items, `errs=0`. Diagnosed both root causes: (a) frequency-based cuts hit `blk.9..12, 18..19` (`arc_challenge_indic` `-9.4 pt` on `P1`), (b) `86.9%` thinking bloat (`305` think / `46` ans tokens) doubled `512`-tok truncations (`17 → 36`).

#### Phase 2 — Gate 0: Zero-Training Verbosity-Tax Cut (NOW — ₹0, local RTX 4050, ~15 min)
- **Objective:** Measure the exact zero-training accuracy vs. thinking-token curve before spending any GPU unit.
- **Deliverable:** `scripts/iter_03_reasoning_budget_sweep.py` → `results/iter_03_reasoning_budget.{json,md}`.
- **Exact configuration:**
  - Model: `Q4_K_M` (`-ngl 99 -ncmoe 12 -ctk q4_0 -ctv q4_0 -fa on -lm auto`, `cache_prompt: True`).
  - Sweep `--reasoning-budget` ∈ `[64, 128, 192, 256, -1]` (plus `--reasoning-budget-message` clean handoff) on `gsm8k_indic` + `gsm8k_indic_roman` slice from `tier_L.jsonl`.
  - **Add power & reliability telemetry:** log `nvidia-smi --query-gpu=power.draw,memory.used,temperature.gpu` alongside `pp`/`tg` tok/s, `think_tok` / `ans_tok`, `trunc_count`, `pass@1`, **`pass^3`** consistency check on a mini-slice, and `J/answer` + `₹/correct answer`.
- **Exit gate:** Pick the smallest `--reasoning-budget` with `<= 1 pt` accuracy drop vs `-1`; record exact measured **Watt & Joule savings** on RTX 4050.

#### Phase 3 — Gate 1 (SUPERCHARGED): Sensitivity-Optimal Frontier + Causal Ablation + Telemetry (`~5–7` L4 hrs / `~14–20` units)
- **Objective:** Replace frequency-based layer guesses (`arc_challenge_indic` `-9.4 pt` drop on `P1`) with **measured degrade-one delta-KL** (`llama-imatrix --dkl-probe --probe-chunks 2` + `llama-quantize --target-scoring measured`) and ship a **complete, publishable, energy-measured frontier** (5 quants + causal ablation + layer heatmap + `q4_0` KV + L4 Watts) — leaving **`~340+` Colab units** untouched!
- **Exact deliverables in `colab/SubToken_L4_Gate1_DKL.ipynb`:**
  1. Single-source `bf16_param2.gguf` lineage (SHA-256 locked, `107` `Q6_K` anchors + `FP32` routers, zero `--allow-requantize`).
  2. `indic_imatrix_dkl.gguf` via `llama-imatrix --dkl-probe --probe-chunks 2` on stratified Indic+romanized corpus (`indic_imatrix_corpus.txt`).
  3. **5-point Pareto Frontier + 1 Causal Ablation:**
     - `S1_9.0gib` (`--target-scoring measured`) — beats `P1_conservative` (`9.18 GiB`) without `arc_challenge_indic` drop.
     - `S2_8.2gib` (`--target-scoring measured`) — sweet spot matching `Q4_K_M_clean` at `-1.6 GiB` smaller.
     - `S2_est_8.2gib` (`--target-scoring estimated`) — **causal proof** comparing measured `--dkl-probe` vs heuristic estimation at identical `8.2 GiB`!
     - `S3_7.5gib` (`--target-scoring measured`) — fits 8 GB consumer GPUs cleanly.
     - `S4_6.8gib` (`--target-scoring measured`) — `-80.2%` vs `bf16` ultra-edge frontier point.
  4. **Layer-by-Layer Sensitivity Heatmap (`sensitivity_vs_router.md`):** exact chosen `ggml_type` across `blk.1..20` (`gate/up/down`) side-by-side with `router_stats` cold-expert counts — visually proving *why* `blk.9..12, 18..19` broke under frequency bucketing.
  5. **KLD Cliff Report + L4 `llama-bench` (`q4_0` KV, `pp512`, `tg128`) + real `nvidia-smi` Watts (`power.draw`)** for every passing quant before `AUTO_UNASSIGN = True`.
  6. **Follow-up `tier_P` eval (`~2` units)** on the top 1–2 winning quants using the Phase 2 **task-routed thinking policy** (`b=0` MCQ/`IFEval`/extraction, `b=-1` math) so every headline claim is task-verified.
- **Exit gate:** Winning `~7.5–8.2 GiB` build achieves `Mean KLD <= 0.07` (ideally `< 0.05`) and matches/beats `Q4_K_M_clean` on `arc_challenge_indic` (`50.7%`) and Layer A macro (`50.76%`).

#### Gate 1.5 (Saved Option, Timeboxed R&D Spike) — Unfusing 3D Expert Tensors for Per-Expert Mixed Precision
- **Idea:** In `bailingmoe2`, routed experts are fused 3D tensors `blk.{1..20}.ffn_{gate,up,down}_exps.weight` `(2048, 2048, 64)`. `llama-quantize --tensor-type-file` can only vary precision *per layer*, not *per individual expert*. Unfusing lets us keep hot Indic experts (`188` `T0_HOT`) at `Q4_K`/`Q6_K` while pushing cold EN-only experts (`202` `<0.5%` Indic) to `IQ2_S`/`IQ2_XS` — estimated **`~1.0–1.5 GiB` extra saving** (`~6.5–7.2 GiB` total).
- **Verdict:** **Good idea ONLY as a small, timeboxed proof** (do NOT build a custom `llama.cpp` C++/CUDA fork before proving accuracy!). Start with a **single-layer Python simulation** (replace cold expert slices in `blk.10` with quantized copies, measure delta-KL vs fused baseline) before touching runtime kernels (`ggml_mul_mat_id` + CUDA Graphs).
- **Status:** Saved in plan; execute *only* if Phase 3 layer-wise `--dkl-probe` still leaves unacceptable quality loss below `~7.5 GiB`, or reuse on a stronger future MoE base model.

#### Phase 4 — Crown Jewel #1: Quantized-Expert Frozen "Skeleton-Only" RLVR / GRPO (`~50–70` L4 hrs / `~135–190` units)
- **Objective:** Push `SubToken-Param2` **past `bf16`** on Indic math, Hinglish math, tool calling, and `IFEval` strict while cutting thinking tokens **`305 → ~90`** (`~2.5–3×` fewer tokens/answer) with **zero extra runtime RAM or latency**.
- **Architecture (verified from `conversion/bailingmoe.py`):**
  - Freeze all `16.1B` routed experts in **4-bit NF4** (`bitsandbytes`, `~8.5 GB` VRAM) on 1× 24 GB L4.
  - Attach trainable **BF16 DoRA/LoRA** strictly to the **`1.05B` always-on skeleton** (attention + 2 shared experts + router biases). Merges cleanly back into `bf16` → GGUF (`292` tensors).
- **Mandatory 2-Hour L4 Canary (`~5.5` units) — STOP if any check fails:**
  1. Confirm `modeling_param2moe.py` expert module names load cleanly in 4-bit NF4.
  2. Peak VRAM `< 20 GiB` (gradient checkpointing + chunked logprobs to prevent `logits.float()` OOM).
  3. Zero `NaN`s, monotonic GRPO reward rise (`G=4`), KL anchor stable (`bf16` `teacher_calib_top16.pt` distillation guardrail).
  4. Full round-trip test: LoRA merge → `convert_hf_to_gguf.py` → `llama-quantize` (`292` tensors) passes `llama-server` smoke test.
- **Full GRPO Training (only after Canary PASS):**
  - Deterministic verifiable rewards: `gsm8k_indic` (math verifier), `gsm8k_indic_roman` (`17.5% → target 45%+`), `when2call` (`22% → target 45%+`, JSON/AST schema verifier), `IFEval` (our exact 25/25 AST/regex grader, `60% → target 70%+`), plus **thinking-length / repetition penalty** (`305 → ~90` tokens) and **zero-think fast-path calibration** (model cascading compatibility).
  - Optional TPE hyperparameter check (only if canary reward plateaus: KL-beta, length penalty weight, LoRA rank).
- **Exit gate:** Beats `bf16` & `Q4_K_M_clean` on Layer A/B `tier_P` + `pass^k` consistency, thinking tokens `<= 120` avg on `gsm8k_indic`.

#### Phase 5 — Crown Jewel #2: Shared-Expert Self-Speculative Draft Adapter (`~35–50` L4 hrs / `~95–135` units, gated on remaining budget)
- **Objective:** Zero-extra-RAM lossless speculative decoding on 4–8 GB laptops & phones (adapting the looped self-speculative drafting principle to Param2's non-looped hybrid MoE).
- **Mechanism:** KL-distill the exact same **`1.05B` always-resident skeleton** into a dual-mode drafter (drafts with always-resident skeleton only, verifies losslessly against full 64-expert model; target `40% → 70–80%` draft acceptance, `1.8–2.5×` edge decode speedup when cold experts sit in RAM/SSD).
- **Exit gate:** Verified bit-exact/lossless greedy parity + measured tok/s and `J/answer` speedup on local RTX 4050.

#### Phase 6 — Final Proof, Edge Demo & Reserve (`~15–25` L4 hrs / `~40–68` units)
- **Full `tier_F` (`9,788` items) + multi-seed ablations:** Isolated & stacked table comparing `bf16` baseline, `Q4_K_M_clean`, Gate 1 sensitivity quant, Crown Jewel #1 (`SubToken-Param2-Edge-RL`), and Crown Jewel #2 (draft-accelerated).
- **Long-context sanity check (`Med`):** 4k–32k RULER / LongBench spot-check with `-ctk q4_0 -ctv q4_0 -fa on` + Attention Sinks/recent-window check if degradation appears.
- **Rung 4 Edge Demo (`Med` optional):** Hot/cold expert tiering (`<= 4.5 GB` peak resident on 8 GB laptop / phone). Evaluate **un-fused 4,096-byte page-aligned `pread`**, `F_NOCACHE=1` LRU streaming, or `Janas-LLM` `.jns` layout *only after* the flagship checkpoint beats `bf16`.
- **Measure real Watts:** Capture wall-socket / `nvidia-smi` power draw across RTX 4050, L4, and phone to replace modeled Watt savings with measured numbers.

#### Phase 7 — Open-Source Release, Compliance & Optional Tooling (₹0)
- **Derived-Weight Lineage & Compliance:** Ship `bf16_lineage.json`, `quant_manifest.json`, `artifact_checksums.json` (all SHA-256), `NOTICE`, Apache 2.0 attribution, and `SubToken-Param2-...` naming compliance (`bharatgen.com/licence/#names`). Include VRAM Ladder chart and generated frontier plots.
- **Lightweight CI & Packaging (`Med`):** `ruff` + `unittest` + manifest schema validation + optional OpenAI-compatible / MCP server manifest.
- **Optional Thin Go Proxy (Deferred):** Only *after* the flagship weights beat `bf16`, evaluate building a tiny Go wrapper (`sync.Pool`, `errgroup`, `context.Context`, `pprof`, `-race`, `go test -fuzz`, PGO, `testing.B -benchmem`).

### Explicit Skip List (Do NOT Spend Credits or Time Here)
- **Looped Transformers / Dory 2.0 stack:** Weight-tied looping, `dory2.num_loops`, `last_loop` KV, GDP, NoPE, Squared-ReLU, FLA/TileLang, NEAT packing, FSDP2, CP, PR `#32766`, Cascade-3 / Neutrino 2 (wrong architecture; discards sunk Param2 baselines).
- **Custom KV-Cache Compression Codecs:** KVBits (`arXiv:2612.40502`), cyclic slice, direct compressed-space attention, `0x6400` bitcast, MiniCache SLERP, KVTC, PiedPiperKV (`arXiv:2612.15818`), KIVI, SnapKV, H2O, StreamingLLM, DiffKV, KVQuant, UL-SMF (Param2 GQA 8-head KV is already `~330 MB` at 32k in `q4_0`; weights dominate by `25–30×`).
- **Mismatched Runtime/Hardware Targets:** Engram/PLE fact tables, Blackwell NVFP4 / Basalt, native MTP head, NPU prefill, Apple Metal 4, OctaQuanta/Gauss8D, vision-tower / ChartQA / DocVQA / MathVista (text-only Param2 on Ada `sm_89`).
- **Abliteration / Refusal Surgery:** DiM, MPOA, ARA, SOM, J-Space, Heretic 2.0, OBLITERATUS, Millrace AI (hurts BharatGen/enterprise credibility; zero accuracy/cost win).
- **Policy / Legal Tooling:** TRACE Act (H.R. 11301), FEOC, Model-Weight KYC tooling (clean Apache 2.0 SHA-256 lineage suffices).
- **Premature Go Micro-Optimizations & VC Decks:** `unsafe.String`, `fieldalignment`, false sharing, BCE, mid-stack inlining, `go/ast` slicing (no Go codebase yet); GTM/VC pitch decks (Principle #6: weights beat decks).

### Estimated Watt & Energy-per-Answer Savings (Modeled from Published TDPs — NOT yet wall-meter measured)
- **Peak Power (W) — Hardware Class Shift (biggest Watt win):**
  - `bf16` baseline (`34.30 GiB`) requires **A100-SXM4-40GB** (`~300–400 W` GPU TDP) → `SubToken` fits **1× L4** (`72 W` TDP, **`~228–328 W` / `76–82%` saved**), **RTX 4050 Laptop** (`~37–45 W` inferred/observed load, **`~255–355 W` / `85–90%` saved**), and **Phase 4 Phone SoC** (`~5–8 W`, **`~292–395 W` / `97–98%` saved**).
- **Energy per Answer (`J = W × s`) — Compounding Multipliers (observed `tok/s` & tokens, modeled `W`):**
  - **On L4 (`72 W` TDP):** `Q4_K_M_clean` (`351` tok @ `121.1 tok/s`) ≈ **`209 J`** (`0.058 Wh`/ans) → Gate 0+1 + Crown Jewel #1 (`~136` tok @ `~130 tok/s`) ≈ **`75 J`** (**`~2.8×` / `-64%`**) → + Crown Jewel #2 (`1.8–2.5×` draft speedup) ≈ **`30–42 J`** (**`~5.0–7.0×` / `-80% to -86%`** vs `Q4_K_M_clean`).
  - **On Local RTX 4050 (`~37–45 W` load):** `q4_0` KV (`+20.6%` tok/s, *observed*) cuts **`-17%`**, thinking cut (`351 → ~136` tok) cuts **`-61%`**, Crown Jewel #2 (`1.8–2.5×`) cuts **`-44% to -60%`** → **`~5.6× to 7.8×` (`-82% to -87%`) less energy per answer** on the exact same laptop!
  - **End-to-End vs. A100 `bf16` (`300–400 W` TDP):** estimated **`~20× to 35×` (`~95–97%`) energy-per-answer reduction** (inferred; Gate 0 & Gate 1 will record real `nvidia-smi` `power.draw` to replace estimates with measured values).

### Standing Operating Rule
- **Ambition ×100 + Ruthless Filter:** Only execute work that moves a headline, publishable needle (accuracy vs. `bf16`, `2–3×` token/cost/energy cut, or sub-8 GB / edge speed). Every multi-hour L4 run requires a 2-hour canary + immutable held-out `tier_F` eval + `AUTO_UNASSIGN = True`.

## Target definition (set 2026-12-28)
Headline target: Param2 running comfortably on mainstream smartphones and an 8 GB laptop, within 1 point of bf16 (aggregate), per-language reported separately.
"Comfortable" is pre-registered as, all measured on real devices:
- Peak resident memory <= ~4.5 GB (8 GB laptop leaves ~3 GB for OS and apps; 8-12 GB phones typically allow an app roughly half of RAM).
- Decode >= 8 tok/s sustained, TTFT <= 5 s for a 512-token prompt, no throttling collapse over a 5-minute run.
- Context 4-8k on phones (KV ~0.35-0.7 GB fp16 at 4-8k tokens; halve with 8-bit KV), 32k on laptop where memory allows.
Estimated memory budget (to test, not a result): always-resident part (attention, dense layer, shared experts, embeddings) ~0.7-1.0 GB at ~4.5 bpw; hot-expert cache ~2.5-3 GB at ~2.5 bpw (roughly half of the 1,280 experts across 20 layers); KV + runtime ~0.5-1 GB. Cold experts stream from flash (phone UFS ~2-4 GB/s, laptop NVMe). Rough sanity check: ~3.9 MB per expert at 2.5 bpw, 120 expert reads per token; at 70% cache hit that is ~140 MB/token from flash, so a flash-bound ceiling of order 10+ tok/s. This depends on real hit rates, unmeasured.
Gates (stop and reassess if a gate fails):
- G1: 8 GB laptop, bound met, resident <= 4.5 GB.
- G2: one phone class (Android first via llama.cpp; iOS later), same bound.
- G3: token cut (Rung 3) brings answer latency to a usable level on the phone.

## Credit discipline (set 2026-12-28)
Rule: no training and no big Colab runs until the free tweaks plateau. Training ideas (expert splitting, scale/adapter recovery) are parked behind a single go/no-go decision after Step 4.
GPU constraint (revised 2026-12-28): one time-boxed A100 session is allowed, for baselines only. Everything after it runs on L4 (24 GB) or smaller (T4 16 GB). No second A100 session without an explicit decision recorded here.
A100 baseline session must capture everything that needs true bf16, so it never has to be repeated:
- bf16 results on the official benchmarks (thinking off as in the model card; plus a thinking-on slice for token statistics), per-sample JSONL logs per the logging spec.
- Router activation statistics per layer, per expert, per language (and code/math), saved to disk.
- Reference outputs for later proxy validation: per-sample answers and top-k logits on a fixed calibration set (size small enough to store, e.g. ~1-2M tokens), also usable as a distillation target if training is ever approved.
- Reference-model validation data: the same per-sample items run on the L4 proxy later are compared against these logs.
- Session hygiene: scripts pre-tested locally on a tiny model, pinned versions, HF gate accepted, outputs written incrementally to Drive, hard time budget, record units used in `CREDITS.md`.
Consequences for the L4 phase (no A100):
- bf16 (32 GB) does not fit an L4. After the baseline session the bf16 numbers are the reference; L4 runs compare quantized variants against them (and against an FP8 or Q8_0 L4 proxy where useful, validated against the stored bf16 logs).
- Reference-model options on L4: (a) FP8 weights (~17 GB; Ada supports FP8; verify serving support for `param2moe`), (b) Q8_0 GGUF (~17-18 GB) via llama.cpp, (c) bf16 with offload to system RAM (very slow, small slices only).
- Calibration needing activations (imatrix, any reconstruction) uses a layer-by-layer pipeline: weights in CPU RAM, one layer on the GPU at a time.
- T4 (compute capability 7.5) has no native bf16 or FP8 and fp16 may overflow for a bf16-trained model: T4 for quantized GGUF runs only.
- Rough budget (verify rates): L4 about 5 units/hour (~200 units is on the order of 40 L4-hours); A100 is roughly 2x or more per hour than L4 per hour, so keep its session short.
Order of work, cheapest first:
1. Free, local: naming rules; community GGUF on the laptop (tok/s, resident memory); read configs and tokenizer; token-fertility script per language.
2. Free, local or one short Colab session: Indic-calibrated importance matrix (imatrix) vs English-calibrated, per-tensor quant-type mixes (attention and shared experts higher bits, routed experts lower) via llama.cpp quantize options. Zero training. Each variant is one iteration.
3. Token cut (Rung 3): thinking caps, prompt and decoding controls. Zero training, mostly local small-slice evals.
4. One time-boxed A100 session for baselines only (see GPU constraint above for exactly what it must capture), then the L4 for everything else. Plan the A100 session fully offline first; pre-write and test scripts locally on a tiny model so no credits go to debugging.
5. Go/no-go checkpoint: if Steps 2-3 reach the target bound and memory without training, stop here. Otherwise choose at most one training tweak (scale/rounding recovery or router-only distillation) sized to the remaining credits.
Credit tracking: log credits used per session in `CREDITS.md` (session purpose, GPU, hours, outcome). Verify current Colab unit rates before each session; rates change.

Hardware split (local first, Colab replicates):
- Same config-driven scripts everywhere; a run is defined by a config file and runs unchanged on laptop and Colab. Local runs use a small fixed slice (`--limit`) to prove the pipeline; Colab runs the full benchmark with identical configs.
- Accuracy and token-count evals: Colab (batched serving is far faster than the laptop, which has 6 GB VRAM and must offload experts to RAM). Quantized GGUF evals fit a 16 GB T4 or 24 GB L4 fully on GPU, which should cost far fewer units per hour than an A100 (verify rates); reserve the A100/80 GB-class GPU for bf16 baseline and router profiling only.
- Speed and memory metrics (tok/s, TTFT, resident memory, thermals): measure only on the target devices (this laptop now, phone later). Never report Colab GPU speed as edge performance.
- Cross-hardware accuracy can differ slightly (batch non-determinism); treat differences inside the CI as noise, and log hardware in every run.
- CPU-only jobs (e.g., llama.cpp quantize) should run locally or on a non-GPU runtime to avoid burning units (verify what a CPU runtime costs).
- Colab sessions are ephemeral: download weights from Hugging Face at start (should take minutes), write outputs to Drive incrementally, assume disconnects.
Local evals have wider confidence intervals (small slices, slow decode); report them as such and use Colab only for the final full-benchmark numbers.

## Rung 4: Edge demo
- Stack the best settings (weights, tiering, 8-bit KV cache, optional drafter). Order: 8 GB laptop (G1), then phone (G2).
- Report resident memory, tok/s, TTFT, energy and thermals where measurable. Offline, live video.

## Rung 5: Write-up and release
- Single report scored on Param's own benchmarks, every lever isolated and then stacked, with the frontier chart.
- Share with BharatGen and Sarvam before publishing; tag them on release.

## Experiment logging spec (mandatory for every run)
Per sample (JSONL): run_id, iteration tag, model, quant/config hash, language, task, sample_id, prompt tokens, thinking tokens, answer tokens, total output tokens, TTFT, total latency, correct (bool), raw output, seed.
Per run (JSON): git commit, library versions, hardware (GPU/CPU, RAM), runtime args, temperature/top_p, decoding config, resident memory peak, tok/s, power/thermal if available, benchmark version.
Derived tables (generated, not hand-edited):
- Tokens per word (fertility) per language and tokenizer.
- Tokens and cost per task per language (token tax vs English).
- Rupees per correct answer under several explicit price assumptions: amortized local hardware + power, cloud GPU hourly rate, API price comparator. Prices stored as inputs.
- Accuracy with 95% CIs per language slice; flag slices too small for the claimed difference.
- Frontier chart across iterations.
Cross-model comparisons use cost per task, not raw token counts (tokenizers differ).

## Kill and pivot criteria (set before results)
- Rung 2: if router skew across languages is negligible, drop expert pruning, keep mixed precision.
- Any lever: if accuracy loss exceeds the pre-registered bound with no compensating gain, drop it.
- If a quantization tool does not support `param2moe` without heavy patching, prefer llama.cpp-native quant types first and revisit.
- If quality collapses below ~3 bpw on experts at the accuracy bound, stop pushing bits and shift effort to pruning, tiering and tokens.

## Decisions and open questions
1. DECIDED (2026-12-28): pre-registered accuracy bound = within 1 point of bf16 on the aggregate benchmark score, per-language results reported separately.
2. Second model (Sarvam MoE or other, size and license to verify): decide later.
3. Target devices for Rung 4: see estimate below; confirm by measurement.
   - Estimated floor for today's community Q4_K_M (10.54 GB file, ~1.45 GB read per token): a machine with ~12 GB of free memory, 16 GB comfortable. Rough speed = memory bandwidth / 1.45 GB, so dual-channel DDR4 laptop ~10-18 tok/s, single-channel or LPDDR ~5-10, Raspberry Pi 5 16 GB ~2-4 (all unmeasured estimates).
4. DECIDED/VERIFIED (2026-12-29): `SubToken-...` naming complies with BharatGen rules (never start a release name with `BharatGen`/`Param`/`Patram`/`Shrutam`/`Sooktam`).


## Next Project Queue (After Param2 Phase 3 Release): `SubToken-Patram1.5-7B` (v2)
- **Target:** `bharatgenai/Patram1.5-7B` (Apache 2.0, released Nov 26, 2026: Olmo-3-7B + SigLIP2 vision encoder + OCR 3.0 + abstention; `sha: 02bef1fe...`). Fits **1× L4 (`22.5 GiB`)** in native `bf16` — zero A100 needed. Naming complies with `bharatgen.com/licence/#names` (`SubToken-Patram1.5-7B-...`).
- **Two-part execution plan (both approved 2026-12-29):**
  1. **Path A (PyTorch on 1× L4):** Exact `bf16` Indic OCR baseline (`CER/WER`, table JSON, `J/page`, `₹/1,000 pages`), **Modality-Split Precision** (16-bit untouched SigLIP2 + `Q8_0`/`Q6_K` projector + compressed Olmo-3-7B), and **dynamic resolution / visual-token pruning** (`2–4×` fewer image tokens).
  2. **Path B (`llama.cpp` `GGUF + mmproj`):** First public **`SubToken-Patram1.5-7B-*.gguf` + `mmproj-patram1.5-7b-f16.gguf`** pair for offline edge OCR on 6–8 GB laptops (`~4.5–5.5 GB` VRAM).
