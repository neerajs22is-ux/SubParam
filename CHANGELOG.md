# Changelog

Append-only log of substantive turns. Rotate older entries verbatim to `docs/archive/changelog-YYYY-MM.md` once this file exceeds ~300 lines.

## 2026-12-29 — Workspace initialized via `/prime`
- **Goal:** Add stack-agnostic project memory and shift-left guardrails before running `iter_00_baseline` Steps 1–3.
- **Files created:** `AGENTS.md`, `CLAUDE.md`, `PROGRESS.md`, `CHANGELOG.md`, `docs/decisions/README.md`, `docs/archive/README.md`, `.agents/skills/shift-left-correction/SKILL.md`, `.agents/skills/archive-and-freshness/SKILL.md`.
- **Verification:** Existing files (`PLAN.md`, `BENCHMARKS.md`, `PHASE0_FINDINGS.md`, `evals/`, `scripts/`, `models/`) left untouched.

## 2026-12-29 — `iter_00_baseline` Steps 1–3 (bench sweep, smoke test, fertility)
- **Goal:** Establish local RTX 4050 6 GB / 15.7 GB RAM baseline speed/VRAM/RAM/thermals, verify smoke prompts and `--reasoning off`, and measure Indic tokenizer fertility across all 8,837 items in `evals/tier_F.jsonl`.
- **Files created:** `scripts/run_local_bench.py`, `scripts/run_smoke_and_fertility.py`, `results/iter_00_bench.{json,md}`, `results/iter_00_smoke.json`, `results/iter_00_fertility.{json,md}`, `results/iter_00_server.log`.
- **Files updated:** `PROGRESS.md`, `CHANGELOG.md`.
- **Checks & observed results:**
  - `python -m py_compile scripts/run_local_bench.py scripts/run_smoke_and_fertility.py` → `py_compile: PASS`
  - `run_local_bench.py` (1m 09s, rc=0): `-ncmoe 12` best (`pp512=471.53 ± 37.50`, `tg128=51.06 ± 2.65`, `peak_vram=5419.0 MiB`, `peak_ram=9847 MiB`, `peak_temp=80.0 C`). `-ncmoe 20`: `pp512=270.21`, `tg128=36.12`, `peak_vram=1703.0 MiB`, `peak_temp=67.0 C`.
  - `run_smoke_and_fertility.py --ncmoe 12` (34s, rc=0):
    - Smoke: `en` and `en_arith` hit `finish=length` at 256 tokens inside `<think>` ("Trap Detection Loop"); `hi` and `kn` emitted `<|THINK|>...</|THINK|>` then correct answers; `ta` degenerated to `"<சந்தி>\n"` (6 tokens, `finish=stop`). `reasoning_content` was empty in all 5 (`--reasoning off` did not suppress thinking tags).
    - Fertility: 8,837 items tokenized in `7.2s`. `en=1.4921`, `hi=1.4887` (`0.998×`), `ml=2.9356` (`1.967×`), `kn=2.7783` (`1.862×`), `te=2.6383` (`1.768×`), `ta=2.6292` (`1.762×`), `ta_roman=3.7473` (`2.511×`), `kn_roman=3.4945` (`2.342×`).
  - Orphan check: `Get-Process llama-server` returned empty.

## 2026-12-29 — Shift-left fix: Param2 chat-template, stop-token & Tamil degeneration
- **Failure class:** Chat-template and stop-token contract mismatch (no `enable_thinking` branch in upstream `chat_template.jinja`, missing system prompt, missing explicit stop tokens, `special_eos_id` absent from `special_eog_ids` in community GGUF).
- **Root cause & 7-layer audit:**
  1. Requirements: `--reasoning off` was expected to suppress thinking; Param2's upstream template had no hook for it.
  2. Contracts/schemas: added `enable_thinking is false` → `<think>\n</think>\n` prefill and explicit `STOP_TOKENS = ["<<|EOS|>>", "<|im_end|>", "<|im_start|>"]` + system message.
  3. Hidden siblings: noted for future Tier L/P/F generative eval runners and Rung 1 custom GGUF export (`special_eos_id` / empty token 8016 remain in the community GGUF binary, mitigated at runtime by `STOP_TOKENS`).
  4. Runtime flags: added `--chat-template-file configs/param2_chat_template.jinja` and `--no-reasoning-preserve`.
- **Files created/updated:** `configs/param2_chat_template.jinja`, `scripts/run_smoke_and_fertility.py` (`--smoke-only`, assertions), `results/iter_00_smoke_fixed.json`, `results/iter_00_server_fixed.log`, `PROGRESS.md`, `CHANGELOG.md`.
- **Checks (verbatim outcomes):**
  - `python -m py_compile c:\SubToken\scripts\run_smoke_and_fertility.py` → `py_compile: PASS`
  - `python c:\SubToken\scripts\run_smoke_and_fertility.py --ncmoe 12 --smoke-only` → exit 1 (4/5 passed + expected arithmetic miss with thinking OFF):
    - `en`: `finish=stop pt=35 ct=44 lat=5.578s think_leak=False` (was `length`, 256 tok, leak)
    - `hi`: `finish=stop pt=49 ct=26 lat=1.375s think_leak=False` (was 98 tok, leak)
    - `kn`: `finish=stop pt=43 ct=13 lat=0.437s think_leak=False` (was 51 tok, leak)
    - `ta`: `finish=stop pt=43 ct=7 lat=0.328s think_leak=False` → `சென்னை.` (was `"<சந்தி>\n"`)
    - `en_arith`: `finish=stop pt=37 ct=22 lat=0.75s think_leak=False` → `421` (expected `427`; was `length`, 256 tok, computed `427` inside `<think>`)
  - Orphan check: no `llama-server` process running.

## 2026-12-29 — `iter_00_baseline` eval runner (`scripts/run_eval.py`), tracer, and full Tier L run
- **Goal:** Build reusable stdlib-only eval runner with mandatory per-sample JSONL logging, validate on 24-item tracer, and capture full 910-item `tier_L.jsonl` baseline (`Q4_K_M`, `-ncmoe 12`).
- **Design note:** `llama-server` build 13747 does not return prompt-token logprobs (`/v1/completions` and `/completion` ignore `echo`/`logits_all`). Used deterministic 1-shot next-token logprob scoring (`mcq_1shot_logprob`, `n_predict: 1, n_probs: 64`), explicitly labeled so it is never confused with `lm-eval` continuation logprobs.
- **Files created:** `scripts/run_eval.py`, `results/iter_00_tracer_{samples.jsonl,summary.json,summary.md,server.log}`, `results/iter_00_tier_L_{samples.jsonl,summary.json,summary.md,server.log}`.
- **Files updated:** `PROGRESS.md`, `CHANGELOG.md`.
- **Verification (verbatim outcomes):**
  - `python -m py_compile c:\SubToken\scripts\run_eval.py` → `py_compile: PASS`
  - `ruff check c:\SubToken\scripts\run_eval.py` → `All checks passed!`
  - Tracer (`--limit-per-task 2`, 24 items, 67.5s, rc=0): `MCQ=16, items_with_missing_choice=0 (0.0%)`; `gsm8k_indic` split `309/26` and `208/95` think/ans tokens.
  - Full Tier L (`iter_00_tier_L`, 910 items, 1328.0s / 22m 09s, rc=0): `Lines: 910, Unique sample_ids: 910`, `summary.json=7710B, summary.md=3155B`, `VERIFY: PASS`, 0 orphan `llama-server` processes.
  - Key Tier L numbers: Layer A macro `51.33%`; `indic_boolq` `81.0%` (27 missing lbl), `triviaqa_indic_mcq` `70.0%`, `sanskriti` `69.0%`, `triviaqa_en` `60.0%`, `winogrande` `50.0%`, `mmlu_hi` `49.0%`, `arc_challenge_indic` `47.0%` (8 missing lbl), `truthfulqa_mc1` `38.0%`, `hellaswag_hi` `26.0%`, `ifeval_lite` `23.3%`; Layer B `gsm8k_indic` `80.0%` (87.0% thinking, 289.0/43.3 tok), `gsm8k_indic_roman` `40.0%` (86.9% thinking, 275.9/41.7 tok, 143.9 vs 109.4 prompt tok). Cost/correct (illustrative): laptop `₹0.00606`, Colab L4 `₹0.03409`, Cloud API `₹0.01552`. GPU: peak VRAM `5581.0 MiB`, temp `54.0/90.0 C`, avg power `37.19 W`.

## 2026-12-29 — Phase 0 complete: 11/11 suite (`logiqa` + `when2call`) & A100 Colab prep package
- **Goal:** Finish the last 2 missing suite tasks (`logiqa`, `when2call`) and build + locally dry-run the single all-in-one A100 bf16 session package (0 Colab credits spent).
- **Files created:** `colab/a100_baseline_session.py`, `colab/README_A100.md`, `CREDITS.md`, `results/dry_run_a100/*`.
- **Files updated:** `scripts/build_frozen_suite.py`, `evals/{tier_F,tier_P,tier_L}.jsonl`, `evals/suite_summary.json`, `PROGRESS.md`, `CHANGELOG.md`.
- **Checks (verbatim outcomes):**
  - `python -m py_compile c:\SubToken\scripts\build_frozen_suite.py c:\SubToken\colab\a100_baseline_session.py` → `py_compile: PASS`
  - `ruff check c:\SubToken\colab\a100_baseline_session.py` → `All checks passed!`
  - Suite rebuild (`build_frozen_suite.py`, 3m 15s, rc=0): `F=9788` (`5a417b44d1dc`), `P=3140` (`b3582a753af8`), `L=1040` (`f8d8f7441557`); `logiqa` F=651 (`hails/agieval-logiqa-en`), `when2call` F=300 (`bgen-custom-tasks`). Integrity: `SUITE VERIFY PASS | F=9788 P=3140 L=1040`.
  - A100 dry-run (`--dry-run --limit-per-task 2 --calib-limit 10`, CPU, `torch 2.14.0+cpu`, rc=0): Phase 1 `28/28 (0.2s)`, Phase 2 hooked 2 `Param2MoEGate` layers across 7 groups (`router_stats.json`, `router_report.md`), Phase 3 saved `teacher_calib_top16.pt (10 rows)`. Resume test: `resume_skip=28 todo=0`. All 7 output files verified non-empty.

## 2026-12-29 — Colab zero-waste setup verified on free CPU
- **Goal:** Stage `SubToken_A100_Baseline.ipynb`, verify Drive files and `HF_TOKEN` secret on free CPU before spending any GPU compute units.
- **Files created/updated:** `colab/SubToken_A100_Baseline.ipynb`, `CREDITS.md` (Account 1: `200` units, Google AI Pro, CPU `~0.08/hr`, A100 enabled / H100 disabled), `PROGRESS.md`, `CHANGELOG.md`.
- **Verified in Colab UI (`colab.research.google.com`):**
  - `HF_TOKEN` secret present (masked) with **Notebook access ON**.
  - Cell 1 PASS (`[2] · 13s`): `a100_baseline_session.py (0.02 MB)` and `tier_F.jsonl (12.69 MB, 9788 lines)` found in `/content/drive/MyDrive/SubToken/`.
  - Runtime remains **CPU** (`0` paid GPU units burned). Cells 2–4 unexecuted.

## 2026-12-29 — Batched Phase 1 upgrade in `colab/a100_baseline_session.py`
- **Goal:** Avoid burning ~25–65 A100 compute units on an unbatched `batch_size=1` Python loop over `tier_F.jsonl` (`31,918` MCQ passes + `1,020` generations).
- **Changes:** Added right-padded `score_continuations_batch` (`--mcq-batch-size 24`) and left-padded `generate_batch` (`--gen-batch-size 16`) grouped by `(max_new_tokens, enable_thinking)`.
- **Verification (verbatim):**
  - `python -m py_compile c:\SubToken\colab\a100_baseline_session.py` → `py_compile: PASS`
  - `ruff check c:\SubToken\colab\a100_baseline_session.py` → `All checks passed!`
  - Batched vs unbatched equivalence check: `EQUIV CHECK: max_diff=7.63e-06 (PASS=True)`
  - Full 3-phase `--dry-run` (`28` items): `mcq 20/20 (0.1s)`, `gen 8/8 (0.2s)`, Phase 2 hooked `2` layers, Phase 3 saved `10` rows → `results/dry_run_a100_batched`.
- **Action needed:** Replace `MyDrive/SubToken/a100_baseline_session.py` with the updated local copy before running Cells 2–4 on A100.

## 2026-12-29 — Pre-A100 7-layer shift-left audit
- **Failure classes caught before spending any A100 credits:**
  1. **OOM risk on `when2call`:** `tier_F.jsonl` audit revealed `when2call` prompts reach `8,919` chars (`p99 = 8,066` chars ≈ 2–3k tokens). Fixed with dynamic token-budget batching (`max_batch_tokens=16384`) inside `score_continuations_batch`.
  2. **Wasted KV-cache VRAM in Phases 1–3:** added `use_cache=False` to batched MCQ, router profiling, and teacher logit forward passes (and `**_kw` on `MockCausalLM.forward`).
  3. **Lost traceback on auto-disconnect:** Cell 4 in `SubToken_A100_Baseline.ipynb` now streams stdout/stderr to `/content/drive/MyDrive/SubToken/a100_baseline/run.log` before `finally: runtime.unassign()`.
- **Verified clean (no bugs):** `Param2MoEGate.forward` returns `(topk_idx, topk_weight, logits)` (checked lines 331–346 of `modeling_param2moe.py`); `0` MCQ missing targets; `0/420` GSM8K items lacking `####`.
- **Checks (verbatim):** `py_compile: PASS`, `ruff check`: `All checks passed!`, `IPYNB JSON VALID: 5 cells`, `EQUIV+BUDGET CHECK: max_diff=0.00e+00 (PASS=True)`, dry-run `mcq 20/20 (0.0s)`, `gen 8/8 (0.1s)`.

## 2026-12-29 — Second shift-left audit (deep `modeling_param2moe.py` & `generation_config.json` check)
- **Additional failure classes caught and fixed in `colab/a100_baseline_session.py`:**
  1. **EOS stop-token mismatch (`<|im_end|>` vs `<<|EOS|>>`):** `generation_config.json` sets `eos_token_id=3` (`<<|EOS|>>`), while `chat_template.jinja` terminates turns with `<|im_end|>`. Added `get_eos_ids()` to stop generation and truncate tails on **both** `<<|EOS|>>` and `<|im_end|>` (prevents runaway 512-token generations burning 5–10× extra A100 compute).
  2. **Phase order & missing `--resume` guards for Phases 2/3:** Reordered execution to **Phase 2 (router) → Phase 3 (teacher logits) → Phase 1 (full bf16 eval)** and added `--resume` skip guards (`router_stats.json`, `teacher_calib_top16.pt`), locking the fast ~3-min bf16-only artifacts to Drive before Phase 1 begins.
  3. **Silent skip on 0 hooked `Param2MoEGate` layers:** Changed warning to `RuntimeError` (fail closed).
  4. **Left-padding & KV-cache safety:** Set `tokenizer.padding_side = "left"` and added `--no-gen-cache` escape hatch (confirmed `Param2MoE` supports PyTorch native `sdpa`, so no `flash_attn` build is needed on Colab).
- **Checks (verbatim):** `py_compile: PASS`, `ruff check`: `All checks passed!`, fresh dry-run ran Phase 2 → Phase 3 → Phase 1 (`0.1s`), `--resume` skipped all 3 phases cleanly (`router_stats.json` skipped, `teacher_calib_top16.pt` skipped, `resume_skip=28 todo=0`).

## 2026-12-29 — A100 sanity PASS & full `tier_F` Cell 4 launched (Option A)
- **GPU & rate verified:** `NVIDIA A100-SXM4-40GB` (`39.5 GB` VRAM), **`9.59 units/hr`**.
- **Sanity OOM fix:** First Cell 3 run hooked all `20` `Param2MoEGate` layers and completed Phases 2 & 3, then OOMed in Phase 1 (`logits = logits.float()`, `vocab=128008`, `max_batch_tokens=16384` requested `7.50 GiB` with only `6.5 GB` free). Patched both locally and in Colab to `max_batch_tokens=1536`, `batch=4`, `expandable_segments:True`.
- **Sanity re-run (`a100_sanity`, `--resume`):** PASS, 0 OOM, peak `34.7 / 40.0 GB` VRAM, `199.18` units left. Early router stats (`N=5/lang`): `mean_entropy=0.9197`, **`hi_vs_en` top-16 Jaccard `0.3153`**, `domain:math_vs_en` `0.3222`, cold experts/layer `[0,3,2,1,0,1,3,2,9,9,11,11,9,5,2,4,8,10,6,16]`.
- **Cell 4 launched (Option A, full `tier_F.jsonl` 9,788 items):** loaded cached shards in `11s`, `33.0 / 40.0 GB` VRAM, `198.38` units left at `1m 1s`; verified Phase 2 cleanly running (`bn` 60, `bn_roman` 30, `domain:cultural` 60) with `run.log` tee and `AUTO_UNASSIGN = True`.
- **Files updated:** `colab/a100_baseline_session.py`, `CREDITS.md`, `PROGRESS.md`, `CHANGELOG.md`.

## 2026-12-29 — Single A100 bf16 baseline session COMPLETE (`✓ 1:12 PM`)
- **Status:** Finished cleanly and auto-unassigned (`AUTO_UNASSIGN = True`: `0 active sessions`, `Usage rate: approximately 0 per hour`, 0 error indicators).
- **Compute ledger:** `200.00 → 173.61` (**`26.39` units total** including sanity + full `tier_F.jsonl` 9,788 items + Phase 2 router 60/group + Phase 3 300 teacher logits). Account 1 has `173.61` left (+ `~200` on Account 2 = `~373.6` remaining for L4/T4).
- **Confirmed milestones:** Phase 2 DONE (`mean_entropy=0.915`), Phase 3 DONE (`teacher_calib_top16.pt`, 300 rows), Phase 1 MCQ `8,768/8,768 (2,134.9s / 35.6m)`, Phase 1 Gen finished `1:12 PM`.
- **Next:** Download `MyDrive/SubToken/a100_baseline/` into `c:\SubToken\results\a100_baseline\` to inspect `bf16_summary.md`, `router_report.md`, and `run.log`.

## 2026-12-29 — A100 baseline results verified locally (`results/a100_baseline/`)
- **Integrity:** `bf16_samples.jsonl` has **`9,788/9,788` unique IDs**; all 8 files present (`bf16_summary.{json,md}`, `router_stats.json`, `router_report.md`, `teacher_calib_top16.pt`, `teacher_calib_index.jsonl`, `run.log`).
- **Key bf16 scores:** `winogrande 68.7%` (`+0.7 pt` vs HF card `67.96%`), `indic_boolq 79.8%`, `triviaqa_indic_mcq 72.3%`, `sanskriti 71.4%` (`acc_norm 72.3%`), `hellaswag_hi 46.3%` (`acc_norm 53.8%`), `mmlu_hi 46.1%`, `arc_challenge_indic 32.4%` (`acc_norm 33.8%` — aligns with `bharatgen.com`'s `36.37%`, not HF card `90.1%`), `logiqa 28.6%`, `truthfulqa_mc1 26.3%`, `when2call 34.0%`, `gsm8k_indic 35.7%` (`73.3%` thinking), `gsm8k_indic_roman 21.7%` (`68.8%` thinking).
- **Notable observations:** `triviaqa_en` (`23.7%`) emitted `# Understanding the request` prose despite `<think>\n</think>\n` prefill and hit `max_new_tokens=48`. `ifeval` (`0.0%`) is a placeholder (raw outputs saved, grading pending).
- **Rung 2 breakthrough (`router_report.md`):** `hi_vs_en` top-16 Jaccard **`0.3372`**, `kn_vs_en` **`0.3361`**, `ta_vs_en` **`0.3266`**, `domain:math_vs_en` **`0.2623`**, vs Indic-Indic `kn_vs_hi` **`0.6913`** and `ta_vs_hi` **`0.5942`**. **`195 / 1,280` (`15.2%`)** routed experts carry `< 0.5%` Indic traffic (up to `21/64` = `33%` in Layer 20). **Rung 2 decision: GO** (language-aware mixed precision & pruning).

## 2026-12-29 — `iter_01` idempotent CPU-only pipeline (schema-validated)
- **Goal:** Quantify routing entropy, cross-lingual expert affinity, cold-tail overlap, and mixed-precision Pareto tiers (zero hard pruning); build stratified multi-script Indic `imatrix` corpus; deterministically grade all 300 saved bf16 IFEval outputs (`prompt_level_strict` & `inst_level_strict`).
- **Files created:** `scripts/iter_01/{__init__.py,schemas.py,router_pareto.py,build_imatrix_corpus.py,grade_ifeval.py}`, `scripts/iter_01_pipeline.py`, `scripts/tests/test_iter_01_pipeline.py`, `results/iter_01/{router_pareto.json,router_pareto.md,indic_imatrix_corpus.txt,imatrix_manifest.json,ifeval_strict.json,ifeval_strict.md,artifact_checksums.json}`.
- **Files updated:** `PROGRESS.md`, `CHANGELOG.md`.
- **Checks (verbatim):**
  - `ruff check --fix` → `Found 6 errors (6 fixed, 0 remaining).`
  - `python -m py_compile ...` (all 7 files) → `py_compile: PASS`
  - `python -m unittest discover -s c:\SubToken\scripts\tests -v` → `Ran 8 tests in 1.073s` / `OK`
  - Double-run idempotency check → `IDEMPOTENCY CHECK: BYTE-IDENTICAL PASS`
- **Key observed results:**
  - Router Pareto: Indic↔Indic Jaccard **`0.65`** vs Indic↔EN **`0.2977`** (**`2.183×`** separation); cold-tail `<0.5%` Indic share = **`202/1280` (`15.78%`)**, `26` English-hot; tiers `T0_HOT=188`, `T1_WARM=572`, `T2_COOL=297`, `T3_COLD=223`; pre-cliff frontier `P0 10.64 GB` → `P1 9.07 GB` → `P2 7.59 GB` → `P3 6.95 GB (4.96 GB hot)` → `P4 5.98 GB (4.29 GB hot)`, all with `hard_pruned_experts=0`.
  - Indic `imatrix` corpus: `580` NFC deduplicated blocks, `36,459` words, `451,258` bytes (`sha256: 510b51167530...`).
  - IFEval strict (`0` unimplemented / 25 constraint types, 452 constraints): **`prompt_level_strict = 33.67%` (`101/300`, CI `[28.56, 39.19]`, `-0.38 pt` vs HF card `34.05%`)**, **`inst_level_strict = 46.90%` (`212/452`, CI `[42.35, 51.51]`)**.

## 2026-12-29 — Hardened Plan v2 Phase 1 (`iter_01` Stage 4, QuantFactory notebook, local KV bench)
- **CLI catches before coding (`C:\tools\llama-cpp\` build `13747` / `6a1e889f7`):**
  - `llama-quantize.exe` rejects `IQ3_XS`, `IQ3_M`, `IQ2_M` as tensor-level `ggml_type`s (`parse_ggml_type: invalid ggml_type`) — replaced with verified accepted types (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`).
  - `--tensor-type-file` uses regex substring matching (`output.weight=Q6_K` matched `attn_output.weight`) — emitted anchored exact regexes `^<re.escape(name)>$=<GGML_TYPE>`.
  - `llama-bench.exe` uses `-lm auto|none` (not `--mmap 0`); `llama-imatrix.exe` defaults `--output-format gguf`.
- **Files created/updated:** `PLAN.md` (Hardened Plan v2 + generic `Phase 3.5: LoRA turbochargers`), `scripts/iter_01/{schemas.py,build_imatrix_corpus.py,tensor_type_gen.py}`, `scripts/iter_01_pipeline.py`, `scripts/tests/test_iter_01_pipeline.py`, `colab/SubToken_L4_QuantFactory.ipynb`, `scripts/iter_02_local_kv_bench.py`, `results/iter_01/{en_imatrix_corpus.txt,imatrix_manifest.json,tensor_types_P1..4.txt,tensor_type_manifest.json,tensor_type_summary.md,artifact_checksums.json}`, `results/iter_02_local_kv_bench.{json,md}`, `PROGRESS.md`, `CHANGELOG.md`. (`configs/quant_recipes/` left untouched as legacy.)
- **Checks (verbatim outcomes):**
  - `ruff check ...` (6 Python files) → `All checks passed!`, `RUFF_RC=0`
  - `python -m py_compile ...` (6 Python files) → `PY_COMPILE: PASS`
  - Notebook validator → `IPYNB VALID: nbformat=4 cells=6 all code cells ast.parse PASS`
  - `python -m unittest discover -s c:\SubToken\scripts\tests -v` → `Ran 10 tests in 1.762s` / `OK`
  - Double-run `iter_01_pipeline.py` (13 artifacts, LF endings) → `IDEMPOTENCY CHECK: BYTE-IDENTICAL PASS`; `indic=580 blocks / 451258 B` (`510b51167530...`), `en=553 blocks / 436431 B` (`f8c7d9d12692...`, `ratio=0.9671`); `DENSE_GUARD=4 MODERATE=10 SPARSE_COLD=6` (note `blk.20` edge-guarded despite `cold=19`; `blk.17` has `cold=9`).
  - `llama-quantize.exe --dry-run --allow-requantize --tensor-type-file ... Q8_0` → `P1/P2/P3/P4: rc=0 manual_overrides=167 invalid_or_err=0` (against `Q4_K_M`: `123/145/163/167`, matching unchanged `Q4_K` tensors).
- **Local KV-cache & load-mode bench (`results/iter_02_local_kv_bench.{json,md}`, `Q4_K_M`, `-ngl 99 -ncmoe 12 -p 512 -n 128 -r 2`):**
  - `f16_lm_auto`: `rc=0 pp512=439.80 ± 32.29 tg128=40.05 ± 5.22 peak_vram=5629.0MiB peak_ram=8669.7MiB peak_temp=80.0C elapsed=26.09s`
  - `q8_0_lm_auto`: `rc=0 pp512=386.89 ± 64.11 tg128=40.04 ± 0.86 peak_vram=5630.0MiB peak_ram=8316.6MiB peak_temp=84.0C elapsed=20.94s`
  - `q4_0_lm_auto`: `rc=0 pp512=443.28 ± 38.64 tg128=48.32 ± 1.18 peak_vram=5626.0MiB peak_ram=8172.2MiB peak_temp=86.0C elapsed=21.41s`
  - `q8_0_lm_none`: `rc=3221226505 peak_vram=5608.0MiB peak_ram=5578.3MiB peak_temp=75.0C elapsed=14.64s` (`CUDA error: shared object initialization failed` in `ggml_cuda_mul_mat_q` at `mmq.cu:311`).
  - Orphan check: no `llama-bench` or `llama-server` process running.

## 2026-12-29 — Crazy 7-layer shift-left audit & hardening of `SubToken_L4_QuantFactory.ipynb`
- **Failure classes caught before spending any L4 credits (8 bugs fixed):**
  1. **Missing upstream converter support (BLOCKER):** Verified live against `ggml-org/llama.cpp` `master`: `conversion/__init__.py` still lacks `Param2MoEForCausalLM` (only has `BailingMoeV2ForCausalLM` + `SarvamMoEModel` in `bailingmoe.py`). Created idempotent `scripts/patch_llama_cpp_param2.py` (provenance: `militresearch/Param2-17B-A2.4B-Thinking-GGUF`) adding `Param2MoEForCausalLM` registration, `qwen35` pre-tokenizer fallback, `moe_intermediate_size` (2048) shared-expert fix, defensive `rope_parameters` lookup, `lm_head.weight` tie emission, and `set_vocab` EOG normalization (`<<|EOS|>>` -> `eos_token_id`, `<|im_end|>` -> `eot_token_id`, `TokenType.CONTROL` while preserving `super()`'s token types).
  2. **Colab CPU→L4 VM-wipe trap:** Previous Cell 0 told users to convert on CPU then switch to L4 for Cells 3–5, which wipes `/content/` (`llama.cpp` build + `bf16_param2.gguf`). Fixed workflow: Cell 1 on CPU (Drive verify), switch to L4 **once**, re-run Cell 1, then Cells 2–5 continuously; Cell 2 fails closed if VRAM `< 20 GiB`.
  3. **Cell 3 OOM trap on 24 GB L4:** Bare `-ngl 99` on `34.8 GB` `bf16_param2.gguf` would OOM L4. Fixed to `-ngl 99 -ncmoe 10` for both `llama-imatrix` and `--save-all-logits`.
  4. **Slow CPU `-ngl 0` reference logits:** Moved `/content/bf16_ref.logits` (`--chunks 16`) into Cell 3 with `-ngl 99 -ncmoe 10` while `bf16_param2.gguf` is hot.
  5. **Verified `llama-perplexity --kl-divergence` parser mismatch (BLOCKER):** Local probe (`task-746`, build `13747`) showed signed near-zero KLD (`Mean    KLD:  -0.000001`), `Mean PPL(Q)`, `Mean PPL(base)`, `Maximum KLD`, and `Same top p`. Updated Cell 5 regexes and markdown report columns.
  6. **Colab `/content/` disk pressure (~120 GB peak):** Cell 2 verifies `292` tensors + `output.weight` and deletes `/content/param2_bf16` immediately (~35 GiB freed); Cell 4 checks `>= 55 GiB` free and deletes `/content/bf16_param2.gguf` after all 7 GGUFs + `bf16_ref.logits` verify (`DELETE_BF16_AFTER_QUANT = True`).
  7. **Idle GPU burn on Cells 2–4 errors:** Added `AUTO_UNASSIGN_ON_ERROR = True` + traceback logging to `run.log` in Cells 2–4 (Cell 5 retains `finally: runtime.unassign()`).
  8. **Unparsed KV-cache bench table:** Cell 5 now extracts `pp512_tps` and `tg128_tps` from `llama-bench -o json` into `kv_cache_bench.md`.
- **Additional verified facts (local probes):** `indic_imatrix_corpus.txt` = `78,599` tokens (`153` 512-tok chunks); `en_imatrix_corpus.txt` = `117,836` tokens (`230` 512-tok chunks) — both `>= 128`, so `--chunks 128` feeds exact `65,536` tokens on each side. Self-KLD probe (`task-746`): `Mean KLD: -0.000001 ± 0.000001`, `Same top p: 100.000 ± 0.000 %`.
- **Files created/updated:** `scripts/patch_llama_cpp_param2.py`, `colab/SubToken_L4_QuantFactory.ipynb`, `scripts/tests/test_iter_01_pipeline.py`, `PROGRESS.md`, `CHANGELOG.md`.
- **Checks (verbatim outcomes):**
  - `python -m py_compile c:\SubToken\scripts\patch_llama_cpp_param2.py c:\SubToken\scripts\tests\test_iter_01_pipeline.py` → `PY_COMPILE: PASS`
  - `ruff check c:\SubToken\scripts\patch_llama_cpp_param2.py c:\SubToken\scripts\tests\test_iter_01_pipeline.py` → `All checks passed!`, `RUFF_RC=0`
  - `python -m unittest discover -s c:\SubToken\scripts\tests -v` → `Ran 13 tests in 1.769s` / `OK`, `TEST_RC=0`

## 2026-12-29 — Second-pass shift-left audit & Downloads upload bundle staged
- **Additional bugs/risks caught & fixed before L4 launch (7 fixes):**
  1. **Standalone `chat_template.jinja` leak (HIGH):** Verified `bharatgenai/Param2-17B-A2.4B-Thinking` ships a standalone `chat_template.jinja` on HF; Cell 2 previously updated only `tokenizer_config.json`. Now overwrites both `HF_DIR/chat_template.jinja` and `tokenizer_config.json`, and asserts `'enable_thinking is false'` inside the converted GGUF's `tokenizer.chat_template`.
  2. **PyPI `gguf` version skew:** Switched Cell 2 from `pip install gguf` to `pip install -e /content/llama.cpp/gguf-py` so converter and reader match `llama.cpp` `master`.
  3. **Slow multi-arch CUDA compile:** Added `-DCMAKE_CUDA_ARCHITECTURES=native` to `cmake_args` in Cell 2 (~4× faster L4 build).
  4. **Tight L4 VRAM headroom:** Raised Cell 3 `BF16_NCMOE` from `'10'` to `'12'` (~17 / 22.5 GiB usable VRAM, ~5.5 GiB headroom).
  5. **`P4_ultra_edge` base type:** Switched `P4_ultra_edge` `base_type` from `'IQ2_XS'` to `'Q4_K_M'` (all 167 2D/3D tensors remain explicitly overridden by `tensor_types_P4.txt` with `--imatrix indic_im`).
  6. **Ephemeral `/content/quants/` wipe on `runtime.unassign()`:** Added `COPY_PASSING_TO_DRIVE = True` in Cell 5 to copy `Q4_K_M_clean` + `OK`/`WATCH` `P1`–`P4` GGUFs to `MyDrive/SubToken/l4_quant_factory/quants/` (guarding `>= 5 GiB` Drive free buffer) and record `drive_path` in `kl_cliff_report.json`.
  7. **Staged upload bundle verification:** Verified upstream `gguf_writer.py` `GGUFValue.value` matches `patch_llama_cpp_param2.py` (`kv_data[0][key] = GGUFValue(value=..., type=..., sub_type=...)`) and `bailingmoe.py` imports (`Tensor`, `Iterable`, `gguf`, `ModelBase`).
- **Files updated:** `colab/SubToken_L4_QuantFactory.ipynb`, `scripts/tests/test_iter_01_pipeline.py`, `PROGRESS.md`, `CHANGELOG.md`.
- **Checks (verbatim outcomes):**
  - `python -m py_compile c:\SubToken\scripts\patch_llama_cpp_param2.py c:\SubToken\scripts\tests\test_iter_01_pipeline.py` → `PY_COMPILE: PASS`
  - `ruff check c:\SubToken\scripts\patch_llama_cpp_param2.py c:\SubToken\scripts\tests\test_iter_01_pipeline.py` → `All checks passed!`, `RUFF_RC=0`
  - `python -m unittest discover -s c:\SubToken\scripts\tests -v` → `Ran 13 tests in 1.738s` / `OK`, `TEST_RC=0`
  - Staged bundle `C:\Users\91973\Downloads\SubToken_L4_Upload\` → `BUNDLE_TOTAL=11 ALL_SHA256_MATCH=True`.

## 2026-12-29 — Final-leg shift-left audit (3rd pass) on `SubToken_L4_QuantFactory.ipynb`
- **3 subtle runtime/API issues caught & fixed:**
  1. **Jupyter `.pth` cache risk after `pip install -e gguf-py`:** Added `sys.path.insert(0, str(LLAMA_DIR / 'gguf-py'))` right before `import gguf` in Cell 2 so importing `gguf` in the same kernel never hits `ModuleNotFoundError` (note: harmless `import sys` also landed in Cell 4 from matching import header block).
  2. **Official `ReaderField.contents()` API:** Verified against upstream `gguf-py/gguf/gguf_reader.py` (`ReaderField.contents()`); replaced raw `parts[data[-1]]` indexing with `str(tpl_field.contents())` and `int(f.contents())` in Cell 2.
  3. **Cell 5 error traceback loss before `runtime.unassign()`:** Added `except Exception:` writing `[CELL5_ERROR]` + `traceback.format_exc()` to `run.log` before `finally: runtime.unassign()`.
- **Verified upstream `add_token_types`:** matches `patch_llama_cpp_param2.py` (`add_array(Keys.Tokenizer.TOKEN_TYPE, types)`).
- **Checks (verbatim outcomes):**
  - `ruff check c:\SubToken\scripts\patch_llama_cpp_param2.py c:\SubToken\scripts\tests\test_iter_01_pipeline.py` → `All checks passed!`, `RUFF_RC=0`
  - `python -m unittest discover -s c:\SubToken\scripts\tests -v` → `Ran 13 tests in 1.126s` / `OK`, `TEST_RC=0`
  - Staged bundle `C:\Users\91973\Downloads\SubToken_L4_Upload\` refreshed (`SubToken_L4_QuantFactory.ipynb`: `33,222 B`, `e49ad3a67fdf...`) → `BUNDLE_TOTAL=11 ALL_SHA256_MATCH=True`.

## 2026-12-29 — 4th genuine shift-left pass: 112 GiB Colab disk-exhaustion bug fixed + real upstream patch test
- **Real upstream verification:** Ran `scripts/patch_llama_cpp_param2.py` directly against live `ggml-org/llama.cpp` `master` `conversion/{__init__.py,bailingmoe.py}` in a temp dir → `init_patched=True, bailingmoe_patched=True`, 2nd run idempotent (`False, False`), `AST_PARSE=PASS`.
- **Bugs caught & fixed:**
  1. **Colab 112 GiB root-disk exhaustion in Cell 4 (CRITICAL):** Keeping `bf16_param2.gguf` (~34.8 GiB) + all 7 quantized GGUFs (~57 GiB) + `bf16_ref.logits` (~1.04 GiB) simultaneously (~93.5 GiB) risked hitting Colab L4's ~82 GiB usable disk mid-quant. Refactored Cell 4 to **stream 1 GGUF at a time**: quantize → KLD → (KV bench on `Q4_K_M_clean`) → optional Drive copy → immediate `out_gguf.unlink()`, flushing `quant_manifest.json` and `kl_cliff_report.{json,md}` after every model (~47.4 GiB peak disk; `>= 15 GiB` free guard). Cell 5 now prints reports, removes `bf16_param2.gguf` & `bf16_ref.logits`, logs `[CELL5_ERROR]` on failure, and calls `runtime.unassign()` in `finally:`.
  2. **1.04 GB RAM spike in Cell 3:** Replaced `REF_LOGITS.read_bytes()` with streaming `sha256_file(REF_LOGITS)`.
  3. **Removed stray `import sys` / dead ternary** inside Cell 4; added `ruff check --select E9,F63,F7,F82` across all 5 extracted Colab code cells.
- **Checks (verbatim outcomes):**
  - `ruff check c:\SubToken\scripts\patch_llama_cpp_param2.py c:\SubToken\scripts\tests\test_iter_01_pipeline.py` → `All checks passed!`, `RUFF_RC=0`
  - `python -m unittest discover -s c:\SubToken\scripts\tests -v` → `Ran 13 tests in 1.690s` / `OK`, `TEST_RC=0`
  - Extracted cells `ruff --select E9,F63,F7,F82`: `cell_1..cell_5: rc=0 All checks passed!`
  - Staged bundle `C:\Users\91973\Downloads\SubToken_L4_Upload\` refreshed (`SubToken_L4_QuantFactory.ipynb`: `33,655 B`, `88339878dd76...`) → `BUNDLE_TOTAL=11 ALL_SHA256_MATCH=True`.

## 2026-12-29 — Shift-left Passes 5, 6 & 7 (GGUFWriter keys, `-d 4096` + resume, commit pin)
- **Pass 5 (`scripts/patch_llama_cpp_param2.py`):** Verified `gguf_writer.py` `add_key_value` logs full overwritten values on `Duplicated key name`; added `self.gguf_writer.remove_key(...)` (`EOS_ID`, `EOT_ID`, `TOKEN_TYPE`) before overwriting so the 128k-element `toktypes` array is never dumped (~500 KB log spam).
- **Pass 6 (`llama-bench -d 4096` probe + resumability):** Probed `llama-bench -m Q4_K_M -ngl 99 -ncmoe 12 -p 512 -n 128 -d 4096 -ctk q4_0 -ctv q4_0 -fa on -r 1 -o json` locally → `BENCH_D4096_RC=0` (`54.21 tok/s`). Added resume skip guards to Cell 3 (`out_file.exists() and size > 1024`) and Cell 4 (reload matching `quant_manifest.json` + `kl_cliff_report.json` and skip `rc == 0` candidates).
- **Pass 7 (upstream drift pin):** Pinned `LLAMA_CPP_COMMIT = 'b20d25c0039729d5377509de1e1cd3fb6fe7e910'` in Cell 2 via shallow `git fetch` + `git checkout FETCH_HEAD` so future `master` commits cannot break `patch_llama_cpp_param2.py`.
- **Checks (verbatim outcomes):**
  - `python -m py_compile c:\SubToken\scripts\patch_llama_cpp_param2.py c:\SubToken\scripts\tests\test_iter_01_pipeline.py` → `PY_COMPILE: PASS`
  - `ruff check c:\SubToken\scripts\patch_llama_cpp_param2.py c:\SubToken\scripts\tests\test_iter_01_pipeline.py` → `All checks passed!`, `RUFF_RC=0`
  - `python -m unittest discover -s c:\SubToken\scripts\tests -v` → `Ran 13 tests in 1.754s` / `OK`, `TEST_RC=0`
  - Extracted notebook cells `ruff --select E9,F63,F7,F82`: `cell_1..cell_5: rc=0 All checks passed!`
  - Refreshed `C:\Users\91973\Downloads\SubToken_L4_Upload\` (`SubToken_L4_QuantFactory.ipynb`: `35,533 B`, `599942ee86f6...`; `patch_llama_cpp_param2.py`: `6,298 B`, `57f7389adcc1...`) → `BUNDLE_TOTAL=11 ALL_SHA256_MATCH=True`.

## 2026-12-29 — Colab L4 QuantFactory Cell 1 & Cell 2 PASS (`bf16_param2.gguf` lineage locked)
- **Live runtime:** `L4 (Python 3)`, `22.5 GiB` VRAM, `53.0 GiB` RAM, `235.7 GiB` disk, **`2.73 units/hr`** (`173.61 → 172.99` during Cell 2).
- **Cell 1 (`✓ 36s`):** `Mounted at /content/drive`, all 10 input files verified with exact matching SHA-256s.
- **Cell 2 (PASS, 1st try!):** Built all 4 CUDA binaries (`llama-quantize`, `llama-imatrix`, `llama-perplexity`, `llama-bench`, `libggml-cuda.so.1.3.0`) at pinned commit `b20d25c0`, downloaded 15 HF files (`34.3 GB` in `1m 40s`), converted & verified single-source `bf16_param2.gguf`:
  - `Verified bf16 GGUF: tensors=292 eos_info={'bos_token_id': 2, 'eos_token_id': 3, 'eot_token_id': 22}`
  - `Removed /content/param2_bf16 to free ~35 GiB disk.`
  - `[disk:after_convert] free=202.5 GiB / total=235.7 GiB`
  - `bf16 lineage locked: 32.45 GiB | sha256=129fd7a67e73db1a...`
- **Cells 3–5:** Queued via `Ctrl+F10` from Cell 3 (`AUTO_UNASSIGN = True`).

## 2026-12-29 — Colab L4 QuantFactory Cell 3 PASS (`en`/`indic` `imatrix` + `bf16_ref.logits`)
- **Outputs:** Both matched-budget `en_imatrix.gguf` and `indic_imatrix.gguf` (128 chunks, `n_ctx=512`, `-ngl 99 -ncmoe 12`) completed and saved to Drive; `bf16_ref.logits` (`996.2 MiB`) completed in `1m 12s` (`17.13 s/pass`).
- **True `bf16` reference PPL (`indic_imatrix_corpus.txt`, 16 chunks, `n_ctx=512`):** **`Final estimate: PPL = 7.8583 +/- 0.33403`**.
- **Observation (non-blocking, noted for future GGUF export):** `W load: special_eos_id is not in special_eog_ids` still fired despite `eos_token_id=3`, `eot_token_id=22` (plus `W load: empty token at index 8016` from upstream vocab). Will inspect `llama_vocab` EOG rule after Cell 4 finishes.
- **Next:** Cell 4 streaming all 7 models (`Q4_K_M_clean`, `Q3_K_M_en_im`, `Q3_K_M_indic_im`, `P1`–`P4`) → Cell 5 auto-disconnect.

## 2026-12-29 — Colab L4 QuantFactory COMPLETE: anchored mixed precision CRUSHES uniform Q4/Q3!
- **KL-Divergence Cliff Report (16 Indic chunks, `n_ctx=512`, vs single-source `bf16_param2.gguf` `PPL(base)=7.840`):**
  - `Q4_K_M_clean` (`9.820 GiB`): `Mean KLD=0.08113`, `Max KLD=1.93470`, `PPL(Q)=8.020`, `Same top-p=86.69%`, Gate=`KL_CLIFF`
  - `Q3_K_M_en_im` (`7.799 GiB`): `Mean KLD=0.20730`, `Max KLD=10.66085`, `PPL(Q)=8.158`, `Same top-p=80.64%`, Gate=`KL_CLIFF`
  - `Q3_K_M_indic_im` (`7.799 GiB`): `Mean KLD=0.19925` (`-3.9%` vs EN), `Max KLD=9.63982` (`-9.6%` vs EN), `PPL(Q)=8.234`, `Same top-p=80.44%`, Gate=`KL_CLIFF`
  - **`P1_conservative` (`9.178 GiB`):** **`Mean KLD=0.04695` (`-42.1%` vs `Q4_K_M_clean`!)**, `Max KLD=2.01177`, **`PPL(Q)=7.936` (`+0.096` vs bf16!)**, **`Same top-p=90.29%` (`+3.60 pt`!)**, Gate=`WATCH`
  - **`P2_balanced` (`8.190 GiB`):** **`Mean KLD=0.07406` (`-8.7%` vs `Q4_K_M_clean`, `-1.63 GiB` smaller!)**, `Max KLD=2.98034`, `PPL(Q)=8.157`, **`Same top-p=87.43%` (`+0.74 pt`!)**, Gate=`WATCH`
  - **`P3_aggressive_8gb` (`7.194 GiB`):** `Mean KLD=0.12149` (`-41.4%` vs `Q3_K_M_en_im`, `-0.61 GiB` smaller!), `Max KLD=4.15204`, `PPL(Q)=8.291`, `Same top-p=84.24%` (`+3.60 pt`!), Gate=`KL_CLIFF`
  - **`P4_ultra_edge` (`6.210 GiB`, `-80.9%` vs bf16):** **`Mean KLD=0.19367` (beats `Q3_K_M_en_im` `0.20730` while `-1.59 GiB` smaller!)**, `Max KLD=5.34170` (`2×` lower spike!), `PPL(Q)=8.512`, `Same top-p=81.77%` (`+1.13 pt`!), Gate=`KL_CLIFF`
- **Separate KV-Cache Quantization Benchmark (L4, `Q4_K_M_clean`, `depth=4096`, `-fa on`):**
  - `f16`: `pp512=5005.38`, `tg128=122.59 tok/s`
  - `q8_0`: `pp512=4810.59`, `tg128=120.81 tok/s`
  - `q4_0`: `pp512=4702.24`, `tg128=121.10 tok/s`
- **Cleanup:** `/content/bf16_param2.gguf` and `/content/bf16_ref.logits` deleted; Cell 5 called `runtime.unassign()` automatically.
- **Local manifest & `run.log` verification (`results/l4_quant_factory/`, all 8 files present, 0 errors/tracebacks):**
  - `bf16_lineage.json`: `34,840,300,992 B`, `292` tensors, `bos=2, eos=3, eot=22`, `sha256=129fd7a67e73...`, `commit=b20d25c0...`.
  - `imatrix_ablation_meta.json`: `en_imatrix.gguf` & `indic_imatrix.gguf` identical `65,444,704 B`, `ratio=0.9671`, `bf16_ncmoe=12`. `run.log` PPL during `imatrix`: **EN `4.6705 ± 0.07085` vs Indic+romanized `6.4349 ± 0.09685` (`+37.8%` harder for Param2)**.
  - `quant_manifest.json`: `allow_requantize_used: false`, all 7 GGUFs trace to `129fd7a67e73...`.
  - `[drive_copy] OK`: `Q4_K_M_clean`, `P1_conservative`, `P2_balanced` persisted in `MyDrive/SubToken/l4_quant_factory/quants/`.
  - Ledger (`CREDITS.md`): Account 1 `173.61 → 167.98` (**`5.63` units total** for the entire QuantFactory run); leftover `0.08/hr` CPU session terminated (`0 active sessions`).

## 2026-12-29 — Built & staged `colab/SubToken_L4_Eval.ipynb` (`tier_P` across 3 saved winners)
- **Goal:** Apples-to-apples funnel evaluation of `Q4_K_M_clean` (`9.820 GiB`), `P1_conservative` (`9.178 GiB`), and `P2_balanced` (`8.190 GiB`) on `tier_P.jsonl` (`3,140` items = `2,800` MCQ + `340` gen) using pinned `llama-server` (`b20d25c0`, `-ngl 99 -np 4 -c 16384 -fa on -ctk q8_0 -ctv q8_0`), thread-local `HTTPConnection`, resumable per-item JSONL on Drive, and `AUTO_UNASSIGN = True`.
- **Files created/staged:** `colab/SubToken_L4_Eval.ipynb`, `C:\Users\91973\Downloads\SubToken_L4_Eval_Upload\{SubToken_L4_Eval.ipynb,tier_P.jsonl}`.
- **Verification (verbatim):**
  - Extracted notebook cells `ruff --select E9,F63,F7,F82`: `cell_1..cell_3: rc=0 All checks passed!`
  - Dry-check all `3,140` real `tier_P.jsonl` items: `TIER_P DRY-CHECK PASS: total=3140 mcq=2800 gen=340`
  - Staging check: `EVAL_BUNDLE_TOTAL=2 ALL_SHA256_MATCH=True`.

## 2026-12-29 — 3-pass shift-left audit on `colab/SubToken_L4_Eval.ipynb`
- **Pass 1 (`llama-server` flags & build speed):** Caught **`--reasoning off` overriding `enable_thinking: true` on `gsm8k_indic`/`gsm8k_indic_roman`** → switched to **`--reasoning auto`** (also discovered built-in `--reasoning-budget N` for future Rung 3!). Added `-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF` to Cell 2 and `-b 2048 -ub 1024` to Cell 3.
- **Pass 2 (`tier_P.jsonl` audit & scoring fidelity):** Verified `3,140/3,140` unique IDs and exact longest prompt (`when2call`, `8,715` chars = **`2,501` tokens**, fits cleanly in `4,096` ctx/slot). Bumped `n_probs: 64 → 128` (cuts missing MCQ labels at zero extra GPU compute), sorted `todo` MCQ-first by `(task, lang)` (KV prefix reuse), and added full `pred`/`target`/`choice_logprobs`/`ifeval_passed`/`ifeval_checked` logging + `gsm8k_indic` think/ans tokens in `tier_P_comparison.md`.
- **Pass 3 (fault tolerance & observability):** Added per-item `try/except` with `MAX_CONSECUTIVE_ERRORS = 10` (prevents 1 transient HTTP timeout from aborting all 3 models), `lf.flush()` after every log write, and live elapsed + ETA progress printing.
- **Verification (verbatim):** `cell_1..cell_3: rc=0 All checks passed!`, `TIER_P UNIQUENESS: rows=3140 unique=3140 dups=0`; refreshed `C:\Users\91973\Downloads\SubToken_L4_Eval_Upload\` (`SubToken_L4_Eval.ipynb` `28,761 B`, `3e7ff14c5e65...`, `match=True`).

## 2026-12-29 — Shift-left fix: Colab port `8080` collision & fail-fast `wait_for_health`
- **Root cause (from `MyDrive/SubToken/l4_eval_tier_P/Q4_K_M_clean_server.log`):** `couldn't bind HTTP server socket, hostname: 127.0.0.1, port: 8080` (`exiting due to HTTP server error`). Colab's internal proxy occupies port `8080`; `AUTO_UNASSIGN` cleanly freed L4 (`0 active sessions`, `167.22` units left, `0.76` used).
- **Fix (`colab/SubToken_L4_Eval.ipynb` Cell 3):** Dynamic free localhost port via `socket` (`pick_free_port()`), thread-local connection resets on port change, and fail-fast `proc.poll() is not None` check inside `wait_for_health` printing the last 15 lines of `srv_log`.

## 2026-12-29 — L4 `tier_P` 3-model eval COMPLETE (`9,420/9,420`, `errs=0`, **`2.16` units**!)
- **Status:** `✓ 8:05 PM`, `AUTO_UNASSIGN` verified (`0 active sessions`, `0/hr`, Account 1 **`165.06` units left**).
- **Headline results (`tier_P`, `3,140` items each; `Q4_K_M_clean` `697.0s`, `P1` `705.8s`, `P2` `664.7s`):**
  - **`Q4_K_M_clean` (`9.82 GiB`):** Layer A macro **`50.76%`**, Pooled Indic **`65.30%`**, `arc_challenge_indic 50.7%`, `gsm8k_indic 59.0%` (`305/46` think/ans), `gsm8k_indic_roman 17.5%`, `hellaswag_hi 27.0%`, `ifeval 23.0%`, `indic_boolq 77.7%`, `logiqa 32.0%`, `mmlu_hi 49.7%`, `sanskriti 72.0%`, `triviaqa_en 64.0%`, `triviaqa_indic_mcq 69.7%`, `truthfulqa_mc1 39.3%`, `when2call 22.0%`, `winogrande 53.3%`.
  - **`P1_conservative` (`9.18 GiB`, `-0.64 GiB`):** Layer A macro **`50.94%` (`+0.18 pt` vs `Q4_K_M_clean`!)**, Pooled Indic **`62.40%`**, `arc_challenge_indic 41.3%`, `gsm8k_indic 47.0%` (`313/87`), `gsm8k_indic_roman 37.5%` (`+20.0 pt`), `hellaswag_hi 27.0%`, `ifeval 24.0%`, `indic_boolq 80.0%` (`+2.3`), `logiqa 38.0%` (`+6.0`), `mmlu_hi 48.7%`, `sanskriti 73.0%`, `triviaqa_en 65.0%`, `triviaqa_indic_mcq 71.0%`, `truthfulqa_mc1 39.0%`, `when2call 17.0%`, `winogrande 53.3%`.
  - **`P2_balanced` (`8.19 GiB`, `-1.63 GiB`, fastest `664.7s`):** Layer A macro **`48.39%` (`-2.37 pt`)**, Pooled Indic **`58.90%`**, `arc_challenge_indic 36.3%`, `gsm8k_indic 48.0%`, `gsm8k_indic_roman 35.0%`, `hellaswag_hi 27.0%`, `ifeval 24.0%`, `indic_boolq 79.0%`, `logiqa 31.3%` *(remaining 8 rows occluded by Colab output iframe — download `tier_P_comparison.{json,md}` from Drive)*.

## 2026-12-29 — Forensic diagnosis of `l4_eval_tier_P` zip (all 3 models complete)
- **Complete `P2_balanced` missing 8 rows (`tier_P_comparison.md`):** `mmlu_hi 47.7%`, `sanskriti 68.7%`, `triviaqa_en 66.0%`, `triviaqa_indic_mcq 65.0%`, `truthfulqa_mc1 33.7%`, `when2call 26.0%`, `winogrande 53.7%`, `gsm8k_indic think/ans 310/84`.
- **Paired accuracy vs `Q4_K_M_clean` (`3,140` items):**
  - `P1_conservative`: `wins=241, losses=248, net=-7` (**`-0.22 pt`**, essentially tied while `-0.64 GiB` smaller).
  - `P2_balanced`: `wins=262, losses=346, net=-84` (**`-2.68 pt`**, genuine loss).
- **Exact 25/25 `IFEval strict` (replacing `ifeval_lite`):**
  - `Q4_K_M_clean`: **`60.00%`** (`60/100`), `inst=70.07%` (`103/147`).
  - `P1_conservative`: **`66.00%`** (`66/100`, **`+6.0 pt`**), `inst=74.15%` (`109/147`).
  - `P2_balanced`: **`58.00%`** (`58/100`), `inst=68.03%` (`100/147`).
- **Root causes found (NOT `missing_choice_count`):**
  1. `arc_challenge_indic` (`miss=4/1/0`): dropped across **all 10 languages** (`50.7 → 41.3 → 36.3%`, e.g., `bn 80→63→57%`, `gu 60→43→40%`, `te 50→30→27%`). Frequency-based cold-count bucketing cut `blk.9..12, 18..19` to `Q3_K`/`IQ3_S`, damaging shared reasoning layers.
  2. `gsm8k_indic`: `length` truncations at 512 tokens **doubled** on `P1`/`P2` (`Q4: stop=83/len=17`, `P1: stop=68/len=32`, `P2: stop=64/len=36`).

## 2026-12-29 — Drafted `PLAN_V0_1.md` (3-lever milestone plan)
- Created `PLAN_V0_1.md` covering **Lever 1** (Rung 3 `--reasoning-budget` concise CoT, ₹0 local first), **Lever 2** (`llama-imatrix --dkl-probe` + `--target-size` sensitivity-driven quant fixing `arc_challenge_indic`), and **Lever 3** (Phase 3.5 targeted QLoRA/LoRA recovery & concise-CoT/Indic/tool-calling uplift within `~365` remaining Colab units). Awaiting user details to refine into v1.0.

## 2026-12-29 — Locked Master Plan v1.0 (`SubToken-Param2-Edge-RL`) in `PLAN.md`
- Reconciled external 400–500 L4-hour thesis & Go Elastic Router plan against real remaining budget (**`~365` units = `~133.8` L4 hrs** at `2.73/hr`) and `tier_P` forensics.
- Confirmed via `conversion/bailingmoe.py` that Param2 routed experts are individual `nn.Linear` projections (`experts.{0..63}.{gate,up,down}_proj`), enabling native 4-bit NF4 freezing (`~8.5 GB` VRAM) + BF16 DoRA/LoRA on the 1.05B always-on skeleton on 1× 24 GB L4.
- Locked execution order: **Gate 0** (₹0 local `--reasoning-budget` sweep) → **Gate 1** (`--dkl-probe` sensitivity-optimal quant) → **Crown Jewel #1** (Skeleton-Only Frozen-Expert GRPO/RLVR, gated by 2-hr canary) → **Crown Jewel #2** (Shared-Expert Self-Speculative Draft Adapter) → full `tier_F` proof. Cut KVBits-on-Param2, Looped-TTT, and Dory 2.0 pivot. Marked `PLAN_V0_1.md` superseded.


## 2026-12-29 — Master Plan v1.1 (`SubToken-Param2-Edge-RL`) + Watt/Energy Model
- **Goal:** Incorporate the full 7-section optimization audit into an exact phased-out execution plan (`PLAN.md`) with explicit skip list and modeled Watt/energy-per-answer savings.
- **Files updated:** `PLAN.md` (upgraded Master Plan v1.0 → v1.1, Phases 0–7, explicit Skip List, modeled W & J/answer savings table), `PROGRESS.md`, `CHANGELOG.md`.
- **Key additions:** `nvidia-smi power.draw` + `pass^3` logging in Phase 2 (Gate 0), `llama_vocab` EOG check + KL `0.03/0.08` rule in Phase 3 (Gate 1), TPE/zero-think calibration/KL-anchor in Phase 4 (Crown Jewel #1), lossless dual-mode drafter in Phase 5 (Crown Jewel #2), RULER/LongBench + optional `pread`/`.jns` + real Watt measurements in Phase 6, CI/MCP/optional Go proxy in Phase 7.
- **Checks:** Docs-only update; no code or Colab units spent (`0` active sessions, `165.06` Account 1 units left).


## 2026-12-29 — Saved snapshot: "Need to be implemented further - first suggested optimization changes"
- **Files created:** `docs/NEED_TO_BE_IMPLEMENTED_FURTHER_FIRST_SUGGESTED_OPTIMIZATION_CHANGES.md` (standalone Master Plan v1.1 + Skip List + Watt/Energy savings model).
- **Files updated:** `PLAN.md` (cross-link to saved snapshot), `CHANGELOG.md`.

## 2026-12-29 — Audited new compression methods against Param2 repo
- **Goal:** Check whether NanoQuant, TurboQuant, KVBits, BitNet b1.58, or related work adds a useful 80–90% memory cut to the existing 17B Param2 model, and flag over-engineering.
- **Files read:** `AGENTS.md`, `PROGRESS.md`, `PLAN.md`, `CHANGELOG.md`, `docs/decisions/README.md`, `docs/archive/README.md`, `docs/NEED_TO_BE_IMPLEMENTED_FURTHER_FIRST_SUGGESTED_OPTIMIZATION_CHANGES.md`, `results/iter_01/router_pareto.md`, `results/iter_02_local_kv_bench.md`, `results/l4_quant_factory/kl_cliff_report.md`, `results/l4_quant_factory/kv_cache_bench.md`, and `results/l4_eval_tier_P/l4_eval_tier_P/tier_P_comparison.md`.
- **Tools/skills:** `rg`, PowerShell file reads, web search; `archive-and-freshness`.
- **Observed findings:** KVBits is already in PLAN.md's skip list; TurboQuant is a cache method and isn't in the documented mainline llama.cpp cache type list; NanoQuant's currently supported model families omit `bailingmoe2`; BitNet b1.58 is not a post-training conversion method. Existing Param2 Q4 cache is about 330 MB at 32k, while weights are roughly 9–10 GiB. P4 is 6.21 GiB / 80.9% smaller but `Mean KLD=0.19367` (`KL_CLIFF`) and lacks full `tier_P` validation. P1/P2 retain task-specific regressions, including `arc_challenge_indic` 50.7% → 41.3% / 36.3%.
- **Assessment:** Complete the already planned reasoning-budget and DKL sensitivity gates first. Defer custom KV codecs and sub-1-bit quantization. If these gates still miss the memory/quality target, investigate a short proof-of-concept for per-expert precision on the fused MoE tensors before building a custom quantization runtime. The later GRPO and speculative-drafter phases target broader quality/token/speed outcomes and are over-scoped for a memory-only objective.
- **Files updated:** `PROGRESS.md`, `CHANGELOG.md`, `docs/archive/README.md`.
- **File created:** `docs/archive/2026-12-29-param2-compression-method-audit.md`.
- **Checks:** Read-only repository inspection and external source review completed. No code tests run (no code changed). `git status --short` could not run because `C:\SubToken` is not a Git working tree (`fatal: not a git repository`). No ADR added because no implementation choice was made.


## 2026-12-29 — Phase 2 (Gate 0) COMPLETE: `iter_03` Two-Stage Thinking-Budget Sweep (₹0 local)
- **Goal:** Measure exact zero-training accuracy vs. thinking-token curve, real RTX 4050 Watt/Joule usage, and `pass^3` reliability on `tier_L.jsonl` (`30 gsm8k_indic + 20 gsm8k_indic_roman = 50` items) with `q4_0` KV (`-ctk q4_0 -ctv q4_0 -fa on -lm auto`, `cache_prompt: True`).
- **Shift-left catch during tracer:** `llama-server` build `13747`'s `--reasoning-budget 64` was **silently bypassed** on Param2 (`320` thinking tokens emitted!) because Param2 uses `<|THINK|>...</|THINK|>` tags rather than `<think>...</think>`. Fixed with deterministic two-stage `/completion` hard capping on a single warm server.
- **Files created:** `scripts/iter_03_reasoning_budget_sweep.py`, `results/iter_03_reasoning_budget.{json,md}`, `results/iter_03_reasoning_budget_samples.jsonl`, `results/iter_01/tensor_types_anchors_only.txt` (`107` `Q6_K` anchors), `scripts/build_gate1_notebook.py`, `colab/SubToken_L4_Gate1_DKL.ipynb` (staged in `C:\Users\91973\Downloads\SubToken_Gate1_Upload\`).
- **Verification (verbatim outcomes):**
  - `python -m py_compile` & `ruff check`: `All checks passed!`
  - `iter_03` full 50-item sweep (`rc=0`, `28m 57s`, ₹0): `b=0`: `48.00%` (`168.4` tok, `35.6 W`, `167.7 J/ans`); `b=64`: `12.00%` (`99.3` tok, `23.46 W`, `57.7 J/ans`, `50/50` cap hits); `b=128`: `26.00%` (`186.5` tok, `22.24 W`, `98.5 J/ans`); `b=192`: `36.00%` (`220.3` tok, `23.17 W`, `120.0 J/ans`); `b=256`: `48.00%` (`264.0` tok, `23.79 W`, `146.6 J/ans`); `b=-1`: **`62.00%`** (`274.6/41.3/315.9` tok, `24.25 W`, `176.4 J/ans`, `trunc=0`).
  - `pass^3` reliability (`b=-1`, `temp=0.6`, `n=10`, 3 seeds): `pass@1 = 53.33%`, **`pass^3 = 30.0%` (`3/10`)**.
- **Key finding:** Never hard-cut `<|THINK|>` mid-thought (`64..192` cratered to `12–36%`). Clean thinking-off (`b=0`) ties `b=256` at `48.0%` using `-46.7%` fewer tokens than `b=-1`. Best zero-training policy is **task-routed thinking** (`b=0` for MCQ/IFEval/extraction, `b=-1` for hard math).


## 2026-12-29 — Supercharged Phase 3 (Gate 1) + Gate 1.5 Unfused 3D-Expert Spike Saved
- **Files updated:** `PLAN.md` (Supercharged Phase 3 + Gate 1.5 unfused per-expert spike verdict), `scripts/build_gate1_notebook.py`, `colab/SubToken_L4_Gate1_DKL.ipynb`, `C:\Users\91973\Downloads\SubToken_Gate1_Upload\SubToken_L4_Gate1_DKL.ipynb`.
- **Upgrades added:** 5-point frontier (`S1_9.0gib`, `S2_8.2gib`, `S3_7.5gib`, `S4_6.8gib` + `S2_est_8.2gib` causal ablation), `sensitivity_vs_router.md` heatmap across `blk.1..20`, and L4 `llama-bench` (`q4_0` KV, `pp512`, `tg128`) + real `nvidia-smi` Watts per quant.
- **Checks:** `py_compile: PASS`, `ruff check: All checks passed!`, AST-verified `6` cells.


## 2026-12-30 — Pre-built Release Pack & Auto-Frontier Generator (₹0, overnight prep)
- **Files created:** `release/NOTICE`, `release/MODEL_CARD_TEMPLATE.md`, `release/LAUNCH_POST_DRAFT.md`, `scripts/generate_release_report.py`, generated `release/MODEL_CARD.md`, `release/frontier_summary.md`, `release/frontier_size_vs_kld.svg`.
- **Files updated:** `PLAN.md` (saved `SubToken-Patram7B` v2 queue: Path A + Path B), `CHANGELOG.md`.
- **Checks (verbatim):** `ruff check scripts/generate_release_report.py` → `All checks passed!`; `generate_release_report.py` → `7 points`; `python -m unittest discover -s scripts/tests -v` → `Ran 13 tests in 1.458s — OK`.


## 2026-12-30 — Shift-Left + 4-Judge Virality Council Copy Overhaul
- **Skills used:** `shift-left-correction`, `will-my-post-go-viral`, `linkedin-post-generator`.
- **Root causes caught on old copy:** `LAUNCH_POST_DRAFT.md` was `2,036` chars (`+35.7%` over 1,500 sweet spot) with `22` literal Markdown backticks; `MODEL_CARD_TEMPLATE.md` didn't explicitly distinguish `lm-eval` continuation-ll (`bf16`) vs 1-shot next-token logprob (`tier_P`) or note `S1..S3` as pending Phase 3; `generate_release_report.py` earlier had 3 schema mismatches (`status`, `runs`, missing `tier_P`/`kv_cache_bench`).
- **Disk facts verified verbatim:** `bf16_samples.jsonl=9788`, `EN imatrix PPL=4.6705`, `Indic imatrix PPL=6.4349` (`+37.8%`), `2.183×` separation, `202/1280` cold Indic (`26` EN-hot), `tier_P` exact 25/25 `IFEval` strict (`Q4=60.0%`, `P1=66.0%`, `P2=58.0%`).
- **Files updated:** `release/LAUNCH_POST_DRAFT.md` (3 hooks, `1,469` chars, 0 backticks, 0 em-dashes, 0 banned clichés), `release/MODEL_CARD_TEMPLATE.md`, regenerated `release/MODEL_CARD.md`.


## 2026-12-30 — Friendly GitHub `README.md` Created + Warmed HF `MODEL_CARD.md`
- **Gap caught:** `c:\SubToken\README.md` did not exist yet.
- **Files created/updated:** `README.md` (new welcoming GitHub homepage leading with verified Proof-at-a-Glance table, repo map, 2-command verify/regen, Patram-7B v2 teaser), `release/MODEL_CARD_TEMPLATE.md`, regenerated `release/MODEL_CARD.md` (friendly plain-English guidance alongside full auto-generated technical tables).


## 2026-12-30 — Top-Repo Pattern Upgrade (`README.md` + `MODEL_CARD.md`)
- **Patterns applied** (from Unsloth Dynamic 2.0, Bartowski, ExLlamaV2, LLM-Compressor, TheBloke): OG `bf16` vs Existing Port vs Ours hero scorecard (size, GPU TDP, Watts, `₹/correct`, KLD, exact `IFEval`), verbatim Before/After outputs from `results/iter_00_smoke{,_fixed}.json` (Tamil `"<சந்தி>"` → `"சென்னை."`, Hindi/Kannada/English `<think>` fixes + honest `421` vs `427` math miss!), embedded SVG Pareto frontier chart above the fold, 1-line "Why KLD > PPL", plus `llama-cpp-python` quickstart.
- **Files updated:** `README.md`, `release/MODEL_CARD_TEMPLATE.md`, regenerated `release/MODEL_CARD.md`.
- **Checks:** `generate_release_report.py` OK, `MODEL_CARD check: PASS`.


## 2026-12-30 — Publication-Grade 2-Panel SVG & BharatGen/Param-Ready Docs
- **Files updated:** `scripts/generate_release_report.py` (light editorial 2-panel SVG: shaded `OK`/`WATCH`/`KL_CLIFF` bands, Pareto curve, collision-avoided labels, Panel B `J/correct` bar chart, XML-validated + headless Edge PNG visually verified), `README.md` (restored friendly SubToken description, exact 11-row OG vs Existing vs SubToken table, Param chat-template fix section, 4 actionable upstream findings for BharatGen/Param team), `release/MODEL_CARD_TEMPLATE.md`, regenerated `release/MODEL_CARD.md` and `release/frontier_size_vs_kld.svg`.
- **Checks:** `ruff check` → `All checks passed!`, XML valid (`7` KLD points + `6` energy bars), PNG visually verified.


## 2026-12-30 — Split Charts, Winning-2 Downloads & Accurate BharatGen Attribution
- **Corrections made per user review:**
  - Corrected attribution to **BharatGen** (BharatGen Technology Foundation, DST / IndiaAI-backed consortium anchored at IIT Bombay; `Param2` is the model family).
  - Removed "For the BharatGen / Param Team" pitch section (replaced with neutral, factual Technical Specs & Reproducibility Notes — zero desperation).
  - Trimmed HF Download Table to **winning 2 builds only** (`P1_conservative` + `Q4_K_M_clean`; Phase 3 `--dkl-probe` winner replaces `P1` if better); kept `P2–P4` / `Q3_K_M` solely inside reproducibility ablation tables.
  - Split confusing 2-panel SVG into **2 clean single-story SVGs**: `release/frontier_size_vs_kld.svg` and `release/energy_per_correct.svg`.
  - Added exact specs from `bf16_lineage.json` (`34,840,300,992` B, `17,413,269,376` params, `292` tensors, `107` `Q6_K` anchors, `bos=2, eos=3, eot=22`, `CUDA 13.0`, `sm_89`).
- **Checks:** `ruff check` → `All checks passed!`, both SVGs XML-valid & visually inspected via headless Edge (`kld_clean.png`, `energy_clean.png`) — zero overlaps.


## 2026-12-30 — Frontier Vision, Benchmark Coverage, Readable Chart Labels & Verified Thinking Origin
- **Verified thinking-tag origin on `results/a100_baseline/bf16_samples.jsonl`:** `enable_thinking=False` leaked `<think>` on only **`4/300` (`1.3%`)** `triviaqa_en` and **`2/300` (`0.7%`)** `ifeval` (so the `100%` leak came from **community GGUF packaging**, not BharatGen's `bf16` weights). With thinking ON (`300/300` `gsm8k_indic`, `120/120` `gsm8k_indic_roman`), mixing `<think>` / `<|THINK|>` breaks `llama-server --reasoning-budget`.
- **Files updated:** `scripts/generate_release_report.py` (plain-English SVG labels + Phase 3 `dKL-Measured` labels), `README.md`, `release/MODEL_CARD_TEMPLATE.md`, regenerated `release/MODEL_CARD.md` & `release/frontier_size_vs_kld.svg`.
- **Checks:** `ruff check` → `All checks passed!`; `kld_renamed.png` visually inspected — zero overlaps.


## 2026-12-30 — Added Indic Token Tax (`8,837` items), `₹/correct`, & Decluttered 3-Point KLD Chart
- **Files updated:** `README.md`, `release/MODEL_CARD_TEMPLATE.md`, `scripts/generate_release_report.py`, regenerated `release/MODEL_CARD.md` & `release/frontier_size_vs_kld.svg`.
- **Added verified numbers** from `results/iter_00_fertility.md` (`en` `1.49`, `hi` `0.998×`, `ml` `1.97×`, `kn` `1.86×`, `ta` `1.76×`, `kn_roman` `2.34×`, `ta_roman` `2.51×`) and `results/iter_00_tier_L_summary.md` (`₹0.00606` laptop, `₹0.01552` API eq., `₹0.03409` L4; GSM8K `b=0` `₹0.02181`, `b=-1` `₹0.02607`, `b=64` `₹0.04558`).
- **Chart simplified** to 3 headline dots (`Standard Q4_K_M (existing tier)`, `SubToken P1 (★ Best verified)`, `SubToken P2 (Balanced)`) + auto-slot for Phase 3 `dKL-Measured`. Visually verified via headless Edge (`kld_3pt_v2.png`) — zero line crossings or overlaps.


## 2026-12-30 — Gate 1 Cell 5 Run Finished (Real L4 Watts Captured; KLD Regex Bug Caught & Fixed)
- **Observed from user's Cell 5 output:** All 5 quants (`S1_9.0gib`, `S2_8.2gib`, `S2_est_8.2gib`, `S3_7.5gib`, `S4_6.8gib`) built, benchmarked on L4 (`q4_0` KV: `118.83–125.3 tok/s`, real `nvidia-smi` **`47.91–52.31 W`!**), and L4 auto-unassigned cleanly.
- **Root cause of `None` / `UNKNOWN`:** My simplified `parse_kld` regex in `scripts/build_gate1_notebook.py` missed `llama-perplexity`'s exact format (`Mean    KLD:`, `Maximum KLD:`, `Mean PPL(Q) :`, `Same top p: ... ± ... %`) and didn't tee raw stdout to `kld_raw_<label>.txt` — so `gate()` returned `UNKNOWN` and skipped copying GGUFs to Drive.
- **Shift-left fix applied:** Replaced `parse_kld` regexes in `scripts/build_gate1_notebook.py` with the verified case-insensitive `QuantFactory` patterns, added `kld_raw_<label>.txt` persistence + `None` warning, regenerated `colab/SubToken_L4_Gate1_DKL.ipynb`, and verified exact 6-decimal parse against `results/l4_quant_factory/run.log` (`REGEX TEST: PASS`, `ruff check: All checks passed!`).
- **Next:** User copies small Drive artifacts (`quant_manifest_gate1.json`, `sensitivity_vs_router.md`, `kl_cliff_report_gate1.json`, `run.log`) into `results/l4_gate1_dkl/` so we can inspect `--dkl-probe` layer picks and build a fast **~40-min (~2-unit) replay notebook** using saved `indic_imatrix_dkl.gguf` + exact tensor types (skipping the 1-hr probe and 45-min/quant solver!).


## 2026-12-30 — Gate 1 Artifacts Extracted + Fast Replay Notebook Built (`~40–45 min`, `~2` Units)
- **Huge science win found in `results/l4_gate1_dkl/sensitivity_vs_router.md`:** At identical `8.196 GiB`, `--dkl-probe` (`measured`) and `estimated` **inverted the network**:
  - `S2_8.2gib` (`measured`): gave **`iq4_xs` to ALL of `blk.1..9`** (`29` `IQ4_XS` + `31` `IQ3_S` tensors) and compressed `blk.10..20`.
  - `S2_est_8.2gib` (`estimated`): did the **exact opposite** — crushed **`blk.1..9` to `iq3_s`** and protected `blk.12..20` (`31` `IQ3_S` + `29` `IQ4_XS` tensors!).
- **Exact replay tensor-type files created** (`results/l4_gate1_dkl/replay_types/tensor_types_S*.txt`, `167` rules each): `S1` (`58 IQ4_XS / 1 Q5_K / 1 IQ3_S`), `S2` (`29 IQ4_XS / 31 IQ3_S`), `S2_est` (`31 IQ3_S / 29 IQ4_XS`), `S3` (`9 IQ4_XS / 34 IQ3_S / 17 IQ3_XXS`), `S4` (`25 IQ3_S / 19 IQ3_XXS / 16 IQ2_S`).
- **Built & staged:** `scripts/build_gate1_replay.py` → `colab/SubToken_L4_Gate1_Replay.ipynb` (reuses saved `indic_imatrix_dkl.gguf` + `kl_cliff_report_gate1.json` Watts, verified `parse_kld` regex, persists `kld_raw_*.txt`, copies winning 2 to Drive, `AUTO_UNASSIGN = True`). Staged in `C:\Users\91973\Downloads\SubToken_Gate1_Replay_Upload\`.
- **Checks:** `py_compile: PASS`, `ruff check: All checks passed!`, `REPLAY parse_kld TEST: PASS` (`0.081131 / 1.934698 / 86.691`).


## 2026-12-30 — Supercharged Surgical Replay + `tier_P` + `4k/8k/16k` KV + 7-Layer Unit Tests
- **Shift-left findings & optimizations applied:**
  - Confirmed `S1_9.0gib` (`sum_exp_err=0.0263`) & `S2_8.2gib` (`0.0458`) are already marginal-ΔKL DP optima (max single tensor `<=0.00090` / `<=0.00120`), while `S3`/`S4` approach/cross the `0.08` cliff — cut replay from 5 → **3 surgical models (`S1`, `S2`, `S2_est`)**.
  - Added `NTHREADS = os.cpu_count()` to `llama-quantize`, strict `292`-tensor/`output.weight`/`enable_thinking is false` `bf16` checks, verified `parse_kld` + `kld_raw_*.txt`, **45s `4k/8k/16k` `q4_0` KV long-context curve** on `S2_8.2gib`, and exact apples-to-apples **Cell 6 `tier_P` (`3,140` items)** on BOTH `S1` & `S2` (reused verbatim from `SubToken_L4_Eval.ipynb`, `pick_free_port()`, `AUTO_UNASSIGN = True` in `finally:`).
- **Permanent test guardrail added:** `test_gate1_replay_notebook_invariants` in `scripts/tests/test_iter_01_pipeline.py`.
- **Staged:** `C:\Users\91973\Downloads\SubToken_Gate1_Replay_Upload\` (notebook + 3 `tensor_types_S*.txt`).


## 2026-12-30 — Paper-Grade Evaluation Rig Baked Into Gate 1 Replay Notebook
- **Implemented directly in `colab/SubToken_L4_Gate1_Replay.ipynb` (`~75–90 min`, `~3.5–4.0` units):**
  - Dual true-`bf16` KLD (`Indic` calibration vs `English` held-out overfitting check), `p99` & `p99.9` tail KLD + `Median` + `Max` + `Same top-p %`, `kld_raw_{indic,en}_*.txt` persistence.
  - `4k / 8k / 16k` long-context `q4_0` KV curve on `S2_8.2gib`.
  - Cell 6 `tier_P` (`3,140` items) on BOTH `S1` & `S2` + **10-bin Expected Calibration Error (ECE)** + **S1 (non-thinking) vs S2 (thinking) stratification + Think-Token Inflation vs `Q4_K_M`** + **SHA-256 Admission Manifest** (`mean_kld <= 0.08`, `p99_kld <= 1.0`, `arc_challenge_indic >= 48%`, hardware-tier ladder `6/12/24 GB`, `--allow-requantize` ban).
- **Checks (verbatim):** `ruff check` → `All checks passed!`; `python -m unittest discover -s scripts/tests -v` → **`Ran 14 tests in 1.146s — OK`** (all 8 KLD regexes verified to 6 decimals).


## 2026-12-30 — Added Add-on A (KLD Saturation 4K/8K/16K) & Add-on B (`S2` `pass^3`) to Gate 1 Replay
- **Added to `colab/SubToken_L4_Gate1_Replay.ipynb`:**
  - **Add-on A:** `REF_INDIC` `--chunks 32` (`16K` tok) + `kld_saturation_curve.json` (`4K / 8K / 16K` probe lengths on `S2_8.2gib`).
  - **Add-on B:** `s2_pass3_reliability.json` (`20` GSM8K items × 3 seeds @ `temp=0.6` while `S2_8.2gib` server is warm). Caught & fixed `post_json('/v1/chat/completions', p3_req)` signature before staging.
- **Held Add-on C** (1-hr LoRA healing canary) outside this notebook to avoid mixing PyTorch/bitsandbytes risk with `llama.cpp` replay; revisit only if `S1`/`S2` `tier_P` leaves a meaningful gap.
- **Checks (verbatim):** `ruff check` → `All checks passed!`; `python -m unittest discover -s scripts/tests -v` → **`Ran 14 tests in 1.238s — OK`**.


## 2026-12-30 — Upgraded Cell 6: Auto-Pick Winner → FULL `tier_F` (`9,788` Items)
- **Change:** Replaced dual-model `tier_P` (`3,140 × 2`) with **auto-picking the single winning quant** (`S2_8.2gib` if `Mean KLD <= S1 + 0.025` and `<= 0.08`, else `S1_9.0gib`) and running **full `tier_F.jsonl` (`9,788` items)** + `pass^3` + `ECE` + `S1/S2` inflation + Admission Manifest on that winner.
- **Checks (verbatim):** `CELL AUDIT rc=0 All checks passed!`, `ruff check: All checks passed!`, `Ran 14 tests in 1.129s — OK`. Re-staged `C:\Users\91973\Downloads\SubToken_Gate1_Replay_Upload\SubToken_L4_Gate1_Replay.ipynb`.


## 2026-12-30 — Final Paranoid Shift-Left Audit of Gate 1 Replay Notebook (8 Fixes)
- **Skills used:** `shift-left-correction`, `archive-and-freshness`.
- **Failure class:** Stale rename drift (`tier_P` → `tier_F`), `llama-perplexity --chunks` header mismatch, unguarded optional paths (`bench_depth`, Drive copy, `None` prints, `pass^3`), and over-strict disk threshold (`35 GiB`).
- **Critical bugs caught & fixed in `scripts/build_gate1_replay.py`:**
  1. **Silent chunk-mismatch bug (Cell 3/5):** `llama-perplexity --kl-divergence` reads `n_chunk` from the `.logits` header, ignoring smaller `--chunks 8/16`. Fixed by running `cmd_in` at `--chunks 32` (exact header match!) and extracting cumulative `4K` (chunk 8), `8K` (chunk 16, exact Phase 1 match!), and `16K` (chunk 32) from ONE pass via `parse_kld_chunks()` (zero extra passes, zero mismatch).
  2. **Stale Cell 6 filenames/headers:** `tier_P_comparison.{json,md}` → `tier_F_comparison.{json,md}` (`# L4 tier_F (9,788 items)`), `s2_pass3_reliability.json` → `winner_pass3_reliability.json`, updated Cell 0 markdown + docstring (`~95–115 min`, `~4.3–5.2` units).
  3. **Winner selection transparency (Cell 6):** Picks via `kld_8k_phase1` (exact Phase 1 `0.08` calibration!), logs warning if `S2_est_8.2gib` beats `S2_8.2gib`, asserts selected `.gguf` exists, writes `winner_selection.json`.
  4. **Error isolation (Cell 5 & 6):** Wrapped `bench_depth` (`4k/8k/16k`), Drive `shutil.copy2`, and `pass^3` loop (`+ progress every 10 items`) in `try/except` so optional hiccups never block Drive saves, `admission_manifest`, or `tier_F`.
  5. **`None`-safe printing & Markdown table (Cell 5):** Added `fmt()` helper so `None` in EN KLD / `p99` / `p99.9` never crashes Cell 5.
  6. **Apples-to-apples think inflation (Cell 6):** Computes `s2_gsm8k_indic_mean_think_tok` specifically (no longer mixes `gsm8k_indic_roman` into the `305.1`-tok `Q4_K_M_clean` ratio).
  7. **Disk & binary guards (Cell 2/3/4):** Checks all 4 built binaries, `>=68 GiB` free in Cell 2, `>=14 GiB` + logit size assertions in Cell 3, relaxed Cell 4 free check `35.0 → 28.5 GiB` (3 quants = `25.39 GiB`, avoids false abort on ~79 GiB Colab L4), `> 5 GiB` output quant check.
  8. **Test lock-in (`scripts/tests/test_iter_01_pipeline.py`):** Added assertions for `parse_kld_chunks` against real Phase 1 lines 8 & 16, `tier_F_comparison`, `winner_pass3_reliability.json`, `winner_selection.json`, `--chunks 32`, and `bench_depth` isolation (used `ast.literal_eval` regex test, zero `exec`).
- **Checks (verbatim):** `python scripts/build_gate1_replay.py` → `Wrote PAPER-GRADE C:\SubToken\colab\SubToken_L4_Gate1_Replay.ipynb (7 cells, AST-verified)`; `ruff check` → `All checks passed!`; `CELL AUDIT rc= 0 All checks passed!`; `python -m unittest discover -s c:\SubToken\scripts\tests -v` → `Ran 14 tests in 1.286s — OK`. Re-staged & SHA-256 verified (`A8F7C6CB2E0DC0E0460B149AF749767...`) in `C:\Users\91973\Downloads\SubToken_Gate1_Replay_Upload\`.


## 2026-12-30 — Gate 1 Replay + FULL `tier_F` (`9,788` Items) Extracted & Graded (`errs=0`)
- **Skills used:** `prime`, `archive-and-freshness`.
- **Extracted:** 24 files from `drive-download-20261230T072136Z-1-001.zip` into `results/l4_gate1_dkl/` (`~89 min` L4 run, `~4.0` units, auto-unassigned at `12:09 PM IST`).
- **Dual-domain KLD + Causal Proof (`kl_cliff_report_gate1_final.json`):**
  - `S1_9.0gib` (`8.997 GiB`, `sha256: 6af257fee7ffcd976b67f29ce157dd4af4dcb69bc6d1acb8fc1e7c5beee38551`): Indic 8K **`0.04557`** (`-43.8%` vs `Q4_K_M_clean`, beats `P1` `0.04695` while `-0.18 GiB` smaller), 16K **`0.03291`**, `p99=0.329`, `p99.9=1.038`, Held-Out EN 8K **`0.02609` (`OK`, `94.61%` top-p)**, Indic 16K top-p **`92.33%`**, L4 `4782.5 pp / 118.83 tg`, **`47.91 W`**.
  - `S2_8.2gib` (`8.196 GiB`, measured): Indic 8K **`0.07559`** (`WATCH`), 16K `0.05626`, `p99=0.591`, EN 8K `0.04607`, top-p `90.76%` (`8K=87.65%`), `4449.61 / 121.33`, `49.29 W`.
  - `S2_est_8.2gib` (`8.196 GiB`, estimated control): Indic 8K **`0.08039`** (`KL_CLIFF`), 16K `0.05787`, `p99=0.603`, EN 8K `0.04757`, top-p `90.25%` (`8K=86.67%`), `4370.12 / 120.9`, `50.32 W`. **Causal Proof PASS:** `+0.00480` 8K KLD delta, keeping `S2` below the `0.08` cliff.
  - Long-context `q4_0` KV curve (`S2_8.2gib`): `4K 120.87 tg (45.71 W)` -> `8K 111.48 tg (53.58 W)` -> `16K 96.95 tg (57.55 W)`.
- **Auto-selected winner `S1_9.0gib` on FULL `tier_F` (`9,788/9,788`, `errs=0`, `1,701.2s`):**
  - Layer A macro `48.85%`, Pooled Indic `64.45%`, `arc_challenge_indic` `45.8%` (missed strict `>=48.0%` admission gate), `gsm8k_indic` `59.7%`, `gsm8k_indic_roman` `39.2%`, `when2call` `16.7%`, exact 25/25 `IFEval` strict `60.67%` (`182/300`) / `69.69%` inst (`315/452`), `pass@1 = 70.0%`, `pass^3 = 50.0%` (`10/20`, `temp=0.6`), 10-bin ECE `0.1792`, `gsm8k_indic` think inflation `0.991x` (`302.5` vs `305.1` tok).
- **Apples-to-apples `tier_P` subset (`n=3,140`) of `S1_9.0gib`:** Layer A `48.91%`, Pooled Indic `62.70%` (`+0.30 pt` vs `P1`), `arc` `42.7%` (`+1.4 pt` vs `P1`), `gsm8k_indic` `52.0%` (`+5.0 pt` vs `P1`), `gsm8k_roman` `37.5%` (`+20.0 pt` vs `Q4_K_M_clean`), `when2call` `21.0%` (`+4.0 pt` vs `P1`), exact `IFEval` strict `62.00%` (`62/100`).


## 2026-12-30 — v1 Release Pack Finalized (Gate 1 Replay + FULL `tier_F` + All 7 Audit Fixes + Apache 2.0 `LICENSE`)
- **Files created:** `LICENSE`, `release/LICENSE` (verbatim official Apache License 2.0, `11,358` B each), `results/ifeval_strict_ggufs.json`.
- **Files updated:** `scripts/generate_release_report.py`, `README.md` (locked hero preserved), `release/MODEL_CARD_TEMPLATE.md` → regenerated `release/MODEL_CARD.md`, `release/frontier_summary.md`, `release/frontier_size_vs_kld.svg`, `release/energy_per_correct.svg`, `release/LAUNCH_POST_DRAFT.md`.
- **All 7 audit fixes + 2 S1/S2 impact upgrades applied:**
  1. Split `bf16` `IFEval` (`33.67%` `tier_F` / `27.00%` `tier_P`, harness/template prose difference) from L4 GGUF (`S1` `60.67%` `tier_F` [25/25], `62.00%` `tier_P` [24/25]; `Q4` `60.00%`; `P2` `58.00%`) and persisted `results/ifeval_strict_ggufs.json`. **Extra catch during grading (`ifeval:3156`):** `P1_conservative` leaked an unclosed `<think>` scratchpad that falsely passed raw grading (`66/100`); `strip_thinking` correctly fails it at **`65/100` (`65.00%`, inst `108/147 = 73.47%`)** — synced `README.md` to `65.00%` (`0` stale `66%` refs left).
  2. Fixed exact GiB math against `34,840,300,992` B (`32.45 GiB`) `bf16` GGUF: `S1` `8.997 GiB` (`-72.3%`), `Q4_K_M_clean`/`militresearch` `9.82 GiB` (`-69.7%`), `P1` `-71.7%`, `S2` `-74.7%`, `P2` `-74.8%`. Zero `34.30`, `-73.2%`, or `-69.0%` left.
  3. Reconciled row count to **`29,296`** (`9,788` `bf16` + `9,420` `tier_P` + `9,788` `S1` `tier_F` + `300` local energy gens); `pass^3` (`90` rollouts) and `iter_00_tier_L` (`n=910`, `₹0.00606/correct`) separated cleanly in footnotes.
  4. Disclosed `P1`'s `-12.0 pt` `gsm8k_indic` drop (`17 → 32` length=512 truncations, `mean_ans_tok 45.9 → 87.1`), `gsm8k_roman` small `n=40` CIs (`pred_none=0`), and `S1`'s `arc_challenge_indic` `45.8%` vs strict `48.0%` gate.
  5. Separated rated TDP (`72 W` L4, RTX 4050 `OEM TGP varies`) from measured power (`47.91 W` L4 `S1`, `23.0–35.6 W` RTX 4050).
  6. Updated `llama-cpp-python` snippet to `S1_9.0gib`, `type_k=2, type_v=2` (`GGML_TYPE_Q4_0 = 2`), `chat_template_kwargs={"enable_thinking": False}`, and noted the fixed template is embedded inside the GGUF.
  7. Added `- or` (Odia) to YAML `language:`, added Apache 2.0 `LICENSE` to root and `release/`, retained `NOTICE` + BharatGen naming compliance; `<YOUR_GH>` / `<YOUR_HF_ORG>` left for user to swap before pushing.
  8. Promoted byte-identical `S2` vs `S2_est` causal control (`8,800,461,824` B = `8.196 GiB`, `0.07559` vs `0.08039` 8K KLD, strictly metrics-only for `S2_est`) and added dedicated `"What We Found Inside Param2"` section (clarifying `195/1,280` `15.2%` traffic vs `202/1,280` `15.78%` router-weight share).
- **Checks (verbatim):** `ruff check c:\SubToken\scripts\generate_release_report.py` → `All checks passed!`; `generate_release_report.py` → `4 8K points`, `6 budgets`, XML valid; `python -m unittest discover -s c:\SubToken\scripts\tests -v` → `Ran 14 tests in 1.323s — OK`; `STALE_HITS: 0`; `LINKEDIN_BODY_CHARS: 1317 | HOOK_CHARS: 108 | BACKTICKS: 0 | EMDASHES: 0`; headless Chrome SVG PNG `kld_v3_final.png` (`38,479` B) visually inspected — nudged `S2_8.2gib` offset `(-6, 56, "start")` to eliminate line-text crossing (zero overlaps).


## 2026-12-30 — v1 Closed & Repackaged Using Value-Equation Framing (Moving to `SubToken-Patram7B` v2)
- **Skills used:** `offers`, `archive-and-freshness`.
- **Decision:** Skip Option 1 (`tier_F` on `Q4`/`P1`) to save time and preserve **`~346+` Colab units** for **`v2 · SubToken-Patram7B`** (`bharatgenai/patram-7b-instruct`).
- **Structural scoreboard fix (`README.md`, `release/MODEL_CARD_TEMPLATE.md` → `MODEL_CARD.md`, `release/LAUNCH_POST_DRAFT.md`):**
  - Replaced gap-heavy comparison grid with **3 clean layers**: (1) **Why SubToken vs. Every Alternative** (`bf16` vs `militresearch` vs SubToken pack — zero gaps), (2) **Pick Your Build in 5 Seconds** (`S1_9.0gib` + `Q4_K_M_clean`, honest `"Tradeoff"` column, optional `P1` `IFEval` note), and (3) **Everything Included Free** (5 concrete bonus-stack items: baked-in template fix, 6 GB laptop flags, thinking-budget policy, reproducibility pack, Indic Token Tax table).
  - Kept all honest limits upfront under **Scope & Honest Limitations** (`tier_P` vs `tier_F`, `arc 45.8% < 48%` gate, `P1` truncations, `S2_est` metrics-only, `bf16` harness diff) with zero banned hype vocabulary.


## 2026-12-30 — Shift-Right Research-Lab Polish, `Patram1.5-7B` Repo Fix & Upstream Integrity Gate
- **Critical catch fixed:** Updated next-release target from deprecated `bharatgenai/patram-7b-instruct` (`SubToken-Patram7B`) → **`bharatgenai/Patram1.5-7B`** (`SubToken-Patram1.5-7B`, verified live HF `sha: 02bef1fe...`, Nov 26 2026, Apache 2.0, OCR 3.0 + SigLIP2 + Olmo-3-7B) across `README.md`, `release/MODEL_CARD_TEMPLATE.md`, `release/MODEL_CARD.md`, `release/LAUNCH_POST_DRAFT.md`, `PLAN.md`, and `PROGRESS.md`.
- **Permanent Upstream Integrity Gate installed:** Appended `Mandatory Upstream Fairness & Attribution Audit` to `AGENTS.md`, created `scripts/audit_upstream_ground_truth.py` → `results/upstream_ground_truth.json`, and wrote `release/ATTRIBUTION_AUDIT.md`.
- **BharatGen fairness + 5 quick fixes applied:**
  - Replaced market-y headings (`Why SubToken vs...`, `Pick Your Build in 5 Seconds`, `Everything Included Free`) with calm research-lab headings (`Baseline Comparison`, `Downloads (2 Primary Builds)`, `Included in This Release`) + added `Built on BharatGen's Architecture` callout crediting 22.5T pretraining, Hybrid MoE (2.4B active), 8-head GQA (`~42 KB/tok`), and DST/MeitY IndiaAI IIT consortium.
  - Corrected OG `bf16` hardware floor (serves at TP1 on 1× 48 GB L40S or 80 GB H100), labeled `bf16` as ground-truth reference (`BhashaBench / ParamBench`), separated spec TDP from live Watts, and re-tagged token `8016` / `special_eog_ids` strictly as GGUF load/converter warnings (`uninspected_gated_or_no_token`).
  - Labeled `S1` top-p strictly apples-to-apples (`89.71%` 8K / `92.33%` 16K vs `Q4` `86.69%` 8K), added explicit `29,296` arithmetic breakdown, added `S2_8.2gib` omission note, removed `chat_template_kwargs` from `llama-cpp-python` `create_chat_completion()` (preventing `TypeError`), and confirmed verbatim Tamil smoke log (`'<சந்தி>\n'` → `'\nசென்னை.'`).
- **Checks (verbatim):** `ruff check: All checks passed!`, `audit_upstream_ground_truth.py` OK, `generate_release_report.py` OK, `Ran 14 tests in 1.255s — OK`, `AUDIT_BAD_HITS: 0`, `PY_SNIPPET_HAS_BAD_KWARG: False`.


## 2026-12-30 — Frontier Lab Research + Editorial Visual Overhaul of `README.md` (4 Unified SVGs + Mermaid)
- **Research synthesized:** Moonshot AI (`Kimi`), `DeepSeek`, `Anthropic` (warm editorial parchment `#FAF8F5`, muted sage/ochre/terracotta, diagrams that teach in 3 seconds), `OpenAI` (radical restraint), and `Unsloth` (layer-by-layer precision heatmaps + KLD Pareto frontier).
- **New data-driven SVGs added to `scripts/generate_release_report.py`:**
  - `release/param2_layer_heatmap.svg` — 60 routed-expert tensors (`blk.1..20 × gate/up/down`) for `S1`, `S2 (Measured)`, and `S2_est (Inverted Control)` directly from `quant_manifest_gate1.json`.
  - `release/indic_token_tax.svg` — 15-script horizontal bar chart (`2.51×` `ta_roman` down to `1.00×` `en`/`hi`) directly from `results/iter_00_fertility.md`.
  - Unified `release/frontier_size_vs_kld.svg` and `release/energy_per_correct.svg` onto the same `#FAF8F5` warm-editorial palette.
- **Redesigned `README.md`:** Friendly visual storytelling (4-step Mermaid pipeline + 3 visual stories + collapsible `<details>` for dense scope/repo sections) while preserving the locked `# SubToken` hero, `Active Release | Coming Next` table, and all BharatGen attribution rules.
- **Checks (verbatim):** `ruff check: All checks passed!`; `generate_release_report.py` generated all 4 XML-valid SVGs + `MODEL_CARD.md`; `heatmap_v1.png` (`32,700` B) & `token_tax_v1.png` (`42,882` B) visually inspected via headless Chrome — zero overlaps or clipping.


## 2026-12-30 — Added All 4 Editorial SVGs + Verified Cost-per-1,000-Words Breakdown to HF `MODEL_CARD.md` & `README.md`
- **Updated:** `release/MODEL_CARD_TEMPLATE.md` → regenerated `release/MODEL_CARD.md`, `README.md`.
- **Added:** Embedded `param2_layer_heatmap.svg` and `indic_token_tax.svg` into `MODEL_CARD.md` (all 4 SVGs now render natively on Hugging Face when uploaded beside `README.md`), plus honest **Real Cost per 1,000 Indic Words** derived strictly from observed L4 `S1` (`47.91 W / 118.83 tok/s = 0.403 J/tok`, `₹0.105/1K tok` @ `₹45/hr`) and RTX 4050 (`23.03 W / 48.32 tok/s = 0.477 J/tok`, `₹0.046/1K tok` @ `₹8/hr`), explicitly noting that quantization preserves the exact 128K tokenizer (identical tokens/word vs `bf16`) while slashing per-token serving cost and cutting `73.5%–82.8%` wasted non-thinking tokens via the embedded template fix.


## 2026-12-30 — Rebranded v1 Primary Builds to `SubParam-9G-dKL` + `SubParam-Max` & Applied Permutation A/B Layouts
- **Naming (Pair 1, BharatGen-compliant):** Flagship `S1_9.0gib` → **`SubParam-9G-dKL`** (`SubParam-9G-dKL.gguf`); clean 4-bit `Q4_K_M_clean` → **`SubParam-Max`** (`SubParam-Max-9.8G.gguf`); v2 queue → **`SubPatram-1.5-7B`** (`bharatgenai/Patram1.5-7B`). Raw JSON log IDs preserved in parentheses for 100% traceability.
- **Section permutations applied:**
  - `README.md` (Permutation A, visual-discovery first + subtle download pull): Locked `# SubToken` hero → `param2_layer_heatmap.svg` immediately above the fold → `Downloads (2 Primary Builds)` + 1-line `llama-server` command → BharatGen callout + `Baseline Comparison` → Mermaid pipeline + `frontier_size_vs_kld.svg` → `energy_per_correct.svg` + template fix → `indic_token_tax.svg` + ₹/1K words → `<details>` Scope & Repo Map.
  - `release/MODEL_CARD_TEMPLATE.md` → `release/MODEL_CARD.md` (Permutation B, HF download velocity + visual proof): BharatGen callout → `Downloads` + `param2_layer_heatmap.svg` → `Run It in 60 Seconds` → `Baseline Comparison` + `frontier_size_vs_kld.svg` → Findings + `energy_per_correct.svg` → `indic_token_tax.svg` + ₹/1K words → Scope → Full Auto-Generated Tables.
- **Updated:** `scripts/generate_release_report.py` (SVG labels), `README.md`, `release/MODEL_CARD_TEMPLATE.md` → `release/MODEL_CARD.md`, `release/NOTICE`, `release/LAUNCH_POST_DRAFT.md`.


## 2026-12-30 — Human Anti-AI Copy Sweep, Friendly Downloads & `How SubParam Works`
- **Updated:** `README.md`, `release/MODEL_CARD_TEMPLATE.md` → regenerated `release/MODEL_CARD.md`, `release/LAUNCH_POST_DRAFT.md`, `scripts/generate_release_report.py` (replaced table-header em-dashes with `-`).
- **Changes:** Renamed pipeline heading to `## How SubParam Works (4-Step Pipeline)` (separating `SubToken` umbrella from `SubParam` release); rewrote `Downloads (2 Builds, Simple Choice)` with plain-English use cases + key stats + clear tradeoffs; stripped all em-dashes (`0` across all 4 release docs) and AI phrasing tells (`Intuitively,`, `did the exact opposite`, `stated plainly`, `stands up to scrutiny`).
- **Checks (verbatim):** `ruff check: All checks passed!`, `generate_release_report.py` OK, `Ran 14 tests in 1.253s — OK`, `em_dashes=0` & `ai_cliches=[]` across all 4 docs.


## 2026-12-30 — Final Precision Sweep (`missing_choices`, `b=0` Scope, Under-Highlighted JSON Stats & Stale Cleanup)
- **Updated:** `README.md`, `release/MODEL_CARD_TEMPLATE.md` → regenerated `release/MODEL_CARD.md`, `scripts/generate_release_report.py` (added `CapHits` column from `budget_hits`), `release/ATTRIBUTION_AUDIT.md`, `PROGRESS.md`, `BENCHMARKS.md`.
- **Precision fixes & newly surfaced verified stats:**
  - Disclosed `indic_boolq` `missing_choices` (`89` missing slots on `S1_9.0gib` `n=1,000` = `77` one-sided high-confidence items + only `6/1,000` (`0.6%`) both-missing defaulted to `'no'`, never skipped).
  - Scoped `b=0` (`-46.7%` tokens, `₹0.02181/correct`, `349.4 J/correct` at `35.6 W`) accurately to GSM8K math (`n=50`) and added `CapHits` (`50/50`, `49/50`, `39/50`, `26/50`).
  - Surfaced **median 16K KLD `0.00977`**, **held-out EN `94.61%` top-p / `p99 0.290`**, and **dual SHA-256s** (`f409304ce3c9...` vs `7a03d0794baa...`) for byte-identical `S2` vs `S2_est`. Intentionally rejected claiming `4K->8K->16K` as single-sequence long-context drift (`llama-perplexity -c 512 --chunks 32` uses independent 512-token chunks).
  - Settled stale lines in `PROGRESS.md` (`ifeval 33.67%`) and `BENCHMARKS.md` (A100 `bf16` reproduction settled), and synced `ATTRIBUTION_AUDIT.md` title to `SubParam` v1.


## 2026-12-30 — Raw-JSONL Diagnostics Integrated (Truncations, Per-Language Spreads & `missing_choices` Mechanics)
- **Updated:** `scripts/generate_release_report.py` (auto-generates `Generation Truncation Diagnostics` & `Per-Language Spread` tables directly from `S1_9.0gib_samples.jsonl`), `README.md`, `release/MODEL_CARD_TEMPLATE.md` → regenerated `release/MODEL_CARD.md`, `release/LAUNCH_POST_DRAFT.md`, `PLAN.md` (added release naming-map note).
- **Verified raw-JSONL findings published:**
  - `indic_boolq` `missing_choice_count > 0` (`83/1,000` = `89` slots on `S1`) scored **`85.5%`** vs **`77.4%`** on clean rows (single-missing = high-confidence survivor; only `6/1,000` both-missing defaulted to `'no'`; `bf16` had `0` via full continuation logprobs).
  - Generation truncations (`finish_reason == "length"`): `gsm8k_indic` `74/300` (`24.7%`) → **`77.0%` (`174/226`) when stopped cleanly**; `triviaqa_en` `68/300` (`22.7%`) → **`67.2%` (`156/232`) clean**; `ifeval` `55/300` (`18.3%`); `gsm8k_indic_roman` `8/120` (`6.7%`).
  - Per-language spread (`15-23 pt` across 10 Indic scripts): `arc_challenge_indic` `or 36.0%` vs `kn 55.0%` (`19.0 pt`), `triviaqa_indic_mcq` `or 61.0%` vs `bn 78.0%` (`17.0 pt`), `indic_boolq` `ta 70.0%` vs `hi 85.0%` (`15.0 pt`), `gsm8k_indic` `mr 46.7%` vs `gu 70.0%` (`23.3 pt`). Odia (`or`) named openly as the primary Indic MCQ calibration target.


## 2026-12-30 — `/prime` + SubParam Launch Channel & 377-Item Empirical Corpus Research
- **Goal:** Map every viable posting channel/subreddit for `SubParam` v1 and collect ≥100 real comparable GGUF/quantization launch posts with real stats.
- **Files created:** `docs/research/2026-12-30-launch-channels-and-corpus.md` (raw API dataset saved to session scratch `launch_corpus_raw.json`).
- **Files updated:** `PROGRESS.md`, `CHANGELOG.md`.
- **Checks & observed results:**
  - Public read-only API collection (`hn.algolia.com`, `dev.to/api`, `huggingface.co/api`, `api.github.com`): **377 real verified records** (`117` Hacker News, `122` Dev.to, `103` Hugging Face, `35` GitHub). Reddit direct JSON returned HTTP 403 and was **not** bypassed; subreddit discovery used web search.
  - Observed gaps: existing `Param2` GGUFs (`militresearch` 934 dl, `arunmcops` 589 dl, `brevitech` 404 dl) have `0` likes combined; `bharatgenai/Patram1.5-7B` already has `16,967` dl / `73` likes; HN has `0` BharatGen/Sarvam GGUF hits across 117 stories.
  - Observed HN winning patterns: titles with concrete digits earn `83.0` vs `43.8` mean pts (`+89.5%`); `46–65` char titles earn `90.6` vs `38.7` mean pts (`2.34×`).


## 2026-12-30 — Published `SubToken` to GitHub + Built Free CPU Hugging Face Uploader
- **Live GitHub Repo:** `https://github.com/neerajs22is-ux/SubToken` (initial root commit `237dfdc`, `241` files, `SECRET_SCAN_CLEAN`, largest tracked file `12.69 MB`, all `.gguf` / `.logits` / `.pt` / `_cache_*.jsonl` / secrets excluded via `.gitignore`).
- **Links updated:** Replaced `<YOUR_GH>` and `<GITHUB_REPO_URL>` with `neerajs22is-ux` / `https://github.com/neerajs22is-ux/SubToken` in `release/MODEL_CARD_TEMPLATE.md` (regenerated `release/MODEL_CARD.md`) and `release/LAUNCH_POST_DRAFT.md`.
- **Hugging Face uploader created:** `colab/SubToken_HF_Upload_CPU.ipynb` (1-cell **FREE CPU** notebook, `0` Colab compute units) clones `neerajs22is-ux/SubToken`, stamps the live HF namespace into `MODEL_CARD.md` → `README.md`, and uploads both winning GGUFs (`SubParam-9G-dKL.gguf` + `SubParam-Max-9.8G.gguf`) plus all 4 SVGs, `param2_chat_template.jinja`, `LICENSE`, `NOTICE`, and `ATTRIBUTION_AUDIT.md` straight from Google Drive.
- **Checks (verbatim):** `generate_release_report.py` OK; `python -m unittest discover -s c:\SubToken\scripts\tests -v` → `Ran 14 tests in 1.293s — OK`; `SECRET_SCAN_CLEAN`; `gh repo create SubToken --public --source=. --remote=origin --push` → `branch 'main' set up to track 'origin/main'`.


## 2026-12-30 — Renamed GitHub Repo to `SubParam` (Under SubToken Umbrella) + Added GitHub Polish & `v1.0.0` Release
- **Skills used:** `github-profile-optimization`, `archive-and-freshness`.
- **Repo renamed:** `neerajs22is-ux/SubToken` -> **`https://github.com/neerajs22is-ux/SubParam`** (so `SubToken` acts as the umbrella initiative and each compressed model gets its own clean repository: `SubParam`, next `SubPatram`).
- **GitHub About & native features added:**
  - Updated About description, clickable Model Card homepage link, and 12 discoverable topics (`gguf`, `llama-cpp`, `quantization`, `moe`, `indic-ai`, `indian-languages`, `bharatgen`, `llm-optimization`, `benchmarking`, `open-weights`, `subtoken`, `apache-2-0`).
  - Added `CITATION.cff` (activates GitHub's native "Cite this repository" sidebar widget), `.github/workflows/ci.yml` (runs 14 unit tests + 4 SVG XML validations on every push/PR), `.github/ISSUE_TEMPLATE/{model_request,bug_report}.md`, `.github/PULL_REQUEST_TEMPLATE.md`, and `CONTRIBUTING.md`.
  - Upgraded `README.md` with restrained `flat-square` Shields.io badges (CI, Apache 2.0, Base Model, Size, Evals, 22 Indic Languages, Open in Colab) and GitHub-native `> [!TIP]` / `> [!IMPORTANT]` callout boxes while keeping the locked `# SubToken` hero, `0` em-dashes, and `0` AI clichés.
  - Updated all GitHub links to `neerajs22is-ux/SubParam` across `release/MODEL_CARD_TEMPLATE.md` -> regenerated `release/MODEL_CARD.md`, `release/LAUNCH_POST_DRAFT.md`, and `colab/SubToken_HF_Upload_CPU.ipynb`.
  - Created GitHub Release **`v1.0.0`** with release notes and SHA-256 verification summary.


## 2026-12-30 — Wired `SubToken` Hugging Face Links + Added Editorial Hero Banner SVG & Hardware Fit Matrix
- **All placeholders cleared (`0` remaining):** Replaced `<YOUR_HF_ORG>` and `<HF_REPO_URL>` with **`SubToken`** / **`https://huggingface.co/SubToken/SubParam-17B-A2.4B-GGUF`** across `README.md`, `release/MODEL_CARD_TEMPLATE.md` -> regenerated `release/MODEL_CARD.md`, `release/LAUNCH_POST_DRAFT.md`, `colab/SubToken_HF_Upload_CPU.ipynb`, and GitHub repo About homepage.
- **Visual storefront upgrade:**
  - Created `release/subparam_hero_banner.svg` (`1200x340` dark-obsidian/amber/teal editorial banner with 4 verified KPI cards and `blk.1..20` sensitivity bar strip; visually verified via headless Chrome `hero_banner.png`, zero overlaps).
  - Updated `README.md` with centered `# SubToken - SubParam` hero block, Hugging Face + Release + Stars + CI + Colab Shields.io badges, and a 4-tier **Will It Run on Your Hardware?** compatibility matrix (`6 GB` / `12 GB` / `16-24 GB` / `16 GB+ Apple Silicon`).
  - Updated `.github/workflows/ci.yml` to validate all 5 SVGs and updated `v1.0.0` GitHub Release notes with the live HF link.


## 2026-12-30 — Deep Pattern Mining (377 Posts) & Platform-by-Platform Launch Post Pack
- **Goal:** Mine engagement/discussion/conversion patterns across the 377-item corpus and draft copy-edited, virality-checked posts for every target platform.
- **Files created:** `release/PLATFORM_LAUNCH_POSTS.md` (pattern analysis + 16 tailored platform post drafts + 4-Judge LinkedIn virality scoreboard: `4/4 PASS`).
- **Files updated:** `PROGRESS.md`, `CHANGELOG.md`.
- **Key mined patterns:**
  - HN (`n=117`): titles with digits earn `83.0` vs `43.8` mean pts; `7–10` words peak (`88.8` mean); hardware-specific lifts median `3.0 → 11.0`; first-person lifts discussion ratio to `0.39`.
  - Dev.to (`n=122`): `11–20` min deep-dives hit median `10.0` reactions vs `0.5` for `1–4` min (`20×`); `#llamacpp` (`11.0`) / `#cuda` (`10.0`) / `#ollama` (`4.0`) massively outperform `#gguf` (`0.0`) and `#quantization` (`0.0`).
  - HF (`n=103`): original BharatGen repos convert `55–96` likes/1K dl vs `0.01–1.7` for bulk auto-quants.
  - GitHub (`n=35`): `MoE`-specific repos hit median `1,505` stars; exact hardware/RAM/VRAM specs hit median `829` stars.


## 2026-12-30 — Editorial Luxury Hero Banner Redesign + Top-Repo Benchmarked GitHub About
- **Skill used:** `high-end-visual-design` (Editorial Luxury + Editorial Split + Double-Bezel architecture).
- **Redesigned `release/subparam_hero_banner.svg`:** Replaced dark neon SaaS banner with a warm archival parchment (`#FDFBF7`) Double-Bezel monograph plate (`#EFEAE0` outer shell, subtle fractal paper grain, editorial serif `SubParam by SubToken`, 3 hairline Swiss metrics, and a recessed `FIG. 01 · LAYER SENSITIVITY` `blk.1-20` specimen). Visually verified via headless Chrome (`hero_banner_v3.png`, zero overlaps).
- **Benchmarked top 8 AI GitHub repos (`unsloth`, `llama.cpp`, `vllm`, `nanoGPT`, `ollama`, `Kimi-K2`, `transformers`)** and tightened GitHub About to 145 chars: `Run BharatGen's 17B Param2 MoE in 9.00 GiB on laptops and single GPUs. dKL-probed GGUFs, 22-language evals, and live power telemetry by SubToken.`


## 2026-12-30 — Launch Copy Tightening & Findings-First Hierarchy
- **Goal:** Apply user feedback across all launch posts: lead with punchy `"I compressed and benchmarked BharatGen's Param2 down to 9.00 GiB across 29,296 logged rows."` opener, tighten LinkedIn for faster mobile scanning, and place headline stats + findings strictly above downloads/links across `r/LocalLLaMA` and sibling posts.
- **Files updated:** `release/PLATFORM_LAUNCH_POSTS.md`, `release/LAUNCH_POST_DRAFT.md`, `CHANGELOG.md`.


## 2026-12-30 — Added README Comparison Tables & Distinct Visual Pairing Map
- **Goal:** Give readers instant side-by-side comparisons and distinct chart pairings per platform using verified tables from `README.md` (audited against `ATTRIBUTION_AUDIT.md`).
- **Files updated:** `release/PLATFORM_LAUNCH_POSTS.md` (Visual & Comparison-Table Pairing Map, 5-slide LinkedIn PDF carousel option, Baseline Comparison table in `r/LocalLLaMA`, Template Fix table in `r/LocalLLM`/`r/ollama`/`r/OpenWebUI`, Indic Script Cost table in `r/IndiaAI`/`r/AI_India`), `CHANGELOG.md`.


## 2026-12-30 — Published `SubToken/SubParam-17B-A2.4B-GGUF` Live on Hugging Face
- **Live Hugging Face Repo:** `https://huggingface.co/SubToken/SubParam-17B-A2.4B-GGUF` (Public, Apache 2.0, commit `4505b4f`).
- **Uploaded & verified (10/10 files on `main`):** `README.md` (full Model Card), `subparam_hero_banner.svg`, `param2_layer_heatmap.svg`, `frontier_size_vs_kld.svg`, `energy_per_correct.svg`, `indic_token_tax.svg`, `param2_chat_template.jinja`, `LICENSE`, `NOTICE`, and `ATTRIBUTION_AUDIT.md`.
- **Remaining v1 step:** Run `colab/SubToken_HF_Upload_CPU.ipynb` (free CPU, `0` Colab units) to upload the two large GGUF binaries (`SubParam-9G-dKL.gguf` `9.00 GiB` + `SubParam-Max-9.8G.gguf` `9.82 GiB`) directly from Google Drive.


## 2026-12-30 — v1 (`SubParam`) 100% Shipped & Bit-Exact Verified Live
- **Live Hugging Face API check (`https://huggingface.co/api/models/SubToken/SubParam-17B-A2.4B-GGUF/tree/main`):**
  - `SubParam-9G-dKL.gguf`: **`8.997 GiB`**, LFS SHA-256 **`6af257fee7ff...`** (bit-exact match to `MODEL_CARD.md` & `quant_manifest_gate1.json`).
  - `SubParam-Max-9.8G.gguf`: **`9.82 GiB`**, LFS SHA-256 **`5f39916a6e73...`**.
  - All 10 release assets (`README.md`, 5 SVGs, `param2_chat_template.jinja`, `LICENSE`, `NOTICE`, `ATTRIBUTION_AUDIT.md`) confirmed live.
- **Live GitHub (`https://github.com/neerajs22is-ux/SubParam`):** Release `v1.0.0` live; GitHub Actions `CI` (`52724602286`) `completed · success` (`16s`).
