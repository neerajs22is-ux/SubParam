# Progress

**Updated:** 2026-12-30
**Phase:** **v1 (`SubParam`: `SubParam-9G-dKL` + `SubParam-Max`) LIVE ON BOTH GITHUB (`https://github.com/neerajs22is-ux/SubParam`, `v1.0.0`) AND HUGGING FACE (`https://huggingface.co/SubToken/SubParam-17B-A2.4B-GGUF`, commit `4505b4f`: Model Card + 5 SVGs + template + LICENSE + NOTICE + Attribution Audit).** Only remaining v1 action: run 1-cell FREE CPU Colab uploader (`colab/SubToken_HF_Upload_CPU.ipynb`, `0` units) to push the 2 GGUF weight files (`18.82 GiB`) straight from Google Drive. **Next: v2 `SubPatram-1.5-7B` (`bharatgenai/Patram1.5-7B`).**
**Health:** Upstream Integrity Gate live (`AGENTS.md`, `scripts/audit_upstream_ground_truth.py`, `results/upstream_ground_truth.json`, `release/ATTRIBUTION_AUDIT.md`); 4 unified warm-editorial SVGs (`param2_layer_heatmap.svg`, `indic_token_tax.svg`, `frontier_size_vs_kld.svg`, `energy_per_correct.svg`) visually verified via headless Chrome (zero overlaps); `ruff: PASS`, `14/14 unittest: PASS`, `AUDIT_BAD_HITS: 0`. `0 active Colab sessions`, `0/hr`, **`~346+` Colab units left** for **`Patram1.5-7B`**.
- **Launch research & 377-item empirical corpus (2026-12-30):** Saved `docs/research/2026-12-30-launch-channels-and-corpus.md` (`117` HN, `122` Dev.to, `103` HF, `35` GitHub real records + tiered matrix of 25+ subreddits, 7 Discords, newsletters & aggregators). Key signal: existing `Param2` GGUFs have `0` likes combined; `Patram1.5-7B` already has `16,967` dl / `73` likes.
- **Pattern analysis & copy-edited post pack (2026-12-30):** Saved `release/PLATFORM_LAUNCH_POSTS.md` (16 tailored posts: LinkedIn `4/4 PASS`, HN, `r/LocalLLaMA`, `r/LocalLLM`/`r/ollama`/`r/OpenWebUI`, `r/IndiaAI`/`r/AI_India`, `r/developersIndia`, `r/MachineLearning`, `r/nvidia`/`r/GamingLaptops`, `r/indianstartups`, `r/LanguageTechnology`/`r/NLP`, `r/Btechtards`/`r/IndiaTech`, X 5-tweet thread, Dev.to blueprint, Discord drop, GitHub description, newsletter pitch).
- **Compression-method repo audit (2026-12-29):** The current plan already covers mixed-precision weights, expert-routing analysis, reasoning-token controls, and KV cache quantization; KVBits is explicitly skipped because the cache is small against the weights. NanoQuant and BitNet do not directly support conversion of this `bailingmoe2` checkpoint; TurboQuant is KV-only and not in the documented mainline llama.cpp cache types. P4 is 80.9% smaller but fails the KLD gate (`0.19367`); P1/P2 still show material task-specific losses. Recommendation: finish Gate 0/1 before adding new compression runtimes. Detailed audit: `docs/archive/2026-12-29-param2-compression-method-audit.md`.
- **Bonus `run.log` finding (128-chunk `bf16` `imatrix` PPL):** English `4.6705 ± 0.07085` vs Indic+romanized **`6.4349 ± 0.09685` (`+37.8%` harder!)** — direct evidence Param2 is much less confident on Indic than English. All 3 winning GGUFs confirmed copied to `MyDrive/SubToken/l4_quant_factory/quants/` (`Q4_K_M_clean`, `P1_conservative`, `P2_balanced`).
- **L4 QuantFactory summary (`kl_cliff_report.md`, 16 Indic chunks vs `bf16` `PPL=7.840`):** `P1_conservative` (`9.178 GiB`): **`Mean KLD=0.04695` (`-42.1%` vs `Q4_K_M_clean`), `PPL=7.936`, `Same top-p=90.29%`** (`WATCH`); `P2_balanced` (`8.190 GiB`, `-1.63 GiB`): **`Mean KLD=0.07406` (`-8.7%` vs `Q4_K_M_clean`), `Same top-p=87.43%`** (`WATCH`); `Q4_K_M_clean` (`9.820 GiB`): `0.08113`, `86.69%`; `P3_aggressive_8gb` (`7.194 GiB`): `0.12149`, `84.24%`; `P4_ultra_edge` (`6.210 GiB`, `-80.9%` vs bf16): `0.19367` (beats `Q3_K_M_en_im` `0.20730` while `-1.59 GiB` smaller, `Max KLD=5.34` vs `10.66`); `Q3_K_M_indic_im` (`7.799 GiB`): `0.19925` vs EN `0.20730`. L4 KV bench (`Q4_K_M_clean`, `d=4096`): `f16` `5005/122.59`, `q8_0` `4811/120.81`, `q4_0` `4702/121.10 tok/s`.

## Done
- **Single A100 bf16 baseline (`results/a100_baseline/`, `26.39` units total, `173.61` left on Account 1):**
  - `bf16_samples.jsonl`: **`9,788/9,788` unique items** verified.
  - **Layer A bf16 reference (`lm_eval_continuation_ll`):**
    - `winogrande`: **`68.7%`** (HF card `67.96%`, **`+0.7 pt` exact match!**)
    - `indic_boolq`: **`79.8%`** (`acc_norm 72.3%`)
    - `triviaqa_indic_mcq`: **`72.3%`**
    - `sanskriti`: **`71.4%`** (`acc_norm 72.3%`)
    - `hellaswag_hi`: **`46.3%`** (`acc_norm 53.8%`)
    - `mmlu_hi`: **`46.1%`**
    - `arc_challenge_indic`: **`32.4%`** (`acc_norm 33.8%`) — *matches `bharatgen.com`'s `36.37%` table, NOT the HF card's `90.1%`!*
    - `truthfulqa_mc1`: **`26.3%`** (`acc_norm 33.0%`)
    - `logiqa`: **`28.6%`** (`acc_norm 34.1%`)
    - `triviaqa_en`: `23.7%` (verbose `# Understanding the request` prose truncated at `max_new_tokens=48`)
    - `ifeval`: **`33.67%` (`101/300`, exact 25/25 strict; HF card `34.05%`)** — graded in `results/iter_01/ifeval_strict.json` & `results/ifeval_strict_ggufs.json`
  - **Layer B bf16 reference:**
    - `when2call`: **`34.0%`** (`acc_norm 38.3%`)
    - `gsm8k_indic`: **`35.7%`** (`137.3` think / `50.1` ans = **`73.3%` thinking**)
    - `gsm8k_indic_roman`: **`21.7%`** (`131.8` think / `59.9` ans = **`68.8%` thinking**)
  - **HEADLINE Rung 2 discovery (`results/a100_baseline/router_report.md`, 20 `Param2MoEGate` layers, 60/group):**
    - **Massive cross-lingual expert partitioning:** `hi_vs_en` top-16 Jaccard = **`0.3372`**, `kn_vs_en` = **`0.3361`**, `ta_vs_en` = **`0.3266`**, `domain:math_vs_en` = **`0.2623`** — while Indic-to-Indic overlap is **~2× higher** (`kn_vs_hi` = **`0.6913`**, `ta_vs_hi` = **`0.5942`**)!
    - **`195 / 1,280` routed experts (`15.2%`)** carry **`< 0.5%` Indic traffic** (up to **`21/64` = `33%`** in Layer 20: `[0, 11, 4, 3, 3, 3, 9, 7, 13, 16, 19, 13, 14, 9, 4, 11, 9, 17, 9, 21]`).
  - Phase 3 teacher logits saved: `results/a100_baseline/teacher_calib_top16.pt` (`300` stratified rows).
- **CPU-only idempotent `iter_01` pipeline (`scripts/iter_01_pipeline.py` + `scripts/iter_01/`, ₹0 spent):**
  - Strict pure-Python JSON schema validators (`schemas.py`): enforce `hard_pruning_enabled=False`, all 1,280 unique slots, 64-hex SHA-256 lineage, and `unimplemented_constraints == []`.
  - **Stage 1 (`results/iter_01/router_pareto.{json,md}`):** weight-based top-16 Jaccard Indic↔Indic **`0.6500`** vs Indic↔EN **`0.2977`** (**`2.183×`** separation); cold-tail (`<0.5%` Indic share) = **`202 / 1,280` (`15.78%`)**, `26` English-hot (`>1.5%` EN). Tier split (all 1,280 experts retained): `T0_HOT=188`, `T1_WARM=572`, `T2_COOL=297`, `T3_COLD=223`. Pareto frontier: `P0 10.64 GB (69.0%)` → `P1 9.07 GB (73.5%)` → `P2 7.59 GB (77.9%)` → `P3 6.95 GB (79.7%, 4.96 GB hot-resident)` → `P4 5.98 GB (82.6%, 4.29 GB hot-resident)`.
  - **Stage 2 (`results/iter_01/{indic,en}_imatrix_corpus.txt` + `imatrix_manifest.json`):** Indic `580` NFC blocks / `36,459` words / `451,258` B (`sha256: 510b51167530...`); matched-budget EN control `553` blocks (`79`/task × 7 EN tasks) / `63,002` words / `436,431` B (`sha256: f8c7d9d12692...`), ratio **`0.9671`** (within `[0.85, 1.15]`).
  - **Stage 3 (`results/iter_01/ifeval_strict.{json,md}`):** all **25/25** IFEval constraint types (`452` constraints, `0` unimplemented). **`prompt_level_strict = 33.67%` (`101/300`, 95% CI `[28.56, 39.19]`)** — **only `-0.38 pt` from BharatGen's HF card `34.05%`!** `inst_level_strict = 46.90%` (`212/452`, CI `[42.35, 51.51]`).
  - **Stage 4 (`scripts/iter_01/tensor_type_gen.py` → `results/iter_01/tensor_types_P{1..4}.txt`, `tensor_type_manifest.json`, `tensor_type_summary.md`):** `107` anchor tensors pinned to `Q6_K` + `60` fused 3D routed-expert tensors (`blk.1..20.ffn_{gate,up,down}_exps.weight`), anchored regexes `^<escaped_name>$=<GGML_TYPE>`, zero hard pruning. Layer buckets: `DENSE_GUARD=4` (`blk.1,2,4,20`), `MODERATE=10` (`blk.3,5,6,7,8,13,14,15,16,17`), `SPARSE_COLD=6` (`blk.9,10,11,12,18,19`). Verified `167/167` exact overrides matched (vs `Q8_0` base) with `0` invalid/errors in `llama-quantize.exe --dry-run` build `13747` (`IQ3_XS`/`IQ3_M`/`IQ2_M` rejected as tensor-level types → replaced with `IQ3_S`/`IQ3_XXS`/`IQ2_S`/`IQ2_XS`).
  - Verified: `py_compile: PASS`, `ruff: 0 errors`, `10/10` `unittest` PASS, double-run `artifact_checksums.json` (13 files, LF endings) byte-identical.
- **Hardened Plan v2 docs & Colab factory (`PLAN.md`, `colab/SubToken_L4_QuantFactory.ipynb`):**
  - `PLAN.md` updated with Hardened Plan v2 (fused 3D `bailingmoe2` layer-wise recipes, single-source `bf16_param2.gguf` lineage, zero `--allow-requantize`, KL cliff gate, separate KV-cache bench) + generic `Phase 3.5: LoRA turbochargers (optional, gated)` placeholder.
  - `colab/SubToken_L4_QuantFactory.ipynb` (`nbformat=4`, 6 cells, hardened via **2 shift-left passes**): Cell 1 Drive check (10 inputs), switch CPU→L4 **once** before Cells 2–5, Cell 2 fails closed if `< 20 GiB` VRAM + `-DCMAKE_CUDA_ARCHITECTURES=native` + editable `gguf-py` + `patch_llama_cpp_param2.py` before `convert_hf_to_gguf.py` + overwrites both `tokenizer_config.json` and standalone `chat_template.jinja` + asserts `enable_thinking is false`, `292` tensors, `output.weight` + deletes `/content/param2_bf16`, Cell 3 uses `-ngl 99 -ncmoe 12` for both `llama-imatrix --output-format gguf -c 512 --chunks 128` (`indic=153`, `en=230` chunks) and `/content/bf16_ref.logits` (`--chunks 16`), Cell 4 uses `base_type: 'Q4_K_M'` for all `P1`–`P4` (zero `--allow-requantize`, `>= 55 GiB` disk check, deletes `bf16` after all 7 GGUFs verify), Cell 5 uses verified `llama-perplexity --kl-divergence` regexes + parsed `kv_cache_bench.md` + `COPY_PASSING_TO_DRIVE = True` (`>= 5 GiB` Drive free buffer) + `AUTO_UNASSIGN = True` in `finally:`. Cells 2–4 also log tracebacks to `run.log` and call `runtime.unassign()` on error.
  - Upload bundle staged in `C:\Users\91973\Downloads\SubToken_L4_Upload\` (`11` files, `ALL_SHA256_MATCH=True`).
  - `scripts/patch_llama_cpp_param2.py`: standalone idempotent converter patch (provenance: `militresearch/Param2-17B-A2.4B-Thinking-GGUF`), verified on mock `llama.cpp/conversion/{__init__.py,bailingmoe.py}`.
- **Local KV-cache & load-mode benchmark (`scripts/iter_02_local_kv_bench.py` → `results/iter_02_local_kv_bench.{json,md}`, ₹0):**
  - `Q4_K_M`, `-ngl 99 -ncmoe 12 -p 512 -n 128 -r 2` (`llama-bench` build `13747`, uses `-lm` not `--mmap 0`):
    - `f16_lm_auto`: `pp512=439.80 ± 32.29`, `tg128=40.05 ± 5.22`, VRAM `5629.0 MiB`, RAM `8670 MiB`, peak temp `80.0 C`
    - `q8_0_lm_auto`: `pp512=386.89 ± 64.11`, `tg128=40.04 ± 0.86`, VRAM `5630.0 MiB`, RAM `8317 MiB` (`-353 MiB`), peak temp `84.0 C`
    - `q4_0_lm_auto`: `pp512=443.28 ± 38.64`, `tg128=48.32 ± 1.18`, VRAM `5626.0 MiB`, RAM `8172 MiB` (`-498 MiB`), peak temp `86.0 C`
    - `q8_0_lm_none`: `ERR(3221226505)` — `CUDA error: shared object initialization failed` in `ggml_cuda_mul_mat_q` (`mmq.cu:311`), VRAM `5608.0 MiB`, RAM `5578 MiB`. Keep `-lm auto` on this 6 GB laptop.

## Active Decisions
- **Rung 2 = GO (language-aware mixed precision & pruning):** cross-lingual Jaccard (`0.33` Indic-vs-EN vs `0.69` Indic-vs-Indic) proves strong language specialization despite uniform within-Indic entropy (`0.915`).
- Accuracy bound: within 1 point of bf16 on Layer A aggregate (`PLAN.md`).
- No more A100 sessions needed — everything from here runs **locally (₹0)** or on **Colab L4/T4**.

## Open Gaps / Blockers
- Spot-check `gsm8k_indic` bf16 vs Q4 gap (`35.7%` vs `80.0%`).
- `triviaqa_en` truncated at 48 tokens because of `# Understanding the request` prose; re-score on L4 only if needed for apples-to-apples comparisons.

## Next
1. **Push the 2 GGUF weight files from Google Drive to HF (`SubToken/SubParam-17B-A2.4B-GGUF`):** Run `colab/SubToken_HF_Upload_CPU.ipynb` on a **FREE CPU** Colab runtime (`0` GPU units) to upload `SubParam-9G-dKL.gguf` (`9.00 GiB`) + `SubParam-Max-9.8G.gguf` (`9.82 GiB`) straight from Google Drive (Model Card + 5 SVGs + LICENSE + NOTICE + template are already live at commit `4505b4f`).
2. **Launch v2 (`SubToken-Patram1.5-7B`):** Start `bharatgenai/Patram1.5-7B` (OCR 3.0 + SigLIP2 + Olmo-3-7B, Path A + Path B approved in `PLAN.md`) using saved `~346+` Colab units.

## Runnable Commands
- Run idempotent `iter_01` pipeline: `python scripts/iter_01_pipeline.py`
- Run `iter_01` unit & idempotency tests: `python -m unittest discover -s scripts/tests -v`
- Run local KV-cache & load-mode bench: `python scripts/iter_02_local_kv_bench.py`
- Build frozen suite: `python scripts/build_frozen_suite.py`
- Local bench sweep: `python scripts/run_local_bench.py`
- Local eval (resumable): `python scripts/run_eval.py --run-id iter_00_tier_L --suite evals/tier_L.jsonl --ncmoe 12 --resume`
