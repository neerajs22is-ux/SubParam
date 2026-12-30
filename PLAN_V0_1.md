# SubToken — Version 0.1 Plan (3-Lever Competition-Beating Stack)

**Status:** SUPERSEDED by **Master Plan v1.0 (`SubToken-Param2-Edge-RL`)** in `PLAN.md` (2026-12-29). Kept for history.
**Base model:** `bharatgenai/Param2-17B-A2.4B-Thinking` (17.4B total / 2.4B active Hybrid MoE, Apache 2.0, `bailingmoe2`).
**Naming compliance:** `SubToken-Param2-...` (complies with `bharatgen.com/licence/#names`).
**Budget available:** `165.06` units on Account 1 + `~200` on Account 2 = **`~365` units** (`~133` L4-hours at observed **`2.73 units/hr`**).

---

## Starting Baseline (Measured on `tier_P`, `3,140` items)

| Model | Size (GiB) | Layer A macro | Paired vs `Q4_K_M_clean` | `IFEval` strict | `arc_challenge_indic` | `gsm8k_indic` (`think/ans`, `len`) | `gsm8k_indic_roman` | `when2call` |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `Q4_K_M_clean` | `9.82` | `50.76%` | baseline | `60.0%` | `50.7%` | `59.0%` (`305/46`, `17` trunc) | `17.5%` | `22.0%` |
| `P1_conservative` | `9.18` | `50.94%` | `-0.22 pt` | **`66.0%`** | `41.3%` | `47.0%` (`313/87`, `32` trunc) | **`37.5%`** | `17.0%` |
| `P2_balanced` | `8.19` | `48.39%` | `-2.68 pt` | `58.0%` | `36.3%` | `48.0%` (`310/84`, `36` trunc) | `35.0%` | `26.0%` |

**Other observed facts driving this plan:**
- `Param2 bf16` `imatrix` PPL: **English `4.6705`** vs **Indic+romanized `6.4349`** (**`+37.8%` harder** before any quantization).
- `Q4_K_M_clean` spends **`86.9%`** of `gsm8k_indic` output tokens inside `<think>` (`305` think / `46` ans), with `17–36%` hitting the 512-token truncation wall.
- L4 KV-cache bench (`d=4096`): `q4_0` uses **4× less KV memory** with **`~1.2%` decode penalty** (`121.1` vs `122.6 tok/s`).
- `P1`/`P2` dropped `arc_challenge_indic` across all 10 languages (`miss=0` on `P2`), proving hand-picked cold-count buckets hurt reasoning layers (`blk.9..12`, `blk.18..19`).

---

## Target Milestone (To Be Finalized With Your Details)
Combine **memory + tokens + accuracy** into one open-source, reproducible flagship release that decisively beats community `Q4_K_M_clean` across **three axes simultaneously**:
1. **Smaller footprint** (target TBD: e.g., `~7.5–8.5 GiB` with zero accuracy drop, vs `9.82 GiB` `Q4_K_M_clean`).
2. **Dramatically fewer tokens & lower latency** (target TBD: e.g., `60–75%` fewer thinking tokens on reasoning tasks, cutting `₹/correct answer` by `2–4×`).
3. **Measurably higher task accuracy** on Param2's weakest high-value benchmarks (`gsm8k_indic`, `gsm8k_indic_roman`, `when2call`, `ifeval`, plus recovering `arc_challenge_indic`).

*(Exact target numbers will be pre-registered once we lock v1.0 after your input.)*

---

## Lever 1 — Rung 3: Concise Reasoning (`--reasoning-budget` & Early-Stop)
- **Feasibility:** **High** (zero training; `llama-server` build `b20d25c0` already ships `--reasoning-budget N` and `--reasoning-budget-message`).
- **What we do:**
  1. **Local ₹0 sweep** on `models/Param2-17B-A2.4B-Thinking-Q4_K_M.gguf` across `budget in [64, 128, 192, 256, -1]` on `gsm8k_indic` (`tier_L` `40–100` items) and `gsm8k_indic_roman`.
  2. Test concise system-prompt steering + `--reasoning-budget-message` (cleanly closing `<think>` before ramble loops).
  3. Record the **accuracy vs. thinking-token vs. latency vs. ₹/correct-answer curve** per language.
- **Estimated cost:** **₹0** locally (`~10–20 min`); optional L4 confirmation (`< 0.5` units).
- **Kill / pivot gate:** If hard budget caps hurt `gsm8k_indic` accuracy below baseline, use soft budget + **Lever 3 concise-CoT LoRA** to teach short reasoning natively.

---

## Lever 2 — Sensitivity-Optimal Quantization (`--dkl-probe` + `--target-size`)
- **Feasibility:** **High** (uses built-in `llama.cpp` `b20d25c0` features: `llama-imatrix --dkl-probe` + `llama-quantize --target-size ... --target-scoring measured`).
- **What we do:**
  1. Run `llama-imatrix --dkl-probe` on our matched-budget `indic_imatrix_corpus.txt` (with **`Q6_K` anchors** preserved) to **measure exact per-tensor KL sensitivity** instead of guessing cold-count buckets.
  2. Generate candidates at 2–3 target sizes (e.g., `8.5 GiB`, `8.0 GiB`, `7.5 GiB`) directly from single-source `bf16` (no `--allow-requantize`).
  3. Verify `arc_challenge_indic` stays flat (within noise of `Q4_K_M_clean`) on `tier_P` before selecting the base quant for Lever 3.
- **Estimated cost:** **`~3–6` L4 units** (`~1–2 hr` at `2.73/hr`).
- **Kill / pivot gate:** If `--dkl-probe` still drops `arc_challenge_indic` below `8.5 GiB`, lock the best non-regressing quant (e.g. `P1`-class `~9.0 GiB` with `blk.9..12, 18..19` protected) and shift effort to Lever 3.

---

## Lever 3 — Phase 3.5: Targeted Post-Quant Recovery & Concise-CoT LoRA
- **Feasibility:** **High** for **2.4B active-param QLoRA / LoRA** on 1× L4 (`24 GB` VRAM), using our remaining `~350+` Colab units (`~125+` L4 hours). *Exact LoRA targets, datasets, and training recipe to be designed with your input.*
- **High-leverage focus areas (from observed `tier_P` weak spots):**
  1. **Concise CoT / reasoning-length compression:** teach Param2 to solve math in ~`75–120` thinking tokens instead of `305+` (kills 512-token truncation!).
  2. **Indic + romanized math (`gsm8k_indic_roman 17.5%` → huge headroom).**
  3. **Structured tool calling (`when2call 22.0%` → huge headroom).**
  4. **Instruction following (`ifeval strict 60–66%`) & post-quant recovery** (recovering any residual gap vs. `bf16` using our saved `teacher_calib_top16.pt` logits or verified data).
- **Important engineering check before coding Lever 3:** Confirm exact PEFT/LoRA training support + `bf16 → merged → GGUF` export path for `Param2MoEForCausalLM` (`transformers==4.52.3`, custom code, `32 GB` weights fit L4 only via **4-bit QLoRA** or layer offload; **one short A100 burst is only needed if 4-bit QLoRA fails**).
- **Estimated cost:** **~`15–40` L4 units** (`~5–15 hr`, small focused datasets + fast iteration; fits easily inside `~365` total units!).
- **Final proof:** Run full **`tier_F` (`9,788` items)** comparing:
  - Community `Q4_K_M_clean` (baseline)
  - Best Lever 1+2 (zero-training)
  - Final Lever 1+2+3 (`SubToken-Param2` flagship)

---

## Open Details Needed From You (To Turn v0.1 → Locked v1.0)
1. **Primary headline metric:** Which wins matter most to you — **(a)** total size reduction (`≤ 8 GiB` / `≤ 6 GiB`), **(b)** `2–4×` token & ₹/answer cut, **(c)** `+10 to +25 pt` accuracy jump on Indic math/tool-calling/IFEval, or **(d)** balanced win on all 3?
2. **Exact task priorities:** Keep all 11 Layer A + 3 Layer B tasks, or double down on specific enterprise use cases (e.g., Indic math, Hinglish chat, JSON/tool-calling, RAG)?
3. **Training appetite for Lever 3:** Pure zero-training first (finish Levers 1–2 before any LoRA), or green-light preparing Lever 3 datasets in parallel right away?
4. **Target device priority:** L4/cloud serving (`₹/1M tokens`), `8 GB` laptop, or smartphone?
