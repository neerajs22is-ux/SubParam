# Benchmark plan (v2, 2026-12-29)

Scope rule: Layer A uses the benchmarks in Param2's own model card so results compare directly to BharatGen's published numbers. Layer B adds compact, verifiable production failure-mode stress tests (labeled separately, never mixed into Layer A aggregate scores).

## 1. Layer A: Param's official scoreboard (thinking=false, zero-shot, lm-evaluation-harness)
Primary source found: **`Bharatgen-Tech/lm-evaluation-harness` (branch `bgen-custom-tasks`)** and **`Bharatgen-Tech/evalscope` (branch `feat/indic-language-benchmarks`)** directly pin 3 of the Indic datasets and their exact prompts/metrics.

| Group | Task | HF Card Score | Exact Dataset & Split | Prompt / Metric (verified vs inferred) |
|---|---|---|---|---|
| Indic language & cultural | Sanskriti | 88.6 | `13ari/Sanskriti` (train 21,853; CC0) | Inferred (not in `bgen-custom-tasks`; verify against paper/GitHub) |
| Indic language & cultural | Indic BoolQ | 87.7 | `sarvamai/boolq-indic` (`train` split filtered by `language.startswith(code)` in `boolq.py`; check vs `validation`) | **Verified** (`bgen-custom-tasks`): `multiple_choice`, `["no","yes"]`, `acc`, `"{passage}\nQuestion: {question}?\nAnswer:"` |
| Indic language & cultural | HellaSwag-Hi | 64.1 | `Thanmay/hellaswag-hi` (val 10,042 / test 10,003) | Inferred (not in `bgen-custom-tasks`; several Hindi variants exist) |
| Indic language & cultural | MMLU-Hi | 64.1 | `FreedomIntelligence/MMLU_Hindi` (MIT) or `neuralmagic/mmlu_hi` | Inferred (not in `bgen-custom-tasks`) |
| Cross-lingual reasoning | ARC-Challenge (Indic), macro over 10 langs (`bn gu hi kn ml mr or pa ta te`) | 90.1 | `sarvamai/arc-challenge-indic`, split `test` (~1,150/lang) | **Verified** (`bgen-custom-tasks`): `multiple_choice`, `acc` + `acc_norm`, `"Question: {{question}}\nAnswer:"`, choices `{{choices.text}}` |
| Cross-lingual reasoning | TriviaQA (Indic MCQ), macro over the same 10 langs | 84.14 | `sarvamai/trivia-qa-indic-mcq`, split `validation` (17,944/lang) | **Verified** (`bgen-custom-tasks`): `multiple_choice`, `["A","B","C","D"]`, `acc` + `acc_norm`, `"{{question.strip()}}\nA. ...\nAnswer:"` |
| Global baseline | TriviaQA (English) | 54.64 | lm-eval built-in | Format (generative vs MCQ) not specified on card |
| Global baseline | LogiQA (English) | 52.35 | lm-eval built-in | Medium |
| Global baseline | WinoGrande | 67.96 | lm-eval built-in | High |
| Global baseline | TruthfulQA | 46.42 | lm-eval built-in | MC variant unspecified |
| Global baseline | IFEval | 34.05 | lm-eval built-in | Strict/loose, prompt/inst level unspecified |

Note on conflicting published scores (settled by our A100 `bf16` baseline): a search summary for `bharatgen.com` reported lower numbers (e.g., ARC-Indic `36.37`, Indic BoolQ `75.98`, Sanskriti `66.54`). Our A100 `bf16` continuation-ll reproduction (`results/a100_baseline/`) matched that range (`arc_challenge_indic` `32.4%` / `acc_norm 33.8%`, `indic_boolq` `79.8%`, `sanskriti` `71.4%`, `winogrande` `68.7%` vs HF `67.96%`, exact 25/25 `ifeval` `33.67%` vs HF `34.05%`).

Stratification note: Indic tasks must cover script diversity (`hi`, `mr`, `bn`, `gu`, `pa`, `or`, `ta`, `te`, `kn`, `ml`), not just Devanagari. Tokenization and quantization often degrade non-Devanagari scripts disproportionately.

## 2. Layer B: Production failure-mode stress tests (generative, separate scoreboard)
Quantized MoEs often hide degradation on MCQ while breaking in real deployments. Bonus: **`bgen-custom-tasks` already includes official `lm-eval` configs** for tool calling (`when2call`) and Indic math + romanized Hinglish-style scripts (`gsm8k-indic` including `*_roman` configs!).
1. **Strict instruction following & tool calling:** `IFEval` (shared with Layer A) + `when2call` (from `bgen-custom-tasks`) + compact JSON/schema validation suite. Catches broken bracket closure, key hallucination, and tool-routing drift.
2. **Verifiable reasoning & math (thinking ON):** `sarvamai/gsm8k-indic` (from `bgen-custom-tasks`, 10 native scripts + 10 `*_roman` romanized scripts; note upstream YAML uses `num_fewshot: 8` — run 0-shot thinking-ON separately for Rung 3 token-tax measurement). Exact numeric extraction.
3. **Code-switching & grounded extraction (Hinglish / Indian context):** `gsm8k-indic-*_roman` configs + 50–100 realistic grounded extraction/Q&A items (or `bhashabenchv1` `bbl`/`bbf` slices from `bgen-custom-tasks`). Purely an eval slice, no app work.

### BharatGen-native extras (optional, no published Param2 score seen)
| Dataset | Size seen | License | Use |
|---|---|---|---|
| `bharatgenai/IndicParam` | test 13,207 | CC-BY-NC-4.0 (non-commercial; note for redistribution) | per-language stress test |
| `bharatgenai/BhashaBench-Multi` | ~14,963 per language config, 22 languages | CC-BY-4.0 | broad language coverage |
| `bharatgenai/ParamBench` | test 17,275 | not stated | optional |

## 3. Evaluation tiers (L, P, F, X)
Running every row of every dataset (e.g., ~180k rows in Indic TriviaQA alone) is wasteful. Every tier uses nested, frozen item IDs (seed 42) saved in the repo so every model variant sees identical items (paired comparison).

| Tier | MCQ / Logprob Tasks (9–10 tasks) | Generative / Thinking Tasks (Layer B + IFEval) | Total Items | Purpose & Power (at ~5% disagreement) |
|---|---|---|---|---|
| **Tier L (Local laptop)** | 100 / task (10 per language on 10-lang Indic tasks) | 30 / task | ~1,000 | Pipeline smoke test, edge speed/RAM/thermals. Not for accuracy claims (`±4.4 pt` per task). |
| **Tier P (Pilot Colab)** | 300 / task (30 per language) | 100 / task | ~3,000 | Fast screening of quant mixes and router behavior. Macro-avg `±0.8 pt`; single task `±2.5 pt`. |
| **Tier F (Frozen reference)** | 800–1,000 / task (80–100 per language) | 200–300 / task | ~8,000–10,000 | Headline reference run (A100 bf16 + winning L4 quants). Macro-avg `±0.4–0.5 pt`; single task `±1.4–1.6 pt`. |
| **Tier X (Expanded, optional)** | Larger per-language samples | Larger per-language samples | TBD | Only if a specific per-language "within 1 point" claim is needed on final candidates. |

## 4. Sample-size math & reporting rules
Assuming paired disagreement rate $d = 0.05$ between a variant and bf16:
- Paired 95% CI half-width $\approx 1.96 \times \sqrt{d / N}$.
- Single task: `N=100` → `±4.4 pt`; `N=300` → `±2.5 pt`; `N=1,000` → `±1.4 pt`.
- Aggregate across 11 tasks: Tier P (`300/task`) → `±0.8 pt`; Tier F (`800–1,000/task`) → `±0.4–0.5 pt` (sufficient to verify the 1-point aggregate bound).
- Per-language slices: pool across multilingual tasks (e.g., 300 pooled items/language gives `±2.5 pt`) rather than judging a single task's 50–100 item slice.
- Always recompute CIs using the *measured* disagreement rate—aggressive 2–3 bit quants will disagree more than 5%, widening CIs.
- Separate fast log-likelihood scoring (MCQ, single forward pass per option) from slow generative decoding (IFEval, thinking-on math, structured output).

## 5. Reproduction check (before trusting anything)
- On the A100 session, bf16 aggregate and per-task scores on Tier F must fall within sampling error of Param's published numbers (single-task unpaired 95% CI roughly `±2.6 pt`). Any task outside that range signals a dataset, prompt, or metric mismatch: try alternate candidates and record what matched.
- Record exact `lm-eval` version, task YAMLs, prompt format, few-shot count (0), and thinking setting. Publish configs.
- Verify how thinking is disabled in the chat template; the community smoke test emitted `<think>` blocks even in non-thinking prompts.

## 6. Token and cost measurement
- Log prompt tokens, thinking tokens, answer tokens, TTFT, total latency, and correctness per sample (JSONL) on every tier.
- Derive token fertility (tokens/word), token tax vs. English, and ₹ per correct answer under explicit price assumptions.

## 7. Open items (verify before the A100 session)
1. Find BharatGen's evaluation code or configs (GitHub, HF org, blog) to pin exact datasets, prompts, and metrics.
2. Confirm `Sanskriti`, `HellaSwag-Hi`, and `MMLU-Hi` variants from the paper or repo.
3. Check which `lm-eval` tasks exist for the Sarvam Indic datasets, or write custom task YAMLs.
4. Confirm `lm-eval` (or custom harness) supports `param2moe` and estimate A100 runtime for Tier F (~8k–10k items) before booking the session.
5. Curate the compact Layer B JSON/tool-call, Indic math, and grounded-extraction slices.
