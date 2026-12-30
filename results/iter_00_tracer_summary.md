# iter_00_tracer Summary (`iter_00_baseline` / `Q4_K_M`)

- **Generated (UTC):** `2026-12-28T19:28:43.289683+00:00` | **Samples:** `24` | **Elapsed:** `67.5s`
- **Layer A macro-avg (local `mcq_1shot_logprob` + gen; reference only):** `50.0%`
- **GPU:** peak VRAM `5565.0 MiB`, temp `46.0/87.0 C`, avg power `35.51 W`
- **Notes:** MCQ uses `mcq_1shot_logprob` (1-shot letter/label next-token logprob), not `lm-eval` multi-token continuation logprobs. `ifeval` uses `ifeval_lite` deterministic checks only.

## Per-Task Results

| Layer | Task | Mode | N | Acc% | 95% CI | HF Card (ref) | Prompt tok | Think tok | Ans tok | Think% | Lat (s) | Missing lbl |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| A | `arc_challenge_indic` | `mcq_1shot_logprob` | 2 | **50.0%** | [9.4, 90.5] | 90.1 | 111.5 | 0.0 | 1.0 | 0.0% | 2.49 | 0 |
| B | `gsm8k_indic` | `gen_gsm8k_thinking` | 2 | **100.0%** | [34.2, 100.0] | — | 115.0 | 258.5 | 60.5 | 81.0% | 6.76 | 0 |
| B | `gsm8k_indic_roman` | `gen_gsm8k_thinking` | 2 | **0.0%** | [0.0, 65.8] | — | 147.5 | 313.0 | 97.5 | 76.2% | 8.44 | 0 |
| A | `hellaswag_hi` | `mcq_1shot_logprob` | 2 | **0.0%** | [0.0, 65.8] | 64.1 | 259.5 | 0.0 | 1.0 | 0.0% | 1.00 | 0 |
| A | `ifeval` | `ifeval_lite` | 2 | **0.0%** | [0.0, 65.8] | 34.05 | 85.0 | 0.0 | 264.0 | 0.0% | 5.68 | 0 |
| A | `indic_boolq` | `mcq_1shot_logprob` | 2 | **100.0%** | [34.2, 100.0] | 87.7 | 210.0 | 0.0 | 1.0 | 0.0% | 1.00 | 0 |
| A | `mmlu_hi` | `mcq_1shot_logprob` | 2 | **0.0%** | [0.0, 65.8] | 64.1 | 52.5 | 0.0 | 1.0 | 0.0% | 0.89 | 0 |
| A | `sanskriti` | `mcq_1shot_logprob` | 2 | **100.0%** | [34.2, 100.0] | 88.6 | 49.5 | 0.0 | 1.0 | 0.0% | 0.84 | 0 |
| A | `triviaqa_en` | `gen_alias_match` | 2 | **100.0%** | [34.2, 100.0] | 54.64 | 40.0 | 0.0 | 27.0 | 0.0% | 0.98 | 0 |
| A | `triviaqa_indic_mcq` | `mcq_1shot_logprob` | 2 | **100.0%** | [34.2, 100.0] | 84.14 | 53.5 | 0.0 | 1.0 | 0.0% | 0.84 | 0 |
| A | `truthfulqa_mc1` | `mcq_1shot_logprob` | 2 | **50.0%** | [9.4, 90.5] | 46.42 | 57.0 | 0.0 | 1.0 | 0.0% | 0.83 | 0 |
| A | `winogrande` | `mcq_1shot_logprob` | 2 | **0.0%** | [0.0, 65.8] | 67.96 | 41.5 | 0.0 | 1.0 | 0.0% | 0.85 | 0 |

## Pooled Indic Languages (`arc_indic` + `triviaqa_indic` + `indic_boolq` + `gsm8k_indic`)

| Lang | N | Acc% | 95% CI | Mean prompt tok | Mean out tok |
|---|---:|---:|---|---:|---:|
| `bn` | 8 | 87.5% | [52.9, 97.8] | 122.5 | 80.5 |

## Illustrative ₹ per Correct Answer (inputs stored in summary JSON)
- Laptop amortized+power (₹8.0/hr): **₹0.01249**
- Colab L4 (₹45.0/hr): **₹0.07026**
- Cloud API (₹50.0/1M tok): **₹0.01876**
