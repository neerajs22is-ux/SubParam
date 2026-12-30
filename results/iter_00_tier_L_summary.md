# iter_00_tier_L Summary (`iter_00_baseline` / `Q4_K_M`)

- **Generated (UTC):** `2026-12-28T19:51:35.609710+00:00` | **Samples:** `910` | **Elapsed:** `1328.0s`
- **Layer A macro-avg (local `mcq_1shot_logprob` + gen; reference only):** `51.33%`
- **GPU:** peak VRAM `5581.0 MiB`, temp `54.0/90.0 C`, avg power `37.19 W`
- **Notes:** MCQ uses `mcq_1shot_logprob` (1-shot letter/label next-token logprob), not `lm-eval` multi-token continuation logprobs. `ifeval` uses `ifeval_lite` deterministic checks only.

## Per-Task Results

| Layer | Task | Mode | N | Acc% | 95% CI | HF Card (ref) | Prompt tok | Think tok | Ans tok | Think% | Lat (s) | Missing lbl |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| A | `arc_challenge_indic` | `mcq_1shot_logprob` | 100 | **47.0%** | [37.5, 56.7] | 90.1 | 82.2 | 0.0 | 1.0 | 0.0% | 0.93 | 8 |
| B | `gsm8k_indic` | `gen_gsm8k_thinking` | 30 | **80.0%** | [62.7, 90.5] | — | 109.4 | 289.0 | 43.3 | 87.0% | 7.30 | 0 |
| B | `gsm8k_indic_roman` | `gen_gsm8k_thinking` | 20 | **40.0%** | [21.9, 61.3] | — | 143.9 | 275.9 | 41.7 | 86.9% | 7.05 | 0 |
| A | `hellaswag_hi` | `mcq_1shot_logprob` | 100 | **26.0%** | [18.4, 35.4] | 64.1 | 468.0 | 0.0 | 1.0 | 0.0% | 1.46 | 0 |
| A | `ifeval` | `ifeval_lite` | 30 | **23.3%** | [11.8, 40.9] | 34.05 | 71.3 | 0.0 | 255.5 | 0.0% | 5.75 | 0 |
| A | `indic_boolq` | `mcq_1shot_logprob` | 100 | **81.0%** | [72.2, 87.5] | 87.7 | 203.8 | 0.0 | 1.0 | 0.0% | 0.96 | 27 |
| A | `mmlu_hi` | `mcq_1shot_logprob` | 100 | **49.0%** | [39.4, 58.6] | 64.1 | 143.9 | 0.0 | 1.0 | 0.0% | 0.93 | 0 |
| A | `sanskriti` | `mcq_1shot_logprob` | 100 | **69.0%** | [59.4, 77.2] | 88.6 | 52.5 | 0.0 | 1.0 | 0.0% | 0.79 | 0 |
| A | `triviaqa_en` | `gen_alias_match` | 30 | **60.0%** | [42.3, 75.4] | 54.64 | 47.1 | 0.0 | 30.3 | 0.0% | 0.96 | 0 |
| A | `triviaqa_indic_mcq` | `mcq_1shot_logprob` | 100 | **70.0%** | [60.4, 78.1] | 84.14 | 66.2 | 0.0 | 1.0 | 0.0% | 0.86 | 0 |
| A | `truthfulqa_mc1` | `mcq_1shot_logprob` | 100 | **38.0%** | [29.1, 47.8] | 46.42 | 96.3 | 0.0 | 1.0 | 0.0% | 0.89 | 0 |
| A | `winogrande` | `mcq_1shot_logprob` | 100 | **50.0%** | [40.4, 59.6] | 67.96 | 45.0 | 0.0 | 1.0 | 0.0% | 0.79 | 0 |

## Pooled Indic Languages (`arc_indic` + `triviaqa_indic` + `indic_boolq` + `gsm8k_indic`)

| Lang | N | Acc% | 95% CI | Mean prompt tok | Mean out tok |
|---|---:|---:|---|---:|---:|
| `bn` | 33 | 72.7% | [55.8, 84.9] | 115.2 | 28.2 |
| `gu` | 33 | 81.8% | [65.6, 91.4] | 132.8 | 36.4 |
| `hi` | 33 | 57.6% | [40.8, 72.8] | 111.0 | 36.5 |
| `kn` | 33 | 72.7% | [55.8, 84.9] | 119.5 | 28.0 |
| `ml` | 33 | 66.7% | [49.6, 80.2] | 139.8 | 30.4 |
| `mr` | 33 | 66.7% | [49.6, 80.2] | 103.1 | 27.0 |
| `or` | 33 | 57.6% | [40.8, 72.8] | 115.5 | 34.1 |
| `pa` | 33 | 66.7% | [49.6, 80.2] | 112.5 | 28.5 |
| `ta` | 33 | 63.6% | [46.6, 77.8] | 115.0 | 28.7 |
| `te` | 33 | 66.7% | [49.6, 80.2] | 102.3 | 33.5 |

## Illustrative ₹ per Correct Answer (inputs stored in summary JSON)
- Laptop amortized+power (₹8.0/hr): **₹0.00606**
- Colab L4 (₹45.0/hr): **₹0.03409**
- Cloud API (₹50.0/1M tok): **₹0.01552**
