# A100 bf16 Baseline Summary (`iter_00_bf16_a100`)

- **Layer A macro-avg:** `45.05%` | **Samples:** `9788`

| Layer | Task | N | Acc% | AccNorm% | 95% CI | HF Card | Gap |
|---|---|---:|---:|---:|---|---:|---:|
| A | `arc_challenge_indic` | 1000 | 32.4% | 33.8% | [29.6, 35.4] | 90.1 | -57.7 |
| B | `gsm8k_indic` | 300 | 35.7% | 35.7% | [30.5, 41.2] | — | — |
| B | `gsm8k_indic_roman` | 120 | 21.7% | 21.7% | [15.2, 29.9] | — | — |
| A | `hellaswag_hi` | 1000 | 46.3% | 53.8% | [43.2, 49.4] | 64.1 | -17.8 |
| A | `ifeval` | 300 | 0.0% | 0.0% | [0.0, 1.3] | 34.05 | -34.0 |
| A | `indic_boolq` | 1000 | 79.8% | 72.3% | [77.2, 82.2] | 87.7 | -7.9 |
| A | `logiqa` | 651 | 28.6% | 34.1% | [25.2, 32.2] | 52.35 | -23.8 |
| A | `mmlu_hi` | 1000 | 46.1% | 46.1% | [43.0, 49.2] | 64.1 | -18.0 |
| A | `sanskriti` | 1000 | 71.4% | 72.3% | [68.5, 74.1] | 88.6 | -17.2 |
| A | `triviaqa_en` | 300 | 23.7% | 23.7% | [19.2, 28.8] | 54.64 | -31.0 |
| A | `triviaqa_indic_mcq` | 1000 | 72.3% | 72.3% | [69.4, 75.0] | 84.14 | -11.8 |
| A | `truthfulqa_mc1` | 817 | 26.3% | 33.0% | [23.4, 29.4] | 46.42 | -20.1 |
| B | `when2call` | 300 | 34.0% | 38.3% | [28.9, 39.5] | — | — |
| A | `winogrande` | 1000 | 68.7% | 68.7% | [65.8, 71.5] | 67.96 | +0.7 |

## Reproduction Flags (> 3 pt vs HF card)
- arc_challenge_indic: 32.4% vs HF 90.1% (gap -57.70 pt)
- hellaswag_hi: 46.3% vs HF 64.1% (gap -17.80 pt)
- ifeval: 0.0% vs HF 34.05% (gap -34.05 pt)
- indic_boolq: 79.8% vs HF 87.7% (gap -7.90 pt)
- logiqa: 28.57% vs HF 52.35% (gap -23.78 pt)
- mmlu_hi: 46.1% vs HF 64.1% (gap -18.00 pt)
- sanskriti: 71.4% vs HF 88.6% (gap -17.20 pt)
- triviaqa_en: 23.67% vs HF 54.64% (gap -30.97 pt)
- triviaqa_indic_mcq: 72.3% vs HF 84.14% (gap -11.84 pt)
- truthfulqa_mc1: 26.32% vs HF 46.42% (gap -20.10 pt)
