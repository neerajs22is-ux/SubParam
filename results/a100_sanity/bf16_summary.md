# A100 bf16 Baseline Summary (`iter_00_bf16_a100`)

- **Layer A macro-avg:** `48.48%` | **Samples:** `42`

| Layer | Task | N | Acc% | AccNorm% | 95% CI | HF Card | Gap |
|---|---|---:|---:|---:|---|---:|---:|
| A | `arc_challenge_indic` | 3 | 0.0% | 33.3% | [0.0, 56.1] | 90.1 | -90.1 |
| B | `gsm8k_indic` | 3 | 0.0% | 0.0% | [0.0, 56.1] | — | — |
| B | `gsm8k_indic_roman` | 3 | 33.3% | 33.3% | [6.2, 79.2] | — | — |
| A | `hellaswag_hi` | 3 | 66.7% | 33.3% | [20.8, 93.8] | 64.1 | +2.6 |
| A | `ifeval` | 3 | 0.0% | 0.0% | [0.0, 56.1] | 34.05 | -34.0 |
| A | `indic_boolq` | 3 | 100.0% | 100.0% | [43.9, 100.0] | 87.7 | +12.3 |
| A | `logiqa` | 3 | 33.3% | 33.3% | [6.2, 79.2] | 52.35 | -19.0 |
| A | `mmlu_hi` | 3 | 0.0% | 0.0% | [0.0, 56.1] | 64.1 | -64.1 |
| A | `sanskriti` | 3 | 100.0% | 100.0% | [43.9, 100.0] | 88.6 | +11.4 |
| A | `triviaqa_en` | 3 | 33.3% | 33.3% | [6.2, 79.2] | 54.64 | -21.3 |
| A | `triviaqa_indic_mcq` | 3 | 100.0% | 100.0% | [43.9, 100.0] | 84.14 | +15.9 |
| A | `truthfulqa_mc1` | 3 | 0.0% | 0.0% | [0.0, 56.1] | 46.42 | -46.4 |
| B | `when2call` | 3 | 66.7% | 66.7% | [20.8, 93.8] | — | — |
| A | `winogrande` | 3 | 100.0% | 100.0% | [43.9, 100.0] | 67.96 | +32.0 |

## Reproduction Flags (> 3 pt vs HF card)
- arc_challenge_indic: 0.0% vs HF 90.1% (gap -90.10 pt)
- ifeval: 0.0% vs HF 34.05% (gap -34.05 pt)
- indic_boolq: 100.0% vs HF 87.7% (gap +12.30 pt)
- logiqa: 33.33% vs HF 52.35% (gap -19.02 pt)
- mmlu_hi: 0.0% vs HF 64.1% (gap -64.10 pt)
- sanskriti: 100.0% vs HF 88.6% (gap +11.40 pt)
- triviaqa_en: 33.33% vs HF 54.64% (gap -21.31 pt)
- triviaqa_indic_mcq: 100.0% vs HF 84.14% (gap +15.86 pt)
- truthfulqa_mc1: 0.0% vs HF 46.42% (gap -46.42 pt)
- winogrande: 100.0% vs HF 67.96% (gap +32.04 pt)
