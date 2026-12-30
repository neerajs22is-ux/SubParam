# A100 bf16 Baseline Summary (`iter_00_bf16_a100`)

- **Layer A macro-avg:** `18.18%` | **Samples:** `28`

| Layer | Task | N | Acc% | AccNorm% | 95% CI | HF Card | Gap |
|---|---|---:|---:|---:|---|---:|---:|
| A | `arc_challenge_indic` | 2 | 50.0% | 50.0% | [9.4, 90.5] | 90.1 | -40.1 |
| B | `gsm8k_indic` | 2 | 0.0% | 0.0% | [0.0, 65.8] | — | — |
| B | `gsm8k_indic_roman` | 2 | 0.0% | 0.0% | [0.0, 65.8] | — | — |
| A | `hellaswag_hi` | 2 | 50.0% | 0.0% | [9.4, 90.5] | 64.1 | -14.1 |
| A | `ifeval` | 2 | 0.0% | 0.0% | [0.0, 65.8] | 34.05 | -34.0 |
| A | `indic_boolq` | 2 | 0.0% | 100.0% | [0.0, 65.8] | 87.7 | -87.7 |
| A | `logiqa` | 2 | 0.0% | 0.0% | [0.0, 65.8] | 52.35 | -52.4 |
| A | `mmlu_hi` | 2 | 0.0% | 0.0% | [0.0, 65.8] | 64.1 | -64.1 |
| A | `sanskriti` | 2 | 0.0% | 0.0% | [0.0, 65.8] | 88.6 | -88.6 |
| A | `triviaqa_en` | 2 | 0.0% | 0.0% | [0.0, 65.8] | 54.64 | -54.6 |
| A | `triviaqa_indic_mcq` | 2 | 0.0% | 0.0% | [0.0, 65.8] | 84.14 | -84.1 |
| A | `truthfulqa_mc1` | 2 | 50.0% | 0.0% | [9.4, 90.5] | 46.42 | +3.6 |
| B | `when2call` | 2 | 100.0% | 0.0% | [34.2, 100.0] | — | — |
| A | `winogrande` | 2 | 50.0% | 50.0% | [9.4, 90.5] | 67.96 | -18.0 |

## Reproduction Flags (> 3 pt vs HF card)
- arc_challenge_indic: 50.0% vs HF 90.1% (gap -40.10 pt)
- hellaswag_hi: 50.0% vs HF 64.1% (gap -14.10 pt)
- ifeval: 0.0% vs HF 34.05% (gap -34.05 pt)
- indic_boolq: 0.0% vs HF 87.7% (gap -87.70 pt)
- logiqa: 0.0% vs HF 52.35% (gap -52.35 pt)
- mmlu_hi: 0.0% vs HF 64.1% (gap -64.10 pt)
- sanskriti: 0.0% vs HF 88.6% (gap -88.60 pt)
- triviaqa_en: 0.0% vs HF 54.64% (gap -54.64 pt)
- triviaqa_indic_mcq: 0.0% vs HF 84.14% (gap -84.14 pt)
- truthfulqa_mc1: 50.0% vs HF 46.42% (gap +3.58 pt)
- winogrande: 50.0% vs HF 67.96% (gap -17.96 pt)
