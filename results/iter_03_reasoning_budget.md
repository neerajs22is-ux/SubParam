# iter_03 — Phase 2 (Gate 0): Deterministic Two-Stage Thinking-Budget Sweep

- **Generated (UTC):** `2026-12-29T16:42:17.223992+00:00`
- **Model:** `c:\SubToken\models\Param2-17B-A2.4B-Thinking-Q4_K_M.gguf` (`-ngl 99 -ncmoe 12 -ctk q4_0 -ctv q4_0 -fa on -lm auto`)
- **Enforcement:** Two-stage `/completion` hard cap (`</|THINK|>` / `</think>` aware; fixes silent bypass of `--reasoning-budget` on Param2)
- **Slice:** `C:\SubToken\evals\tier_L.jsonl` (`gsm8k_indic`: 30, `gsm8k_indic_roman`: 20)
- **Max completion tokens:** `512`

| Budget | Combined Acc | 95% CI | Gold-in-Ans | `gsm8k_indic` | `gsm8k_roman` | Think/Ans/Tot tok | CapHits | Trunc | Eff tok/s | Avg W | J/ans | J/correct | INR/correct |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | **48.00%** | [34.8, 61.5] | 50.0% | 63.3% | 25.0% | 0.0 / 168.4 / 168.4 | 0 | 0 | 35.8 | 35.6 | 167.7 | 349.4 | 0.02181 |
| `64` | **12.00%** | [5.6, 23.8] | 14.0% | 20.0% | 0.0% | 64.0 / 35.3 / 99.3 | 50 | 0 | 40.4 | 23.46 | 57.7 | 481.2 | 0.04558 |
| `128` | **26.00%** | [15.9, 39.5] | 30.0% | 36.7% | 10.0% | 127.8 / 58.8 / 186.5 | 49 | 0 | 42.1 | 22.24 | 98.5 | 379.0 | 0.03787 |
| `192` | **36.00%** | [24.1, 49.9] | 36.0% | 50.0% | 15.0% | 186.0 / 34.4 / 220.3 | 39 | 0 | 42.5 | 23.17 | 120.0 | 333.3 | 0.03196 |
| `256` | **48.00%** | [34.8, 61.5] | 52.0% | 66.7% | 20.0% | 229.8 / 34.2 / 264.0 | 26 | 0 | 42.8 | 23.79 | 146.6 | 305.4 | 0.02853 |
| `∞ (-1)` | **62.00%** | [48.1, 74.1] | 66.0% | 83.3% | 30.0% | 274.6 / 41.3 / 315.9 | 0 | 0 | 43.4 | 24.25 | 176.4 | 284.4 | 0.02607 |

### Reliability Check (`pass^3`, budget=`-1`, temp=`0.6`, n=`10` items)
- `pass@1`: **53.3%** | `pass^3` (all 3 seeds correct): **30.0%** (3/10)
