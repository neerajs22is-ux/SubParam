### Flagship Evaluation - `S1_9.0gib` FULL `tier_F` (`n=9,788`, L4, 0 errors)
| Metric | Value | Notes |
|---|---:|---|
| **Size** | **8.997 GiB** | `-72.3%` vs `bf16` GGUF (`32.45 GiB`) |
| **Layer A macro** | **48.85%** | 11 tasks |
| **Pooled Indic** | **64.45%** | 95% CI `[62.8, 66.1]` |
| `arc_challenge_indic` | 45.8% | `n=1,000` (strict gate `>=48.0%` missed) |
| `indic_boolq` | 78.1% | `n=1,000` |
| `triviaqa_indic_mcq` | 70.9% | `n=1,000` |
| `sanskriti` | 70.5% | `n=1,000` |
| `mmlu_hi` / `hellaswag_hi` | 45.6% / 28.4% | `n=1,000` each |
| `winogrande` / `logiqa` / `truthfulqa_mc1` | 51.0% / 34.9% / 31.2% | `n=1,000 / 651 / 817` |
| `triviaqa_en` | 56.7% | `n=300` |
| `gsm8k_indic` / `gsm8k_indic_roman` | **59.7%** / **39.2%** | `n=300 / 120`, `74/300` & `8/120` length=512 trunc |
| `when2call` | 16.7% | `n=300` |
| **Exact `IFEval` strict (25/25 types)** | **60.67%** | `182/300` prompts · inst `69.69%` (`315/452`) |
| `ifeval` (lite, 5/25 types only) | 24.3% | Harness subset check (see `results/ifeval_strict_ggufs.json`) |
| **10-bin ECE / Think Inflation** | `0.1792` / **`0.991×`** | `gsm8k_indic`: `302.5` vs `305.1` tok (`Q4_K_M_clean` `tier_P`) |
| **`pass^3` reliability (L4, `temp=0.6`)** | **`50.0%`** | `pass@1 = 70.0%` (`10/20`, seeds `[42, 43, 44]`) |
| **Admission Gate (`admission_pass`)** | **`False`** | `kld_8k<=0.08: True`, `p99<=1.0: True`, `arc>=48.0: False` |

### Generation Truncation Diagnostics - `SubParam-9G-dKL` `tier_F` (`finish_reason == "length"`)
| Task | Truncated (`length`) | Overall Acc | Acc When Stopped Cleanly |
|---|---:|---:|---:|
| `gsm8k_indic` | 74/300 (24.7%) | 59.7% | **77.0%** (174/226) |
| `triviaqa_en` | 68/300 (22.7%) | 56.7% | **67.2%** (156/232) |
| `ifeval` | 55/300 (18.3%) | 24.3% (lite) | **25.7%** (63/245) |
| `gsm8k_indic_roman` | 8/120 (6.7%) | 39.2% | **41.1%** (46/112) |

*Nearly a quarter of `gsm8k_indic` items (`74/300`) hit the 512-token cap; when `SubParam-9G-dKL` stopped cleanly, Indic math accuracy reached **77.0%** (`174/226`).*

### Per-Language Spread - `SubParam-9G-dKL` `tier_F` (10 Indic Scripts)
| Task | Weakest Language | Strongest Language | Spread |
|---|---|---|---:|
| `arc_challenge_indic` (`n=100`/lang) | `or` **36.0%** | `kn` **55.0%** | **19.0 pt** |
| `triviaqa_indic_mcq` (`n=100`/lang) | `or` **61.0%** | `bn` **78.0%** | **17.0 pt** |
| `indic_boolq` (`n=100`/lang) | `ta` **70.0%** | `hi` **85.0%** | **15.0 pt** |
| `gsm8k_indic` (`n=30`/lang) | `mr` **46.7%** | `gu` **70.0%** | **23.3 pt** |

*Odia (`or`) is consistently the weakest script across Indic MCQ (`36.0%` `arc_challenge_indic`, `61.0%` `triviaqa_indic_mcq`), giving a concrete calibration-weighting target for future releases.*

### Phase 3 (Gate 1 FINAL) - Dual-Domain KLD + Causal Control (`S2` vs. `S2_est`) + L4 Watts
| Model | Size (GiB) | 8K KLD (P1-match) | 16K KLD | `p99` / `p99.9` | EN 8K KLD | Top-p (16K) | `pp512` / `tg128` | Avg W | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `S1_9.0gib` | 8.997 | **0.04557** | 0.03291 | 0.329 / 1.038 | 0.02609 | 92.33% | 4782.5 / 118.83 | **47.91** | `WATCH` |
| `S2_8.2gib` | 8.196 | **0.07559** | 0.05626 | 0.591 / 1.841 | 0.04607 | 90.76% | 4449.61 / 121.33 | **49.29** | `WATCH` |
| `S2_est_8.2gib` | 8.196 | **0.08039** | 0.05787 | 0.603 / 1.708 | 0.04757 | 90.25% | 4370.12 / 120.9 | **50.32** | `KL_CLIFF` |

*Causal proof (`8,800,461,824` B = `8.196 GiB`, byte-identical): `S2_8.2gib` (measured, protects `blk.1..9`) beat `S2_est_8.2gib` (estimated, crushes `blk.1..9`) by `+0.00480` 8K KLD (`+0.00161` 16K, `+0.00150` EN 8K), staying under the `0.08` cliff. `S2_est_8.2gib` is metrics-only (no `tier_F`).*

### Long-Context `q4_0` KV Curve - NVIDIA L4 (`S2_8.2gib`, FlashAttention ON)
| Context Depth | `pp512` tok/s | `tg128` tok/s | Avg Power (W) |
|---:|---:|---:|---:|
| `4096` | 4407.75 | 120.87 | 45.71 |
| `8192` | 4100.13 | 111.48 | 53.58 |
| `16384` | 3433.63 | 96.95 | 57.55 |

### Apples-to-Apples `tier_P` (`n=3,140` items/model, L4, 0 errors)
| Model | Size (GiB) | Layer A | Pooled Indic | `arc_indic` | `gsm8k_indic` | `gsm8k_roman` | `when2call` | `IFEval` lite (5/25) | **Exact `IFEval` (24/25)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q4_K_M_clean` | 9.82 | **50.76%** | 65.30% | 50.7% | 59.0% | 17.5% | 22.0% | 23.0% | **60.00%** (`60/100`) |
| `P1_conservative` | 9.18 | **50.94%** | 62.40% | 41.3% | 47.0% | 37.5% | 17.0% | 24.0% | **65.00%** (`65/100`) |
| `P2_balanced` | 8.19 | **48.39%** | 58.90% | 36.3% | 48.0% | 35.0% | 26.0% | 24.0% | **58.00%** (`58/100`) |
| **`S1_9.0gib` (`tier_P` subset)** | **9.00** | 48.91% | 62.70% | 42.7% | 52.0% | 37.5% | 21.0% | 24.0% | **62.00%** (`62/100`) |

*Note: On the exact same 100 `tier_P` `IFEval` IDs (24/25 constraint types), `bf16` A100 scored `27/100` (`27.00%`, inst `57/147` = `38.78%`) because its harness did not inject `<think>\n</think>\n`. `ifeval` lite only checks 5/25 constraint types and marks 62/100 prompts with `checked=0` as auto-fail.*

### Phase 1 Ablations - 8K KL Cliff Report (vs. `bf16`, `PPL=7.840`, reproducibility record)
| Model | Size (GiB) | 8K Mean KLD | Max KLD | PPL(Q) | Same top-p % | Gate |
|---|---:|---:|---:|---:|---:|---|
| `Q4_K_M_clean` | 9.820 | 0.08113 | 1.935 | 8.020 | 86.69 | `KL_CLIFF` |
| `Q3_K_M_en_im` | 7.799 | 0.20730 | 10.661 | 8.158 | 80.64 | `KL_CLIFF` |
| `Q3_K_M_indic_im` | 7.799 | 0.19925 | 9.640 | 8.234 | 80.44 | `KL_CLIFF` |
| `P1_conservative` | 9.178 | 0.04695 | 2.012 | 7.936 | 90.29 | `WATCH` |
| `P2_balanced` | 8.190 | 0.07406 | 2.980 | 8.157 | 87.43 | `WATCH` |
| `P3_aggressive_8gb` | 7.194 | 0.12149 | 4.152 | 8.291 | 84.24 | `KL_CLIFF` |
| `P4_ultra_edge` | 6.210 | 0.19367 | 5.342 | 8.512 | 81.77 | `KL_CLIFF` |

### KV-Cache Benchmark - NVIDIA L4 (`Q4_K_M_clean`, `depth=4096`, FlashAttention ON)
| KV Type | `pp512` tok/s | `tg128` tok/s |
|---|---:|---:|
| `f16` | 5005.38 | 122.59 |
| `q8_0` | 4810.59 | 120.81 |
| `q4_0` | 4702.24 | 121.1 |

### KV-Cache Benchmark - RTX 4050 6 GB Laptop (`Q4_K_M`, `-ncmoe 12`)
| Config | KV | Load Mode | Status | `pp512` tok/s | `tg128` tok/s | Peak RAM (MiB) | Avg W |
|---|---|---|---|---:|---:|---:|---:|
| `f16_lm_auto` | `f16` | `auto` | OK | 439.8 | 40.05 | 8670 | 18.14 |
| `q8_0_lm_auto` | `q8_0` | `auto` | OK | 386.89 | 40.04 | 8317 | 22.87 |
| `q4_0_lm_auto` | `q4_0` | `auto` | OK | 443.28 | 48.32 | 8172 | 23.03 |
| `q8_0_lm_none` | `q8_0` | `none` | ERR(3221226505) | N/A | N/A | 5578 | 12.28 |

### Thinking-Budget & Energy Sweep (`tier_L`, `n=50`, `q4_0` KV, RTX 4050)
| Budget | Acc | `gsm8k_indic` | Think/Ans/Tot tok | CapHits | Avg W | J/ans | **J/correct** | INR/correct |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | **48.00%** | 63.3% | 0.0/168.4/168.4 | 0/50 | 35.6 | 167.7 | **349.4** | 0.02181 |
| `64` | **12.00%** | 20.0% | 64.0/35.3/99.3 | 50/50 | 23.46 | 57.7 | **481.2** | 0.04558 |
| `128` | **26.00%** | 36.7% | 127.8/58.8/186.5 | 49/50 | 22.24 | 98.5 | **379.0** | 0.03787 |
| `192` | **36.00%** | 50.0% | 186.0/34.4/220.3 | 39/50 | 23.17 | 120.0 | **333.3** | 0.03196 |
| `256` | **48.00%** | 66.7% | 229.8/34.2/264.0 | 26/50 | 23.79 | 146.6 | **305.4** | 0.02853 |
| `∞ (-1)` | **62.00%** | 83.3% | 274.6/41.3/315.9 | 0/50 | 24.25 | 176.4 | **284.4** | 0.02607 |

*Local `pass^3` (`Q4_K_M`, budget=`-1`, temp=`0.6`, n=`10`): `pass@1 = 53.33%`, `pass^3 = 30.0%` (3/10).*
