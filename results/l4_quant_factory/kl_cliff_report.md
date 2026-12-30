# KL-Divergence Cliff Report (vs bf16 reference)

| Model | Size (GiB) | Mean KLD | Max KLD | PPL(Q) | PPL(base) | Same top-p % | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `Q4_K_M_clean` | 9.820 | 0.08113 | 1.93470 | 8.020 | 7.840 | 86.69 | `KL_CLIFF` |
| `Q3_K_M_en_im` | 7.799 | 0.20730 | 10.66085 | 8.158 | 7.840 | 80.64 | `KL_CLIFF` |
| `Q3_K_M_indic_im` | 7.799 | 0.19925 | 9.63982 | 8.234 | 7.840 | 80.44 | `KL_CLIFF` |
| `P1_conservative` | 9.178 | 0.04695 | 2.01177 | 7.936 | 7.840 | 90.29 | `WATCH` |
| `P2_balanced` | 8.190 | 0.07406 | 2.98034 | 8.157 | 7.840 | 87.43 | `WATCH` |
| `P3_aggressive_8gb` | 7.194 | 0.12149 | 4.15204 | 8.291 | 7.840 | 84.24 | `KL_CLIFF` |
| `P4_ultra_edge` | 6.210 | 0.19367 | 5.34170 | 8.512 | 7.840 | 81.77 | `KL_CLIFF` |
