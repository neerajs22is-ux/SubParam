# Gate 1 FINAL Dual-Domain KL-Divergence (Indic 4K/8K/16K + Held-Out EN 8K) + Tail KLD + L4 Watts

| Model | Size (GiB) | 8K KLD (P1-match) | 16K KLD | p99 KLD | p99.9 KLD | Held-Out EN 8K | Same top-p % | pp512 | tg128 | Avg W | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `S1_9.0gib` | 8.997 | 0.04557 | 0.03291 | 0.329 | 1.038 | 0.02609 | 92.33 | 4782.5 | 118.83 | 47.91 | `WATCH` |
| `S2_8.2gib` | 8.196 | 0.07559 | 0.05626 | 0.591 | 1.841 | 0.04607 | 90.76 | 4449.61 | 121.33 | 49.29 | `WATCH` |
| `S2_est_8.2gib` | 8.196 | 0.08039 | 0.05787 | 0.603 | 1.708 | 0.04757 | 90.25 | 4370.12 | 120.9 | 50.32 | `KL_CLIFF` |
