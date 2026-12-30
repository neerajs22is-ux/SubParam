# iter_01 — Router Pareto Analysis & Mixed-Precision Tiering

- **Source SHA-256:** `b6993584a0e8d4f5...` | **Hard pruning:** `False` (zero router renormalization collapse)
- **Cross-lingual top-16 Jaccard:** Indic↔Indic **`0.65`** vs Indic↔EN **`0.2977`** (**`2.183×`** separation)
- **Cold-tail (<0.5% Indic weight share):** **`202 / 1280` (15.78%)**, of which **`26`** are English-hot (>1.5% EN share)
- **Tier split (all 1,280 experts retained):** `T0_HOT=188`, `T1_WARM=572`, `T2_COOL=297`, `T3_COLD=223`

## Mixed-Precision Pareto Frontier (Pre-KL-Cliff Estimates vs 34.30 GB bf16)

| Profile | Avg Expert BPW | Est. Total GB | Est. Hot-Resident GB | Reduction vs bf16 | Hard Pruned | KL Risk |
|---|---:|---:|---:|---:|---:|---|
| `P0_Uniform_Q4_K_M_baseline` | 4.84 | **10.64 GB** | 6.69 GB | 69.0% | 0 | `baseline` |
| `P1_Conservative_Indic_Mix` | 4.06 | **9.07 GB** | 6.58 GB | 73.5% | 0 | `very_low` |
| `P2_Balanced_Indic_Mix` | 3.32 | **7.59 GB** | 5.32 GB | 77.9% | 0 | `low` |
| `P3_Aggressive_8GB_Laptop` | 3.01 | **6.95 GB** | 4.96 GB | 79.7% | 0 | `moderate_pre_cliff` |
| `P4_Ultra_Edge_Indic_Tiered` | 2.52 | **5.98 GB** | 4.29 GB | 82.6% | 0 | `high_near_cliff` |
