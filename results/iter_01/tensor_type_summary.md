# iter_01 — Anchored Layer-Wise Tensor-Type Recipes (P1–P4)

- **Source `router_stats.json` SHA-256:** `b6993584a0e8d4f5...`
- **Anchor pinning:** `107` tensors pinned to **`Q6_K`** (`output.weight`, `token_embd.weight`, `blk.0.ffn_*`, `blk.0..20.attn_*`, `blk.1..20.ffn_*_shexp`)
- **Routed experts:** `60` fused 3D tensors (`blk.1..20.ffn_{gate,up,down}_exps.weight`), **hard pruning disabled**
- **Regex mode:** `^<escaped_name>$=<GGML_TYPE>` (verified 1:1 in `llama-quantize --dry-run` build 13747)
- **Bucket counts:** `DENSE_GUARD=4`, `MODERATE=10`, `SPARSE_COLD=6`

## Profile Matrix `(gate/up, down)`

| Profile | Label | DENSE_GUARD | MODERATE | SPARSE_COLD | Rules | SHA-256 |
|---|---|---|---|---|---:|---|
| `P1` | `conservative` | `(Q4_K, Q5_K)` | `(Q4_K, Q4_K)` | `(Q3_K, Q4_K)` | 167 | `8e74de065a97...` |
| `P2` | `balanced` | `(Q4_K, Q4_K)` | `(Q3_K, Q4_K)` | `(IQ3_S, Q3_K)` | 167 | `594937677d8f...` |
| `P3` | `aggressive_8gb` | `(Q3_K, Q4_K)` | `(IQ3_S, Q3_K)` | `(IQ2_S, IQ3_XXS)` | 167 | `977a3ec3b4ea...` |
| `P4` | `ultra_edge` | `(IQ3_S, Q3_K)` | `(IQ2_S, IQ3_XXS)` | `(IQ2_XS, IQ2_S)` | 167 | `6b1760b6734f...` |

## Layer Bucketing (`blk.1..blk.20`)

| GGUF Block | Cold Indic Experts (<0.5%) | Edge Guarded | Bucket |
|---:|---:|---|---|
| `blk.1` | 0 | `True` | `DENSE_GUARD` |
| `blk.2` | 3 | `False` | `DENSE_GUARD` |
| `blk.3` | 5 | `False` | `MODERATE` |
| `blk.4` | 3 | `False` | `DENSE_GUARD` |
| `blk.5` | 6 | `False` | `MODERATE` |
| `blk.6` | 5 | `False` | `MODERATE` |
| `blk.7` | 10 | `False` | `MODERATE` |
| `blk.8` | 9 | `False` | `MODERATE` |
| `blk.9` | 13 | `False` | `SPARSE_COLD` |
| `blk.10` | 14 | `False` | `SPARSE_COLD` |
| `blk.11` | 17 | `False` | `SPARSE_COLD` |
| `blk.12` | 14 | `False` | `SPARSE_COLD` |
| `blk.13` | 11 | `False` | `MODERATE` |
| `blk.14` | 12 | `False` | `MODERATE` |
| `blk.15` | 8 | `False` | `MODERATE` |
| `blk.16` | 12 | `False` | `MODERATE` |
| `blk.17` | 9 | `False` | `MODERATE` |
| `blk.18` | 18 | `False` | `SPARSE_COLD` |
| `blk.19` | 14 | `False` | `SPARSE_COLD` |
| `blk.20` | 19 | `True` | `DENSE_GUARD` |
