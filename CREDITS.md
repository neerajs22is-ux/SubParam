# Colab Credit Ledger

Verify current Colab compute-unit burn rates before starting every session (rates change). Log both AI Pro accounts here (~200 units each, ~400 total).

## Account Balances
| Account | Starting Units | Used | Remaining | Notes |
|---|---:|---:|---:|---|
| Account 1 | 200 | 34.94 | 165.06 | Google AI Pro; A100 baseline (`26.39`) + L4 QuantFactory (`5.63`) + L4 eval port-8080 fail (`0.76`) + L4 `tier_P` 3-model eval (`2.16`) |
| Account 2 | ~200 | 0 | ~200 | Reserved (confirm exact balance in Colab UI) |

## Session Log
| Date | Account | GPU | Rate (units/hr) | Duration (hr) | Units Used | Purpose | Artifacts / Outcome |
|---|---|---|---:|---:|---:|---|---|
| 2026-12-29 | Account 1 | A100-SXM4-40GB | 9.59 | ~2.75 | **26.39** | Sanity (`a100_sanity`) + full `tier_F.jsonl` baseline (`a100_baseline`, 9,788 items + Phase 2 router + Phase 3 teacher logits) | **COMPLETE** (`✓ 1:12 PM`, `AUTO_UNASSIGN` verified: `0 active sessions`, `173.61` units left) |
| 2026-12-29 | Account 1 | NVIDIA L4 (24 GB) | 2.73 | ~2.06 | **5.63** | L4 QuantFactory: CUDA build + `bf16_param2.gguf` + EN/Indic `imatrix` + `bf16_ref.logits` + 7 quants (`Q4_K_M_clean`, `Q3_K_M_en/indic`, `P1`–`P4`) + KLD + KV bench | **COMPLETE** (`AUTO_UNASSIGN`; `167.98` units left; `P1` `9.18 GiB` `-42.1%` KLD, `P2` `8.19 GiB` beats `Q4_K_M`, `P4` `6.21 GiB` `-80.9%` vs bf16) |
| 2026-12-29 | Account 1 | NVIDIA L4 (24 GB) | 2.73 | ~0.28 | **0.76** | L4 `tier_P` eval attempt 1 | **ERR (fixed):** Colab occupies `127.0.0.1:8080` (`couldn't bind HTTP server socket`); `AUTO_UNASSIGN` freed L4 (`0 active sessions`, `167.22` left) |
| 2026-12-29 | Account 1 | NVIDIA L4 (24 GB) | 2.73 | ~0.79 | **2.16** | L4 `tier_P` eval (`3,140` × 3 = `9,420` items: `Q4_K_M_clean`, `P1_conservative`, `P2_balanced`) | **COMPLETE** (`✓ 8:05 PM`, `AUTO_UNASSIGN`: `0 active sessions`, `0/hr`, **`165.06` left**; **`P1` beats `Q4_K_M` on Layer A macro: `50.94%` vs `50.76%`!**) |
