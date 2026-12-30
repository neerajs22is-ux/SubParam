# Router Activation Profile (Rung 2 Diagnostics)

- **Layers hooked:** `20` (`Param2MoEGate`, 64 experts, top-6)
- **Mean normalized entropy:** `0.9197` (`1.0` = uniform) → **MIXED/WEAK (favor mixed-precision over pruning)**
- **Cold experts (<0.5% Indic traffic) per layer:** `[0, 3, 2, 1, 0, 1, 3, 2, 9, 9, 11, 11, 9, 5, 2, 4, 8, 10, 6, 16]`

## Top-16 Expert Jaccard Overlap

- `hi_vs_en`: `0.3153`
- `domain:math_vs_en`: `0.3222`

## Normalized Entropy by Group

- `bn`: `0.9275`
- `bn_roman`: `0.8861`
- `domain:cultural`: `0.9015`
- `domain:math`: `0.9131`
- `domain:tool_calling`: `0.9234`
- `en`: `0.9332`
- `hi`: `0.9534`
