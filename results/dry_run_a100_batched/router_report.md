# Router Activation Profile (Rung 2 Diagnostics)

- **Layers hooked:** `2` (`Param2MoEGate`, 64 experts, top-6)
- **Mean normalized entropy:** `0.9039` (`1.0` = uniform) → **MIXED/WEAK (favor mixed-precision over pruning)**
- **Cold experts (<0.5% Indic traffic) per layer:** `[17, 12]`

## Top-16 Expert Jaccard Overlap

- `hi_vs_en`: `0.3067`
- `domain:math_vs_en`: `0.3939`

## Normalized Entropy by Group

- `bn`: `0.8462`
- `bn_roman`: `0.9127`
- `domain:cultural`: `0.9219`
- `domain:math`: `0.9002`
- `domain:tool_calling`: `0.916`
- `en`: `0.9141`
- `hi`: `0.9159`
