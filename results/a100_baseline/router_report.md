# Router Activation Profile (Rung 2 Diagnostics)

- **Layers hooked:** `20` (`Param2MoEGate`, 64 experts, top-6)
- **Mean normalized entropy:** `0.915` (`1.0` = uniform) → **MIXED/WEAK (favor mixed-precision over pruning)**
- **Cold experts (<0.5% Indic traffic) per layer:** `[0, 11, 4, 3, 3, 3, 9, 7, 13, 16, 19, 13, 14, 9, 4, 11, 9, 17, 9, 21]`

## Top-16 Expert Jaccard Overlap

- `hi_vs_en`: `0.3372`
- `kn_vs_hi`: `0.6913`
- `ta_vs_hi`: `0.5942`
- `kn_vs_en`: `0.3361`
- `ta_vs_en`: `0.3266`
- `domain:math_vs_en`: `0.2623`

## Normalized Entropy by Group

- `bn`: `0.926`
- `bn_roman`: `0.8926`
- `domain:cultural`: `0.9157`
- `domain:math`: `0.9219`
- `domain:tool_calling`: `0.9373`
- `en`: `0.9157`
- `gu`: `0.9229`
- `hi`: `0.9318`
- `hi_roman`: `0.8985`
- `kn`: `0.9201`
- `kn_roman`: `0.8896`
- `ml`: `0.9184`
- `mr`: `0.9181`
- `or`: `0.9126`
- `pa`: `0.9249`
- `ta`: `0.9244`
- `ta_roman`: `0.8752`
- `te`: `0.924`
