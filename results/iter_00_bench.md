# iter_00_baseline: Local llama-bench `-ncmoe` Sweep

- **Generated (UTC):** `2026-12-28T19:17:13.664591+00:00`
- **Model:** `c:\SubToken\models\Param2-17B-A2.4B-Thinking-Q4_K_M.gguf`
- **llama-bench:** `C:\tools\llama-cpp\llama-bench.exe`
- **Baseline GPU:** VRAM `0.0 MiB`, Temp `48.0 C`, Clock `2130.0 MHz`, Power `13.66 W`
- **Selected best `-ncmoe`:** `12`

| ncmoe | status | pp512 tok/s | tg128 tok/s | peak VRAM (MiB) | peak RAM (MiB) | start/peak temp (C) | med/min clock (MHz) | avg power (W) | elapsed (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | OK | 270.21 ± 20.18 | 36.12 ± 0.91 | 1703.0 | 9830 | 48.0/67.0 | 2130.0/690.0 | 19.02 | 21.0 |
| 16 | OK | 396.03 ± 9.54 | 45.29 ± 2.19 | 3625.0 | 9961 | 54.0/72.0 | 2670.0/435.0 | 26.38 | 13.4 |
| 14 | OK | 417.26 ± 22.44 | 41.18 ± 1.63 | 4489.0 | 9919 | 58.0/75.0 | 2280.0/735.0 | 25.39 | 14.5 |
| 12 | OK | 471.53 ± 37.50 | 51.06 ± 2.65 | 5419.0 | 9847 | 60.0/80.0 | 2190.0/525.0 | 24.41 | 17.8 |
