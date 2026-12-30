# iter_02 — Local KV-Cache Quantization & Load-Mode Benchmark

- **Generated (UTC):** `2026-12-29T09:29:14.899768+00:00`
- **Model:** `c:\SubToken\models\Param2-17B-A2.4B-Thinking-Q4_K_M.gguf` (`-ngl 99 -ncmoe 12 -p 512 -n 128 -r 2`)
- **Baseline GPU:** VRAM `367.0 MiB`, Temp `53.0 C`, Clock `210.0 MHz`

| Config | KV (`-ctk/-ctv`) | Load mode (`-lm`) | Status | pp512 tok/s | tg128 tok/s | Peak VRAM (MiB) | Peak RAM (MiB) | Peak Temp (C) | Elapsed (s) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `f16_lm_auto` | `f16` | `auto` | OK | 439.80 ± 32.29 | 40.05 ± 5.22 | 5629.0 | 8670 | 80.0 | 26.1 |
| `q8_0_lm_auto` | `q8_0` | `auto` | OK | 386.89 ± 64.11 | 40.04 ± 0.86 | 5630.0 | 8317 | 84.0 | 20.9 |
| `q4_0_lm_auto` | `q4_0` | `auto` | OK | 443.28 ± 38.64 | 48.32 ± 1.18 | 5626.0 | 8172 | 86.0 | 21.4 |
| `q8_0_lm_none` | `q8_0` | `none` | ERR(3221226505) | — | — | 5608.0 | 5578 | 75.0 | 14.6 |

### Failure tail (`q8_0_lm_none`)
```
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 6140 MiB):
ggml_cuda_init: driver 13.0, runtime 12.4
  Device 0: NVIDIA GeForce RTX 4050 Laptop GPU, compute capability 8.9, VMM: yes, VRAM: 6140 MiB
load_backend: loaded CUDA backend from C:\tools\llama-cpp\ggml-cuda.dll
load_backend: loaded RPC backend from C:\tools\llama-cpp\ggml-rpc.dll
load_backend: loaded CPU backend from C:\tools\llama-cpp\ggml-cpu-alderlake.dll
CUDA error: shared object initialization failed
  current device: 0, in function ggml_cuda_mul_mat_q at D:\a\llama.cpp\llama.cpp\ggml\src\ggml-cuda\mmq.cu:311
  cudaGetLastError()
D:\a\llama.cpp\llama.cpp\ggml\src\ggml-cuda\ggml-cuda.cu:115: CUDA error
```
