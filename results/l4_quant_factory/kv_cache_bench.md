# Separate KV-Cache Quantization Benchmark (L4, Q4_K_M_clean, depth=4096)

| KV Type | Status | pp512 tok/s | tg128 tok/s |
|---|---|---:|---:|
| `f16` | OK | 5005.38 | 122.59 |
| `q8_0` | OK | 4810.59 | 120.81 |
| `q4_0` | OK | 4702.24 | 121.10 |
