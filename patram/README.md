# SubToken — Patram 1.5 (`bharatgenai/Patram1.5-7B`) Workspace

Dedicated working directory for **v2 (`SubToken-Patram1.5-7B`)** compression, evaluation, and publishing.

## Contents
- [`ARCHITECTURE_DEEP_DIVE.md`](ARCHITECTURE_DEEP_DIVE.md) — Complete technical, layer-by-layer, tensor-by-tensor, and micro-atom reference (`7,760,786,896` params, `674` tensors, exact match proof).
- `raw_upstream/` — Cached public upstream artifacts:
  - `README.md` — `bharatgenai/Patram1.5-7B` model card (commit `02bef1fe7f87ee19288aacca852a7314567e3d96`)
  - `blog_text.txt` / `blog_raw.html` — BharatGen launch blog (`2026-11-26`)
  - `models_vision_text.txt` — BharatGen vision models overview page
  - `backbones/` — Raw configs of `google/siglip2-so400m-patch14-384` and `allenai/Olmo-3-7B-Instruct`
  - `molmo2_o_7b_reference/` — Raw configs, `model.safetensors.index.json`, and modeling code of exact-parameter-match sibling `allenai/Molmo2-O-7B` (`7,760,786,896` params, `Δ = 0`)

## Next Steps
1. Export `HF_TOKEN` (after accepting the gated form at `huggingface.co/bharatgenai/Patram1.5-7B`) and pull the remaining gated `.py`/`.json`/`NOTICE` files into `raw_upstream/` to diff against `molmo2_o_7b_reference/`.
2. Execute **Path A** (PyTorch BF16 baseline + modality-split precision + dynamic `max_crops` visual-token pruning on 1× L4) and **Path B** (`llama.cpp` GGUF + `mmproj` for 6–8 GB edge laptops).
