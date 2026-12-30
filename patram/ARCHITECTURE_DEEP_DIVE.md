# Patram 1.5 (`bharatgenai/Patram1.5-7B`) — Deep Architecture & Micro-Atom Dossier

**Last updated:** 2026-12-30  
**Target repo:** [`bharatgenai/Patram1.5-7B`](https://huggingface.co/bharatgenai/Patram1.5-7B)  
**Pinned HF commit SHA:** `02bef1fe7f87ee19288aacca852a7314567e3d96`  
**Release date:** 2026-11-26  
**License:** Apache 2.0 (gated click-through form on HF; auto-approved)  
**Total parameters (BF16 safetensors):** **`7,760,786,896`** (`15,521,719,860` bytes / `14.46 GiB` across 3 shards)  
**Naming rule (BharatGen):** Release names must **not** start with `BharatGen`, `Param`, `Patram`, `Shrutam`, or `Sooktam`. Our downstream name `SubToken-Patram1.5-7B` complies.

> **Provenance & Verification Tagging**
> - **`[OBSERVED: Patram1.5-7B]`** — verified directly from `bharatgenai/Patram1.5-7B` HF API, `README.md`, or `bharatgen.com` (`raw_upstream/README.md`, `blog_text.txt`, `models_vision_text.txt`).
> - **`[OBSERVED: Upstream Backbone]`** — verified directly from ungated `google/siglip2-so400m-patch14-384` (`e8e48729...`) and `allenai/Olmo-3-7B-Instruct` (`6e5971d9...`).
> - **`[OBSERVED: Exact-Match Sibling Molmo2-O-7B]`** — verified directly from ungated `allenai/Molmo2-O-7B` (`78441065...`), which has the **exact same `7,760,786,896` parameter count** (`0` parameter diff), identical `chat_template_jinja` (all 41 `DEMO_STYLES`), and identical `tokenizer_config`. **Must be diffed directly against gated `Patram1.5-7B` files once `HF_TOKEN` is set.**

---

## 1. Executive Summary & Lineage

Patram 1.5 (`bharatgenai/Patram1.5-7B`) is BharatGen's multi-task open-weight Vision-Language Model (VLM) for end-to-end document intelligence, introducing **OCR 3.0** (prompt-controlled extraction, formatting, masking, and quality flags) and **Abstention** ("I don't know" with reason when evidence is missing, blurred, ambiguous, or contradictory).

**Key architectural discovery `[OBSERVED]`:**
Patram 1.5 7B is structurally identical in parameter count, tokenizer config, and chat template to **`allenai/Molmo2-O-7B`**:

| Property | `bharatgenai/Patram1.5-7B` | `allenai/Molmo2-O-7B` | Match |
|---|---|---|---|
| Total parameters | `7,760,786,896` (BF16, 3 shards) | `7,760,786,896` (F32, 7 shards) | **Exact (`Δ = 0`)** |
| Vision encoder | `google/siglip2-so400m-patch14-384` | `google/siglip2-so400m-patch14-384` | **Exact** |
| Language decoder | `allenai/Olmo-3-7B-Instruct` | `allenai/Olmo-3-7B-Instruct` | **Exact** |
| `model_type` | `patram15` | `molmo2` | Renamed wrapper |
| `architectures` | `Patram15ForConditionalGeneration` | `Molmo2ForConditionalGeneration` | Renamed wrapper |
| `tokenizer_config` | `bos/eos/unk=<\|endoftext\|>`, `pad=<\|pad\|>` | Same | **Exact** |
| `chat_template_jinja` | 41 `DEMO_STYLES` Molmo2 template | Same 41 `DEMO_STYLES` template | **Exact** |
| Context length | `32,768` (published README) | `65,536` (`max_position_embeddings`) | Published cap |
| Extra repo files | `vision_ops_patram15.py`, `vllm_patch/*`, `examples/*` | Standard Molmo2 files | Added for serving/demo |

---

## 2. Exact Parameter & Tensor Budget (`EXACT DIFF = 0`)

Verified programmatically against `model.safetensors.index.json` (`674` tensors) `[OBSERVED: Exact-Match Sibling Molmo2-O-7B]`:

| Component | Shape / Dimensions | Parameters | % of Model | Tensors | Quant Sensitivity |
|---|---|---:|---:|---:|---|
| **`image_vit`** (25 resblocks `0..24`, pruned!) | `d=1152`, `ffn=4304`, `16h×72`, `patch=14`, `378×378` | **382,505,936** | **4.93%** | **403** | **Keep BF16/FP16** |
| ↳ `patch_embedding` (Conv/Linear `w+b`) | `(1152, 588)` + `(1152,)` | 678,528 | 0.01% | 2 | Keep BF16/FP16 |
| ↳ `positional_embedding` | `(729, 1152)` (`27×27` grid) | 839,808 | 0.01% | 1 | Keep BF16/FP16 |
| ↳ `25 × resblock` (16 tensors/block) | 2× LN (`w+b`), `wq/wk/wv/wo` (`w+b`), `w1/w2` (`w+b`) | 380,987,600 | 4.91% | 400 | Keep BF16/FP16 |
| **`image_pooling_2d`** (MHA cross-pool) | `in=2304 → d=1152`, `16h×72`, with biases | **9,294,336** | **0.12%** | **8** | **Keep BF16/FP16** |
| **`image_projector`** (SwiGLU, **no bias**) | `w1,w3: 1152→11008`, `w2: 11008→4096`, `SiLU` | **70,451,200** | **0.91%** | **3** | **Keep BF16/Q8_0** |
| **`transformer.wte.embedding`** | `(100278, 4096)` base Olmo-3 vocab | **410,738,688** | **5.29%** | **1** | **Keep Q6_K/Q8_0** |
| **`transformer.wte.new_embedding`** | `(128, 4096)` multimodal special tokens | **524,288** | **0.01%** | **1** | **Keep BF16/FP16** |
| **`transformer.blocks.0..31`** (32 layers) | `d=4096`, `ffn=11008`, `32h/32kv×128`, Post-Norm | **6,476,529,664** | **83.45%** | **256** | **Primary target** |
| **`transformer.ln_f`** | RMSNorm `(4096,)`, `eps=1e-6` | **4,096** | **0.00%** | **1** | **Keep F32/BF16** |
| **`lm_head.weight`** (untied) | `(100278, 4096)` | **410,738,688** | **5.29%** | **1** | **Keep Q6_K/Q8_0** |
| **TOTAL** | | **`7,760,786,896`** | **100.00%** | **674** | **`Δ = 0` exact** |

**Key takeaway for `SubToken-Patram1.5-7B`:**
Only **`5.96%`** of the entire model (`462.3M` params = `0.86 GiB` in BF16) is the vision encoder + pooling + projector! You can keep **100% of the vision stack untouched in 16-bit** and still get massive compression by focusing on the **`83.45%`** (`6.48B`) Olmo-3 decoder blocks.

---

## 3. End-to-End Architecture Flow

```mermaid
flowchart TD
    IMG["Document Image (arbitrary H×W)"] --> TILING["Dynamic Overlapping Multi-Crop<br/>select_tiling(max_crops=8, margins=[4,4])<br/>+ 1 full resized low-res overview"]
    TILING --> CROPS["N+1 crops at 378×378 px<br/>14×14 patches → 27×27 = 729 patches/crop<br/>norm: mean=0.5, std=0.5, bilinear"]
    CROPS --> VIT["SigLIP2-SO400M Vision ViT<br/>25 resblocks (0..24; 25,26 & MAP head dropped)<br/>d=1152, ffn=4304, 16h×72, gelu_pytorch_tanh<br/>float32_attention=True"]
    VIT --> CONCAT["Multi-layer Feature Concat<br/>vit_layers=[-3, -9] → blocks [24, 18]<br/>cat([h_24, h_18], dim=-1) → 2304-d"]
    CONCAT --> POOL["image_pooling_2d (2×2 window, video 3×3)<br/>MHA: Q=masked_mean(to_pool), K/V=to_pool<br/>2304→1152, 16h×72, float32_attention=True<br/>4× visual token compression"]
    POOL --> PROJ["image_projector (SwiGLU, no bias)<br/>w2(silu(w1(x)) * w3(x))<br/>1152 → 11008 → 4096"]
    TXT["Prompt + Special Tokens<br/>wte.embedding (100278) + wte.new_embedding (128)"] --> MERGE["Scatter projected image embeddings<br/>into <im_patch>/<im_low> positions"]
    PROJ --> MERGE
    MERGE --> LLM["32 × Molmo2PostNormDecoderLayer (Olmo-3-7B)<br/>d=4096, ffn=11008, 32Q/32KV MHA (head_dim=128)<br/>global QK-norm, inside-branch post-RMSNorm<br/>bidirectional attn inside image blocks (token_type_ids==1)<br/>YaRN RoPE on 24 layers, unscaled on [3,7,11,15,19,23,27,31]"]
    LLM --> HEAD["transformer.ln_f (RMSNorm 4096)<br/>→ lm_head (100278×4096, untied)"]
```

---

## 4. Micro-Atom Layer-by-Layer Specification

### 4.1 Image Preprocessor & Token Math (`image_processing_molmo2.py`)
- **Base crop resolution:** **`378 × 378`** (adapted from SigLIP2's native `384 × 384` so `378 / 14 = 27` divides cleanly with zero remainder).
- **Normalization:** `do_convert_rgb=True`, `rescale=1/255`, `mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]`, `resample=2` (bilinear).
- **Dynamic tiling (`select_tiling`):** Picks `(rows, cols)` with `rows * cols ≤ max_crops (8)` minimizing downscaling (or upscaling if all tiles exceed image size).
- **Overlapping crops (`overlap_margins=[4, 4]`):**
  - Patches per crop dim: `27`
  - Overlap border: `4` left + `4` right = `8` patches (`112 px`)
  - Usable interior window per crop: `27 - 8 = 19` patches (`266 × 266 px`)
- **Pooling:** **`pooling_size=[2, 2]`** for images (`[3, 3]` for video, `num_frames=384`, `sampling_fps=2`, `max_fps=2.0`, `frame_sample_mode="uniform_last_frame"`).
  - One resized overview (`27×27` patches) pooled `2×2` → `ceil(27/2) × ceil(27/2) = 14 × 14 =` **`196` image tokens** (plus row/col/start/end delimiters).
  - Maximum 8 high-res crops → dramatically higher visual token count per dense A4 scan! **Visual token pruning / dynamic `max_crops` capping (`max_crops=4` or `2` vs `8`) is a primary latency/memory lever for Path A.**
- **Video processor (`video_preprocessor_config.json`):** Present in both repos; `Patram1.5-7B` even ships `examples/assets/lecture.mp4`.

### 4.2 Vision Encoder (`model.vision_backbone.image_vit`)
- **Pruned depth:** `vit_config.num_hidden_layers = 27`, **only `25` blocks (`0..24`) stored** because `adapter_config.vit_layers = [-3, -9]` resolves to `[24, 18]` → `last_layer_needed = max(24, 18) + 1 = 25`. Layers `25`, `26`, `post_layernorm`, and SigLIP2's MAP attention head are **dropped**.
- **Per-block tensors (16 tensors × 25 = 400):**
  - `attention_norm.{weight,bias}` `(1152,)` — LayerNorm, `eps=1e-6`
  - `attention.{wq,wk,wv,wo}.{weight,bias}` `(1152, 1152)` — `16` heads × `72` head_dim, **`float32_attention=True`**
  - `ffn_norm.{weight,bias}` `(1152,)` — LayerNorm, `eps=1e-6`
  - `feed_forward.w1.{weight,bias}` `(4304, 1152)` + `w2.{weight,bias}` `(1152, 4304)` — `gelu_pytorch_tanh`
- **No RoPE inside ViT** — uses learned `positional_embedding` `(729, 1152)`.

### 4.3 Vision-Language Adapter (`image_pooling_2d` + `image_projector`)
1. **Feature concat:** `cat([hidden_states[24], hidden_states[18]], dim=-1)` → `(B, T, 729, 2304)`. Note: combines **late semantic features** (layer 24) with **mid-level OCR/edge/layout features** (layer 18).
2. **2D Attention Pooling (`image_pooling_2d`):**
   - Groups `2×2` patches (`to_pool: [*, 4, 2304]`) with `pooling_attention_mask=True`
   - Computes query = masked mean of `to_pool` over the `2×2` window
   - Cross-attends with `wq, wk, wv` (`2304 → 1152`, bias) and `wo` (`1152 → 1152`, bias), `16` heads × `72` head_dim, **`float32_attention=True`**
3. **SwiGLU Projector (`image_projector`, NO biases):**
   - `w1`: `(11008, 1152)` (gate)
   - `w3`: `(11008, 1152)` (up)
   - `w2`: `(4096, 11008)` (down)
   - Formula: `out = w2(silu(w1(x)) * w3(x))`

### 4.4 Language Decoder (`model.transformer.blocks.0..31` — Olmo-3-7B-Instruct)
- **Layer class:** `Molmo2PostNormDecoderLayer` (**inside-branch post-RMSNorm**, NOT standard LLaMA pre-norm!):
  ```python
  h = residual + dropout(attn_norm(self_attn(residual)))
  out = h + dropout(ff_norm(mlp(h)))
  ```
- **Per-block tensors (8 tensors × 32 = 256):**
  - `self_attn.att_proj.weight` `(12288, 4096)` — **fused QKV**, no bias, split `(4096, 4096, 4096)`
  - `self_attn.q_norm.weight` `(4096,)` — **flattened global `olmo` Q-norm**, `eps=1e-6` (**NOT per-head 128!**)
  - `self_attn.k_norm.weight` `(4096,)` — **flattened global `olmo` K-norm**, `eps=1e-6` (**NOT per-head 128!**)
  - `self_attn.attn_out.weight` `(4096, 4096)` — no bias
  - `attn_norm.weight` `(4096,)` — `eps=1e-6`
  - `mlp.ff_proj.weight` `(22016, 4096)` — **fused `(x, gate)`**, no bias: `x, gate = chunk(2); silu(gate) * x` (note order: **`x` first, `gate` second!**)
  - `mlp.ff_out.weight` `(4096, 11008)` — no bias
  - `ff_norm.weight` `(4096,)` — `eps=1e-6`
- **Full MHA (NOT GQA!):** `num_attention_heads = 32`, `num_key_value_heads = 32`, `head_dim = 128`.
- **RoPE & YaRN (`rope_theta = 500000.0`):**
  - `rope_scaling`: `rope_type="yarn"`, `factor=8.0`, `original_max_position_embeddings=8192`, `max_position_embeddings=65536`, `beta_fast=32.0`, `beta_slow=1.0`, `attention_factor=1.2079441541679836`.
  - **`rope_scaling_layers` (24 layers):** `[0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30]` (every 3 of 4 layers — matches Olmo-3's `sliding_attention` layers!).
  - **Unscaled layers (8 layers):** `[3, 7, 11, 15, 19, 23, 27, 31]` (every 4th layer — matches Olmo-3's `full_attention` layers!).
  - **Note to verify against `modeling_patram15.py`:** Check whether Patram 1.5 enforces Olmo-3's `sliding_window=4096` mask on the 24 layers or runs full attention like `Molmo2-O-7B` config.
- **Bidirectional image attention:** `token_type_ids_mask_function` enables full bidirectional attention whenever both `q_idx` and `kv_idx` belong to image tokens (`token_type_ids == 1`), causal otherwise.

### 4.5 Embeddings & Special Vision/Video Tokens
- `wte.embedding`: `(100278, 4096)` (frozen/base vocab; `bos/eos/unk = <|endoftext|>`, `pad = <|pad|>`)
- `wte.new_embedding`: `(128, 4096)` (concatenated along dim 0 → total `100,406` rows)
- `lm_head.weight`: `(100278, 4096)` (**untied**!)
- Special multimodal token IDs (`added_tokens.json`):
  - `100278`: `<im_start>`
  - `100279`: `<im_end>`
  - `100280`: `<im_patch>` (`image_high_res_id`, `image_patch_id`)
  - `100281`: `<im_col>` (`image_col_id`)
  - `100282`: `<low_res_im_start>`
  - `100283`: `<|image|>`
  - `100284`: `<im_low>` (`image_low_res_id`)
  - `100285`: `<frame_start>`
  - `100286`: `<frame_end>`
  - `100287`: `<|video|>`

---

## 5. Published Capabilities & Benchmarks `[OBSERVED: Patram1.5-7B & BharatGen Blog]`

- **Authors:** Anirudh Srinivasan, Srihari Bandarupalli, Raghuveer R, Aryan Jain, Sreevatsa S, Hrithik Sagar, Ravi Kiran Sarvadevabhatla.
- **Evaluation scope:** **49 benchmarks** = **15 PatramBench tasks** (`11,828` items on `8,773` pages, English) + **34 public benchmarks** (English test items only), against 27 external systems (20 VLMs + 7 OCR/parsing specialists).
- **Headline reported scores:**
  - **Overall score:** **`83`** (tied #1 of 21 VLMs with `Qwen3.5-397B-A17B` at 51× size and `DeepSeek-V4.1-Flash` at 97× size)
  - **PatramBench (15 tasks):** **`85`** (#1 at ≤10B)
  - **Public benchmarks (34):** **`81`** (tied with `Qwen3.5-9B`)
  - **OCR 3.0 task (PatramBench):** **`96`** (#1 at its size)
  - **Abstention task (PatramBench):** **`87`** (#1 of 21 VLMs)
  - **Perception vs 7 OCR specialists:** **`88`** PatramBench / **`83`** public (vs next-best Chandra OCR 2 at `77` / `76`)
  - **Token efficiency:** **`21×` fewer tokens** than `Qwen3.5-9B` (thinking ON) at equal QA accuracy (`85` vs `85`) — Patram 1.5 answers directly without verbose thinking chains.
- **Recommended inference:** `torch==2.10.0`, `transformers==4.57.6`, `trust_remote_code=True`, greedy decoding (`do_sample=False`). vLLM ships custom patch in `vllm_patch/patram15_vllm0.30.0_patched.py` + `chat_template_trained.jinja`.

---

## 6. Compression, Quantization & Edge Serving Implications (for `SubToken-Patram1.5-7B`)

1. **KV-cache is HUGE because of 32:32 Full MHA:**
   - Per token (BF16 K+V across 32 layers): `32 × 2 × 32 × 128 × 2 B` = **`524,288 B` (`512 KiB/token`)**!
   - `2K` ctx = **`1.0 GiB`**, `4K` ctx = **`2.0 GiB`**, `8K` ctx = **`4.0 GiB`**, `32K` ctx = **`16.0 GiB`**!
   - **Implication:** On a 6–8 GB laptop GPU, **KV-cache quantization (`q8_0` / `q4_0`) + visual token capping (`max_crops`) matters dramatically more than on Param2 (MoE/GQA)!**
2. **Modality-Split Precision (Path A):**
   - `image_vit` (`382.5M`, **4.93%**) + `image_pooling_2d` (`9.3M`, **0.12%**) + `image_projector` (`70.5M`, **0.91%**) = only **`0.86 GiB` in BF16**!
   - Keep **ViT + Pooling + Projector untouched at BF16/FP16** (especially because `float32_attention=True` in both ViT and pooling!).
   - Quantize **only the 32 Olmo-3 decoder blocks (`6.48B`, 83.45%)** — e.g. `Q4_K_M` (`~3.6 GiB` weights) → total edge footprint **`~4.5–5.5 GiB` VRAM**!
3. **`llama.cpp` / GGUF + `mmproj` Gotchas (Path B):**
   - Must check/implement `molmo2` / `patram15` conversion in `convert_hf_to_gguf.py` & `mtmd` (`clip.cpp`):
     - `image_vit` has **25 blocks (`0..24`)**, not 27, and **no `post_layernorm` or MAP head**.
     - Adapter taps **both** layer `24` and layer `18` (`vit_layers=[-3, -9]`), concatenates to `2304`, runs `2×2` masked attention pooling (`image_pooling_2d`), then SwiGLU projector (`w1, w3, w2`, no bias).
     - LLM uses **inside-branch post-norm** (`Molmo2PostNormDecoderLayer`), **global flattened QK-norm** (`4096`), **fused QKV (`att_proj`)**, **fused Gate+Up (`ff_proj` with `x` before `gate`!)**, **24-layer selective YaRN**, **bidirectional image attention**, and **`wte.embedding` + `wte.new_embedding` concatenation**.
4. **Fits 1× Colab L4 (`22.5 GiB`) natively in BF16!**
   - Weights: `14.46 GiB` → leaves `~8 GiB` VRAM for activations/KV cache at moderate batch/crop sizes. Zero A100 needed.

---

## 7. Items to Verify Once `HF_TOKEN` Is Set (Gated Access)

1. Diff `bharatgenai/Patram1.5-7B`'s `config.json` vs `raw_upstream/molmo2_o_7b_reference/config.json` (especially `rope_scaling_layers`, `sliding_window`, `max_crops`, `pooling_size`, `vit_layers`).
2. Diff `modeling_patram15.py` vs `modeling_molmo2.py` — check any custom changes for OCR 3.0, abstention, or attention masking.
3. Read `vision_ops_patram15.py` (not present in `Molmo2-O-7B`!).
4. Diff `vllm_patch/chat_template_trained.jinja` vs `chat_template.jinja`!
5. Read `NOTICE` for exact Apache 2.0 + upstream attribution text required for our release.
6. Read `examples/hf_examples.py` and `examples/vllm_examples.py` for official prompt phrasing & expected outputs.
