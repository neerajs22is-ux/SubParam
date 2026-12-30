---
license: apache-2.0
base_model: bharatgenai/Param2-17B-A2.4B-Thinking
pipeline_tag: text-generation
library_name: llama-cpp
tags:
  - gguf
  - llama-cpp
  - moe
  - indic
  - dynamic-quants
  - imatrix
  - dkl-probe
  - energy-efficiency
  - bharatgen
  - param2
  - subparam
# 11 evaluated languages (base model supports 22 Indian languages)
language:
  - en
  - hi
  - bn
  - ta
  - te
  - kn
  - ml
  - mr
  - gu
  - pa
  - or
---

![SubToken - SubParam Hero Banner](subparam_hero_banner.svg)

# SubParam-17B-A2.4B-GGUF

[Downloads](#downloads-2-builds-simple-choice) · [Run in 60s](#run-it-in-60-seconds) · [GitHub Repo](https://github.com/neerajs22is-ux/SubParam) · [Original Model](https://huggingface.co/bharatgenai/Param2-17B-A2.4B-Thinking) · [Attribution Audit](ATTRIBUTION_AUDIT.md) · [Raw Logs](https://github.com/neerajs22is-ux/SubParam/tree/main/results) · [BharatGen](https://bharatgen.com)

> **Built on BharatGen's Architecture:** Fast local inference on a 17.4B model is possible because of BharatGen's base design: Hybrid MoE (`17.4B` total / `2.4B` active, `64` routed + `2` shared experts), a compact 8-head GQA KV cache (`~42 KB/token`), and `~22.5T` tokens of 22-language pretraining. `Param2-17B-A2.4B-Thinking` was released openly under Apache 2.0 as an early post-training checkpoint for downstream adaptation by the DST / MeitY IndiaAI consortium anchored at IIT Bombay (alongside IIT Madras, IIIT Hyderabad, IIT Kanpur, IIT Hyderabad, IIT Mandi, IIM Indore, IIIT Delhi, and IIT Kharagpur). *Independent release by SubToken; not affiliated with or endorsed by BharatGen.*

**`9.00 GiB` instead of `32.45 GiB` (`-72.3%`).** Single-source GGUFs derived from BharatGen's 22-language MoE, measured against `bf16` across **`29,296` evaluation rows** and live GPU power meters.

---

## Downloads (2 Builds, Simple Choice)

Two clean builds, both with the fixed chat template already baked in. *(Internal log IDs `S1_9.0gib` and `Q4_K_M_clean` match the raw JSON logs in `results/`.)*

| Filename | Size | Best For | Key Stats | Tradeoff |
|---|---:|---|---|---|
| **`SubParam-9G-dKL.gguf`** *(Default · log: `S1_9.0gib`)* | **`9.00 GiB`** (`-72.3%`) | Everyday Indic chat, Hindi/Hinglish/Tamil math, strict instructions, 6 GB laptops (`48.3 tok/s`) & 12-24 GB GPUs (`118.83 tok/s` at `47.91 W`) | **`0.04557`** 8K KLD (`-43.8%` vs 4-bit), **`0.03291` mean / `0.00977` median** 16K KLD, **`89.71%` (8K) / `92.33%` (16K)** top-p, EN 8K **`0.02609` (`OK`, `94.61%` top-p, `p99 0.290`)**, full `9,788`-item `tier_F`: `59.7%` Indic GSM8K, `39.2%` Romanized GSM8K, `60.67%` `IFEval`, `50.0%` `pass^3`, `0.991x` think ratio. SHA-256: `6af257fee7ffcd976b67f29ce157dd4af4dcb69bc6d1acb8fc1e7c5beee38551` | `45.8%` `arc_challenge_indic` (`tier_F`, below our `48.0%` gate); `tier_P` `Layer A` `48.91%` vs `50.76%` |
| **`SubParam-Max-9.8G.gguf`** *(Max Science/MCQ · log: `Q4_K_M_clean`)* | **`9.82 GiB`** (`-69.7%`) | 12-16 GB+ GPUs where Indian science MCQ (`50.7%` `arc`), knowledge QA, and max `tier_P` accuracy matter most | **`65.30%`** Pooled Indic, **`50.7%`** `arc_challenge_indic`, **`59.0%`** `gsm8k_indic`, **`50.76%`** `Layer A` (`tier_P`, `+53` paired items over `SubParam-9G-dKL`) | `+0.82 GiB` larger, `0.08113` 8K KLD (just over our `0.08` `KL_CLIFF` warning band: `OK <= 0.03`, `WATCH <= 0.08`, `KL_CLIFF > 0.08`), **`86.69%` (8K)** top-p, not yet run on full `tier_F` |
| `param2_chat_template.jinja` | `2.7 KB` | Older tools or manual overrides | Standalone copy (**already embedded** inside both GGUFs) | N/A |

*Other ablation builds: `S2_8.2gib` (`8.196 GiB`) is kept as a research/causal-control build only (KLD, long-context KV curve, and L4 Watts; no `tier_F` run). `P1_conservative` (`9.18 GiB`, `65.00%` `IFEval` strict, `50.94%` `Layer A`, `90.29%` 8K top-p on `tier_P`) is documented in the tables below.*

![Inside Param2: The Front-Loaded Sensitivity Law (blk.1–20)](param2_layer_heatmap.svg)

---

## Run It in 60 Seconds

### Python (`huggingface_hub`)
```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="SubToken/SubParam-17B-A2.4B-GGUF",
    local_dir="SubParam-GGUF",
    allow_patterns=["SubParam-9G-dKL.gguf", "param2_chat_template.jinja"],
)
```

### `llama-server`
```bash
llama-server \
  -m SubParam-GGUF/SubParam-9G-dKL.gguf \
  -ngl 99 \
  -ctk q4_0 -ctv q4_0 -fa on -lm auto \
  --jinja \
  --no-reasoning-preserve
```
*(The fixed chat template is baked into the GGUF. Add `--chat-template-file SubParam-GGUF/param2_chat_template.jinja` only for older builds or overrides. On a 6 GB laptop GPU like RTX 4050, add `-ncmoe 12` and keep `-lm auto`, because `-lm none` crashes `mmq.cu:311` on 6 GB VRAM. Toggle non-thinking per request via `"chat_template_kwargs": {"enable_thinking": false}` on `POST /v1/chat/completions`.)*

### `llama-cpp-python`
```python
from llama_cpp import Llama

GGML_TYPE_Q4_0 = 2  # integer constant required by llama-cpp-python (not "q4_0")

llm = Llama(
    model_path="SubParam-GGUF/SubParam-9G-dKL.gguf",
    n_ctx=4096,
    n_gpu_layers=99,
    flash_attn=True,
    type_k=GGML_TYPE_Q4_0,
    type_v=GGML_TYPE_Q4_0,
)
out = llm.create_chat_completion(
    messages=[{"role": "user", "content": "தமிழ்நாட்டின் தலைநகரம் எது?"}],
    stop=["<<|EOS|>>", "<|im_end|>", "<|im_start|>"],
    temperature=0.0,
)
print(out["choices"][0]["message"]["content"])
```
*(Note: PyPI `llama-cpp-python`'s `create_chat_completion()` does not accept `chat_template_kwargs` directly; for per-request `enable_thinking: false` toggling, use `llama-server --jinja` above.)*

- **LM Studio / Jan / Open WebUI:** Flash Attention **ON**, KV cache `K`/`V` = `q4_0`, stop tokens `<<|EOS|>>`, `<|im_end|>`, `<|im_start|>`.

---

## Baseline Comparison

| Dimension | **OG `bf16` (`bharatgenai`)** | **Community Port (`militresearch` `Q4_K_M`)** | **SubParam (`SubParam-9G-dKL` + `SubParam-Max`)** |
|---|---|---|---|
| **Size & Hardware Fit** | `32.45 GiB` `bf16` GGUF (`~34.3 GB` safetensors); serves at TP1 on 1x 48 GB L40S or 80 GB H100 | `9.82 GiB` (`-69.7%`), 12-16 GB GPU or 6 GB w/ offload | **`9.00 GiB` (`-72.3%`)** & **`9.82 GiB` (`-69.7%`)**; verified on 24 GB L4 & 6 GB RTX 4050 |
| **Quantization Verification** | Ground-truth reference (upstream benchmarks + BhashaBench / ParamBench) | 4 smoke prompts, 0 benchmark scores, 0 KLD | **`29,296` logged rows** across 14 tasks (10 Indic scripts + EN) + exact 25/25 `IFEval` |
| **8K Mean KLD vs. `bf16`** | `0.000` (ref, `PPL=7.840` @ 8K) | Unreported *(`SubParam-Max`: `0.08113`)* | **`SubParam-9G-dKL`: `0.04557` (`-43.8%`, `WATCH`)** · 16K **`0.03291` mean / `0.00977` median** · EN 8K **`0.02609` (`OK`)** |
| **KV Cache & Speed** | `~42 KB/tok` (`~1.3-1.4 GB` @ 32k `f16`) | `f16` default, unbenchmarked | **`q4_0` KV (`~330 MB` @ 32k):** `118.83 tok/s` L4 · `S2` `120.9->97.0` (`4K->16K`) · **`48.32 tok/s` RTX 4050** |
| **Power & Cost** | L40S / H100 / A100 *(spec; unmeasured)* | Unmeasured | **L4 `SubParam-9G-dKL`: `47.91 W` avg (`72 W` TDP)** · **RTX 4050: `23.0-35.6 W` (`OEM TGP varies`) · `₹0.00606/correct` overall** |
| **Chat Template** | Documents `enable_thinking=False` (`4/300` leak) | Community template leaked `<think>` when off | **Fixed & embedded in GGUF** (Tamil: `"<சந்தி>"` -> **`"சென்னை."`, `2.7x` faster**) |
| **Single-Source Lineage** | Apache 2.0 upstream checkpoint | Unverified flags & SHA-256 | **Single-source `bf16` SHA-256** · zero `--allow-requantize` · `LICENSE` + `NOTICE` |

![How close is each GGUF to the original bf16 model?](frontier_size_vs_kld.svg)

---

## What We Found Inside Param2
- **Front-Loaded Sensitivity Law (Causal Proof at `8.196 GiB`):** On two **byte-identical `8,800,461,824` B** builds (`S2` SHA-256 `f409304ce3c9...` vs. `S2_est` SHA-256 `7a03d0794baa...`), protecting early MoE layers (`blk.1..9`, led by `blk.4.ffn_down_exps` promoted to `Q5_K` in `SubParam-9G-dKL`) beat protecting late layers (`blk.12..20`): **`S2_8.2gib` `0.07559` (`WATCH`, `49.29 W`)** vs. **`S2_est_8.2gib` `0.08039` (`KL_CLIFF`, `50.32 W`)**, a `+0.00480` 8K KLD delta (`+0.00161` 16K, `+0.00150` EN 8K, `+0.98 pt` 8K top-p); **`down > up > gate`**.
- **Typical-token fidelity & zero English drift:** `SubParam-9G-dKL` has a **median 16K KLD of `0.00977`** (the typical token is nearly indistinguishable from `bf16`), and held-out English 8K achieves **`0.02609` KLD (`OK`), `94.61%` top-p, and `p99 0.290`** even though calibration used Indic+romanized text (`+37.8%` harder on `bf16`: `6.4349 +/- 0.09685` vs `4.6705 +/- 0.07085` PPL).
- **Language-partitioned routing:** Indic-to-Indic top-16 Jaccard overlap is **`0.6500`** vs. Indic-to-EN **`0.2977`** (**`2.183x`** separation). Cold experts (`< 0.5%` Indic): **`195 / 1,280` (`15.2%`) by token traffic** vs **`202 / 1,280` (`15.78%`) by router-weight share** (`26` EN-hot).
- **GGUF conversion & loader notes:** `llama-perplexity` logs a GGUF load/converter warning for an empty token at index `8016` and `special_eos_id` absent from `special_eog_ids` (handled via explicit `STOP_TOKENS`; raw gated HF `tokenizer.json` was not inspected anonymously).
- **Reliability & Thinking Energy:** `pass^3` (`temp=0.6`): `SubParam-9G-dKL` L4 **`50.0%`** (`10/20`, `pass@1 70.0%`); local 4-bit **`30.0%`** (`3/10`, `pass@1 53.3%`). Cutting thinking to 64 tokens hit the cap on **`50/50` (`100%`)** GSM8K prompts (`49/50` at `b=128`, `39/50` at `b=192`, `26/50` at `b=256`), crashing accuracy to `12%` and burning **`+69%` more battery** per right answer (`481.2 J` vs `284.4 J` unrestricted; `b=0` cut math tokens `-46.7%` at `349.4 J/correct` / `35.6 W`):

![Why cutting thinking to 64 tokens wastes +69% more battery](energy_per_correct.svg)

---

## Indic Token Tax & Real Cost per 1,000 Words

Quantization does not change `Param2`'s 128K vocabulary, so tokens per word stay identical between `bf16` and GGUF. What `SubParam` changes is **what each token costs to run** (enabling a single `24 GB L4` at `47.91 W` or a `6 GB RTX 4050` laptop at `23.0 W`, plus `-73.5%` to `-82.8%` fewer wasted non-thinking tokens via the embedded template fix).

![The Indic Token Tax on Param2 (8,837 items)](indic_token_tax.svg)

Using observed decode throughput and live `nvidia-smi` Watts (**L4 `SubParam-9G-dKL`:** `118.83 tok/s` at `47.91 W` = **`0.403 J/tok`**, `₹0.105/1K tok` @ `₹45/hr`; **RTX 4050 `q4_0` KV:** `48.32 tok/s` at `23.03 W` = **`0.477 J/tok`**, `₹0.046/1K tok` @ `₹8/hr`):

| Script (`8,837`-item fertility) | Tokens / 1,000 Words | L4 `SubParam-9G-dKL` (`₹45/hr`) | 6 GB Laptop (`₹8/hr`) |
|---|---:|---:|---:|
| **English (`en`) / Hindi (`hi`)** | `1,492` / `1,489` | `601 J` · **`₹0.16`** | `711 J` · **`₹0.07`** |
| **Tamil (`ta`) / Kannada (`kn`)** | `2,629` / `2,778` | `1,060-1,120 J` · **`₹0.28-0.29`** | `1,253-1,324 J` · **`₹0.12-0.13`** |
| **Malayalam (`ml`)** | `2,936` | `1,184 J` · **`₹0.31`** | `1,399 J` · **`₹0.14`** |
| **Romanized Tamil (`ta_roman`)** | `3,747` | `1,511 J` · **`₹0.39`** | `1,786 J` · **`₹0.17`** |

*Note: `bf16` (`32.45 GiB`) requires a 48 GB L40S or 80 GB H100/A100 (`~300-400 W` TDP, unmeasured here). Illustrative `₹/correct` on `iter_00_tier_L` (`n=910`, separate from `29,296` rows): Laptop (`₹8/hr`) **`₹0.00606`** · Cloud API eq. (`₹50/1M tok`) **`₹0.01552`** · Colab L4 (`₹45/hr`) **`₹0.03409`**. On GSM8K (`n=50`, RTX 4050 `₹8/hr`): `b=0` **`₹0.02181`** · `b=-1` **`₹0.02607`** (`284.4 J/correct`) · `b=64` **`₹0.04558`** (`481.2 J/correct`).*

---

## Scope & Honest Limitations
- **Row-count breakdown (`29,296` total):** `9,788` A100 `bf16` (`tier_F`) + `9,788` L4 `SubParam-9G-dKL` (`tier_F`) + `9,420` L4 `tier_P` (`3,140 x 3`: `SubParam-Max`, `P1`, `P2`) + `300` RTX 4050 energy-sweep gens (`50 x 6`) = **`29,296`** (zero overlap double-counting). `pass^3` added `30` local + `60` L4 rollouts; `iter_00_tier_L` (`n=910`) is tracked separately.
- **Why `tier_P` vs. `tier_F`:** `SubParam-9G-dKL` (`S1_9.0gib`) ran full `tier_F` (`9,788`). `SubParam-Max` (`Q4_K_M_clean`), `P1`, and `P2` ran `tier_P` (`3,140`) so compute stayed reserved for **`v2 · SubPatram-1.5-7B`**. `tier_P` (`n=3,140`) is the exact 1:1 overlap (`SubParam-9G-dKL` rose `+7.7 pt` on `gsm8k_indic` going from `n=100` `tier_P` to `n=300` `tier_F`).
- **Harness boundary:** `bf16` (`tier_F`, `9,788`) used A100 `lm-eval` continuation logprobs (and unstripped planning prose on `IFEval`: `33.67%` `tier_F` / `27.00%` `tier_P`). Never compare those silently against L4 `llama-server` 1-shot logprobs.
- **Known `tier_P` truncation causes:** `P1`'s `-12.0 pt` `gsm8k_indic` drop (`59.0% -> 47.0%`) came from `length=512` truncations doubling (`17 -> 32`, `36` on `P2`); `gsm8k_roman` (`17.5% -> 37.5%`) reflects small `n=40` (overlapping Wilson CIs, `pred_none=0`) plus `6/40` vs `3/40` truncations.
- **Generation truncations & stopped-cleanly accuracy (`SubParam-9G-dKL` `tier_F`):** `gsm8k_indic` hit the 512-token cap on `74/300` (`24.7%`) items (stopped-cleanly accuracy: **`77.0%`**, `174/226` vs `59.7%` overall); `triviaqa_en` truncated `68/300` (`22.7%`, **`67.2%`** clean vs `56.7%` overall); `ifeval` truncated `55/300` (`18.3%`); `gsm8k_indic_roman` truncated `8/120` (`6.7%`, `41.1%` clean).
- **Per-language spread (`15-23 pt` across 10 Indic scripts):** On `SubParam-9G-dKL` `tier_F`, **Odia (`or`)** is consistently the weakest MCQ script (`arc_challenge_indic`: `or 36.0%` vs `kn 55.0%`, `19.0 pt` spread; `triviaqa_indic_mcq`: `or 61.0%` vs `bn 78.0%`, `17.0 pt`; `indic_boolq`: `ta 70.0%` vs `hi 85.0%`, `15.0 pt`; `gsm8k_indic`: `mr 46.7%` vs `gu 70.0%`, `23.3 pt`).
- **Missing MCQ choice slots (`missing_choices`):** On `indic_boolq` (`n=1,000`), `SubParam-9G-dKL` logged `83` rows (`89` slots) with `missing_choice_count > 0` (`Q4_K_M_clean`: `38/300`, `P2`: `37/300`, `P1`: `25/300`). Single-missing rows actually scored **`85.5%`** vs **`77.4%`** on clean rows (when one option drops out of top-128, the surviving answer is high-confidence). Only `6/1,000` (`0.6%`) had both labels missing and defaulted to `'no'` (never skipped; `bf16` A100 had `0` missing choices via full continuation logprobs).
- **`S2_est_8.2gib`:** Metrics-only causal control (KLD/PPL/speed/power, no `tier_F`).

---

## Full Benchmark, Ablation & Energy Tables

*Auto-generated from raw JSON logs (`python scripts/generate_release_report.py`). Raw log IDs: `S1_9.0gib` = **`SubParam-9G-dKL`**, `Q4_K_M_clean` = **`SubParam-Max`**.*

<!-- AUTO_GENERATED_TABLES -->

---

## Technical Specs & License
- **Coming next:** **v2 · `SubPatram-1.5-7B`** (`bharatgenai/Patram1.5-7B`, OCR 3.0 + SigLIP2 + Olmo-3-7B, Apache 2.0).
- **Architecture:** `bailingmoe2`, `17,413,269,376` total params (`~2.4B` active), `21` layers (`1` dense + `20` MoE), `64` routed experts (top-6) + `2` shared experts, `8` GQA KV heads (`~42 KB/tok` KV), `128,000` vocab, `32k` context, `bos=2, eos=3, eot=22`, `292` GGUF tensors (`60` fused 3D `(2048, 2048, 64)` expert tensors + `107` `Q6_K`-pinned anchors + `FP32` routers).
- **Build:** `llama.cpp` `b20d25c0039729d5377509de1e1cd3fb6fe7e910` (`CUDA 13.0`, `sm_89`, `USE_GRAPHS=1`, FlashAttention `q4_0-q4_0`), `scripts/patch_llama_cpp_param2.py`.
- **Apache 2.0:** Full license text in `LICENSE`, provenance and changes in `NOTICE`, fairness audit in `ATTRIBUTION_AUDIT.md` (naming complies with `bharatgen.com/licence/#names`). Upstream: `bharatgenai/Param2-17B-A2.4B-Thinking` (BharatGen Technology Foundation). Initial `bailingmoe2` converter mapping credited to `militresearch/Param2-17B-A2.4B-Thinking-GGUF`.
