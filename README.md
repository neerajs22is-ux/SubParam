<div align="center">

<img src="release/subparam_hero_banner.svg" alt="SubToken - SubParam Hero Banner" width="100%" />

# SubToken - SubParam

**Pushing Indian open-weight AI to the efficiency frontier: smaller, faster, and rigorously measured.**

[![Hugging Face](https://img.shields.io/badge/Hugging_Face-SubToken%2FSubParam-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/SubToken/SubParam-17B-A2.4B-GGUF)
[![Release](https://img.shields.io/github/v/release/neerajs22is-ux/SubParam?style=flat-square&color=B45309&label=Release)](https://github.com/neerajs22is-ux/SubParam/releases)
[![CI](https://img.shields.io/github/actions/workflow/status/neerajs22is-ux/SubParam/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/neerajs22is-ux/SubParam/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-2E7D32?style=flat-square)](LICENSE)
[![Base Model](https://img.shields.io/badge/Base-BharatGen_Param2--17B--A2.4B-1E3A8A?style=flat-square)](https://huggingface.co/bharatgenai/Param2-17B-A2.4B-Thinking)
[![Open in Colab](https://img.shields.io/badge/Colab-Reproduce_Gate_1-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/neerajs22is-ux/SubParam/blob/main/colab/SubToken_L4_Gate1_DKL.ipynb)
[![GitHub Stars](https://img.shields.io/github/stars/neerajs22is-ux/SubParam?style=flat-square&color=44403C)](https://github.com/neerajs22is-ux/SubParam/stargazers)

[Download SubParam (HF)](https://huggingface.co/SubToken/SubParam-17B-A2.4B-GGUF) · [Model Card](release/MODEL_CARD.md) · [Original Model](https://huggingface.co/bharatgenai/Param2-17B-A2.4B-Thinking) · [Benchmarks](BENCHMARKS.md) · [Attribution Audit](release/ATTRIBUTION_AUDIT.md) · [Raw Logs](results/) · [Roadmap](PLAN.md) · [Contribute](CONTRIBUTING.md) · [BharatGen](https://bharatgen.com)

</div>

SubToken is an open research initiative building reproducible compression, evaluation, and energy-benchmarking pipelines for sovereign Indian models. Every release ships with clean single-source lineage, full per-language scores, real GPU Watt/Joule telemetry, and raw JSON logs so every number can be checked directly.

| Active Release | Coming Next |
|---|---|
| **v1 · `SubParam`** (`bharatgenai/Param2-17B-A2.4B-Thinking`, 22 languages, Apache 2.0) | **v2 · `SubPatram-1.5-7B`** (`bharatgenai/Patram1.5-7B`, OCR 3.0 + SigLIP2 + Olmo-3-7B) |

---

## SubParam (`bharatgenai/Param2-17B-A2.4B-Thinking`)

**`9.00 GiB` instead of `32.45 GiB` (`-72.3%`).** Standard quantization gives all 20 MoE layers the same bit-width, or guesses importance from activation norms. When we probed `Param2` tensor by tensor with `--dkl-probe`, we found a clear pattern (the **Front-Loaded Sensitivity Law**): early MoE layers (**`blk.1-9`**, peaking at `blk.4.down`) drive most of the quality drift, while later layers (`blk.12-20`) compress cleanly.

To test this directly, we built two **byte-identical `8.20 GiB` (`8,800,461,824` B)** models (`S2` SHA-256 `f409304ce3c9...` vs. `S2_est` SHA-256 `7a03d0794baa...`). Protecting early layers (`S2 Measured`) beat the default inverted heuristic (`S2 Estimated`) on every metric, staying under the `0.08` drift cliff (`0.0756` vs `0.0804`) and drawing `1.03 W` less on an L4:

![Inside Param2: The Front-Loaded Sensitivity Law (blk.1–20)](release/param2_layer_heatmap.svg)

---

## Downloads (2 Builds, Simple Choice)

Two clean builds on Hugging Face so you do not have to guess across ten files. Both ship with the fixed chat template already baked in.

| Build (HF Filename) | Size | Best For | Key Stats | Tradeoff |
|---|---:|---|---|---|
| **`SubParam-9G-dKL`** *(Default)*<br>`SubParam-9G-dKL.gguf` *(log: `S1_9.0gib`)* | **`9.00 GiB`** (`-72.3%`) | Everyday Indic chat, Hindi/Hinglish/Tamil math, strict instructions, 6 GB laptops (`48.3 tok/s`) & 12-24 GB GPUs (`118.8 tok/s` at `47.91 W`) | **`0.04557`** 8K KLD (`-43.8%` vs 4-bit), **`0.03291` mean / `0.00977` median** 16K KLD, **`89.71%` (8K) / `92.33%` (16K)** top-p, EN 8K **`0.02609` (`OK`, `94.61%` top-p, `p99 0.290`)**, full `9,788`-item `tier_F`: `59.7%` Indic GSM8K, `39.2%` Romanized GSM8K, `60.67%` `IFEval`, `50.0%` `pass^3`, `0.991x` think ratio | `45.8%` `arc_challenge_indic` (`tier_F`, below our `48.0%` gate); `tier_P` `Layer A` `48.91%` vs `50.76%` |
| **`SubParam-Max`** *(Max Science/MCQ)*<br>`SubParam-Max-9.8G.gguf` *(log: `Q4_K_M_clean`)* | **`9.82 GiB`** (`-69.7%`) | 12-16 GB+ GPUs where Indian science MCQ (`50.7%` `arc`), knowledge QA, and max `tier_P` accuracy matter most | **`65.30%`** Pooled Indic, **`50.7%`** `arc_challenge_indic`, **`59.0%`** `gsm8k_indic`, **`50.76%`** `Layer A` (`tier_P`, `+53` paired items over `SubParam-9G-dKL`) | `+0.82 GiB` larger, `0.08113` 8K KLD (just over our `0.08` `KL_CLIFF` warning band: `OK <= 0.03`, `WATCH <= 0.08`, `KL_CLIFF > 0.08`), **`86.69%` (8K)** top-p, not yet run on full `tier_F` |

```bash
# Quick start (fixed chat template is baked in; add -ncmoe 12 on a 6 GB laptop GPU)
llama-server -m SubParam-9G-dKL.gguf -ngl 99 -ctk q4_0 -ctv q4_0 -fa on -lm auto --jinja --no-reasoning-preserve
```

> [!TIP]
> **6 GB laptop GPU?** Add `-ncmoe 12` and keep `-lm auto` (`48.3 tok/s` at `23.0 W` on RTX 4050; `-lm none` crashes `mmq.cu:311` on 6 GB VRAM). Copy-paste snippets for `huggingface_hub`, `llama-cpp-python`, and LM Studio live in [`release/MODEL_CARD.md`](release/MODEL_CARD.md). `S2_8.2gib` (`8.196 GiB`) is kept as a research/causal-control build only (no `tier_F` run), and `P1_conservative` (`9.18 GiB`, `65.00%` `IFEval` on `tier_P`) is documented in `results/`.

### Will It Run on Your Hardware?

| Hardware Tier | Recommended Build | Extra Flag | Status / Measured Speed |
|---|---|---|---|
| **6 GB Laptop GPU** *(RTX 4050 + 16 GB RAM)* | `SubParam-9G-dKL` (`9.00 GiB`) | `-ncmoe 12 -lm auto` | **Verified:** `48.3 tok/s` @ `23.0 W` |
| **12 GB GPU** *(RTX 3060 / 4070)* | `SubParam-9G-dKL` (`9.00 GiB`) | `-ngl 99` *(full VRAM)* | Fits 100% in VRAM + `q4_0` KV cache |
| **16-24 GB GPU** *(L4 / RTX 4080 / 3090 / 4090)* | `SubParam-9G-dKL` or `SubParam-Max` | `-ngl 99` *(full VRAM)* | **Verified (L4):** `118.8 tok/s` @ `47.91 W` |
| **16 GB+ Apple Silicon** *(M1/M2/M3/M4)* | `SubParam-9G-dKL` (`9.00 GiB`) | Metal unified memory | Fits cleanly in unified RAM (`2.4B` active) |

---

> [!IMPORTANT]
> **Built on BharatGen's Architecture:** Running a 17.4B model at `48.3-122.6 tok/s` on consumer hardware is possible because of BharatGen's base design: Hybrid MoE (`17.4B` total / `2.4B` active, `64` routed + `2` shared experts), a compact 8-head GQA KV cache (`~42 KB/token`), and `~22.5T` tokens of 22-language pretraining. `Param2-17B-A2.4B-Thinking` was released openly under Apache 2.0 as an early post-training checkpoint for downstream adaptation by the DST / MeitY IndiaAI consortium anchored at IIT Bombay (alongside IIT Madras, IIIT Hyderabad, IIT Kanpur, IIT Hyderabad, IIT Mandi, IIM Indore, IIIT Delhi, and IIT Kharagpur).

### Baseline Comparison

| Dimension | **OG `bf16` (`bharatgenai`)** | **Community Port (`militresearch` `Q4_K_M`)** | **SubParam (`SubParam-9G-dKL` + `SubParam-Max`)** |
|---|---|---|---|
| **Size & Hardware Fit** | `32.45 GiB` `bf16` GGUF (`~34.3 GB` safetensors); serves at TP1 on 1x 48 GB L40S or 80 GB H100 | `9.82 GiB` (`-69.7%`), 12-16 GB GPU or 6 GB w/ offload | **`9.00 GiB` (`-72.3%`)** & **`9.82 GiB` (`-69.7%`)**; verified on 24 GB L4 & 6 GB RTX 4050 |
| **Quantization Verification** | Ground-truth reference (upstream benchmarks + BhashaBench / ParamBench) | 4 smoke prompts, 0 benchmark scores, 0 KLD | **`29,296` logged rows** across 14 tasks (10 Indic scripts + EN) + exact 25/25 `IFEval` |
| **Power & Speed** | L40S / H100 / A100 *(spec; unmeasured)* | Unmeasured | **L4 `SubParam-9G-dKL`: `118.83 tok/s` at `47.91 W` (`72 W` TDP)** · **RTX 4050: `48.32 tok/s` at `23.0-35.6 W` (`OEM TGP varies`)** |
| **Chat Template & Lineage** | Documents `enable_thinking=False`; Apache 2.0 | Leaked `<think>` when off; unverified flags | **Embedded template fix** · single-source `bf16` SHA-256 · Apache 2.0 `LICENSE` + `NOTICE` |

---

## How SubParam Works (4-Step Pipeline)

```mermaid
flowchart LR
    A["1. Single-Source bf16<br/>BharatGen Param2 (32.45 GiB)<br/>Pinned llama.cpp b20d25c0"] --> B["2. Indic Probe (--dkl-probe)<br/>128 Indic+Romanized chunks<br/>Measures per-tensor KL drift"]
    B --> C["3. Anchor-Pinned Mix<br/>107 Q6_K anchors + FP32 routers<br/>SubParam-9G-dKL (9.00 GiB)"]
    C --> D["4. Full Verification<br/>29,296 eval rows + 25/25 IFEval<br/>Live nvidia-smi Watts & Joules"]

    style A fill:#FAF8F5,stroke:#57534E,stroke-width:1.5px,color:#1C1917
    style B fill:#FEF3C7,stroke:#B45309,stroke-width:1.5px,color:#1C1917
    style C fill:#DCFCE7,stroke:#2E7D5B,stroke-width:1.5px,color:#1C1917
    style D fill:#E0F2FE,stroke:#0284C7,stroke-width:1.5px,color:#1C1917
```

Every dot below uses the **exact same 8K Indic probe (`16` chunks)** vs. `bf16`:

![How close is each GGUF to the original bf16 model?](release/frontier_size_vs_kld.svg)

---

## Why Cutting Thinking Short Wastes Battery

You might expect a `64`-token thinking cap to save laptop battery. On a 6 GB RTX 4050 (`n=50` GSM8K math items), `b=64` hit the cap on **`50/50` (`100%`)** prompts (`49/50` at `b=128`, `39/50` at `b=192`, `26/50` at `b=256`). Accuracy fell from `62%` to `12%`, so each *correct* answer burned **`+69%` more Joules** (`481.2 J` vs. `284.4 J` unrestricted). On that same math slice, turning thinking **OFF** (`b=0`) cut tokens by `-46.7%` (`168.4` vs `315.9`) and lowered rupee cost (`₹0.02181/correct` vs `₹0.02607`), though avg power rose to `35.6 W` (`349.4 J/correct` vs `284.4 J` at `24.25 W` for `b=-1`). Keep thinking **OFF** for simple chat/MCQ, and **ON** (`b=-1`) for math:

![Why cutting thinking to 64 tokens wastes +69% more battery](release/energy_per_correct.svg)

Embedding our fixed `param2_chat_template.jinja` directly into `SubParam` also stops the stray `<think>` loops seen in earlier community builds:

| Prompt (Same 4-bit Weights, Same RTX 4050) | Community Default Flags | SubParam Embedded Template |
|---|---|---|
| **Tamil** (*Capital of Tamil Nadu?*) | `"<சந்தி>"` (`0.88s`, broken) | **`"சென்னை."`** (**`0.33s`**, `2.7x` faster) |
| **Hindi** (*Capital + 2 monuments*) | `98` tok (leaked `<\|THINK\|>`) | **`26` tok** (`-73.5%`, clean 2 sentences) |
| **Kannada** (*Capital of Karnataka?*) | `51` tok (leaked `<\|THINK\|>`) | **`13` tok** (`-74.5%`, `"ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಬೆಂಗಳೂರು."`) |
| **English** (*Why is the sky blue?*) | `256` tok, **no answer (`length`)** | **`44` tok** (`-82.8%`, clean explanation) |

*(Caveat: with thinking OFF, `17 x 24 + 19` returned `421` instead of `427`. Keep thinking ON for arithmetic.)*

---

## What Indian Scripts Actually Cost

Tokenizing **`8,837` prompts** across 15 scripts on `Param2`'s 128K vocabulary shows why English-only tests hide real deployment costs in India. Hindi sits at parity with English (`0.998x`), Dravidian scripts take `1.76x-1.97x` more tokens per word, and Romanized Kannada/Tamil reach **`2.34x-2.51x`**:

![The Indic Token Tax on Param2 (8,837 items)](release/indic_token_tax.svg)

Quantization keeps the exact same 128K tokenizer, so tokens per word stay identical to `bf16`. What changes is **what each token costs to serve**: moving off 48-80 GB datacenter GPUs onto a `24 GB L4` (`0.403 J/tok`, `₹0.105/1K tok` @ `₹45/hr`) or a `6 GB laptop` (`0.477 J/tok`, `₹0.046/1K tok` @ `₹8/hr`), while the embedded template cuts `73.5%-82.8%` of wasted non-thinking tokens:

| Script | Tokens / 1,000 Words | L4 `SubParam-9G-dKL` (`47.91 W`, `₹45/hr`) | 6 GB Laptop (`23.0 W`, `₹8/hr`) |
|---|---:|---:|---:|
| **English (`en`) / Hindi (`hi`)** | `1,492` / `1,489` | `601 J` · **`₹0.16`** | `711 J` · **`₹0.07`** |
| **Malayalam (`ml`)** | `2,936` | `1,184 J` · **`₹0.31`** | `1,399 J` · **`₹0.14`** |
| **Romanized Tamil (`ta_roman`)** | `3,747` | `1,511 J` · **`₹0.39`** | `1,786 J` · **`₹0.17`** |

- **Illustrative `₹` per Correct Answer** (`iter_00_tier_L`, `n=910`): Laptop (`₹8/hr`) **`₹0.00606`** · Cloud API eq. (`₹50/1M tok`) **`₹0.01552`** · Colab L4 (`₹45/hr`) **`₹0.03409`**.
- **MoE routing anatomy:** Indic scripts share top-16 experts **`2.183x`** more with each other (`0.6500`) than with English (`0.2977`), and Indic+romanized calibration text is **`+37.8%`** harder on `bf16` (`6.4349` vs `4.6705` PPL). Cold experts (`< 0.5%` Indic): **`195/1,280` (`15.2%`) by token traffic** (`router_report.md`) and **`202/1,280` (`15.78%`) by router-weight share** (`router_pareto.md`, `26` EN-hot).

---

<details>
<summary><strong>Scope, Honest Limitations & Reproducibility Notes (Click to Expand)</strong></summary>

- **Row-count breakdown (`29,296` total):** `9,788` A100 `bf16` (`tier_F`) + `9,788` L4 `SubParam-9G-dKL` (`tier_F`) + `9,420` L4 `tier_P` (`3,140 x 3`: `SubParam-Max`, `P1`, `P2`) + `300` RTX 4050 energy-sweep gens (`50 x 6`) = **`29,296`** (zero overlap double-counting). `pass^3` added `30` local + `60` L4 rollouts, and `iter_00_tier_L` (`n=910`) is tracked separately.
- **Why `tier_P` vs. `tier_F`:** `SubParam-9G-dKL` (`S1_9.0gib`) ran full `tier_F` (`9,788`); `SubParam-Max` (`Q4_K_M_clean`), `P1`, and `P2` ran `tier_P` (`3,140`) so Colab compute stayed reserved for **`v2 · SubPatram-1.5-7B`**. `tier_P` (`n=3,140`) is the exact 1:1 overlap (`SubParam-9G-dKL` rose `+7.7 pt` on `gsm8k_indic` going from `n=100` `tier_P` to `n=300` `tier_F`).
- **Harness boundary:** `bf16` (`tier_F`) used A100 `lm-eval` continuation logprobs (and unstripped planning prose on `IFEval`: `33.67%` `tier_F` / `27.00%` `tier_P`), so it is never compared silently against L4 `llama-server` 1-shot logprobs.
- **Known `tier_P` truncation causes:** `P1`'s `-12.0 pt` `gsm8k_indic` drop (`59.0% -> 47.0%`) came from `length=512` truncations doubling (`17 -> 32`, `36` on `P2`); `gsm8k_roman` (`17.5% -> 37.5%`) reflects small `n=40` (overlapping Wilson CIs, `pred_none=0`) plus `6/40` vs `3/40` truncations.
- **Generation truncations & stopped-cleanly accuracy (`SubParam-9G-dKL` `tier_F`):** `gsm8k_indic` hit the 512-token cap on `74/300` (`24.7%`) items (stopped-cleanly accuracy: **`77.0%`**, `174/226` vs `59.7%` overall); `triviaqa_en` truncated `68/300` (`22.7%`, **`67.2%`** clean vs `56.7%` overall); `ifeval` truncated `55/300` (`18.3%`); `gsm8k_indic_roman` truncated `8/120` (`6.7%`, `41.1%` clean).
- **Per-language spread (`15-23 pt` across 10 Indic scripts):** On `SubParam-9G-dKL` `tier_F`, **Odia (`or`)** is consistently the weakest MCQ script (`arc_challenge_indic`: `or 36.0%` vs `kn 55.0%`, `19.0 pt` spread; `triviaqa_indic_mcq`: `or 61.0%` vs `bn 78.0%`, `17.0 pt`; `indic_boolq`: `ta 70.0%` vs `hi 85.0%`, `15.0 pt`; `gsm8k_indic`: `mr 46.7%` vs `gu 70.0%`, `23.3 pt`).
- **Missing MCQ choice slots (`missing_choices`):** On `indic_boolq` (`n=1,000`), `SubParam-9G-dKL` logged `83` rows (`89` slots) with `missing_choice_count > 0` (`Q4_K_M_clean`: `38/300`, `P2`: `37/300`, `P1`: `25/300`). Single-missing rows actually scored **`85.5%`** vs **`77.4%`** on clean rows (when one option drops out of top-128, the surviving answer is high-confidence). Only `6/1,000` (`0.6%`) had both labels missing and defaulted to `'no'` (never skipped; `bf16` A100 had `0` missing choices via full continuation logprobs).
- **GGUF conversion & loader notes:** `llama-perplexity` logs a GGUF load/converter warning for an empty token at index `8016` and `special_eos_id` absent from `special_eog_ids` (handled via explicit `STOP_TOKENS`; raw gated HF `tokenizer.json` was not inspected anonymously).
- **6 GB laptop flag note:** Keep `-lm auto` on RTX 4050 (`-lm none` crashes `mmq.cu:311` on 6 GB VRAM).

</details>

<details>
<summary><strong>Repo Map & 3-Command Local Verification (Click to Expand)</strong></summary>

```text
SubParam/ (by SubToken)
├── LICENSE          # Apache License 2.0
├── CITATION.cff     # Native GitHub "Cite this repository" metadata
├── CONTRIBUTING.md  # Hardware telemetry & model request guide
├── configs/         # Fixed Param2 chat template
├── evals/           # Frozen suites (tier_L=1,040, tier_P=3,140, tier_F=9,788)
├── scripts/         # Patcher, runners, 25/25 IFEval grader, upstream audit, report generator & tests
├── colab/           # L4 notebooks & free CPU HF uploader (pinned commit, auto-unassign built in)
├── results/         # Raw JSON/JSONL/MD outputs & server logs (incl. ifeval_strict_ggufs.json)
└── release/         # HF model card, LICENSE, NOTICE, ATTRIBUTION_AUDIT.md, 4 editorial SVGs & auto-tables
```
```bash
python -m unittest discover -s scripts/tests -v   # 14/14 unit & idempotency tests
python scripts/audit_upstream_ground_truth.py     # Refresh upstream HF metadata audit
python scripts/generate_release_report.py         # Rebuilds ifeval_strict_ggufs.json, MODEL_CARD.md & all 4 SVGs
```

</details>

---

## License & Attribution
- **Apache 2.0:** Full license text in [`LICENSE`](LICENSE) and [`release/LICENSE`](release/LICENSE); provenance and derivative changes in [`release/NOTICE`](release/NOTICE); fairness check in [`release/ATTRIBUTION_AUDIT.md`](release/ATTRIBUTION_AUDIT.md) (naming complies with `bharatgen.com/licence/#names`).
- Upstream model: `bharatgenai/Param2-17B-A2.4B-Thinking` (BharatGen Technology Foundation). Initial `bailingmoe2` converter mapping credited to `militresearch/Param2-17B-A2.4B-Thinking-GGUF`.
- Independent project; not affiliated with or endorsed by BharatGen.
