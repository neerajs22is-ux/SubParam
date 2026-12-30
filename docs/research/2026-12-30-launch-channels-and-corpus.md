# SubParam Launch Playbook & 377-Item Empirical Corpus (2026-12-30)

> **Methodology & Verification:** All metrics below were collected on **2026-12-30** from documented, read-only public APIs (`hn.algolia.com`, `dev.to/api`, `huggingface.co/api`, `api.github.com`) plus targeted web searches for Reddit, Discord, and Indian AI communities. Direct Reddit JSON returned HTTP 403 and was **not** bypassed. Raw API dataset (377 records) is stored in the session scratch directory (`launch_corpus_raw.json`).
> **Total verified real items analyzed:** **377** (`117` Hacker News stories, `122` Dev.to articles, `103` Hugging Face repos, `35` GitHub repos) — exceeding the 100-post minimum by **3.77×**.

---

## 1. Executive Data Takeaways (Observed)

1. **Uncontested Lane on Hugging Face (`Param2` GGUFs):**
   - `bharatgenai/Param2-17B-A2.4B-Thinking` base: **954 downloads, 91 likes** (`2026-02-16`)
   - Existing community Param2 GGUFs (`militresearch` **934 dl**, `arunmcops` **589 dl**, `brevitech` **404 dl**) have **0 likes combined** and zero published KLD/benchmark tables.
   - Compare with Indic GGUF demand: `mradermacher/sarvam-translate-GGUF` (**11,054 dl**), `shreenidhics13/sarvam-30b-GGUF` (**9,451 dl**), `Do0rMaMu/sarvam-105b-1711-GGUF` (**7,624 dl**).
   - **Bonus v2 signal:** `bharatgenai/Patram1.5-7B` already has **16,967 downloads and 73 likes** (17.8× Param2's downloads!).

2. **Blue Ocean on Hacker News:**
   - Across **117** HN stories pulled from `GGUF`, `quantization`, `llama.cpp`, `imatrix`, `BharatGen`, `Sarvam`, and `Indic`, **zero** front-page HN posts covered BharatGen, Param2, or Sarvam GGUFs.

3. **Title Mechanics That Win on Hacker News (`n = 117`):**
   - **Titles with concrete numbers:** mean **83.0 pts** (median **5.0**) vs. no numbers mean **43.8 pts** (median **3.0**) → **+89.5% higher mean points**.
   - **Sweet-spot title length (46–65 chars):** mean **90.6 pts** vs. 66–85 chars mean **38.7 pts** → **2.34× lift**.
   - **`Show HN` vs. regular technical post:** `Show HN` (`n=65`) has lower median (3.0 vs. 5.0) because raw tool drops stall, *but* strong winners pop higher (mean **68.3** vs. **51.6**).
   - **Keyword mean lift:** `dynamic/mixed` (`n=11`) **77.3 pts** > `GGUF` (`n=40`) **42.3 pts** > `memory/VRAM/GB` (`n=9`) **40.0 pts** > `llama.cpp` (`n=23`) **27.4 pts** > generic `quant` (`n=21`) **16.5 pts**.

4. **What Wins on Dev.to (`n = 122`):**
   - Median reactions is **1.0** — generic *"How to run GGUF locally"* posts die ignored.
   - The **top 15** are dominated by **one-variable, hardware-measured experiments** (e.g., *"One Word, Two GPUs"*, *"Six Serving Engines, One 8 GB GPU"*, *"70 Measured Sessions"*). SubParam's exact experiments (*"Two Byte-Identical 8.2 GiB GGUFs"*, *"Capping Thinking at 64 Tokens Burned +69% More Battery"*) match this winning archetype.

---

## 2. Complete Posting Channel Matrix

### Tier 1 — Primary High-Traction Launches (Must Post)

| Channel | Best Angle / Hook | Key Rules & Format |
|---|---|---|
| **Hugging Face Hub** (`SubParam-17B-A2.4B-GGUF`) | Anchor repo with **2 clean builds** (`SubParam-9G-dKL` 9.00 GiB + `SubParam-Max` 9.82 GiB), 4 editorial SVGs, fixed Jinja template baked in, raw JSON logs. | Tags: `gguf`, `bailingmoe2`, `moe`, `quantization`, `indic`, `hindi`, `tamil`, `kannada`, `apache-2.0`. |
| **`r/LocalLLaMA`** (~320K+ subs) | **Front-Loaded Sensitivity Law + byte-identical 8.2 GiB causal control** (`S2` vs `S2_est`) + 64-token thinking battery trap. | Flair: `Resource` or `Discussion`/`New Model`. Put HF link near top, exact quant types (`Q4_K_M`, `dKL` recipe), KLD table, and 1-command `llama-server` snippet. Stay active answering tok/s & VRAM questions. |
| **Hacker News** (Research link or `Show HN`) | **46–65 char concrete-number title** linking to GitHub README or visual technical writeup (not bare HF file list). | Best HN option: *`Two 8.2 GiB builds of Param2 MoE: early layers drive KL drift`* (62 chars) or *`Capping reasoning at 64 tokens burned 69% more GPU energy`* (57 chars). Avoid hype/marketing adjectives. |
| **LinkedIn** | **3 discoveries + proportional credit to BharatGen's architecture** (`release/LAUNCH_POST_DRAFT.md`). | Hook <140 chars. 1,000–1,500 chars. Attach 1 crisp chart image (`param2_layer_heatmap.svg` → PNG or `energy_per_correct.svg` → PNG). **Zero external links in post body** — put HF/GitHub in first comment. |
| **X / Twitter** | **5-tweet visual thread** (Hook + SVG heatmap + 64-token energy chart + Indic Token Tax + HF/GitHub links + tag `@bharatgen` / IndiaAI builders respectfully). | One sharp chart per tweet; include exact `llama-server` command for bookmarkability. |

### Tier 2 — High-Intent Technical & Indian Subreddits

| Subreddit | Angle Tailored to Audience | Caution / Rules |
|---|---|---|
| **`r/LocalLLM`** | `SubParam-9G-dKL` running **48.3 tok/s on a 6 GB RTX 4050 laptop** with verified `-lm auto` flags. | Practical hardware focus; keep tables tight. |
| **`r/IndiaAI`** | Sovereign Indian AI made runnable on 6–12 GB Indian developer hardware + **Indic Token Tax** chart (`2.51×` Romanized Tamil). | Emphasize Apache 2.0 + credit to BharatGen (DST/MeitY IndiaAI). |
| **`r/AI_India`** | Same sovereign AI angle + **"Odia/Dravidian 15–23 pt spread"** finding across 10 Indic scripts. | Conversational, data-first framing. |
| **`r/developersIndia`** | **Engineering deep dive:** How I profiled a 17.4B MoE on a 6 GB laptop GPU + Colab L4, ₹/correct answer breakdown (`₹0.006` laptop vs `₹0.034` L4). | Avoid promo vibe; lead with engineering lessons & rupee cost math. |
| **`r/MachineLearning`** | **ONLY if framed as `[P]`/`[D]` empirical finding:** Front-Loaded Sensitivity Law + byte-identical causal control + cross-lingual MoE router overlap (`2.183×`). | Do **NOT** post as a routine GGUF release (mods remove standard quants). Focus on the causal experiment & methodology. |
| **`r/ollama`** | Exact **`Modelfile` + `--jinja` / non-thinking template fix** (stops Tamil `"<சந்தி>"` leak, `2.7×` faster). | Users here want 1-command copy-paste run steps. |
| **`r/OpenSourceAI`** | Open, reproducible Apache 2.0 pipeline (pinned `llama.cpp`, SHA-256 lineage, 29,296 logged rows). | Highlight reproducibility & open logs. |
| **`r/indianstartups`** | Cost-per-correct-answer story for Indian AI startups (`₹0.006/correct` local vs API; why Indic Token Tax inflates API bills `2.5×`). | Lead with unit economics, not GGML jargon. |
| **`r/IndiaTech`** | Practical Indian-language AI running offline on a ₹70K–85K 6 GB gaming laptop (48 tok/s). | Consumer-accessible framing; zero acronyms without context. |
| **`r/Btechtards`** | "How I benchmarked a 17.4B IIT-consortium MoE on a 6 GB student laptop for ₹0 local compute + Colab free/cheap tier." | Relatable student-builder tone. |
| **`r/IndianAcademia`** | Open-source audit & independent evaluation of BharatGen's Param2 across 22 Indian languages + IFEval + Attribution Audit. | Rigorous, respectful academic tone. |

### Tier 3 — Every Relevant Niche & Tool-Specific Subreddit

| Subreddit | Relevance / Angle |
|---|---|
| **`r/OpenWebUI`** | Setup guide: serving `SubParam-9G-dKL` with embedded template + toggling thinking ON/OFF for chat vs math. |
| **`r/SillyTavernAI`** | Only if highlighting clean non-thinking template fix for Indic/Hinglish roleplay/chat. |
| **`r/KoboldAI`** | Compact 9.00 GiB GGUF build for 12 GB GPUs / 6 GB hybrid offload (`-ncmoe 12`). |
| **`r/oobabooga`** | GGUF + verified `llama.cpp` flags (`-ctk q4_0 -ctv q4_0 -fa on -lm auto`). |
| **`r/selfhosted`** | Local sovereign multilingual LLM on modest home/laptop hardware; no cloud API fees. |
| **`r/MLOps`** | Reproducible quantization CI pipeline (single-source bf16 SHA-256, idempotent CPU stages, KLD gates, live Watts/Joules). |
| **`r/huggingface`** | Model card engineering + upstream attribution audit + dual-domain KLD reporting. |
| **`r/LanguageTechnology`** & **`r/NLP`** | **Indic Token Tax (`2.51×` Romanized Tamil vs Hindi parity)** + cross-lingual MoE router Jaccard (`0.6500` Indic↔Indic vs `0.2977` Indic↔EN). |
| **`r/nvidia`** | Live `nvidia-smi` power/energy curve on RTX 4050 + L4 (`47.91 W` vs `72 W` TDP; why 64-tok cap burns +69% Joules). |
| **`r/GamingLaptops`** | "I ran a 17.4B MoE at 48.3 tok/s on a 6 GB RTX 4050 laptop — and measured Watts/battery per right answer." |
| **`r/LocalAIForge`**, **`r/singularity`**, **`r/ArtificialInteligence`** | Secondary cross-posts focused on the surprising visual findings (heatmap + energy trap). |
| **Regional Indian language subs** (`r/tamil`, `r/TamilNadu`, `r/kannada`, `r/karnataka`, `r/Kerala`, `r/hindi`, `r/bengali`, `r/telugu`, `r/odia`, `r/maharashtra`) | **Selective, value-first only:** Share a genuine screenshot/demo in that language (e.g., Tamil `"சென்னை."` `2.7×` fix, or honest note on Odia being weakest at `36%` ARC) — never cross-post identical promo text! |

### Tier 4 — Discords, Newsletters, Tech Blogs & Aggregators

- **Discord Servers:**
  - `llama.cpp` / `ggml` Discord (model quants & `bailingmoe2` patcher notes)
  - `Unsloth` Discord (dynamic/layer-wise KLD probing comparison)
  - `Ollama` Discord (`Modelfile` + template fix)
  - `LM Studio` Discord (verified GGUF import + flags)
  - `EleutherAI` Discord (quantization & multilingual router Jaccard discussion)
  - **Sarvam AI Discord** (20,000+ Indic AI builders — share strictly as community Indic research, no shilling)
  - **AI Forum for India** Discord
- **Newsletters & Aggregators (Submit / Pitch):**
  - **Latent Space / Smol AI News** (tip line / GitHub / X mention — loves empirical open-source benchmarks)
  - **TLDR AI** (submit form — lead with the 64-token energy trap or Front-Loaded Sensitivity Law)
  - **Analytics India Magazine (AIM)** (India sovereign AI / BharatGen ecosystem beat)
  - **Hugging Face Daily Papers** (if you publish a short 4–6 page arXiv/TechRxiv technical note later)
- **Developer Blogs & Aggregators:**
  - **Dev.to** — Publish a dedicated 8–10 min hardware-measured post using top-performing tags: `ai`, `llm`, `llamacpp`, `localllm`, `quantization`, `gguf`.
  - **Lobste.rs** (`ai`, `performance` tags) — Link to GitHub README or technical blog post (no hype).
  - **GitHub `llama.cpp` Discussions** — Post the `bailingmoe2` `patch_llama_cpp_param2.py` + `token 8016` / `special_eog_ids` converter findings + benchmark table.
  - **Medium / Substack** — Narrative version for non-GitHub enterprise/product readers.

---

## 3. Empirical Reference Corpus (Real Posts & Stats)

### A. Hacker News Top 25 Quantization / GGUF / Local LLM Posts (`n = 117` collected)

| # | Pts | Cmts | Date | Title | Link |
|---:|---:|---:|---|---|---|
| 1 | 1401 | 414 | 2023-04-12 | Show HN: GPT-4-powered web searches for developers | [HN](https://news.ycombinator.com/item?id=35543668) |
| 2 | 637 | 237 | 2024-02-28 | Show HN: I made an app to use local AI as daily driver | [HN](https://news.ycombinator.com/item?id=39532367) |
| 3 | 419 | 114 | 2024-04-17 | Show HN: Speeding up LLM inference 2x times (possibly) | [HN](https://news.ycombinator.com/item?id=40067677) |
| 4 | 375 | 89 | 2026-10-16 | Llama.cpp on a jailbroken PS5: run any GGUF model natively on the console | [HN](https://news.ycombinator.com/item?id=50122431) |
| 5 | 324 | 99 | 2026-11-28 | GGUF LLM Models with Hidden Malware on Hugging Face Reached 2400 Victims | [HN](https://news.ycombinator.com/item?id=50676752) |
| 6 | 322 | 119 | 2026-08-19 | Unsloth Dynamic 3.0 GGUFs | [HN](https://news.ycombinator.com/item?id=49365443) |
| 7 | 265 | 80 | 2026-03-18 | Show HN: Duplicate 3 layers in a 24B LLM, logical deduction .22→.76. No training | [HN](https://news.ycombinator.com/item?id=47431671) |
| 8 | 261 | 86 | 2026-11-14 | Unsloth Qwen3.8-27B Quantizations – Dynamic v3.1 Update | [HN](https://news.ycombinator.com/item?id=50491980) |
| 9 | 249 | 30 | 2024-02-29 | GGUF, the Long Way Around | [HN](https://news.ycombinator.com/item?id=39553967) |
| 10 | 237 | 68 | 2026-02-28 | Unsloth Dynamic 2.0 GGUFs | [HN](https://news.ycombinator.com/item?id=47192505) |
| 11 | 234 | 60 | 2023-12-09 | Show HN: Open source alternative to ChatGPT and ChatPDF-like AI tools | [HN](https://news.ycombinator.com/item?id=38587052) |
| 12 | 231 | 82 | 2025-07-10 | Show HN: Cactus – Ollama for Smartphones | [HN](https://news.ycombinator.com/item?id=44524544) |
| 13 | 196 | 36 | 2026-11-23 | NariQ: BF16-level Qwen3.8-27B in a 10 GB file | [HN](https://news.ycombinator.com/item?id=50611402) |
| 14 | 195 | 58 | 2026-05-14 | What's in a GGUF, besides the weights – and what's still missing? | [HN](https://news.ycombinator.com/item?id=48138332) |
| 15 | 173 | 91 | 2025-08-11 | Ollama and gguf | [HN](https://news.ycombinator.com/item?id=44867238) |
| 16 | 162 | 55 | 2024-07-18 | Show HN: How we leapfrogged traditional vector based RAG with a 'language map' | [HN](https://news.ycombinator.com/item?id=40998497) |
| 17 | 151 | 20 | 2024-06-01 | Show HN: Open-source load balancer for llama.cpp | [HN](https://news.ycombinator.com/item?id=40550059) |
| 18 | 131 | 52 | 2026-02-12 | Show HN: Moltis – AI assistant with memory, tools, and self-extending skills | [HN](https://news.ycombinator.com/item?id=46993587) |
| 19 | 124 | 66 | 2026-02-14 | Show HN: Off Grid – Run AI text, image gen, vision offline on your phone | [HN](https://news.ycombinator.com/item?id=47019133) |
| 20 | 106 | 17 | 2026-10-01 | Show HN: Janus – Go binary that runs GGUF models via Vulkan on AMD/Intel/Nvidia | [HN](https://news.ycombinator.com/item?id=49926773) |
| 21 | 106 | 37 | 2025-04-21 | Show HN: Open Codex – OpenAI Codex CLI with open-source LLMs | [HN](https://news.ycombinator.com/item?id=43754620) |
| 22 | 77 | 21 | 2025-05-01 | Show HN: Hyperparam: OSS tools for exploring datasets locally in the browser | [HN](https://news.ycombinator.com/item?id=43857856) |
| 23 | 69 | 5 | 2026-08-14 | Unsloth Qwen3.8-27B GGUF files | [HN](https://news.ycombinator.com/item?id=49299688) |
| 24 | 63 | 16 | 2026-06-05 | Launch HN: General Instinct (YC P26) – Frontier models on edge devices | [HN](https://news.ycombinator.com/item?id=48414869) |
| 25 | 58 | 9 | 2026-02-26 | Show HN: ZSE – Open-source LLM inference engine with 3.9s cold starts | [HN](https://news.ycombinator.com/item?id=47160526) |

### B. Top 15 Dev.to Articles (`n = 122` collected, median reactions = `1.0`)

| # | React | Cmts | Read | Date | Title |
|---:|---:|---:|---:|---|---|
| 1 | 105 | 2 | 6m | 2026-03-10 | [Running LLMs Locally on macOS: The Complete 2026 Comparison](https://dev.to/bspann/running-llms-locally-on-macos-the-complete-2026-comparison-48fc) |
| 2 | 43 | 8 | 8m | 2026-06-29 | [My commit message said "You've hit your session limit"](https://dev.to/shyamala_u/my-commit-message-said-youve-hit-your-session-limit-2abn) |
| 3 | 34 | 22 | 6m | 2026-10-18 | [My Agent Turned "I Haven't Decided" Into "Not Yet."](https://dev.to/kenielzep97/my-agent-turned-i-havent-decided-into-not-yet-now-the-model-isnt-allowed-to-write-its-own-23ma) |
| 4 | 31 | 7 | 12m | 2026-11-06 | [One Word, Two GPUs: Why Gemma 4 Answers Differently on a Laptop and a Tesla T4](https://dev.to/gde/one-word-two-gpus-why-gemma-4-answers-the-same-question-differently-on-a-laptop-and-a-tesla-t4-1dj2) |
| 5 | 25 | 1 | 12m | 2026-11-08 | [Six Serving Engines, One 8 GB GPU: Gemma 4 E2B on an RTX 3050](https://dev.to/gde/six-serving-engines-one-8-gb-gpu-gemma-4-e2b-on-an-rtx-3050-ad7) |
| 6 | 24 | 5 | 12m | 2026-12-12 | [The ADK Hello World on Gemma 4, From a 4 GB Laptop GPU](https://dev.to/gde/the-adk-hello-world-on-gemma-4-from-a-4-gb-laptop-gpu-5a4o) |
| 7 | 24 | 2 | 11m | 2026-11-19 | [llama.cpp on a Cloud TPU: An Unofficial ggml Backend Through XLA](https://dev.to/gde/llamacpp-on-a-cloud-tpu-an-unofficial-ggml-backend-through-xla-5j8) |
| 8 | 23 | 3 | 11m | 2026-12-14 | [A Strands Agents Hello World on Gemma 4, From a 4 GB Laptop GPU](https://dev.to/gde/a-strands-agents-hello-world-on-gemma-4-from-a-4-gb-laptop-gpu-47a0) |
| 9 | 22 | 9 | 9m | 2026-12-21 | [One llama.cpp Commit Makes Gemma 4 E2B Read Prompts 2.59x Faster on an Intel Iris Xe](https://dev.to/gde/one-llamacpp-commit-makes-gemma-4-e2b-read-prompts-259x-faster-on-an-intel-iris-xe-15g7) |
| 10 | 20 | 5 | 12m | 2026-12-21 | [The Same Strands Agent on Gemma 4, Twice as Fast on an 8 GB RTX 3050](https://dev.to/gde/the-same-strands-agent-on-gemma-4-twice-as-fast-on-an-8-gb-rtx-3050-4cjc) |
| 11 | 17 | 1 | 11m | 2026-12-14 | [A Strands Agents Hello World on Gemma 4 (AWS Builders cross-post)](https://dev.to/aws-builders/a-strands-agents-hello-world-on-gemma-4-from-a-4-gb-laptop-gpu-31d5) |
| 12 | 16 | 2 | 9m | 2026-12-21 | [One llama.cpp Commit Makes Gemma 4 E2B Read Prompts 2.59x Faster (AWS Builders)](https://dev.to/aws-builders/one-llamacpp-commit-makes-gemma-4-e2b-read-prompts-259x-faster-on-an-intel-iris-xe-l0n) |
| 13 | 16 | 5 | 4m | 2026-04-06 | [Running Gemma 4 Locally with Ollama and OpenCode](https://dev.to/grovertek/running-gemma-4-locally-with-ollama-and-opencode-2h6) |
| 14 | 14 | 7 | 6m | 2026-12-29 | [An Open-Source Rust GPU Driver in Early Alpha Runs Gemma 4 Within 5% of NVIDIA's](https://dev.to/gde/an-open-source-rust-gpu-driver-in-early-alpha-runs-gemma-4-within-5-of-nvidias-2e74) |
| 15 | 14 | 14 | 8m | 2026-12-08 | [Let Local Models Do the Heavy Lifting, Keep Claude for the Thinking: 70 Measured Sessions](https://dev.to/jeethendra_kumar_d59245b5/let-local-models-do-the-heavy-lifting-keep-claude-for-the-thinking-70-measured-sessions-578h) |

### C. Hugging Face Direct Comps — `Param2` / `BharatGen` / `Sarvam` / `Indic` (`n = 103` collected)

| Downloads | Likes | Created | Repo ID |
|---:|---:|---|---|
| 16,967 | 73 | 2026-10-13 | `bharatgenai/Patram1.5-7B` *(your v2 target!)* |
| 11,054 | 1 | 2025-07-26 | `mradermacher/sarvam-translate-GGUF` |
| 9,451 | 2 | 2026-12-02 | `shreenidhics13/sarvam-30b-GGUF` |
| 7,624 | 2 | 2026-11-22 | `Do0rMaMu/sarvam-105b-1711-GGUF` |
| 4,872 | 0 | 2026-09-04 | `mradermacher/en-indic-translate-4b-GGUF` |
| 4,170 | 1 | 2026-12-18 | `mradermacher/Dvi-Indic-24B-GGUF` |
| 3,728 | 2 | 2025-05-26 | `bartowski/sarvamai_sarvam-m-GGUF` |
| 3,109 | 0 | 2026-05-12 | `mradermacher/sarvam-30b-uncensored-GGUF` |
| 3,101 | 1 | 2024-10-29 | `bartowski/sarvam-1-GGUF` |
| 1,400 | 4 | 2024-11-24 | `mradermacher/BharatGPT-3B-Indic-GGUF` |
| 1,106 | 7 | 2024-11-24 | `QuantFactory/BharatGPT-3B-Indic-GGUF` |
| **954** | **91** | 2026-02-16 | **`bharatgenai/Param2-17B-A2.4B-Thinking`** *(base)* |
| **934** | **0** | 2026-11-29 | **`militresearch/Param2-17B-A2.4B-Thinking-GGUF`** *(0 likes!)* |
| **589** | **0** | 2026-09-29 | **`arunmcops/Param2-17B-A2.4B-Thinking-GGUF`** *(0 likes!)* |
| **404** | **0** | 2026-12-01 | **`brevitech/Param2-17B-A2.4B-Thinking-GGUF`** *(0 likes!)* |

*(Top global HF GGUF anchors for context: `unsloth/Qwen4-35B-A3B-GGUF` 48.9M dl / 5,271 likes; `unsloth/Qwen3.8-Flash-Next-GGUF` 9.7M dl / 1,933 likes; `unsloth/Inkling-2-Mini-GGUF` 9.0M dl / 2,346 likes; `bartowski/TheDrummer_Artemis-31B-v1.2-GGUF` 6.2M dl / 68 likes.)*

### D. Top 10 GitHub GGUF / MoE Quantization Repos (`n = 35` collected)

| Stars | Forks | Repo | Focus |
|---:|---:|---|---|
| 4,596 | 708 | `mw00/project-maya` | Hybrid VRAM/RAM/NVMe MoE runner (from 8 GB VRAM) |
| 4,381 | 488 | `city96/ComfyUI-GGUF` | GGUF quantization for ComfyUI |
| 2,051 | 322 | `opensetlabs/openset-llm` | Fast local CPU inference (8 GB RAM) |
| 1,752 | 183 | `Helldez/BigMoeOnEdge` | Streaming frontier MoE on laptops/phones |
| 1,732 | 212 | `intel/auto-round` | PTQ/QAT quantization |
| 1,505 | 146 | `synchopate/llama-modchip` | CPU/hybrid MoE cache inference |
| 1,313 | 158 | `sfumato-ai/seppia` | Bare-metal C++20/CUDA MoE inference |
| 829 | 90 | `prabanta-dev/janas` | Laptop MoE inference faster than `llama.cpp` |
| 716 | 90 | `JakeATX/llamAmpere` | `llama.cpp` fork for Ampere GPUs |
| 646 | 91 | `Indras-Mirror/Xolotl` | Frontier MoE on single gaming PC |

---

## 4. Recommended T-0 → T+72h Rollout Plan

1. **T-0 (Publish):** Swap `<YOUR_GH>` / `<YOUR_HF_ORG>`, run `generate_release_report.py`, push GitHub repo + Hugging Face repo (`SubParam-9G-dKL` + `SubParam-Max-9.8G.gguf` + `LICENSE` + `NOTICE` + SVGs). Verify all links load cleanly.
2. **T+1h (Flagship Technical):** Post to **`r/LocalLLaMA`** (full causal-control + KLD + 64-token energy table + SVG chart image) and **X/Twitter** (5-tweet visual thread).
3. **T+3h (Hacker News):** Submit to **HN** (46–65 char concrete-number title, Tues–Thurs morning US PT / evening IST works best). Be ready in comments for 3 hours straight.
4. **T+6h (LinkedIn — India + Global AI Builders):** Publish `release/LAUNCH_POST_DRAFT.md` with PNG of `param2_layer_heatmap.svg` (or `energy_per_correct.svg`). Links **only** in first comment.
5. **T+24h (Indian & Tool Subreddits):** Stagger posts (not all in one hour!) across `r/IndiaAI`, `r/AI_India`, `r/developersIndia`, `r/LocalLLM`, `r/ollama`, `r/OpenWebUI`, `r/nvidia` / `r/GamingLaptops` — each rewritten to that community's angle.
6. **T+48h (Long-Tail & Aggregators):** Publish **Dev.to** hardware-measured article, drop concise release notes in **Discords** (`llama.cpp`, `Unsloth`, `Ollama`, `LM Studio`, `Sarvam AI`, `AI Forum for India`), and submit to **TLDR AI** / **Latent Space (Smol AI News)** / **Analytics India Magazine**.
7. **T+72h (Optional Research Push):** If `r/LocalLLaMA` or HN gains strong traction, submit a `[P]` / `[D]` research post to **`r/MachineLearning`** strictly centered on the Front-Loaded Sensitivity Law & cross-lingual MoE router overlap (`2.183×`).
