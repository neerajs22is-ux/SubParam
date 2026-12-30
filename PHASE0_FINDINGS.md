# Phase 0 findings (2026-12-28)

Sources: Hugging Face public API and model cards fetched directly (primary), plus web search summaries (secondary, marked S). Items marked UNVERIFIED need a primary check.

## Verdict
Feasible, with two changes to the plan: Rung 1 shrinks (porting is already done by the community), and Rung 3 (thinking tokens) looks like the strongest, least-contested lever.

## Verified facts (primary)
- Model `bharatgenai/Param2-17B-A2.4B-Thinking`: Apache-2.0, custom code (`modeling_param2moe.py`), HF access is "gated=auto" (free, instant after a form; we need an HF login).
- Architecture (model card): 21 layers (1 dense + 20 MoE), hidden 2048, 64 routed experts top-6 + 2 shared, GQA 32/8 heads, vocab 128,000, context 32,768, transformers 4.52.3 pinned. A 128k-context variant is announced.
- Size: bf16 shards total ~31.9 GB (9.57 + 10.00 + 9.88 + 2.50). Card says 32-35 GB VRAM to load.
- Training data: Phase 1 had 1.5T multilingual-Indian tokens, but Phase 2 (8.08T) only 62.5B and Phase 3 only 62.5B. Implication for Rung 2: late-stage training was English/code/math heavy, so expert specialization by language is plausible but unproven.
- Official benchmarks (thinking=false, zero-shot, lm-eval-harness): Sanskriti 88.6, ARC-Challenge Indic 90.1 (macro over 10 languages), TriviaQA Indic MCQ 84.14, Indic BoolQ 87.7, HellaSwag-Hi 64.1, MMLU-Hi 64.1, TriviaQA 54.64, LogiQA 52.35, WinoGrande 67.96, TruthfulQA 46.42, IFEval 34.05. These are our baseline targets to reproduce.
- Community artifacts already exist: GGUF Q4_K_M (9.82 GiB; `militresearch`, also `arunmcops`, `brevitech`), MLX 4-bit, and 4/8-bit safetensors (`neuralnets`). Downloads are low (hundreds to ~1.4k), so the ecosystem is early.
- The `militresearch` GGUF maps the model to llama.cpp's `bailingmoe2` architecture with a patch script (`scripts/patch_llama_cpp.py`). Its validation report contains only 4 qualitative smoke prompts at temp 0. No benchmark scores, no per-language accuracy, no comparison against bf16. So accuracy of quantized Param2 is unmeasured by anyone we can see.
- Observed behavior in that report: even prompts marked non-thinking emit a `<think>` block, and English reasoning is verbose ("Initial Premise Validation", "Trap Detection Loop") for a trivial arithmetic question. Evidence that thinking-token compression has headroom. Needs our own measurement.

## Local hardware (this machine)
- RTX 4050 Laptop, 6 GB VRAM; 15.7 GB RAM.
- Q4_K_M (9.8 GB) does not fit in VRAM. Options: llama.cpp with experts offloaded to CPU RAM (attention and shared experts on GPU). Tight at 15.7 GB RAM but plausible for inference and speed measurements.
- bf16 (32 GB) cannot run locally. Router profiling, calibration and benchmark baselines need Colab with an A100 (40 or 80 GB) or similar.

## Prior art
- Language-specific expert pruning exists: Memory-efficient NLLB-200 (arXiv:2212.09811, S, reportedly pruned up to ~80% of experts in some layers) for an encoder-decoder translation model. A paper on multilingual routing in MoE (arXiv:2510.04694, S) reports language-specific routing in early and late layers and shared routing in middle layers. Other MoE pruners (MoE-Pruner arXiv:2410.12013, S). The IDs are from search summaries: UNVERIFIED until we open them.
- Not found yet: language-aware expert slimming applied to a decoder-only Indic MoE with Indic benchmark evaluation, and Indic-calibrated quantization studies for Param2. Absence of evidence from a few searches is not proof. A deeper search is still needed before any novelty wording.

## Effects on the plan
| Rung | Change |
|---|---|
| 1 Run everywhere | Porting largely done by community. Reframe: independently validate quants on official benchmarks per language (Q8/Q6/Q5/Q4/Q3), report deltas with CIs, contribute fixes or upstream support if the patch route is still needed. |
| 2 Named technique | Still open. Profile router activations per language first. Prior art (NLLB) means we cite it, not claim it. The novelty is the decoder-only Indic setting plus joint quantization. |
| 3 Token cut | Promoted. Param2 is verbose when thinking; measure thinking tokens per language and test caps. |
| 4 Edge demo | The 17B Q4 needs ~10 GB, so a phone demo needs the slimming to land first. A 16 GB laptop is a realistic first target. |
| 5 Write-up | Unchanged. |

## Risks found
- Gated model needs HF login; terms are free but they collect name, org, use-case.
- `transformers==4.52.3` pin and custom code may complicate tooling (AutoAWQ, GPTQ, hooks for router logging).
- Colab units (~400) and 32 GB bf16: budget runs carefully; profile once, cache router stats.
- Quantization toolchains may not support `param2moe` out of the box. Check per tool before committing to GPTQ/AWQ.

## Next steps (Phase 0 remainder)
1. Accept the HF gate, download the bf16 weights to Colab, run a 1-prompt smoke test with transformers 4.52.3.
2. Run the llama.cpp `bailingmoe2` path locally with the community GGUF on this machine (RAM offload), record tok/s and resident memory.
3. Build the evaluation harness (lm-eval-harness tasks for the official benchmarks) and reproduce 2-3 published scores in bf16. A gap beyond noise means a harness bug until explained.
4. Verify the arXiv prior-art IDs and extend the search (Indic quantization, thinking-length compression).
