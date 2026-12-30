# Param2 Compression Method Audit

- **Date:** 2026-12-29
- **Scope:** Compare new low-memory methods with the current Param2-17B project state. This is a research audit, not an implementation decision.

## Observed project state

- Param2 is a 21-layer `bailingmoe2` MoE with 64 routed experts, top-6 routing, 2 shared experts, 8 KV heads, and 32k context. Routed experts account for most stored weights.
- The project has already measured a BF16 reference, router traffic, matched Indic/English importance matrices, layer-wise mixed-precision GGUF recipes, KL drift, full `tier_P` results for Q4/P1/P2, and F16/Q8/Q4 KV caches.
- P4 is 6.21 GiB (80.9% smaller than BF16) but has mean KLD 0.19367 and is marked `KL_CLIFF`; it has not passed the full `tier_P` evaluation. P1 is 9.18 GiB, with a 50.94% Layer A macro against 50.76% for Q4, but its pooled Indic score is 62.40% against 65.30%, and `arc_challenge_indic` falls from 50.7% to 41.3%. P2 is 8.19 GiB and falls to 48.39% Layer A macro and 58.90% pooled Indic.
- Current KV work is already useful: the local F16-to-Q4 cache run cut peak host RAM by 498 MiB and raised decode from 40.05 to 48.32 tok/s. On L4, Q4 cache decode was 121.10 tok/s against 122.59 with F16. The 32k Q4 cache estimate is about 330 MB against 9–10 GiB of weights.
- `llama-quantize --tensor-type-file` applies a single type to each fused 3D expert tensor, so current recipes cannot assign a distinct quant to each individual expert. The router analysis is per expert; the current GGUF quantization control is per layer.

## Fit of newly researched methods

| Method | Fit for Param2 | Audit result |
|---|---|---|
| NanoQuant | Weight compression | Not a drop-in. Its current repo supports OPT, Llama, Qwen, Gemma, and Rnj-1; Param2's `bailingmoe2` fused experts are not listed. It also requires its custom CUDA kernels. The 0.55-bit 70B result incurs a large perplexity loss, so the 8GB headline is not a quality-preserving target. |
| TurboQuant | KV cache | Wrong primary bottleneck for current runs. Mainline llama.cpp's documented cache types do not include TurboQuant; available implementations are branches/forks. The existing Q4 cache is already around 330 MB at 32k. |
| KVBits | KV cache | Already listed in PLAN.md's explicit skip list. Its 72x figure applies to the cached token representation; at 32k, its paper/repo report a smaller whole-cache factor because some tokens remain exact. The released runtime is a Hugging Face/Triton/CUDA cache with codecs for selected Qwen/Llama models, not Param2/llama.cpp. |
| BitNet b1.58 | Weight representation | Not a conversion recipe for the current checkpoint. It is a ternary model/training approach for models trained to use that representation. |
| QuIP#/AQLM and other low-bit methods | Weight compression | Worth keeping as prior art, but they need architecture/runtime compatibility work. Current llama.cpp-native low-bit GGUF and measured DKL sensitivity are the lower-cost route already in the plan. |

## Recommendation

1. Keep the next work on the existing no-training path: reasoning-budget sweep, then DKL-guided sensitivity quantization and a full held-out task check. The current evidence says layer-level compression can reach 80% storage reduction, but quality still fails the project gate.
2. Do not add TurboQuant or KVBits to the active implementation plan for this 17B single-user target. Reopen cache work only if measured 32k-context or multi-session memory becomes the limiting resource.
3. If the 2–3 bpw weight sweep still cannot meet the quality bound, timebox a support spike for per-expert mixed precision on the fused MoE tensors. It is more directly relevant than importing a general dense-model quantizer, but needs conversion/runtime changes and should not become a full custom codec before a small proof works.
4. Keep NanoQuant and BitNet as research references. Do not spend implementation time on them for this existing Param2 checkpoint.
5. The planned GRPO/LoRA and self-speculative phases are separate accuracy/token/speed work. They are over-scoped if the present goal is strictly lower model memory; retain them only if the project still wants those broader outcomes after the cheap gates.

## External references checked

- [NanoQuant paper](https://proceedings.mlr.press/v306/chong26a.html) and [Samsung Research method/limitations](https://research.samsung.com/blog/NanoQuant-Efficient-Sub-1-Bit-Quantization-of-Large-Language-Models)
- [TurboQuant paper](https://arxiv.org/abs/2504.19874) and [llama.cpp server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- [KVBits paper](https://arxiv.org/abs/2612.40502) and [implementation/codecs](https://github.com/hashgrid-labs/kvbits)
- [BitNet b1.58 paper](https://arxiv.org/abs/2402.17764)
- [Param2 architecture reference](https://huggingface.co/docs/transformers/main/en/model_doc/param2moe)
