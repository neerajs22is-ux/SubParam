# Launch Post Draft (Research Findings First, BharatGen-Respectful)

*LinkedIn = 3 crisp discoveries inside Param2 + genuine credit to BharatGen's architecture. Hugging Face model card = full tables & logs.*

---

## 3 Friendly Hook Options (All Under 140 Chars)

1. **Selected (research discovery lead):**
   `Two byte-identical 8.2 GiB builds of BharatGen's Param2. Protecting early layers beat late layers on every metric.` *(114 chars)*
2. **Energy-trap lead:**
   `I capped an Indian reasoning model at 64 thinking tokens to save battery. It burned 69% more energy per right answer.` *(117 chars)*
3. **Scale + rigor lead:**
   `29,296 tests and a live GPU power meter inside BharatGen's 22-language MoE. Three findings worth sharing.` *(105 chars)*

---

### Post Copy

Two byte-identical 8.2 GiB builds of BharatGen's Param2. Protecting early layers beat late layers on every metric.

BharatGen's Param2-17B-A2.4B-Thinking (22 Indian languages, Apache 2.0) runs fast thanks to their Hybrid MoE (2.4B active) and compact 8-head GQA. I probed it across 29,296 rows and live GPU Watt meters to run it cleanly on 6 to 12 GB GPUs.

Three findings stood out:

1. Front-Loaded Sensitivity Law. On two byte-identical 8.20 GiB builds, protecting early MoE layers (blk.1..9) kept 8K drift under 0.08 (0.0756 vs 0.0804) and cut L4 power. SubParam-9G-dKL (9.00 GiB) cut 8K drift 43.8% vs stock 4-bit, hit 0.0098 median 16K KLD, held English at 94.6% top-p, and hit 77.0% Indic math when stopping cleanly (59.7% overall, 47.9 W).

2. Multilingual MoE anatomy and the 64-token trap. Indic scripts shared routers 2.18x more than with English, with 15 to 23 pt spreads across languages (Odia weakest on MCQ). Capping thinking at 64 tokens hit the cap on 50/50 prompts, dropping math from 62% to 12% and burning 69% more energy per right answer (481.2 J vs 284.4 J).

3. Practical GGUF fixes. Embedding a fixed Jinja template stopped the community non-thinking leak (Tamil went from broken to 2.7x faster) with verified 6 GB laptop flags (48.3 tok/s).

SubParam-Max (9.82 GiB) still leads Indian science questions (50.7% vs 45.8%), so both builds ship with raw JSON logs. Next up: SubPatram on Patram1.5-7B.

Links in the first comment. What are you seeing quantizing Indic MoEs?

---

### First Comment Copy

Downloads (2 clearly labeled builds), full technical tables (dual-domain KLD, long-context KV benchmarks, exact 25/25 IFEval, and Watts/Joules), and copy-paste run commands (Hugging Face, Apache 2.0): https://huggingface.co/SubToken/SubParam-17B-A2.4B-GGUF

Code, Colab notebooks, Attribution Audit, and raw JSON logs (GitHub): https://github.com/neerajs22is-ux/SubParam

Credit to BharatGen (DST / MeitY IndiaAI consortium) for releasing Param2-17B-A2.4B-Thinking under Apache 2.0. Independent project; not affiliated with or endorsed by BharatGen.
