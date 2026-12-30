# Contributing to SubParam (by SubToken)

SubToken builds open, reproducible compression, evaluation, and energy-benchmarking pipelines for sovereign Indian open-weight models. Contributions, reproductions, and independent hardware telemetry are welcome.

## Ways to Contribute
- **Verify on new hardware:** Run `SubParam-9G-dKL.gguf` on Apple Silicon, AMD ROCm, RTX 3060/4060/4090, or CPU-only setups and open an issue or PR with `llama-bench` speed and power numbers.
- **Add or audit benchmarks:** Extend `scripts/` or spot-check raw JSONL samples in `results/`.
- **Suggest the next SubToken release:** Open a [Model Request](.github/ISSUE_TEMPLATE/model_request.md) for Indian LLMs, VLMs, OCR, or speech models.

## Local Verification
Before opening a pull request, run the test suite:

```bash
python -m unittest discover -s scripts/tests -v
```

If you edit `release/MODEL_CARD_TEMPLATE.md` or chart scripts, regenerate the release pack:

```bash
python scripts/generate_release_report.py
```

## Attribution & Fairness
All benchmark comparisons must follow the Upstream Fairness & Attribution rules in `AGENTS.md` (single-source lineage, apples-to-apples harnesses, and accurate credit to upstream labs).
