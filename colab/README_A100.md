# Single Time-Boxed A100 Baseline Session

Goal: load `bharatgenai/Param2-17B-A2.4B-Thinking` in true `bfloat16` (~32 GB) **once** on a Colab A100 (80 GB), capture all artifacts that cannot run on an L4 (24 GB), and save everything incrementally to Google Drive. Every experiment after this runs on L4/T4 or locally.

## Pre-Flight Checklist (before spending 1 credit)
1. **Verify current Colab A100 unit rate** in Colab Runtime → Change runtime type → View resources, and set a hard wall-clock budget (record in `CREDITS.md`).
2. **Accept the free HF gate:** visit https://huggingface.co/bharatgenai/Param2-17B-A2.4B-Thinking and click "Get access" (Apache 2.0, instant).
3. **Upload files to Drive** (`MyDrive/SubToken/`):
   - `colab/a100_baseline_session.py`
   - `evals/tier_F.jsonl`

## Colab Cells (run in order)

```python
# 1. Mount Google Drive
from google.colab import drive
drive.mount("/content/drive")
```

```bash
# 2. Verify GPU and install pinned dependencies (transformers==4.52.3 per model card)
nvidia-smi
pip install -q "transformers==4.52.3" accelerate safetensors datasets huggingface_hub
```

```bash
# 3. Log into Hugging Face (paste your read token)
huggingface-cli login
```

```bash
# 4. Quick 2-minute sanity check (3 items/task) BEFORE full run
python /content/drive/MyDrive/SubToken/a100_baseline_session.py \
  --suite /content/drive/MyDrive/SubToken/tier_F.jsonl \
  --output-dir /content/drive/MyDrive/SubToken/a100_sanity \
  --limit-per-task 3 \
  --router-samples-per-group 5 \
  --calib-limit 20
```

```bash
# 5. Full single A100 baseline session (resumable; writes every sample straight to Drive)
python /content/drive/MyDrive/SubToken/a100_baseline_session.py \
  --suite /content/drive/MyDrive/SubToken/tier_F.jsonl \
  --output-dir /content/drive/MyDrive/SubToken/a100_baseline \
  --resume \
  --router-samples-per-group 60 \
  --calib-limit 300
```

## Outputs Saved to Drive
- `bf16_samples.jsonl` — per-sample exact continuation log-likelihoods & generations (thinking/answer tokens split).
- `bf16_summary.{json,md}` — official scoreboard comparison vs BharatGen HF card (`> 3 pt` gaps flagged automatically).
- `router_stats.json` & `router_report.md` — `Param2MoEGate` per-layer entropy, top-16 Jaccard overlap, cold experts, and **Rung 2 Go/No-Go signal**.
- `teacher_calib_index.jsonl` & `teacher_calib_top16.pt` — top-16 final-token bf16 logits on 300 stratified prompts for L4 proxy validation and optional recovery tuning.

## Post-Session
1. Immediately disconnect and delete the A100 runtime so idle units stop burning.
2. Copy `a100_baseline/` into `c:\SubToken\results\a100_baseline\`.
3. Update `CREDITS.md` with GPU, hours, units burned, remaining balance, and outcome.
4. For official `IFEval` strict/loose grading, feed `raw_output` from `bf16_samples.jsonl` (or run `lm-eval` IFEval directly) on L4/CPU — zero A100 needed.
