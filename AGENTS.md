# Workspace Agent Instructions

Project state, blockers, and commands live in `PROGRESS.md`. Turn history lives in `CHANGELOG.md`. Architectural decisions live in `docs/decisions/`.

## Operating Contract

1. **End-to-end delivery.** Scope, implement, test, verify, and inspect your diff. Report honestly what passed, failed, or was skipped.
2. **Shift-left on corrections.** For any bug fix, review tweak, or refactor, follow `.agents/skills/shift-left-correction/SKILL.md`: name the failure class, walk all 7 layers, hunt hidden siblings, and fix at the leftmost gate.
3. **Project memory.** After any substantive turn (edits, tools, decisions, research), follow `.agents/skills/archive-and-freshness/SKILL.md`: refresh `PROGRESS.md`, append to `CHANGELOG.md`, and record non-trivial decisions as ADRs in `docs/decisions/`.
4. **Evidence over claims.** Run narrow checks first and show verbatim output. Label facts as observed vs inferred.
5. **Minimal, surgical changes.** Touch only files the task needs. Match existing repo conventions before inventing new ones.
6. **Context hygiene.** Use context pointers instead of pasting full files. Delegate noisy exploration and adversarial QA to subagents.

## Context Pointers

- **Live state & next steps:** `PROGRESS.md`
- **Turn-by-turn history:** `CHANGELOG.md`
- **Decisions (ADRs):** `docs/decisions/README.md`
- **Archived snapshots:** `docs/archive/README.md`
- **Master project plan:** `PLAN.md`
- **Benchmark spec (Layers A/B, Tiers L/P/F/X):** `BENCHMARKS.md`
- **Phase 0 research findings:** `PHASE0_FINDINGS.md`

## Mandatory Upstream Fairness & Attribution Audit (Run Before Outputting)

Before finalizing any model card, comparison table, or benchmark post, audit every sentence that mentions the upstream model or lab against `results/upstream_ground_truth.json` (fetched from the exact base commit SHA via `scripts/audit_upstream_ground_truth.py`):

1. **No False Limitations:** Check every claim about the base model's hardware floor, license, benchmarks, or context length against the official upstream card and serving docs (e.g., do not write "A100 cloud-only" if L40S or other GPUs are supported).
2. **Reference vs. Derivative Separation:** Never evaluate the upstream `bf16` base model on a rubric designed for derivative quants (e.g., "proof it wasn't broken"). Always label `bf16` as the ground-truth reference, and separate upstream model behavior from community-port bugs, GGUF converter artifacts, and our own eval-harness differences.
3. **Root-Cause Proof for Any "Upstream Bug":** Any claim of an upstream tokenizer, template, or weight bug MUST cite the exact file, key, and byte/index verified in the raw upstream HF commit—not only inside the converted GGUF. If it appears only after conversion or the raw file is uninspected, label it a converter/GGUF load warning.
4. **Proportional Credit:** Explicitly credit the upstream team's architectural, data, and open-weight contributions that enable our downstream efficiency (e.g., active parameter count, KV-head design, multilingual pretraining, open license).
5. **Apples-to-Apples Only:** Never compare rated TDP against measured live Watts, or different eval harnesses (`tier_F` continuation-ll vs. `tier_P` 1-shot, or unstripped thinking prose vs. `enable_thinking=False`) in a way that visually implies our quant beat `bf16`.

Maintain `release/ATTRIBUTION_AUDIT.md` listing every claim checked, its verified upstream source, and any wording softened or corrected.
