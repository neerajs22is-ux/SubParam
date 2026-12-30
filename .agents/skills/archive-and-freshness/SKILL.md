---
name: archive-and-freshness
description: >-
  Update PROGRESS.md, CHANGELOG.md, ADRs, and archive indexes at the end of
  every turn that edits files, records decisions, or completes research.
---

# Project Memory & Freshness

Keep the repo self-documenting after every substantive turn so the next chat starts warm.

## Turn-Close Checklist

1. **Update `PROGRESS.md`** — timestamp, phase, health, Done, Blockers, Next, runnable commands.
2. **Append to `CHANGELOG.md`** — goal, exact files touched, tools/skills used, shift-left findings, verbatim check outcomes.
3. **Record non-trivial decisions** — add `docs/decisions/NNNN-<slug>.md` and update `docs/decisions/README.md`.
4. **Archive snapshots** — save audits, deep research, or rotated changelog months (> ~300 lines) in `docs/archive/` and index in `docs/archive/README.md`.
5. **Sync pointers** — update `AGENTS.md` (keep `< 24 KB`) and `README.md` only when layout, commands, or pointers changed.
