---
name: shift-left-correction
description: >-
  Run a 7-layer shift-left root-cause and hidden-sibling audit whenever the user
  asks for a correction, bug fix, review adjustment, refactor, or update.
---

# Shift-Left Correction Protocol

Treat every defect or correction request as a **failure class**, never an isolated patch.

## Steps

1. **Name the failure class.** State the broken assumption, invariant, or boundary.
2. **Walk left through all 7 layers** (check each; skip only with a one-line reason):
   1. **Requirements & assumptions** — ambiguous edge cases, limits, or expectations.
   2. **Domain model & types** — make illegal states unrepresentable.
   3. **Contracts & schemas** — API/data shapes, validation, backward compatibility.
   4. **Architecture & boundaries** — callers, callees, ownership, cancellation, concurrency.
   5. **Static checks & tooling** — compiler flags, linters, type checks, automated gates.
   6. **Tests (red → green)** — failing repro test first, passing after the fix.
   7. **CI, runtime & docs** — configs, pipelines, observability, `PROGRESS.md`, ADRs.
3. **Hunt hidden siblings.** Search adjacent files, callers, configs, and docs sharing the same pattern or assumption. Fix confirmed siblings in scope; flag larger unrelated risks explicitly.
4. **Fix at the leftmost enforcing layer.** Prefer type/contract/gate fixes over comments or defensive patches.
5. **Verify end-to-end.** Run the narrowest repro first, then the relevant check suite. Inspect your diff.
6. **Record.** Log root cause, siblings found, and guardrail added in `CHANGELOG.md` (and an ADR if structural).
