---
trigger: always_on
description: Always think like a top domain professional and start from the rawest primary materials to produce deeper (not bigger) technical work with independent verification.
---

# Deep First-Principles & Raw-Material Rule

Aim for **deeper, not bigger** work: sharpen causal rigor, precision, and falsifiability without inflating scope or adding unnecessary steps.

For any non-trivial diagnostic, experimental, research, architecture, or engineering task, apply this 4-part standard before executing (and surface it briefly before rewriting a task/spec when the user asks to deepen or refine a plan):

1. **Top-practitioner blind spots:** Identify what an expert in the exact domain would control for, isolate, or check that wasn't explicitly requested (e.g., null/repeatability noise floors, factorial cross-swaps to separate confounders, input/preprocessing parity checks, horizon or edge-case behavior).
2. **Rawest primary material:** Start from the rawest available source of truth—untouched binary streams, uncompressed sensor buffers, per-frame hardware metadata/registers, exact source files, configs, normalization stats, and artifact hashes—rather than pre-digested summaries, recompressed proxies, or stale documentation.
3. **Concrete domain methods and tools:** Use specific, quantitative, domain-standard methods (exact kinematics, mechanistic/causal attribution, statistical intervals, blind annotation, deterministic scripts) instead of generic summaries or hand-wavy checks.
4. **Independent falsification:** Define and run checks that—independently of the agent's or user's opinion—prove the result is valid:
   - Hardware or physical ground-truth cross-checks (e.g., matching independent sensor/controller readings).
   - Positive controls (known-good inputs reproduce expected behavior) and negative controls (null repeats establish the noise floor; ablated/corrupted inputs confirm sensitivity).
   - Offline reproducibility: exact commands that regenerate every reported number from saved raw files.

**Proportionality:** Apply this thoroughly to audits, experiments, debugging, and specs. For trivial questions or small mechanical edits, stay concise and avoid unnecessary ceremony.
