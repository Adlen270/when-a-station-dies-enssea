# UM-C47 evidence — implementation, tests and local rehearsal (not the L4 run)

## Identity
- **Code:** `src/screening_audit/`, version `UM-C47-screening-v1`, code hash `fb0604a0d6c0ef84`. No Git repository; files are
  identified by hashes.
- **Frozen code, asserted by the builder:**
  - C3 `28ed78a8cd35b7d2`;
  - C3B `61b29299a4ca0988`;
  - C4 `36ce623c685b2b22`;
  - C4.5 `9f88be5886900412`;
  - C4.6 `ed4ca33f5b8cd7a5`.
- **Package:** `outputs/UM-C47_upload/UM-C47_package.zip`.
  - SHA-256 `180097055248b8489caea4747977b45dee23bfa7fbe8af8287f64af08ad827a2`.
  - Size 18.5 MB: 117 code files and 262 evidence-snapshot files, each hashed in `PACKAGE.json`.
- **Notebook:** `a4e95ca94d4ef612c2d09f781c1718178023c2f7bf5f0dff254fa65ebcf13bcf`.
- **README:** `2755086a643b335f592aaebcd5f08e64d0e8306dee8cce7ae1cef48edc8fdcf0`.
- **Local environment:** Python 3.12.6, torch 2.16.0+cpu, numpy 2.1.1, pandas 2.2.2, scipy 1.18.1, Windows 11, CPU.

## Tests
- Run: `.venv/Scripts/python -m pytest -q tests/test_screening_audit.py` → **17 passed**. Also passed from the
  extracted clean ZIP (26 s); `sha256sum -c` OK ×3.
- Coverage:
  - frozen hashes;
  - protected rows: a non-development fold → Critical; heterogeneity with T > 29184 → stop;
  - missing folds: recorded and the unit excluded;
  - misaligned day keys: registered verdict `incompatible`, and the runner excludes the unit;
  - primary population only;
  - zero denominator and NaN/Inf gains;
  - masked NaN scores: not evaluable;
  - planted positive and negative gains;
  - confusion counts and strict vs decisive proportions;
  - regret and optimism with known values;
  - fair common-fold comparison (S1@F3F4 vs S2 share units, folds and outcomes) and LOFO labelling;
  - ranking ties and Kendall's W;
  - vectorised cluster bootstrap against the naive version;
  - budget interruption: all steps `skipped_budget`, the report marks them incomplete, and a later run resumes;
  - full run with resume and a deterministic report;
  - C47-F on the real 16-station subset cache with real C3 station statistics.
- Not verified locally: CUDA, `setup.prepare` on Colab, the full 1,200-station C47-F, the optional C4.5 Drive tables.

## Local rehearsal on the real evidence (CPU)
- **Run:** INV→E on the full real evidence snapshot (identical to the package snapshot); C47-F on the 16-station subset
  only. Took 32 s; 13 figures; 0 figure failures.
- **Coverage:**
  - 756 comparison units; 0 incompatible fold rows; 9 missing-evidence entries.
  - 540 units have F1–F4 (C4.6-A/B units are F2–F4 only and are never used for F1 screening).
- **This is not the L4 run.** Because INV–E reuse only tables, the L4 run should reproduce these numbers exactly
  unless C4.5 Drive tables are added; C47-F will differ (1,200 stations).

| measure (F1 discovery, all units) | value |
|---|---|
| P(pooled F2–F4 positive \| F1 improves) | 453/458 = 0.989 |
| P(pooled F2–F4 registered-favourable \| F1 improves) | 312/458 = 0.681 (cluster CI 0.44–0.84, 16 clusters) |
| P(registered-favourable \| F1 meaningful, registered or ≥ 1%) | 266/313 = 0.850 (cluster CI 0.65–0.97) |
| Spearman(F1 gain, pooled F2–F4 gain) | 0.93 (540 units) |
| median attenuation ratio | 0.96 |

**Strategies, decision rule, non-baseline units** (strict: promoted-but-inconclusive = not preserved):

| strategy | promoted | preservation | false promotion | false rejection |
|---|---|---|---|---|
| S1 F1→F2–F4 | 160 | 0.712 | 0.288 | 0.224 |
| S2 F1–F2→F3–F4 | 112 | 0.982 | 0.018 | 0.360 |
| S3 F1–F3→F4 | 121 | 0.983 | 0.017 | 0.296 |
| S1@F3F4 (fair vs S2) | 160 | 0.869 | 0.131 | 0.192 |

**Ranking stability (mean pairwise Spearman):**
- baseline ranking 0.98–1.00;
- proxy probes 0.73–0.80;
- stacking 0.73–0.85;
- architectural ablations 0.49–0.51.

Kendall's W: baselines 0.99, probes 0.81, stacking 0.90, architectural ablations 0.59.

**Registered decision:**
- S1 not acceptable (preservation and false-promotion criteria fail; it also fails task, class and leave-one-family-out
  consistency).
- S2 and S3 not acceptable: the false-rejection proportion exceeds 0.25. Their preservation is about 0.98.
- Recommendation: **full four-fold evaluation for principal candidates, with no preliminary promotion; one- and
  two-fold runs only as non-decisive diagnostics.**
- Only 2 of 56 architectural-branch units (graph/residual) were promoted on F1. There is no evidence about screening
  reliability for the class closest to C5 ablations.

**Interpretation:**
- Single-fold screening almost never reverses the sign (decisive false promotions over all units: 3/301 under the ≥ 1% rule, 1/267 under the decision rule). But many
  F1-promoted small effects do not reach the registered ≥ 1% favourable criterion later.
- Two-fold screening preserves well but rejects a third of the later-favourable non-baseline units.
- Baseline rankings are very stable; they are reported separately and do not drive the decision.

## Disclosed deviation (pre-registration)
Claude first ran the analysis locally with an earlier decision rule. That rule pooled baseline rankings into the
decision population and computed precision over decisive outcomes only. On that run S1 appeared acceptable
(precision 0.996).

Claude then changed the rule after seeing that outcome (`C.AMENDMENTS`):
1. Baseline rankings were excluded from the decision population, as the brief requires them to be separated.
2. Promoted-but-inconclusive units now count as not preserved.
3. Consistency across evidence classes was added.

All three changes make the rule stricter, and the rule is now frozen. The earlier decisive-only numbers are still
reported. The reviewer should judge whether the amendments are justified.

## Cost estimate
- Expected wall-clock time is 10–20 min, about 0.5–0.9 CU at 2.73 CU/h; the cache restore dominates.
- Analysis takes under 1 min. The hard cap is 2.0 CU.

No C5 training and no official validation or test evaluation took place. Nothing was published or synchronised.
