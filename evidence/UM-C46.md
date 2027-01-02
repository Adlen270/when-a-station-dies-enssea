# UM-C4.6 evidence — implementation and local verification (no L4 execution)

Date: 2026-12-26. Owner: Claude. Status: **implemented-tested-awaiting-L4**.
**There are no scientific findings yet.** The fixture runs below used 16 real stations, synthetic C3 OOF arrays,
reduced settings (gate 20k cells / 20 steps, 7-day probe window, B = 50) and the CPU. They exercise the code paths
only; their numbers are not results and must not be interpreted. No CUDA execution of C4.6 has been verified.

## Identity
| item | value |
|---|---|
| package | `outputs/UM-C46_upload/UM-C46_package.zip`, version `UM-C46-package-1`, SHA-256 `8707eec40b022fd4cbfd7b331f39e8bf5327b16ab5f65638b328c8ecd01f63db` (5.68 MB, 114 files) |
| notebook | `UM-C46_Architecture_Discovery.ipynb`, SHA-256 `d2daa845cc74a57b664812f976325bbc6b244e29581bac5dd91c979a1f48bd46` |
| README | SHA-256 `4425c11f1894e447e208bcb1707592aa6e63150162d677a2676454e5253eb9e5` |
| C4.6 code | `src/architecture_discovery/`, `UM-C46-discovery-v1`, code hash `ed4ca33f5b8cd7a5` |
| frozen code (asserted by the builder and tests) | C3 `28ed78a8cd35b7d2`, C3B `61b29299a4ca0988`, C4 `36ce623c685b2b22`, C4.5 `9f88be5886900412` |
| Git | not a Git repository; there is no commit SHA. Artifacts are identified by the hashes above. |
| environment | Windows 11, Python 3.12.6, torch 2.16.0+cpu, numpy 2.1.1, pandas 2.2.2 (`.venv`) |

## Commands
```
.venv/Scripts/python -m pytest -q tests/test_architecture_discovery.py            # synthetic: 22 passed, 3 skipped
C4_SUBSET_CACHE=<scratchpad>/c3/cache_sub16 .venv/Scripts/python -m pytest -q tests/test_architecture_discovery.py
.venv/Scripts/python experiments/UM-C46/build_package.py
# clean rehearsal: unzip the package into an empty folder, then from that folder:
sha256sum -c SHA256SUMS.txt                                                        # 3 OK
C4_SUBSET_CACHE=... python -m pytest -q tests/test_architecture_discovery.py       # 25 passed (89.9 s)
python smoke.py <clean> <cache_sub16> <fixture F1-F4, B02/B05/B09> <out>           # MODE=default, A, B and C
```

## Clean-package rehearsal (16-station real cache, synthetic 4-fold OOF fixture, CPU)
- **Preflight:** 52/52 contract checks (real fold boundaries; stored targets equal the cache targets for every fold,
  task and horizon); coverage 36/36 (B02/B05/B09 × F1–F4 × 3 tasks); no missing artifacts.
- **A:**
  - done in 30 s;
  - fits used earlier folds only, and F1 was never evaluated (test);
  - every method was evaluated on identical cells (test);
  - a missing F3 arrivals constituent was recorded and skipped (test);
  - profile: one fit + full evaluation = 1.8 s.
- **B:**
  - done in 9 s;
  - exactly 12 origins × 16 stations excluded per month and horizon (insufficient matured history), uniformly across
    the 8 correctors;
  - on the real months, the features agree with a brute-force recomputation from residual bins ≤ t − 1 (test);
  - the population funnel adds up (test).
- **C:** done in 13 s. The fit windows end before E in every fold (`probe_info.csv`).
- **Report:** 10 register entries, 12 figures, consolidated matrix with 11 components, `UM-C46_review.zip` (3.6 MB).

## Tests (`tests/test_architecture_discovery.py`, 25)
- **Residual maturity:**
  - features at t equal the brute-force value from bins ≤ t − 1;
  - perturbing bin t and later leaves rows ≤ t unchanged;
  - bin t enters at t + 1;
  - the first 12 rows are NaN (excluded, not imputed).
- **Spatial corrections:**
  - neighbours without history are ignored;
  - ridge regression recovers a planted residual signal.
- **Fusion:**
  - the exact convex blend recovers the dominant constituent;
  - the gate recovers a planted time-of-day specialisation starting from the convex solution;
  - the stratified sample is deterministic and balanced by fold and time-of-day block.
- **Acceptance rule:**
  - parametrised over every flow criterion (RMSE, gain, CI, folds, support, Holm);
  - for status, it requires macro-F1 and no log-loss / Brier deterioration;
  - the secondary-finding rule is tested.
- **Holm passability.** A strong planted gain passes every B and C acceptance family at B = 1000, and no family
  exceeds 0.05 × B comparisons.
- **Temporal sources:**
  - the C predictors are strictly nested;
  - the daily lag reads k − 96;
  - a lag that would read an unobserved bin raises an error.
- **Runner and report:**
  - budget states: done, failed (traceback kept), `partial_budget_stop` from the profiling projection,
    `skipped_budget`, Critical propagation, resume;
  - report: exact finding-ID mapping; a failed experiment never changes a decision; PARTIAL is labelled;
  - decision update rule;
  - frozen C3/C3B/C4/C4.5 hashes;
  - pre-registration completeness (all 10 requested components present).
- **Real cache:**
  - fold boundaries and coverage;
  - B maturity and the common population on real months;
  - A chronology and missing artifacts.

Earlier test files were not re-run: their code is unchanged (hashes asserted). Running all test files in one process
runs out of local memory (about 0.9 GB free); each file passes separately.

## Problems found and fixed during implementation (code checks, before any result)
1. **Gate convergence.** The horizon-convex blend fitted by Adam had not converged (the dominant constituent's weight
   stalled at 0.87 after 20 steps). It is now an exact simplex grid, and the gates start from it.
2. **Holm families.** As first written, the B family (60 comparisons) and the C family (32) could never or almost never
   pass, because the p-value floor is 1/B. Families are now per task × horizon (and graph or subgroup), matching each
   acceptance rule's intersection logic; a test covers this.
3. **Matrix mapping.** Prefix matching let own-residual memory count as spatial / multi-graph evidence, and a 1/12 pass
   promoted regime modelling. Rows now use exact finding IDs, and the pre-registered `SECONDARY_RULE` applies.
4. **Settings merge.** A merge collision with the C4.5 settings (`c3_dir`) was fixed.
5. **B heatmap.** The colour scale was dominated by a small subgroup. It is now a fixed ±5% scale with the values
   printed in the cells.
6. **Local MemoryErrors** during figure rendering and the status grid were environmental (about 0.9 GB free). The
   grid chunk is now bounded.

## Limitations
- No L4 / CUDA execution. Runtime estimates (20–40 min, about 0.9–1.8 CU) are extrapolated from C4.5 unit costs; the
  profiles in `progress.json` will be authoritative.
- A and B evaluate only F2–F4: 3 folds, capped at `requires_C5_confirmation`.
  - B uses only h = 1 matured residuals, the freshest available. Longer-horizon residuals mature later and are not
    used.
  - B excludes the first 3 h of each month, because residuals from a differently trained model are never mixed in.
- C is a linear Poisson probe; it does not measure the gain of a neural temporal backbone.
- Neural task sharing and the flow / status heads were not targeted in C4.6; their matrix rows carry the prior (C4,
  C4.5) evidence unchanged.
- The C4.5 B / E results are used as text in the consolidated matrix only; 40 of 132 C4.5 prediction rows were
  unavailable and are not treated as completed.
