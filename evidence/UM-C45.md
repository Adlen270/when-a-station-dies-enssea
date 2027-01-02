# UM-C4.5 evidence — implementation and local verification (no L4 execution)

Date: 2026-12-26. Owner: Claude. Status: **implemented-tested-awaiting-L4**.
**There are no scientific findings yet.** The local smoke numbers below come from a 16-station fixture with reduced
settings and synthetic C3 OOF. They test the code paths only; they are not results and must not be interpreted.

## Package 2 (2026-12-26): ChatGPT review corrections
- **Review:** ChatGPT verified the package 1 SHA-256, passed 13 targeted tests and approved the design subject to
  localized corrections. All are applied.
- **Changes** (details in `tasks/UM-C45.md`):
  - B accepts against own-only and every control;
  - gated-vs-ungated comparison C45-B3 (+9 features, exploratory);
  - calendar- and fold-preserving bootstrap with an informative-block count and minimum;
  - `where()`-based masked sums;
  - per-horizon and per-25-step budget checks, `partial_budget_stop`, and labelled interrupted pilot runs.
- **New regression tests:** 6 tests (11 cases), including a graph that beats three controls but loses to the fourth
  (not accepted), a missing control, an RMSE failure, calendar and fold blocks, masked NaN/Inf, partial budget stop and
  interrupted pilots.
- **Verified from a clean extraction:** test_conditional 38 passed; test_diagnostics 23 passed, 1 skipped;
  test_validation 28 passed.
- **Fixture check:** a 16-station run (about 1 min) completed all five investigations. Every B decision had all 4
  required comparisons; the gating rows carried +9 features.
- **Identity:** package `UM-C45-package-2`, SHA-256 `54d75b707eb909c8294bf92920e1cbc8b9f509c366e868350987d51e843c96bd`;
  code `UM-C45-conditional-v2`, hash `9f88be5886900412`; notebook unchanged (`a6635bb1…`). C3, C3B and C4 hashes are
  unchanged. The table below describes package 1 and is kept for provenance.

## Identity
| item | value |
|---|---|
| package | `outputs/UM-C45_upload/UM-C45_package.zip`, version `UM-C45-package-1`, SHA-256 `3289821b03bcdc56ce419fcc215ff77582182693209bd2c931449ef533d830b7` |
| notebook | `UM-C45_Conditional_Intelligence.ipynb`, SHA-256 `a6635bb1a5363b94ae1fee2a3976807ed6257a049f0404aa3f68f62a4ed209ce` |
| C4.5 code hash | `67095cd9c1000059` (`src/conditional/*.py`, version `UM-C45-conditional-v1`) |
| frozen hashes, verified after all edits | C3 `28ed78a8cd35b7d2`, C3B `61b29299a4ca0988`, C4 `36ce623c685b2b22` (all asserted by the builder) |
| Git | the workspace is not a git repository: no commit SHA; artifacts are identified by the hashes above |
| local environment | Windows 11, Python 3.12.6, torch 2.16.0+cpu, numpy 2.1.1, pandas 2.2.2, scipy 1.18.1; CPU only |

## Files created (nothing in C0–C4 was modified)
- **Code** (`src/conditional/`):
  - `__init__.py`, `config.py`, `glm.py`, `stats.py`, `cells.py`;
  - `spatial.py` (B), `targets.py` (C), `specialization.py` (A), `transitions.py` (D);
  - `pilot.py` and `sharing.py` (C pilot and E);
  - `runner.py`, `report.py`.
- **Tests:** `tests/test_conditional.py` (32 tests).
- **Experiment files:** `experiments/UM-C45/build_package.py`, `experiments/UM-C45/run_config.md`.
- **Records:** `tasks/UM-C45.md` (pre-registration) and this file.
- **Upload folder:** `outputs/UM-C45_upload/` with `UM-C45_package.zip`, the notebook, `README.md` and
  `SHA256SUMS.txt` (LF line endings; `sha256sum -c` reports OK).

## Commands
```
.venv/Scripts/python -m pytest -q tests/test_conditional.py          # C4_SUBSET_CACHE=<16-station cache> enables the real-cache tests
.venv/Scripts/python experiments/UM-C45/build_package.py
# clean ZIP: unzip into an empty folder, then per file (local RAM ~1.5 GB free):
python -m pytest -q tests/test_conditional.py | tests/test_diagnostics.py | tests/test_validation.py
python smoke.py <clean dir> <cache_sub16> <C4 fixture> <out> {B|C|A|D|E}   # MODE=default for B, then diagnostic (resume)
```

## Tests (from the clean ZIP)
- `test_conditional.py`: **32 passed**. The two real-cache tests ran.
- `test_diagnostics.py`: 23 passed, 1 skipped (the C4 end-to-end test needs `C4_E2E=1`).
- `test_validation.py`: 28 passed.

Run together in one process, 6 tests failed with `MemoryError`: the local machine has about 1.4 GB of free RAM. Each
file passes on its own.

What the C4.5 tests cover:
- **Boundaries:**
  - every fold × horizon fit window ends before E;
  - a window that would start too early is refused.
- **Future invariance (real cache, F1):**
  - all data from E onward was replaced;
  - B own features, C design matrices, fit targets, D transition rates and the fitted D multinomial parameters were
    unchanged;
  - with flows from o0 and status from o0+1 replaced, B and D origin features, reliability flags and condition codes
    were unchanged.
- **C2 equivalence:**
  - `reg_stats_t`, `reg_stats_multi` and `cls_stats_t` equal `compare.reg_stats` / `compare.cls_stats`;
  - the fast block bootstrap `stats.paired` equals `compare.paired`: CIs to rounding and identical verdicts, for regression
    and classification, including fewer units than one block.
- **Planted effects:**
  - a registered comparison detects a 20% error reduction and not noise;
  - Holm is correct;
  - the gate recovers a planted specialisation (> 0.85 weight);
  - a true-graph neighbour block reduces held-out deviance by more than 10% while a random graph does not;
  - unavailable neighbours are excluded;
  - transition rates recover a known Markov chain (≤ 0.04).
- **Target representation:**
  - reconstructions are non-negative, D + A = Q and |N| ≤ Q;
  - zero-total rows do not change the share model;
  - the Q-weighted share preserves total allocation (≤ 2%) while the unweighted share is biased (> 5%);
  - differing origins raise Critical.
- **Capacity:** matched predictors and pilot parameter matching within ±5%.
- **Runner and report:** budget skip, resume, failure recording, Critical stop and report build; frozen hashes.

## Local smoke (code paths only; not results)
- **Setup:**
  - fixture: 16 stations, F1 and F2, fit_days 7, stride 8, B = 50, horizons (1, 4) for B;
  - 3 pilot steps, 1 seed;
  - C3 constituents B01, B02, B05, B06, B09 (B03 and B04 absent, so dropped and recorded);
  - C3B fixture on F1.
- **Run:** from the clean ZIP, all five investigations finished (B 14 s, C 6 s, A 14 s, D 6 s, E 6 s). The report
  produced 20 register entries, 20 figures and a 4.1 MB review archive.
- **Preflight:** 28/34 checks. The 6 failures are F3/F4 targets that the fixture does not contain; coverage 38/66.
- **Figures:** under local memory pressure some figure calls raised `MemoryError`. They are guarded (tables kept,
  failure logged in `figures/figure_failures.json`), and every figure set rendered from the saved tables in a fresh
  process. I inspected the B, D, E and A figures and the evidence matrix.

## Defects found and fixed during verification
1. **Mislabelled CI columns.** The CI columns were raw-difference CIs but were used as relative-gain CIs. Both are now
   reported (`*_diff_ci_*`, `*_rel_ci_*`); B non-inferiority and the C figure use the relative CI.
2. **Budget and speed.** B post-processing was dominated by 2,640+ C2 bootstrap comparisons: the Python-loop block
   resampling would have cost tens of minutes at B = 1,000. It is replaced by an exact block-sum equivalent (tested).
   B smoke time fell from 41 s to 12–14 s.
3. **B GPU memory.** B held 17 design matrices on the device at once (about 12 GB at 1,200 stations). Blocks are now
   built and fitted one at a time.
4. **D transition prior.** A state never observed in training (e.g. "unknown") gave an all-zero prior row. It now backs
   off to the all-state class frequencies.
5. **A oracle summary** crashed on a per-day sum; fixed.
6. **A acceptance.** It now requires beating the equal-weight B05/B09 blend as well as the strongest constituent and
   the horizon-convex blend, which is stricter than before.
7. **A Giacomini–White.** A HAC Wald test of the instrument slopes is added, separating state dependence from a constant
   mean difference.
8. **C.** The station-macro metric is WAPE, not per-station MAE (the two coincide only for equal weights). The pilot
   finding counts only the (Q,p)/(Q,N) heads; `shared_direct` is the sharing control.
9. **Figure guard** is now local to C4.5 (the C4 guard expected a C4 context attribute).

## Budget (estimate; not measured on the L4)
- **Cap:** hard 3.5 CU, about 77 min including setup and report; 6 min reserve; a gate on measured estimates.
- **Planning estimate:** 45–75 min, about 2.0–3.4 CU (anchored on C4 L4 costs; see `experiments/UM-C45/run_config.md`).
- **Fallback:** if the preflight estimates exceed the cap, the lowest-priority investigations (E, then D, then A) are
  skipped, not truncated.
- **Balance:** unknown here. The last recorded C4 session started at 65.17 CU and used about 4.0 CU (wall-clock
  estimate); Amine must read `colab usage`.

## Untested risks
- **Not executed on CUDA or the L4.** Behaviour at 1,200 stations and real GPU memory is unverified; the measured
  preflight is the first real check.
- **Pilot step-time scaling** for C and E (2 seeds × 300 steps × 4 + 3 configurations) is extrapolated from C4.
- **Real C3B** on Drive: the A C3B comparison was tested only on the fixture.
- **B outage strata** may have little support at some horizons. Thin strata are reported as `support_ok = False`,
  not accepted.
- **Fold coverage:** the fixture covered F1–F2. The F3/F4 paths reuse the same code; F4 boundary logic is covered by
  the C4 tests and `fit_origins`.

## Next decision
1. ChatGPT reviews the implementation.
2. Amine executes on the L4.
3. ChatGPT reviews the actual register and matrix.
4. Amine decides the C5 component set.

C5 is not started.
