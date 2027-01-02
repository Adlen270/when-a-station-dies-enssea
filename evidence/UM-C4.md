# Evidence — UM-C4 implementation (2026-12-26)

**Status:** implemented and tested on local CPU only. **No C4 result exists.** No GPU or Colab compute units were used,
and CUDA execution is not verified. Pre-registration: `tasks/UM-C4.md`. Run configuration: `experiments/UM-C4/run_config.md`.

## Versions and artifacts (no Git SHA: the workspace is not a git repository)
| item | value |
|---|---|
| C4 code hash (`src/diagnostics/*.py`) | 34245724c7c9721a (after review corrections; previously 1413f1d791ae98b1) |
| C3 code hash (unchanged, asserted at build and in tests) | 28ed78a8cd35b7d2 |
| C3B code hash (unchanged, asserted at build) | 61b29299a4ca0988 |
| `UM-C4_package.zip` SHA-256 | e5620909f4ad44705b48ed53dad25fde8dc78b41e7f5bb96ef2572d4e5c1e1fb (UM-C4-package-1, 91 files, 5.34 MB) |
| `UM-C4_Residual_Intelligence.ipynb` SHA-256 | d9690807e1abbb997e811ccf9f375d6d8649c8d5f0a58913c4c52f4e4eb6492b |
| fold OD (`experiments/UM-C2/fold_od.npz`) SHA-256 | 6df3f420742ab5fc39721f581c0989852b0ccb852f5d5d974524bbef0d68ccd1 |

Environment: Windows 11, Python 3.12.6, torch 2.16.0+cpu (`.venv`). Real data: 16-station copy of the real
UM-C0-003 cache with all 40,896 rows.

## Artifact verification done locally (read only)
- **C3 snapshot** `results/UM-C3`:
  - 85 job directories: 84 `done` (B01–B06 and B09, 12 each) and 1 `started` (B08 departures F1, with no `done.json`);
  - every C3 config has code hash 28ed78a8cd35b7d2;
  - the ledger records 6.765 GPU-hours.
- **Drive inventory** `results/UM-C3/DRIVE_ARTIFACTS.json` lists 84 OOF prediction files, 12 target files and the B09
  `ckpt/inner_best.pt` files that B09NR needs. The OOF arrays themselves are only on Drive.
- **C3B:** no local artifacts. The claim of 6 graph jobs and 2 B09NR controls (F1, flows, 3-epoch cap) is **unverified**
  until the C4 preflight audits `MyDrive/UM-C3B/`.

## Implementation (`src/diagnostics/`)
| module | content |
|---|---|
| `artifacts.py` | read-only audit of jobs and ledgers; verified loading: SHA-256 vs MANIFEST, shape, finite/valid values, reproduction of the recorded full-population MAE/Brier, C3 vs C3B target/mask identity (Critical) |
| `runner.py` | context, budget gate (7 CU, 12 min reserve, cross-session ledger), resumable progress, local memory-mapped mirror of verified predictions, preflight (target/cache alignment, outer-month containment, coverage, hooked-input identity, checkpoint reproduction, probe profiling, estimates) |
| `engine.py` | hooked C3 inputs for frozen-checkpoint interventions: occlusion, C2-E scenarios, per-station flow removal |
| `probes.py` | causal features; Poisson/multinomial GLM probes with optional station/calendar effects; direct probes on the training window; residual corrections cross-fitted by alternating weeks |
| `residuals.py` (A) | decomposition, concentration, complementarity, non-deployable oracle, previous-fold convex blend, C3B vs B09NR, maps/heatmaps/Pareto |
| `temporal.py` (B, B_occlusion) | residual ACF/PACF/spectrum; matched representation probes; corrections (anchors, multi-resolution, deseasonalised, deviation, lagged residuals); occlusion |
| `spatial.py` (C, C_replacement) | 7 training-only graphs incl. 2 random controls; spatial residual dependence and distance profile; graph-specific information vs random graphs; learned-topology analysis; frozen support replacement |
| `multitask.py` (D) | residual dependence after common factors; shared-encoder gradient pilot (cosine, per-layer, conflict, Fifty lookahead affinity); shared vs single-task check |
| `inventory.py` (E) | transitions, boundary calibration, time in state, status ← inventory/flow and flow ← inventory corrections, inventory-balance discrepancy |
| `regimes.py` (F) | causally observable regimes with training terciles; profiles, value beyond calendar, alternating-week gating |
| `probabilistic.py` (G) | Poisson PIT, dispersion, zero and tail frequencies, interval coverage, previous-fold NB probe; status reliability, ECE, AP (contract histogram AP), B09 vs persistence |
| `disruption.py` (H_obs, H_corruption) | populations with placebo, closure distance decay, reopening/stale/flow-gap conditions; C2-E corruptions with corrupted vs uncorrupted stations |
| `report.py` | register (all required fields), prioritisation, evidence-to-architecture diagram, paper map, figure index, report, review zip |

## Tests (exact commands; real-cache tests use `C4_SUBSET_CACHE=<16-station cache>`)
- **From a clean extraction of the package:**
  - `C4_E2E=1 python -m pytest tests/test_diagnostics.py`: **15 passed**. This includes the end-to-end run: fixture →
    `execute("default")` → `execute("report")`. All 11 investigations reach `done`, the report rebuild reproduces the
    register, and every frozen checkpoint reproduces its stored OOF.
  - Earlier suites: `test_stgnn` 20 passed, `test_baselines` 26 passed, `test_validation` 28 passed, `test_research`
    6 passed and 1 skipped.
- **What the tests cover:**
  - PACF on AR(1); PIT uniform under a correct Poisson model and U-shaped under overdispersion; paired gain;
    classification rule; GLM coefficient recovery.
  - Cross-fitting: changing one week's outcomes leaves that week's predictions unchanged.
  - Artifact policy: non-finite values, SHA mismatch and metric mismatch → excluded; C3/C3B target mismatch →
    Critical; interrupted and missing jobs handled.
  - Orchestration: optional failure recorded and run continued; resume; budget stop; Critical stops; report rebuild.
  - Hooked inputs equal C3 inputs at the first and last origin of every fold for all tasks; occlusion and corruption
    leave targets untouched; the device corruption equals the C2-E numpy implementation.
- **Real-subset smoke** (scratchpad script, 2 folds, reduced settings): all 11 investigations completed in about 4 min of
  CPU; 39 register entries and 22 figures, all inspected visually.
- **Corrections made during testing:**
  - the outer-month check now tests eligible target indices, because origins span the whole month;
  - the station map aggregates over horizons;
  - graph information is judged against matched random graphs;
  - the quadratic exact AP was replaced by the contract histogram AP (110 s → 4 s on 16 stations);
  - subgroup decomposition was vectorised (outputs identical);
  - figure failures no longer discard tables;
  - a decision-diagram overlap was fixed.

## Limitations
- Not executed on the L4: runtime and memory at 1,200 stations are estimates. The preflight measures them before the
  diagnostics run.
- Fixture models are randomly initialised; the smoke values have no scientific meaning.
- Linear probes give lower bounds on available information.
- Frozen-checkpoint interventions are out of distribution.
- The gradient pilot is short (150 steps, one seed, F1).
- C3B analyses are single-fold.
- Disruption analyses are associational.
- Several prior observations (H-C4-01…04) are now registered tests; none is a result yet.

## Review corrections (ChatGPT, 2026-12-26) — targeted changes only
1. **Evidence classes.**
   - Every finding has an `evidence_class`. Alternating-week cross-fitted corrections and regime gating are
     `retrospective_exploratory`: they are not chronological forecasting gains, are capped at `requires_C5_confirmation`,
     and rank below chronological evidence.
   - Every finding has `confirmatory = False`. Results saved before this change are capped when the report is rebuilt.
2. **Uncertainty.** Every bootstrap-based interval carries `uncertainty_protocol = exploratory` (no Holm, no C2 community or
   event sensitivity); the report states this.
3. **Budget gate.**
   - Each investigation starts only if its measured preflight estimate, calibrated by the observed runtime of completed
     investigations (never optimistic) and multiplied by a 1.25 margin, fits in the remaining 7 CU minus the 12 min reserve.
   - If it does not fit, it is recorded as `skipped_budget` and cheaper investigations continue.
   - `preflight.json` records whether each estimate is measured or assumed.
4. **Tests.**
   - From a clean extraction: `tests/test_diagnostics.py`, **18 passed**. The opt-in end-to-end test was skipped, as
     instructed. Four new regression tests cover the cap and labels, uncertainty labelling, capping of results saved
     earlier, and gate skipping and calibration.
   - The smoke register was rebuilt in report mode (no recomputation): 0 retrospective `supported_candidate`, 0
     confirmatory.
   - C3 and C3B code hashes are unchanged.

## First L4 preflight failure and repair (ChatGPT, 2026-12-26)

- User-reported cache verification: 22/22 reference outputs matched (42.5 s); C3 and C3B artifact roots found.
- The old package failed at `D.flows[ot + h - 1]` with CUDA `device-side assert triggered`. The development-only arrays have
  length 29184, while F4 stores all outer-month origins, including the masked tail for longer horizons. Preflight indexed the
  unmasked origin list before comparing masked values; no diagnostic investigation ran. The non-writable NumPy warning is separate.
- Package 2 validates target eligibility and bounds on CPU before gathering, and checks **every eligible stored cell** exactly.
  It also repairs residual calendar lookups and direct/correction probe feature indexing at the same boundary. No masks, eligible
  indices, splits or previous artifacts were changed. The first failure's compute usage is not verified; subsequent preflight
  failures save the budget ledger when possible.
- Local CPU code tests: `python -m pytest tests/test_diagnostics.py -q` -> **22 passed, 2 skipped (real subset and opt-in E2E)**.
  Five new parameterized boundary cases cover arrivals/departures/status, residual/calendar/direct probes, and correction probes
  using the full F4 time boundary and small synthetic station sets. They reject artificially eligible out-of-range targets.
- New package SHA-256 `5f0c758e19fd700d4e8b78e1436591889fb81b78bb8a040e835fa4f76ed903c2`; C4 code hash `36ce623c685b2b22`.
  C3 `28ed78a8cd35b7d2`, C3B `61b29299a4ca0988`, notebook checksum unchanged. CUDA execution remains unverified.
