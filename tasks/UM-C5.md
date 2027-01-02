# UM-C5 — Evidence-driven architecture implementation (approved by Amine 2026-12-26)

- **Owner:** Claude implements, tests and packages. Amine runs the profile on the L4. ChatGPT independently reviews the
  profiling report before any full training.
- **Specification:** `tasks/UM-C5-architecture-proposal.md`.
- **Status:** implemented and tested; awaiting the L4 profile. No full training, no C6, no official validation or test.

## Approved configuration
- **Architectures:** A1 SeasonGRU, A2 MS-ID Mixer, A3 RASP-Net (local core).
- **Coverage:** all 1,200 stations; F1–F4; seed 0; departures, arrivals, status; horizons 15/30/60/180 min.
- **Training:** ≤ 8 epochs, patience 2, effective batch 16 origins. C3 inner 14-day holdout and full-fold refit.
- **Jobs:** 36 principal jobs (3 × 4 × 3 × 1), each predicting all four horizons.
- **Budget:** ≤ 12 GPU-hours, including profiling and any approved controlled experiments. Profiling stops within 30 min.

## Rules carried forward
- Never select an architecture on one fold; never reduce stations or folds silently.
- C3 primary losses and metrics are unchanged. Tasks are trained independently; NB calibration and selective sharing are
  separate experiments.
- Baselines B02, B05, B06 and B09 are reused from C3. The fixed B05/B09 blend is evaluated from saved OOF predictions;
  nothing is retrained.
- Correction (C4-G4): B09 improves Brier over persistence at all four horizons. Persistence has better macro-F1 at 30,
  60 and 180 min.
- RASP graph controls (self, geo, matched random by degree and by distance, network) are prepared but not launched.
  There are no dense adaptive graphs, regime models or mandatory MTL.

## Deliverables
- Code and tests: `src/architectures/`, `tests/test_architectures.py`.
- Experiment files: `experiments/UM-C5/{build_package.py, run_config.md}`, `evidence/UM-C5.md`.
- Upload folder `outputs/UM-C5_upload/`: `UM-C5_package.zip`, `UM-C5_Architectures.ipynb`, `README.md`, `SHA256SUMS.txt`.
