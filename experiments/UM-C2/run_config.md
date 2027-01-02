# UM-C2 run configuration

- Package `outputs/UM-C1_upload/c1_package.zip` sha256/16 `4a3a27847ebfa22e` (version UM-C1C2-package-3), uploaded as `MyDrive/UM-C1-001/c1_package.zip` (replaces the C1 package; notebook unchanged, sha256/16 `5b36a5dc369229b8`).
- Notebook `Urban_Mobility_Research.ipynb`, RUN="all": C1 experiments already done are skipped (no C1 data load); UM-C2 checks run in order B, A, E, D, P via `run_c1.run_all -> run_c2.run_all`.
- Outputs: `MyDrive/UM-C2/results/<UM-C2-x>/`, figures `MyDrive/UM-C2/results/figures/`, `status.json`, `dashboard.md`; archive `MyDrive/UM-C2/UM-C2_review.zip`. Log lines are appended to the C1 run log (`MyDrive/UM-C1/results/run_log.txt`).
- Fold OD: `experiments/UM-C2/fold_od.npz` sha256/16 `6df3f420742ab5fc` (built locally from raw trip archives with `python -m src.validation.fold_od`; 43.5 s; provenance check exact).
- Seeds: 0 (bootstrap B = 1000; corruption scenarios seed-addressed); TF32 off.
- Code hashes: `src/validation/__init__.py` e3b0c44298fc1c14; `src/validation/audit.py` ca67eac534222d63; `src/validation/c2.py` 127054e118d4db3d; `src/validation/c2_figures.py` 2eb85d61a1ab627a; `src/validation/compare.py` 0cb2408cbf1023a3; `src/validation/fold_od.py` 25bb83a90aa5f5cd; `src/validation/folds.py` 2a5972dca94293b4; `src/validation/predstore.py` dbbf48ec18c8a003; `src/validation/preprocess.py` c31fc88819b4a711; `src/validation/robustness.py` bb6b1c5a8d032f00; `src/validation/run_c2.py` b6e88f66d10cdc08; `src/validation/strata.py` b4b138a4221747fd
