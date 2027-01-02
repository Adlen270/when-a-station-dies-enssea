# UM-C1 evidence — deep model-independent investigation

Status: **prepared, not executed** (2026-12-24). No C1 scientific result exists yet. Compute units used by C1: 0 so far.

## Environment and provenance
- No Git repository (workspace refused `.git`); artifacts hashed instead: package `ca2a2e50b8aa98b4`, notebook `5b36a5dc369229b8`, per-file hashes in `experiments/UM-C1/run_config.md` and `PACKAGE.json`.
- Local machine: Windows 11, Python 3.12.6 `.venv`, ~1.9 GB free commit memory; local runs are CPU code tests on 30-150-station subsets (`C1_ALLOW_CPU=1`) and must not be cited as findings.

## Pilot (UM-C1-001)
- `UM-C1-001_results.zip` is not available locally; its content is unverified here. Limitation recorded. The notebook inspects it in `MyDrive/UM-C1-001/` if present and in any case runs a GPU-vs-CPU loader equivalence check on 7 training origins x 3 window specs before any analysis (stop on mismatch).

## Verification performed locally
- `tests/test_research.py` 7/7: masked autocovariance vs direct computation; cross-covariance sign; closed-form linear information vs AR(1) theory (phi^(2h)) and vs numpy solve (<1e-5); monotone nested lookbacks; censored-run handling; bootstrap/BH; fill bins; training-rows-only loading and seasonal reference.
- Full suite: 30/32 when run together; the 2 failures are local out-of-memory (`DefaultCPUAllocator`), both pass in isolation except `test_real_equivalence_cpu_device`, which needs ~0.6 GB per allocation and no longer fits current free memory (passed earlier, 25/25). Its check is repeated on the L4 by the notebook.
- End-to-end runner on 40 stations: all 7 experiments, figures (48 PNG + 48 PDF), resume (all skipped on re-run), register, dashboard and archive succeeded. Package extracted into a clean directory: Drive-cache restore, hash verification (22/22 outputs) and an experiment run succeeded.
- Not tested locally: the fresh cache build inside Colab (uses the validated UM-C0-003 builder) and full-scale (1,200-station) GPU memory/runtime.

## Engineering notes relevant to review
- torch batched CPU `linalg.solve` (oneMKL, Windows) returned wrong solutions; replaced by Cholesky (`cholesky_solve`), verified against numpy.
- In-sample linear-information knees saturate at the maximal lookback; knees are therefore measured out-of-block (Bi -> Bi+1) and set to NaN when skill <= 0.005.
- Inventory/flow analyses use a same-block calendar reference because summer volume is ~75-100% above the winter (discovery) reference; dep-arr coupling is also reported after removing the network hourly factor.
- Decision rules tightened before any full run: H-B2 (far-edge fraction and matched difference), H-B5 (nonlinear MI excess), H-D3 (abrupt vs gradual change).

## Results
To be filled from `MyDrive/UM-C1/UM-C1_review.zip` after execution: compute-unit balance before/after, elapsed time, peak GPU memory, register, figures, negatives, deviations, failures.

## Deviation 1 (2026-12-24, first Colab session) — cache verification stop
- The notebook stopped at the cache check: 19/22 outputs hash-identical, 3 differed (`retro/outage_intervals.csv`, `static/norm_stats.json`, `static/static_features.npy`); checks dict identical. Cause: platform-dependent bytes — the Windows reference CSV uses CRLF line endings (verified) while Linux writes LF, and float32 mean/std reductions depend on CPU SIMD order. No data difference was indicated.
- Fix (package `ca2a2e50b8aa98b4`): reference copies of these 3 files shipped in `ref/cache/`; compared by content (CSV frame equality; JSON and array max abs diff <= 1e-4) and, if equivalent, replaced by the reference copy so the cache is byte-identical to UM-C0-003; any larger difference stops. Tested locally on a simulated LF/float-noise cache (passes, max diff 4.8e-7) and on a corrupted cache (stops). The observed max differences on Colab are written to the session JSON (`cache.platform_normalisation`).
