# C3 baseline screening — interrupted-run snapshot (2026-12-25)

This is a backup of the L4 run after completion of the GRU jobs, not a completed baseline portfolio or a final test report. The ledger records 84 completed jobs: B01–B06 and B09, each covering 4 folds (F1–F4), 3 tasks (departures, arrivals, status), and seed 0. Each job scores the four registered horizons. The full run stopped during B08/departures/F1/s0. No completed B07, B08, B10, B11, B12 or B12N result is claimed.

## Where to read the evidence

- [Final saved run log](logs/run_log.txt) and [ledger](ledger.json).
- [Job results](jobs/): original per-job configurations, metrics, completion records, numerical/quantization diagnostics, evaluation statistics. The weights and evaluation arrays (`.pt`, `.npz`) are not in this public copy.
- [Updated tables](tables/) and [updated figures](figures/): regenerated from the original saved job metrics and evaluation sufficient statistics, not from a new training run.
- [Original pilot report](PILOT_REPORT.md) and [pilot-only tables and figures](pilot_snapshot/). These older report artifacts predate the full run and must not be read as GRU results.
- [Executed Colab notebook](../../notebooks/UM-C3_Baselines_executed.ipynb).
- [Prediction manifest](predictions/MANIFEST.csv): individual OOF file paths, shapes, dtypes, and job-generated SHA-256 hashes.
- [Drive artifact inventory](DRIVE_ARTIFACTS.json): large OOF prediction arrays, target arrays, resumable optimizer checkpoints, original package and review archive retained externally. Original Drive folder (private file).

The predictions are development-fold out-of-fold forecasts, not official validation or final test scores. The original report zip was written at 01:34 UTC, before the later training. The run log reached 08:09 UTC. Official validation and test remain locked. The user-reported remaining balance was 75.49 compute units; the saved compute-units record has no after-session value. The external OOF and target payloads have not been independently downloaded and rehashed during this backup. Do not infer convergence, generalization or model superiority merely from successful job completion.
