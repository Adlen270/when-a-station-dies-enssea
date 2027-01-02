# UM-C3B upload: diagnostic spatio-temporal benchmark (B13 STGCN, B14 Graph WaveNet, B15 AGCRN)

| File | Purpose |
|---|---|
| `UM-C3B_package.zip` | Code (UM-C3B-package-1): `src/stgnn` plus the unchanged C3 code (C3 code hash 28ed78a8cd35b7d2), tests, cache reference files. No data, no credentials. |
| `UM-C3B_STGNN.ipynb` | Colab notebook, NVIDIA L4 only. Default `MODE="profile"`. |
| `UM-C3B_HANDOFF.md` | Implementation handoff (status, deviations, tests, risks, instructions). |
| `SHA256SUMS.txt` | Checksums of the package and the notebook. |

## Run steps

1. **Wait until the C3 full-run session has ended and its runtime is disconnected.** Only one GPU runtime may exist at a time.
2. Upload `UM-C3B_package.zip` to `MyDrive/UM-C3B/`. The data cache in `MyDrive/UM-C1-001/` is reused as is.
3. Open `UM-C3B_STGNN.ipynb` in Colab and select the L4 runtime.
4. Fill in `UNITS_PER_HOUR` and `UNITS_BEFORE` from the Colab Resources panel, keep `MODE="profile"`, and choose Run all.
5. Profiling stops by itself (at most 30 min or 1.5 CU) and writes `MyDrive/UM-C3B/profile/PROFILING_REPORT.md` and `MyDrive/UM-C3B/UM-C3B_review.zip`.
6. Disconnect the runtime and send the review zip. Diagnostic training (`MODE="diagnostic"`) waits for Amine's approval of the schedule.
