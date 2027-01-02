# UM-C4 upload — Residual Intelligence and Evidence-Based Architecture Discovery

| file | purpose |
|---|---|
| `UM-C4_package.zip` | code: contract, validation, C3 baselines (unchanged, hash 28ed78a8cd35b7d2), C3B STGNNs (unchanged, hash 61b29299a4ca0988), `src/diagnostics/` (C4), tests, fold OD, cache reference files. No data. |
| `UM-C4_Residual_Intelligence.ipynb` | Colab notebook (L4 only). Modes: `default` (preflight + diagnostic), `preflight`, `diagnostic`, `report` |
| `SHA256SUMS.txt` | hashes of the files above |

## Colab instructions
1. Upload `UM-C4_package.zip` to `MyDrive/UM-C4/` and open the notebook in Colab.
2. Make sure no other GPU runtime is open, then select the **L4**. Run `colab usage` and copy the balance into
   `UNITS_BEFORE`.
3. *Run all*. Default `MODE="default"`:
   - preflight: artifact audit, contract and alignment checks, coverage, checkpoint reproduction, profiling and
     estimates;
   - then the investigations, in this order: A, G, E, H_obs, B, C, F, D, B_occlusion, C_replacement, H_corruption.
4. Results are written to `MyDrive/UM-C4/` after each investigation.
   - If the runtime disconnects, *Run all* again: finished investigations are skipped.
   - An investigation starts only if its measured estimate, corrected by the runtimes already observed, fits within the
     7 CU cap minus a 12 min report reserve. Otherwise it is marked `skipped_budget` and cheaper ones may still run.
5. At the end, set `UNITS_AFTER` from `colab usage` and run the last cell. Then release the runtime.
6. Send `MyDrive/UM-C4/UM-C4_review.zip` (compact; no predictions or checkpoints) for review.

`MODE="report"` rebuilds the register, report and review archive from saved results without GPU work.

**Interpretation:** all C4 evidence is exploratory.
- Alternating-week corrections and regime gating are `retrospective_exploratory`: they are not chronological
  forecasting gains, and their status is capped.
- Bootstrap intervals are exploratory; they are not the registered C2 protocol.
- C4 selects no architecture.

## Read-only inputs
- `MyDrive/UM-C1-001/`: verified cache.
- `MyDrive/UM-C1-001/UM-C3/` (or `MyDrive/UM-C3/`): C3 jobs, OOF predictions, targets and checkpoints.
- `MyDrive/UM-C3B/`: C3B jobs, predictions and checkpoints.

Nothing in these folders is modified. A missing or unverifiable artifact is excluded and listed in
`preflight/excluded_artifacts.csv`. Any leakage or alignment violation stops the run.

## Expected runtime (estimates — not measured on the L4)
- The preflight writes measured unit costs and per-investigation estimates to `preflight/preflight.json`.
- The local CPU smoke run took about 4 minutes, but it used 16 stations, 2 folds and reduced settings, so it does not
  predict L4 time.
- Planning figure: about 60–110 min for everything at 1,200 stations, of which roughly 10–15 min is setup and the
  verified copy of the predictions from Drive. That is about 3–5 CU, inside the 7 CU cap.
- If the estimate is too high, the budget gate stops the remaining investigations in priority order.

## GitHub sync path (not performed; the project's private repository)
The local workspace is not a git repository (creating `.git` was denied earlier). To sync without creating a second
repository or overwriting earlier evidence:
```
git clone <private repository> ws && cd ws
robocopy <project> . /E /XD .venv work outputs\*_upload results data __pycache__ /XF *.npz *.npy *.pt *.zip
git add src tests experiments tasks evidence docs *.md EXPERIMENTS.csv requirements.txt
git commit -m "UM-C4: residual intelligence diagnostics (implementation, tests, records)"
git push
```
Review `git status` and the diff before pushing. Large data, predictions, checkpoints and credentials must stay out of
the repository. Synchronisation has **not** been verified.
