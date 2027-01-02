# UM-C3B — Diagnostic spatio-temporal architecture benchmark: implementation evidence

Status (2026-12-25): **implemented and locally tested; not run on the L4.** No C3B result exists. No GPU compute used by C3B. No expensive training launched. Brief: `tasks/UM-C3B.md`; configuration: `experiments/UM-C3B/run_config.md`.

## Preliminary verification (from this PC)
- **Read:** STATE, NEXT, DECISIONS, VALIDATION, EXPERIMENTS, AGENTS, CLAUDE; the C3 code (`src/baselines`), `results/UM-C3/PILOT_REPORT.md` and `results/SYNC_MANIFEST_2026-12-25.json`.
- **Not verifiable from this PC:**
  - the completion state of the C3 full run;
  - the 12 completed B09 jobs;
  - the 15 F4 jobs for B01–B05 (pilot or full run);
  - the execution status of B07;
  - B08 as interrupted.

  Google Drive is not mounted here. The sync manifest states that full-run artifacts were not copied while jobs were writing, and the pilot snapshot lacks `pilot.json`, `storage_summary.json` and `epoch_ckpt/`. These checks are therefore **built into the profiling mode**: `c3_audit()`, read-only, writes `tables/c3_ledger_audit.csv` and `reports/c3_ledger_audit.json`. Each job is classified as done, failed, budget stop, interrupted (checkpoints without done.json) or started, and the report counts B09 done (expected 12), B01–B05 F4, B07 (including booster device) and B08.
- **What the local pilot report does show:**
  - the package-3 pilot ran on the L4 with all checks passed;
  - XGBoost ran on CUDA (`cuda:0`);
  - B09 timing was 185 training origins/s at micro-batch 16, peak reserved 18.9 GB;
  - the one full F4 GRU epoch took 140.3 s.
- **Preservation:** C3 results and checkpoints are preserved. C3B never writes to the C3 directory, and the C3 code hash is unchanged at 28ed78a8cd35b7d2, so no completed C3 job is re-keyed or repeated.

## Implementation
- **Files:**
  - `src/stgnn/config.py`: registry, references, deviations, protocol settings and code hash.
  - `src/stgnn/graph.py`: fixed supports, exact sparse lists, propagation, graph statistics.
  - `src/stgnn/models.py`: STGCN, Graph WaveNet, AGCRN.
  - `src/stgnn/diagnostics.py`: representation sample, oversmoothing, learned graph, subgroups.
  - `src/stgnn/runner.py`: profile, diagnostic and report modes; C3 audit; B09NR control; budget gate; resume.
  - `src/stgnn/report.py`: tables, screening flags, residual complementarity, figures, handoff, archive.
  - `tests/test_stgnn.py`, `experiments/UM-C3B/` (builder, `architectures.json`, run config), `outputs/UM-C3B_upload/`.
- **Reused unchanged from C3:** DevData and fold-local views, `neural_inputs` and `targets`, masked Poisson loss, effective-batch accumulation, memory autotune, `train_phase` (epoch checkpoints, resume, early stopping, gradient norms, AMP skip counts), `predict`, `evaluate` (C0 populations and strata), the OOF store and manifest, boundary and contract checks, the ledger and the memory sampler.
- **Parameters** (1,200 stations, per task):
  - B13 1,247,940;
  - B14 131,236;
  - B15 146,212;
  - B09 control 33,284.
- **Analytic forward MACs per origin** (graph / other):
  - B13 33.9 G / 5.4 G (dense propagation);
  - B14 84.0 G / 5.0 G;
  - B15 13.3 G / 1.4 G.

  Values are in `experiments/UM-C3B/architectures.json`. B13's parameter count is dominated by the paper's 88-step temporal output convolution and the station × channel layer norms; this capacity difference must be considered when interpreting B13.
- **Fixed graph:** C0 static distance kNN Gaussian graph. It is symmetric, with 10–17 neighbours per station and λmax = 2.0 for the normalised Laplacian, so the forward and backward transition matrices coincide.

## Deviations from the papers (also in every job's config.json)
See `src/stgnn/config.py` `DEVIATIONS`. The main ones:
- **Shared with C3:** 96-step window, C3 head and loss; C3 optimiser settings; no dropout.
- **STGCN:** follows the paper's (64, 16, 64) blocks and Chebyshev K=3, with the C3 head replacing its output FC.
- **Graph WaveNet:**
  - 7 layers with receptive field 96 and compact channels;
  - one fixed support plus the adaptive one;
  - LayerNorm instead of BatchNorm;
  - the unused last-layer graph branch is dropped (identical outputs);
  - the paper's diffusion orientation, where the official code transposes.
- **AGCRN:** 1 layer, hidden 32, embedding 10.
- **Not done:** no top-k sparsification of the adaptive graph.

## Optimisations (all exact; no approximate graph operation, no subsampling, all 1,200 stations)
- **Precomputation:** fixed supports (scaled Laplacian with exact λmax, transition matrix) computed once.
- **Propagation backends:** dense tensor-core propagation by default, with an exact sparse neighbour-gather alternative, profiled for B13 and B14. Tests check sparse equals dense.
- **Reuse within a forward pass:**
  - the adaptive adjacency is generated once per forward and shared by all Graph WaveNet layers;
  - AGCRN's node-specific weights and adjacency are generated once per forward and reused at all 96 recurrent steps;
  - AGCRN's S·x_t is computed for all steps in one product, with a single batched matrix multiply over stations for the node-specific weights.
- **Reused C3 machinery:**
  - the C3 GPU-resident data cache;
  - memory-based micro-batch autotuning (effective batch fixed at 16), with OOM fallback to a smaller micro-batch from the last checkpoint;
  - fp16 autocast with float32 loss, adaptive softmax and recurrent state;
  - epoch checkpoints and resume.

## Tests and checks (local CPU, 2026-12-25)
- **`tests/test_stgnn.py`:** 20/20 passed, in the dev tree and again from a clean extraction of the final package.
  - **Model mechanics:**
    - forward and backward with output shapes and positive rates (3 models);
    - autocast forward and backward (3 models);
    - masked loss equal to a hand computation, with masked cells changing neither loss nor gradient;
    - micro-batch 1 vs 4 equivalence (3 models);
    - checkpoint resume equal to an uninterrupted run;
    - oversmoothing metric detects collapse.
  - **Graph:**
    - orientation and normalisation;
    - sparse equal to dense, at the operator level and for the B13 and B14 models;
    - adaptive-adjacency gradients and AGCRN node-weight generation;
    - cross-station information flow.
  - **Data path:** future-information invariance at a fold boundary.
  - **End to end on synthetic data**, with the fold ending at the array end: profile writes all six artifacts, three diagnostic jobs with aligned predictions equal to the C0 `full` masks, the B09NR control (matched and unavailable cases), the C3 audit, the report, and skipping of completed jobs.
  - **C3 integrity:** C3 code hash unchanged.
- **Existing suites, unchanged code:** C3 `tests/test_baselines.py` 26/26, `test_contract` 17/17, `test_validation` 28/28, `test_research` 6 passed / 1 skipped. Each suite was run separately because a combined run exhausted the low free RAM on this PC (MemoryError); this was not a test failure.
- **Real-data smoke** (CPU; 16-station copy of the real cache with all 40,896 time steps; code from the clean ZIP; via `runner.execute("profile")`):
  - 13/13 contract checks and 64/64 boundary rows (F1 and F3 × arrivals and departures × 4 windows × 4 horizons);
  - 8/8 profiling rows ok, including the sparse alternatives;
  - finite losses, no non-finite gradient steps;
  - 12/12 boundary-inference checks: for every model, task and fold, optimizer steps at the inner-window end, then predictions at the last origins of the outer months (20351 and 26207) with masks equal to the C0 `full` population;
  - representation and learned-graph diagnostics;
  - the report and the review archive.

  No full CPU epoch was run. CPU timings are not L4 evidence.
- **Package:** `outputs/UM-C3B_upload/UM-C3B_package.zip` (UM-C3B-package-1; 73 files; C3B code hash 61b29299a4ca0988; C3 code hash 28ed78a8cd35b7d2).
  - Package SHA-256: `8672440716ada3367e8f23b8c81e856890f04fa24b0cfa62389b8da9aaedd4df`.
  - Notebook `UM-C3B_STGNN.ipynb` SHA-256: `a7dc7103ba6924c7ec6aafb3627dd887d005fc69f18c4f2bc9fbb72e78149299`.
- No Git repository exists in this workspace, so there is no commit SHA; artifacts are identified by the hashes above.

## Expected memory and storage (estimates; GPU values are measured by the profiling mode)
- **Activation memory saved for backward** (fp32 upper bound): measured on CPU with autograd hooks at 120 stations on the real graph, then extrapolated ×10, since activations are linear in N and the N² supports are small.

  | Model | Per origin | Micro-batch of 16 |
  |---|---|---|
  | B13 | 0.48 GB | 7.7 GB |
  | B14 | 0.82 GB | 13.2 GB |
  | B15 | 0.27 GB | 4.3 GB |

  Under fp16 autocast most saved tensors are half size, but temporaries and the allocator add memory. Expect micro-batch 8–16 within the 80% cap of 22 GB; the autotune measures the real peak. For reference, C3 B09 reached 18.9 GB reserved at micro-batch 16 (cuDNN GRU workspace).
- **Drive:**
  - float32 predictions: 2,976 × 4 × 1,200 × 4 B ≈ 57 MB raw per job;
  - 12 jobs + 4 controls ≈ 0.9 GB raw upper bound (compressed on disk);
  - learned adjacency (float16, 2 checkpoints) 11.5 MB per B14/B15 job;
  - representations ≤ 6 MB per job;
  - checkpoints ≤ 30 MB per job (B13 at 1.25M parameters with Adam state);
  - total < 1.5 GB.

  At the pilot, before the full C3 run wrote its predictions, Drive had 11.3 GB free; profiling measures the current figure.

## Unresolved / GPU-only
- Nothing GPU-related is verified until the profiling mode runs. Untested so far:
  - CUDA execution, fp16 autocast with GradScaler on these models;
  - VRAM and micro-batch autotuning at 1,200 stations;
  - L4 throughput and the dense-versus-sparse choice;
  - profiler support for the graph-propagation share;
  - real costs.
- The C3 ledger and B09 checkpoint compatibility are unverified until profiling reads Drive.
- **B09NR caveat:** if the C3 B09 inner best epoch is above 5, the B09NR selection differs from the C3B 5-epoch rule. This is reported per fold and task; the 5-epoch checkpoint was not stored by C3.
