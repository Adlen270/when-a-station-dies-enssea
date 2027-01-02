# UM-C3B handoff: implementation (Claude → Amine, ChatGPT review)

**Status 2026-12-25:** B13 STGCN, B14 Graph WaveNet and B15 AGCRN are implemented, locally tested on CPU and packaged. They have **not run on the L4**: no GPU compatibility, runtime or result is claimed, and no expensive training was launched. Default mode is `profile`. Diagnostic training waits for Amine's approval of the profiling report.

## 1. Implementation status
| ID | Architecture | Status | Params (1,200 stations, per task) |
|---|---|---|---|
| B13 | STGCN, fixed geographic graph | implemented, CPU-tested, real-data smoke passed | 1,247,940 |
| B14 | Graph WaveNet, fixed + adaptive adjacency | implemented, CPU-tested, real-data smoke passed | 131,236 |
| B15 | AGCRN, node-adaptive parameters + adaptive graph, 1 layer | implemented, CPU-tested, real-data smoke passed | 146,212 |
| B09NR | Matched control: C3 B09 inner checkpoint without refit (inference only) | implemented; needs the C3 B09 checkpoints on Drive | 33,284 |

## 2. Files
- **New:**
  - `src/stgnn/{__init__,config,graph,models,diagnostics,runner,report}.py`
  - `tests/test_stgnn.py`
  - `tasks/UM-C3B.md`, `evidence/UM-C3B.md`
  - `experiments/UM-C3B/{build_package.py, architectures.json, run_config.md}`
  - `outputs/UM-C3B_upload/*`
- **Modified (records only):** STATE, NEXT, DECISIONS, HYPOTHESES, VALIDATION, EXPERIMENTS.csv.
- **Not modified:** any C3 code (`src/baselines`, the contract and validation code). The C3 code hash stays 28ed78a8cd35b7d2, which the builder and a test assert.

## 3. Reused infrastructure
All of the following is C3 code, used unchanged:
- **Data:** device-resident data and fold-local views; C3 inputs and targets.
- **Training:**
  - masked Poisson loss in float32;
  - effective-batch gradient accumulation;
  - memory autotune;
  - epoch-checkpointed training with resume, early stopping, gradient-norm and AMP statistics;
  - prediction.
- **Evaluation and storage:** C3 evaluation (C0 populations, strata, coverage gate), the keyed OOF store with SHA-256 manifest.
- **Checks and accounting:** boundary and contract checks, the GPU-hour ledger and the memory sampler.
- **Setup:** the Colab setup and L4 gate.

## 4. Deviations from the papers
Each deviation is recorded in every job's `config.json` and in `architectures.json`.
- **Shared by all three models:**
  - 96-step window, the 32 C3 input channels, and the C3 direct four-horizon head with static and target-calendar context;
  - masked Poisson NLL;
  - C3 optimiser settings: effective batch 16, Adam 1e-3, clip 1.0, fp16 AMP;
  - no dropout;
  - at most 5 epochs, no refit.
- **STGCN:**
  - follows the paper's blocks (64, 16, 64), Kt = 3 and Chebyshev Ks = 3, with exact λmax;
  - temporal output layer with kernel 88;
  - the C3 head replaces the final FC.
- **Graph WaveNet:**
  - 7 gated layers, dilations 1–32 with receptive field 96 (paper: 4×(1, 2), receptive field 13 for 12 inputs);
  - channels 32 / 32 / 64 / 128;
  - one fixed transition support, because the C0 graph is symmetric and the forward and backward transitions are identical, plus the adaptive support softmax(relu(E1 E2ᵀ)) with embedding 10, diffusion order 2;
  - LayerNorm instead of BatchNorm, so that the micro-batch size does not change training;
  - the last layer's unused graph and residual branch is dropped (identical outputs);
  - diffusion follows the paper's equation (the official code transposes);
  - no top-k sparsification.
- **AGCRN:** 1 layer, hidden 32 (paper: 2 layers, 64), embedding 10, Chebyshev order 2.

## 5. Computational optimisations
All are exact: no approximation, no subsampling, all 1,200 stations.
- **Precomputed fixed supports:** scaled Laplacian and transition matrix.
- **Dense or exact-sparse propagation:** dense tensor-core products by default; an exact sparse neighbour-gather is profiled for B13 and B14. Tests check sparse equals dense, and the choice is made from the profiling report.
- **Reuse within a forward pass:**
  - the adaptive adjacency is generated once per forward and shared across layers;
  - AGCRN's node-specific weights and support are generated once per forward and reused at all 96 steps;
  - S·x for all time steps in one product;
  - one batched matrix multiply over stations for the node-specific weights.
- **Mixed precision:** fp16 autocast, with float32 for the loss, the adaptive softmax and the recurrent state.
- **Memory, resume and synchronisation:**
  - memory-based micro-batch autotuning, plus OOM fallback that resumes from the last epoch checkpoint;
  - epoch checkpoints with resume;
  - one host synchronisation per optimizer step except inside the profiler.

## 6. Tests
- **Results:**
  - `test_stgnn` 20/20 passed, in the dev tree and from the clean ZIP;
  - C3 `test_baselines` 26/26, `test_contract` 17/17, `test_validation` 28/28, `test_research` 6 passed / 1 skipped;
  - real-data smoke from the clean ZIP passed, as described below.
- **What the tests cover:**
- **Model mechanics:**
  - forward and backward, output shapes, positive Poisson rates;
  - mixed-precision (autocast) forward and backward;
  - masked loss equal to a hand computation, with masked cells not affecting loss or gradient;
  - micro-batch accumulation equivalence (1 vs 4) for each model;
  - checkpoint resume equal to an uninterrupted run;
  - oversmoothing metrics detect collapse.
- **Graph:**
  - orientation (row i aggregates from j) and normalisation (stochastic rows, scaled-Laplacian spectrum in [−1, 1]);
  - sparse equal to dense, at the operator and model level;
  - adaptive-adjacency gradient flow;
  - AGCRN node-weight generation, W_n = E_n·pool, different per station;
  - cross-station information flow.
- **Data path:** future-information invariance at a fold boundary.
- **End to end on synthetic data:** profile, the three diagnostic jobs with the evaluation fold ending at the array end, the B09NR control (matched and unavailable cases), C3 ledger audit, report, and skipping of completed jobs.
- **C3 integrity:** the C3 code hash is unchanged.
- **Real-data smoke** (CPU, 16-station copy of the real cache with all 40,896 time steps, through `runner.execute`):
  - profile mode;
  - 13/13 contract checks and 64/64 boundary rows;
  - for every model, task and fold, a few optimizer steps at the inner-window end, then inference at the last origins of the F1 and F3 outer months (20351 and 26207) with masks equal to the C0 `full` population;
  - representation and learned-graph diagnostics, and the report.

  No complete CPU epochs were run.

## 7. Unresolved / not verifiable locally
- **GPU-only, verified only by the profiling mode:**
  - CUDA execution of the three models, fp16 GradScaler behaviour, VRAM and micro-batch at 1,200 stations;
  - L4 throughput and the dense-versus-sparse choice;
  - torch-profiler support for the graph-propagation share;
  - real compute-unit cost.
- **Drive state, checked by the profiling mode's read-only audit:**
  - completion of the C3 full run;
  - the 12 B09 jobs, the 15 B01–B05 F4 jobs, B07 status, B08 interrupted;
  - B09 checkpoint compatibility.
- **B09NR protocol:** if the C3 B09 best inner epoch is above 5, the control's selection differs from the C3B rule. This is reported per job; retraining B09 would need approval.
- **B13 capacity:** B13 has about 38× the parameters of B09, mostly in the output layer and the station-wise layer norms, so capacity is confounded with spatial propagation.

## 8. Expected memory and storage
- **VRAM:** an fp32 upper-bound estimate of activations saved for backward, measured on CPU at 120 stations and extrapolated to 1,200. It is unverified on GPU.

  | Model | Per origin | Micro-batch of 16 |
  |---|---|---|
  | B13 | 0.48 GB | 7.7 GB |
  | B14 | 0.82 GB | 13.2 GB |
  | B15 | 0.27 GB | 4.3 GB |

  Expect micro-batch 8–16. The autotune keeps peak reserved memory ≤ 80% of 22 GB.
- **Drive:**
  - float32 predictions: 2,976 outer-month origins × 4 horizons × 1,200 stations ≈ 57 MB raw per job (compressed on disk); 12 jobs + 4 controls ≈ 0.9 GB raw upper bound;
  - adjacency (float16, selected + last epochs) ≈ 11.5 MB per B14/B15 job;
  - representations ≤ 6 MB per job;
  - checkpoints ≤ 30 MB per job;
  - total under 1.5 GB.

  The profiling mode writes the measured free space and an upper-bound estimate (`profile_summary.json`).

## 9–11. Location, checksum, Colab instructions
- Package `outputs/UM-C3B_upload/UM-C3B_package.zip` (UM-C3B-package-1, C3B code hash 61b29299a4ca0988, C3 code hash 28ed78a8cd35b7d2).
  - Package SHA-256: `8672440716ada3367e8f23b8c81e856890f04fa24b0cfa62389b8da9aaedd4df`.
- Notebook `outputs/UM-C3B_upload/UM-C3B_STGNN.ipynb`.
  - Notebook SHA-256: `a7dc7103ba6924c7ec6aafb3627dd887d005fc69f18c4f2bc9fbb72e78149299`.
- **Before profiling:**
  1. Wait until the C3 session is finished and its runtime is disconnected.
  2. Upload the zip to `MyDrive/UM-C3B/`.
  3. Open the notebook on the L4.
  4. Enter `UNITS_PER_HOUR` and `UNITS_BEFORE`.
  5. Keep `MODE="profile"` and choose Run all, at most 30 min / 1.5 CU.
  6. Send `MyDrive/UM-C3B/UM-C3B_review.zip` and disconnect the runtime.
- **After approval:**
  1. Set `MODE="diagnostic"`, with `STGCN_PROP` and `GWN_PROP` set per the report and `UNITS_BUDGET` = 20 minus the profiling spend.
  2. Run all. It is resumable.
  3. Then run `MODE="report"`.

## 12. Git
There is no Git repository in this workspace, so there is no commit SHA and no synchronisation. Artifacts are identified by the package SHA-256 and the C3B and C3 code hashes in `PACKAGE.json`.

## 13. Confirmation
No GPU runtime was opened, no Colab compute units were used, and no full CPU neural training was run. Diagnostic training was not launched.
