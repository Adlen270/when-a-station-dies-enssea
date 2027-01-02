# UM-C3 handoff to ChatGPT — implementation review (before any L4 run)

**Request:** independently review the C3 implementation against `tasks/UM-C3.md`, the UM-C0-003 contract and the frozen UM-C2 strategy, *before* Amine spends compute on the pilot or the portfolio. No C3 result exists yet. Every number quoted in `evidence/UM-C3.md` comes from local code tests (synthetic data or a 120-station subset) and must not be used as evidence about model performance.

## What to inspect
| Item | Where |
|---|---|
| Registry, frozen settings, predeclared comparisons | `src/baselines/config.py`, `experiments/UM-C3/run_config.md` |
| Protected-row truncation, fold views, targets, neural inputs, tabular features, availability channel | `src/baselines/data.py` |
| B01–B05 and fallback hierarchy, deterministic probability clipping | `src/baselines/naive.py` |
| B06 GPU Newton/IRLS GLM | `src/baselines/glm.py` |
| B07 CUDA XGBoost via a device DataIter and QuantileDMatrix; inner early stopping, then refit | `src/baselines/trees.py` |
| B08–B12, B12N | `src/baselines/nets.py` |
| Losses, inner early stopping, refit, checkpoints, out-of-memory retry, budget stop | `src/baselines/train.py`, `runner.py` (`_neural`) |
| Metrics, populations, strata, coverage gate, bootstrap statistics | `src/baselines/evaluate.py` |
| Paired comparisons (blocks, Holm, ≥ 3/4 folds), figures, handoff, archive | `src/baselines/report.py` |
| Adversarial checks on the actual training path (fail closed) | `src/baselines/checks.py` |
| Out-of-fold storage for C4 | `src/baselines/store.py` |
| Tests | `tests/test_baselines.py` (16/16 pass locally) |
| Colab delivery | `outputs/UM-C3_upload/` (notebook, `c3_package.zip`, `SHA256SUMS.txt`, README) |

## Points where a reviewer's judgement is requested
1. **Causal seasonal anchors in B06/B07.** They replace the fitted B05 profile as features, to avoid in-sample target encoding. Is this an acceptable reading of "engineered features"?
2. **B11's one-week native window versus 24 h for the other neural baselines.** It is documented as a representation difference, not matched inputs. Should a 24 h B11 variant be added instead (it would count within the ≤ 8-trial budget)?
3. **Fixed hyperparameters and the 8-epoch / patience-2 cap.** Is this an acceptable screening budget, given the cost model will be measured in the pilot?
4. **Loss normalisation.** The masked mean per horizon uses the valid count of the whole effective batch (micro-batch invariant), then averages equally over horizons that have valid cells.
5. **Flow-availability channel.** It is implemented as the C2-proposed contract extension and equals time validity on clean data. Approval of the extension itself is still Amine's decision.
6. **Comparison pooling.** CIs pool the four outer months (123 days, consecutive), with per-fold point estimates used for the ≥ 3/4 rule. Holm is applied over 4 horizons within comparison × task × metric. The fold-consistency threshold is ceil(0.75 × number of folds).
7. **Storage and budget.** OOF predictions are stored in float16 (about 5 GB for the full portfolio), and the budget gate uses the pilot's upper-bound estimates, rescaled by measured/estimated ratios once jobs complete.

## Known limitations and untested paths
- **GPU-only code** (CUDA XGBoost with cupy, fp16 autocast, micro-batch autotune, CPU/GPU parity) has not been executed yet. The pilot is its first run and fails closed.
- **Local test failures.** Two older real-data tests (`test_gpu_loader` real equivalence, `test_fold_od_provenance` in a full-suite run) fail locally only because of RAM. The latter passes when run alone.
- **Bias.** The development folds share the selected station universe and the C1 exposure (selection bias acknowledged in UM-C2).
- **Compute.** The remaining compute-unit balance and the L4 rate are still unrecorded.

## Requested decisions (Amine)
- Approve running `MODE="pilot"` (bounded: contract checks, F4 naive jobs, short real-loss timing, one full epoch, GLM/XGBoost timing).
- After the pilot: set `BUDGET_GPU_HOURS` and, if the cap is below the measured estimate, choose the model order or subset (default order `config.ORDER`: naive → B06 → B09 → B08 → B10 → B12 → B12N → B11 → B07).
