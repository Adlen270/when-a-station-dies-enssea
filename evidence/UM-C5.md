# UM-C5 evidence — implementation, tests and package (no L4 run yet)

**Status:** implemented, tested and packaged. Not executed on the L4. No architecture comparison exists. No C6. Official
validation and test were never loaded: development rows [0, 29184) only, with the `protected rows absent` check.

## Identity
- **Repository:** not a git repo, so there is no commit SHA. Artifacts are identified by hashes.
- **C5 code hash:** `693fe9da63793970` (covers the C3 code it executes plus `src/architectures/*.py`).
- **Frozen hashes, re-asserted by the builder:**
  - C3 `28ed78a8cd35b7d2`
  - C4 `36ce623c685b2b22`
  - C4.5 `9f88be5886900412`
  - C4.6 `ed4ca33f5b8cd7a5`
  - C4.7 `fb0604a0d6c0ef84`
- **Package:** `outputs/UM-C5_upload/UM-C5_package.zip`, 13.05 MB. 115 code files, plus 144 C3 baseline evidence files
  (B02/B05/B06/B09 metrics, day statistics and done records).

| file | SHA-256 |
|---|---|
| UM-C5_package.zip | `48885f56104f703510726c1c183bc77b067d273a02ab244f2b0a1bca6413d2ab` |
| UM-C5_Architectures.ipynb | `1590ff8ce886cb83442909b30691cee30ad09988e72c6c8fe88028868bd481f5` |
| README.md | `aeda61757b3523f7b470b1bdbff7d75a814f3dca6b73f62b7704b88bf91046f6` |

- **Environment:** local Windows CPU; Python 3.12.6, torch 2.16.0+cpu, numpy 2.1.1, pandas 2.2.2.

## Architectures (as `tasks/UM-C5-architecture-proposal.md`; no redesign)

Parameter counts are at N = 1,200 for departures / arrivals / status. Every model is within ±10% of A1. Widths were set
by parameter count only, before any metric.

| ID | model | standard | reduced |
|---|---|---|---|
| A1 | SeasonGRU: GRU over the C3 96-bin window, fused with multi-resolution R, embedding and context; horizon heads with seasonal anchors | 62,657 / 62,657 / 62,851 | 36,241 |
| A2 | MS-ID Mixer: masked pooling at 15 min / 1 h / 3 h, token and feature mixing, identity embedding, horizon heads | 62,029 / 62,029 / 62,175 | 35,921 |
| A3 | RASP-Net (local core): μ = softplus(softplus⁻¹(P) + δ_season + q·δ_local); status = log profile frequency + corrections | 60,082 / 60,082 / 60,486 | 33,746 |

- **Causal profile P:** station × day-type × slot prefix sums, cutoff min(origin, fit end), with hierarchical fallback.
  Each training row sees only its own past. Holdout rows are frozen at the inner end and outer rows at the fold end.
- **Losses and metrics:** C3 masked Poisson NLL and cross-entropy. Metrics are unchanged.

## Tests
`tests/test_architectures.py`: **15/15 pass**, both in the repo and from the extracted clean ZIP (180 s).
- **Profile bank:** matches a brute-force reference; fallback to the prior.
- **Planted leak:** a profile cutoff after the target bin is detected.
- **Checks:** all C5 checks pass on synthetic data.
- **Inputs:** shapes and finiteness; zero vs missing; corruption mask.
- **RASP:** initialised at the profile anchor; q = 0 removes the local route, while the no-attenuation control ignores
  q.
- **Masked pooling.**
- **Node independence**, plus graph controls with matched degree and weights.
- **Parameter matching.**
- **Training:** resume equals an uninterrupted run; budget stop; micro-batch invariance.
- **Production runner (synthetic):** profile → full refused without approval → approved 12 jobs → resume skips all →
  capacity changes the key → report; fewer than 4 folds is never compared.
- **Real cache, 16 stations:** C5 checks on F1 and F4, plus the exact F4 end boundary (targets ≥ 29184 are never
  eligible).
- **Report:** gains require identical per-day evaluation cells.

## Production-path rehearsals (real 16-station subset cache, CPU; mechanical only)
- **`execute("profile")` from the clean ZIP:**
  - C3 contract checks 13/13; boundary checks 192 rows; C5 checks 20/20;
  - 18 profiling units with finite train/holdout/prediction losses;
  - cost table and report produced.
- **`execute("full")` on F4, 1 epoch:**

  | job | wall clock |
  |---|---|
  | A1 departures | 851 s |
  | A2 departures | 401 s |
  | A3 departures | 224 s |
  | A3 status | 249 s |

  - All finite and evaluated through the C3 `run_job`.
  - A resume rerun skipped 3/3.
  - The report built 4 figures, with no figure failures.
- The CPU metrics and times are not evidence about the architectures or L4 cost: 16 stations, 1 epoch, CPU.
- BLEND: the C3 OOF predictions are on Drive only, so locally it is "missing". On Colab it is evaluated from saved OOF
  with key and mask checks; nothing is retrained.

## Not verified locally (CUDA risks)
- fp16 autocast numerics for the GRU and mixer at 1,200 stations (finite checks run on the L4).
- Micro-batch autotune and VRAM: the profile banks take about 1.7 GB on the GPU at N = 1,200 (an estimate).
- CPU/GPU parity check.
- Runtime of the C3 evaluation at N = 1,200 (estimated from C3 records).
- Drive I/O throughput.
- All of these are measured or gated by profile mode before any training is approved.

## Deviations and notes
- Corrected C4-G4 interpretation: B09 improves Brier over persistence at all horizons, while persistence has better
  macro-F1 at 30–180 min. The original artifact is unchanged.
- The robustness (corruption) evaluation is implemented but off by default. Graph/RASP controls, NB and sharing are
  prepared, not launched.

**Next decision:** Amine runs MODE="profile" on the L4. ChatGPT reviews `profile/PROFILE_REPORT.md`, then approves a
capacity and budget before any full training.

## Correction 1 (2026-12-26, after `evidence/UM-C5-independent-implementation-review.md`)
The two blocking corrections are applied. Nothing else changed: architectures, losses, metrics and training are unchanged.

### 1. Strict accumulation audit in FP32
- **Check 6:** micro-batch 2 versus 8 now runs with autocast disabled on the check device, CUDA included. The pass
  criterion is a relative gradient-norm difference ≤ 1e-4, as in C3.
- **New check 6b (CUDA only):** an AMP diagnostic. It requires finite fp16-autocast loss and gradients. It records the
  relative loss and gradient differences to FP32 without thresholding them.
- Normal training keeps fp16 AMP: `accumulate(amp=True)` by default.

### 2. Complete-profile gate
- **Isolation and checkpointing:**
  - Each profiling unit is isolated. An OOM is retried once with a smaller inference batch.
  - Any other failure is recorded (status `oom` or `failed`), and the remaining units continue.
  - Every unit is checkpointed to `profile_units.csv` immediately. The summary and report are written in `finally`.
  - A rerun reuses the successful units for the same code, data, device and station count, and profiles only the
    missing ones.
- **When a capacity counts as fitting:** only if all of these hold:
  - 9/9 architecture/task units succeeded with finite measurements;
  - all 36 job estimates exist;
  - spent hours + projected schedule (upper × 1.25) + report reserve (0.25 h) ≤ cap. Spent hours come from the ledger:
    setup, checks, profiling and earlier sessions.
- **Otherwise:** the recommendation is NONE.
- **Hard stop:** `gate()` refuses every job unless the selected capacity is completely profiled for the current code.

### Tests and package
- **Tests:** 18/18 in the repo and from the clean ZIP. The three new ones are:
  - the FP32 audit with AMP retained in training;
  - failure/OOM isolation, no recommendation when incomplete, the hard stop, and a resume that profiles only the missing
    units;
  - budget accounting of spent time and the reserve.
- The long CPU rehearsal was not repeated, as instructed.
- **Package v2:** `bbd0b47ac6b1d7afbeb79ce63039c88098d47b4211ce7a58aba9fa859c33dc5a`. C5 code `f47828f491391f3e`. The
  notebook (`1590ff8c…`) and README (`aeda6175…`) are unchanged.
- **Still open before full-training approval, not before profiling:** the review's non-blocking items. These are exact
  OOF key-identity checks against C3, B09 and blend source hashes, community/event diagnostics, robustness scope, and an
  exact approved-capacity/profile-hash gate.

## Full-training package v3 (2026-12-26, after `evidence/UM-C5-independent-profile-review.md`)
**Configuration proposed by Amine:**
- A1/A2/A3 at reduced capacity, all 1,200 stations, F1–F4, 3 tasks, 4 horizons, seed 0.
- Max 4 epochs, patience 2, inner holdout then refit.
- 12 GPU-hours in total, setup and report included.

This configuration is encoded as `APPROVED_FULL_CONFIG` and enforced exactly. Training has not been launched. Official
validation and test remain protected.

### Package
- **Package v3:** `6a8915cb8845c66e8996034ea3cb79920c019187274f24b9fde3d77bb6950929`.
- **Notebook:** `daa57149a57eb15d560516434d611e62468331011bf0eb482eb5fa8fcff38391`.
- **README:** `aced29477520f0d7e77009d38cb6afdb8a00fe319b5697914cd9f16ec3f64bba`.
- **C5 code hash:** `6316f82526e35134`.

### Profile reuse (no reprofiling)
- `models.py`, `features.py` and `train.py` are byte-identical to v2.
- The architecture, profile and training constants are unchanged. This was checked against the v2 ZIP.
- Perf hash `84585afbeaf8bceb` is pinned in `PROFILE_COMPAT` for profile code `f47828f491391f3e`.
- A test confirms that the actual L4 profile (`results/UM-C5/profile/profile_units.csv`) passes the full-mode profile gate
  for reduced capacity.

### Budget, recalculated from the measured units
The production cost model was run with max_epochs 4 and the C3 B09 evaluation seconds
(`experiments/UM-C5/full_schedule_reduced_e4.csv`).

| model | upper × 1.25 (h) | typical 4 + 4 (h) |
|---|---|---|
| A1 | 4.22 | 3.38 |
| A2 | 4.37 | 3.49 |
| A3 | 2.46 | 1.97 |
| **total** | **11.05** | **8.84** |

- Earlier spending: 0.028 h in the ledger, plus 0.25 h assumed for the unledgered setup of the profile session.
- With the 0.25 h report reserve, the total is 11.58 h against 12 h. This session's setup and checks also count, so the
  margin is about 0.3 h.
- The per-job gate stops further jobs rather than exceed the cap. The upper estimate assumes every inner and refit phase
  uses all 4 epochs.
- Predicted output: 3.2 GB (float32).

### Safeguards
1. **Key identity:**
   - Before training, the C5 evaluation origins, station order and every population mask must equal the C3 targets file
     for all 12 fold × task combinations (`preflight/c3_key_identity.csv`).
   - After prediction, each job's eligible mask must equal C3 `full`, and its targets must be identical on it. Otherwise
     the job fails closed.
   - Blend sources: B05 and B09 SHA-256 must equal the C3 manifest, and job keys must equal the C3 done.json. Metadata,
     horizons and shapes must match, values must be finite and ≥ 0, and the shared targets hash is recorded.
2. **Gates before the first job:**
   - The configuration equals the approved one exactly.
   - The profile is compatible: same data, device type and station count, the approved profile hash, and an unchanged
     perf hash.
   - Drive free space ≥ 2 × predicted outputs + 2 GB.
   - The whole schedule fits: spent (all sessions, including setup) + pending upper + reserve ≤ cap.
   - No partial plan is started. Each job is then gated again.
   - Session overhead (setup, checks, report) is written to `ledger.json` continuously.
3. **Convergence:**
   - Each job records its best epoch, inner and refit epochs, stop reason, `cap_reached_still_improving` and best
     holdout loss.
   - The report adds `convergence.csv`, learning curves and an explicit 4-epoch-cap caveat. There is no extension and no
     selection on outer outcomes.
4. **Uncertainty:**
   - The registered C2 rule stays the decision.
   - `uncertainty.csv` adds per-fold paired bootstrap intervals and pooled block-length sensitivity (flows 3/7/14 days,
     status 1/3/7 days) for the relative MAE, RMSE and macro-F1 gains.
   - Comparisons need four folds and verified key identity, otherwise "keys not verified (no claim)".
5. **Limitations, written into the report before results:**
   - single seed;
   - reduced capacity and the epoch cap;
   - capacity and inputs differ from B09;
   - development folds only;
   - no community, event or station paired diagnostics;
   - robustness not run, and its limited scope;
   - baselines not retrained.

### Tests
- **Results:** 23/23 in the repo. From the clean ZIP, 22 passed and 1 was skipped (the L4 profile file is not inside
  the package).
- **New tests:**
  - an integration test against genuine C3 runner outputs (B02, B05, B09);
  - job target identity failing closed;
  - profile compatibility, budget and storage gates;
  - the spent-hours accounting;
  - acceptance of the real L4 profile;
  - uncertainty and unverified keys.
- The long CPU rehearsal was not repeated.

**Not verified locally:**
- the real C3 targets and OOF on Drive (checked at the start of the run, failing closed);
- Drive free space and throughput.
