# Model card — A3 RASP-Net (final, 27 December 2026)

**Model:** A3 RASP-Net, reliability-aware seasonal-profile residual network, local core (version `UM-C5-architectures-v1`, performance
hash `84585afbeaf8bceb`; jobs run by the frozen C3 runner, code hash `28ed78a8cd35b7d2`; reduced capacity). Three independent models (departures, arrivals: 33,746
parameters each; status: 33,990). Global weights shared across the 1,200 stations plus a station embedding. **No graph.**

- Flows: `score = invsoftplus(profile rate) + Δseason + q · Δlocal`; mean = softplus(score) (Poisson loss, the C3 convention).
  `q` = fraction of available flow bins among the last 16 bins of the **network-wide** feed (not station-specific); its
  conditional benefit was tested post-test on the development folds; it is not a station-level outage detector.
- Status: `logits = log profile frequencies + Δseason + Δlocal` (no q, no graph); classes empty / normal / full.
- Inputs at origin t: flow bins ≤ t−1, status instants ≤ t, causal seasonal profile (station × day-type × slot) frozen at the fit
  end, calendar and static features. Weather excluded.

**Training:** fold F4, rows [0, 26208) (1 Nov 2024 – 31 Jul 2025), seed 0, Adam lr 1e-3, effective batch 16, ≤ 4 epochs with
inner-holdout early stopping (patience 2) then refit, fp16 autocast on an NVIDIA L4. Checkpoints `MyDrive/UM-C5/jobs/A3/<task>/F4_s0/
final_model.pt`; their SHA-256 are recorded in the C7 freeze manifest (re-checked by `notebooks/UM-CLOSEOUT_drive_export_cell.py`).

**Selection:** pre-registered rule on official validation [29184, 35040) (flows: min mean-horizon (MAE/MAE_B05 + RMSE/RMSE_B05)/2;
status: max mean macro-F1; relative tie < 0.25% → lower training time). A3 had the best selection score and satisfied the tie
rule; research and operational arms both selected A3 (seal `c535dad3…8f43`, per the reviewed C7 record). No secondary refit.

## Performance

Development (C5, four expanding folds F1–F4, pooled): A3 vs GRU (B09) MAE gains 2.09–4.07% (departures 2.09–2.72%, arrivals
2.90–4.07%), all accepted under the registered rule; A1, A2 and A3 were closely comparable. Status: A3 worse than GRU at 15 min,
inconclusive vs persistence at three horizons and worse at 60 min.

Final test [35040, 40896) (Nov–Dec 2025, opened once):

| Horizon | Departures MAE A3 / B09 | Arrivals MAE A3 / B09 | Status macro-F1 A3 / B09 / B02 persistence |
|---|---|---|---|
| 15 min | .4849 / .4867 | .4809 / .4892 | .8457 / .8578 / .8492 |
| 30 min | .4935 / .4975 | .4876 / .4967 | .7845 / .7883 / .7894 |
| 60 min | .5006 / .5065 | .4944 / .5001 | .7160 / .7112 / .7210 |
| 180 min | .5183 / .5245 | .5090 / .5143 | .5847 / .5531 / .5871 |

Flow gains vs GRU 0.37–1.84%, all eight joint verdicts **inconclusive**. Large registered gains vs persistence, the profile (B05)
and the C3 blend. **Persistence beats A3 on status macro-F1 at all four horizons**; A3 is **meaningfully harmful vs GRU at 15 min**
(status); at 180 min A3 has higher macro-F1 than GRU but worse log loss (.1923 vs .1845), joint verdict inconclusive.
44 registered final-test comparisons: 28 beneficial, 13 inconclusive, 2 equivalent, 1 harmful (dependent comparisons).

Complete scores, intervals and the descriptive scores of the two architectures that were not selected:
[OFFICIAL_TEST](results/OFFICIAL_TEST.md).

**Robustness (C6, development):** simulated long gaps / stale observations can produce materially harmful comparisons; the
reliability mechanism is not proof of robustness. A3S (shared) and A3T (transition anchor) variants: no accepted gains.

## Post-test supplementary evidence (development only)

POST-01: disabling q is meaningfully harmful for departures during simulated six-hour network-wide gaps (MAE +1.08% relative to normal q); arrivals and one-hour gaps are practically equivalent. POST-02: removing the seasonal anchor is numerically worse (+0.97% MAE), but the joint comparison is inconclusive. POST-03: A3 seed 1 versus GRU seed 0 is beneficial across four development folds (-3.31% MAE, -2.27% RMSE); A3 seed 1 versus seed 0 has an inconclusive joint verdict. POST-04 and POST-05 are restricted to two folds and one fold respectively. These outcomes do not change the checkpoint, architecture or final test score above. See [UM-POST](results/UM-POST/README.md).

## Intended use and limits

Research and teaching: historical analysis and replay of short-horizon station flows for the 1,200 selected stations. **Not** a
dispatch policy, a guarantee of bike availability, a causal outage model or a real-time service (real-time trip feeds are not
available to the application). Do not present the status probabilities as better than "the status stays as it is".
Calibration is not claimed. Station-specific outage forecasting remains unresolved. One seed in the sealed campaign, with a limited supplementary two-seed departures analysis; reduced capacity, four-epoch
budget; selected active core stations (survivorship, Manhattan/NW Brooklyn/W Queens); stale/change-only status labels.

**Inference:** `app/replay.py` (CPU, float32) reproduces the frozen prediction path; outputs are accepted only within the declared
tolerance of the saved development predictions (counts |Δ| ≤ 0.02 + 0.02|ref|, probabilities |Δ| ≤ 0.02, ≥ 99.9% of cells).
