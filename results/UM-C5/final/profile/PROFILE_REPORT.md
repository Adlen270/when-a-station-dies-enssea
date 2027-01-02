# UM-C5 profiling report (no architecture ranking)

Profiling wall clock 1.2 min (limit 30.0 min). Device cuda; 1200 stations; F4 boundary; effective batch 16 origins; real Poisson / CE losses; fp16 autocast with fp32 losses.

Budget: cap 12.0 GPU-h; already spent 0.03 h (setup, checks, profiling, earlier sessions; ledger.json); report reserve 0.25 h. A capacity fits only if it is completely profiled (9/9 units, 36 job estimates) and spent + schedule (upper x margin) + reserve <= cap.

## Units

| model | task | capacity | n_params | micro_batch | step_seconds | steps_measured | holdout_seconds_per_origin | predict_seconds_per_origin | finite_train_loss | finite_holdout_loss | finite_predictions | amp_skipped | unit_seconds | peak_alloc_gb | peak_reserved_gb | status | attempt | device | n_stations |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | departures | standard | 62657 | 16 | 0.113 | 12 | 0.0032 | 0.0032 | True | True | True | 0 | 9.8 | 11.1315 | 20.5273 | ok | 0 | cuda | 1200 |
| A1 | arrivals | standard | 62657 | 16 | 0.1131 | 12 | 0.0032 | 0.0032 | True | True | True | 0 | 4.1 | 11.1315 | 20.5273 | ok | 0 | cuda | 1200 |
| A1 | status | standard | 62851 | 16 | 0.1132 | 12 | 0.0032 | 0.0033 | True | True | True | 0 | 4.1 | 11.135 | 20.5254 | ok | 0 | cuda | 1200 |
| A2 | departures | standard | 62029 | 16 | 0.1248 | 12 | 0.0048 | 0.0048 | True | True | True | 0 | 5.0 | 4.44 | 5.875 | ok | 0 | cuda | 1200 |
| A2 | arrivals | standard | 62029 | 16 | 0.1248 | 12 | 0.0048 | 0.0048 | True | True | True | 0 | 5.0 | 4.44 | 5.875 | ok | 0 | cuda | 1200 |
| A2 | status | standard | 62175 | 16 | 0.1252 | 12 | 0.0048 | 0.0048 | True | True | True | 0 | 5.0 | 4.4423 | 5.8711 | ok | 0 | cuda | 1200 |
| A3 | departures | standard | 60082 | 16 | 0.0507 | 12 | 0.0022 | 0.0022 | True | True | True | 0 | 2.3 | 4.1685 | 4.6289 | ok | 0 | cuda | 1200 |
| A3 | arrivals | standard | 60082 | 16 | 0.0507 | 12 | 0.0022 | 0.0022 | True | True | True | 0 | 2.3 | 4.1685 | 4.6289 | ok | 0 | cuda | 1200 |
| A3 | status | standard | 60486 | 16 | 0.0509 | 12 | 0.0022 | 0.0023 | True | True | True | 0 | 2.3 | 4.1727 | 4.627 | ok | 0 | cuda | 1200 |
| A1 | departures | reduced | 36241 | 16 | 0.0899 | 12 | 0.0027 | 0.0028 | True | True | True | 0 | 3.3 | 7.3772 | 12.1523 | ok | 0 | cuda | 1200 |
| A1 | arrivals | reduced | 36241 | 16 | 0.0901 | 12 | 0.0028 | 0.0028 | True | True | True | 0 | 3.3 | 7.3772 | 12.1523 | ok | 0 | cuda | 1200 |
| A1 | status | reduced | 36387 | 16 | 0.0902 | 12 | 0.0028 | 0.0028 | True | True | True | 0 | 3.3 | 7.3813 | 12.1484 | ok | 0 | cuda | 1200 |
| A2 | departures | reduced | 35921 | 16 | 0.0921 | 12 | 0.0039 | 0.0039 | True | True | True | 0 | 4.0 | 4.1693 | 5.0508 | ok | 0 | cuda | 1200 |
| A2 | arrivals | reduced | 35921 | 16 | 0.0928 | 12 | 0.0039 | 0.0039 | True | True | True | 0 | 3.9 | 4.1693 | 5.0508 | ok | 0 | cuda | 1200 |
| A2 | status | reduced | 36019 | 16 | 0.0926 | 12 | 0.0039 | 0.004 | True | True | True | 0 | 4.0 | 4.1737 | 5.041 | ok | 0 | cuda | 1200 |
| A3 | departures | reduced | 33746 | 16 | 0.051 | 12 | 0.0022 | 0.0022 | True | True | True | 0 | 2.3 | 4.1683 | 4.6289 | ok | 0 | cuda | 1200 |
| A3 | arrivals | reduced | 33746 | 16 | 0.0502 | 12 | 0.0022 | 0.0022 | True | True | True | 0 | 2.2 | 4.1683 | 4.6289 | ok | 0 | cuda | 1200 |
| A3 | status | reduced | 33990 | 16 | 0.0505 | 12 | 0.0022 | 0.0022 | True | True | True | 0 | 2.2 | 4.1732 | 4.627 | ok | 0 | cuda | 1200 |



## Projected schedule (upper = 8 inner + 8 refit epochs, x margin; typical = 5 + 4 epochs)

                upper_margin_hours  typical_hours
capacity model                                   
reduced  A1                   8.25           3.77
         A2                   8.52           3.90
         A3                   4.74           2.20
standard A1                  10.30           4.70
         A2                  11.43           5.21
         A3                   4.76           2.20


OOF storage (float32): 3.17 GB per capacity setting.

## Capacity status

- standard: complete True (9/9 units, 36/36 job estimates); schedule upper 26.48 h vs remaining 11.72 h; fits False
- reduced: complete True (9/9 units, 36/36 job estimates); schedule upper 21.50 h vs remaining 11.72 h; fits False

**Recommendation:** NONE: no completely profiled capacity fits the cap (rerun profile to complete missing units, or request a budget decision); full training is blocked (decision by Amine after ChatGPT review; full training does not start automatically).
