# UM-C7 official validation and frozen selection (before any test access)

Freeze manifest `553f465084c7e0f8`; predeclared C7 plan `8c1936aab4f776df` (arms: validation_test_primary, test_descriptive); selection manifest SHA-256 **`c535dad31ad54c24531c70d130af60b9ef75406fe03d528c158a6bcd08818f43`**.

Validation: frozen F4-fold checkpoints (training window [0, 26208)), evaluated once on [29184, 35040). The selection used the validation period; the validation numbers are therefore optimistic for the selected models.

## Frozen decisions

- departures: research arm (custom) **A3**; operational arm (custom + simple baselines) **A3**
  - scores: A3 0.8749, A2 0.8750, A1 0.8774, B09 0.8883, BLEND 0.9079, B05 1.0000, B02 1.2659
- arrivals: research arm (custom) **A3**; operational arm (custom + simple baselines) **A3**
  - scores: A3 0.8724, A2 0.8732, A1 0.8780, B09 0.9091, BLEND 0.9115, B05 1.0000, B02 1.2710
- status: research arm (custom) **A3**; operational arm (custom + simple baselines) **A3**
  - scores: A3 -0.7100, B09 -0.7016, B02 -0.6994, A1 -0.6952, A2 -0.6931, B05 -0.3519

## Validation metrics (full population)

- A1/arrivals: mae@1=0.6926, mae@2=0.7023, mae@4=0.7104, mae@12=0.7249, rmse@1=1.2237, rmse@2=1.2456, rmse@4=1.2661, rmse@12=1.3027
- A1/departures: mae@1=0.6893, mae@2=0.7045, mae@4=0.7147, mae@12=0.7309, rmse@1=1.2290, rmse@2=1.2567, rmse@4=1.2779, rmse@12=1.3144
- A1/status: macro_f1@1=0.8157, macro_f1@2=0.7464, macro_f1@4=0.6743, macro_f1@12=0.5445
- A2/arrivals: mae@1=0.6895, mae@2=0.6985, mae@4=0.7063, mae@12=0.7210, rmse@1=1.2169, rmse@2=1.2373, rmse@4=1.2593, rmse@12=1.2962
- A2/departures: mae@1=0.6896, mae@2=0.7038, mae@4=0.7132, mae@12=0.7279, rmse@1=1.2328, rmse@2=1.2543, rmse@4=1.2724, rmse@12=1.2999
- A2/status: macro_f1@1=0.8147, macro_f1@2=0.7474, macro_f1@4=0.6737, macro_f1@12=0.5365
- A3/arrivals: mae@1=0.6957, mae@2=0.7049, mae@4=0.7132, mae@12=0.7285, rmse@1=1.2041, rmse@2=1.2245, rmse@4=1.2442, rmse@12=1.2768
- A3/departures: mae@1=0.6934, mae@2=0.7093, mae@4=0.7208, mae@12=0.7410, rmse@1=1.2108, rmse@2=1.2389, rmse@4=1.2597, rmse@12=1.2912
- A3/status: macro_f1@1=0.8179, macro_f1@2=0.7579, macro_f1@4=0.6932, macro_f1@12=0.5712
- B02/arrivals: mae@1=0.8822, mae@2=0.9140, mae@4=0.9668, mae@12=1.1788, rmse@1=1.6641, rmse@2=1.7493, rmse@4=1.8818, rmse@12=2.2930
- B02/departures: mae@1=0.8947, mae@2=0.9221, mae@4=0.9718, mae@12=1.1830, rmse@1=1.6757, rmse@2=1.7484, rmse@4=1.8699, rmse@12=2.2693
- B02/status: macro_f1@1=0.8132, macro_f1@2=0.7521, macro_f1@4=0.6842, macro_f1@12=0.5481
- B05/arrivals: mae@1=0.7806, mae@2=0.7806, mae@4=0.7805, mae@12=0.7805, rmse@1=1.4827, rmse@2=1.4827, rmse@4=1.4827, rmse@12=1.4829
- B05/departures: mae@1=0.7878, mae@2=0.7878, mae@4=0.7878, mae@12=0.7878, rmse@1=1.4870, rmse@2=1.4870, rmse@4=1.4870, rmse@12=1.4873
- B05/status: macro_f1@1=0.3518, macro_f1@2=0.3518, macro_f1@4=0.3519, macro_f1@12=0.3519
- B09/arrivals: mae@1=0.7212, mae@2=0.7371, mae@4=0.7479, mae@12=0.7746, rmse@1=1.2322, rmse@2=1.2597, rmse@4=1.2896, rmse@12=1.3402
- B09/departures: mae@1=0.7023, mae@2=0.7193, mae@4=0.7320, mae@12=0.7559, rmse@1=1.2194, rmse@2=1.2483, rmse@4=1.2744, rmse@12=1.3337
- B09/status: macro_f1@1=0.8258, macro_f1@2=0.7528, macro_f1@4=0.6809, macro_f1@12=0.5466
- BLEND/arrivals: mae@1=0.7190, mae@2=0.7272, mae@4=0.7342, mae@12=0.7512, rmse@1=1.2815, rmse@2=1.2958, rmse@4=1.3140, rmse@12=1.3522
- BLEND/departures: mae@1=0.7174, mae@2=0.7273, mae@4=0.7350, mae@12=0.7496, rmse@1=1.2880, rmse@2=1.3050, rmse@4=1.3212, rmse@12=1.3572

## Confirmation (C2 rule on validation day blocks; descriptive for a single period)

- [research] departures h=1: A3 vs B02: meaningfully_beneficial (MAE/macro-F1 rel +0.2249)
- [research] departures h=2: A3 vs B02: meaningfully_beneficial (MAE/macro-F1 rel +0.2307)
- [research] departures h=4: A3 vs B02: meaningfully_beneficial (MAE/macro-F1 rel +0.2582)
- [research] departures h=12: A3 vs B02: meaningfully_beneficial (MAE/macro-F1 rel +0.3736)
- [research] departures h=1: A3 vs B05: meaningfully_beneficial (MAE/macro-F1 rel +0.1198)
- [research] departures h=2: A3 vs B05: meaningfully_beneficial (MAE/macro-F1 rel +0.0996)
- [research] departures h=4: A3 vs B05: meaningfully_beneficial (MAE/macro-F1 rel +0.0850)
- [research] departures h=12: A3 vs B05: meaningfully_beneficial (MAE/macro-F1 rel +0.0593)
- [research] departures h=1: A3 vs B09: inconclusive (MAE/macro-F1 rel +0.0126)
- [research] departures h=2: A3 vs B09: inconclusive (MAE/macro-F1 rel +0.0139)
- [research] departures h=4: A3 vs B09: meaningfully_beneficial (MAE/macro-F1 rel +0.0152)
- [research] departures h=12: A3 vs B09: meaningfully_beneficial (MAE/macro-F1 rel +0.0196)
- [research] departures h=1: A3 vs BLEND: meaningfully_beneficial (MAE/macro-F1 rel +0.0334)
- [research] departures h=2: A3 vs BLEND: meaningfully_beneficial (MAE/macro-F1 rel +0.0248)
- [research] departures h=4: A3 vs BLEND: meaningfully_beneficial (MAE/macro-F1 rel +0.0193)
- [research] departures h=12: A3 vs BLEND: inconclusive (MAE/macro-F1 rel +0.0113)
- [research] arrivals h=1: A3 vs B02: meaningfully_beneficial (MAE/macro-F1 rel +0.2114)
- [research] arrivals h=2: A3 vs B02: meaningfully_beneficial (MAE/macro-F1 rel +0.2288)
- [research] arrivals h=4: A3 vs B02: meaningfully_beneficial (MAE/macro-F1 rel +0.2623)
- [research] arrivals h=12: A3 vs B02: meaningfully_beneficial (MAE/macro-F1 rel +0.3820)
- [research] arrivals h=1: A3 vs B05: meaningfully_beneficial (MAE/macro-F1 rel +0.1088)
- [research] arrivals h=2: A3 vs B05: meaningfully_beneficial (MAE/macro-F1 rel +0.0970)
- [research] arrivals h=4: A3 vs B05: meaningfully_beneficial (MAE/macro-F1 rel +0.0863)
- [research] arrivals h=12: A3 vs B05: meaningfully_beneficial (MAE/macro-F1 rel +0.0667)
- [research] arrivals h=1: A3 vs B09: meaningfully_beneficial (MAE/macro-F1 rel +0.0354)
- [research] arrivals h=2: A3 vs B09: meaningfully_beneficial (MAE/macro-F1 rel +0.0437)
- [research] arrivals h=4: A3 vs B09: meaningfully_beneficial (MAE/macro-F1 rel +0.0465)
- [research] arrivals h=12: A3 vs B09: meaningfully_beneficial (MAE/macro-F1 rel +0.0596)
- [research] arrivals h=1: A3 vs BLEND: meaningfully_beneficial (MAE/macro-F1 rel +0.0324)
- [research] arrivals h=2: A3 vs BLEND: meaningfully_beneficial (MAE/macro-F1 rel +0.0306)
- [research] arrivals h=4: A3 vs BLEND: meaningfully_beneficial (MAE/macro-F1 rel +0.0286)
- [research] arrivals h=12: A3 vs BLEND: meaningfully_beneficial (MAE/macro-F1 rel +0.0302)
- [research] status h=1: A3 vs B02: practically_equivalent (MAE/macro-F1 rel +nan)
- [research] status h=2: A3 vs B02: inconclusive (MAE/macro-F1 rel +nan)
- [research] status h=4: A3 vs B02: meaningfully_beneficial (MAE/macro-F1 rel +nan)
- [research] status h=12: A3 vs B02: meaningfully_beneficial (MAE/macro-F1 rel +nan)
- [research] status h=1: A3 vs B05: meaningfully_beneficial (MAE/macro-F1 rel +nan)
- [research] status h=2: A3 vs B05: meaningfully_beneficial (MAE/macro-F1 rel +nan)
- [research] status h=4: A3 vs B05: meaningfully_beneficial (MAE/macro-F1 rel +nan)
- [research] status h=12: A3 vs B05: meaningfully_beneficial (MAE/macro-F1 rel +nan)
- [research] status h=1: A3 vs B09: inconclusive (MAE/macro-F1 rel +nan)
- [research] status h=2: A3 vs B09: practically_equivalent (MAE/macro-F1 rel +nan)
- [research] status h=4: A3 vs B09: inconclusive (MAE/macro-F1 rel +nan)
- [research] status h=12: A3 vs B09: inconclusive (MAE/macro-F1 rel +nan)

## Final test plan (frozen)

Primary: frozen F4-fold checkpoints for every model (equal training window [0, 26208)): research arm, operational arm, B02, B05, B09, BLEND. Secondary: refit not declared or not applicable. Descriptive: 6 other contender checkpoints.
Metrics: mae, rmse, wape, station_macro_nmae, poisson_deviance, macro_f1, per-class precision/recall, balanced_accuracy, log_loss, brier, ece, ap_empty, ap_full, transition/no_transition, reported-disruption populations.

To open the test, Amine sets `APPROVED_FINAL_TEST = True` and `FROZEN_MANIFEST_SHA256` to the hash above, with `MODE = "final_test"`.
