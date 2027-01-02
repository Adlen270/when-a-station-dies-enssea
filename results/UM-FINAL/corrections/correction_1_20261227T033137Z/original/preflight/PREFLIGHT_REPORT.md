# UM-FINAL preflight (no campaign training)

Device cuda; 1200 stations; development rows [0, 29184); campaign code `3e6ea48b5c472bea`; data `c79e7e280bdf32ae`.

Drive free 5.6 GB (minimum 2.0 GB kept free; estimated new artifacts 3.32 GB; nothing is deleted automatically). Balance before session: 35.39 CU; protected reserve 7.39 CU (never spent).

## Artifacts

C3 root: `/content/drive/MyDrive/UM-C1-001/UM-C3`; C5 root: `/content/drive/MyDrive/UM-C5`.

All required artifacts found and verified.

## Declared schedule (profiled, x margin; C5R alternatives at worst case)

| stage | cap_cu | cap_hours | remaining_hours | upper_hours_included | upper_hours_all | mandatory_ok | included | excluded | est_storage_mb |
|---|---|---|---|---|---|---|---|---|---|
| C5G | 6.0 | 2.198 | 1.981 | 1.04 | 41.38 | False |  | g2_matched | 136.0 |
| C5R | 6.0 | 2.198 | 2.118 | 1.986 | 7.469 | True | screen,controls | alt1,alt2,alt3,hybrid,incremental | 114.0 |
| C6 | 10.0 | 3.663 | 3.583 | 3.214 | 6.988 | True | robustness,diagnosis,A3S,A3T | A3plus,seed1 | 2700.0 |
| C7 | 6.0 | 2.198 | 2.118 | 1.0 | 12.25 | True | validation_test_primary,test_descriptive | refit_secondary | 450.0 |



Groups are included in registered priority order only if their complete pending cost fits; excluded groups are listed above and recorded as not_declared (never started later). Mandatory groups: C5G matched four-fold graph set (core, self, geo, od, func, random_deg, random_dist, network), C5R screening + R0/R0L controls, C6 robustness + diagnosis, C7 validation + primary test. Units are gated again individually and inside training loops. No stage can use another stage's unspent budget.
