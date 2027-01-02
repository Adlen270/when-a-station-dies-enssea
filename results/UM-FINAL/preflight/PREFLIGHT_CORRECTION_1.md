# UM-FINAL correction 1 (correction_1_20261227T033137Z) — no campaign job, no official data

Balance 34.72 CU; measured campaign spend 0.670 CU (ledger 0.643; gap 0.027 charged to C5G). Correction runtime 25 s.

## Warm graph re-profile (s per step / per origin; max of repeats)

| task | unit | s_per_unit | peak_mib | median | steps | finite_loss | graph_on_gpu | status |
|---|---|---|---|---|---|---|---|---|
| departures | core_cache | 0.002163721514599664 | 4321 | nan | nan | nan | nan | nan |
| departures | branch/self | 0.003014594316482544 | 2643 | 0.0029715398947397866 | 24.0 | True | True | ok |
| departures | branch/geo | 0.0031186739603678384 | 2707 | 0.0031177004178365073 | 24.0 | True | True | ok |
| departures | branch/od | 0.0031291842460632324 | 2707 | 0.0031017561753590903 | 24.0 | True | True | ok |
| departures | branch/func | 0.0032219290733337402 | 2707 | 0.003124674161275228 | 24.0 | True | True | ok |
| departures | branch/random_deg | 0.0031010607878367105 | 2707 | 0.0030935208002726236 | 24.0 | True | True | ok |
| departures | branch/random_dist | 0.0031090776125590005 | 2707 | 0.003093510866165161 | 24.0 | True | True | ok |
| departures | branch/network | 0.003161450227101644 | 2643 | 0.0030696491400400796 | 24.0 | True | True | ok |
| departures | branch/adaptive | 0.008043299118677774 | 2957 | 0.00803773601849874 | 24.0 | True | True | ok |
| departures | probe/geo | 0.003839214642842611 | 2627 | 0.0037884414196014404 | nan | nan | nan | ok |
| status | core_cache | 0.0021663004798548563 | 4349 | nan | nan | nan | nan | nan |
| status | branch/self | 0.0031400720278422036 | 2662 | 0.0030727783838907876 | 24.0 | True | True | ok |
| status | branch/geo | 0.003188908100128174 | 2725 | 0.0030922492345174155 | 24.0 | True | True | ok |
| status | branch/od | 0.00303421417872111 | 2725 | 0.003005752960840861 | 24.0 | True | True | ok |
| status | branch/random_deg | 0.003039101759592692 | 2725 | 0.0029739240805308023 | 24.0 | True | True | ok |
| status | branch/random_dist | 0.003085196018218994 | 2725 | 0.0030611157417297363 | 24.0 | True | True | ok |
| status | branch/network | 0.0030778845151265464 | 2662 | 0.0030768513679504395 | 24.0 | True | True | ok |



## Allocation (reviewer proposal (all required groups fit))
Required (CU): {'C5G': 3.25, 'C5R': 8.75, 'C6': 3.25, 'C7': 2.75}
Old caps: {'C5G': 6.0, 'C5R': 6.0, 'C6': 10.0, 'C7': 6.0}
New caps: {'C5G': 4.0, 'C5R': 9.0, 'C6': 9.0, 'C7': 6.0}

Declared schedule re-written (old kept as *.v1): {'C5G': {'mandatory_ok': True, 'included': ['g2_matched', 'g3_interventions', 'g2_adaptive', 'g4_corruption']}, 'C5R': {'mandatory_ok': True, 'included': ['screen', 'controls', 'alt1']}, 'C6': {'mandatory_ok': True, 'included': ['robustness', 'diagnosis', 'A3S', 'A3T']}, 'C7': {'mandatory_ok': True, 'included': ['validation_test_primary', 'test_descriptive']}}
Storage: {'free_gb': 5.58, 'est_new_gb': 3.45, 'min_free_gb': 2.0}

**Before MODE='campaign', edit the settings cell:** `STAGE_CU = {"C5G": 4.0, "C5R": 9.0, "C6": 9.0, "C7": 6.0}` and set UNITS_BEFORE.
