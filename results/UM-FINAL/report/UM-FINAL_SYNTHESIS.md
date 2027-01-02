# UM-FINAL synthesis report

Generated 2026-12-27T08:58:09Z from saved results only (no training). Campaign version UM-FINAL-campaign-v2.

## Compute ledger

| stage | spent_hours | spent_cu | cap_cu | status |
|---|---|---|---|---|
| C5G | 0.7543 | 2.059 | 6.0 | complete |
| C5R | 1.5186 | 4.146 | 6.0 | partial_budget_stop |
| C6 | 2.1984 | 6.002 | 10.0 | complete |
| C7 | 0.8612 | 2.351 | 6.0 | final_test_complete |



## Unit outcomes

| stage | done | not_declared | skipped_budget | skipped_design |
|---|---|---|---|---|
| C5G | 120 | 1 | 0 | 0 |
| C5R | 38 | 4 | 1 | 0 |
| C6 | 45 | 2 | 0 | 1 |
| C7 | 1 | 0 | 0 | 0 |


Outcomes: done; failed (error recorded); skipped_budget / partial_budget_stop (cap or reserve); skipped_design (pre-registered trigger not met); blocked (missing prerequisite).


## C5G graph necessity

```json
{
 "departures": {
  "graph_necessity": "practically_equivalent",
  "beneficial_graphs": [],
  "vs_self": {
   "geo": "practically_equivalent",
   "od": "practically_equivalent",
   "func": "practically_equivalent",
   "random_deg": "practically_equivalent",
   "random_dist": "practically_equivalent",
   "network": "practically_equivalent",
   "adaptive": "practically_equivalent",
   "core": "practically_equivalent"
  },
  "subgroup_only_benefits": [],
  "controls": {
   "geo": {
    "self": "practically_equivalent",
    "random_deg": "practically_equivalent",
    "random_dist": "practically_equivalent",
    "network": "practically_equivalent"
   },
   "od": {
    "self": "practically_equivalent",
    "random_deg": "practically_equivalent",
    "random_dist": "practically_equivalent",
    "network": "practically_equivalent"
   },
   "func": {
    "self": "practically_equivalent",
    "random_deg": "practically_equivalent",
    "random_dist": "practically_equivalent",
    "network": "practically_equivalent"
   },
   "adaptive": {
    "self": "practically_equivalent",
    "random_deg": "practically_equivalent",
    "random_dist": "practically_equivalent",
    "network": "practically_equivalent"
   }
  },
  "missing_controls": [],
  "rule": "beneficial only if a graph-specific branch beats the own-history branch AND both matched random controls AND network pooling (MAE and RMSE / macro-F1); a missing control comparison -> inconclusive; equivalence only by the equivalence criterion",
  "scope": "frozen RASP-Net core + residual branch, this network and period; not a universal claim about spatial dependence"
 },
 "arrivals": {
  "graph_necessity": "practically_equivalent",
  "beneficial_graphs": [],
  "vs_self": {
   "geo": "practically_equivalent",
   "od": "practically_equivalent",
   "func": "practically_equivalent",
   "random_deg": "practically_equivalent",
   "random_dist": "practically_equivalent",
   "network": "practically_equivalent",
   "adaptive": "practically_equivalent",
   "core": "practically_equivalent"
  },
  "subgroup_only_benefits": [],
  "controls": {
   "geo": {
    "self": "practically_equivalent",
    "random_deg": "practically_equivalent",
    "random_dist": "practically_equivalent",
    "network": "practically_equivalent"
   },
   "od": {
    "self": "practically_equivalent",
    "random_deg": "practically_equivalent",
    "random_dist": "practically_equivalent",
    "network": "practically_equivalent"
   },
   "func": {
    "self": "practically_equivalent",
    "random_deg": "practically_equivalent",
    "random_dist": "practically_equivalent",
    "network": "practically_equivalent"
   },
   "adaptive": {
    "self": "practically_equivalent",
    "random_deg": "practically_equivalent",
    "random_dist": "practically_equivalent",
    "network": "practically_equivalent"
   }
  },
  "missing_controls": [],
  "rule": "beneficial only if a graph-specific branch beats the own-history branch AND both matched random controls AND network pooling (MAE and RMSE / macro-F1); a missing control comparison -> inconclusive; equivalence only by the equivalence criterion",
  "scope": "frozen RASP-Net core + residual branch, this network and period; not a universal claim about spatial dependence"
 },
 "status": {
  "graph_necessity": "practically_equivalent",
  "beneficial_graphs": [],
  "vs_self": {
   "geo": "practically_equivalent",
   "od": "practically_equivalent",
   "random_deg": "practically_equivalent",
   "random_dist": "practically_equivalent",
   "network": "practically_equivalent",
   "core": "practically_equivalent"
  },
  "subgroup_only_benefits": [
   "geo|activity_high"
  ],
  "controls": {
   "geo": {
    "self": "practically_equivalent",
    "random_deg": "practically_equivalent",
    "random_dist": "practically_equivalent",
    "network": "practically_equivalent"
   },
   "od": {
    "self": "practically_equivalent",
    "random_deg": "practically_equivalent",
    "random_dist": "practically_equivalent"
```


## C5R temporal representations

```json
{
 "departures": {
  "R0L": "practically_equivalent",
  "R1": "not_evaluated (0/4 folds)",
  "R3": "not_evaluated (0/4 folds)",
  "R7": "not_evaluated (0/4 folds)",
  "incremental": "not_evaluated (0/4 folds)"
 },
 "arrivals": {
  "R0L": "practically_equivalent",
  "R1": "not_evaluated (0/4 folds)",
  "R3": "not_evaluated (0/4 folds)",
  "R7": "not_evaluated (0/4 folds)",
  "incremental": "not_evaluated (0/4 folds)"
 },
 "supported_representations": [],
 "interpretation": "promotion used the F1 inner holdout; F1-F4 comparisons of promoted representations are selection-conditioned / exploratory, not independent confirmation (controls R0/R0L are registered)",
 "incremental_supported": false
}
```


## C6 confirmation and robustness

```json
{
 "A3S": {
  "accepted": false,
  "beneficial": 0,
  "harmful": 0,
  "evaluated": 8,
  "runtime_ratio": 0.7067628224835959,
  "tasks": [
   "departures",
   "arrivals"
  ],
  "rule": ">= 4 beneficial task-horizon comparisons vs C5 RASP-Net, none harmful, runtime <= 2x"
 },
 "A3T": {
  "accepted": false,
  "beneficial": 0,
  "harmful": 0,
  "evaluated": 4,
  "runtime_ratio": 0.9409365966773607,
  "tasks": [
   "status"
  ],
  "rule": ">= 2 beneficial task-horizon comparisons vs C5 RASP-Net, none harmful, runtime <= 2x"
 }
}
```


## C7 official validation and test

Selection manifest SHA-256 `c535dad31ad54c24531c70d130af60b9ef75406fe03d528c158a6bcd08818f43`.

Research arm (best custom architecture): {'departures': 'A3', 'arrivals': 'A3', 'status': 'A3'}. Operational arm (best of custom and simple baselines B02/B05/B09/BLEND): {'departures': 'A3', 'arrivals': 'A3', 'status': 'A3'}.


Primary arm: frozen F4-fold checkpoints for every model (equal training window [0, 26208)): research arm, operational arm, B02, B05, B09, BLEND. Secondary arm: refit not declared or not applicable.

Final test evaluated once (see c7/test/).


## Figures

- report/figures/c5g_graph_vs_self.png (+ .pdf)
- report/figures/c5r_vs_control.png (+ .pdf)
- report/figures/c6_vs_rasp.png (+ .pdf)
- report/figures/c6_robustness.png (+ .pdf)
- report/figures/c5r_screening.png (+ .pdf)
- report/figures/c7_validation_horizons.png (+ .pdf)
- report/figures/c7_test_horizons.png (+ .pdf)

## Report notes


## Limitations

- Reduced capacity, 4-epoch cap and seed 0 (one extra seed for A3 flows only if affordable): conclusions are about this budget.
- C5G spatial branches are trained on a frozen core (2 epochs); a negative result does not exclude jointly trained graph models.
- C5R representations are studied for flows only, in a standalone backbone; the incremental test uses the frozen RASP-Net core.
- Image/token representations are simplified adaptations of the cited methods, not reimplementations.
- Corruption scenarios are simulated; reported disruptions are evaluated on the C0 populations only.
- Official validation was used once for the pre-registered selection; its numbers are optimistic for the selected model.
- C5R promotion used the F1 inner holdout; F1-F4 comparisons of promoted representations are selection-conditioned (exploratory).
- C5G: a graph-specific claim requires beating self, both matched random controls and network pooling; it is specific to the frozen-core residual design, this network and period (no universal claim about spatial dependence).
- One training seed per model (one extra A3 flow seed only if affordable): seed variability is not established.
