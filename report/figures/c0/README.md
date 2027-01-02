# C0 figures (UM-C0-002 data audit, UM-C0-003 contract)

Regenerate: `python -m src.viz.c0_figures` (needs `URBAN_MOBILITY_DATA_ROOT` and `evidence/UM-C0-002/`). PNG 300 dpi + PDF. Development outcomes come from train/validation only; test appears only as coverage/mask counts.

| File | Content | Report section |
|---|---|---|
| fig01_station_selection_map | Station population, eligible pool, NJ exclusion, 1,200 selected, inferred radius/anchor, training activity | 4 Data (selection, bias) |
| fig02_training_od_graph | Strongest training OD pairs on the map; trip-distance vs pair-distance distribution | 4 Data / 5 Methods (graph construction) |
| fig03_coverage_timeline | Daily status-label and flow-bin coverage by split; network-wide status-feed gaps | 4 Data (missingness) |
| fig04_station_month_presence | Station-month anomalies: out of service, single-source absence, status re-identification | 4 Data (biases, masks) |
| fig05_temporal_patterns | Weekly demand profile (train); daily departures train/validation | 4 Data (statistics) |
| fig06_status_class_patterns | Empty/full share by local hour; station empty and full rates (train) | 4 Data / 7 Results (rare events) |
| fig07_label_exclusion_reasons | Why status labels are masked, by split | 4 Data (masks) |
| fig08_freshness_sensitivity | Observation-age distribution; label retention and rare-class share vs freshness threshold | 4 Data / 6 Protocol |
| fig09_status_trip_alignment | Status-change vs net-flow correlation by lag (timing check, train only) | 4 Data (alignment) |
| fig10_outage_example | Validated outage trace: inventory, flows, flags (evaluation-only record) | 4 Data / 7 Results (outages) |
| fig11_stale_closure_and_feed_consistency | Trip activity by closure state; feed-consistency probe by observation age | 4 Data / 5 Methods (reliability, H5) |
| fig12_forecast_alignment | Split timeline, masked bins, input/target alignment at the train→validation boundary (`src/viz/c0_contract_figures.py`) | 6 Protocol |
| fig13_target_distributions | Future-bin vs cumulative flow targets: distribution, zero share, mean by horizon | 4 Data / 6 Protocol |
| fig14_status_imbalance_persistence | Class shares and per-class persistence by horizon | 4 Data / 7 Results |
| fig15_evaluation_populations | Target coverage by split and horizon; disruption population sizes by tier | 6 Protocol |
| fig16_service_mask_impact | Station-level share of flow targets removed by the service mask vs training activity | 6 Protocol |

Contract figures: `python -m src.viz.c0_contract_figures` (needs `work/UM-C0-003/cache` and `evidence/UM-C0-003/`).
