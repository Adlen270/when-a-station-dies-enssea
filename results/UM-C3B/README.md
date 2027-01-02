# C3B completed diagnostic screening (25 December 2026)

Verified against the original Drive review ZIP (102 entries; CRC check passed). Eight completed jobs: B13 STGCN, B14 Graph WaveNet and B15 AGCRN, each for arrivals and departures, plus two B09NR GRU checkpoint controls. **Actual design: F1 only, seed 0, three inner epochs maximum, no refit.** The generated handoff contains generic planned F1/F3 and five-epoch wording; the actual job configs and ledger override that wording. The earlier profile's control compatibility audit predates the corrected C3 path and does not contradict the two completed controls.

- [Headline metrics](tables/headline_full.csv), [training and numerical diagnostics](tables/training_summary.csv), [screening flags](tables/screening_flags.csv), [residual correlations](tables/residual_correlation.csv), [subgroup results](tables/subgroups.csv).
- [Figures (PNG/PDF)](figures/), [profiling](profile/PROFILING_REPORT.md), [original handoff](UM-C3B_HANDOFF.md), [status](status.json), [executed run configuration and artifacts](config/), [job-level results](jobs/).
- Reported diagnostic compute: 3.4698 GPU-hours, estimated 9.4726 units; actual ending balance was not recorded in the archive.
- STGCN departures: 1.899% mean-horizon relative MAE improvement vs B09NR; arrivals 0.944%. Graph WaveNet arrivals: 0.962% gain; departures 0.029% worse. AGCRN: 4.357%/4.917% worse (arrivals/departures). These are exploratory, not statistically established wins. The control selected epoch 5, not a three-epoch matched selection. Five of six graph jobs hit the cap while improving; STGCN has ~37.5x GRU parameters. AGCRN departures logged two AMP-skipped steps.
- Original archive: Drive (private file), SHA-256 `c5f2ecb49522a589179f033849e95fcae06ca8d6891054a26b939434942fd6f7`. Original ZIP retained on the PC; the nested package ZIP is not duplicated in Git. Raw OOF predictions and checkpoints not in the review archive remain on Drive. The archive manifest identifies the extracted evidence.

No official validation or test model scores; C4 residual analysis must be reviewed before C5 architecture selection.
