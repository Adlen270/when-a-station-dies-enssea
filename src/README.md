# Source code

One package per stage. Code used for published results is frozen: its fingerprint is stored with the results, so a later stage imports it
and never edits it.

| Package | Stage | Content |
|---|---|---|
| [`contract`](contract/) | C0 | What is known when a forecast is issued, targets, masks, metrics, construction of the data cache |
| [`audit`](audit/), [`data`](data/) | C0 | Checks of the raw data, reconstruction of the trip counts, integrity of the dataset |
| [`research`](research/) | C1 | Exploration of the data before any model |
| [`validation`](validation/) | C2 | Chronological folds, purging, leakage checks, bootstrap, simulated faults |
| [`baselines`](baselines/) | C3 | Persistence, seasonal profile, GLM, GRU and the other baselines; training and evaluation |
| [`stgnn`](stgnn/) | C3B | STGCN, Graph WaveNet and AGCRN |
| [`diagnostics`](diagnostics/) | C4 | Error analysis |
| [`conditional`](conditional/), [`architecture_discovery`](architecture_discovery/) | C4.5, C4.6 | Targeted probes |
| [`screening_audit`](screening_audit/) | C4.7 | Reliability of decisions made on one fold |
| [`architectures`](architectures/) | C5 | **SeasonGRU, MS-ID Mixer and RASP-Net** ([models.py](architectures/models.py)) |
| [`campaign`](campaign/) | C5G to C7 | Graph study, representations, confirmation, selection and test; the decision rule is in [stats.py](campaign/stats.py) |
| [`post`](post/) | UM-POST | Complementary experiments |
| [`viz`](viz/) | C0, C5 | Figures and architecture diagrams |

Diagram of the selected model: [RASP-Net](../report/figures/c5/architectures/A3_RASP_Net.png). The code of the application is in
[`app/`](../app/README.md), the tests are in [`tests/`](../tests/).
