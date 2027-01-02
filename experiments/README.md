# Experiments

One folder per stage, with the configuration registered **before** the run and the script that built the Colab package.

**Where are the results?** In [`results/`](../results/README.md). The tables, figures and most logs were archived there, stage by stage, and
were not moved, because reports, notebooks and checks use those paths.

| Stage | Registered configuration | Logs | Results |
|---|---|---|---|
| C0 | [Audit logs](UM-C0-002/), [contract logs](UM-C0-003/) | same folders | [Evidence](../evidence/UM-C0-003.md) |
| C1 | [run_config](UM-C1/run_config.md) | [log](../results/UM-C1/archive/results/run_log.txt) | [UM-C1](../results/UM-C1/) |
| C2 | [run_config](UM-C2/run_config.md) | none kept separately | [UM-C2](../results/UM-C2/) |
| C3 | [run_config](UM-C3/run_config.md) | [log](../results/UM-C3/logs/run_log.txt) | [UM-C3](../results/UM-C3/README.md) |
| C3B | [run_config](UM-C3B/run_config.md) | [log](../results/UM-C3B/logs/run_log.txt) | [UM-C3B](../results/UM-C3B/README.md) |
| C4 | [run_config](UM-C4/run_config.md) | none kept separately | [UM-C4](../results/UM-C4/README.md) |
| C4.5, C4.6, C4.7 | [C4.5](UM-C45/run_config.md), [C4.6](UM-C46/run_config.md), [C4.7](UM-C47/run_config.md) | none kept separately | [C4.5](../results/UM-C45/), [C4.6](../results/UM-C46/), [C4.7](../results/UM-C47/) |
| C5 | [run_config](UM-C5/run_config.md) | [log](../results/UM-C5/final/logs/run_log.txt) | [UM-C5](../results/UM-C5/final/report/UM-C5_REPORT.md) |
| C5G, C5R, C6, C7 | [run_config](UM-FINAL/run_config.md) | [log](../results/UM-FINAL/logs/run_log.txt), [C5R follow-up](../results/UM-C5R-FOLLOWUP/final/logs/run_log.txt) | [UM-FINAL](../results/UM-FINAL/README.md) |
| UM-POST | [builder](UM-POST/build_package.py), [frozen references](UM-POST/reference/) | [C3 part](../results/UM-POST/c3/logs/run_log.txt), [C3B part](../results/UM-POST/c3b_base/logs/run_log.txt), [C5 part](../results/UM-POST/c5/logs/run_log.txt) | [UM-POST](../results/UM-POST/README.md) |
| Closeout | [export and check scripts](UM-CLOSEOUT/) | [note](../evidence/UM-CLOSEOUT-01.md) | none |

Each training run also saved its own `config.json`, with the seed, next to its metrics, for example
[RASP-Net, departures, fold F4](../results/UM-C5/final/jobs/A3/departures/F4_s0/config.json).

- [EXPERIMENTS.csv](../EXPERIMENTS.csv): register of all experiments, with the question and the decision.
- [`tasks/`](../tasks/): the instructions given for each stage.
- `UM-POST/post07_thresholds.py` and `UM-POST/post08_seasonal_profile.py` were prepared but never run.
