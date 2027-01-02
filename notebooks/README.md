# Notebooks

These notebooks are short. They mount the data, call the code of [`src/`](../src/README.md) and save the results. They were run on Google Colab
with an NVIDIA L4 and expect private files on Google Drive, so they do not run as they are on another account.

**Nothing needs to be rerun to read the results.** Do not run the official test cells again: the test was opened once.

| Stage | Notebook | What it does |
|---|---|---|
| C1 | [Urban_Mobility_Research_executed](Urban_Mobility_Research_executed.ipynb) ([clean copy](Urban_Mobility_Research.ipynb)) | Exploration of the data, **with outputs** |
| C1 | [UM-C1-001_l4_pilot](UM-C1-001_l4_pilot.ipynb) | Check of the Colab environment and loading speed |
| C3 | [UM-C3_Baselines_executed](UM-C3_Baselines_executed.ipynb) ([clean copy](UM-C3_Baselines.ipynb)) | Baselines, **with outputs** |
| C3B | [UM-C3B_STGNN](UM-C3B_STGNN.ipynb) | STGCN, Graph WaveNet and AGCRN on one fold |
| C4 | [UM-C4_Residual_Intelligence](UM-C4_Residual_Intelligence.ipynb) | Error analysis |
| C4.5 | [UM-C45_Conditional_Intelligence](UM-C45_Conditional_Intelligence.ipynb) | Graphs under missing data, status changes, shared training |
| C4.6 | [UM-C46_Architecture_Discovery](UM-C46_Architecture_Discovery.ipynb) | Probes that prepared the architectures |
| C4.7 | [UM-C47_Screening_Reliability](UM-C47_Screening_Reliability.ipynb) | Can one fold decide? |
| C5 | [UM-C5_Architectures](UM-C5_Architectures.ipynb) | Training of SeasonGRU, MS-ID Mixer and RASP-Net |
| C5G to C7 | [UM-FINAL_Master_Research](UM-FINAL_Master_Research.ipynb) | Graphs, representations, confirmation, selection and official test |
| UM-POST | [UM-POST_Supplementary](UM-POST_Supplementary.ipynb) | Complementary experiments after the test |

Single cells kept for the record: [correction of the final campaign](UM-FINAL_correction_1_cell.py), C5R follow-up
([Drive version](UM-FINAL_C5R_followup_cell.py), [version without Drive](UM-FINAL_C5R_followup_PC_cell.py)) and
[read-only export](UM-CLOSEOUT_drive_export_cell.py) that produced the replay file of the application.

The figures and tables they produced are in the [index of results](../results/README.md).
