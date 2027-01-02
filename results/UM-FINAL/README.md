# UM-FINAL results (C5G, C5R, C6, C7) — compact backup extract

**This is a compact backup, not a full prediction-array backup.** It holds the campaign's scientific records — reports,
tables, figures, decisions, configs, ledgers, preflight/corrections records, per-unit JSON/CSV summaries and the frozen C7
manifests — exported read-only from `MyDrive/UM-FINAL` on 2026-12-27 (export `20261227T121221Z`, Colab CPU, no GPU, Drive
not written).

## Provenance and integrity
- Source archive: `UM-FINAL_compact.zip` (1,374 members, SHA-256 `bf7cd3e51c2ec16f50b92aa6a34ca43cfeb791439696328e42cfa4ed8dca9a5d`).
  ZIP CRC test passed and **every member's SHA-256 matches the Drive inventory** (`export_records/inventory.csv`); checked
  independently by ChatGPT and again locally.
- Selection seal `c535dad31ad54c24531c70d130af60b9ef75406fe03d528c158a6bcd08818f43`, freeze manifest `553f4650…ab011`
  (`c7/`); A3 checkpoints match the frozen portfolio (`export_records/CLOSEOUT_EXPORT.json`).
- `export_records/SHA256SUMS.txt` lists the archives produced by the export cell. The five `UM-FINAL_essential_*_partNNof05.zip`
  files it names (≈ 4.8 GB in total) were **not downloaded**; `UM-FINAL_compact.zip` was downloaded instead.
- `SHA256SUMS_repo_copy.txt` hashes every file in this folder.

## What this folder does NOT contain
Listed file by file, with Drive SHA-256, in `export_records/UM-FINAL_not_in_compact.csv` (109 files, 5.48 GB):
- the C7 official validation and test prediction arrays (`c7/validation/*/*/pred.npz`, `c7/test/*/*/*/pred.npz`, 40 files);
- per-unit prediction/target arrays omitted from the compact archive, and intermediate `ckpt/` checkpoints;
- copies of the UM-FINAL package ZIP (already preserved locally, SHA-256 `8518b604…`).

Also kept out of Git on purpose (present in the local backup only): every `.npz`/`.pt` in the compact archive (552 array
files, 112 checkpoints), the A3/frozen checkpoints, `app_bundle.zip`, and raw data. The `code/28ed78a8cd35b7d2/` snapshot of
the executed code is not copied: its `src/` and `tests/` are identical to this repository's, apart from CRLF line endings.

Metrics recomputed from predictions therefore cannot be reproduced from this repository alone. The tables here are the values
the campaign wrote at run time.

## Local backup (not in Git)
`C:\Users\adlen\Documents\Codex\2026-12-22\UM-CLOSEOUT_backup\export_20261227T121221Z\`: `archives\` holds the seven
downloaded files, unchanged; `extracted\` holds the full compact tree, including arrays and checkpoints, and the frozen
manifests/checkpoints archive.
