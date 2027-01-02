# UM-C1 run configuration

- Notebook: `notebooks/Urban_Mobility_Research.ipynb` (upload copy sha256/16 `5b36a5dc369229b8`)
- Package: `outputs/UM-C1_upload/c1_package.zip` sha256/16 `ca2a2e50b8aa98b4` (src/contract, src/research, src/viz/style.py, reference manifest, service-mask CSV, PACKAGE.json with per-file hashes)
- Parameters: RUN="all", FORCE=False, MAX_MINUTES=150; order A, B, E, C, D, F, G; then synthesis/archive.
- Inputs (Drive, no re-upload): `MyDrive/UM-C1-001/urban_mobility_1200.zip`, `validated_outages.csv` (9e176c89...), `candidate_outages.csv` (4bb3c884...).
- Cache: rebuilt once with `src.contract.build_cache.build`, hash-verified against the UM-C0-003 manifest (22 outputs), stored in `MyDrive/UM-C1-001/c1_cache` for resume.
- GPU gate: `torch.cuda.get_device_name(0)` must contain "L4" else SystemExit. TF32 disabled for numerical reproducibility. Seed 0.
- Code hashes (sha256/16): `src/research/__init__.py` c63555905b301ed7; `src/research/common.py` 0456655497de197d; `src/research/disruption.py` 8c423dc03ac35e29; `src/research/figs.py` 317dbf318c0e137c; `src/research/multitask.py` db7291ffc50ef703; `src/research/predictability.py` e5476fe190e8cd13; `src/research/regime.py` e84d1539a8bc0158; `src/research/representation.py` 9296767d83cb5d21; `src/research/run_c1.py` a6f74486bfb72b74; `src/research/setup.py` 47979853084ea366; `src/research/spatial.py` fdf8cf2d3dbc6dd8; `src/research/synthesis.py` aaa519517371000d; `src/research/temporal.py` 3b3e297d094eb5b4
