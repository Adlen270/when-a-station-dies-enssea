# C0–C2 binary research artifacts

The five ZIP bundles contain all 195 listed files from the current checkpoint, including original PNG/PDF figures, machine-readable NumPy diagnostic arrays, the fold-local OD graph, executed notebook, and frozen code packages. The source code and readable result tables are tracked directly in the repository.

Once all five bundles are present, run from the repository root:

```sh
python artifacts/restore.py
```

The restoration script checks bundle SHA-256, per-file SHA-256, byte counts and safe relative paths. It refuses to overwrite a different existing file. Raw datasets and generated training caches are not included. See `data/README.md` for the separate processed archive.
