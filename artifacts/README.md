# Archived files of stages C0 to C2

**You do not need this folder to read the results.** It keeps the fingerprints of the binary files of the first stages.

| File | Role |
|---|---|
| [manifest.json](manifest.json) | Size and SHA-256 of 195 files grouped in five ZIP bundles |
| [restore.py](restore.py) | Puts the content of the bundles back in place after checking it |
| [closeout](closeout/) | Inventory and fingerprints of the backup of 27 December 2026 |

**The five ZIP bundles are not in Git**, and `restore.py` stops with a "file not found" error without them. 163 of the 195 files are tracked directly in this
repository. The others are binary arrays, compressed tables, one large interactive map and ZIP copies of code. Ask the project team for the bundles if you need them.

Once `C0-C2-artifacts-01.zip` and the four others are in this folder, run from the repository root:

```sh
python artifacts/restore.py
```

The bundles contain all 195 listed files of the checkpoint: original PNG and PDF figures, machine-readable NumPy diagnostic arrays, the
fold-local origin-destination graph, the executed notebook and the frozen code packages.

The script checks the SHA-256 of each bundle and of each file, the sizes, and that every path stays inside the repository. It refuses to
overwrite a different existing file. Raw datasets and generated training caches are not included. See [data/README.md](../data/README.md) for
the processed dataset.
