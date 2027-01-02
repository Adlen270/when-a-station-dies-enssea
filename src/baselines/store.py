"""Keyed out-of-fold prediction storage for C4 residual intelligence.

predictions/<model>/<fold>_<task>_s<seed>.npz : origins (n,), horizons (4,), station node_index (N,), values float16/float32
    (counts: expected trips (n,H,N); status: probabilities (n,H,N,3) in contract order empty, normal, full), meta JSON.
targets/<fold>_<task>.npz : origins, y (int16; -1 invalid status), C0 population masks (packed bits) incl. 'full' = valid mask.
Metrics are always computed from float32 predictions before storage; float16 storage has relative error <= 4.9e-4.
MANIFEST.csv lists every file with SHA-256, shape, dtype and job key.
"""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ..contract import spec
from . import config as C


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _atomic_savez(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return path


def save_targets(root, fold, task, origins, y, masks):
    p = Path(root) / "targets" / f"{fold}_{task}.npz"
    if p.exists():
        return p
    arr = dict(origins=np.asarray(origins, np.int64), horizons=np.asarray(C.H), y=np.asarray(y).astype(np.int16),
               shape=np.asarray(np.shape(y)), populations=np.asarray(list(masks)))
    for k, m in masks.items():
        arr[f"mask_{k}"] = np.packbits(np.asarray(m, bool))
    return _atomic_savez(p, **arr)


def save_oof(root, mid, fold, task, seed, origins, values, meta, dtype="float16"):
    p = Path(root) / "predictions" / mid / f"{fold}_{task}_s{seed}.npz"
    v = np.asarray(values, np.float32)
    _atomic_savez(p, origins=np.asarray(origins, np.int64), horizons=np.asarray(C.H), stations=np.arange(v.shape[2]),
                  values=v.astype(dtype), meta=json.dumps(dict(meta, dtype=dtype, classes=list(spec.STATUS_CLASSES) if task == "status" else None)))
    return p


def append_manifest(root, path, row):
    mp = Path(root) / "predictions" / "MANIFEST.csv"
    new = not mp.exists()
    row = dict(row, path=Path(path).relative_to(root).as_posix(), bytes=Path(path).stat().st_size, sha256=sha256(path))
    with open(mp, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def load_oof(root, mid, fold, task, seed=0):
    """Merged view for C4: dict(origins, horizons, values float32, y, masks{population: bool (n,H,N)}, meta)."""
    z = np.load(Path(root) / "predictions" / mid / f"{fold}_{task}_s{seed}.npz", allow_pickle=False)
    t = np.load(Path(root) / "targets" / f"{fold}_{task}.npz", allow_pickle=False)
    assert np.array_equal(z["origins"], t["origins"]), "prediction and target keys differ"
    shp = tuple(t["shape"].tolist())
    masks = {k: np.unpackbits(t[f"mask_{k}"])[:int(np.prod(shp))].reshape(shp).astype(bool) for k in t["populations"].tolist()}
    return dict(origins=z["origins"], horizons=z["horizons"], values=z["values"].astype(np.float32), y=t["y"], masks=masks,
                meta=json.loads(str(z["meta"])))
