"""UM-C2-D: keyed prediction storage and coverage enforcement.

One PredictionSet = one (model, seed, fold, task). Dense layout keyed by
  origin (sorted, unique UTC step) x horizon (spec.HORIZONS order) x station (node_index 0..N-1),
plus metadata (model, seed, fold, task, config hash, code hash) and the target-mask fingerprint it was scored on.
Flows: `pred` float32 (n_origins, H, N) expected counts. Status: `prob` float32 (n_origins, H, N, 3).
Evaluation populations are applied at scoring time from populations.py (identical for every model).
Saved as compressed .npz; long-format export (station_id, origin, horizon, task, fold, model, seed, value) on demand.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..contract import spec

META_KEYS = ("model", "seed", "fold", "task")


def mask_fingerprint(mask):
    return hashlib.sha256(np.packbits(np.asarray(mask, bool)).tobytes() + repr(np.shape(mask)).encode()).hexdigest()[:16]


class PredictionSet:
    def __init__(self, origins, values, meta, horizons=spec.HORIZONS, target_mask=None):
        self.origins = np.asarray(origins, np.int64)
        self.values = np.asarray(values, np.float32)
        self.meta = dict(meta)
        self.horizons = tuple(int(h) for h in horizons)
        self.target_mask = None if target_mask is None else np.asarray(target_mask, bool)

    # ---------------- validation ----------------
    def validate(self, expected_origins=None, n_stations=spec.N_STATIONS):
        errs = []
        miss = [k for k in META_KEYS if k not in self.meta]
        if miss:
            errs.append(f"missing metadata {miss}")
        o = self.origins
        if len(np.unique(o)) != len(o):
            errs.append(f"duplicated forecast keys: {len(o) - len(np.unique(o))} repeated origins")
        if np.any(np.diff(o) <= 0) and len(np.unique(o)) == len(o):
            errs.append("misordered forecast keys (origins not strictly increasing)")
        if expected_origins is not None:
            exp = np.asarray(expected_origins, np.int64)
            lack = np.setdiff1d(exp, o); extra = np.setdiff1d(o, exp)
            if len(lack):
                errs.append(f"missing forecast keys: {len(lack)} origins (first {lack[:3].tolist()})")
            if len(extra):
                errs.append(f"unexpected forecast keys: {len(extra)} origins")
        want = (len(o), len(self.horizons), n_stations) + ((3,) if self.meta.get("task") == "status" else ())
        if self.values.shape != want:
            errs.append(f"shape {self.values.shape} != expected {want}")
        if self.target_mask is not None:
            m = self.target_mask
            v = self.values if self.values.ndim == 3 else self.values.sum(-1)
            if m.shape != v.shape:
                errs.append("target mask shape mismatch")
            elif not np.all(np.isfinite(v[m])):
                errs.append(f"non-finite predictions on {int((~np.isfinite(v[m])).sum())} evaluated cells")
            if self.meta.get("task") == "status" and m.shape == v.shape:
                s = self.values[m].sum(-1)
                if len(s) and np.abs(s - 1).max() > 1e-3:
                    errs.append("status probabilities do not sum to 1")
        if errs:
            raise ValueError("; ".join(errs))
        return True

    # ---------------- I/O ----------------
    def save(self, path):
        path = Path(path)
        np.savez_compressed(path, origins=self.origins, values=self.values, horizons=np.array(self.horizons),
                            target_mask=np.packbits(self.target_mask) if self.target_mask is not None else np.array([]),
                            mask_shape=np.array(self.target_mask.shape if self.target_mask is not None else []),
                            meta=json.dumps(dict(self.meta, mask_fp=mask_fingerprint(self.target_mask) if self.target_mask is not None else None)))
        return path

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        shp = tuple(z["mask_shape"].tolist())
        tm = np.unpackbits(z["target_mask"])[:int(np.prod(shp))].reshape(shp).astype(bool) if len(shp) else None
        return cls(z["origins"], z["values"], meta, tuple(z["horizons"].tolist()), tm)

    def long_format(self, station_ids=None):
        import pandas as pd
        n, H, N = self.values.shape[:3]
        sid = np.arange(N) if station_ids is None else np.asarray(station_ids)
        oo, hh, ss = np.meshgrid(self.origins, self.horizons, sid, indexing="ij")
        df = pd.DataFrame(dict(station_id=ss.ravel(), origin=oo.ravel(), horizon=hh.ravel()))
        if self.values.ndim == 3:
            df["value"] = self.values.ravel()
        else:
            for c, nm in enumerate(spec.STATUS_CLASSES):
                df[f"p_{nm}"] = self.values[..., c].ravel()
        for k in META_KEYS:
            df[k] = self.meta[k]
        return df


def assert_comparable(a, b):
    """Two prediction sets can be compared only on identical keys and identical target masks."""
    errs = []
    for k in ("fold", "task"):
        if a.meta.get(k) != b.meta.get(k):
            errs.append(f"{k} differs ({a.meta.get(k)} vs {b.meta.get(k)})")
    if not np.array_equal(a.origins, b.origins):
        errs.append("origin keys differ")
    if a.horizons != b.horizons:
        errs.append("horizons differ")
    if a.values.shape[:3] != b.values.shape[:3]:
        errs.append("shapes differ")
    if (a.target_mask is None) != (b.target_mask is None) or (a.target_mask is not None and mask_fingerprint(a.target_mask) != mask_fingerprint(b.target_mask)):
        errs.append("target coverage differs (mask fingerprints)")
    if errs:
        raise ValueError("not comparable: " + "; ".join(errs))
    return True
