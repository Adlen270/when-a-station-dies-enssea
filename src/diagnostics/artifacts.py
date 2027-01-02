"""Read-only audit of the C3 and C3B Drive artifacts and a verified, keyed loader of out-of-fold predictions.

Integrity policy:
  * CRITICAL (stop): targets or C0 population masks differ between the C3 and C3B copies of the same (fold, task);
    a prediction file whose origins differ from its target file.
  * NON-CRITICAL (model excluded, recorded): missing / interrupted job, missing prediction file, SHA-256 mismatch with the
    job-generated manifest, wrong shape, non-finite or invalid values inside the evaluation population, recorded metric not
    reproduced from the stored predictions.
"""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..contract import metrics as M
from . import config as C


class Critical(SystemExit):
    pass


def jload(p, d=None):
    p = Path(p)
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else d
    except Exception:
        return d


def find_dir(explicit, candidates):
    for c in ([explicit] if explicit else []) + list(candidates):
        if c and (Path(c) / "jobs").is_dir():
            return Path(c)
    return None


class Artifacts:
    def __init__(s, settings, log=print):
        s.S, s.log = settings, log
        s.roots = {"C3": find_dir(settings.get("c3_dir"), C.C3_CANDIDATES), "C3B": find_dir(settings.get("c3b_dir"), C.C3B_CANDIDATES)}
        s.manifest = {}
        for k, r in s.roots.items():
            mp = r / "predictions" / "MANIFEST.csv" if r else None
            if mp is not None and mp.exists():
                m = pd.read_csv(mp)
                s.manifest[k] = {row.path: row.sha256 for row in m.itertuples()}
        s.rows, s.failures, s.verified = [], [], {}

    # ------------------------------------------------------------------ audit
    def audit(s):
        rows = []
        for src, root in s.roots.items():
            if root is None:
                continue
            for jd in sorted(root.glob("jobs/*/*/*_s*")):
                mid, task, fs = jd.parts[-3], jd.parts[-2], jd.name
                done, fail, stop, conf = (jload(jd / f) for f in ("done.json", "failed.json", "stopped.json", "config.json"))
                state = "done" if done else "failed" if fail else "budget_stop" if stop else (
                    "interrupted" if (jd / "ckpt").is_dir() and any((jd / "ckpt").glob("*.pt")) else "started")
                pf = (done or {}).get("prediction_file")
                rows.append(dict(source=src, model=mid, task=task, fold=fs.split("_")[0], seed=int(fs.split("_s")[-1]), state=state,
                                 code_hash=(conf or {}).get("code_hash"), epoch_cap=(done or {}).get("epoch_cap"),
                                 best_epoch=(done or {}).get("best_epoch", (done or {}).get("selected_epoch")),
                                 stop_reason=(done or {}).get("stop_reason"), protocol=(done or {}).get("protocol", "refit" if src == "C3" else None),
                                 prediction_file=pf, prediction_exists=bool(pf and (root / pf).exists()),
                                 final_model=(jd / "final_model.pt").exists(), inner_best=(jd / "ckpt" / "inner_best.pt").exists(),
                                 seconds=(done or fail or stop or {}).get("seconds"), job_dir=str(jd)))
        s.rows = rows
        df = pd.DataFrame(rows)
        led = {k: jload(r / "ledger.json", dict(entries=[])) for k, r in s.roots.items() if r}
        summ = dict(roots={k: str(v) if v else None for k, v in s.roots.items()}, jobs=len(df),
                    ledger_gpu_hours={k: round(sum(e["seconds"] for e in v["entries"]) / 3600, 3) for k, v in led.items()})
        if len(df):
            summ["by_source_state"] = {f"{a}/{b}": int(n) for (a, b), n in df.groupby(["source", "state"]).size().items()}
            d3 = df[(df.source == "C3") & (df.state == "done")]
            summ["c3_done_by_model"] = d3.groupby("model").size().to_dict()
            db = df[df.source == "C3B"]
            summ["c3b"] = dict(done=db[db.state == "done"].groupby("model").size().to_dict(),
                               folds=sorted(db.fold.unique().tolist()), tasks=sorted(db.task.unique().tolist()),
                               epoch_caps=sorted({int(x) for x in db.epoch_cap.dropna()}),
                               claim_6_graph_2_controls=bool(((db.state == "done") & db.model.isin(["B13", "B14", "B15"])).sum() == 6
                                                             and ((db.state == "done") & (db.model == "B09NR")).sum() == 2))
            summ["c3_code_hashes"] = sorted({str(x) for x in df[df.source == "C3"].code_hash.dropna()})
            summ["c3_code_hash_matches_package3"] = summ["c3_code_hashes"] == [C.C3_CODE_HASH] or not summ["c3_code_hashes"]
        return df, summ

    def available(s, task, fold, models):
        out = {}
        for r in s.rows:
            if r["state"] == "done" and r["task"] == task and r["fold"] == fold and r["model"] in models and r["prediction_exists"]:
                out[r["model"]] = (r["source"], s.roots[r["source"]] / r["prediction_file"], Path(r["job_dir"]))
        return out

    # ------------------------------------------------------------------ verified loading
    def _read(s, src, root, rel):
        b = (root / rel).read_bytes()
        ok = None
        if s.S.get("verify_hashes", True) and src in s.manifest:
            exp = s.manifest[src].get(rel)
            ok = (hashlib.sha256(b).hexdigest() == exp) if exp else None
        return np.load(io.BytesIO(b), allow_pickle=False), ok

    def targets(s, fold, task):
        got = {}
        for src, root in s.roots.items():
            if root is not None and (root / "targets" / f"{fold}_{task}.npz").exists():
                z = np.load(root / "targets" / f"{fold}_{task}.npz", allow_pickle=False)
                shp = tuple(z["shape"].tolist())
                masks = {k: np.unpackbits(z[f"mask_{k}"])[:int(np.prod(shp))].reshape(shp).astype(bool) for k in z["populations"].tolist()}
                got[src] = dict(origins=z["origins"], y=z["y"], masks=masks)
        if not got:
            return None
        if len(got) == 2:                                                  # identical populations required across C3 / C3B
            a, b = got["C3"], got["C3B"]
            same = (np.array_equal(a["origins"], b["origins"]) and np.array_equal(a["y"], b["y"])
                    and set(a["masks"]) == set(b["masks"]) and all(np.array_equal(a["masks"][k], b["masks"][k]) for k in a["masks"]))
            if not same:
                raise Critical(f"STOP: C3 and C3B targets/population masks differ for {fold}/{task}")
        return got.get("C3") or got["C3B"]

    def load(s, fold, task, models):
        """Keyed arrays for (fold, task): origins, y, masks, preds {model: float32 array} (only verified models)."""
        t = s.targets(fold, task)
        if t is None:
            return None
        preds = {}
        mk = t["masks"]["full"]
        for mid, (src, path, jd) in s.available(task, fold, models).items():
            rel = path.relative_to(s.roots[src]).as_posix()
            why = None
            try:
                z, ok = s._read(src, s.roots[src], rel)
                if ok is False:
                    why = "sha256 differs from manifest"
                elif not np.array_equal(z["origins"], t["origins"]):
                    raise Critical(f"STOP: prediction origins of {src}/{mid}/{fold}/{task} differ from the target file")
                else:
                    v = z["values"].astype(np.float32)
                    exp_shape = t["y"].shape + ((3,) if task == "status" else ())
                    if v.shape != exp_shape:
                        why = f"shape {v.shape} != {exp_shape}"
                    elif task == "status":
                        bad = ~np.isfinite(v).all(-1) | (np.abs(v.sum(-1) - 1) > 1e-3) | (v < 0).any(-1)
                        why = f"{int((bad & mk).sum())} invalid probability rows in the population" if (bad & mk).any() else None
                    else:
                        bad = ~np.isfinite(v) | (v < 0)
                        why = f"{int((bad & mk).sum())} invalid counts in the population" if (bad & mk).any() else None
                    if why is None:
                        why = s._reproduce(mid, task, fold, jd, v, t)
                    if why is None:
                        preds[mid] = v
            except Critical:
                raise
            except Exception as e:                                         # unreadable file etc.: exclude, keep going
                why = f"unreadable: {e!r}"[:200]
            s.verified[(src, mid, fold, task)] = why or "ok"
            if why:
                s.failures.append(dict(source=src, model=mid, fold=fold, task=task, reason=why))
                s.log(f"    excluded {src}/{mid}/{fold}/{task}: {why}")
        return dict(origins=t["origins"], y=t["y"], masks=t["masks"], preds=preds, fold=fold, task=task)

    def _reproduce(s, mid, task, fold, jd, v, t):
        """The recorded full-population metric must be reproduced from the stored predictions."""
        p = jd / "metrics.csv"
        if not p.exists():
            return None
        m = pd.read_csv(p)
        key = "brier" if task == "status" else "mae"
        rec = m[(m.population == "full") & (m.metric == key)].set_index("horizon").value
        for hi, h in enumerate(C.H):
            if h not in rec.index:
                continue
            mk = t["masks"]["full"][:, hi]
            if task == "status":
                val = M.brier(t["y"][:, hi], v[:, hi], mk & (t["y"][:, hi] >= 0))
            else:
                val = M.mae(t["y"][:, hi].astype(np.float32), v[:, hi], mk)
            if not np.isclose(val, rec[h], rtol=2e-4, atol=1e-6):
                return f"recorded {key} h{h} {rec[h]:.6g} not reproduced ({val:.6g})"
        return None
