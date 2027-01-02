"""Locate and verify the existing C3, C3B, C4, C4.5, C4.6, C4.7 and C5 artifacts on Drive (read-only).

C3 may live in MyDrive/UM-C1-001/UM-C3 (actual root) or MyDrive/UM-C3; every stage is searched under both MyDrive and
MyDrive/UM-C1-001. Required for the campaign: C3 targets + B02/B05/B09 OOF (manifest SHA-256 verified) + B09 F4 checkpoints,
and the C5 principal jobs (done.json, final_model.pt, OOF predictions). Missing required artifacts stop the dependent stage;
nothing is regenerated silently. Reference stages (C3B, C4-C4.7) are inventoried by report presence and hash only.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

BASES = ("/content/drive/MyDrive/UM-C1-001", "/content/drive/MyDrive")             # search order: verified location first
STAGE_DIRS = {"C3": ("UM-C3",), "C3B": ("UM-C3B",), "C4": ("UM-C4",), "C45": ("UM-C45",), "C46": ("UM-C46",), "C47": ("UM-C47",),
              "C5": ("UM-C5",)}
MARKER = {"C3": "jobs", "C5": "jobs", "C3B": "jobs", "C4": "report", "C45": "report", "C46": "report", "C47": "report"}


def sha256(p, n=None):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest() if n is None else h.hexdigest()[:n]


BASES_PREF = ("/content/drive/MyDrive/UM-C1-001", "/content/drive/MyDrive")      # verified C3 location first (review 7)


def _complete(stage, root):
    """Minimal completeness of a candidate root (required files exist)."""
    r = Path(root)
    if stage == "C3":
        return ((r / "predictions" / "MANIFEST.csv").exists()
                and all((r / "targets" / f"{f}_{t}.npz").exists() for f in C.FOLDS for t in C.TASKS)
                and all((r / "jobs" / "B09" / t / "F4_s0" / "final_model.pt").exists() for t in C.TASKS))
    if stage == "C5":
        return all((r / "jobs" / m / t / f"{f}_s0" / x).exists() for m in ("A1", "A2", "A3") for t in C.TASKS for f in C.FOLDS
                   for x in ("done.json", "final_model.pt"))
    return (r / MARKER[stage]).is_dir()


def candidates(stage, explicit=None, bases=BASES_PREF):
    return ([explicit] if explicit else []) + [str(Path(b) / d) for b in bases for d in STAGE_DIRS[stage]]


def locate(stage, explicit=None, bases=BASES_PREF):
    """First candidate (explicit, then MyDrive/UM-C1-001/<dir>, then MyDrive/<dir>) whose inventory is complete; for C3/C5 an
    incomplete or stale sibling is never chosen over a complete one."""
    found = [c for c in candidates(stage, explicit, bases) if c and (Path(c) / MARKER[stage]).is_dir()]
    for c in found:
        if stage not in ("C3", "C5") or _complete(stage, c):
            return Path(c)
    return None


def located(stage, explicit=None, bases=BASES_PREF):
    """All candidate roots with existence/completeness (reported in the preflight)."""
    return [dict(stage=stage, candidate=c, exists=bool(c and (Path(c) / MARKER[stage]).is_dir()),
                 complete=bool(c and (Path(c) / MARKER[stage]).is_dir() and _complete(stage, c))) for c in candidates(stage, explicit, bases)]


def _manifest(root):
    p = Path(root) / "predictions" / "MANIFEST.csv"
    return pd.read_csv(p) if p.exists() else None


def verify_oof(root, mid, fold, task, man, check_sha=True):
    p = Path(root) / "predictions" / mid / f"{fold}_{task}_s0.npz"
    if not p.exists():
        return dict(ok=False, reason="missing", path=str(p))
    rec = dict(path=str(p), bytes=p.stat().st_size)
    if check_sha and man is not None:
        r = man[man.path == f"predictions/{mid}/{fold}_{task}_s0.npz"]
        sha = sha256(p)
        rec.update(sha256=sha, manifest_match=bool(len(r) and r.sha256.iloc[-1] == sha))
        if not rec["manifest_match"]:
            return dict(rec, ok=False, reason="sha256 differs from MANIFEST")
    return dict(rec, ok=True)


def inventory(S, out, log=print, check_sha=True):
    """Returns (roots, rows, problems). rows: one per checked artifact (written to preflight/artifact_inventory.csv)."""
    roots = {k: locate(k, S.get(f"{k.lower()}_dir")) for k in STAGE_DIRS}
    rows, problems = [], []
    for k in ("C3", "C5"):
        for c in located(k, S.get(f"{k.lower()}_dir")):
            rows.append(dict(stage=k, artifact="candidate_root", path=c["candidate"], ok=c["complete"], required=False,
                             reason=None if c["complete"] else ("incomplete" if c["exists"] else "absent")))
    for k, r in roots.items():
        rows.append(dict(stage=k, artifact="root", path=str(r), ok=r is not None, required=k in ("C3", "C5")))
        if r is None and k in ("C3", "C5"):
            problems.append(f"{k} artifact root not found (complete inventory) under {BASES_PREF}")
    c3, c5 = roots["C3"], roots["C5"]
    if c3 is not None:
        man = _manifest(c3)
        rows.append(dict(stage="C3", artifact="predictions/MANIFEST.csv", path=str(c3), ok=man is not None, required=True))
        for fold in C.FOLDS:
            for task in C.TASKS:
                t = c3 / "targets" / f"{fold}_{task}.npz"
                rows.append(dict(stage="C3", artifact=f"targets/{fold}_{task}", path=str(t), ok=t.exists(), required=True,
                                 sha256=sha256(t, 16) if t.exists() else None))
                for mid in (("B02", "B05", "B09") if task != "status" else ("B02", "B05", "B09")):
                    v = verify_oof(c3, mid, fold, task, man, check_sha)
                    rows.append(dict(stage="C3", artifact=f"oof/{mid}/{fold}_{task}", path=v["path"], ok=v["ok"], required=True,
                                     reason=v.get("reason"), sha256=(v.get("sha256") or "")[:16]))
                ck = c3 / "jobs" / "B09" / task / f"{fold}_s0" / "final_model.pt"
                rows.append(dict(stage="C3", artifact=f"ckpt/B09/{fold}_{task}", path=str(ck), ok=ck.exists(), required=fold == "F4",
                                 sha256=sha256(ck, 16) if ck.exists() else None))
    if c5 is not None:
        man = _manifest(c5)
        for mid in ("A1", "A2", "A3"):
            for fold in C.FOLDS:
                for task in C.TASKS:
                    jd = c5 / "jobs" / mid / task / f"{fold}_s0"
                    dj = jd / "done.json"
                    ck = jd / "final_model.pt"
                    d = json.loads(dj.read_text(encoding="utf-8")) if dj.exists() else {}
                    ok = dj.exists() and ck.exists() and d.get("c5_code_hash") == C.FROZEN["C5"]
                    rows.append(dict(stage="C5", artifact=f"job/{mid}/{fold}_{task}", path=str(jd), ok=ok, required=True,
                                     reason=None if ok else ("missing done.json" if not dj.exists() else "missing final_model.pt"
                                                             if not ck.exists() else f"code hash {d.get('c5_code_hash')}"),
                                     sha256=sha256(ck, 16) if ck.exists() else None, key=d.get("key"), best_epoch=d.get("best_epoch"),
                                     seconds=d.get("seconds")))
                    v = verify_oof(c5, mid, fold, task, man, check_sha)
                    rows.append(dict(stage="C5", artifact=f"oof/{mid}/{fold}_{task}", path=v["path"], ok=v["ok"], required=True,
                                     reason=v.get("reason"), sha256=(v.get("sha256") or "")[:16]))
    for k in ("C3B", "C4", "C45", "C46", "C47"):
        r = roots[k]
        if r is None:
            continue
        for f in sorted((r / "report").glob("*.md"))[:5] + sorted((r / "report").glob("*.csv"))[:20]:
            rows.append(dict(stage=k, artifact=f"report/{f.name}", path=str(f), ok=True, required=False, sha256=sha256(f, 16)))
    df = pd.DataFrame(rows)
    out = Path(out); (out / "preflight").mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "preflight" / "artifact_inventory.csv", index=False)
    bad = df[(df.required.astype(bool)) & (~df.ok.astype(bool))]
    problems += [f"{r.stage} {r.artifact}: {r.reason or 'missing'}" for r in bad.itertuples()]
    log(f"artifacts: C3 {c3}; C5 {c5}; " + ", ".join(f"{k} {'found' if roots[k] else 'absent'}" for k in ("C3B", "C4", "C45", "C46", "C47"))
        + f"; {len(df)} entries, {len(bad)} required missing/invalid")
    return roots, df, problems


def load_ckpt(path, device):
    import torch
    return torch.load(path, map_location=device, weights_only=True)


def oof(root, mid, fold, task):
    z = np.load(Path(root) / "predictions" / mid / f"{fold}_{task}_s0.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}
