"""Standardised comparison inventory from existing per-fold evidence (no recomputation of any model).

scores  : one row per (family, candidate, task, horizon, population, fold, metric) with value, coverage n, provenance.
stats   : C3 day-level C2 sufficient statistics {(task, h, model, fold): (n_days, k)} (reg: n, sum|e|, sum e^2, sum|y|, dev;
          cls: confusion (9), sum log loss, sum Brier, n).
fold_ci : per-fold relative-gain CI reported by C4 probes {(family, task, h, candidate, fold): (lo, hi)} (vs the family control).
units   : comparison units (family, candidate, control, task, horizon, population) used by every analysis.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

LOWER = {"mae": True, "rmse": True, "log_loss": True, "brier": True, "poisson_deviance": True, "wape": True, "macro_f1": False}
C3_MODELS = ("B01", "B02", "B03", "B04", "B05", "B06", "B09")


class Critical(Exception):
    pass


def sha16(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


class Evidence:
    def __init__(s, root, c45_dir=None, log=print):
        s.root, s.log = Path(root), log
        s.rows, s.stats, s.fold_ci, s.prov, s.missing = [], {}, {}, {}, list(C.MISSING)
        s.c45_dir = Path(c45_dir) if c45_dir else None

    # ------------------------------------------------------------------ helpers
    def _read(s, rel):
        p = s.root / rel
        if not p.exists():
            s.missing.append(dict(source=rel, reason="file not found in the evidence snapshot")); return None
        s.prov[rel] = sha16(p)
        return pd.read_csv(p)

    def _add(s, family, cand, task, h, pop, fold, metric, value, n=np.nan, prov="", seed=0, note=""):
        s.rows.append(dict(family=family, candidate=str(cand), task=task, horizon=int(h), population=pop, fold=str(fold), seed=seed,
                           metric=metric, value=float(value) if value is not None else np.nan, n=float(n), provenance=prov, note=note))

    # ------------------------------------------------------------------ sources
    def c3(s):
        jobs = s.root / "results/UM-C3/jobs"
        if not jobs.exists():
            s.missing.append(dict(source="results/UM-C3/jobs", reason="C3 job directory absent")); return
        for mid in C3_MODELS:
            for task in C.TASKS:
                for fold in C.FOLDS:
                    jd = jobs / mid / task / f"{fold}_s0"
                    if not (jd / "metrics.csv").exists() or not (jd / "done.json").exists():
                        s.missing.append(dict(source=f"C3 {mid} {task} {fold}", reason="job not completed")); continue
                    rel = jd.relative_to(s.root).as_posix()
                    m = pd.read_csv(jd / "metrics.csv"); s.prov[rel + "/metrics.csv"] = sha16(jd / "metrics.csv")
                    m = m[m.population == "full"]
                    keep = ("mae", "rmse", "poisson_deviance", "wape") if task != "status" else ("macro_f1", "log_loss", "brier")
                    nn = m[m.metric == "n"].set_index("horizon").value
                    for r in m[m.metric.isin(keep)].itertuples():
                        s._add("C3_baselines", mid, task, r.horizon, "full", fold, r.metric, r.value, nn.get(r.horizon, np.nan), rel)
                    ex = jd / "eval_extras.npz"
                    if ex.exists():
                        s.prov[rel + "/eval_extras.npz"] = sha16(ex)
                        z = np.load(ex)
                        for h in C.H:
                            k = f"boot_full_h{h}"
                            if k in z.files:
                                s.stats[(task, h, mid, fold)] = np.asarray(z[k], np.float64)

    def c4(s):
        base = "results/UM-C4/investigations/"
        d = s._read(base + "B/direct_representation_probes.csv")
        if d is not None:
            for r in d.itertuples():
                s._add("C4_representation", r.representation, r.task, r.horizon, "all", r.fold, "mae", r.mae, prov=base + "B/direct_representation_probes.csv")
                if r.representation != "base":
                    s.fold_ci[("C4_representation", r.task, r.horizon, r.representation, r.fold)] = (r.mae_ci_lo, r.mae_ci_hi)
        d = s._read(base + "B/residual_correction_probes.csv")
        if d is not None:
            for (f, t, h), g in d.groupby(["fold", "task", "horizon"]):
                s._add("C4_residual_correction", "base", t, h, "all", f, "mae", g.base_mae.iloc[0], prov=base + "B/residual_correction_probes.csv")
            for r in d.itertuples():
                s._add("C4_residual_correction", r.group, r.task, r.horizon, "all", r.fold, "mae", r.mae, prov=base + "B/residual_correction_probes.csv")
                s.fold_ci[("C4_residual_correction", r.task, r.horizon, r.group, r.fold)] = (r.mae_ci_lo, r.mae_ci_hi)
        d = s._read(base + "C/incremental_graph_information.csv")
        if d is not None:
            for r in d.itertuples():
                name = "own" if r.graph == "own_only" else r.graph
                s._add("C4_graph", name, r.task, r.horizon, "all", r.fold, "mae", r.mae, prov=base + "C/incremental_graph_information.csv")
                if name != "own":
                    s.fold_ci[("C4_graph", r.task, r.horizon, name, r.fold)] = (r.inc_ci_lo, r.inc_ci_hi)
        d = s._read(base + "A/oracle_and_ensembles.csv")
        if d is not None:
            d = d[~d.method.str.contains("oracle")]
            for (f, t, h), g in d.groupby(["fold", "task", "horizon"]):
                r0 = g.iloc[0]
                s._add("C4_ensembles", "B09", t, h, "all", f, "mae", r0.mae / (1 - r0.rel_gain_vs_B09), prov=base + "A/oracle_and_ensembles.csv",
                       note="derived from the reported gain")
            for r in d.itertuples():
                s._add("C4_ensembles", r.method, r.task, r.horizon, "all", r.fold, "mae", r.mae, prov=base + "A/oracle_and_ensembles.csv")
                s.fold_ci[("C4_ensembles", r.task, r.horizon, r.method, r.fold)] = (r.ci_lo, r.ci_hi)
        d = s._read(base + "F/regime_gating.csv")
        if d is not None:
            for (f, t, h), g in d.groupby(["fold", "task", "horizon"]):
                s._add("C4_regime_gating", "B09", t, h, "all", f, "mae", 1.0, prov=base + "F/regime_gating.csv", note="normalised: B09 = 1")
            for r in d.itertuples():
                s._add("C4_regime_gating", r.gating, r.task, r.horizon, "all", r.fold, "mae", 1 - r.rel_mae_gain_vs_B09, prov=base + "F/regime_gating.csv",
                       note="normalised by B09 (relative gain only)")
                s.fold_ci[("C4_regime_gating", r.task, r.horizon, r.gating, r.fold)] = (r.ci_lo, r.ci_hi)
        d = s._read(base + "E/usefulness_probes.csv")
        if d is not None:
            d = d[d.direction.str.endswith("status")]
            for (f, h), g in d.groupby(["fold", "horizon"]):
                s._add("C4_status_usefulness", "base", "status", h, "all", f, "log_loss", g.base_logloss.iloc[0], prov=base + "E/usefulness_probes.csv")
            for r in d.itertuples():
                s._add("C4_status_usefulness", r.group, "status", r.horizon, "all", r.fold, "log_loss", r.logloss, prov=base + "E/usefulness_probes.csv")
                s.fold_ci[("C4_status_usefulness", "status", r.horizon, r.group, r.fold)] = (r.ci_lo, r.ci_hi)

    def c46(s):
        base = "results/UM-C46/investigations/"
        d = s._read(base + "C/population_metrics.csv")
        if d is not None:
            for r in d.itertuples():
                for m in ("mae", "rmse"):
                    s._add("C46_temporal", r.predictor, r.task, r.horizon, r.subgroup, r.fold, m, getattr(r, m), r.cells, base + "C/population_metrics.csv")
        d = s._read(base + "A/population_metrics.csv")
        if d is not None:
            d = d[~d.method.str.contains("oracle")]
            for r in d.itertuples():
                ms = ("macro_f1", "log_loss", "brier") if r.task == "status" else ("mae", "rmse")
                for m in ms:
                    s._add("C46_fusion", r.method, r.task, r.horizon, "all", r.fold, m, getattr(r, m), r.cells, base + "A/population_metrics.csv")
        d = s._read(base + "B/population_metrics.csv")
        if d is not None:
            for r in d.itertuples():
                for m in ("mae", "rmse"):
                    s._add("C46_residual", r.model, r.task, r.horizon, r.subgroup, r.fold, m, getattr(r, m), r.cells, base + "B/population_metrics.csv")

    def c45(s):
        p = s.c45_dir / "investigations/C/probe_metrics.csv" if s.c45_dir else None
        if p is None or not p.exists():
            s.missing.append(dict(source="C4.5-C probe_metrics.csv", reason="not available (Drive archive not present)")); return
        d = pd.read_csv(p); s.prov[str(p)] = sha16(p)
        d = d[d.population == "all"]
        for r in d.itertuples():
            for m in ("mae", "rmse"):
                s._add("C45_representation", r.representation, r.task, r.horizon, "all", r.fold, m, getattr(r, m), r.n, str(p))

    def build(s):
        s.c3(); s.c4(); s.c45(); s.c46()
        S = pd.DataFrame(s.rows)
        if not len(S):
            raise Critical("STOP: no comparable per-fold evidence found")
        bad = S[~S.fold.isin(C.FOLDS)]
        if len(bad):
            raise Critical(f"STOP: evidence from rows outside the development folds: {sorted(bad.fold.unique())}")
        S["lower_is_better"] = S.metric.map(LOWER)
        s.scores = S
        s.units = make_units(S)
        return s


# ------------------------------------------------------------------ comparison units
def _pairs(family, cands):
    ctl = C.FAMILIES[family]["control"]
    if family == "C3_baselines":
        cs = sorted(cands)
        return [(b, a) for i, a in enumerate(cs) for b in cs[i + 1:]]              # candidate = later model ID
    if family == "C46_temporal":
        acc = [("R+D", "R"), ("R+W", "R"), ("R+Wm", "R"), ("R+P", "R"), ("R+D+W+Wm", "R+D"), ("R+D+W+Wm", "R+W"),
               ("R+D+W+Wm", "R+Wm"), ("R+P+D+W+Wm", "R+P")]
        return acc + [(c, "I") for c in ("R", "D", "W", "Wm", "P")]
    if family == "C46_fusion":
        return [("state", "strongest"), ("state", "equal"), ("state", "horizon_convex"), ("horizon_convex", "strongest"),
                ("calendar", "strongest"), ("state", "calendar")]
    if family == "C46_residual":
        g = [f"own+{x}" for x in ("geo", "od_out", "od_in")]
        return [(a, b) for a in g for b in ("uncorrected", "own", "own+network", "own+rand_deg", "own+rand_dist")] + \
               [("own", "uncorrected"), ("own+network", "own")]
    return [(c, ctl) for c in sorted(cands) if c != ctl]


def primary_population(family):
    return "full" if family == "C3_baselines" else "all"


def make_units(S):
    rows = []
    for (fam, task, h), g in S[S.population == S.family.map(primary_population)].groupby(["family", "task", "horizon"]):
        cands = set(g.candidate)
        mets = sorted(set(g.metric))
        for a, b in _pairs(fam, cands):
            if a not in cands or b not in cands:
                continue
            fa = set(g[g.candidate == a].fold); fb = set(g[g.candidate == b].fold)
            prim = [m for m in (("macro_f1",) if task == "status" else ("mae", "rmse")) if m in mets]
            if task == "status" and not prim and "log_loss" in mets:
                prim = ["log_loss"]
            rows.append(dict(unit=f"{fam}|{task}|h{h}|{a}|vs|{b}", family=fam, cls=C.FAMILIES[fam]["cls"], evidence=C.FAMILIES[fam]["evidence"],
                             candidate=a, control=b, task=task, horizon=int(h), population=primary_population(fam),
                             folds=",".join(sorted(fa & fb)), primary=",".join(prim),
                             safeguards=",".join(m for m in ("log_loss", "brier") if task == "status" and m in mets and "macro_f1" in prim),
                             joint="yes" if (task == "status" or set(prim) == {"mae", "rmse"}) else "MAE only",
                             cluster=f"{fam}|{task}"))
    return pd.DataFrame(rows)
