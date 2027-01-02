"""Pre-registered analyses and decisions of C5G, C5R and C6 (tables written to report/, decisions to decisions/).

A comparison is computed only when both sides exist on all four development folds (fewer -> 'not_evaluated (k/4 folds)');
classes follow stats.py (G5). Families (Bonferroni): C5G primary = graph variants vs own-history control per task; C5G secondary
= graph-specific variants vs both random controls; C5R = alternatives vs matched-lookback control per task; C6 = candidate vs C5
RASP-Net per task across the four horizons.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import stats as SS
from .ledger import jdump


def _fold_stats(r, st, uid_fn, name="stats.npz", sub="full", h=None):
    out, comm, ev = {}, {}, {}
    for f in r.CS["folds"]:
        z = r.load_unit_stats(st, uid_fn(f), name)
        if z is None:
            continue
        out[f] = SS.pooled_h(z, sub, h)
        comm[f] = sum(np.asarray(z[f"comm/full/h{x}"]) for x in (h or C.H))
        if f"ds/dis_reported_affected/h{C.H[0]}" in z:
            ev[f] = SS.pooled_h(z, "dis_reported_affected", h)
    return out, comm, ev


def _cmp(r, task, A, B, m, label, extra=None):
    sa, ca, ea = A
    sb, cb, eb = B
    folds = [f for f in r.CS["folds"] if f in sa and f in sb]
    row = dict(task=task, comparison=label, **(extra or {}))
    if len(folds) < len(r.CS["folds"]):
        return dict(row, **{"class": f"not_evaluated ({len(folds)}/{len(r.CS['folds'])} folds)"})
    try:
        res = SS.compare({f: sa[f] for f in folds}, {f: sb[f] for f in folds}, task, m_family=m,
                         comm_a=ca, comm_b=cb, event_a=ea or None, event_b=eb or None)
    except ValueError as e:
        return dict(row, **{"class": f"not_evaluated ({e})"})
    return dict(row, **res)


def _write(r, rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(r.out / "report" / name, index=False)
    return df


# ------------------------------------------------------------------ C5G
def c5g(r):
    st = "C5G"
    rows, sub_rows, pert_rows, probe_rows, corr_rows = [], [], [], [], []
    dec = {}
    for task in C.TASKS:
        kinds = C.GRAPHS if task != "status" else C.GRAPHS_STATUS
        U = {k: _fold_stats(r, st, lambda f, k=k: f"g2/{k}/{task}/{f}") for k in kinds}
        U["core"] = _fold_stats(r, st, lambda f: f"core/{task}/{f}")
        alt = [k for k in kinds if k != "self"]
        res = {}
        for k in alt + ["core"]:
            row = _cmp(r, task, U[k], U["self"], len(alt), f"{k} vs self", dict(family="C5G primary", A=k, B="self"))
            rows.append(row); res[(k, "self")] = row["class"]
        gspec = [k for k in C.GRAPH_SPECIFIC if k in kinds]
        ctrls = [x for x in C.GRAPH_CONTROLS if x != "self"]                     # random_deg, random_dist, network (all required)
        for k in gspec:
            for rr in ctrls:
                if rr not in kinds or not U[rr][0]:
                    res[(k, rr)] = "not_evaluated"; continue
                row = _cmp(r, task, U[k], U[rr], len(gspec) * len(ctrls), f"{k} vs {rr}", dict(family="C5G controls", A=k, B=rr))
                rows.append(row); res[(k, rr)] = row["class"]
            for h in C.H:                                                         # per horizon (secondary, horizon family)
                hs = lambda kk: _fold_stats(r, st, lambda f, kk=kk: f"g2/{kk}/{task}/{f}" if kk != "core" else f"core/{task}/{f}", h=(h,))
                row = _cmp(r, task, hs(k), hs("self"), len(alt) * len(C.H), f"{k} vs self (h={h})", dict(family="C5G per horizon", A=k, B="self", horizon=h))
                rows.append(row)
            for sg in C.G4_SUBGROUPS:                                             # G4 conditional usefulness
                if sg == "full":
                    continue
                a = _fold_stats(r, st, lambda f: f"g2/{k}/{task}/{f}", sub=sg)
                b = _fold_stats(r, st, lambda f: f"g2/self/{task}/{f}", sub=sg)
                sub_rows.append(_cmp(r, task, a, b, len(gspec) * (len(C.G4_SUBGROUPS) - 1), f"{k} vs self | {sg}", dict(A=k, B="self", subgroup=sg)))
        # G3 interventions on trained branches (frozen checkpoints)
        for gk in ("geo", "od"):
            for pk in C.PERTURB:
                a = _fold_stats(r, st, lambda f: f"g3/{task}/{f}", name=f"stats_{gk}_{pk}.npz")
                b = _fold_stats(r, st, lambda f: f"g2/{gk}/{task}/{f}")
                if a[0]:
                    pert_rows.append(_cmp(r, task, a, b, 2 * len(C.PERTURB), f"{gk} {pk} vs {gk} intact",
                                          dict(A=f"{gk}:{pk}", B=gk, kind="frozen-checkpoint intervention (not a retrained ablation)")))
        if task != "status":
            P = {p: _fold_stats(r, st, lambda f, p=p: f"g1/{p}/{task}/{f}") for p in C.PROBES}
            for p in C.PROBES[1:]:
                probe_rows.append(_cmp(r, task, P[p], P["own"], len(C.PROBES) - 1, f"probe {p} vs own", dict(A=p, B="own")))
            for k in range(1, C.PROBE["lags"] + 1):
                a = _fold_stats(r, st, lambda f: f"g1/geo/{task}/{f}", name=f"stats_droplag{k}.npz")
                if a[0]:
                    probe_rows.append(_cmp(r, task, a, P["geo"], C.PROBE["lags"], f"geo probe without neighbour lag {k} vs full geo probe",
                                           dict(A=f"geo-lag{k}", B="geo", kind="inference-only lag removal")))
            for k in ("geo", "od", "network", "core"):
                a = _fold_stats(r, st, lambda f: f"g4corr/{task}/{f}", name=f"stats_{k}.npz")
                b = _fold_stats(r, st, lambda f: f"g4corr/{task}/{f}", name="stats_self.npz")
                if a[0] and b[0]:
                    corr_rows.append(_cmp(r, task, a, b, 4, f"{k} vs self under station_missing20_3h (simulated)", dict(A=k, B="self")))
        ben = [k for k in gspec if all(res.get((k, c)) == "meaningfully_beneficial" for c in C.GRAPH_CONTROLS)]
        missing = sorted({c for k in gspec for c in C.GRAPH_CONTROLS if str(res.get((k, c)) or "not_evaluated").startswith("not_evaluated")})
        evals = [res.get((k, "self")) for k in gspec]
        if ben:
            cls = "meaningfully_beneficial"
        elif evals and all(e == "practically_equivalent" for e in evals) and not missing:
            cls = "practically_equivalent"                                         # equivalence criterion, never absence of a win
        elif evals and all(e == "meaningfully_harmful" for e in evals):
            cls = "meaningfully_harmful"
        else:
            cls = "inconclusive"
        sub_ben = sorted({x["A"] + "|" + x["subgroup"] for x in sub_rows if x["task"] == task and x.get("class") == "meaningfully_beneficial"})
        dec[task] = dict(graph_necessity=cls, beneficial_graphs=ben, vs_self={k: res.get((k, "self")) for k in alt + ["core"]},
                         subgroup_only_benefits=sub_ben if cls != "meaningfully_beneficial" else [],
                         controls={k: {c: res.get((k, c)) for c in C.GRAPH_CONTROLS} for k in gspec}, missing_controls=missing,
                         rule="beneficial only if a graph-specific branch beats the own-history branch AND both matched random controls AND "
                              "network pooling (MAE and RMSE / macro-F1); a missing control comparison -> inconclusive; equivalence only by "
                              "the equivalence criterion",
                         scope="frozen RASP-Net core + residual branch, this network and period; not a universal claim about spatial dependence")
    _write(r, rows, "c5g_comparisons.csv"); _write(r, sub_rows, "c5g_subgroups.csv"); _write(r, pert_rows, "c5g_interventions.csv")
    _write(r, probe_rows, "c5g_probes.csv"); _write(r, corr_rows, "c5g_corruption.csv")
    jdump(dec, r.out / "decisions" / "c5g_decision.json")
    return dec


# ------------------------------------------------------------------ C5R
def c5r(r, promo):
    st = "C5R"
    rows, sub_rows, inc_rows = [], [], []
    reps = ["R0L"] + promo.get("promoted", []) + (["R9"] if promo.get("hybrid") else [])
    m = max(1, len(reps))
    dec = {}
    for task in C.FLOW_TASKS:
        U = lambda rep, name="stats.npz", sub="full": _fold_stats(r, st, lambda f: f"rep/{rep}/{task}/{f}", name=name, sub=sub)
        out = {}
        for rep in reps:
            ctrl = "R0" if rep == "R0L" else (promo["hybrid"][0] if rep == "R9" else C.REP_CONTROL[rep])
            lab = "lookback 672 vs 96 (raw)" if rep == "R0L" else f"{rep} vs {ctrl}"
            row = _cmp(r, task, U(rep), U(ctrl), m, lab, dict(family="C5R", A=rep, B=ctrl,
                                                              status="selection-conditioned / exploratory" if rep not in ("R0", "R0L") else "registered control"))
            rows.append(row); out[rep] = row["class"]
            for sc in C.CORRUPT_EVAL[1:]:
                rows.append(_cmp(r, task, U(rep, f"stats_{sc}.npz"), U(ctrl, f"stats_{sc}.npz"), m * 2, f"{lab} | {sc} (simulated)",
                                 dict(family="C5R corrupted", A=rep, B=ctrl, scenario=sc)))
            for sg in ("target_transition", "local_history_missing", "activity_low", "activity_high", "rush", "origin_empty_or_full"):
                sub_rows.append(_cmp(r, task, U(rep, sub=sg), U(ctrl, sub=sg), m * 6, f"{lab} | {sg}", dict(A=rep, B=ctrl, subgroup=sg)))
        if promo.get("promoted"):
            best = promo["promoted"][0]; ctrl = C.REP_CONTROL[best]
            a = _fold_stats(r, st, lambda f: f"inc/{best}/{task}/{f}"); b = _fold_stats(r, st, lambda f: f"inc/{ctrl}/{task}/{f}")
            row = _cmp(r, task, a, b, 1, f"{best} branch vs {ctrl} branch on frozen RASP-Net", dict(A=best, B=ctrl, family="C5R incremental"))
            inc_rows.append(row); out["incremental"] = row["class"]
        dec[task] = out
    supported = [rep for rep in reps if rep != "R0L" and any(dec[t].get(rep) == "meaningfully_beneficial" for t in C.FLOW_TASKS)
                 and not any(dec[t].get(rep) == "meaningfully_harmful" for t in C.FLOW_TASKS)]
    dec["supported_representations"] = supported
    dec["interpretation"] = (f"promotion used the {C.SCREEN['fold']} inner holdout; F1-F4 comparisons of promoted representations are "
                             "selection-conditioned / exploratory, not independent confirmation (controls R0/R0L are registered)")
    dec["incremental_supported"] = bool(promo.get("promoted")) and any(dec[t].get("incremental") == "meaningfully_beneficial" for t in C.FLOW_TASKS) \
        and not any(dec[t].get("incremental") == "meaningfully_harmful" for t in C.FLOW_TASKS)
    _write(r, rows, "c5r_comparisons.csv"); _write(r, sub_rows, "c5r_subgroups.csv"); _write(r, inc_rows, "c5r_incremental.csv")
    jdump(dec, r.out / "decisions" / "c5r_decision.json")
    return dec


# ------------------------------------------------------------------ C6-A component choice (pre-registered)
def c6a_component(r):
    g = json.loads((r.out / "decisions" / "c5g_decision.json").read_text()) if (r.out / "decisions" / "c5g_decision.json").exists() else {}
    q = json.loads((r.out / "decisions" / "c5r_decision.json").read_text()) if (r.out / "decisions" / "c5r_decision.json").exists() else {}
    cands = []
    for k in C.GRAPH_SPECIFIC:
        tasks = [t for t in C.FLOW_TASKS if k in g.get(t, {}).get("beneficial_graphs", [])]
        harm = [t for t in C.FLOW_TASKS if g.get(t, {}).get("vs_self", {}).get(k) == "meaningfully_harmful"]
        if tasks and not harm and k != "adaptive":
            cands.append(k)
    if cands:
        return dict(mid=f"A3G-{cands[0]}", reason=f"C5G: {cands[0]} beneficial vs own-history and random controls", candidates=cands)
    if q.get("incremental_supported"):
        prom = json.loads((r.out / "decisions" / "c5r_promotion.json").read_text())
        return dict(mid=f"A3R-{prom['promoted'][0]}", reason="C5R: representation branch beneficial on the frozen RASP-Net core")
    return dict(mid=None, reason="no graph or representation component met the pre-registered C5G/C5R support rule")


# ------------------------------------------------------------------ C6 acceptance + robustness + seeds
def _job_days(root, mid, task, fold, seed=0):
    p = Path(root) / "jobs" / mid / task / f"{fold}_s{seed}" / "eval_extras.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return {h: z[f"boot_full_h{h}"] for h in C.H if f"boot_full_h{h}" in z.files}


def _job_seconds(root, mid, task, fold, seed=0):
    p = Path(root) / "jobs" / mid / task / f"{fold}_s{seed}" / "done.json"
    return json.loads(p.read_text(encoding="utf-8")).get("seconds") if p.exists() else None


def c6_acceptance(r):
    rows, acc = [], {}
    c5 = r.roots.get("C5")
    for mid, tasks in (("A3S", C.FLOW_TASKS), ("A3T", ("status",))) + tuple(
            (m, C.FLOW_TASKS) for m in sorted({p.name for p in (r.out / "jobs").glob("A3[GR]-*")})):
        res = []
        for task in tasks:
            for h in C.H:
                sa = {f: _job_days(r.out, mid, task, f)[h] for f in r.CS["folds"] if _job_days(r.out, mid, task, f)}
                sb = {f: _job_days(c5, "A3", task, f)[h] for f in r.CS["folds"] if c5 is not None and _job_days(c5, "A3", task, f)}
                folds = [f for f in sa if f in sb]
                if len(folds) < len(r.CS["folds"]):
                    rows.append(dict(model=mid, task=task, horizon=h, **{"class": f"not_evaluated ({len(folds)}/4 folds)"})); continue
                row = dict(model=mid, task=task, horizon=h, **SS.compare(sa, sb, task, m_family=len(C.H)))
                rows.append(row); res.append(row["class"])
        if not res:
            continue
        ben, harm = res.count("meaningfully_beneficial"), res.count("meaningfully_harmful")
        need = C.C6_ACCEPT["status_min_pass"] if tasks == ("status",) else C.C6_ACCEPT["flow_min_pass"]
        t_new = [x for x in (_job_seconds(r.out, mid, t, f) for t in tasks for f in r.CS["folds"]) if x]
        t_old = [x for x in (_job_seconds(c5, "A3", t, f) for t in tasks for f in r.CS["folds"]) if x] if c5 else []
        ratio = (np.sum(t_new) / (np.sum(t_old) * (1 if mid != "A3S" else 1))) if t_new and t_old else np.nan
        ok = len(res) == len(tasks) * len(C.H) and ben >= need and harm == 0 and (not np.isfinite(ratio) or ratio <= C.C6_ACCEPT["max_runtime_ratio"])
        acc[mid] = dict(accepted=bool(ok), beneficial=ben, harmful=harm, evaluated=len(res), runtime_ratio=float(ratio) if np.isfinite(ratio) else None,
                        tasks=list(tasks), rule=f">= {need} beneficial task-horizon comparisons vs C5 RASP-Net, none harmful, runtime <= 2x")
    _write(r, rows, "c6_acceptance.csv")
    rob = c6_robustness(r)
    seeds = c6_seeds(r)
    jdump(dict(acceptance=acc, robustness_rows=len(rob), seed_rows=len(seeds)), r.out / "decisions" / "c6_decision.json")
    return acc


def c6_robustness(r):
    rows = []
    st = "C6"
    for task in C.TASKS:
        for sc in ("clean",) + C.ROBUST:
            U = {mid: _fold_stats(r, st, lambda f, mid=mid: f"robust/{mid}/{task}/{f}", name=f"stats_{sc}.npz") for mid in C.ROBUST_MODELS}
            for other in ("A1", "A2"):
                rows.append(_cmp(r, task, U["A3"], U[other], 2 * (len(C.ROBUST) + 1), f"A3 vs {other} | {sc}",
                                 dict(A="A3", B=other, scenario=sc, simulated=sc != "clean")))
            for mid in C.ROBUST_MODELS:                                             # degradation (corrupted vs clean, same model)
                if sc == "clean":
                    continue
                cl = _fold_stats(r, st, lambda f: f"robust/{mid}/{task}/{f}", name="stats_clean.npz")
                rows.append(_cmp(r, task, U[mid], cl, len(C.ROBUST) * len(C.ROBUST_MODELS), f"{mid} {sc} vs {mid} clean",
                                 dict(A=f"{mid}:{sc}", B=f"{mid}:clean", scenario=sc, kind="degradation", simulated=True)))
    return _write(r, rows, "c6_robustness.csv")


def c6_seeds(r):
    rows = []
    c5 = r.roots.get("C5")
    for task in C.FLOW_TASKS:
        for f in r.CS["folds"]:
            a, b = _job_days(r.out, "A3", task, f, seed=1), _job_days(c5, "A3", task, f) if c5 else None
            if a and b:
                for h in C.H:
                    ma, mb = SS.metrics_of(a[h], task), SS.metrics_of(b[h], task)
                    rows.append(dict(task=task, fold=f, horizon=h, mae_seed0=mb["mae"], mae_seed1=ma["mae"], rmse_seed0=mb["rmse"],
                                     rmse_seed1=ma["rmse"], rel_mae_seed1_vs_0=(ma["mae"] - mb["mae"]) / mb["mae"]))
    return _write(r, rows, "c6_seed_variation.csv")
