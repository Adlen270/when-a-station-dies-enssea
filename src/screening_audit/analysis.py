"""C47-A..E analyses (tables only; figures in figures.py). All outputs are retrospective development-fold measures."""

import math
from collections import namedtuple

import numpy as np
import pandas as pd
from scipy import stats as SS

from . import config as C
from .core import cluster_ratio, wilson
from .inventory import LOWER

Cell = namedtuple("Cell", "family task horizon population")
STRATEGIES = [("S1", ("F1",), ("F2", "F3", "F4"), "chronological"), ("S2", ("F1", "F2"), ("F3", "F4"), "chronological"),
              ("S3", ("F1", "F2", "F3"), ("F4",), "chronological"),
              ("S1@F3F4", ("F1",), ("F3", "F4"), "chronological, common population with S2"),
              ("S1@F4", ("F1",), ("F4",), "chronological, common population with S3"),
              ("S2@F4", ("F1", "F2"), ("F4",), "chronological, common population with S3")] + \
             [(f"LOFO_{f}", (f,), tuple(x for x in C.FOLDS if x != f), "descriptive, NOT a deployable chronological protocol")
              for f in C.FOLDS]
RULES = ("0.0", "0.01", "0.02", "0.03", "registered", "decision")


def rule_promote(E, u, folds, rule):
    if rule == "decision":                                               # registered where available, else >= 1% point rule
        r = E.promote(u, folds, "registered")
        return E.promote(u, folds, "0.01") if r is None else r
    return E.promote(u, folds, rule)


# ------------------------------------------------------------------ A: ranking stability
def _ranks(x, metric):
    return SS.rankdata(x if LOWER[metric] else -np.asarray(x))


def kendall_w(R):
    """R: (m raters = folds, n items) ranks with ties (average). Kendall's W with tie correction."""
    m, n = R.shape
    if m < 2 or n < 2:
        return np.nan
    S = ((R.sum(0) - m * (n + 1) / 2) ** 2).sum()
    T = sum(((np.unique(r, return_counts=True)[1] ** 3) - np.unique(r, return_counts=True)[1]).sum() for r in R)
    den = m * m * (n ** 3 - n) - m * T
    return float(12 * S / den) if den > 0 else np.nan


def pair_stats(a, b, metric):
    """Pairwise ranking agreement between two folds (same candidates, finite scores)."""
    ra, rb = _ranks(a, metric), _ranks(b, metric)
    n = len(a)
    sp = SS.spearmanr(a, b).statistic if n >= 3 else np.nan
    kt = SS.kendalltau(a, b, variant="b").statistic if n >= 3 else np.nan
    agree = rev = ties = 0
    for i in range(n):
        for j in range(i + 1, n):
            da, db = np.sign(ra[i] - ra[j]), np.sign(rb[i] - rb[j])
            if da == 0 or db == 0:
                ties += 1
            elif da == db:
                agree += 1
            else:
                rev += 1
    best_a, best_b = set(np.flatnonzero(ra == ra.min())), set(np.flatnonzero(rb == rb.min()))
    k = min(3, n)
    t3a, t3b = set(np.argsort(ra, kind="stable")[:k]), set(np.argsort(rb, kind="stable")[:k])
    npairs = n * (n - 1) // 2
    return dict(n_candidates=n, spearman=sp, kendall_tau_b=kt, top1_agree=float(bool(best_a & best_b)), top3_overlap=len(t3a & t3b) / k,
                pairwise_agreement=(agree + 0.5 * ties) / npairs if npairs else np.nan, reversals=rev, tied_pairs=ties)


def ranking_stability(ev):
    S = ev.scores
    S = S[S.population == S.family.map(lambda f: "full" if f == "C3_baselines" else "all")]
    rows = []
    for (fam, task, h, metric), g in S.groupby(["family", "task", "horizon", "metric"]):
        piv = g.pivot_table(index="candidate", columns="fold", values="value")
        if fam == "C4_regime_gating" or piv.shape[0] < 3:
            continue
        folds = [f for f in C.FOLDS if f in piv.columns]
        for i, fa in enumerate(folds):
            for fb in folds[i + 1:]:
                x = piv[[fa, fb]].dropna()
                x = x[np.isfinite(x).all(1)]
                if len(x) < 3:
                    continue
                rows.append(dict(family=fam, cls=C.FAMILIES[fam]["cls"], task=task, horizon=h, metric=metric, fold_a=fa, fold_b=fb,
                                 **pair_stats(x[fa].values, x[fb].values, metric), candidates=",".join(x.index)))
        full = piv[folds].dropna()
        if len(full) >= 3 and len(folds) >= 3:
            R = np.stack([_ranks(full[f].values, metric) for f in folds])
            rows.append(dict(family=fam, cls=C.FAMILIES[fam]["cls"], task=task, horizon=h, metric=metric, fold_a="all", fold_b=",".join(folds),
                             n_candidates=len(full), kendall_w=kendall_w(R), candidates=",".join(full.index)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ B: gain preservation (F1 discovery)
def unit_transfer(E, units):
    rows = []
    for u in units.itertuples():
        if not E.fold_ok(u, C.FOLDS):
            continue
        prim = [m for m in u.primary.split(",") if m]
        r = dict(unit=u.unit, family=u.family, cls=u.cls, cluster=u.cluster, task=u.task, horizon=u.horizon, candidate=u.candidate,
                 control=u.control, joint=u.joint)
        for f in C.FOLDS:
            e = E.effect(u, [f])
            for m in prim:
                r[f"{m}_{f}"] = e[m][0]
            r[f"pos_{f}"] = bool(all(np.isfinite(e[m][0]) and e[m][0] > 0 for m in prim))
            r[f"min_{f}"] = min(e[m][0] for m in prim)
        e = E.effect(u, ["F2", "F3", "F4"])
        for m in prim:
            r[f"{m}_F2F4"] = e[m][0]
        r["min_F2F4"] = min(e[m][0] for m in prim)
        r["pos_F2F4"] = bool(all(np.isfinite(e[m][0]) and e[m][0] > 0 for m in prim))
        r["outcome_F2F4"], r["outcome_reason"] = E.outcome(u, ["F2", "F3", "F4"])
        r["meaningful_F1"] = rule_promote(E, u, ["F1"], "decision")
        r["primary"] = prim[0]
        rows.append(r)
    return pd.DataFrame(rows)


def _prop(df, cond, event, label, stratum, measure):
    d = df[cond]
    k, n = int(event(d).sum()), len(d)
    ci = wilson(k, n)
    cb, ncl = cluster_ratio(d.cluster, event(d).astype(float), np.ones(n)) if n else ((np.nan, np.nan), 0)
    fam = d.groupby("family").apply(lambda z: event(z).mean()).mean() if n else np.nan
    return dict(stratum=stratum, measure=measure, condition=label, k=k, n=n, value=k / n if n else np.nan, wilson_lo=ci[0], wilson_hi=ci[1],
                cluster_lo=cb[0], cluster_hi=cb[1], n_clusters=ncl, family_weighted=fam,
                uncertainty="limited (< 10 clusters)" if ncl < 10 else "cluster bootstrap")


def preservation(T):
    out = []
    strata = [("all", T)] + [(f"task={t}", T[T.task == t]) for t in C.TASKS] + [(f"class={c}", T[T.cls == c]) for c in T.cls.unique()] + \
             [(f"horizon={h}", T[T.horizon == h]) for h in C.H]
    for name, d in strata:
        if not len(d):
            continue
        for lab, cond in (("F1 improves (all primary > 0)", d.pos_F1), ("F1 meaningful (registered or >= 1%)", d.meaningful_F1 == True)):  # noqa: E712
            for meas, ev in (("P(F2 improves)", lambda z: z.pos_F2), ("P(F3 improves)", lambda z: z.pos_F3), ("P(F4 improves)", lambda z: z.pos_F4),
                             ("P(all three improve)", lambda z: z.pos_F2 & z.pos_F3 & z.pos_F4),
                             ("P(>= 2 of 3 improve)", lambda z: (z.pos_F2.astype(int) + z.pos_F3 + z.pos_F4) >= 2),
                             ("P(pooled F2-F4 positive)", lambda z: z.pos_F2F4),
                             ("P(pooled F2-F4 favourable, registered criterion)", lambda z: z.outcome_F2F4 == "favourable"),
                             ("P(sign reversal: pooled F2-F4 <= 0)", lambda z: ~z.pos_F2F4)):
                out.append(_prop(d, cond, ev, lab, name, meas))
        x = d[d.pos_F1]
        g1 = x.apply(lambda r: r[f"{r.primary}_F1"], axis=1) if len(x) else pd.Series(dtype=float)
        gs = x.apply(lambda r: r[f"{r.primary}_F2F4"], axis=1) if len(x) else pd.Series(dtype=float)
        ratio = (gs / g1).replace([np.inf, -np.inf], np.nan)
        out.append(dict(stratum=name, measure="attenuation ratio pooled F2-F4 / F1 (median, primary metric)", condition="F1 improves",
                        n=len(x), value=float(np.nanmedian(ratio)) if len(x) else np.nan,
                        wilson_lo=float(np.nanpercentile(ratio, 25)) if len(x) else np.nan, wilson_hi=float(np.nanpercentile(ratio, 75)) if len(x) else np.nan,
                        uncertainty="interquartile range"))
        out.append(dict(stratum=name, measure="worst subsequent-fold effect (min over units and folds)", condition="F1 improves", n=len(x),
                        value=float(x[["min_F2", "min_F3", "min_F4"]].min().min()) if len(x) else np.nan))
        a = d.apply(lambda r: r[f"{r.primary}_F1"], axis=1); b = d.apply(lambda r: r[f"{r.primary}_F2F4"], axis=1)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() >= 3:
            out.append(dict(stratum=name, measure="Spearman(F1 gain, pooled F2-F4 gain)", condition="all units", n=int(ok.sum()),
                            value=float(SS.spearmanr(a[ok], b[ok]).statistic)))
            out.append(dict(stratum=name, measure="Pearson(F1 gain, pooled F2-F4 gain)", condition="all units", n=int(ok.sum()),
                            value=float(np.corrcoef(a[ok], b[ok])[0, 1])))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ C: screening decisions
def decisions(E, units, strategy=("S1", ("F1",), ("F2", "F3", "F4"), "chronological")):
    name, D, V, kind = strategy
    rows = []
    for u in units.itertuples():
        if not (E.fold_ok(u, D) and E.fold_ok(u, V)):
            continue
        out, why = E.outcome(u, list(V))
        eD = E.effect(u, list(D)); eV = E.effect(u, list(V))
        m0 = u.primary.split(",")[0]
        for rule in RULES:
            p = rule_promote(E, u, list(D), rule)
            if p is None:
                cat = "rule unavailable"
            elif out in ("inconclusive", "not evaluable"):
                cat = f"{'promoted' if p else 'rejected'} / {out}"
            else:
                cat = {(True, "favourable"): "true promotion", (True, "unfavourable"): "false promotion",
                       (False, "favourable"): "false rejection", (False, "unfavourable"): "true rejection"}[(p, out)]
            rows.append(dict(strategy=name, kind=kind, rule=rule, unit=u.unit, family=u.family, cls=u.cls, cluster=u.cluster, task=u.task,
                             horizon=u.horizon, candidate=u.candidate, control=u.control, joint=u.joint, promoted=p, outcome=out,
                             outcome_reason=why, category=cat, discovery_gain=eD[m0][0], evaluation_gain=eV[m0][0],
                             sign_agree=bool(np.sign(eD[m0][0]) == np.sign(eV[m0][0])) if np.isfinite(eD[m0][0] * eV[m0][0]) else np.nan))
    return pd.DataFrame(rows)


def confusion_summary(Dd, by=("strategy", "rule")):
    out = []
    for key, g in Dd.groupby(list(by)):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key))
        c = g.category.value_counts()
        tp, fp, fn, tn = (int(c.get(x, 0)) for x in ("true promotion", "false promotion", "false rejection", "true rejection"))
        inc = int(g.category.str.contains("inconclusive|not evaluable").sum()); una = int(c.get("rule unavailable", 0))
        dec = g[g.category.isin(["true promotion", "false promotion", "false rejection", "true rejection"])]
        prom = dec.category.isin(["true promotion", "false promotion"])
        prec_ci = cluster_ratio(dec.cluster, (dec.category == "true promotion").astype(float), prom.astype(float))[0] if prom.any() else (np.nan, np.nan)
        sa = g.sign_agree.dropna()
        pinc = int(g.category.str.startswith("promoted /").sum()); rinc = int(g.category.str.startswith("rejected /").sum())
        allp = tp + fp + pinc
        r.update(units=len(g), true_promotion=tp, false_promotion=fp, false_rejection=fn, true_rejection=tn, inconclusive=inc, rule_unavailable=una,
                 promoted_inconclusive=pinc, rejected_inconclusive=rinc, promoted_all=allp,
                 preservation=tp / allp if allp else np.nan, preservation_wilson=wilson(tp, allp),
                 preservation_cluster=cluster_ratio(g.cluster, (g.category == "true promotion").astype(float),
                                                    g.category.isin(["true promotion", "false promotion"]).astype(float)
                                                    + g.category.str.startswith("promoted /").astype(float))[0] if allp else (np.nan, np.nan),
                 false_promotion_strict=(fp + pinc) / allp if allp else np.nan,
                 promoted=tp + fp, favourable=tp + fn, precision=tp / (tp + fp) if tp + fp else np.nan,
                 precision_wilson=wilson(tp, tp + fp), precision_cluster=prec_ci,
                 recall=tp / (tp + fn) if tp + fn else np.nan, false_promotion_prop=fp / (tp + fp) if tp + fp else np.nan,
                 false_promotion_wilson=wilson(fp, tp + fp), false_rejection_prop=fn / (tp + fn) if tp + fn else np.nan,
                 false_rejection_wilson=wilson(fn, tp + fn), sign_agreement=float(sa.astype(float).mean()) if len(sa) else np.nan,
                 coverage=(len(g) - una) / len(g) if len(g) else np.nan, n_clusters=g.cluster.nunique(), n_families=g.family.nunique())
        out.append(r)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ D: selection regret / optimism
def candidate_sets(ev):
    U = ev.units
    for (fam, task, h), g in U.groupby(["family", "task", "horizon"]):
        if fam == "C3_baselines":
            yield Cell(fam, task, h, "full"), sorted(set(g.candidate) | set(g.control))
        else:
            cands = sorted(set(g.candidate) | set(g.control))
            if len(cands) >= 3:
                yield Cell(fam, task, h, "all"), cands


def selection(E, ev, D, V, strategy):
    rows = []
    for cell, cands in candidate_sets(ev):
        U = ev.units[(ev.units.family == cell.family) & (ev.units.task == cell.task) & (ev.units.horizon == cell.horizon)]
        m = U.primary.iloc[0].split(",")[0]
        sd = {c: E.score(cell, c, list(D), m)[0] for c in cands}
        sv = {c: E.score(cell, c, list(V), m)[0] for c in cands}
        cands_ok = [c for c in cands if np.isfinite(sd[c]) and np.isfinite(sv[c])]
        if len(cands_ok) < 3:
            continue
        lower = LOWER[m]
        best = lambda d: sorted(cands_ok, key=lambda c: (d[c] if lower else -d[c], c))[0]    # noqa: E731  deterministic ties
        sel, orc = best(sd), best(sv)
        reg = (sv[sel] - sv[orc]) if lower else (sv[orc] - sv[sel])
        ctl = C.FAMILIES[cell.family]["control"]
        from .core import rel_gain
        opt = (rel_gain(sd[sel], sd[ctl], m) - rel_gain(sv[sel], sv[ctl], m)) if ctl in cands_ok and sel != ctl else np.nan
        rd = SS.spearmanr([sd[c] for c in cands_ok], [sv[c] for c in cands_ok]).statistic
        rows.append(dict(strategy=strategy, family=cell.family, cls=C.FAMILIES[cell.family]["cls"], cluster=f"{cell.family}|{cell.task}",
                         task=cell.task, horizon=cell.horizon, metric=m, n_candidates=len(cands_ok), selected=sel, oracle=orc,
                         selected_eval=sv[sel], oracle_eval=sv[orc], regret=reg, rel_regret=reg / abs(sv[orc]) if sv[orc] else np.nan,
                         selection_correct=sel == orc, control=ctl, optimism=opt, ranking_spearman=rd))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ E: strategies
def costs(ev_root):
    p = ev_root / "results/UM-C3/tables/costs_by_job.csv"
    if not p.exists():
        return None
    c = pd.read_csv(p)
    c = c[c.model.isin(["B06", "B09"])]
    return c.groupby("fold").seconds.sum()


def strategy_table(E, ev, Dall, sels, fold_cost):
    out = []
    for name, D, V, kind in STRATEGIES:
        g = Dall[(Dall.strategy == name) & (Dall.rule == "decision")]
        cs = confusion_summary(g, by=("strategy",)) if len(g) else pd.DataFrame()
        s = sels[sels.strategy == name]
        share = (fold_cost[list(D)].sum() / fold_cost[list(C.FOLDS)].sum()) if fold_cost is not None and set(D) <= set(fold_cost.index) else len(D) / 4
        r = dict(strategy=name, kind=kind, discovery=",".join(D), evaluation=",".join(V))
        if len(cs):
            r.update({k: cs.iloc[0][k] for k in ("units", "promoted", "favourable", "true_promotion", "false_promotion", "false_rejection",
                                                   "true_rejection", "inconclusive", "precision", "recall", "false_promotion_prop",
                                                   "false_rejection_prop", "sign_agreement", "n_clusters")})
            pr = cs.iloc[0]["promoted"] / max(cs.iloc[0]["units"] - cs.iloc[0]["rule_unavailable"], 1)
            r.update(preservation_strict=cs.iloc[0]["preservation"], false_promotion_strict=cs.iloc[0]["false_promotion_strict"],
                     promoted_inconclusive=cs.iloc[0]["promoted_inconclusive"])
            nb = g[g.cls != "baseline_ranking"]
            if len(nb):
                c2 = confusion_summary(nb, by=("strategy",)).iloc[0]
                r.update(nonbaseline_units=c2["units"], nonbaseline_promoted=c2["promoted_all"], nonbaseline_preservation_strict=c2["preservation"],
                         nonbaseline_false_promotion_strict=c2["false_promotion_strict"], nonbaseline_false_rejection=c2["false_rejection_prop"])
        else:
            pr = np.nan
        r.update(selection_sets=len(s), mean_rel_regret=s.rel_regret.mean() if len(s) else np.nan,
                 median_rel_regret=s.rel_regret.median() if len(s) else np.nan, worst_rel_regret=s.rel_regret.max() if len(s) else np.nan,
                 selection_accuracy=s.selection_correct.mean() if len(s) else np.nan,
                 mean_ranking_spearman=s.ranking_spearman.mean() if len(s) else np.nan,
                 screening_cost_share=share, promotion_rate=pr,
                 expected_cost_share_per_candidate=share + (pr if np.isfinite(pr) else 1) * (1 - share),
                 cost_basis="C3 B06+B09 measured seconds per fold" if fold_cost is not None else "equal fold cost")
        out.append(r)
    return pd.DataFrame(out)


def family_sensitivity(Dall):
    out = []
    g0 = Dall[(Dall.strategy == "S1") & Dall.rule.isin(["decision", "0.01", "registered"])]
    for rule, g in g0.groupby("rule"):
        base = confusion_summary(g, by=("rule",)).iloc[0]
        out.append(dict(rule=rule, view="all units", **{k: base[k] for k in ("units", "promoted", "precision", "false_promotion_prop",
                                                                               "false_rejection_prop", "n_clusters")}))
        fams = confusion_summary(g, by=("rule", "family"))
        for r in fams.itertuples():
            out.append(dict(rule=rule, view=f"family={r.family}", units=r.units, promoted=r.promoted, precision=r.precision,
                            false_promotion_prop=r.false_promotion_prop, false_rejection_prop=r.false_rejection_prop, n_clusters=r.n_clusters))
        out.append(dict(rule=rule, view="equal family weights", precision=fams.precision.mean(), false_promotion_prop=fams.false_promotion_prop.mean(),
                        false_rejection_prop=fams.false_rejection_prop.mean(), n_clusters=base.n_clusters))
        lo = []
        for f in g.family.unique():
            s = confusion_summary(g[g.family != f], by=("rule",))
            if len(s):
                lo.append((f, s.iloc[0].precision, s.iloc[0].false_promotion_prop, s.iloc[0].false_rejection_prop))
        if lo:
            L = pd.DataFrame(lo, columns=["family", "p", "fp", "fr"])
            out.append(dict(rule=rule, view="leave-one-family-out range", precision=f"{L.p.min():.3f}-{L.p.max():.3f}",
                            false_promotion_prop=f"{L.fp.min():.3f}-{L.fp.max():.3f}", false_rejection_prop=f"{L.fr.min():.3f}-{L.fr.max():.3f}",
                            n_clusters=base.n_clusters))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ decision
def decide(Dall, ST_, sels):
    """Registered decision ladder. Decision population = units that are NOT baseline-ranking comparisons (brief: baselines are
    reported separately). Preservation = P(favourable | promoted) with promoted-but-inconclusive counted as not preserved
    (it fails the registered criterion); decisive-only precision is reported as a sensitivity."""
    A = C.PREREG["acceptable_screening"]
    rows = []

    def crit(strategy, name, value, ok, note=""):
        rows.append(dict(strategy=strategy, criterion=name, value=value, threshold_met=ok, note=note))

    verdict = {}
    for s in ("S1", "S2", "S3"):
        g0 = Dall[(Dall.strategy == s) & (Dall.rule == "decision")]
        g = g0[g0.cls != "baseline_ranking"]
        if not len(g):
            verdict[s] = "insufficient evidence"; crit(s, "evidence available", 0, False); continue
        cs = confusion_summary(g, by=("strategy",)).iloc[0]
        sel = sels[(sels.strategy == s) & (sels.cls != "baseline_ranking")]
        crit(s, "promoted non-baseline units with an evaluable outcome", int(cs.promoted_all), cs.promoted_all >= A["min_promoted"])
        crit(s, "independent clusters (family x task)", int(cs.n_clusters), cs.n_clusters >= A["min_clusters"])
        crit(s, "preservation P(favourable | promoted), inconclusive = not preserved", cs.preservation,
             bool(np.isfinite(cs.preservation) and cs.preservation >= A["preservation"]),
             f"Wilson {_fmt2(cs.preservation_wilson)}, cluster {_fmt2(cs.preservation_cluster)}; decisive-only precision {cs.precision:.3f}")
        crit(s, "false-promotion proportion (fails the registered criterion)", cs.false_promotion_strict,
             bool(np.isfinite(cs.false_promotion_strict) and cs.false_promotion_strict <= A["false_promotion_max"]),
             f"decisive-only {cs.false_promotion_prop:.3f}" if np.isfinite(cs.false_promotion_prop) else "")
        crit(s, "false-rejection proportion", cs.false_rejection_prop, bool(np.isfinite(cs.false_rejection_prop) and cs.false_rejection_prop <= A["false_rejection_max"]))
        crit(s, "median relative selection regret (non-baseline sets)", sel.rel_regret.median() if len(sel) else np.nan,
             bool(len(sel) and sel.rel_regret.median() <= A["median_rel_regret_max"]))
        crit(s, "worst relative selection regret (non-baseline sets)", sel.rel_regret.max() if len(sel) else np.nan,
             bool(len(sel) and sel.rel_regret.max() <= A["worst_rel_regret_max"]))
        tk = confusion_summary(g, by=("task",)); tk = tk[tk.promoted_all >= 5]
        crit(s, "consistency across tasks (>= 5 promoted)", "; ".join(f"{r.task}: {r.preservation:.2f}/{r.false_promotion_strict:.2f}" for r in tk.itertuples()),
             bool(len(tk) and (tk.preservation >= A["preservation"]).all() and (tk.false_promotion_strict <= A["false_promotion_max"]).all()))
        kc = confusion_summary(g, by=("cls",))
        ok_c = bool(len(kc[kc.promoted_all >= 5]) and all(r.preservation >= A["preservation"] and r.false_promotion_strict <= A["false_promotion_max"]
                                                          for r in kc[kc.promoted_all >= 5].itertuples()))
        crit(s, "consistency across evidence classes (>= 5 promoted)",
             "; ".join(f"{r.cls}: {r.preservation:.2f}/{r.false_promotion_strict:.2f} (n={r.promoted_all})" for r in kc.itertuples()), ok_c,
             "classes with < 5 promoted units carry no evidence about screening")
        lofo = []
        for f in g.family.unique():
            x = confusion_summary(g[g.family != f], by=("strategy",))
            if len(x):
                lofo.append(bool(x.iloc[0].preservation >= A["preservation"] and x.iloc[0].false_promotion_strict <= A["false_promotion_max"]))
        crit(s, "robust to leaving out any family", f"{sum(lofo)}/{len(lofo)}", bool(lofo and all(lofo)))
        b = g0[g0.cls == "baseline_ranking"]
        if len(b):
            cb = confusion_summary(b, by=("strategy",)).iloc[0]
            crit(s, "baseline-ranking comparisons (reported separately, not decisive)", f"preservation {cb.preservation:.3f}, false rejection "
                 f"{cb.false_rejection_prop:.3f}, promoted {int(cb.promoted_all)}", None)
        sub = [r for r in rows if r["strategy"] == s and r["threshold_met"] is not None]
        if not (sub[0]["threshold_met"] and sub[1]["threshold_met"]):
            verdict[s] = "insufficient evidence"
        else:
            verdict[s] = "acceptable" if all(r["threshold_met"] for r in sub) else "not acceptable"
    a = Dall[(Dall.strategy == "S1@F3F4") & (Dall.rule == "decision") & (Dall.cls != "baseline_ranking")]
    b = Dall[(Dall.strategy == "S2") & (Dall.rule == "decision") & (Dall.cls != "baseline_ranking")]
    common = set(a.unit) & set(b.unit)
    not_worse = False
    if common:
        ca = confusion_summary(a[a.unit.isin(common)], by=("strategy",)).iloc[0]; cb = confusion_summary(b[b.unit.isin(common)], by=("strategy",)).iloc[0]
        tol = A["common_fold_tolerance"]
        d_p = cb.preservation - ca.preservation; d_fp = ca.false_promotion_strict - cb.false_promotion_strict
        not_worse = bool(np.isfinite(d_p) and np.isfinite(d_fp) and d_p <= tol and d_fp <= tol)
        crit("S1 vs S2 (F3-F4)", "S1 not materially worse than S2 on identical non-baseline units and folds",
             f"preservation S1 {ca.preservation:.3f} vs S2 {cb.preservation:.3f}; false promotion S1 {ca.false_promotion_strict:.3f} vs "
             f"S2 {cb.false_promotion_strict:.3f}; units {len(common)}", not_worse)
    else:
        crit("S1 vs S2 (F3-F4)", "common units", 0, False)
    arch = Dall[(Dall.strategy == "S1") & (Dall.rule == "decision") & (Dall.cls == "architectural_ablation")]
    arch_note = ("architectural-branch ablations (graph / residual propagation): "
                 f"{int(arch.promoted.eq(True).sum())} promoted of {len(arch)} on F1 -> no evidence that screening is reliable for this class")
    if verdict.get("S1") == "acceptable" and not_worse:
        rec = "S1: one-fold screening (F1) for minor variants only; principal C5 comparisons and ablations on all four folds"
    elif verdict.get("S2") == "acceptable":
        rec = "S2: two-fold screening (F1-F2) before promotion; principal C5 comparisons and ablations on all four folds"
    else:
        rec = ("Full four-fold evaluation without preliminary promotion for principal candidates (screening not shown reliable "
               "or evidence insufficient); single- or two-fold runs only as non-decisive diagnostics")
    rows.append(dict(strategy="RECOMMENDATION", criterion="decision ladder (registered)", value=rec, threshold_met=None,
                     note=f"S1 {verdict.get('S1')}; S2 {verdict.get('S2')}; S3 {verdict.get('S3')}. {arch_note}. " + C.PREREG["scope"]))
    return pd.DataFrame(rows), rec, verdict


def _fmt2(t):
    try:
        return f"[{t[0]:.3f}, {t[1]:.3f}]"
    except (TypeError, IndexError, ValueError):
        return str(t)
