"""UM-C4.7 runner: inventory -> A..F -> report. Resumable (completed steps reload their saved tables), budget-gated (2.0 CU
incl. setup and report), every table saved immediately. Colab entry: main(); local/test entry: execute()."""

import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from ..diagnostics.runner import Budget, BudgetStop, jdump, utc
from . import analysis as AN
from . import config as C
from . import core as CO
from . import figures as FG
from . import heterogeneity as HT
from . import inventory as IV


class Ctx:
    def __init__(s, out, settings=None, log=print, data=None, t0=None, cache=None):
        s.S = {**C.SETTINGS, **(settings or {})}
        s.out, s.log, s.data, s.cache = Path(out), log, data, cache
        s.out.mkdir(parents=True, exist_ok=True)
        (s.out / "tables").mkdir(exist_ok=True); (s.out / "figures").mkdir(exist_ok=True)
        s.budget = Budget(s.out, s.S, t0 or time.time())
        s.progress_p = s.out / "progress.json"
        s.progress = json.loads(s.progress_p.read_text(encoding="utf-8")) if s.progress_p.exists() else {}
        s.d = s.out                                                               # figure IO compatibility (io.d / "figures")
        s.inv = "C47"

    def mark(s, step, **kw):
        s.progress[step] = dict(kw, utc=utc()); jdump(s.progress, s.progress_p)

    def table(s, name, df):
        df = pd.DataFrame(df); df.to_csv(s.out / "tables" / f"{name}.csv", index=False); return df

    def load(s, name):
        p = s.out / "tables" / f"{name}.csv"
        return pd.read_csv(p) if p.exists() else pd.DataFrame()

    def fig(s, fig, name, note):
        from ..viz import style
        fig.text(0.0, -0.02, note, fontsize=6.5, color=style.INK2, ha="left", va="top", wrap=True)
        style.save(fig, s.out / "figures" / name)
        return f"figures/{name}"


def _stations(cache):
    p = Path(cache) / "SUBSET_STATIONS.json" if cache else None
    return json.loads(p.read_text()) if p and p.exists() else None


def run_steps(ctx):
    S, log = ctx.S, ctx.log
    root = Path(S["evidence_dir"])
    ev = IV.Evidence(root, S.get("c45_dir"), log).build()
    E = CO.Engine(ev, S)
    status = {}

    def step(name, fn):
        if name != "INV" and ctx.progress.get(name, {}).get("status") == "done" and S["resume"]:    # INV (seconds) always recomputed
            status[name] = "done (resumed)"; return True
        left = ctx.budget.remaining_minutes() - S["reserve_minutes"]
        if left < S["min_start_minutes"]:
            ctx.mark(name, status="skipped_budget", message=f"{left:.1f} min before the reserve"); status[name] = "skipped_budget"; return False
        t0 = time.time()
        try:
            figs = fn() or []
            ctx.mark(name, status=ctx.progress.get(name, {}).get("pending_status", "done"), seconds=round(time.time() - t0, 1), figures=figs)
            status[name] = ctx.progress[name]["status"]
            log(f"[{name}] {C.TITLES[name]}: {status[name]} in {time.time() - t0:.1f} s")
        except IV.Critical:
            ctx.mark(name, status="critical_stop", traceback=traceback.format_exc()[-3000:]); raise
        except BudgetStop as e:
            ctx.mark(name, status="budget_stop", message=str(e)); status[name] = "budget_stop"; log(f"[{name}] {e}")
        except Exception as e:                                                   # noqa: BLE001
            ctx.mark(name, status="failed", error=repr(e)[:400], traceback=traceback.format_exc()[-4000:]); status[name] = "failed"
            log(f"[{name}] FAILED: {e!r}")
        ctx.budget.save()
        return status[name].startswith("done")

    run = S["run"]

    def s_inv():
        inv = []
        for u in ev.units.itertuples():
            for f in u.folds.split(","):
                e = E.effect(u, [f])
                for m, (rg, ag, a, b, how) in e.items():
                    na = E.val.get((u.family, u.task, u.horizon, u.population, u.candidate, f, m), (np.nan, np.nan))[1]
                    nb = E.val.get((u.family, u.task, u.horizon, u.population, u.control, f, m), (np.nan, np.nan))[1]
                    compat = "ok" if (not np.isfinite(na) or not np.isfinite(nb) or na == nb) else "INCOMPATIBLE coverage"
                    if u.family == "C3_baselines":
                        sa, sb = ev.stats.get((u.task, u.horizon, u.candidate, f)), ev.stats.get((u.task, u.horizon, u.control, f))
                        col = -1 if u.task == "status" else 0
                        if sa is not None and sb is not None and not np.array_equal(sa[:, col], sb[:, col]):
                            compat = "INCOMPATIBLE day keys"
                    ci = ev.fold_ci.get((u.family, u.task, u.horizon, u.candidate, f)) if u.control == C.FAMILIES[u.family]["control"] else None
                    inv.append(dict(experiment_id=u.family, unit=u.unit, candidate=u.candidate, control=u.control, family=u.family, cls=u.cls,
                                    task=u.task, horizon=u.horizon, population=u.population, fold=f, seed=0, metric=m, candidate_score=a,
                                    control_score=b, abs_improvement=ag, rel_improvement=rg, coverage_n=na, fold_ci_lo=ci[0] if ci else np.nan,
                                    fold_ci_hi=ci[1] if ci else np.nan, score_method=how, evidence_class=u.evidence, joint_metrics=u.joint,
                                    provenance=ev.scores[(ev.scores.family == u.family)].provenance.iloc[0], compatibility=compat))
        I = ctx.table("comparison_inventory", inv)
        bad = I[I.compatibility != "ok"]
        if len(bad):
            log(f"    {len(bad)} incompatible fold rows excluded: {bad.unit.nunique()} units")
            ev.units = ev.units[~ev.units.unit.isin(bad.unit)]
        miss = ctx.table("missing_evidence", ev.missing)
        jdump(dict(provenance=ev.prov, units=len(ev.units), scores=len(ev.scores), families=ev.units.family.value_counts().to_dict(),
                   missing=len(miss)), ctx.out / "tables" / "inventory_provenance.json")
        return []

    def s_A():
        R = ctx.table("fold_ranking_stability", AN.ranking_stability(ev))
        return FG.fig_A(ctx, R, ev)

    T_holder = {}

    def s_B():
        t0 = time.time()
        T = AN.unit_transfer(E, ev.units.head(20))
        unit = (time.time() - t0) / max(len(T), 1)
        need = unit * len(ev.units) * (1 + len(AN.STRATEGIES) * len(AN.RULES) / 4) * S["estimate_margin"] / 60
        avail = ctx.budget.remaining_minutes() - S["reserve_minutes"]
        jdump(dict(unit_seconds=unit, projected_minutes_B_to_E=need, available=avail), ctx.out / "tables" / "profile.json")
        log(f"    profile: {unit:.3f} s per unit -> B..E projected {need:.1f} min, {avail:.1f} available")
        if need > avail:
            raise BudgetStop(f"projected {need:.1f} min > {avail:.1f} min available")
        T = AN.unit_transfer(E, ev.units)
        ctx.table("gain_transfer_units", T); T_holder["T"] = T
        ctx.table("gain_preservation", AN.preservation(T))
        return FG.fig_B(ctx, T)

    def s_C():
        parts = []
        for st in AN.STRATEGIES:
            ctx.budget.check(f"C/{st[0]}")
            parts.append(AN.decisions(E, ev.units, st))
        Dd = ctx.table("screening_decisions", pd.concat(parts, ignore_index=True))
        TH = pd.concat([AN.confusion_summary(Dd, ("strategy", "rule")).assign(task="all"), AN.confusion_summary(Dd, ("strategy", "rule", "task"))],
                       ignore_index=True)
        TH = ctx.table("screening_threshold_sensitivity", TH)
        return FG.fig_C(ctx, Dd, TH)

    def s_D():
        sels = pd.concat([AN.selection(E, ev, D, V, name) for name, D, V, _ in AN.STRATEGIES], ignore_index=True)
        ctx.table("selection_regret", sels)
        opt = sels[sels.optimism.notna()].groupby(["strategy", "family", "task"]).optimism.describe().reset_index()
        ctx.table("selection_optimism", opt)
        return []

    def s_E():
        Dd, sels = ctx.load("screening_decisions"), ctx.load("selection_regret")
        STR = ctx.table("screening_strategy_comparison", AN.strategy_table(E, ev, Dd, sels, AN.costs(root)))
        ctx.table("comparison_family_sensitivity", AN.family_sensitivity(Dd))
        dec, rec, verdict = AN.decide(Dd, STR, sels)
        ctx.table("final_screening_decision", dec)
        return FG.fig_DE(ctx, sels, STR)

    def s_F():
        T = T_holder.get("T") if "T" in T_holder else ctx.load("gain_transfer_units")
        if ctx.data is None:
            ctx.table("fold_heterogeneity", [dict(fold_a="-", fold_b="-", note="data cache not available: C47-F not computed")])
            ctx.progress.setdefault("F", {})["pending_status"] = "not_computed_no_data"
            return []
        SUM, PAIRS = HT.run(ctx.data, root, T, _stations(ctx.cache))
        ctx.table("fold_heterogeneity", pd.concat([SUM.assign(fold_a=SUM.fold, fold_b="month"), PAIRS], ignore_index=True))
        return FG.fig_F(ctx, SUM, PAIRS)

    for name, fn in (("INV", s_inv), ("A", s_A), ("B", s_B), ("C", s_C), ("D", s_D), ("E", s_E), ("F", s_F)):
        if name in run:
            ok = step(name, fn)
            if not ok and name in ("INV",):
                break
    return status


def execute(mode, drive_out, settings, data=None, cache=None, proj=None, package_zip=None, log=print, gpu=None, t0=None):
    from . import report
    if mode not in ("default", "report"):
        raise ValueError(mode)
    t0 = t0 or time.time()
    settings = dict(settings or {})
    settings.setdefault("evidence_dir", str(proj or Path(__file__).resolve().parents[2]))
    ctx = Ctx(drive_out, settings, log, data, t0, cache)
    jdump(dict(utc=utc(), mode=mode, settings=ctx.S, gpu=gpu, c47_code_hash=C.code_hash(proj), package=_sha(package_zip)),
          ctx.out / "config" / f"session_{utc().replace(':', '')}_{mode}.json")
    out = {}
    if mode == "default":
        try:
            out["status"] = run_steps(ctx)
        finally:
            ctx.budget.save()
    out["report"] = report.build(ctx.out, log=log)
    ctx.budget.save()
    return ctx, out


def _sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if p and Path(p).exists() else None


def main(mode, drive_in, drive_out, settings=None, proj="/content/c47proj", package_zip=None, log=print, t0=None):
    """Colab entry point (NVIDIA L4 only). The verified cache is restored only for C47-F (heterogeneity)."""
    from ..research import setup
    from ..research.common import C1Data, require_l4
    device, gpu = require_l4()
    t0 = t0 or time.time()
    S = {**C.SETTINGS, **(settings or {})}
    data = cache = None
    if mode == "default" and S.get("need_data", True) and "F" in S.get("run", C.ORDER):
        cache, root, _ = setup.prepare(drive_in, proj=proj, log=log)
        data = C1Data(cache, root, device=device)
    return execute(mode, drive_out, S, data=data, cache=cache, proj=proj, package_zip=package_zip, log=log, gpu=gpu, t0=t0)
