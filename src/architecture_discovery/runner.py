"""UM-C4.6 runner: verified context (C4 loaders, restricted to the models C4.6 needs), preflight, budget-gated resumable
investigations A -> B -> C, report. Colab entry: main(); local/test entry: execute()."""

import time
import traceback
from pathlib import Path

import numpy as np
import torch

from ..diagnostics import artifacts as AR
from ..diagnostics import runner as RN
from ..validation import folds as VF
from . import config as C


class Ctx(RN.Ctx):
    def __init__(s, out, cache, root, device="cuda", settings=None, log=print, data=None, t0=None):
        from ..conditional import config as CC
        S = {**CC.SETTINGS, **C.SETTINGS, **(settings or {})}
        if not S.get("local_cache"):
            S["local_cache"] = "/content/c46_local" if Path("/content").exists() else str(Path(out) / "_local")
        super().__init__(out, cache, root, device, S, log, data=data, t0=t0)

    def load(s, fold, task, models=None):
        """Verified C3 OOF predictions of S['load_models'] only (same verification as C4: sha, shape, values, metrics)."""
        key = (fold, task)
        if key not in s._k:
            s._k = {}
            k = s._local_get(fold, task)
            if k is None:
                k = s.art.load(fold, task, tuple(s.S["load_models"]))
                s._local_put(fold, task, k)
            if k is not None and s.S.get("stations") is not None:
                st = np.asarray(s.S["stations"])
                k = dict(k, y=k["y"][..., st], masks={a: b[..., st] for a, b in k["masks"].items()},
                         preds={a: b[:, :, st] for a, b in k["preds"].items()})
            s._k[key] = k
        k = s._k[key]
        if k is None or models is None:
            return k
        return dict(k, preds={m: v for m, v in k["preds"].items() if m in models})

    def month(s, fold):
        """(a, b, n_calendar_days) of the fold's outer month."""
        a, b = s.R.folds[fold]["validation"]
        return a, b, (b - a + 95) // 96


def entry(inv):
    from . import fusion, residual, temporal
    return {"A": fusion.run, "B": residual.run, "C": temporal.run}[inv]


def _timed(fn):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.time()
    r = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.time() - t, r


def preflight(ctx):
    from ..diagnostics.common import eligible_target_indices
    import pandas as pd
    log = ctx.log
    pre = ctx.out / "preflight"; pre.mkdir(parents=True, exist_ok=True)
    df, summ = ctx.art.audit()
    df.to_csv(pre / "artifact_audit.csv", index=False)
    if summ["roots"]["C3"] is None:
        raise AR.Critical("STOP: no C3 output directory with jobs/ found (expected MyDrive/UM-C1-001/UM-C3)")
    D = ctx.D
    checks, cover, load_s = [], [], 0.0
    prot = VF.CONFIRMATION["validation"][0]
    for fold in C.FOLDS:
        (lo, E), (a, b) = ctx.R.folds[fold]["train"], ctx.R.folds[fold]["validation"]
        ok = lo == 0 and E == a and b <= min(D.T, prot) and b <= 29184
        checks.append(dict(fold=fold, task="-", check=f"train [0,{E}) then outer month [{a},{b}) inside development rows < {prot}", ok=ok))
        if not ok:
            raise AR.Critical(f"STOP: fold {fold} boundaries violate the development contract")
        for task in C.FLOW + ("status",):
            t = ctx.art.targets(fold, task)
            if t is None:
                checks.append(dict(fold=fold, task=task, check="target file present", ok=False)); continue
            idx = eligible_target_indices(t["origins"], C.H, task, t["masks"]["full"], b, a)[0]      # Critical if a target leaves
            for hi, h in enumerate(C.H):
                same = RN.compare_target_rows(D, task, t, hi, idx)
                checks.append(dict(fold=fold, task=task, check=f"stored targets equal cache targets h={h}", ok=same))
                if not same:
                    raise AR.Critical(f"STOP: stored targets of {fold}/{task} h={h} differ from the cache (alignment)")
            sec, k = _timed(lambda: ctx.load(fold, task))
            load_s += sec
            for mid in C.SETTINGS["load_models"]:
                av = [r for r in ctx.art.rows if r["model"] == mid and r["fold"] == fold and r["task"] == task]
                cover.append(dict(fold=fold, task=task, model=mid, job_state=av[0]["state"] if av else "absent",
                                  verified=bool(k and mid in k["preds"]), eligible_cells=int(t["masks"]["full"].sum()),
                                  used_cells=int(t["masks"]["full"].sum()) if k and mid in k["preds"] else 0))
            ctx.free()
    pd.DataFrame(checks).to_csv(pre / "contract_checks.csv", index=False)
    COV = pd.DataFrame(cover); COV.to_csv(pre / "prediction_coverage.csv", index=False)
    pd.DataFrame(ctx.art.failures).to_csv(pre / "excluded_artifacts.csv", index=False)
    plan = dict(utc=RN.utc(), checks_ok=int(sum(c["ok"] for c in checks)), checks=len(checks), coverage_verified=int(COV.verified.sum()),
                coverage_rows=len(COV), prediction_load_seconds=round(load_s, 1),
                missing=[f"{r.model} {r.fold}/{r.task}" for r in COV.itertuples() if not r.verified],
                estimate_basis="each investigation profiles its first unit and stops itself if the projection does not fit",
                budget_units_used_estimate=round(ctx.budget.units(), 3), budget_minutes_left=round(ctx.budget.remaining_minutes(), 1), audit=summ)
    RN.jdump(plan, pre / "preflight.json")
    ctx.budget.event("preflight_done", "preflight", minutes_left=plan["budget_minutes_left"])
    log(f"preflight: {plan['checks_ok']}/{plan['checks']} checks; coverage {plan['coverage_verified']}/{plan['coverage_rows']} "
        f"(missing: {plan['missing'] or 'none'}); loads {load_s:.0f} s; {plan['budget_minutes_left']} min left")
    return plan


def project_or_stop(ctx, inv, unit_seconds, units_left, what):
    """Profiling gate: after the first timed unit, project the remaining work; stop (partial) if it cannot fit."""
    from ..conditional import stats as ST
    need = unit_seconds * units_left * ctx.S["estimate_margin"] / 60
    avail = ctx.budget.remaining_minutes() - ctx.S["reserve_minutes"]
    ctx.keep.setdefault("profile", {})[inv] = dict(unit_seconds=round(unit_seconds, 2), units_left=units_left,
                                                    projected_minutes=round(need, 1), available_minutes=round(avail, 1), unit=what)
    ctx.log(f"    {inv} profile: {what} {unit_seconds:.1f} s; {units_left} units left -> {need:.1f} min projected, {avail:.1f} available")
    if need > avail:
        ST.mark_partial(ctx, inv, f"profiling ({what})", f"projected {need:.1f} min > {avail:.1f} min available")
        return False
    return True


def diagnostic(ctx):
    import pandas as pd
    log = ctx.log
    status = {}
    for inv in [x for x in C.ORDER if x in ctx.S["run"]]:
        prev = ctx.progress.get(inv, {})
        if prev.get("status") == "done" and ctx.S.get("resume", True):
            log(f"[{inv}] already done ({prev.get('utc')}); skipped"); status[inv] = "done (resumed)"; continue
        left = ctx.budget.remaining_minutes() - ctx.S["reserve_minutes"]
        if left < ctx.S["min_start_minutes"]:
            msg = f"{left:.1f} min available before the report reserve (< {ctx.S['min_start_minutes']} min to start)"
            ctx.mark(inv, status="skipped_budget", message=msg); ctx.budget.event("skipped_budget", inv, available_minutes=round(left, 1))
            status[inv] = "skipped_budget"; log(f"[{inv}] not started: {msg}"); continue
        log(f"[{inv}] {C.TITLES[inv]} ... ({left:.1f} min available)")
        t0 = time.time()
        try:
            ctx.keep.setdefault("partial", {}).pop(inv, None)
            findings, figs = entry(inv)(ctx)
            part = ctx.keep.get("partial", {}).get(inv)
            prof = ctx.keep.get("profile", {}).get(inv)
            if part:
                for f_ in findings:
                    f_["note"] = f"PARTIAL ({part}); " + f_.get("note", "")
                ctx.mark(inv, status="partial_budget_stop", seconds=round(time.time() - t0, 1), findings=findings, figures=figs,
                         message=part, profile=prof)
                ctx.budget.event("partial_budget_stop", inv, message=part[:300])
                status[inv] = "partial_budget_stop"; log(f"[{inv}] stopped by the budget ({part}); completed parts kept")
            else:
                ctx.mark(inv, status="done", seconds=round(time.time() - t0, 1), findings=findings, figures=figs, profile=prof)
                status[inv] = "done"; log(f"[{inv}] done in {time.time() - t0:.0f} s; {len(findings)} findings, {len(figs)} figures")
        except AR.Critical:
            ctx.mark(inv, status="critical_stop", seconds=round(time.time() - t0, 1), traceback=traceback.format_exc()[-3000:])
            raise
        except RN.BudgetStop as e:
            ctx.mark(inv, status="budget_stop", seconds=round(time.time() - t0, 1), message=str(e))
            status[inv] = "budget_stop"; log(f"[{inv}] {e}")
        except Exception as e:                                            # noqa: BLE001
            ctx.mark(inv, status="failed", seconds=round(time.time() - t0, 1), error=repr(e)[:500], traceback=traceback.format_exc()[-4000:])
            status[inv] = "failed"; log(f"[{inv}] FAILED: {e!r} (recorded; continuing)")
        ctx.budget.save()
        ctx.free()
    pd.DataFrame(ctx.art.failures).to_csv(ctx.out / "preflight" / "excluded_artifacts.csv", index=False)
    return status


def execute(mode, cache, root, device, drive_out, settings, proj=None, package_zip=None, log=print, gpu=None, ver=None, t0=None, data=None):
    """mode: 'preflight' | 'default' (preflight + investigations) | 'diagnostic' (investigations; preflight if missing) | 'report'."""
    from . import report
    if mode not in ("preflight", "default", "diagnostic", "report"):
        raise ValueError(mode)
    t0 = t0 or time.time()
    ctx = Ctx(drive_out, cache, root, device, settings, log, data=data, t0=t0)
    RN.jdump(dict(utc=RN.utc(), mode=mode, settings=ctx.S, gpu=gpu, cuda=torch.cuda.is_available(), cache_verification=ver,
                  c46_code_hash=C.code_hash(proj), package_sha256=RN._sha(package_zip)),
             ctx.out / "config" / f"session_{RN.utc().replace(':', '')}_{mode}.json")
    out = {}
    if mode in ("preflight", "default", "diagnostic"):
        if mode != "diagnostic" or not (ctx.out / "preflight" / "preflight.json").exists():
            try:
                out["preflight"] = preflight(ctx)
            finally:
                ctx.budget.save()
        else:
            ctx.art.audit()
    if mode in ("default", "diagnostic"):
        try:
            out["status"] = diagnostic(ctx)
        finally:
            ctx.budget.save()
    out["report"] = report.build(ctx.out, log=log)
    ctx.budget.save()
    return ctx, out


def main(mode, drive_in, drive_out, settings=None, proj="/content/c46proj", package_zip=None, log=print, t0=None):
    """Colab entry point (NVIDIA L4 only; verified UM-C0-003 cache restored from MyDrive/UM-C1-001)."""
    from ..research import setup
    from ..research.common import require_l4
    device, gpu = require_l4()
    t0 = t0 or time.time()
    cache, root, ver = setup.prepare(drive_in, proj=proj, log=log)
    return execute(mode, cache, root, device, drive_out, settings or {}, proj, package_zip, log, gpu, ver, t0)
