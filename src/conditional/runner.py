"""UM-C4.5 orchestration: preflight (artifact audit, contract and boundary checks, verified prediction mirror, MEASURED unit costs,
estimates), budget-gated resumable execution in priority order B, C, A, D, E, and the report.

Reuses the C4 context (src/diagnostics/runner.Ctx: verified artifact loading, local memory-mapped mirror, ledger-based budget) and
the C4 stop policy: leakage / alignment violations raise Critical and stop; other failures are recorded and the next investigation
runs. Each investigation starts only if its measured estimate x max(1, observed/estimated ratio so far) x margin fits in the
remaining 3.5 CU minus the report reserve; otherwise it is recorded as skipped_budget (lower-priority ones may still fit).
"""

import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from ..diagnostics import artifacts as AR
from ..diagnostics import runner as RN
from ..validation import folds as VF
from . import cells as CE
from . import config as C


class Ctx(RN.Ctx):
    def __init__(s, out, cache, root, device="cuda", settings=None, log=print, data=None, t0=None):
        super().__init__(out, cache, root, device, dict(C.SETTINGS, **(settings or {})), log, data=data, t0=t0)


def entry(inv):
    from . import sharing, spatial, specialization, targets, transitions
    return {"A": specialization.run, "B": spatial.run, "C": targets.run, "D": transitions.run, "E": sharing.run}[inv]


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
    S, log = ctx.S, ctx.log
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
            eligible_target_indices(t["origins"], C.H, task, t["masks"]["full"], b, a)          # Critical if an eligible target leaves
            for hi, h in enumerate(C.H):
                same = RN.compare_target_rows(D, task, t, hi, eligible_target_indices(t["origins"], C.H, task, t["masks"]["full"], b, a)[0])
                checks.append(dict(fold=fold, task=task, check=f"stored targets equal cache targets h={h}", ok=same))
                if not same:
                    raise AR.Critical(f"STOP: stored targets of {fold}/{task} h={h} differ from the cache (alignment)")
            sec, k = _timed(lambda: ctx.load(fold, task))
            load_s += sec
            for mid in AR.C.C3_MODELS + AR.C.C3B_MODELS:
                av = [r for r in ctx.art.rows if r["model"] == mid and r["fold"] == fold and r["task"] == task]
                cover.append(dict(fold=fold, task=task, model=mid, job_state=av[0]["state"] if av else "absent",
                                  source=av[0]["source"] if av else None, verified=bool(k and mid in k["preds"]),
                                  eligible_cells=int(t["masks"]["full"].sum()), used_cells=int(t["masks"]["full"].sum()) if k and mid in k["preds"] else 0))
            ctx.free()
    import pandas as pd
    pd.DataFrame(checks).to_csv(pre / "contract_checks.csv", index=False)
    COV = pd.DataFrame(cover); COV.to_csv(pre / "prediction_coverage.csv", index=False)
    pd.DataFrame(ctx.art.failures).to_csv(pre / "excluded_artifacts.csv", index=False)
    prof = profile(ctx)
    est = estimate(ctx, prof)
    plan = dict(utc=RN.utc(), checks_ok=int(sum(c["ok"] for c in checks)), checks=len(checks), coverage_verified=int(COV.verified.sum()),
                coverage_rows=len(COV), prediction_load_seconds=round(load_s, 1), unit_seconds=prof, estimates_minutes=est,
                estimate_basis="measured unit costs on F1 (B: one fit set + one evaluation chunk; C: one representation fit + chunk; "
                               "A: one conditional gate fit; D: one per-state fit + chunk; pilot: training-step time), scaled by counts",
                budget_units_used_estimate=round(ctx.budget.units(), 3), budget_minutes_left=round(ctx.budget.remaining_minutes(), 1),
                audit=summ)
    RN.jdump(plan, pre / "preflight.json")
    ctx.budget.event("preflight_done", "preflight", minutes_left=plan["budget_minutes_left"])
    log(f"preflight: {plan['checks_ok']}/{plan['checks']} checks; coverage {plan['coverage_verified']}/{plan['coverage_rows']}; "
        f"estimates (min) {est}; {plan['budget_minutes_left']} min left")
    return plan


def profile(ctx):
    """Measured unit costs on F1 (each guarded; a failure leaves the conservative default)."""
    from . import pilot as PI, spatial as SP, targets as TG, transitions as TR, specialization as SPZ
    S, D = ctx.S, ctx.D
    out = {}
    E = ctx.R.folds["F1"]["train"][1]
    try:
        F = ctx.features("F1", "departures")
        fx = SP.Feats(F, D, S["corrupt_bins"])
        fo = CE.fit_origins(E, 4, S["fit_days"], S["fit_stride"], F.dev)
        from ..diagnostics.spatial import build_graphs
        sec_g, (Wn, Graw, _) = _timed(lambda: build_graphs(ctx, "F1", k=S["graph_k"], seed=S["seed"]))
        Wd = {g: Wn[g] for g in ("geo", "od_out", "od_in", "resid", "func", "rand_deg", "rand_dist")}
        Wd["network"] = Wn["geo"]

        def fitset():
            Xo, dv, ur = fx.own(fo, 4, None)
            y = D.flows[fo + 3, :, 0].reshape(-1); w = D.fv[fo + 3][:, None].expand(-1, D.N).reshape(-1)
            return {p: SP.G.fit(SP.block(p, Xo, dv, ur, torch.ones_like(ur), Wd).reshape(len(y), -1), y, w, "poisson", ridge=S["ridge"],
                                iters=S["newton_iters"]) for p in SP.predictor_names(list(Wd))}
        sec_fit, P = _timed(fitset)
        k = ctx.load("F1", "departures")
        a0 = ctx.R.folds["F1"]["validation"][0]
        rr = np.flatnonzero(k["masks"]["full"][:, 2].any(-1))[:384]
        nd = int(((k["origins"] - a0) // 96).max()) + 1
        names = list(Wd)
        cor = SP._draw((len(rr), D.N), S["corrupt_frac"], 7, F.dev)
        sec_chunk = sum(_timed(lambda c=c: SP.eval_chunk(fx, P, Wd, names, k, 2, 4, rr, c, Graw["geo"] > 0, a0, nd, {}, {}, "F1", "departures"))[0]
                        for c in (None, cor)) * 384 / max(len(rr), 1)
        out.update(B_graphs=round(sec_g, 2), B_fitset=round(sec_fit, 2), B_chunk=round(sec_chunk, 2))
        del P; ctx.free()
    except Exception as e:                                                    # noqa: BLE001
        out["B_error"] = repr(e)[:200]
    try:
        F = ctx.features("F1", "departures")
        fo = CE.fit_origins(E, 4, S["fit_days"], S["fit_stride"], F.dev)

        def reps():
            X = F.build(TG.GROUPS, fo, 4).reshape(len(fo) * D.N, -1)
            return TG.fit_reps(X, D.flows[fo + 3, :, 0].reshape(-1), D.flows[fo + 3, :, 1].reshape(-1),
                               D.fv[fo + 3][:, None].expand(-1, D.N).reshape(-1), S["ridge"], S["newton_iters"])
        out["C_fit"] = round(_timed(reps)[0], 2)
        dy = TR.Dyn(ctx, "F1")
        out["D_fit"] = round(_timed(lambda: TR.fit_fold(dy, 4, S))[0], 2)
        n = 500_000
        rng = np.random.default_rng(0)
        Z = np.stack([rng.integers(0, SPZ.LEVELS[v], n) for v in SPZ.VARS], 1); Pp = rng.random((n, 7)).astype(np.float32); y = rng.random(n).astype(np.float32)
        out["A_gate_500k"] = round(_timed(lambda: SPZ.fit_gate(Z, Pp, y, "departures", SPZ.VARS, S, D.flows.device))[0], 2)
        ctx.free()
    except Exception as e:                                                    # noqa: BLE001
        out["CDA_error"] = repr(e)[:200]
    try:
        R = ctx.R
        ie = E - 1344
        v = R.dd.view(R.fold_state(ie))
        net = PI.Net(PI.TASK_CONFIGS["independent"], {"encD": 64, "encA": 64, "encS": 64}).to(v.device)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        g = torch.Generator().manual_seed(0)

        def steps(n=3):
            for _ in range(n):
                b = PI.get_batch(v, torch.randint(3000, ie - 13, (S["pilot_batch"],), generator=g).to(v.device), (0, ie), True)
                L = PI.loss_terms(PI.forward(net, b), b)
                opt.zero_grad(); sum(L.values()).backward(); opt.step()
        steps(1)
        out["pilot_step_3enc"] = round(_timed(steps)[0] / 3, 3)
        del net, opt; ctx.free()
    except Exception as e:                                                    # noqa: BLE001
        out["pilot_error"] = repr(e)[:200]
    return out


def estimate(ctx, u):
    S = ctx.S
    nf = len(S["folds"])
    chunks = 2976 / 384                                                     # evaluation chunks of 384 origins per outer month
    B = nf * (u.get("B_graphs", 20) + 2 * len(S["spatial_h"]) * (u.get("B_fitset", 15) + chunks * u.get("B_chunk", 6))) * 1.2 / 60
    pilot_c = u.get("pilot_step_3enc", 0.3) * (5 / 3) * S["pilot_steps"] * len(S["pilot_seeds"]) * 1.2 / 60
    Cm = nf * len(C.H) * (u.get("C_fit", 8) + chunks * 1.0) / 60 + pilot_c
    A = 3 * (nf - 1) * len(C.H) * (u.get("A_gate_500k", 5) * S["gate_fit_cells"] / 5e5 * 2 + 10) / 60 + 3
    Dm = nf * len(C.H) * (u.get("D_fit", 8) + chunks * 2.0) / 60
    E = u.get("pilot_step_3enc", 0.3) * (3 + 1 + 2 + 2) / 3 * S["pilot_steps"] * len(S["pilot_seeds"]) * 1.6 / 60
    post = 1.5                                                               # tables, registered comparisons, figures, checkpoint
    return {k: round(v + post, 1) for k, v in dict(B=B, C=Cm, A=A, D=Dm, E=E).items()}


def diagnostic(ctx):
    log = ctx.log
    status = {}
    est = (AR.jload(ctx.out / "preflight" / "preflight.json", {}) or {}).get("estimates_minutes", {}) or {}
    for inv in [x for x in C.ORDER if x in ctx.S["run"]]:
        prev = ctx.progress.get(inv, {})
        if prev.get("status") == "done" and ctx.S.get("resume", True):
            log(f"[{inv}] already done ({prev.get('utc')}); skipped"); status[inv] = "done (resumed)"; continue
        pm = RN.planned_minutes(ctx, inv, est)
        left = ctx.budget.remaining_minutes() - ctx.S["reserve_minutes"]
        if pm is not None and pm[0] > left:
            msg = f"estimated {pm[0]:.1f} min (calibration x{pm[1]:.2f}) > {left:.1f} min available before the report reserve"
            ctx.mark(inv, status="skipped_budget", message=msg)
            ctx.budget.event("skipped_budget", inv, planned_minutes=round(pm[0], 1), available_minutes=round(left, 1))
            status[inv] = "skipped_budget"; log(f"[{inv}] not started: {msg}"); continue
        log(f"[{inv}] {C.TITLES[inv]} ..." + (f" (planned {pm[0]:.1f} min)" if pm else ""))
        t0 = time.time()
        try:
            ctx.budget.check(inv)
            ctx.keep.setdefault("partial", {}).pop(inv, None)
            findings, figs = entry(inv)(ctx)
            part = ctx.keep.get("partial", {}).get(inv)
            if part:                                                        # completed parts kept; findings labelled PARTIAL
                for f_ in findings:
                    f_["note"] = f"PARTIAL ({part}); " + f_.get("note", "")
                ctx.mark(inv, status="partial_budget_stop", seconds=round(time.time() - t0, 1), findings=findings, figures=figs, message=part)
                ctx.budget.event("partial_budget_stop", inv, message=part[:300])
                status[inv] = "partial_budget_stop"; log(f"[{inv}] stopped by the budget ({part}); completed parts and findings kept")
                ctx.budget.save(); ctx.free(); continue
            ctx.mark(inv, status="done", seconds=round(time.time() - t0, 1), findings=findings, figures=figs)
            status[inv] = "done"
            log(f"[{inv}] done in {time.time() - t0:.0f} s; {len(findings)} findings, {len(figs)} figures")
        except AR.Critical:
            ctx.mark(inv, status="critical_stop", seconds=round(time.time() - t0, 1), traceback=traceback.format_exc()[-3000:])
            raise
        except RN.BudgetStop as e:
            ctx.mark(inv, status="budget_stop", seconds=round(time.time() - t0, 1), message=str(e))
            status[inv] = "budget_stop"; log(f"[{inv}] {e}; continuing only with investigations that still fit")
        except Exception as e:                                            # noqa: BLE001
            ctx.mark(inv, status="failed", seconds=round(time.time() - t0, 1), error=repr(e)[:500], traceback=traceback.format_exc()[-4000:])
            status[inv] = "failed"; log(f"[{inv}] FAILED: {e!r} (recorded; continuing)")
        ctx.budget.save()
        ctx.free()
    if ctx.keep.get("figure_failures"):
        RN.jdump(ctx.keep["figure_failures"], ctx.out / "preflight" / "figure_failures.json")
    import pandas as pd
    pd.DataFrame(ctx.art.failures).to_csv(ctx.out / "preflight" / "excluded_artifacts.csv", index=False)
    return status


def execute(mode, cache, root, device, drive_out, settings, proj=None, package_zip=None, log=print, gpu=None, ver=None, t0=None, data=None):
    """mode: 'preflight' | 'default' (preflight + investigations) | 'diagnostic' (investigations; preflight if missing) | 'report'."""
    from . import report
    if mode not in ("preflight", "default", "diagnostic", "report"):
        raise ValueError(mode)
    t0 = t0 or time.time()
    ctx = Ctx(drive_out, cache, root, device, settings, log, data=data, t0=t0)
    RN.jdump(dict(utc=RN.utc(), mode=mode, settings=ctx.S, gpu=gpu, cache_verification=ver, c45_code_hash=C.code_hash(proj),
                  package_sha256=RN._sha(package_zip)), ctx.out / "config" / f"session_{RN.utc().replace(':', '')}_{mode}.json")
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


def main(mode, drive_in, drive_out, settings=None, proj="/content/c45proj", package_zip=None, log=print, t0=None):
    """Colab entry point (NVIDIA L4 only; verified UM-C0-003 cache restored from MyDrive/UM-C1-001)."""
    from ..research import setup
    from ..research.common import require_l4
    device, gpu = require_l4()
    t0 = t0 or time.time()
    cache, root, ver = setup.prepare(drive_in, proj=proj, log=log)
    return execute(mode, cache, root, device, drive_out, settings or {}, proj, package_zip, log, gpu, ver, t0)
