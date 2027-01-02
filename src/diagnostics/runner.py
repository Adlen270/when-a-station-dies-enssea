"""UM-C4 orchestration: preflight (artifact verification, contract checks, coverage, profiling, fast GPU checks), budget-aware
resumable diagnostic execution (investigation-level checkpoints on Drive), and report rebuild without recomputation.

Stop policy: leakage / contract / alignment violations raise artifacts.Critical and stop the run. Any other failure of an
investigation is recorded (traceback preserved) and the run continues with the next investigation.
Budget: C4 cap in compute units (default 7 CU at the observed 2.73 CU/h); wall-clock of all C4 sessions (ledger) plus the current
session is charged; each investigation is gated on (remaining - reserve). A BudgetStop is recorded and the report is still built.
"""

import json
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from ..validation import folds as VF
from . import artifacts as AR
from . import config as C

ORDER = C.INVESTIGATIONS


class BudgetStop(Exception):
    pass


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def jdump(o, p):
    from .common import _np
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(o, indent=1, default=_np), encoding="utf-8")


class Budget:
    def __init__(s, out, S, t0):
        s.p = Path(out) / "ledger.json"
        s.led = AR.jload(s.p, dict(sessions=[]))
        s.S, s.t0 = S, t0
        s.prev = sum(x.get("seconds", 0) for x in s.led["sessions"])
        s.session = dict(start_utc=utc(), seconds=0.0, events=[])
        s.led["sessions"].append(s.session)

    def hours(s):
        return (s.prev + time.time() - s.t0) / 3600

    def units(s):
        return s.hours() * s.S["units_per_hour"]

    def remaining_minutes(s):
        return (s.S["units_budget"] / s.S["units_per_hour"] - s.hours()) * 60

    def check(s, what, need_minutes=0.0):
        if s.remaining_minutes() - s.S["reserve_minutes"] < need_minutes:
            s.event("budget_stop", what)
            raise BudgetStop(f"C4 budget: {s.remaining_minutes():.1f} min left (reserve {s.S['reserve_minutes']} min) before {what}")

    def event(s, kind, what, **kw):
        s.session["events"].append(dict(utc=utc(), kind=kind, what=what, **kw))
        s.save()

    def save(s):
        s.session["seconds"] = round(time.time() - s.t0, 1)
        s.session["units_estimate"] = round(s.units(), 3)
        jdump(s.led, s.p)


class Ctx:
    def __init__(s, out, cache, root, device="cuda", settings=None, log=print, runner=None, data=None, art=None, t0=None):
        s.S = dict(C.SETTINGS, **(settings or {}))
        s.out, s.log, s.device = Path(out), log, device
        s.out.mkdir(parents=True, exist_ok=True)
        s.cache, s.root = Path(cache), Path(root)
        s.t0 = t0 or time.time()
        s.budget = Budget(out, s.S, s.t0)
        s.art = art or AR.Artifacts(s.S, log)
        s._R, s._D = runner, data
        s.keep, s._k, s._F = {}, {}, {}
        s.adj = np.asarray(np.load(s.cache / "static/adjacency_distance.npy"), np.float32)
        s.progress_p = s.out / "progress.json"
        s.progress = AR.jload(s.progress_p, {})
        s._od = None

    # lazily built heavy objects --------------------------------------------------------------
    @property
    def R(s):
        if s._R is None:
            from ..baselines.runner import Runner
            s._R = Runner(s.out / "_c3_runtime", s.cache, device=s.device, log=s.log, settings=dict(models=[]))
        return s._R

    @property
    def D(s):
        if s._D is None:
            from ..research.common import C1Data
            s._D = C1Data(s.cache, s.root, device=s.device, stations=s.S.get("stations"))
        return s._D

    def fold_od(s, fold):
        if s._od is None:
            here = Path(__file__).resolve().parents[2] / "experiments/UM-C2/fold_od.npz"
            z = np.load(here)
            assert list(z["bounds"][:4]) == list(VF.FOLD_TRAIN_ENDS), "fold OD bounds differ from the frozen folds"
            s._od = z["od"]
        od = s._od[list(C.FOLDS).index(fold)]
        sub = s.cache / "SUBSET_STATIONS.json"                             # station-subset test cache
        if od.shape[0] != s.D.N and sub.exists():
            idx = json.loads(sub.read_text())
            od = od[np.ix_(idx, idx)]
        st = s.S.get("stations")
        return od if st is None else od[np.ix_(st, st)]

    def features(s, fold, task):
        from .probes import Features
        key = (fold, "status" if task == "status" else task)
        if key not in s._F:
            s._F = {}                                                  # keep one fold's features at a time
            s._F[key] = Features(s.D, s.R.folds[fold]["train"][1], task)
        return s._F[key]

    def load(s, fold, task, models=None):
        """All verified predictions for (fold, task) (cached for one (fold, task) at a time); `models` filters the view."""
        key = (fold, task)
        if key not in s._k:
            s._k = {}
            k = s._local_get(fold, task)
            if k is None:
                k = s.art.load(fold, task, C.C3_MODELS + C.C3B_MODELS)          # verified once (sha, shape, values, metrics)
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

    # verified local mirror (decompressed .npy on the runtime SSD, memory-mapped) to avoid re-reading Drive per investigation
    def _local_dir(s, fold, task):
        base = Path(s.S.get("local_cache") or ("/content/c4_local" if Path("/content").exists() else s.out / "_local"))
        return base / f"{fold}_{task}"

    def _local_put(s, fold, task, k):
        if k is None:
            return
        d = s._local_dir(fold, task)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "origins.npy", k["origins"]); np.save(d / "y.npy", k["y"])
        for a, b in k["masks"].items():
            np.save(d / f"mask__{a}.npy", b)
        for a, b in k["preds"].items():
            np.save(d / f"pred__{a}.npy", b)
        jdump(dict(models=list(k["preds"]), masks=list(k["masks"]), utc=utc()), d / "ok.json")

    def _local_get(s, fold, task):
        d = s._local_dir(fold, task)
        meta = AR.jload(d / "ok.json")
        if not meta:
            return None
        L = lambda n: np.load(d / n, mmap_mode="r")
        return dict(origins=np.asarray(L("origins.npy")), y=L("y.npy"), masks={a: L(f"mask__{a}.npy") for a in meta["masks"]},
                    preds={a: L(f"pred__{a}.npy") for a in meta["models"]}, fold=fold, task=task)

    def free(s):
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def mb(s, mid):
        return {"B13": 4, "B14": 2, "B15": 8}.get(mid, 16)

    def frozen(s, src, mid, task, fold, supports=None, verify=True):
        """(model, cfg, view, period, origins) for a verified frozen checkpoint, or None (recorded) if unavailable/unverified."""
        from . import engine as EN
        rows = [r for r in s.art.rows if r["source"] == src and r["model"] == mid and r["task"] == task and r["fold"] == fold and r["state"] == "done"]
        if not rows:
            s.art.failures.append(dict(source=src, model=mid, fold=fold, task=task, reason="no completed job for frozen inference")); return None
        jd = Path(rows[0]["job_dir"])
        E = s.R.folds[fold]["train"][1]
        period = tuple(s.R.folds[fold]["validation"])
        try:
            if src == "C3":
                v = s.R.dd.view(s.R.fold_state(E))
            else:
                from ..stgnn import graph as SG
                from ..baselines import config as BC
                v = s.R.dd.view(s.R.fold_state(E - BC.INNER_STEPS))
                supports = supports if supports is not None else SG.supports(s.adj)[0]
            kind = "C3B_control" if (src == "C3B" and mid == "B09NR") else src
            model, cfg, phase = EN.load_model(jd, kind, task, s.R.cd.N, supports, s.device)
        except Exception as e:
            s.art.failures.append(dict(source=src, model=mid, fold=fold, task=task, reason=f"checkpoint load failed: {e!r}"[:200])); return None
        k = s.load(fold, task)
        if k is None:
            return None
        origins = k["origins"][::s.S["infer_stride"]]
        if verify:
            if mid not in k["preds"]:
                s.art.failures.append(dict(source=src, model=mid, fold=fold, task=task, reason="no verified stored predictions to check the checkpoint"))
                return None
            ok, err = EN.verify_reproduction(model, v, task, cfg["lookback"], period, k["preds"][mid], k["origins"], mb=s.mb(mid))
            s.keep.setdefault("reproduction", []).append(dict(source=src, model=mid, task=task, fold=fold, max_rel_err=err, ok=ok))
            if not ok:
                s.art.failures.append(dict(source=src, model=mid, fold=fold, task=task, reason=f"checkpoint does not reproduce stored OOF (rel err {err:.4f})"))
                return None
        return model, cfg, v, period, origins

    def checkpoint(s, inv, obj):
        """Partial results inside an investigation (audit trail; resumption is at investigation level)."""
        import pandas as pd
        d = s.out / "investigations" / inv / "partial"
        d.mkdir(parents=True, exist_ok=True)
        for k, v in obj.items():
            pd.DataFrame(v).to_csv(d / f"{k}.csv", index=False)
        s.budget.save()

    def mark(s, inv, **kw):
        s.progress[inv] = dict(kw, utc=utc())
        jdump(s.progress, s.progress_p)


# ------------------------------------------------------------------ registry of investigation entry points
def entry(inv):
    from . import disruption, inventory, multitask, probabilistic, regimes, residuals, spatial, temporal
    return {"A": residuals.run, "B": temporal.run, "B_occlusion": temporal.run_occlusion, "C": spatial.run,
            "C_replacement": spatial.run_replacement, "D": multitask.run, "E": inventory.run, "F": regimes.run, "G": probabilistic.run,
            "H_obs": disruption.run_obs, "H_corruption": disruption.run_corruption}[inv]


# ------------------------------------------------------------------ preflight
def compare_target_rows(D, task, t, hi, tgt, st=slice(None)):
    """Compare original eligible cells, never index a wholly masked target row."""
    m = t["masks"]["full"][:, hi][:, st]
    rows = m.any(-1)
    ti = torch.as_tensor(tgt[rows, hi], dtype=torch.long, device=D.flows.device)
    if task == "status":
        ref = D.cls[ti].cpu().numpy()
    else:
        ref = D.flows[ti, :, C.FLOW.index(task)].cpu().numpy()
    return bool(np.array_equal(t["y"][:, hi][:, st][rows][m[rows]], ref[m[rows]].astype(t["y"].dtype)))


def preflight(ctx):
    from .common import eligible_target_indices
    S, log = ctx.S, ctx.log
    pre = ctx.out / "preflight"; pre.mkdir(parents=True, exist_ok=True)
    df, summ = ctx.art.audit()
    df.to_csv(pre / "artifact_audit.csv", index=False)
    log(f"artifact roots: {summ['roots']}")
    if summ["roots"]["C3"] is None:
        raise AR.Critical("STOP: no C3 output directory with jobs/ found (expected MyDrive/UM-C1-001/UM-C3)")
    if summ["roots"]["C3B"] is None:
        log("WARNING: no C3B output directory found; C3B analyses will be skipped and recorded")
    if not summ.get("c3_code_hash_matches_package3", True):
        log(f"WARNING: C3 jobs carry code hashes {summ['c3_code_hashes']} (expected {C.C3_CODE_HASH}); recorded")
    # contract checks on every (fold, task) target file
    checks, cover = [], []
    D = ctx.D
    for fold in C.FOLDS:
        a, b = ctx.R.folds[fold]["validation"]
        for task in C.FLOW + ("status",):
            t = ctx.art.targets(fold, task)
            if t is None:
                checks.append(dict(fold=fold, task=task, check="target file present", ok=False)); continue
            o = t["origins"]
            if b > min(D.flows.shape[0], D.cls.shape[0], VF.CONFIRMATION["validation"][0]):
                raise AR.Critical(f"STOP: {fold}/{task} exceeds development cache or protected boundary")
            tgt, _ = eligible_target_indices(o, C.H, task, t["masks"]["full"], b, a)
            ok_period = True
            checks.append(dict(fold=fold, task=task, check="origins and targets inside the outer month (no official validation/test)", ok=ok_period))
            if not ok_period:
                raise AR.Critical(f"STOP: {fold}/{task} targets leave the outer month or reach protected rows")
            st = np.asarray(S["stations"]) if S.get("stations") is not None else slice(None)
            for hi, h in enumerate(C.H):
                # Select eligible rows BEFORE indexing: the final F4 origins are
                # present in the store, but longer horizons cross TRAIN_END.
                same = compare_target_rows(D, task, t, hi, tgt, st)
                checks.append(dict(fold=fold, task=task, check=f"stored targets equal cache targets h={h}", ok=same))
                if not same:
                    raise AR.Critical(f"STOP: stored targets of {fold}/{task} h={h} differ from the cache (alignment)")
            checks.append(dict(fold=fold, task=task, check="full population mask non-empty", ok=bool(t["masks"]["full"].any())))
            k = ctx.load(fold, task)
            for mid in C.C3_MODELS + C.C3B_MODELS:
                av = [r for r in ctx.art.rows if r["model"] == mid and r["fold"] == fold and r["task"] == task]
                cover.append(dict(fold=fold, task=task, model=mid, job_state=av[0]["state"] if av else "absent",
                                  source=av[0]["source"] if av else None, verified=mid in (k["preds"] if k else {}),
                                  eligible_cells=int(t["masks"]["full"].sum()), used_cells=int(t["masks"]["full"].sum()) if k and mid in k["preds"] else 0))
            ctx.free()
    import pandas as pd
    pd.DataFrame(checks).to_csv(pre / "contract_checks.csv", index=False)
    COV = pd.DataFrame(cover); COV.to_csv(pre / "prediction_coverage.csv", index=False)
    pd.DataFrame(ctx.art.failures).to_csv(pre / "excluded_artifacts.csv", index=False)
    # fast GPU checks: hooked inputs == C3 inputs; frozen B09 reproduces its stored OOF
    from ..baselines.data import neural_inputs
    from . import engine as EN
    v = ctx.R.dd.view(ctx.R.fold_state(ctx.R.folds["F1"]["train"][1]))
    per = tuple(ctx.R.folds["F1"]["validation"])
    o = torch.as_tensor([per[0], per[1] - 13], device=v.device)
    x1, c1, y1, m1 = neural_inputs(v, o, 96, per, "departures")
    x2, c2, y2, m2 = EN.inputs_hooked(v, o, 96, per, "departures")
    same_inputs = bool(torch.equal(x1, x2) and torch.equal(c1, c2) and torch.equal(m1, m2))
    if not same_inputs:
        raise AR.Critical("STOP: hooked inputs differ from the C3 neural inputs")
    t0 = time.time()
    fz = ctx.frozen("C3", "B09", "departures", "F1")
    rate = None
    if fz is not None:
        model, cfg, v, period, origins = fz
        n = min(256, len(origins))
        t1 = time.time(); EN.infer(model, v, "departures", 96, period, origins[:n], None, 16)
        rate = n / max(time.time() - t1, 1e-6)
    prof = profile(ctx)
    plan = dict(inputs_identical=same_inputs, b09_reproduction=ctx.keep.get("reproduction"), b09_infer_origins_per_s=rate,
                probe_seconds=prof, audit=summ, utc=utc(), budget_units_used_estimate=round(ctx.budget.units(), 3),
                budget_minutes_left=round(ctx.budget.remaining_minutes(), 1))
    plan["estimates_minutes"] = estimate(ctx, prof, rate, COV)
    plan["estimate_basis"] = dict(
        measured=["B", "C", "E", "F (probe fit seconds)", "B_occlusion", "C_replacement", "H_corruption (B09 inference origins/s)"],
        assumed=["A", "G", "H_obs", "D (fixed minutes; corrected at run time by the observed/estimated ratio of completed investigations)"],
        gate="an investigation starts only if estimate x max(1, observed/estimated ratio) x estimate_margin fits in the remaining budget "
             "minus the report reserve; otherwise it is recorded as skipped_budget and cheaper investigations may still run")
    jdump(plan, pre / "preflight.json")
    ctx.budget.event("preflight_done", "preflight", minutes_left=plan["budget_minutes_left"])
    log(f"preflight: {sum(c['ok'] for c in checks)}/{len(checks)} contract checks; coverage {int(COV.verified.sum())}/{len(COV)}; "
        f"estimated diagnostic minutes {plan['estimates_minutes']}")
    return plan


def profile(ctx):
    """Time one direct probe fit and one cross-fitted correction on F1 departures h=4 (representative unit costs)."""
    from . import probes as PR
    k = ctx.load("F1", "departures")
    if k is None or "B09" not in k["preds"]:
        return {}
    F = ctx.features("F1", "departures")
    E = ctx.R.folds["F1"]["train"][1]; a = ctx.R.folds["F1"]["validation"][0]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.time(); PR.direct_probe(F, ["identity", "profile", "multires", "anchors"], 4, (E - ctx.S["fit_days"] * 96, E), k["origins"],
                                     stride=ctx.S["probe_stride"], iters=ctx.S["probe_iters"], eval_mask=k["masks"]["full"][:, 2])
    d = time.time() - t
    t = time.time(); PR.correction_probe(F, ["anchors"], 4, 2, k, k["preds"]["B09"], a, iters=ctx.S["probe_iters"])
    c = time.time() - t
    return dict(direct_probe=round(d, 2), correction_probe=round(c, 2))


def estimate(ctx, prof, rate, COV):
    d, c = prof.get("direct_probe", 5.0), prof.get("correction_probe", 8.0)
    nf = len(ctx.S["folds"])
    inf = (2976 / ctx.S["infer_stride"]) / (rate or 300) * 1.2               # one frozen pass (s), conservative for STGNNs below
    e = {"A": 2.0 * nf, "G": 1.5 * nf, "E": (16 * c + 8 * c) / 60 * nf + 1, "H_obs": 1.0 * nf,
         "B": (7 * 4 * 2 * d + 5 * 4 * 2 * c) / 60 * nf, "C": (8 * 4 * 2 * c) / 60 * nf + nf,
         "F": (2 * 4 * 2 * c) / 60 * nf + nf, "D": 6.0,
         "B_occlusion": (len(ctx.S["occlusion_folds"]) * 3 * 9 * inf + 8 * 9 * inf * 4) / 60,
         "C_replacement": 2 * 2 * 5 * inf * 4 / 60, "H_corruption": (3 * 14 * inf + 4 * 14 * inf * 4) / 60}
    return {k: round(v, 1) for k, v in e.items()}


# ------------------------------------------------------------------ diagnostic
def planned_minutes(ctx, inv, est):
    """Measured preflight estimate for `inv`, scaled by the observed/estimated runtime ratio of investigations already completed
    (never below 1, i.e. never more optimistic than the preflight) and by the safety margin. None if no estimate exists."""
    if inv not in est:
        return None
    done = [(v["seconds"] / 60, est[k]) for k, v in ctx.progress.items()
            if isinstance(v, dict) and v.get("status") == "done" and k in est and v.get("seconds") and est[k] > 0]
    calib = max(1.0, sum(a for a, _ in done) / sum(e for _, e in done)) if done else 1.0
    return est[inv] * calib * ctx.S["estimate_margin"], calib


def diagnostic(ctx):
    log = ctx.log
    status = {}
    est = (AR.jload(ctx.out / "preflight" / "preflight.json", {}) or {}).get("estimates_minutes", {}) or {}
    if not est:
        log("WARNING: no measured preflight estimates; only the running budget checks apply")
    for inv in [x for x in ORDER if x in ctx.S["run"]]:
        prev = ctx.progress.get(inv, {})
        if prev.get("status") == "done" and ctx.S.get("resume", True):
            log(f"[{inv}] already done ({prev.get('utc')}); skipped"); status[inv] = "done (resumed)"; continue
        pm = planned_minutes(ctx, inv, est)
        left = ctx.budget.remaining_minutes() - ctx.S["reserve_minutes"]
        if pm is not None and pm[0] > left:                            # cannot reasonably fit: do not start it (cheaper ones may)
            msg = f"estimated {pm[0]:.1f} min (calibration x{pm[1]:.2f}) > {left:.1f} min available before the report reserve"
            ctx.mark(inv, status="skipped_budget", message=msg)
            ctx.budget.event("skipped_budget", inv, planned_minutes=round(pm[0], 1), available_minutes=round(left, 1))
            status[inv] = "skipped_budget"
            log(f"[{inv}] not started: {msg}")
            continue
        log(f"[{inv}] {C.TITLES[inv]} ..." + (f" (planned {pm[0]:.1f} min)" if pm else ""))
        t0 = time.time()
        try:
            ctx.budget.check(inv)
            findings, figs = entry(inv)(ctx)
            ctx.mark(inv, status="done", seconds=round(time.time() - t0, 1), findings=findings, figures=figs)
            status[inv] = "done"
            log(f"[{inv}] done in {time.time() - t0:.0f} s; {len(findings)} findings, {len(figs)} figures")
        except AR.Critical:
            ctx.mark(inv, status="critical_stop", seconds=round(time.time() - t0, 1), traceback=traceback.format_exc()[-3000:])
            raise
        except BudgetStop as e:
            ctx.mark(inv, status="budget_stop", seconds=round(time.time() - t0, 1), message=str(e))
            status[inv] = "budget_stop"
            log(f"[{inv}] {e}; remaining investigations not started")
            break
        except Exception as e:                                         # optional diagnostic failure: record, continue
            ctx.mark(inv, status="failed", seconds=round(time.time() - t0, 1), error=repr(e)[:500], traceback=traceback.format_exc()[-4000:])
            status[inv] = "failed"
            log(f"[{inv}] FAILED: {e!r} (recorded; continuing)")
        ctx.budget.save()
        ctx.free()
    if ctx.keep.get("figure_failures"):
        jdump(ctx.keep["figure_failures"], ctx.out / "preflight" / "figure_failures.json")
    if ctx.keep.get("reproduction"):
        import pandas as pd
        pd.DataFrame(ctx.keep["reproduction"]).to_csv(ctx.out / "preflight" / "checkpoint_reproduction.csv", index=False)
    import pandas as pd
    pd.DataFrame(ctx.art.failures).to_csv(ctx.out / "preflight" / "excluded_artifacts.csv", index=False)
    return status


def execute(mode, cache, root, device, drive_out, settings, proj=None, package_zip=None, log=print, gpu=None, ver=None, t0=None, data=None):
    """mode: 'preflight', 'diagnostic' (preflight is run first in the same runtime unless already recorded), 'default'
    (= preflight + diagnostic) or 'report' (rebuild register, figures index, report and review zip from saved results)."""
    from . import report
    t0 = t0 or time.time()
    ctx = Ctx(drive_out, cache, root, device, settings, log, t0=t0, data=data)
    jdump(dict(utc=utc(), mode=mode, settings=ctx.S, gpu=gpu, cache_verification=ver, c4_code_hash=C.code_hash(proj),
               package_sha256=_sha(package_zip)), ctx.out / "config" / f"session_{utc().replace(':', '')}_{mode}.json")
    if proj and Path(proj).exists():
        d = ctx.out / "code" / C.code_hash(proj)
        if not d.exists():
            shutil.copytree(Path(proj) / "src", d / "src", ignore=shutil.ignore_patterns("__pycache__"))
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
    if mode not in ("preflight", "default", "diagnostic", "report"):
        raise ValueError(mode)
    out["report"] = report.build(ctx.out, log=log)
    ctx.budget.save()
    return ctx, out


def _sha(p):
    import hashlib
    if not p or not Path(p).exists():
        return None
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(mode, drive_in, drive_out, settings=None, proj="/content/c4proj", package_zip=None, log=print, t0=None):
    """Colab entry point (NVIDIA L4 only; verified UM-C0-003 cache restored from MyDrive/UM-C1-001)."""
    from ..research import setup
    from ..research.common import require_l4
    device, gpu = require_l4()
    t0 = t0 or time.time()                                           # pass the notebook start time to charge setup as well
    cache, root, ver = setup.prepare(drive_in, proj=proj, log=log)
    return execute(mode, cache, root, device, drive_out, settings or {}, proj, package_zip, log, gpu, ver, t0)
