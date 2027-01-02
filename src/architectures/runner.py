"""UM-C5 runner = the verified C3 Runner (preflight, contract + boundary checks, run_job: evaluation, coverage gates, OOF store,
ledger, failure records, resume) with the C5 neural step, job keys, profiling cost model and budget gate.

Modes: 'profile' (default; checks + real-loss L4 profiling of every architecture x task on F4, <= 30 min, cost model and
schedule; no architecture ranking), 'full' (the 36 principal jobs; refuses to start unless approved_full=True and the profile
estimate fits the GPU-hour cap), 'report' (rebuild tables/figures/review archive from saved jobs, no training).
"""

import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..baselines import config as BC
from ..baselines import evaluate as EV
from ..baselines import store
from ..baselines.runner import Runner, jdump, jload, snapshot_code, utc
from ..contract.loader import ContractData
from . import checks as CK
from . import config as C
from . import features as FT
from . import models as M
from . import train as TR
from .train import BudgetStop, is_oom

C3_CANDIDATES = ("/content/drive/MyDrive/UM-C1-001/UM-C3", "/content/drive/MyDrive/UM-C3")


def find_c3(explicit=None, extra=()):
    for c in ([explicit] if explicit else []) + list(extra) + list(C3_CANDIDATES):
        if c and (Path(c) / "jobs").is_dir():
            return Path(c)
    return None


class C5Runner(Runner):
    def __init__(s, out, cache=None, root=None, device="cuda", log=print, settings=None, **kw):
        S = {**C.SETTINGS, **(settings or {})}
        super().__init__(out, cache, root, device, log=log, settings=S, **kw)
        s.code5 = C.code_hash()
        for mid in list(C.PRINCIPAL) + list(C.A3_VARIANTS):                 # names for the shared C3 run_job log line (runtime only)
            BC.MODELS.setdefault(mid, dict(name=C.arch_config(mid)["name"], family="c5"))
        s._banks, s._adj = None, None
        s.t_session0 = time.time()                                          # execute() sets the notebook start (setup included)
        s._schedule, s._full_ready, s._c3t = None, False, {}
        for d in ("profile", "report"):
            (s.out / d).mkdir(exist_ok=True)

    # ------------------------------------------------------------------ registry / keys
    def models(s):
        return list(s.S["models"])

    def key(s, mid, task, fold, seed):
        cfg = C.arch_config(mid, s.S["capacity"])
        cfg["train"].update(max_epochs=s.S["max_epochs"], patience=s.S["patience"])
        return BC.job_key(cfg, task, fold, seed, s.code5, s.data, s.split), cfg

    def banks(s):
        if s._banks is None:
            t0 = time.time()
            s._banks = FT.make_banks(s.dd, s.S["tasks"])
            s.lg(f"    profile banks built in {time.time() - t0:.1f} s ({sum(b.nbytes() for b in s._banks.values()) / 2 ** 30:.2f} GB)")
        return s._banks

    def graph_arrays(s):
        if s._adj is None:
            s._adj = np.asarray(s.cd.adjacency("distance"))
        return s._adj, s.dist

    def inp(s, task):
        banks = s.banks()
        return lambda v, t, period, freeze, fm=None: FT.c5_inputs(v, s.dd, banks, t, period, task, freeze, fm)

    def maker(s, cfg, task):
        adj, dist = s.graph_arrays() if cfg.get("graph", "none") not in ("none", "self", "network") else (None, None)
        return lambda: M.build(cfg, task, s.cd.N, adj, dist)

    def micro_batch(s, mid, task, v, cfg, make):
        p = s.out / "config" / "autotune_c5.json"
        at = jload(p, {})
        k = f"{mid}/{task}/{cfg['capacity']}/{s.dd.device.type}"
        if k not in at:
            mb, rows = TR.autotune(make, s.inp(task), v, task, s.folds["F4"]["train"] if not s.test else (0, s.dd.T // 2), log=s.lg)
            at[k] = dict(micro_batch=mb, rows=rows, utc=utc()); jdump(at, p)
        return at[k]["micro_batch"]

    # ------------------------------------------------------------------ the C5 neural step (called by the C3 run_job)
    def _neural(s, mid, task, E, val, cfg, seed, jd, check):
        ie = E - C.INNER_STEPS
        st_in, st = s.fold_state(ie), s.fold_state(E)
        v_in, v = s.dd.view(st_in), s.dd.view(st)
        make = s.maker(cfg, task)
        inp = s.inp(task)
        mb = s.micro_batch(mid, task, v, cfg, make)
        tr = cfg["train"]
        ck = jd / "ckpt"
        oom_log = []
        while True:
            try:
                _, h_in, best = TR.train_phase(make, inp, v_in, task, cfg, (0, ie), tr["max_epochs"], seed, mb, ck, "inner", log=s.lg,
                                               holdout=(ie, E), patience=tr["patience"], check=check)
                if best < 1:
                    raise RuntimeError("inner phase produced no finite holdout loss")
                model, h_ref, _ = TR.train_phase(make, inp, v, task, cfg, (0, E), best, seed, mb, ck, "refit", log=s.lg, check=check)
                t1 = time.time()
                pred, y, m = TR.predict(model, inp, v, task, val, E, max(2 * mb, 4))
                pred_seconds = time.time() - t1
                break
            except Exception as e:                                          # noqa: BLE001
                if not is_oom(e) or mb == 1:
                    raise
                oom_log.append(dict(micro_batch=mb, error=repr(e)[:200], utc=utc()))
                mb //= 2
                s.lg(f"    OOM: retrying from the last checkpoint with micro-batch {mb} (effective batch unchanged)")
                s.free()
        fold = next(f for f, d in s.folds.items() if d["train"][1] == E and tuple(d["validation"]) == tuple(val))
        ident = s.verify_job_targets(fold, task, y, m)                       # raises (job fails closed) on any difference
        torch.save(model.state_dict(), jd / "final_model.pt")
        hist = h_in + h_ref
        pd.DataFrame(hist).to_csv(jd / "curves.csv", index=False)
        (jd / "model_summary.txt").write_text(f"{cfg}\n\n{model}\n\nparameters: {M.n_params(model)}\n", encoding="utf-8")
        cap, pat = tr["max_epochs"], tr["patience"]
        hl = [r["holdout_loss"] for r in h_in]
        reason = ("early_stop_patience" if len(h_in) < cap else "epoch_cap_still_improving" if best == cap
                  else "patience_exhausted_at_cap" if cap - best >= pat else "epoch_cap")
        if s.S.get("robustness"):
            s.robustness(model, inp, v, task, val, E, mb, jd)
        return pred, y, m, dict(_hist=hist, stop_reason=reason, epoch_cap=cap, patience=pat, best_holdout_loss=float(min(hl)),
                                cap_reached_still_improving=reason == "epoch_cap_still_improving", best_epoch=best,
                                epochs_inner=len(h_in), epochs_refit=len(h_ref), micro_batch=mb, effective_batch=tr["effective_batch"],
                                optimizer_updates=int(sum(r["steps"] for r in hist)), n_params=M.n_params(model), capacity=cfg["capacity"],
                                oom_retries=oom_log, inner_seconds=round(sum(r["seconds"] + r.get("holdout_seconds", 0) for r in h_in), 1),
                                refit_seconds=round(sum(r["seconds"] for r in h_ref), 1), predict_seconds=round(pred_seconds, 1),
                                amp_skipped_steps=int(sum(r.get("amp_skipped_steps", 0) for r in hist)),
                                fold_state_inner=st_in.fingerprint(), fold_state=st.fingerprint(), c5_code_hash=s.code5,
                                perf_hash=C.perf_hash(), key_identity=ident)

    def robustness(s, model, inp, v, task, val, E, mb, jd):
        """Inference-only input corruption on the frozen final model (requires robustness=True; separate approval):
        the last k recent flow bins of every station are treated as unavailable. Clean evaluation is untouched."""
        fold, mid = jd.name.split("_")[0], jd.parts[-3]
        ectx = s.eval_ctx(fold, task)
        for name, k in (("gap_1h", 4), ("gap_3h", 12)):
            fm = lambda o, k=k: torch.arange(C.LOOKBACK, device=o.device)[None].expand(len(o), -1) < C.LOOKBACK - k
            pred, y, m = TR.predict(model, inp, v, task, val, E, max(2 * mb, 4), fm)
            rows, _ = EV.evaluate(ectx, np.asarray(pred, np.float32), y, m, dict(model=mid, task=task, fold=fold, seed=0))
            pd.DataFrame(rows).assign(corruption=name).to_csv(jd / f"robust_{name}_metrics.csv", index=False)

    # ------------------------------------------------------------------ C5 checks on the real cache (station subset)
    def c5_checks(s, n_stations=64):
        prev = jload(s.out / "preflight" / "c5_checks.json")
        if prev and prev.get("code_hash") == s.code5 and prev.get("data_hash") == s.data and prev.get("all_passed"):
            s.lg("C5 checks: already passed for this code/data hash")
            return prev
        t0 = time.time()
        st = np.sort(np.argsort(s.dist[s.cd.N // 2])[:n_stations]) if s.cd.N > n_stations else np.arange(s.cd.N)
        keys = ("flows", "flow_time_valid", "status", "status_class", "age_min", "trips_since", "reliability", "cls_valid", "calendar", "weather")
        arr = {k: (np.asarray(getattr(s.cd, k))[:, st] if np.ndim(getattr(s.cd, k)) >= 2 and k not in ("calendar", "weather") else np.asarray(getattr(s.cd, k)))
               for k in keys}
        sub = ContractData.from_arrays(**arr, static=np.asarray(s.cd.static)[st], capacity_ref=np.asarray(s.cd.capacity_ref)[st], norm=s.cd.norm)
        rows = []
        for fold in ("F1", "F4"):                                            # F4: the final development boundary
            f = s.folds[fold]
            rows += [dict(r, fold=fold) for r in CK.run(sub, f["train"][1], f["validation"], device=str(s.dd.device), log=s.lg)]
        par = {}
        if s.dd.device.type == "cuda":
            f = s.folds["F4"]
            par = CK.parity(sub, f["train"][1], f["validation"])
            rows.append(dict(check="CPU/GPU parity of C5 inputs (<= 1e-5) and forward passes (<= 1e-4)", fold="F4",
                             passed=bool(max(v for k, v in par.items() if k.startswith("inputs")) <= 1e-5
                                         and max(v for k, v in par.items() if not k.startswith("inputs")) <= 1e-4), detail=json.dumps(par)))
        res = dict(utc=utc(), code_hash=s.code5, data_hash=s.data, stations=st.tolist(), checks=rows, parity=par,
                   all_passed=all(r["passed"] for r in rows), seconds=round(time.time() - t0, 1))
        jdump(res, s.out / "preflight" / "c5_checks.json")
        s.charge("c5_checks", time.time() - t0)
        if not res["all_passed"]:
            raise SystemExit("STOP: C5 checks failed (training blocked): " + "; ".join(r["check"] for r in rows if not r["passed"]))
        s.lg(f"C5 checks: {len(rows)}/{len(rows)} passed ({res['seconds']} s)")
        return res

    # ------------------------------------------------------------------ profiling and cost model
    PROF_FINITE = ("finite_train_loss", "finite_holdout_loss", "finite_predictions")

    def _profile_ok(s, r):
        return r.get("status") == "ok" and all(bool(r.get(k)) for k in s.PROF_FINITE) and np.isfinite(r.get("step_seconds", np.nan)) \
            and r["step_seconds"] > 0 and np.isfinite(r.get("predict_seconds_per_origin", np.nan)) and np.isfinite(r.get("holdout_seconds_per_origin", np.nan))

    def profile(s):
        """Real-loss L4 profiling of every architecture x task on F4 (largest fold), full 1,200 stations. Each unit is isolated
        (OOM -> retry with a smaller inference batch; any failure is recorded, the others continue) and checkpointed to
        profile_units.csv immediately; a rerun keeps the successful units of the same code/data/device and profiles only the rest.
        A capacity is recommended only if all nine architecture/task units succeeded with finite measurements, all 36 job
        estimates exist, and spent (setup, checks, profiling, previous sessions) + schedule + report reserve fits the cap."""
        t_start = time.time()
        lim = s.S["profile_minutes"] * 60
        pu = s.out / "profile" / "profile_units.csv"
        ident = dict(code_hash=s.code5, data_hash=s.data, device=s.dd.device.type, n_stations=s.cd.N)
        old = pd.read_csv(pu).to_dict("records") if pu.exists() else []
        rows = [r for r in old if s._profile_ok(r) and all(str(r.get(k)) == str(v) for k, v in ident.items())]
        if rows:
            s.lg(f"profile: reusing {len(rows)} completed units from an earlier session")
        f4 = s.folds["F4"]; E = f4["train"][1]; ie = E - C.INNER_STEPS; val = f4["validation"]
        caps = ["standard"]
        try:
            for cap in caps:
                for mid in s.models():
                    for task in s.S["tasks"]:
                        if any(r["model"] == mid and r["task"] == task and r["capacity"] == cap for r in rows):
                            continue
                        if time.time() - t_start > lim * 0.85:
                            rows.append(dict(model=mid, task=task, capacity=cap, status="skipped_time", **ident)); continue
                        rows.append(dict(s._profile_isolated(mid, task, C.arch_config(mid, cap), ie, E, val), **ident))
                        pd.DataFrame(rows).to_csv(pu, index=False)                      # checkpoint every unit
                if cap == "standard" and "reduced" not in caps:
                    st = s._capacity_status(pd.DataFrame(rows), "standard")
                    if not (st["complete"] and st["fits"]):
                        caps.append("reduced")
        finally:
            prof = pd.DataFrame(rows)
            if len(prof):
                prof.to_csv(pu, index=False)
            s.charge("profile", time.time() - t_start, kind="profile")
            ok = prof[[s._profile_ok(r) for r in prof.to_dict("records")]] if len(prof) else prof
            est = pd.concat([s.cost_model(ok[ok.capacity == c]) for c in ok.capacity.unique()], ignore_index=True) if len(ok) else pd.DataFrame()
            est.to_csv(s.out / "profile" / "cost_estimate.csv", index=False)
            summ = s._profile_summary(prof, est, time.time() - t_start)
        return summ

    def _profile_isolated(s, mid, task, cfg, ie, E, val):
        base = dict(model=mid, task=task, capacity=cfg["capacity"])
        for attempt, scale in enumerate((2, 1)):                             # inference batch = scale x micro-batch
            try:
                return dict(s._profile_unit(mid, task, cfg, ie, E, val, scale), status="ok", attempt=attempt)
            except Exception as e:                                          # noqa: BLE001  one unit never aborts the profile
                oom = is_oom(e)
                if s.dd.device.type == "cuda":
                    torch.cuda.empty_cache()
                s.lg(f"    profile {mid}/{task}/{cfg['capacity']} {'OOM' if oom else 'failed'} (attempt {attempt}): {repr(e)[:200]}")
                if not oom or scale == 1:
                    return dict(base, status="oom" if oom else "failed", error=repr(e)[:300], attempt=attempt)

    def _profile_unit(s, mid, task, cfg, ie, E, val, scale=2):
        dev = s.dd.device
        v_in, v = s.dd.view(s.fold_state(ie)), s.dd.view(s.fold_state(E))
        make, inp = s.maker(cfg, task), s.inp(task)
        t0 = time.time(); s.peak_reset()
        mb = s.micro_batch(mid, task, v_in, cfg, make)
        tmp = s.out / "profile" / "tmp"
        TR.train_phase(make, inp, v_in, task, cfg, (0, ie), 1, 0, mb, tmp, "warm", log=lambda *a: None, max_steps=2)
        n = s.S["profile_steps"]
        model, h, _ = TR.train_phase(make, inp, v_in, task, cfg, (0, ie), 1, 0, mb, tmp, "prof", log=lambda *a: None, max_steps=n)
        step_s = h[-1]["seconds"] / max(h[-1]["steps"], 1)
        hb = max(mb * scale, 1)
        nh = s.S["profile_holdout_batches"] * hb
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()
        hl = TR.holdout_loss(model, inp, v_in, task, (ie, ie + nh), ie, hb)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        hold_s = (time.time() - t1) / nh
        t1 = time.time()
        pred, y, m = TR.predict(model, inp, v, task, (val[0], val[0] + nh), E, hb)
        pred_s = (time.time() - t1) / nh
        pk = s.peaks()
        return dict(model=mid, task=task, capacity=cfg["capacity"], n_params=M.n_params(model), micro_batch=mb, step_seconds=step_s,
                    steps_measured=h[-1]["steps"], holdout_seconds_per_origin=hold_s, predict_seconds_per_origin=pred_s,
                    finite_train_loss=bool(np.isfinite(h[-1]["train_loss"])), finite_holdout_loss=bool(np.isfinite(hl)),
                    finite_predictions=bool(np.isfinite(pred).all()), amp_skipped=h[-1]["amp_skipped_steps"],
                    unit_seconds=round(time.time() - t0, 1), **{k: pk.get(k) for k in ("peak_alloc_gb", "peak_reserved_gb")})

    def cost_model(s, prof):
        if prof is None or not len(prof):
            return None
        c3 = s._c3_eval_seconds()
        out = []
        for r in prof.itertuples():
            for fold in s.S["folds"]:
                E = s.folds[fold]["train"][1]; ie = E - C.INNER_STEPS; a, b = s.folds[fold]["validation"]
                inner_steps, refit_steps = math.ceil(ie / 16), math.ceil(E / 16)
                ep_in = inner_steps * r.step_seconds + C.INNER_STEPS * r.holdout_seconds_per_origin
                ev = c3.get((r.task, fold), 120.0)
                pred = (b - a) * r.predict_seconds_per_origin
                upper = s.S["max_epochs"] * ep_in + s.S["max_epochs"] * refit_steps * r.step_seconds + pred + ev
                ti, tr_ = min(s.S["typical_inner_epochs"], s.S["max_epochs"]), min(s.S["typical_refit_epochs"], s.S["max_epochs"])
                typical = ti * ep_in + tr_ * refit_steps * r.step_seconds + pred + ev
                out.append(dict(model=r.model, task=r.task, fold=fold, capacity=r.capacity, upper_s=upper * s.S["margin"], typical_s=typical,
                                upper_raw_s=upper, upper_margin_hours=upper * s.S["margin"] / 3600, typical_hours=typical / 3600,
                                eval_seconds_assumed=ev, oof_mb=(b - a) * C.NH * s.cd.N * (3 if r.task == "status" else 1) * 4 / 2 ** 20))
        return pd.DataFrame(out)

    def _c3_eval_seconds(s):
        """Measured C3 evaluation seconds per (task, fold) for B09 (CPU evaluation cost is architecture-independent)."""
        c3 = find_c3(s.S.get("c3_dir"), (str(Path(s.S.get("evidence_dir", "")) / "results/UM-C3"),))
        out = {}
        if c3 is not None:
            for d in (c3 / "jobs" / "B09").glob("*/*/done.json"):
                j = json.loads(d.read_text(encoding="utf-8"))
                out[(j["task"], j["fold"])] = float(j.get("eval_seconds", 120.0))
        return out

    def _capacity_status(s, prof, cap, est=None):
        """complete = all len(models) x len(tasks) units ok with finite measurements AND (if est given) every job estimate exists."""
        need = {(m, t) for m in s.models() for t in s.S["tasks"]}
        okr = [r for r in prof.to_dict("records") if r.get("capacity") == cap and s._profile_ok(r)] if len(prof) else []
        got = {(r["model"], r["task"]) for r in okr}
        n_jobs = len(need) * len(s.S["folds"])
        n_est = 0 if est is None or not len(est) else len(est[est.capacity == cap].drop_duplicates(["model", "task", "fold"]))
        complete = need <= got and (est is None or n_est == n_jobs)
        spent = s.spent_hours(); reserve = s.S["report_reserve_hours"]
        sched = float(est[est.capacity == cap].upper_margin_hours.sum()) if est is not None and len(est) else float("nan")
        typ = float(est[est.capacity == cap].typical_hours.sum()) if est is not None and len(est) else float("nan")
        remaining = s.S["budget_gpu_hours"] - spent - reserve
        return dict(complete=bool(complete), units_ok=len(got), units_needed=len(need), missing=sorted(f"{m}/{t}" for m, t in need - got),
                    job_estimates=n_est, jobs_needed=n_jobs, spent_hours=round(spent, 3), report_reserve_hours=reserve,
                    remaining_hours=round(remaining, 3), upper_margin_hours=sched, typical_hours=typ,
                    fits=bool(complete and np.isfinite(sched) and sched <= remaining))

    def _profile_summary(s, prof, est, seconds):
        cap = s.S["budget_gpu_hours"]
        caps = list(prof.capacity.unique()) if len(prof) else []
        rec = {c: s._capacity_status(prof, c, est) for c in caps}
        lines = ["# UM-C5 profiling report (no architecture ranking)\n",
                 f"Profiling wall clock {seconds / 60:.1f} min (limit {s.S['profile_minutes']} min). Device {s.dd.device}; {s.cd.N} stations; "
                 f"F4 boundary; effective batch 16 origins; real Poisson / CE losses; fp16 autocast with fp32 losses.\n",
                 f"Budget: cap {cap} GPU-h; already spent {s.spent_hours():.2f} h (setup, checks, profiling, earlier sessions; ledger.json); "
                 f"report reserve {s.S['report_reserve_hours']} h. A capacity fits only if it is completely profiled (9/9 units, "
                 f"{len(s.models()) * len(s.S['tasks']) * len(s.S['folds'])} job estimates) and spent + schedule (upper x margin) + reserve <= cap.\n"]
        from ..diagnostics.report import md_table
        if len(prof):
            lines += ["## Units\n", md_table(prof.drop(columns=[c for c in ("code_hash", "data_hash") if c in prof]).round(4)), "\n"]
        if len(est):
            per = est.groupby(["capacity", "model"])[["upper_margin_hours", "typical_hours"]].sum().round(2)
            lines += ["## Projected schedule (upper = 8 inner + 8 refit epochs, x margin; typical = 5 + 4 epochs)\n", per.to_string(), "\n",
                      f"OOF storage (float32): {est[est.capacity == est.capacity.iloc[0]].oof_mb.sum() / 1024:.2f} GB per capacity setting.\n"]
        lines += ["## Capacity status\n"] + [f"- {c}: complete {v['complete']} ({v['units_ok']}/{v['units_needed']} units, {v['job_estimates']}/"
                                             f"{v['jobs_needed']} job estimates{'; missing ' + ', '.join(v['missing']) if v['missing'] else ''}); "
                                             f"schedule upper {v['upper_margin_hours']:.2f} h vs remaining {v['remaining_hours']:.2f} h; fits {v['fits']}"
                                             for c, v in rec.items()]
        bad = prof[prof.status != "ok"] if len(prof) and "status" in prof else pd.DataFrame()
        if len(bad):
            lines.append("\n**Units not measured:** " + ", ".join(f"{r.model}/{r.task}/{r.capacity} ({r.status})" for r in bad.itertuples()) + "\n")
        choice = "standard" if rec.get("standard", {}).get("fits") else "reduced" if rec.get("reduced", {}).get("fits") else None
        lines.append(f"\n**Recommendation:** {'capacity ' + choice if choice else 'NONE: no completely profiled capacity fits the cap (rerun profile to complete missing units, or request a budget decision); full training is blocked'}"
                     " (decision by Amine after ChatGPT review; full training does not start automatically).\n")
        (s.out / "profile" / "PROFILE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
        summ = dict(utc=utc(), code_hash=s.code5, seconds=round(seconds, 1), capacities=rec, recommended_capacity=choice,
                    budget_gpu_hours=cap, units_not_measured=[f"{r.model}/{r.task}/{r.capacity}:{r.status}" for r in bad.itertuples()])
        jdump(summ, s.out / "profile" / "profile_summary.json")
        s.lg("profile: " + "; ".join(f"{c} complete={v['complete']} fits={v['fits']}" for c, v in rec.items()) + f"; recommended capacity {choice}")
        return summ

    # ------------------------------------------------------------------ budget gate for full training
    def spent_hours(s):
        """Wall-clock GPU-runtime hours: other sessions' ledger entries + this session's elapsed time since the notebook started
        (setup, checks, jobs, report; never less than what this session charged) + unledgered earlier time (the profile
        session's setup, not in its ledger)."""
        E_ = s.ledger["entries"]
        other = sum(e["seconds"] for e in E_ if e.get("session") != s.session)
        mine = sum(e["seconds"] for e in E_ if e.get("session") == s.session and e.get("what") != "session_overhead")
        return (other + max(time.time() - s.t_session0, mine)) / 3600 + s.S["prior_unledgered_hours"]

    def sync_overhead(s):
        """Persist this session's uncharged wall clock (setup, checks, report) so a disconnection never loses it."""
        E_ = s.ledger["entries"]
        mine = sum(e["seconds"] for e in E_ if e.get("session") == s.session and e.get("what") != "session_overhead")
        oh = max(0.0, time.time() - s.t_session0 - mine)
        for e in E_:
            if e.get("session") == s.session and e.get("what") == "session_overhead":
                e.update(seconds=round(oh, 2), utc=utc()); break
        else:
            E_.append(dict(what="session_overhead", seconds=round(oh, 2), utc=utc(), session=s.session, kind="overhead"))
        jdump(s.ledger, s.ledger_p)

    # ------------------------------------------------------------------ full-mode gates (all must pass before any job starts)
    def approved_config(s):
        return dict(s.S.get("approved_config") or C.APPROVED_FULL_CONFIG)

    def check_config(s):
        ap = s.approved_config()
        actual = dict(models=tuple(s.S["models"]), capacity=s.S["capacity"], tasks=tuple(s.S["tasks"]), folds=tuple(s.S["folds"]),
                      seeds=tuple(s.S["seeds"]), max_epochs=int(s.S["max_epochs"]), patience=int(s.S["patience"]),
                      budget_gpu_hours=float(s.S["budget_gpu_hours"]), n_stations=int(s.cd.N))
        norm = lambda v: tuple(v) if isinstance(v, (list, tuple)) else v
        diff = {k: (actual[k], ap.get(k)) for k in actual if norm(actual[k]) != norm(ap.get(k))}
        if diff:
            raise SystemExit("STOP: run settings differ from the approved C5 configuration (no partial plan is started): "
                             + "; ".join(f"{k} = {a} (approved {b})" for k, (a, b) in diff.items()))
        return actual

    def compatible_profile(s):
        """The measured profile units for the approved capacity: same data, device type and station count; code hash equal to the
        current one or listed in PROFILE_COMPAT with an unchanged perf_hash (cost-affecting code/constants identical)."""
        pu = s.out / "profile" / "profile_units.csv"
        if not pu.exists():
            raise SystemExit("STOP: no measured profile (profile/profile_units.csv); run MODE='profile' first")
        ph = C.perf_hash()
        okh = {s.code5} | {h for h, v in C.PROFILE_COMPAT.items() if v == ph}
        want = s.approved_config().get("profile_code_hash")
        P = pd.read_csv(pu)
        sel = [r for r in P.to_dict("records") if r.get("capacity") == s.S["capacity"] and s._profile_ok(r)
               and str(r.get("code_hash")) in okh and (want is None or str(r.get("code_hash")) in (want, s.code5))
               and str(r.get("data_hash")) == str(s.data) and str(r.get("device")) == s.dd.device.type and int(r.get("n_stations")) == s.cd.N]
        got = {(r["model"], r["task"]) for r in sel}
        need = {(m, t) for m in s.models() for t in s.S["tasks"]}
        if not need <= got:
            raise SystemExit(f"STOP: profile not compatible/complete for capacity {s.S['capacity']} (perf hash {ph}); missing "
                             + ", ".join(sorted(f"{m}/{t}" for m, t in need - got)) + ". Rerun MODE='profile'.")
        return pd.DataFrame(sel).drop_duplicates(["model", "task"], keep="last"), ph

    def prepare_full(s):
        """Config, profile-compatibility, C3 key-identity, storage and whole-schedule budget gates. Writes the recalculated
        schedule and the approved-run record. Any failure stops before the first job (never a silent partial plan)."""
        if not s.S.get("approved_full"):
            raise SystemExit("STOP: MODE='full' requires APPROVED_FULL = True")
        cfg = s.check_config()
        prof, ph = s.compatible_profile()
        sched = s.cost_model(prof)
        sched.to_csv(s.out / "profile" / "full_schedule.csv", index=False)
        s._schedule = sched
        ident = s.verify_c3_keys()
        pending = [(m, t, f) for m in s.models() for t in s.S["tasks"] for f in s.S["folds"] for sd in s.S["seeds"] if not s.is_done(m, t, f, sd)]
        need_h = sum(s.estimate(m, t, f) for m, t, f in pending) / 3600
        spent, res, cap = s.spent_hours(), s.S["report_reserve_hours"], s.S["budget_gpu_hours"]
        oof_gb = sum(float(sched[(sched.model == m) & (sched.task == t) & (sched.fold == f)].oof_mb.iloc[0]) for m, t, f in pending) / 1024
        need_gb = s.S["storage_factor"] * oof_gb + s.S["storage_extra_gb"]
        free_gb = shutil.disk_usage(s.out).free / 2 ** 30
        rec = dict(utc=utc(), approved=cfg, approved_config_hash=hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16],
                   c5_code_hash=s.code5, perf_hash=ph,
                   profile_code_hashes=sorted(set(prof.code_hash.astype(str))), pending_jobs=len(pending),
                   schedule_upper_hours_pending=round(need_h, 3), spent_hours=round(spent, 3), report_reserve_hours=res, cap_hours=cap,
                   fits=bool(spent + need_h + res <= cap), storage_need_gb=round(need_gb, 2), storage_free_gb=round(free_gb, 1),
                   c3_key_identity=ident["summary"])
        jdump(rec, s.out / "config" / f"full_gate_{s.session.replace(':', '')}.json")
        s.lg(f"full gate: {len(pending)} pending jobs, schedule {need_h:.2f} h (upper x margin, max {s.S['max_epochs']} epochs) + spent "
             f"{spent:.2f} h + reserve {res} h vs cap {cap} h; storage need {need_gb:.1f} GB, free {free_gb:.0f} GB")
        if free_gb < need_gb:
            raise SystemExit(f"STOP: Drive free space {free_gb:.1f} GB < required {need_gb:.1f} GB")
        if not rec["fits"]:
            raise SystemExit(f"STOP: the remaining schedule does not fit the cap ({spent:.2f} + {need_h:.2f} + {res} > {cap} h); "
                             "no job started; request a budget decision")
        s._full_ready = True
        return rec

    def run_full(s):
        if not s.S.get("approved_full"):
            return super().run_full()                                       # every job refused by gate() (recorded budget stop)
        if not s._full_ready:
            s.prepare_full()
        try:
            return super().run_full()
        finally:
            s.sync_overhead()

    def estimate(s, mid, task, fold):
        est = s._schedule
        if est is None:
            raise BudgetStop("full-mode gates not passed: no recalculated schedule")
        r = est[(est.model == mid) & (est.task == task) & (est.fold == fold) & (est.capacity == s.S["capacity"])]
        if not len(r):
            raise BudgetStop(f"no profile estimate for {mid}/{task}/{fold} at capacity {s.S['capacity']}")
        e = float(r["upper_s" if s.S["gate"] == "upper" else "typical_s"].iloc[0])
        ratios = []                                                         # observed / estimated for completed jobs of this model
        for d in (s.out / "jobs" / mid).glob("*/*/done.json"):
            j = json.loads(d.read_text(encoding="utf-8"))
            q = est[(est.model == mid) & (est.task == j["task"]) & (est.fold == j["fold"]) & (est.capacity == s.S["capacity"])]
            if len(q) and j.get("capacity") == s.S["capacity"]:
                ratios.append(j["seconds"] / float(q.upper_s.iloc[0]))
        return e * max([1.0] + ratios)

    def gate(s, mid, task, fold):
        if not s.S.get("approved_full"):
            raise BudgetStop("full training is not approved (set APPROVED_FULL = True only after the profiling review)")
        if not s._full_ready:
            raise BudgetStop("full-mode gates (configuration, profile, keys, storage, schedule) have not passed in this session")
        if s.S["session_hours"] and (time.time() - s.t_start) / 3600 > s.S["session_hours"]:
            raise BudgetStop("session time cap reached")
        s.sync_overhead()
        cap = s.S["budget_gpu_hours"]
        est = s.estimate(mid, task, fold) / 3600
        if s.spent_hours() + est + s.S["report_reserve_hours"] > cap:
            raise BudgetStop(f"{mid}/{task}/{fold}: spent {s.spent_hours():.2f} h + estimated {est:.2f} h + reserve "
                             f"{s.S['report_reserve_hours']} h > approved cap {cap} h")

    # ------------------------------------------------------------------ exact key / target / mask identity with the C3 baselines
    def c3_root(s):
        return find_c3(s.S.get("c3_dir"))

    def c3_targets(s, fold, task):
        k = (fold, task)
        if k not in s._c3t:
            c3 = s.c3_root()
            p = c3 / "targets" / f"{fold}_{task}.npz" if c3 is not None else None
            if p is None or not p.exists():
                s._c3t[k] = None
            else:
                t = np.load(p, allow_pickle=False)
                shp = tuple(t["shape"].tolist())
                s._c3t[k] = dict(path=str(p), sha256=store.sha256(p), origins=t["origins"], y=t["y"], shape=shp,
                                 masks={q: np.unpackbits(t[f"mask_{q}"])[:int(np.prod(shp))].reshape(shp).astype(bool)
                                        for q in t["populations"].tolist()})
        return s._c3t[k]

    def verify_c3_keys(s):
        """Before training: for every fold x task, the C5 evaluation keys (origins, station order, horizons) and every population
        mask must equal the C3 baseline targets file exactly."""
        rows = []
        for fold in s.S["folds"]:
            for task in s.S["tasks"]:
                t = s.c3_targets(fold, task)
                if t is None:
                    rows.append(dict(fold=fold, task=task, verified=False, reason="C3 targets file not found"))
                    continue
                ectx = s.eval_ctx(fold, task)
                o_ok = np.array_equal(np.asarray(ectx.origins), t["origins"])
                pops_ok = set(ectx.masks) == set(t["masks"])
                bad = [q for q in t["masks"] if q in ectx.masks and not np.array_equal(np.asarray(ectx.masks[q], bool), t["masks"][q])]
                rows.append(dict(fold=fold, task=task, verified=bool(o_ok and pops_ok and not bad), origins_equal=bool(o_ok),
                                 populations_equal=bool(pops_ok), masks_differing=",".join(bad), n_full=int(t["masks"]["full"].sum()),
                                 c3_targets_sha256=t["sha256"]))
        pd.DataFrame(rows).to_csv(s.out / "preflight" / "c3_key_identity.csv", index=False)
        summ = dict(verified=sum(r["verified"] for r in rows), total=len(rows))
        if summ["verified"] < len(rows):
            missing = [r for r in rows if r.get("reason")]
            if missing and not s.S["require_c3_targets"] and len(missing) == len(rows):
                s.lg("key identity: C3 targets unavailable (test mode); comparisons will be marked unverified")
            else:
                raise SystemExit("STOP: C5 evaluation keys/masks differ from (or cannot be checked against) the C3 baseline targets: "
                                 + "; ".join(f"{r['fold']}/{r['task']}" for r in rows if not r["verified"]))
        s.lg(f"key identity: {summ['verified']}/{summ['total']} fold x task evaluation key sets equal the C3 targets")
        return dict(rows=rows, summary=summ)

    def verify_job_targets(s, fold, task, y, m):
        """After prediction: the job's eligible mask must equal C3 'full' and the targets must be identical on it."""
        t = s.c3_targets(fold, task)
        if t is None:
            if s.S["require_c3_targets"]:
                raise RuntimeError(f"C3 targets for {fold}/{task} not found: key identity cannot be verified")
            return dict(verified=False, reason="C3 targets unavailable")
        m = np.asarray(m, bool); y = np.asarray(y)
        if m.shape != t["shape"] or not np.array_equal(m, t["masks"]["full"]):
            raise RuntimeError(f"{fold}/{task}: C5 eligible cells differ from the C3 'full' population")
        if not np.array_equal(np.rint(y[m]).astype(np.int64), t["y"][m].astype(np.int64)):
            raise RuntimeError(f"{fold}/{task}: C5 targets differ from the C3 targets on eligible cells")
        return dict(verified=True, c3_targets_sha256=t["sha256"], n_cells=int(m.sum()))

    # ------------------------------------------------------------------ fixed equal-weight B05/B09 flow blend (no training)
    def baseline_blend(s):
        c3 = find_c3(s.S.get("c3_dir"))
        if c3 is None or not (c3 / "predictions").is_dir():
            s.lg("blend: C3 OOF predictions not found on Drive; BLEND comparisons will be reported as missing")
            return "missing"
        for task in C.FLOW_TASKS:
            for fold in s.S["folds"]:
                jd = s.jobdir("BLEND", task, fold, 0)
                if (jd / "done.json").exists():
                    continue
                try:
                    a, b = store.load_oof(c3, "B05", fold, task), store.load_oof(c3, "B09", fold, task)
                except FileNotFoundError as e:
                    s.lg(f"blend {task}/{fold}: missing C3 OOF ({e})"); continue
                ectx = s.eval_ctx(fold, task)
                src = s.blend_sources(c3, fold, task, a, b)                    # raises on any mismatch
                if not (np.array_equal(a["origins"], b["origins"]) and np.array_equal(a["origins"], np.asarray(ectx.origins))):
                    raise SystemExit(f"STOP: blend {task}/{fold}: C3 OOF origins differ from the C5 evaluation keys")
                if not all(np.array_equal(a["masks"][q], np.asarray(ectx.masks[q], bool)) for q in ectx.masks):
                    raise SystemExit(f"STOP: blend {task}/{fold}: C3 eligible cells differ from the C5 evaluation population")
                pred = 0.5 * (a["values"] + b["values"])
                y = a["y"].astype(np.float32); m = ectx.masks["full"]
                rows, extras = EV.evaluate(ectx, pred, y, m, dict(model="BLEND", task=task, fold=fold, seed=0))
                jd.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(jd / "metrics.csv", index=False)
                np.savez_compressed(jd / "eval_extras.npz", **extras)
                jdump(dict(model="BLEND", task=task, fold=fold, seed=0, definition="0.5 * B05 + 0.5 * B09 (fixed, no fitting)",
                           sources=[a["meta"], b["meta"]], source_validation=src, key_identity=dict(verified=True, c3_targets_sha256=
                           src["targets_sha256"]), utc=utc()), jd / "done.json")
                s.lg(f"blend {task}/{fold}: evaluated")
        return "done"

    def blend_sources(s, c3, fold, task, a, b):
        """Validate both blend inputs: model/task/fold metadata, file SHA-256 equal to the C3 manifest, job key equal to the C3
        done.json, identical origins/horizons/shape, finite non-negative rates, and the shared targets file."""
        man = pd.read_csv(c3 / "predictions" / "MANIFEST.csv") if (c3 / "predictions" / "MANIFEST.csv").exists() else None
        out = {}
        for mid, z in (("B05", a), ("B09", b)):
            p = c3 / "predictions" / mid / f"{fold}_{task}_s0.npz"
            sha = store.sha256(p); meta = z["meta"]
            err = []
            if meta.get("model") != mid or meta.get("task") != task or meta.get("fold") != fold:
                err.append("metadata")
            if man is not None:
                r = man[man.path == f"predictions/{mid}/{fold}_{task}_s0.npz"]
                if not len(r) or r.sha256.iloc[-1] != sha:
                    err.append("manifest sha256")
            dj = c3 / "jobs" / mid / task / f"{fold}_s0" / "done.json"
            if dj.exists() and json.loads(dj.read_text(encoding="utf-8")).get("key") != meta.get("key"):
                err.append("job key")
            v = z["values"]
            if v.shape != z["masks"]["full"].shape or not np.isfinite(v).all() or (v < 0).any():
                err.append("values")
            if err:
                raise SystemExit(f"STOP: blend source {mid} {task}/{fold} failed validation: {', '.join(err)}")
            out[mid] = dict(sha256=sha, key=meta.get("key"), manifest=man is not None)
        if not (np.array_equal(a["horizons"], b["horizons"]) and a["values"].shape == b["values"].shape):
            raise SystemExit(f"STOP: blend {task}/{fold}: B05 and B09 shapes/horizons differ")
        t = s.c3_targets(fold, task)
        out["targets_sha256"] = t["sha256"] if t else None
        return out

    def report(s):
        from . import report as RP
        return RP.build(s.out, find_c3(s.S.get("c3_dir"), (str(Path(s.S.get("evidence_dir", "")) / "results/UM-C3"),)), log=s.lg)


def execute(mode, cache, root, device, gpu, ver, drive_out, settings, proj, package_zip=None, log=print, t0=None, contract_stations=64):
    """Everything main() does after the Colab-only steps; local verification calls this with a real station-subset cache."""
    if mode not in ("profile", "full", "report"):
        raise ValueError(mode)
    t0 = t0 or time.time()
    pkg_sha = store.sha256(package_zip) if package_zip and Path(package_zip).exists() else None
    r = C5Runner(drive_out, cache, root, device, log=log, settings=settings)
    r.t_session0 = t0                                                       # budget counts setup from the notebook start
    snapshot_code(drive_out, proj, package_zip)
    jdump(dict(utc=utc(), mode=mode, settings=r.S, gpu=gpu, cache_verification=ver, package_sha256=pkg_sha, c5_code_hash=r.code5,
               c3_code_hash=r.code, data_hash=r.data, split_hash=r.split, setup_seconds=round(time.time() - t0, 1)),
          Path(drive_out) / "config" / f"session_{r.session.replace(':', '')}_{mode}.json")
    out = {}
    try:
        r.preflight(pkg_sha)
        if mode == "full":                                                  # cheap gates first: nothing heavy runs on a wrong config
            if not r.S.get("approved_full"):
                raise SystemExit("STOP: MODE='full' requires APPROVED_FULL = True (after the profiling review and Amine's approval)")
            r.check_config(); r.compatible_profile()
        if mode in ("profile", "full"):
            r.contract_checks(n_stations=contract_stations)
            r.boundary_checks()
            r.c5_checks(n_stations=contract_stations)
        if mode == "profile":
            out["profile"] = r.profile()
        elif mode == "full":
            r.prepare_full()                                                # keys, storage, whole-schedule budget
            out["blend"] = r.baseline_blend()
            out["status"] = r.run_full()
        out["report"] = r.report()
    finally:
        r.sync_overhead()                                                   # setup / checks / report wall clock into the ledger
    return r, out


def main(mode, drive_in, drive_out, settings, proj="/content/c5proj", package_zip=None, log=print, t0=None):
    """Colab entry point (NVIDIA L4 only); the verified cache comes from MyDrive/UM-C1-001 (no re-upload)."""
    from ..research import setup
    from ..research.common import require_l4
    device, gpu = require_l4()
    t0 = t0 or time.time()
    cache, root, ver = setup.prepare(drive_in, proj=proj, log=log)
    return execute(mode, cache, root, device, gpu, ver, drive_out, settings, proj, package_zip, log, t0)
