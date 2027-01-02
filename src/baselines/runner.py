"""UM-C3 resumable runner: preflight -> contract checks (fail closed) -> pilot (real-loss profiling + cost model) ->
full portfolio under an approved GPU-hour cap -> report + review archive. Every job writes to MyDrive/UM-C3 immediately.

Job = (model, task, fold, seed). A job is skipped only if jobs/<model>/<task>/<fold>_s<seed>/done.json carries the same key
(sha of model config + code + data + split manifest + task/fold/seed). Neural jobs resume at epoch granularity.
"""

import gc
import json
import os
import platform
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..contract import spec
from ..contract.loader import ContractData
from ..contract.populations import Populations
from ..validation import folds as F
from ..validation.preprocess import fit_fold_state
from . import config as C
from . import evaluate as EV
from . import glm, monitor, naive, nets, quant, store, trees
from .data import DevData, origin_chunks, targets, truncate
from .train import BudgetStop, accumulate, autotune, is_oom, predict, train_phase

SETTINGS = dict(models="all", tasks=C.TASKS, folds=("F1", "F2", "F3", "F4"), seeds=(0,), max_epochs=C.TRAIN["max_epochs"],
                patience=C.TRAIN["patience"], budget_gpu_hours=None, session_hours=None, gate="upper", units_per_hour=None,
                units_before=None, oof_dtype="float32", quant_audit_dtype="float16", typical_inner_epochs=5, typical_refit_epochs=3)


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def jdump(o, p):
    from ..research.common import jdump as j
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    j(o, p)


def jload(p, default=None):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


class Runner:
    def __init__(s, out, cache=None, root=None, device="cuda", log=print, settings=None, cd=None, pops=None, folds=None,
                 dist_km=None, adj=None, data_hash=None, test=False):
        s.out, s.log, s.device, s.test = Path(out), log, device, test
        s.S = dict(SETTINGS, **(settings or {}))
        s.t_start = time.time()
        for d in ("jobs", "predictions", "targets", "tables", "figures", "logs", "pilot", "preflight", "config", "code"):
            (s.out / d).mkdir(parents=True, exist_ok=True)
        if cd is None:
            cd = ContractData(cache)
        s.cal_full = np.asarray(cd.calendar, np.float32)
        s.cd = truncate(cd) if cd.T > C.DEV_END else cd
        s.pops = pops if pops is not None else Populations(cache, s.cd)
        if s.pops.T != s.cd.T or s.pops.N != s.cd.N:                    # populations must index exactly the loaded rows
            raise SystemExit(f"STOP: population time/station axis {s.pops.T}x{s.pops.N} != data {s.cd.T}x{s.cd.N}")
        s.folds = F.FOLDS if folds is None else folds
        if not test:
            assert s.folds == F.FOLDS, "production runs use the frozen UM-C2 folds"
        s.dist = np.asarray(np.load(Path(cache) / "static/distance_km.npy")) if dist_km is None else dist_km
        adj = np.asarray(cd.adjacency("distance")) if adj is None else adj
        s.nbr = nets.sparse_neighbours(adj)
        import networkx as nx
        G = nx.from_numpy_array(np.asarray(adj, np.float64))
        s.geo_comm = np.zeros(s.cd.N, np.int64)
        for c, nodes in enumerate(sorted(nx.community.louvain_communities(G, seed=0), key=lambda z: -len(z))):
            s.geo_comm[list(nodes)] = c
        s.dd = DevData(s.cd, device, cal_full=s.cal_full)
        s.code = C.code_hash()
        if data_hash is None:
            m = json.loads((Path(cache) / "manifest.json").read_text(encoding="utf-8"))
            data_hash = C.sha16_bytes(C.canon(m["outputs"]).encode())
        s.data = data_hash
        s.split = F.manifest()["sha256_16"] if not test else C.sha16_bytes(C.canon(s.folds).encode())
        s._fs, s._ectx = {}, {}
        s.ledger_p = s.out / "ledger.json"
        s.ledger = jload(s.ledger_p, dict(entries=[]))
        s.session = utc()
        s.sampler = monitor.Sampler(cuda=s.dd.device.type == "cuda")
        s._samples = {}

    # ------------------------------------------------------------------ helpers
    def lg(s, msg):
        s.log(msg)
        with open(s.out / "logs" / "run_log.txt", "a", encoding="utf-8") as f:
            f.write(f"{utc()} {msg}\n")

    def spent_hours(s):
        return sum(e["seconds"] for e in s.ledger["entries"]) / 3600

    def charge(s, what, seconds, **kw):
        s.ledger["entries"].append(dict(what=what, seconds=round(float(seconds), 2), utc=utc(), session=s.session, **kw))
        jdump(s.ledger, s.ledger_p)

    def fold_state(s, end):
        if end not in s._fs:
            s._fs[end] = fit_fold_state(s.cd, end)
        return s._fs[end]

    def eval_ctx(s, fold, task):
        k = (fold, task)
        if k not in s._ectx:
            E = s.folds[fold]["train"][1]
            s._ectx[k] = EV.EvalContext(s.cd, s.pops, fold, s.folds[fold]["validation"], task, s.fold_state(E), s.geo_comm, s.dist)
        return s._ectx[k]

    def models(s):
        sel = s.S["models"]
        return [m for m in C.ORDER if sel == "all" or m in sel]

    def jobdir(s, mid, task, fold, seed):
        return s.out / "jobs" / mid / task / f"{fold}_s{seed}"

    def key(s, mid, task, fold, seed):
        cfg = C.model_config(mid)
        if cfg["family"] == "neural":
            cfg["train"].update(max_epochs=s.S["max_epochs"], patience=s.S["patience"])
        return C.job_key(cfg, task, fold, seed, s.code, s.data, s.split), cfg

    def is_done(s, mid, task, fold, seed):
        d = jload(s.jobdir(mid, task, fold, seed) / "done.json")
        return d is not None and d.get("key") == s.key(mid, task, fold, seed)[0]

    def peak_reset(s):
        if s.dd.device.type == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        s.sampler.reset()

    def peaks(s):
        out = s.sampler.window()                                       # host RSS peak, device-wide used peak (incl. XGBoost)
        if s.dd.device.type == "cuda":
            out.update(peak_alloc_gb=torch.cuda.max_memory_allocated() / 2 ** 30, peak_reserved_gb=torch.cuda.max_memory_reserved() / 2 ** 30)
        return out

    def sample_counts(s, fold, task):
        """Valid target cells per horizon for every window a model can learn from or be scored on (cached on Drive):
        inner (origins [0, E-1344), targets < E-1344), holdout ([E-1344, E), targets < E), refit ([0, E), targets < E), eval (outer month)."""
        k = (fold, task)
        if k in s._samples:
            return s._samples[k]
        p = s.out / "config" / "samples" / f"{fold}_{task}.json"
        rec = jload(p)
        if rec is None or rec.get("data_hash") != s.data:
            E = s.folds[fold]["train"][1]; ie = E - C.INNER_STEPS; val = s.folds[fold]["validation"]
            v = s.dd.view(s.fold_state(E))
            rec = dict(data_hash=s.data, fold=fold, task=task, windows=dict(inner=[0, ie, ie], holdout=[ie, E, E], refit=[0, E, E],
                                                                            eval=[val[0], val[1], val[1]]))
            for nm, (a, b, end) in rec["windows"].items():
                cnt = torch.zeros(C.NH, dtype=torch.float64, device=s.dd.device); n_or = 0
                for t in origin_chunks(a, b, 1024, s.dd.device):
                    _, m = targets(v, t, end, task); cnt += m.sum((0, 2)).double(); n_or += len(t)
                rec[nm] = {f"h{h}": int(c) for h, c in zip(C.H, cnt.tolist())}
                rec[nm]["origins"] = n_or
            jdump(rec, p)
        s._samples[k] = rec
        return rec

    def free(s):
        gc.collect()
        if s.dd.device.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ preflight
    def preflight(s, package_sha=None):
        import sys
        dev = s.dd.device
        info = dict(utc=utc(), session=s.session, device=str(dev), python=platform.python_version(), torch=torch.__version__,
                    cuda=torch.version.cuda, code_hash=s.code, data_hash=s.data, split_hash=s.split, package_sha256=package_sha,
                    settings=s.S, protected_rows_loaded=False, rows_on_device=s.dd.T, n_stations=s.cd.N)
        if dev.type == "cuda":
            p = torch.cuda.get_device_properties(dev)
            info.update(gpu=torch.cuda.get_device_name(dev), vram_gb=p.total_memory / 2 ** 30,
                        dev_arrays_gb=s.dd.base.nbytes() / 2 ** 30)
        try:
            import xgboost
            info["xgboost"] = xgboost.__version__
        except Exception as e:
            info["xgboost"] = f"unavailable: {e!r}"
        info["cupy"] = trees._cupy() is not None
        du = shutil.disk_usage(s.out)
        info["drive_free_gb"] = du.free / 2 ** 30
        info["oof_storage_estimate_gb"] = s.storage_estimate()
        jdump(info, s.out / "preflight" / f"preflight_{s.session.replace(':', '')}.json")
        s.lg(f"preflight: {info.get('gpu', dev)}; {s.cd.N} stations; rows [0, {s.dd.T}); Drive free {info['drive_free_gb']:.1f} GB; "
             f"OOF storage estimate {info['oof_storage_estimate_gb']:.1f} GB; xgboost {info['xgboost']}; cupy {info['cupy']}")
        return info

    def storage_estimate(s):
        b = 2 if s.S["oof_dtype"] == "float16" else 4                  # uncompressed upper bound; the pilot measures compressed sizes
        cells = sum(sp["validation"][1] - sp["validation"][0] for f, sp in s.folds.items() if f in s.S["folds"]) * C.NH * s.cd.N
        per_model = cells * b * (1 + 1 + 3)
        n_models = len([m for m in s.models() if C.MODELS[m]["family"] != "naive"]) + 1   # naive predictions compress to ~nothing
        return per_model * n_models * len(s.S["seeds"]) / 2 ** 30 * 0.9

    # ------------------------------------------------------------------ contract checks on the real training path
    def contract_checks(s, n_stations=64):
        from . import checks
        prev = jload(s.out / "preflight" / "contract_checks.json")
        if prev and prev.get("code_hash") == s.code and prev.get("data_hash") == s.data and prev.get("all_passed"):
            s.lg("contract checks: already passed for this code/data hash")
            return prev
        t0 = time.time()
        st = np.sort(np.argsort(s.dist[s.cd.N // 2])[:n_stations]) if s.cd.N > n_stations else np.arange(s.cd.N)
        keys = ("flows", "flow_time_valid", "status", "status_class", "age_min", "trips_since", "reliability", "cls_valid", "calendar", "weather")
        arr = {k: (np.asarray(getattr(s.cd, k))[:, st] if np.ndim(getattr(s.cd, k)) >= 2 and k not in ("calendar", "weather") else np.asarray(getattr(s.cd, k)))
               for k in keys}
        sub = ContractData.from_arrays(**arr, static=np.asarray(s.cd.static)[st], capacity_ref=np.asarray(s.cd.capacity_ref)[st], norm=s.cd.norm)
        f1 = s.folds["F1"]
        rows = checks.run(sub, f1["train"][1], f1["validation"], device=str(s.dd.device), lookback=16, log=s.lg)
        par = {}
        if s.dd.device.type == "cuda":
            par = checks.parity(sub, f1["train"][1], f1["validation"])
            rows.append(dict(check="CPU/GPU parity of C3 inputs, features, targets and naive predictions (max abs diff <= 1e-5)",
                             passed=bool(max(par.values()) <= 1e-5), detail=json.dumps(par)))
            s.lg(f"    [{'ok' if rows[-1]['passed'] else 'FAIL'}] CPU/GPU parity max {max(par.values()):.2e}")
        res = dict(utc=utc(), code_hash=s.code, data_hash=s.data, stations=st.tolist(), checks=rows, parity=par,
                   all_passed=all(r["passed"] for r in rows), seconds=round(time.time() - t0, 1))
        jdump(res, s.out / "preflight" / "contract_checks.json")
        s.charge("contract_checks", time.time() - t0)
        if not res["all_passed"]:
            raise SystemExit("STOP: C3 contract checks failed (training blocked): " + "; ".join(r["check"] for r in rows if not r["passed"]))
        s.lg(f"contract checks: {len(rows)}/{len(rows)} passed ({res['seconds']} s)")
        return res

    def boundary_checks(s):
        """Fail-fast split-boundary audit on the real data before any training (seconds). For every fold, task and window
        (inner, holdout, refit, eval) it compares the target masks of the training/prediction path at the first and last origins
        with an independent computation from the raw arrays (target index < window end, data validity), checks the C0 'full'
        population for the eval window (all origins) and records the first/last eligible origin per horizon."""
        prev = jload(s.out / "preflight" / "boundary_checks.json")
        if prev and prev.get("code_hash") == s.code and prev.get("data_hash") == s.data and prev.get("all_passed"):
            s.lg("boundary checks: already passed for this code/data hash")
            return prev
        t0 = time.time()
        rows, bad = [], []
        H = np.asarray(C.H)
        for fold in s.S["folds"]:
            E = s.folds[fold]["train"][1]; ie = E - C.INNER_STEPS; a, b = s.folds[fold]["validation"]
            v = s.dd.view(s.fold_state(E))
            for task in s.S["tasks"]:
                for win, (wa, wb) in dict(inner=(0, ie), holdout=(ie, E), refit=(0, E), eval=(a, b)).items():
                    o = np.unique(np.r_[np.arange(wa, min(wa + 2, wb)), np.arange(max(wb - 16, wa), wb)])
                    _, m = targets(v, torch.as_tensor(o, device=s.dd.device), wb, task)
                    m = m.cpu().numpy()                                  # (n, H, N)
                    k = o[:, None] + (H if task == "status" else H - 1)[None]
                    inb = k < wb
                    kc = np.where(inb, k, 0)                           # rows read only where the target lies inside the window
                    if task == "status":
                        exp = np.asarray(s.cd.cls_valid)[kc] & (np.asarray(s.cd.status_class)[kc] >= 0) & inb[..., None]
                    else:
                        exp = np.asarray(s.cd.flow_time_valid)[kc][..., None] & inb[..., None] & np.ones((1, 1, s.cd.N), bool)
                    ok = bool(np.array_equal(m, exp))
                    for hi, h in enumerate(C.H):
                        el = o[m[:, hi].any(-1)]
                        rows.append(dict(fold=fold, task=task, window=win, start=wa, end=wb, horizon=int(h),
                                         first_origin_checked=int(o[0]), last_origin_checked=int(o[-1]),
                                         last_eligible_origin=int(el.max()) if len(el) else None,
                                         bound=int(wb - h - (1 if task == "status" else 0)), match=ok))
                    if not ok:
                        bad.append(f"{fold}/{task}/{win}: {int((m != exp).sum())} target cells differ at the window boundary")
                ctx = s.eval_ctx(fold, task)                           # C0 populations over the whole outer month
                full = ctx.masks["full"]
                M = np.concatenate([targets(v, t, b, task)[1].cpu().numpy() for t in origin_chunks(a, b, 512, s.dd.device)])
                if not np.array_equal(M, full):
                    bad.append(f"{fold}/{task}: training-path eval mask differs from C0 full population in {int((M != full).sum())} cells")
        for r in rows:                                                  # no eligible origin may lie beyond its horizon bound
            if r["last_eligible_origin"] is not None and r["last_eligible_origin"] > r["bound"]:
                bad.append(f"{r['fold']}/{r['task']}/{r['window']}/h{r['horizon']}: eligible origin {r['last_eligible_origin']} > bound {r['bound']}")
        pd.DataFrame(rows).to_csv(s.out / "preflight" / "boundary_checks.csv", index=False)
        res = dict(utc=utc(), code_hash=s.code, data_hash=s.data, rows=len(rows), failures=bad, all_passed=not bad,
                   seconds=round(time.time() - t0, 1))
        jdump(res, s.out / "preflight" / "boundary_checks.json")
        if bad:
            raise SystemExit("STOP: split-boundary checks failed (training blocked): " + "; ".join(bad[:10]))
        s.lg(f"boundary checks: {len(rows)} fold/task/window/horizon rows passed ({res['seconds']} s)")
        return res

    # ------------------------------------------------------------------ jobs
    def run_job(s, mid, task, fold, seed, gate=True):
        key, cfg = s.key(mid, task, fold, seed)
        jd = s.jobdir(mid, task, fold, seed); jd.mkdir(parents=True, exist_ok=True)
        jid = f"{mid}/{task}/{fold}/s{seed}"
        if s.is_done(mid, task, fold, seed):
            return "skipped"
        fam = cfg["family"]
        if gate:
            s.gate(mid, task, fold)
        jdump(dict(cfg, job=jid, key=key, task=task, fold=fold, seed=seed, code_hash=s.code, data_hash=s.data, split_hash=s.split,
                   created_utc=utc()), jd / "config.json")
        s.lg(f"job {jid} ({C.MODELS[mid]['name']}) ...")
        t0 = time.time(); s.peak_reset()
        E = s.folds[fold]["train"][1]
        val = s.folds[fold]["validation"]
        cap = (s.S["budget_gpu_hours"] or 0) * 3600
        spent0 = s.spent_hours() * 3600

        def check():
            if cap and spent0 + (time.time() - t0) > cap:
                raise BudgetStop(f"approved GPU-hour cap reached during {jid}")
        info = {}
        try:
            if fam == "naive":
                pred, y, m, info = s._naive(mid, task, E, val)
            elif fam == "glm":
                pred, y, m, info = s._glm(mid, task, E, val, cfg, jd)
            elif fam == "xgb":
                pred, y, m, info = s._xgb(mid, task, E, val, cfg, seed, jd, check)
            else:
                pred, y, m, info = s._neural(mid, task, E, val, cfg, seed, jd, check)
            secs_train = time.time() - t0
            pred = np.asarray(pred, np.float32)
            num = monitor.check_predictions(pred, m, task, rate_model=fam != "naive")   # fail closed on NaN/Inf/invalid values
            warn = monitor.warnings_from(num, info.get("_hist"))
            info.pop("_hist", None)
            ectx = s.eval_ctx(fold, task)
            meta = dict(model=mid, task=task, fold=fold, seed=seed)
            rows, extras = EV.evaluate(ectx, pred, y, m, meta)
            pd.DataFrame(rows).to_csv(jd / "metrics.csv", index=False)
            np.savez_compressed(jd / "eval_extras.npz", **extras)
            qrows, qsum = quant.job_audit(pred, y, m, task, s.S["quant_audit_dtype"])
            pd.DataFrame(qrows).to_csv(jd / "quant_audit.csv", index=False)
            sc = s.sample_counts(fold, task)
            ev = {f"h{h}": int(m[:, hi].sum()) for hi, h in enumerate(C.H)}
            if any(ev[k] != sc["eval"][k] for k in ev):
                raise ValueError(f"evaluation cells {ev} differ from the fold sample counts {sc['eval']}")
            samples = dict(eval=ev, **{w: sc[w] for w in (("refit",) if fam in ("naive", "glm") else ("inner", "holdout", "refit"))})
            tp = store.save_targets(s.out, fold, task, ectx.origins, y, ectx.masks)
            pp = store.save_oof(s.out, mid, fold, task, seed, ectx.origins, pred, dict(meta, key=key, code_hash=s.code,
                                data_hash=s.data, split_hash=s.split, targets=tp.name), s.S["oof_dtype"])
            store.append_manifest(s.out, pp, dict(model=mid, fold=fold, task=task, seed=seed, shape="x".join(map(str, pred.shape)),
                                                  dtype=s.S["oof_dtype"], job_key=key))
            secs = time.time() - t0
            done = dict(job=jid, key=key, model=mid, family=fam, task=task, fold=fold, seed=seed, seconds=round(secs, 2),
                        train_seconds=round(secs_train, 2), eval_seconds=round(secs - secs_train, 2), utc=utc(), device=str(s.dd.device),
                        prediction_file=pp.relative_to(s.out).as_posix(), targets_file=tp.relative_to(s.out).as_posix(),
                        n_eval_cells=int(m.sum()), samples=samples, numerics=num, numerical_warnings=warn, quant_audit=qsum,
                        **s.peaks(), **info)
            jdump(done, jd / "done.json")
            if warn:
                s.lg(f"    numerical warnings {jid}: " + " | ".join(warn[:5]))
                with open(s.out / "logs" / "numerical_warnings.csv", "a", encoding="utf-8") as f:
                    for w in warn:
                        f.write(f"{utc()},{jid},\"{w}\"\n")
            (jd / "failed.json").unlink(missing_ok=True)
            s.charge(jid, secs, kind="job", model=mid, task=task, fold=fold)
            full = [r for r in rows if r["population"] == "full" and r["metric"] in ("mae", "macro_f1")]
            s.lg(f"job {jid} done in {secs:.0f} s; full-population " + ", ".join(f"h{r['horizon']} {r['metric']}={r['value']:.4f}" for r in full))
            return "done"
        except BudgetStop as e:
            s.charge(jid + " (budget stop)", time.time() - t0, kind="partial")
            jdump(dict(job=jid, key=key, state="budget_stop", error=str(e), utc=utc(), seconds=time.time() - t0), jd / "stopped.json")
            raise
        except Exception as e:
            s.charge(jid + " (failed)", time.time() - t0, kind="failed")
            jdump(dict(job=jid, key=key, state="oom" if is_oom(e) else "failed", error=repr(e)[:2000], traceback=traceback.format_exc()[-6000:],
                       utc=utc(), seconds=round(time.time() - t0, 1), **s.peaks()), jd / "failed.json")
            s.lg(f"job {jid} FAILED: {e!r}"[:400])
            return "failed"
        finally:
            s.free()

    def _naive(s, mid, task, E, val):
        st = s.fold_state(E); v = s.dd.view(st)
        prof = naive.fit_profile(v, s.dd.key, E)
        P, Y, Mk, FB = [], [], [], []
        for t in origin_chunks(*val, 512, s.dd.device):
            p, fb = naive.predict(mid, v, s.dd.key, prof, t, task)
            y, m = targets(v, t, val[1], task)
            P.append(p.cpu().numpy()); Y.append(y.cpu().numpy()); Mk.append(m.cpu().numpy()); FB.append((fb & m).sum().item())
        m = np.concatenate(Mk)
        return np.concatenate(P), np.concatenate(Y), m, dict(fallback_share=float(sum(FB) / max(m.sum(), 1)), profile=prof["stats"],
                                                             fold_state=st.fingerprint())

    def _glm(s, mid, task, E, val, cfg, jd):
        st = s.fold_state(E); v = s.dd.view(st)
        model = glm.fit(v, task, E, cfg, log=s.lg)
        torch.save({k: model[k] for k in ("task", "fit_end")} | dict(models=[{kk: vv for kk, vv in md.items()} for md in model["models"]]),
                   jd / "glm_model.pt")
        P, Y, Mk = [], [], []
        for t in origin_chunks(*val, 64, s.dd.device):
            P.append(glm.predict(model, v, t, task).cpu().numpy())
            y, m = targets(v, t, val[1], task); Y.append(y.cpu().numpy()); Mk.append(m.cpu().numpy())
        info = dict(fold_state=st.fingerprint(), glm=[dict(h=h, iterations=md["iterations"], max_iter=cfg["max_iter"],
                                                           converged=md["iterations"] < cfg["max_iter"], n_train_rows=md["n"],
                                                           final_objective=md["objective"][-1])
                                                      for h, md in zip(C.H, model["models"])], fit_seconds=round(model["seconds"], 1))
        jdump(info, jd / "glm_fit.json")
        return np.concatenate(P), np.concatenate(Y), np.concatenate(Mk), info

    def _xgb(s, mid, task, E, val, cfg, seed, jd, check):
        if s.dd.device.type != "cuda" and not s.test:
            raise RuntimeError("B07 requires CUDA XGBoost on the L4 (no silent CPU fallback)")
        ie = E - C.INNER_STEPS
        st_in, st = s.fold_state(ie), s.fold_state(E)
        model = trees.fit(s.dd.view(st_in), s.dd.view(st), task, ie, E, cfg, seed, jd / "boosters", log=s.lg, check=check,
                          max_rounds=cfg.get("max_rounds_override"))
        if s.dd.device.type == "cuda":
            devs = {r.get("booster_device") for r in model["info"]}
            if not all(str(d_).startswith("cuda") for d_ in devs):
                raise RuntimeError(f"B07 boosters did not run on CUDA: {devs}")
        v = s.dd.view(st)
        P, Y, Mk = [], [], []
        for t in origin_chunks(*val, 64, s.dd.device):
            P.append(trees.predict(model, v, t, task).cpu().numpy())
            y, m = targets(v, t, val[1], task); Y.append(y.cpu().numpy()); Mk.append(m.cpu().numpy())
        pd.DataFrame([{k: v_ for k, v_ in r.items() if k != "holdout_curve"} for r in model["info"]]).to_csv(jd / "xgb_fit.csv", index=False)
        curves = [dict(h=r["h"], round=i + 1, holdout=x) for r in model["info"] for i, x in enumerate(r["holdout_curve"])]
        pd.DataFrame(curves).to_csv(jd / "curves.csv", index=False)
        return np.concatenate(P), np.concatenate(Y), np.concatenate(Mk), dict(
            fold_state_inner=st_in.fingerprint(), fold_state=st.fingerprint(), rounds={str(r["h"]): r["best_rounds"] for r in model["info"]},
            max_rounds=int(model["info"][0]["max_rounds"]), rounds_cap_reached={str(r["h"]): not r["early_stopped"] for r in model["info"]},
            xgb_rows={str(r["h"]): dict(inner=r["n_inner_rows"], holdout=r["n_holdout_rows"], refit=r["n_refit_rows"]) for r in model["info"]},
            booster_device=sorted({str(r.get("booster_device")) for r in model["info"]}))

    def micro_batch(s, mid, task, v, cfg, make):
        p = s.out / "config" / "autotune.json"
        at = jload(p, {})
        k = f"{mid}/{task}/{s.dd.device.type}"
        if k not in at:
            mb, rows = autotune(make, v, task, cfg["lookback"], s.folds["F4"]["train"] if not s.test else (0, s.dd.T), log=s.lg)
            at[k] = dict(micro_batch=mb, rows=rows, utc=utc()); jdump(at, p)
        return at[k]["micro_batch"]

    def _neural(s, mid, task, E, val, cfg, seed, jd, check):
        ie = E - C.INNER_STEPS
        st_in, st = s.fold_state(ie), s.fold_state(E)
        v_in, v = s.dd.view(st_in), s.dd.view(st)
        make = lambda: nets.build(cfg, task, graph=s.nbr)
        mb = s.micro_batch(mid, task, v, cfg, make)
        tr = cfg["train"]
        ck = jd / "ckpt"
        oom_log = []
        while True:
            try:
                _, h_in, best = train_phase(make, v_in, task, cfg, (0, ie), tr["max_epochs"], seed, mb, ck, "inner", log=s.lg,
                                            holdout=(ie, E), patience=tr["patience"], check=check)
                if best < 1:
                    raise RuntimeError("inner phase produced no finite holdout loss")
                model, h_ref, _ = train_phase(make, v, task, cfg, (0, E), best, seed, mb, ck, "refit", log=s.lg, check=check)
                pred, y, m = predict(model, v, task, cfg, val, max(2 * mb, 4))
                break
            except Exception as e:
                if not is_oom(e) or mb == 1:
                    raise
                oom_log.append(dict(micro_batch=mb, error=repr(e)[:200], utc=utc()))
                mb //= 2
                s.lg(f"    OOM: retrying from the last checkpoint with micro-batch {mb} (effective batch unchanged)")
                s.free()
        torch.save(model.state_dict(), jd / "final_model.pt")
        hist = h_in + h_ref
        pd.DataFrame(hist).to_csv(jd / "curves.csv", index=False)
        (jd / "model_summary.txt").write_text(f"{cfg}\n\n{model}\n\nparameters: {nets.n_params(model)}\n", encoding="utf-8")
        steps = sum(r["steps"] for r in hist)
        cap, pat = tr["max_epochs"], tr["patience"]
        hl = [r["holdout_loss"] for r in h_in]
        if len(h_in) < cap:
            reason = "early_stop_patience"
        elif best == cap:
            reason = "epoch_cap_still_improving"
        elif cap - best >= pat:
            reason = "patience_exhausted_at_cap"
        else:
            reason = "epoch_cap"
        last_gain = (hl[-2] - hl[-1]) / abs(hl[-2]) if len(hl) > 1 and np.isfinite(hl[-2]) and hl[-2] else None
        return pred, y, m, dict(_hist=hist, stop_reason=reason, epoch_cap=cap, patience=pat, best_holdout_loss=float(min(hl)),
                                cap_reached_still_improving=reason == "epoch_cap_still_improving", last_epoch_rel_holdout_gain=last_gain,
                                amp_skipped_steps=int(sum(r.get("amp_skipped_steps", 0) for r in hist)),
                                clipped_steps=int(sum(r.get("clipped_steps", 0) for r in hist)),fold_state_inner=st_in.fingerprint(), fold_state=st.fingerprint(), best_epoch=best,
                                epochs_inner=len(h_in), epochs_refit=len(h_ref), micro_batch=mb, effective_batch=tr["effective_batch"],
                                optimizer_updates=steps, origin_exposure=int(sum(r["origins"] for r in hist)), n_params=nets.n_params(model),
                                oom_retries=oom_log, inner_seconds=round(sum(r["seconds"] for r in h_in), 1),
                                refit_seconds=round(sum(r["seconds"] for r in h_ref), 1))

    # ------------------------------------------------------------------ budget
    def estimate(s, mid, task, fold):
        """Seconds for a pending job: pilot estimate scaled by observed/estimated ratios of completed jobs of the same model."""
        if C.MODELS[mid]["family"] == "naive":
            return 120.0
        est = pd.read_csv(s.out / "pilot" / "cost_estimate.csv") if (s.out / "pilot" / "cost_estimate.csv").exists() else None
        if est is None:
            raise SystemExit("STOP: run MODE='pilot' first: no measured cost estimate for non-naive models")
        col = "upper_s" if s.S["gate"] == "upper" else "typical_s"
        r = est[(est.model == mid) & (est.task == task) & (est.fold == fold)]
        if not len(r):
            raise SystemExit(f"STOP: no pilot estimate for {mid}/{task}/{fold}")
        e = float(r[col].iloc[0])
        ratios = []
        for d in (s.out / "jobs" / mid).glob("*/*/done.json"):
            j = json.loads(d.read_text(encoding="utf-8"))
            q = est[(est.model == mid) & (est.task == j["task"]) & (est.fold == j["fold"])]
            if len(q):
                ratios.append(j["seconds"] / float(q["upper_s"].iloc[0]))
        return e * max(ratios) if ratios and s.S["gate"] == "upper" else e

    def gate(s, mid, task, fold):
        cap = s.S["budget_gpu_hours"]
        if s.S["session_hours"] and (time.time() - s.t_start) / 3600 > s.S["session_hours"]:
            raise BudgetStop("session time cap reached")
        if C.MODELS[mid]["family"] == "naive":
            return
        if not cap:
            raise BudgetStop("no approved GPU-hour cap (BUDGET_GPU_HOURS) for training jobs")
        est = s.estimate(mid, task, fold) / 3600
        if s.spent_hours() + est > cap:
            raise BudgetStop(f"{mid}/{task}/{fold}: spent {s.spent_hours():.2f} h + estimated {est:.2f} h > approved cap {cap} h")

    # ------------------------------------------------------------------ modes
    def run_full(s):
        todo = [(m, t, f, sd) for m in s.models() for t in s.S["tasks"] for f in s.S["folds"] for sd in s.S["seeds"]]
        s.lg(f"full mode: {len(todo)} jobs selected; cap {s.S['budget_gpu_hours']} GPU-h; spent so far {s.spent_hours():.2f} h")
        counts = dict(done=0, skipped=0, failed=0)
        stop = None
        for j in todo:
            try:
                counts[s.run_job(*j)] += 1
            except BudgetStop as e:
                stop = str(e); s.lg(f"BUDGET STOP: {e}"); break
        st = dict(utc=utc(), session=s.session, counts=counts, budget_stop=stop, spent_gpu_hours=s.spent_hours(), selected=len(todo),
                  pending=[f"{m}/{t}/{f}/s{sd}" for m, t, f, sd in todo if not s.is_done(m, t, f, sd)])
        jdump(st, s.out / "status.json")
        return st

    def pilot(s, steps=12, xgb_rounds=40):
        """Real-loss profiling on F4 (full 1,200 stations): naive F4 jobs, neural timing + one full epoch with holdout and checkpoint
        I/O (B09 departures), GLM pass timing, XGBoost matrix/round timing; then the measured cost model. No model is selected."""
        from .data import neural_inputs
        from .train import masked_loss
        P = s.out / "pilot"
        meas = jload(P / "pilot.json", dict(utc=utc()))
        f4 = s.folds["F4"]; E = f4["train"][1]; ie = E - C.INNER_STEPS
        dev = s.dd.device; cuda = dev.type == "cuda"
        st_in, st = s.fold_state(ie), s.fold_state(E)
        v_in, v = s.dd.view(st_in), s.dd.view(st)
        failed = []
        for mid in [m for m in s.models() if C.MODELS[m]["family"] == "naive"]:
            for task in s.S["tasks"]:
                if s.run_job(mid, task, "F4", 0, gate=False) == "failed":
                    failed.append(f"{mid}/{task}")
        if failed:                                                     # stop before any GPU profiling is spent
            raise SystemExit(f"STOP: naive F4 pilot jobs failed ({', '.join(failed)}); see jobs/*/*/F4_s0/failed.json")
        rows = []
        for mid in [m for m in s.models() if C.MODELS[m]["family"] == "neural"]:
            cfg = C.model_config(mid)
            for task in s.S["tasks"]:
                key = f"{mid}/{task}"
                if key in meas.get("neural", {}):
                    rows.append(meas["neural"][key]); continue
                t0 = time.time()
                try:
                    make = lambda: nets.build(cfg, task, graph=s.nbr)
                    mb = s.micro_batch(mid, task, v_in, cfg, make)
                    torch.manual_seed(0); model = make().to(dev)
                    opt = torch.optim.Adam(model.parameters(), lr=1e-3); scaler = torch.amp.GradScaler("cuda", enabled=cuda)
                    g = torch.Generator().manual_seed(0)
                    o = torch.randint(0, ie, (steps + 2, 16), generator=g).to(dev)
                    s.peak_reset()
                    for k in range(steps + 2):
                        if k == 2:
                            if cuda:
                                torch.cuda.synchronize()
                            t1 = time.time()
                        _, mm = targets(v_in, o[k], ie, task); cnt = mm.sum((0, 2)).float()
                        opt.zero_grad(set_to_none=True)
                        for q in range(0, 16, mb):
                            x, ctx, y, m = neural_inputs(v_in, o[k, q:q + mb], cfg["lookback"], (0, ie), task)
                            with torch.autocast(dev.type, dtype=torch.float16, enabled=cuda):
                                out = model(x, ctx)
                            scaler.scale(masked_loss(out, y, m, task, cnt)).backward()
                        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
                    if cuda:
                        torch.cuda.synchronize()
                    s_train = (time.time() - t1) / (steps * 16)
                    t2 = time.time()
                    predict(model, v, task, cfg, (f4["validation"][0], f4["validation"][0] + 64), max(2 * mb, 4))
                    s_inf = (time.time() - t2) / 64
                    r = dict(model=mid, task=task, status="ok", micro_batch=mb, train_s_per_origin=s_train, infer_s_per_origin=s_inf,
                             params=nets.n_params(model), steps=steps, **s.peaks())
                    del model, opt
                except Exception as e:
                    r = dict(model=mid, task=task, status="oom" if is_oom(e) else "error", error=repr(e)[:300])
                s.free()
                s.charge(f"pilot {key}", time.time() - t0, kind="pilot")
                rows.append(r); meas.setdefault("neural", {})[key] = r; jdump(meas, P / "pilot.json")
                s.lg(f"  pilot {key}: " + (f"{r['train_s_per_origin'] * 1e3:.2f} ms/origin train, {r['infer_s_per_origin'] * 1e3:.2f} ms/origin "
                                           f"inference, mb {r['micro_batch']}, peak {r.get('peak_reserved_gb', float('nan')):.2f} GB" if r["status"] == "ok" else r["status"]))
        pd.DataFrame(rows).to_csv(P / "neural_timing.csv", index=False)
        # one genuine full-origin epoch (B09 departures, F4 inner) with holdout loss and checkpoint I/O
        if "B09" in s.models() and "epoch" not in meas:
            t0 = time.time()
            cfg = C.model_config("B09"); cfg["train"]["max_epochs"] = 1
            make = lambda: nets.build(cfg, "departures")
            mb = s.micro_batch("B09", "departures", v_in, cfg, make)
            ckd = P / "epoch_ckpt"
            shutil.rmtree(ckd, ignore_errors=True)
            s.peak_reset()
            model, hist, _ = train_phase(make, v_in, "departures", cfg, (0, ie), 1, 0, mb, ckd, "inner", log=s.lg, holdout=(ie, E), patience=None)
            t1 = time.time(); ck = torch.load(ckd / "inner_last.pt", map_location=dev, weights_only=False); model.load_state_dict(ck["model"])
            meas["epoch"] = dict(hist[0], load_seconds=round(time.time() - t1, 2), total_seconds=round(time.time() - t0, 1),
                                 ckpt_bytes=(ckd / "inner_last.pt").stat().st_size, **s.peaks())
            s.charge("pilot full epoch B09 departures", time.time() - t0, kind="pilot")
            jdump(meas, P / "pilot.json"); del model; s.free()
            s.lg(f"  pilot full epoch B09/departures: {meas['epoch']['seconds']} s train + {meas['epoch'].get('holdout_seconds')} s holdout "
                 f"({meas['epoch']['origins']:,} origins, {meas['epoch']['steps']} updates)")
        if "B06" in s.models() and "glm" not in meas:
            t0 = time.time(); meas["glm"] = {}
            for task in ("departures", "status"):
                cfg = dict(C.model_config("B06"), max_iter=1)
                t1 = time.time(); std = glm.standardiser(v, 0, E, task, 256); t_std = time.time() - t1
                t1 = time.time(); glm.fit(v, task, E, cfg, log=lambda *a: None, horizons=(1,), std=std); t_fit = time.time() - t1
                meas["glm"][task] = dict(standardiser_s=round(t_std, 1), one_pass_one_horizon_s=round(max(t_fit, 0.1), 1),
                                         rows_h1=std[0][2])
                s.lg(f"  pilot B06 {task}: standardiser {t_std:.1f} s (4 horizons), one Newton pass (h=1) ~{meas['glm'][task]['one_pass_one_horizon_s']} s")
            s.charge("pilot B06", time.time() - t0, kind="pilot"); jdump(meas, P / "pilot.json")
        if "B07" in s.models() and "xgb" not in meas:
            t0 = time.time(); meas["xgb"] = {}
            try:
                meas["xgb"] = s._xgb_pilot(v_in, ie, E, xgb_rounds)
            except Exception as e:
                meas["xgb"] = dict(status="oom" if is_oom(e) else "error", error=repr(e)[:500])
            s.charge("pilot B07", time.time() - t0, kind="pilot"); jdump(meas, P / "pilot.json"); s.free()
        if "accumulation" not in meas:
            t0 = time.time()
            meas["accumulation"] = s._accum_check(v_in, ie)
            s.charge("pilot accumulation check", time.time() - t0, kind="pilot"); jdump(meas, P / "pilot.json"); s.free()
        if "quant" not in meas:
            t0 = time.time()
            meas["quant"] = s._quant_pilot(v_in, v, ie, E)
            s.charge("pilot float16 audit", time.time() - t0, kind="pilot"); jdump(meas, P / "pilot.json"); s.free()
        for task in s.S["tasks"]:
            for fold in s.S["folds"]:
                s.sample_counts(fold, task)
        cost = s.cost_model(meas)
        meas["storage"] = s.storage_model(meas)
        meas["finished_utc"] = utc(); meas["session_peaks"] = s.sampler.session(); jdump(meas, P / "pilot.json")
        from . import report as R
        R.pilot_report(s.out)
        return meas, cost

    def _accum_check(s, v_in, ie):
        """Gradient of one 16-origin effective batch with micro-batches {1, autotuned, 16}: float32 relative differences must be
        <= 1e-4 (fail closed); the fp16-autocast gradient's relative difference to float32 is reported."""
        dev = s.dd.device
        g = torch.Generator().manual_seed(1)
        ob = torch.randint(0, ie, (C.TRAIN["effective_batch"],), generator=g).to(dev)
        rows = []
        for mid in [m for m in ("B09", "B12", "B11", "B10", "B08") if m in s.models()]:
            cfg = C.model_config(mid)
            for task in s.S["tasks"]:
                make = lambda: nets.build(cfg, task, graph=s.nbr)
                mbs = sorted({1, s.micro_batch(mid, task, v_in, cfg, make), C.TRAIN["effective_batch"]})
                grads, losses = {}, {}
                for amp in (False, True):
                    for mb in mbs if not amp else [max(k for k in mbs if (False, k) in grads)]:
                        try:
                            torch.manual_seed(0); model = make().to(dev)
                            loss = accumulate(model, v_in, task, cfg["lookback"], (0, ie), ob, mb, None, amp=amp)
                            grads[(amp, mb)] = torch.cat([q.grad.flatten().double() for q in model.parameters() if q.grad is not None])
                            losses[(amp, mb)] = float(loss)
                            del model
                        except Exception as e:
                            if not is_oom(e):
                                raise
                            s.free()
                ref = max(k for k in grads if not k[0])
                rel = lambda a, b: float((grads[a] - grads[b]).norm() / grads[b].norm().clamp(min=1e-30))
                fp32 = {f"mb{k[1]}_vs_mb{ref[1]}": rel(k, ref) for k in grads if not k[0] and k != ref}
                amp_k = [k for k in grads if k[0]]
                r = dict(model=mid, task=task, micro_batches=mbs, reference_mb=ref[1], fp32_rel_grad_diff=fp32,
                         fp32_max=max(fp32.values()) if fp32 else 0.0,
                         loss_diff_fp32=max(abs(losses[k] - losses[ref]) for k in losses if not k[0]),
                         fp16_vs_fp32_rel_grad_diff=rel(amp_k[0], ref) if amp_k else None,
                         fp16_vs_fp32_loss_diff=abs(losses[amp_k[0]] - losses[ref]) if amp_k else None)
                r["passed"] = r["fp32_max"] <= 1e-4
                rows.append(r)
                s.lg(f"  accumulation {mid}/{task}: fp32 max rel grad diff {r['fp32_max']:.2e} over micro-batches {mbs}; "
                     f"fp16 vs fp32 {r['fp16_vs_fp32_rel_grad_diff']}")
                s.free()
            if mid in ("B09", "B12"):
                continue
            break                                                      # B11 checked once; B10/B08 only if B11 not selected
        pd.DataFrame(rows).to_csv(s.out / "pilot" / "accumulation_check.csv", index=False)
        if not all(r["passed"] for r in rows):
            raise SystemExit("STOP: micro-batch accumulation does not reproduce the effective-batch gradient: "
                             + "; ".join(f"{r['model']}/{r['task']}" for r in rows if not r["passed"]))
        return rows

    def _quant_pilot(s, v_in, v, ie, E):
        """Float16 storage audit on F4: naive F4 jobs (stored float32) + a short-trained B09 (diagnostic only, 40 updates)."""
        f4 = s.folds["F4"]; val = f4["validation"]; dev = s.dd.device
        out = dict(per_job=[], storage=[], rankings_identical=None, decisions_identical=None)
        ranks, corrs, cmps = [], [], []
        for task in s.S["tasks"]:
            ectx = s.eval_ctx("F4", task)
            preds, y, m = {}, None, None
            for mid in [k for k in s.models() if C.MODELS[k]["family"] == "naive"]:
                if s.is_done(mid, task, "F4", 0):
                    o = store.load_oof(s.out, mid, "F4", task, 0)
                    preds[mid] = o["values"]; y = o["y"].astype(np.int64 if task == "status" else np.float32); m = o["masks"]["full"]
            if "B09" in s.models():
                cfg = C.model_config("B09")
                torch.manual_seed(0); model = nets.build(cfg, task).to(dev)
                opt = torch.optim.Adam(model.parameters(), lr=1e-3)
                g = torch.Generator().manual_seed(2)
                for k in range(40):
                    ob = torch.randint(0, ie, (C.TRAIN["effective_batch"],), generator=g).to(dev)
                    opt.zero_grad(set_to_none=True)
                    if accumulate(model, v_in, task, cfg["lookback"], (0, ie), ob, s.micro_batch("B09", task, v_in, cfg, lambda: nets.build(cfg, task)), None) is not None:
                        opt.step()
                pb, yb, mb_ = predict(model, v, task, cfg, val, 8)
                preds["B09-pilot40"] = pb
                if y is None:
                    y, m = yb, mb_
                del model; s.free()
            for mid, pr in preds.items():
                rows, summ = quant.job_audit(pr, y, m, task, s.S["quant_audit_dtype"])
                for r in rows:
                    out["per_job"].append(dict(model=mid, task=task, **r))
                out["storage"].append(dict(model=mid, task=task, cells=int(np.prod(pr.shape)), float32_compressed_bytes=quant.storage_bytes(pr, "float32"),
                                           float16_compressed_bytes=quant.storage_bytes(pr, "float16")))
            if len(preds) > 1:
                r1, r2, r3 = quant.cross_audit(preds, y, m, ectx.unit, ectx.n_units, task, dtype=s.S["quant_audit_dtype"])
                ranks += r1; corrs += r2; cmps += r3
        P = s.out / "pilot"
        pd.DataFrame(out["per_job"]).to_csv(P / "quant_audit_per_job.csv", index=False)
        pd.DataFrame(out["storage"]).to_csv(P / "quant_storage.csv", index=False)
        pd.DataFrame(ranks).to_csv(P / "quant_rankings.csv", index=False)
        pd.DataFrame(corrs).to_csv(P / "quant_residual_corr.csv", index=False)
        pd.DataFrame(cmps).to_csv(P / "quant_comparisons.csv", index=False)
        pj = pd.DataFrame(out["per_job"])
        rel = [c for c in pj.columns if c.endswith("_reldiff")]
        summ = dict(max_metric_reldiff=float(pj[rel].max().max()) if len(pj) else None,
                    max_argmax_changed_share=float(pj["argmax_changed_share"].max()) if "argmax_changed_share" in pj else None,
                    rankings_identical=bool(all(r["identical"] for r in ranks)) if ranks else None,
                    decisions_identical=bool(all(r["same_decision"] for r in cmps)) if cmps else None,
                    max_ci_shift=float(max(r["max_ci_shift"] for r in cmps)) if cmps else None,
                    max_resid_corr_absdiff=float(max(r["absdiff"] for r in corrs)) if corrs else None,
                    storage_ratio_f16_over_f32=float(sum(r["float16_compressed_bytes"] for r in out["storage"]) /
                                                     max(sum(r["float32_compressed_bytes"] for r in out["storage"]), 1)))
        s.lg(f"  float16 audit (F4): {summ}")
        return summ

    def storage_model(s, meas):
        """Drive storage for the 156 screening jobs (and 3-seed confirmation), from measured compressed sizes."""
        st = pd.read_csv(s.out / "pilot" / "quant_storage.csv") if (s.out / "pilot" / "quant_storage.csv").exists() else None
        rows = []
        cells = {f: (s.folds[f]["validation"][1] - s.folds[f]["validation"][0]) * C.NH * s.cd.N for f in s.S["folds"]}
        ep = meas.get("epoch", {})
        for mid in s.models():
            fam = C.MODELS[mid]["family"]
            for task in s.S["tasks"]:
                ref = None
                if st is not None:
                    q = st[(st.model == (mid if fam == "naive" else "B09-pilot40")) & (st.task == task)]
                    if len(q):
                        ref = q.iloc[0]
                per_cell32 = ref.float32_compressed_bytes / ref.cells if ref is not None else 4.0 * (3 if task == "status" else 1)
                per_cell16 = ref.float16_compressed_bytes / ref.cells if ref is not None else 2.0 * (3 if task == "status" else 1)
                for fold in s.S["folds"]:
                    c = cells[fold] * (3 if task == "status" else 1)
                    ck = 0.0
                    if fam == "neural":
                        ck = 3 * ep.get("ckpt_bytes", 4e6) * max(1, meas.get("neural", {}).get(f"{mid}/{task}", {}).get("params", 1) /
                                                               max(meas.get("neural", {}).get("B09/departures", {}).get("params", 1), 1))
                    rows.append(dict(model=mid, task=task, fold=fold, oof_float32_bytes=c * per_cell32, oof_float16_bytes=c * per_cell16,
                                     checkpoint_bytes=ck))
        df = pd.DataFrame(rows)
        df.to_csv(s.out / "pilot" / "storage_estimate.csv", index=False)
        tgt = sum(cells[f] * 2 for f in s.S["folds"]) * 3 / 8 * 1.1       # int16 labels + packed masks, per task
        res = dict(screening_oof_float32_gb=df.oof_float32_bytes.sum() / 2 ** 30, screening_oof_float16_gb=df.oof_float16_bytes.sum() / 2 ** 30,
                   checkpoints_gb=df.checkpoint_bytes.sum() / 2 ** 30, targets_gb=tgt / 2 ** 30,
                   confirmation_extra_two_seeds_float32_gb_if_all_learned_promoted=2 * df[df.model.map(lambda k: C.MODELS[k]["family"] != "naive")]
                   [["oof_float32_bytes", "checkpoint_bytes"]].sum().sum() / 2 ** 30,
                   drive_free_gb=shutil.disk_usage(s.out).free / 2 ** 30)
        jdump(res, s.out / "pilot" / "storage_summary.json")
        s.lg(f"  storage (GB): {json.dumps({k: round(v, 2) for k, v in res.items()})}")
        return res

    def _xgb_pilot(s, v_in, ie, E, rounds):
        import xgboost as xgb
        gpu = s.dd.device.type == "cuda"
        out = {}
        for task in ("departures", "status"):
            cfg = C.model_config("B07"); P_ = trees.params(cfg, task, 0, gpu)
            s.peak_reset(); s.free()
            base = s.sampler.window().get("device_used_peak_gb", 0.0)
            t0 = time.time()
            dtr = xgb.QuantileDMatrix(trees.make_iter(v_in, 0, ie, 1, task, ie, cfg["chunk_origins"], gpu), max_bin=P_["max_bin"])
            dho = xgb.QuantileDMatrix(trees.make_iter(v_in, ie, E, 1, task, E, cfg["chunk_origins"], gpu), ref=dtr)
            t_build = time.time() - t0
            t1 = time.time()
            bst = xgb.train(P_, dtr, num_boost_round=rounds, evals=[(dho, "holdout")], verbose_eval=False)
            t_r = (time.time() - t1) / rounds
            bdev = json.loads(bst.save_config())["learner"]["generic_param"].get("device")
            mem = None
            if gpu:
                free_b, tot_b = torch.cuda.mem_get_info(); mem = (tot_b - free_b) / 2 ** 30
            pk = s.peaks()
            raw = bst.save_raw("ubj")
            out[task] = dict(status="ok", rows_inner=dtr.num_row(), rows_holdout=dho.num_row(), build_s=round(t_build, 1), s_per_round=t_r,
                             rounds_timed=rounds, device_used_gb_after=mem, device=P_["device"], booster_device=bdev,
                             cuda_verified=str(bdev).startswith("cuda") if gpu else None,
                             device_used_peak_gb=pk.get("device_used_peak_gb"), device_used_baseline_gb=base,
                             xgb_device_increment_gb=(pk.get("device_used_peak_gb") or 0) - (base or 0),
                             refit_increment_estimate_gb=((pk.get("device_used_peak_gb") or 0) - (base or 0)) * E / ie,
                             host_rss_peak_gb=pk.get("host_rss_peak_gb"), booster_bytes_per_round=len(raw) / rounds)
            if gpu and not out[task]["cuda_verified"]:
                raise RuntimeError(f"XGBoost booster device is {bdev!r}, not CUDA (no silent CPU fallback)")
            del bst
            s.lg(f"  pilot B07 {task} h=1: matrix build {t_build:.1f} s ({dtr.num_row():,} rows), {t_r:.3f} s/round, device memory used {mem}")
            del dtr, dho; trees._free(gpu)
        return out

    def cost_model(s, meas):
        """Per-job GPU-second estimates for every selected job (upper: max epochs / rounds everywhere; typical: labelled assumptions)."""
        rows = []
        S = s.S
        neural = meas.get("neural", {})
        ep = meas.get("epoch")
        calib = 1.0
        if ep and "B09/departures" in neural and neural["B09/departures"].get("status") == "ok":
            calib = ep["seconds"] / (neural["B09/departures"]["train_s_per_origin"] * ep["origins"])
        naive_s = {}
        for d in (s.out / "jobs").glob("B0[1-5]/*/F4_s0/done.json"):
            j = json.loads(d.read_text(encoding="utf-8")); naive_s[(j["model"], j["task"])] = j["seconds"]
        eval_s = float(np.median([v_ for v_ in naive_s.values()])) if naive_s else 60.0
        E4 = s.folds["F4"]["train"][1]
        for mid in s.models():
            fam = C.MODELS[mid]["family"]
            for task in S["tasks"]:
                for fold in S["folds"]:
                    E = s.folds[fold]["train"][1]; ie = E - C.INNER_STEPS
                    nval = s.folds[fold]["validation"][1] - s.folds[fold]["validation"][0]
                    up = ty = np.nan
                    if fam == "naive":
                        up = ty = naive_s.get((mid, task), 120.0)
                    elif fam == "neural":
                        r = neural.get(f"{mid}/{task}", {})
                        if r.get("status") == "ok":
                            so, si = r["train_s_per_origin"] * calib, r["infer_s_per_origin"]
                            f = lambda ei, er: so * (ie * ei + E * er) + si * (C.INNER_STEPS * ei + nval) + eval_s + 5 * (ei + er)
                            up = f(S["max_epochs"], S["max_epochs"])
                            ty = f(min(S["typical_inner_epochs"], S["max_epochs"]), min(S["typical_refit_epochs"], S["max_epochs"]))
                    elif fam == "glm":
                        g = meas.get("glm", {}).get("status" if task == "status" else "departures")
                        if g:
                            sc = E / E4
                            f = lambda passes: (g["standardiser_s"] + C.NH * passes * g["one_pass_one_horizon_s"]) * sc + eval_s
                            up, ty = f(C.MODELS["B06"]["max_iter"]), f(10)
                    elif fam == "xgb":
                        g = meas.get("xgb", {}).get("status" if task == "status" else "departures")
                        if g and g.get("status") == "ok":
                            sc = E / E4
                            f = lambda r_in, r_ref: C.NH * (2 * g["build_s"] + g["s_per_round"] * (r_in + r_ref)) * sc + eval_s
                            up, ty = f(C.MODELS["B07"]["max_rounds"], C.MODELS["B07"]["max_rounds"]), f(300, 300)
                    rows.append(dict(model=mid, family=fam, task=task, fold=fold, upper_s=up, typical_s=ty, done=s.is_done(mid, task, fold, 0)))
        cost = pd.DataFrame(rows)
        cost.to_csv(s.out / "pilot" / "cost_estimate.csv", index=False)
        pend = cost[~cost.done]
        summ = pend.groupby("model")[["upper_s", "typical_s"]].sum() / 3600
        summ.loc["TOTAL"] = summ.sum()
        summ = summ.rename(columns=dict(upper_s="upper_gpu_hours", typical_s="typical_gpu_hours"))
        if S["units_per_hour"]:
            summ["upper_units"] = summ.upper_gpu_hours * S["units_per_hour"]; summ["typical_units"] = summ.typical_gpu_hours * S["units_per_hour"]
        summ.to_csv(s.out / "pilot" / "cost_summary.csv")
        # all selected screening jobs (done: measured seconds; pending: estimate) and the extra cost of 3-seed confirmation
        act = {}
        for d in (s.out / "jobs").glob("*/*/*_s0/done.json"):
            j = json.loads(d.read_text(encoding="utf-8")); act[(j["model"], j["task"], j["fold"])] = j["seconds"]
        cost["actual_s"] = [act.get((r.model, r.task, r.fold), np.nan) for r in cost.itertuples()]
        for c in ("upper_s", "typical_s"):
            cost[c.replace("_s", "_all_s")] = cost.actual_s.fillna(cost[c])
        allj = cost.groupby("model")[["upper_all_s", "typical_all_s"]].sum() / 3600
        allj["jobs"] = cost.groupby("model").size()
        allj.loc["TOTAL"] = allj.sum()
        allj = allj.rename(columns=dict(upper_all_s="upper_gpu_hours", typical_all_s="typical_gpu_hours"))
        conf = cost[cost.family != "naive"].groupby("model")[["upper_s", "typical_s"]].sum() * 2 / 3600   # seeds 1 and 2
        conf.loc["TOTAL_if_all_learned_promoted"] = conf.sum()
        conf = conf.rename(columns=dict(upper_s="extra_upper_gpu_hours_2_seeds", typical_s="extra_typical_gpu_hours_2_seeds"))
        if S["units_per_hour"]:
            for t in (allj, conf):
                for c in list(t.columns):
                    if "gpu_hours" in c:
                        t[c.replace("gpu_hours", "units")] = t[c] * S["units_per_hour"]
        allj.to_csv(s.out / "pilot" / "cost_all_screening_jobs.csv"); conf.to_csv(s.out / "pilot" / "cost_confirmation_3_seeds.csv")
        s.lg(f"all {len(cost)} screening jobs: upper {allj.loc['TOTAL', 'upper_gpu_hours']:.2f} GPU-h, typical "
             f"{allj.loc['TOTAL', 'typical_gpu_hours']:.2f} GPU-h; 3-seed confirmation of every learned baseline would add "
             f"{conf.loc['TOTAL_if_all_learned_promoted', 'extra_typical_gpu_hours_2_seeds']:.2f} (typical) / "
             f"{conf.loc['TOTAL_if_all_learned_promoted', 'extra_upper_gpu_hours_2_seeds']:.2f} (upper) GPU-h")
        s.lg("measured cost model (pending jobs, seed 0; GPU-hours):\n" + summ.round(2).to_string())
        s.lg(f"epoch calibration factor (full epoch / short-burst timing): {calib:.2f}; spent so far {s.spent_hours():.2f} GPU-h")
        return summ

    def report(s):
        from . import report as R
        res = R.run(s.out, s.S, s.spent_hours(), [f for f in s.S["folds"]])
        R.handoff(s.out, s.S, s.spent_hours())
        z = R.archive(s.out)
        s.lg(f"report: {res['done']} jobs done, {res['bad']} failed/stopped, {len(res['figures'])} figures; archive {z} "
             f"({z.stat().st_size / 2 ** 20:.1f} MB)")
        return z


def snapshot_code(out, proj, package_zip=None):
    """Exact code snapshot on Drive: the package ZIP (if given) and the src/tests tree, keyed by code hash."""
    code = C.code_hash(proj)
    d = Path(out) / "code" / code
    if not d.exists():
        d.mkdir(parents=True)
        for sub in ("src", "tests"):
            if (Path(proj) / sub).exists():
                shutil.copytree(Path(proj) / sub, d / sub, ignore=shutil.ignore_patterns("__pycache__"))
        if package_zip and Path(package_zip).exists():
            shutil.copy(package_zip, d / Path(package_zip).name)
    return code


def main(mode, drive_in, drive_out, settings, proj="/content/c3proj", package_zip=None, log=print):
    """Colab entry point. mode: 'pilot' | 'full' | 'report'. Uses the verified UM-C0-003 cache from MyDrive/UM-C1-001."""
    from ..research import setup
    from ..research.common import require_l4
    device, gpu = require_l4()
    t0 = time.time()
    cache, root, ver = setup.prepare(drive_in, proj=proj, log=log)
    return execute(mode, cache, root, device, gpu, ver, drive_out, settings, proj, package_zip, log, t0)


def execute(mode, cache, root, device, gpu, ver, drive_out, settings, proj, package_zip=None, log=print, t0=None, contract_stations=64):
    """Everything main() does after the Colab-only steps (L4 gate, Drive cache preparation). Local verification calls this
    function directly with a real (station-subset) cache, so the notebook path and the verified path are the same code."""
    t0 = t0 or time.time()
    pkg_sha = store.sha256(package_zip) if package_zip and Path(package_zip).exists() else None
    r = Runner(drive_out, cache, root, device, log=log, settings=settings)
    snapshot_code(drive_out, proj, package_zip)
    jdump(dict(utc=utc(), mode=mode, settings=r.S, gpu=gpu, cache_verification=ver, package_sha256=pkg_sha, code_hash=r.code,
               data_hash=r.data, split_hash=r.split, setup_seconds=round(time.time() - t0, 1)),
          Path(drive_out) / "config" / f"session_{r.session.replace(':', '')}_{mode}.json")
    r.preflight(pkg_sha)
    out = {}
    if mode in ("pilot", "full"):
        r.contract_checks(n_stations=contract_stations)
        r.boundary_checks()
    if mode == "pilot":
        out["pilot"], out["cost"] = r.pilot()
    elif mode == "full":
        out["status"] = r.run_full()
    out["archive"] = r.report()
    return r, out


def record_units(drive_out, units_after=None, units_before=None, units_per_hour=None, note=""):
    p = Path(drive_out) / "config" / "compute_units.json"
    rec = jload(p, dict(records=[]))
    rec["records"].append(dict(utc=utc(), units_before=units_before, units_after=units_after, units_per_hour=units_per_hour, note=note))
    jdump(rec, p)
    return rec
