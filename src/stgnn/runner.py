"""UM-C3B runner: MODE 'profile' (default) | 'diagnostic' | 'report'. Output in its own directory (MyDrive/UM-C3B); the C3
directory is only READ (ledger audit, contract-check reuse, B09 inner checkpoints for the matched no-refit control).

Reuses the C3 infrastructure unchanged: baselines.runner.Runner (device data, fold states, C0 populations, evaluation contexts,
boundary checks, ledger, memory sampler), baselines.train (masked loss, accumulation, autotune, train_phase with epoch
checkpoints/resume and early stopping, predict), baselines.evaluate (C3 metrics), baselines.store (keyed OOF storage).

Job = (model, task, fold, seed) -> jobs/<model>/<task>/<fold>_s<seed>/; skipped when done.json carries the same key (sha of
config + C3B code + data + split). Training resumes at epoch granularity from ckpt/inner_last.pt.
"""

import json
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..baselines import config as BC
from ..baselines import evaluate as EV
from ..baselines import monitor, nets, store
from ..baselines.data import neural_inputs, targets
from ..baselines.runner import Runner, jdump, jload, utc
from ..baselines.train import BudgetStop, accumulate, autotune, is_oom, masked_loss, predict, train_phase
from . import config as C
from . import diagnostics as DG
from . import graph as G
from . import models as MD

SETTINGS = dict(models=("B13", "B14", "B15"), tasks=C.TASKS, folds=C.FOLDS, seeds=(0,), max_epochs=5, patience=2,
                units_budget=20.0, units_per_hour=None, units_before=None, profile_minutes=30.0, profile_units=1.5,
                oof_dtype="float32", stgcn_prop="dense", gwn_prop="dense", c3_dir=None, diag_origins=16, profile_steps=6, profile_warmup=2,
                eval_seconds=120.0, margin=1.25, gpu_hours_budget=None, resume=True)
C3_CANDIDATES = ("/content/drive/MyDrive/UM-C3", "/content/drive/MyDrive/UM-C1-001/UM-C3")
CONTROL = "B09NR"                 # C3 B09 GRU inner checkpoint, selected on the inner holdout, evaluated without refit


class C3B:
    def __init__(s, out, cache=None, device="cuda", log=print, settings=None, base=None, adj=None, test=False):
        s.S = dict(SETTINGS, **(settings or {}))
        s.out, s.test, s.log = Path(out), test, log
        s.R = base if base is not None else Runner(out, cache, device=device, log=log,
                                                   settings=dict(models=[], tasks=tuple(s.S["tasks"]), folds=tuple(s.S["folds"]),
                                                                 seeds=tuple(s.S["seeds"])))
        s.R.S.update(tasks=tuple(s.S["tasks"]), folds=tuple(s.S["folds"]))
        for d in ("profile", "graph", "reports", "tables", "figures"):
            (s.out / d).mkdir(parents=True, exist_ok=True)
        s.dev = s.R.dd.device
        s.N = s.R.cd.N
        s.code = C.code_hash()
        s.adj = np.asarray(s.R.cd.adjacency("distance") if adj is None else adj, np.float32)
        s.sup, s.gmeta = G.supports(s.adj)
        gp = s.out / "graph" / "fixed_supports.npz"
        if not gp.exists():
            np.savez_compressed(gp, adjacency_distance=s.adj, cheb_scaled_laplacian=s.sup["cheb"], transition=s.sup["trans"],
                                meta=json.dumps(s.gmeta))
            jdump(dict(s.gmeta, fixed_graph="C0 static distance kNN Gaussian kernel (cache static/adjacency_distance.npy)",
                       stats=G.graph_stats(s.adj, s.R.dist, s.adj)), s.out / "graph" / "fixed_graph_meta.json")
        s.c3 = s._c3_dir()

    # ------------------------------------------------------------------ helpers
    def lg(s, m):
        s.R.lg(m)

    def _c3_dir(self):
        for c in ([self.S["c3_dir"]] if self.S["c3_dir"] else []) + list(C3_CANDIDATES):
            if c and (Path(c) / "jobs").is_dir():
                return Path(c)
        return None

    def cfg(s, mid):
        return C.model_config(mid, s.S)

    def make(s, cfg, task):
        return lambda: MD.build(cfg, task, s.sup, s.N)

    def jobdir(s, mid, task, fold, seed):
        return s.out / "jobs" / mid / task / f"{fold}_s{seed}"

    def key(s, mid, task, fold, seed):
        cfg = s.cfg(mid) if mid != CONTROL else dict(control=CONTROL, max_epochs=s.S["max_epochs"])
        return BC.job_key(cfg, task, fold, seed, s.code, s.R.data, s.R.split), cfg

    def is_done(s, mid, task, fold, seed):
        d = jload(s.jobdir(mid, task, fold, seed) / "done.json")
        return d is not None and d.get("key") == s.key(mid, task, fold, seed)[0]

    def units_spent(s):
        """Conservative C3B compute units: max(measured GPU-hours x rate, balance drop since the first C3B session + this
        session's wall-clock x rate). Returns None without a rate."""
        rate = s.S["units_per_hour"]
        if not rate:
            return None
        a = s.R.spent_hours() * rate
        rec = jload(s.out / "config" / "compute_units.json", dict(records=[]))["records"]
        starts = [r["units_before"] for r in rec if r.get("units_before") is not None]
        b = 0.0
        if starts and s.S["units_before"] is not None:
            b = max(starts[0] - s.S["units_before"], 0) + (time.time() - s.R.t_start) / 3600 * rate
        return max(a, b)

    def windows(s, fold):
        E = s.R.folds[fold]["train"][1]
        return E, E - BC.INNER_STEPS, tuple(s.R.folds[fold]["validation"])

    # ------------------------------------------------------------------ read-only C3 verification
    def c3_audit(s):
        """Ledger of the C3 job directories (read-only): state per job, totals, and the specific checks of the UM-C3B brief."""
        if s.c3 is None:
            res = dict(accessible=False, note=f"no C3 directory with jobs/ found in {[s.S['c3_dir'], *C3_CANDIDATES]}")
            jdump(res, s.out / "reports" / "c3_ledger_audit.json")
            s.lg("C3 audit: C3 directory not accessible; nothing verified")
            return res
        rows = []
        for jd in sorted(s.c3.glob("jobs/*/*/*_s*")):
            mid, task, fs = jd.parts[-3], jd.parts[-2], jd.name
            done, fail, stop = jload(jd / "done.json"), jload(jd / "failed.json"), jload(jd / "stopped.json")
            ck = sorted(p.name for p in (jd / "ckpt").glob("*.pt")) if (jd / "ckpt").is_dir() else []
            state = "done" if done else "failed" if fail else "budget_stop" if stop else "interrupted" if ck else "started"
            rows.append(dict(model=mid, task=task, fold=fs.split("_")[0], seed=fs.split("_s")[-1], state=state,
                             seconds=(done or fail or stop or {}).get("seconds"), code_hash=(done or {}).get("key") and
                             jload(jd / "config.json", {}).get("code_hash"), best_epoch=(done or {}).get("best_epoch"),
                             epochs_inner=(done or {}).get("epochs_inner"), stop_reason=(done or {}).get("stop_reason"),
                             booster_device=str((done or {}).get("booster_device")) if mid == "B07" else None,
                             checkpoints=";".join(ck), error=((fail or stop or {}).get("error") or "")[:200]))
        df = pd.DataFrame(rows)
        df.to_csv(s.out / "tables" / "c3_ledger_audit.csv", index=False)
        st = lambda q: df.query(q).state.value_counts().to_dict() if len(df) else {}
        led = jload(s.c3 / "ledger.json", dict(entries=[]))
        res = dict(accessible=True, c3_dir=str(s.c3), utc=utc(), jobs=len(df),
                   by_state=df.state.value_counts().to_dict() if len(df) else {},
                   by_model={m: g.state.value_counts().to_dict() for m, g in df.groupby("model")} if len(df) else {},
                   B09_done=int(((df.model == "B09") & (df.state == "done")).sum()) if len(df) else 0,
                   B01_B05_F4=st("model in ['B01','B02','B03','B04','B05'] and fold == 'F4'"),
                   B07=st("model == 'B07'"), B08=st("model == 'B08'"),
                   c3_measured_gpu_hours=round(sum(e["seconds"] for e in led["entries"]) / 3600, 3),
                   c3_status=jload(s.c3 / "status.json"))
        jdump(res, s.out / "reports" / "c3_ledger_audit.json")
        s.lg(f"C3 audit ({s.c3}): {res['jobs']} job folders {res['by_state']}; B09 done {res['B09_done']}/12; "
             f"B01-B05 F4 {res['B01_B05_F4']}; B07 {res['B07']}; B08 {res['B08']}")
        return res

    def control_source(s, task, fold):
        """Compatibility of the C3 B09 inner checkpoint with the no-refit diagnostic protocol (read-only)."""
        why = []
        if s.c3 is None:
            return None, ["C3 directory not accessible"]
        src = s.c3 / "jobs" / "B09" / task / f"{fold}_s0"
        done, conf = jload(src / "done.json"), jload(src / "config.json")
        ck = src / "ckpt" / "inner_best.pt"
        if done is None:
            why.append("C3 B09 job not completed")
        if not ck.exists():
            why.append("ckpt/inner_best.pt missing")
        if conf is not None:
            ref = BC.model_config("B09")
            for k in ("arch", "lookback", "hidden"):
                if conf.get(k) != ref[k]:
                    why.append(f"config {k} {conf.get(k)} != {ref[k]}")
            if conf.get("data_hash") != s.R.data:
                why.append("data hash differs")
            if conf.get("split_hash") != s.R.split:
                why.append("split hash differs")
            tr = conf.get("train", {})
            for k in ("effective_batch", "lr", "grad_clip", "amp"):
                if tr.get(k) != C.TRAIN[k]:
                    why.append(f"train {k} {tr.get(k)} != {C.TRAIN[k]}")
        else:
            why.append("config.json missing")
        info = dict(source=str(src), c3_code_hash=(conf or {}).get("code_hash"), c3_best_epoch=(done or {}).get("best_epoch"),
                    c3_epochs_inner=(done or {}).get("epochs_inner"), c3_epoch_cap=(done or {}).get("epoch_cap"))
        return (info if not why else None), why

    def control_compat(s):
        rows = []
        for task in s.S["tasks"]:
            for fold in s.S["folds"]:
                info, why = s.control_source(task, fold)
                rows.append(dict(task=task, fold=fold, compatible=info is not None, reasons="; ".join(why),
                                 **({k: v for k, v in (info or {}).items()})))
        pd.DataFrame(rows).to_csv(s.out / "tables" / "control_compatibility.csv", index=False)
        return rows

    def reuse_contract_checks(s):
        """The C3 contract checks test the shared data/training path; reuse a passing C3 result with identical C3 code and data
        hashes (provenance recorded), otherwise run them here."""
        dst = s.out / "preflight" / "contract_checks.json"
        prev = jload(dst)
        if prev and prev.get("code_hash") == s.R.code and prev.get("data_hash") == s.R.data and prev.get("all_passed"):
            return prev
        src = (s.c3 / "preflight" / "contract_checks.json") if s.c3 else None
        c3r = jload(src) if src else None
        if c3r and c3r.get("code_hash") == s.R.code and c3r.get("data_hash") == s.R.data and c3r.get("all_passed"):
            jdump(dict(c3r, reused_from=str(src), reused_utc=utc()), dst)
            s.lg(f"contract checks: reused the passing C3 result (same C3 code {s.R.code} and data {s.R.data})")
            return c3r
        return s.R.contract_checks(n_stations=64)

    # ------------------------------------------------------------------ profiling
    def micro_batch(s, mid, task, cfg, v, period):
        p = s.out / "config" / "autotune.json"
        at = jload(p, {})
        k = f"{mid}/{task}/{cfg.get('prop', 'dense')}/{s.dev.type}"
        if k not in at:
            mb, rows = autotune(s.make(cfg, task), v, task, cfg["lookback"], period, log=s.lg)
            at[k] = dict(micro_batch=mb, rows=rows, utc=utc()); jdump(at, p)
        return at[k]["micro_batch"], at[k]["rows"]

    def profile_one(s, mid, task, fold="F3", prop=None):
        cfg = s.cfg(mid)
        if prop:
            cfg["prop"] = prop
        E, ie, val = s.windows(fold)
        v = s.R.dd.view(s.R.fold_state(ie))
        L, EB, cuda = cfg["lookback"], cfg["train"]["effective_batch"], s.dev.type == "cuda"
        sync = (lambda: torch.cuda.synchronize()) if cuda else (lambda: None)
        s.R.peak_reset()
        t_all = time.time()
        mb, at_rows = s.micro_batch(mid, task, cfg, v, (0, ie))
        torch.manual_seed(0)
        model = s.make(cfg, task)().to(s.dev)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
        scaler = torch.amp.GradScaler("cuda", enabled=cuda)
        W, n = s.S["profile_warmup"], s.S["profile_steps"]
        g = torch.Generator().manual_seed(0)
        order = torch.randperm(ie, generator=g)[: (W + 2 * n + 1) * EB].to(s.dev)
        tm = dict(data=0.0, forward=0.0, backward=0.0, optimizer=0.0)
        nonfin = skipped = 0
        losses = []
        for i in range(W + n):
            ob = order[i * EB:(i + 1) * EB]
            opt.zero_grad(set_to_none=True)
            cnt = targets(v, ob, ie, task)[1].sum((0, 2)).float()
            ph = dict(data=0.0, forward=0.0, backward=0.0, optimizer=0.0)
            tot = 0.0
            for q in range(0, EB, mb):
                sync(); t = time.perf_counter()
                x, ctx, y, m = neural_inputs(v, ob[q:q + mb], L, (0, ie), task)
                sync(); ph["data"] += time.perf_counter() - t; t = time.perf_counter()
                with torch.autocast(s.dev.type, dtype=torch.float16, enabled=cuda):
                    out = model(x, ctx)
                sync(); ph["forward"] += time.perf_counter() - t; t = time.perf_counter()
                loss = masked_loss(out, y, m, task, cnt)
                scaler.scale(loss).backward()
                tot += float(loss)
                sync(); ph["backward"] += time.perf_counter() - t
            t = time.perf_counter()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
            sc = scaler.get_scale()
            scaler.step(opt); scaler.update()
            sync(); ph["optimizer"] += time.perf_counter() - t
            if i >= W:
                for k in tm:
                    tm[k] += ph[k]
                nonfin += int(not torch.isfinite(gn)); skipped += int(cuda and scaler.get_scale() < sc); losses.append(tot)
        # fused steps (no per-phase synchronisation): the realistic training throughput
        sync(); t = time.perf_counter()
        for i in range(W + n, W + 2 * n):
            opt.zero_grad(set_to_none=True)
            loss = accumulate(model, v, task, L, (0, ie), order[i * EB:(i + 1) * EB], mb, scaler)
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
            scaler.step(opt); scaler.update()
        sync(); fused = (time.perf_counter() - t) / (n * EB)
        gshare = None
        if cuda:                                                         # share of device time inside graph propagation
            try:
                acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
                with torch.profiler.profile(activities=acts) as prof:
                    opt.zero_grad(set_to_none=True)
                    accumulate(model, v, task, L, (0, ie), order[(W + 2 * n) * EB:(W + 2 * n + 1) * EB], mb, scaler)
                    sync()
                ev = prof.key_averages()
                dt = lambda e: getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0) or 0
                it = lambda e: getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0) or 0
                total = sum(dt(e) for e in ev)
                gp = sum(it(e) for e in ev if e.key == "graph_prop")
                gshare = float(gp / total) if total else None
            except Exception as e:                                        # profiler support varies across torch builds
                s.lg(f"    graph-propagation profiler unavailable: {e!r}"[:200])
        mbi = max(2 * mb, 4)
        sync(); t = time.perf_counter()
        predict(model, v, task, cfg, (ie, min(ie + 4 * mbi, E)), mbi)
        sync(); infer = (time.perf_counter() - t) / min(4 * mbi, E - ie)
        pk = s.R.peaks()
        steps_t = n * EB
        row = dict(model=mid, task=task, fold=fold, prop=cfg.get("prop", "dense"), params=MD.count(model), micro_batch=mb,
                   effective_batch=EB, data_s_per_origin=tm["data"] / steps_t, forward_s_per_origin=tm["forward"] / steps_t,
                   backward_s_per_origin=tm["backward"] / steps_t, optimizer_s_per_step=tm["optimizer"] / n,
                   train_s_per_origin=fused, train_origins_per_s=1 / fused, phase_sum_s_per_origin=sum(tm.values()) / steps_t,
                   infer_s_per_origin=infer, infer_origins_per_s=1 / infer, graph_prop_share=gshare, nonfinite_grad_steps=nonfin,
                   amp_skipped_steps=skipped, loss_first=losses[0] if losses else None, loss_last=losses[-1] if losses else None,
                   losses_finite=bool(np.all(np.isfinite(losses))), autotune=json.dumps(at_rows)[:500],
                   seconds=round(time.time() - t_all, 1), **pk)
        del model, opt
        s.R.free()
        return row

    def estimates(s, prof):
        rows = []
        rate = s.S["units_per_hour"]
        for _, r in prof.iterrows():
            if r.get("status", "ok") != "ok" or r["prop"] != s.cfg(r["model"]).get("prop", "dense"):
                continue                                                 # estimate with the configured propagation backend
            for fold in s.S["folds"]:
                E, ie, (a, b) = s.windows(fold)
                ep = ie * r.train_s_per_origin
                ho = BC.INNER_STEPS * r.infer_s_per_origin
                pr = (b - a) * r.infer_s_per_origin
                fixed = s.S["eval_seconds"] + 60 + 30                    # evaluation + diagnostics + setup
                ckpt = 2.0
                cons = (s.S["max_epochs"] * (ep + ho + ckpt) + pr + fixed) * s.S["margin"]
                best = (s.S["patience"] + 1) * (ep + ho + ckpt) + pr + fixed
                rows.append(dict(model=r.model, task=r.task, fold=fold, inner_origins=ie, epoch_s=ep, holdout_s=ho, predict_s=pr,
                                 fixed_s=fixed, conservative_job_s=cons, best_case_job_s=best,
                                 conservative_units=cons / 3600 * rate if rate else None))
        return pd.DataFrame(rows)

    def profile(s):
        rate = s.S["units_per_hour"]
        cap = s.S["profile_minutes"] * 60
        if rate:
            cap = min(cap, s.S["profile_units"] / rate * 3600)
        t0 = time.time()
        s.lg(f"C3B profile: cap {cap / 60:.1f} min" + (f" ({s.S['profile_units']} CU at {rate} CU/h)" if rate else " (no CU rate given)"))
        audit = s.c3_audit()
        compat = s.control_compat()
        s.reuse_contract_checks()
        s.R.boundary_checks()
        rp = s.out / "profile" / "rows.jsonl"
        done = {(d["model"], d["task"], d["prop"]) for d in map(json.loads, rp.read_text(encoding="utf-8").splitlines())} if rp.exists() else set()
        plan = [(m, t, None) for m in s.S["models"] for t in s.S["tasks"]]
        for mid in ("B13", "B14"):                                       # exact alternative propagation backend, one task
            if mid in s.S["models"]:
                plan.append((mid, s.S["tasks"][0], "sparse" if s.cfg(mid)["prop"] == "dense" else "dense"))
        stop = None
        for mid, task, prop in plan:
            k = (mid, task, prop or s.cfg(mid).get("prop", "dense"))
            if k in done:
                continue
            if time.time() - t0 > cap * 0.85:
                stop = f"profiling cap reached before {k}"; s.lg(stop); break
            s.lg(f"profile {mid}/{task} prop={k[2]} ...")
            t1 = time.time()
            try:
                row = dict(s.profile_one(mid, task, prop=prop), status="ok")
            except Exception as e:
                row = dict(model=mid, task=task, fold="F3", prop=k[2], status="oom" if is_oom(e) else "failed", error=repr(e)[:500],
                           traceback=traceback.format_exc()[-2000:], **s.R.peaks())
                s.R.free()
            s.R.charge(f"profile {mid}/{task}/{k[2]}", time.time() - t1, kind="profile")
            with open(rp, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, default=float) + "\n")
            s.lg(f"    {row['status']}: " + (f"{row.get('train_origins_per_s', 0):.1f} train origins/s, micro-batch {row.get('micro_batch')}, "
                                             f"peak reserved {row.get('peak_reserved_gb', float('nan')):.1f} GB" if row["status"] == "ok" else row.get("error", "")))
        s.R.charge("profile overhead (audit, checks, setup)", max(time.time() - t0 - sum(
            e["seconds"] for e in s.R.ledger["entries"] if e.get("kind") == "profile" and e.get("session") == s.R.session), 0), kind="profile")
        return s.profile_report(audit, compat, stop)

    def storage(s):
        out = {}
        for fold in s.S["folds"]:
            E, ie, (a, b) = s.windows(fold)
            out[fold] = (b - a) * BC.NH * s.N * 4                          # float32 predictions (compressed on disk)
        per = dict(predictions_gb=sum(out.values()) * len(s.S["tasks"]) * (len(s.S["models"]) + 1) / 2 ** 30,
                   targets_gb=sum(out.values()) * len(s.S["tasks"]) * 0.6 / 2 ** 30,
                   adjacency_gb=2 * s.N * s.N * 2 * len(s.S["tasks"]) * len(s.S["folds"]) * 2 / 2 ** 30,
                   representations_gb=s.S["diag_origins"] * s.N * 160 * 2 * 12 / 2 ** 30,
                   checkpoints_gb=0.05 * 12)
        per["total_upper_gb"] = sum(per.values())
        try:
            per["drive_free_gb"] = shutil.disk_usage(s.out).free / 2 ** 30
        except Exception:
            per["drive_free_gb"] = None
        return per

    def profile_report(s, audit, compat, stop):
        rp = s.out / "profile" / "rows.jsonl"
        prof = pd.DataFrame([json.loads(x) for x in rp.read_text(encoding="utf-8").splitlines()]) if rp.exists() else pd.DataFrame()
        P = s.out / "profile"
        if len(prof):
            prof.to_csv(P / "profiling_summary.csv", index=False)
            ok = prof[prof.status == "ok"] if "status" in prof else prof
            cx = []
            for mid in s.S["models"]:
                cfg = s.cfg(mid)
                m = MD.build(cfg, s.S["tasks"][0], s.sup, s.N)
                cx.append(dict(model=mid, name=cfg["name"], params=MD.count(m), lookback=cfg["lookback"], **MD.complexity(cfg, s.N)))
            pd.DataFrame(cx).to_csv(P / "architecture_complexity.csv", index=False)
            mem_cols = [c for c in ("model", "task", "prop", "micro_batch", "peak_alloc_gb", "peak_reserved_gb", "device_used_peak_gb",
                                    "host_rss_peak_gb") if c in prof]
            prof[mem_cols].to_csv(P / "gpu_memory.csv", index=False)
            thr = [c for c in ("model", "task", "prop", "micro_batch", "train_origins_per_s", "infer_origins_per_s", "data_s_per_origin",
                               "forward_s_per_origin", "backward_s_per_origin", "optimizer_s_per_step", "graph_prop_share") if c in ok]
            ok[thr].to_csv(P / "throughput.csv", index=False)
            est = s.estimates(ok)
        else:
            est = pd.DataFrame()
        est.to_csv(P / "runtime_estimates.csv", index=False)
        rate = s.S["units_per_hour"]
        spent = s.units_spent()
        tot_h = float(est.conservative_job_s.sum() / 3600) if len(est) else None
        best_h = float(est.best_case_job_s.sum() / 3600) if len(est) else None
        remain = s.S["units_budget"] - (spent or 0) if rate else None
        options = []
        if len(est) and rate:
            per_epoch = est.assign(ep=lambda d: d.epoch_s + d.holdout_s + 2)
            for name, sel, ep in (("all 12 jobs, 5 epochs", est.index, 5), ("all 12 jobs, max 3 epochs", est.index, 3),
                                  ("F1 only (6 jobs), 5 epochs", est.index[est.fold == "F1"], 5)):
                d = per_epoch.loc[sel]
                h = float(((ep * d.ep + d.predict_s + d.fixed_s) * s.S["margin"]).sum() / 3600)
                options.append(dict(option=name, conservative_gpu_h=h, units=h * rate, fits=h * rate <= remain))
            for mid in s.S["models"]:
                d = per_epoch[per_epoch.model != mid]
                h = float(((5 * d.ep + d.predict_s + d.fixed_s) * s.S["margin"]).sum() / 3600)
                options.append(dict(option=f"without {mid} (8 jobs), 5 epochs", conservative_gpu_h=h, units=h * rate, fits=h * rate <= remain))
        st = s.storage()
        fit = [o for o in options if o["fits"]]
        recommended = (None if not options else options[0]["option"] if options[0]["fits"] else
                       fit[0]["option"] if fit else "none fits: reduce scope further or raise the budget (Amine)")
        summ = dict(utc=utc(), recommended_schedule=recommended, c3b_code_hash=s.code, c3_code_hash=s.R.code, data_hash=s.R.data, split_hash=s.R.split,
                    profiling_stop=stop, units_per_hour=rate, units_spent_c3b=spent, units_budget=s.S["units_budget"], units_remaining=remain,
                    conservative_gpu_h_12_jobs=tot_h, best_case_gpu_h_12_jobs=best_h,
                    conservative_units_12_jobs=tot_h * rate if (rate and tot_h) else None, options=options, storage=st)
        jdump(summ, P / "profile_summary.json")
        md = s._profile_md(prof, est, summ, audit, compat)
        (P / "PROFILING_REPORT.md").write_text(md, encoding="utf-8")
        s.lg(f"profile: {len(prof)} rows; 12-job conservative {tot_h if tot_h is None else round(tot_h, 2)} GPU-h"
             + (f" = {summ['conservative_units_12_jobs']:.2f} CU vs remaining {remain:.2f} CU" if summ["conservative_units_12_jobs"] else ""))
        return summ

    def _profile_md(s, prof, est, summ, audit, compat):
        from .report import md_table as f
        L = [f"# UM-C3B profiling report", "",
             f"Generated {utc()} on {torch.cuda.get_device_name(0) if s.dev.type == 'cuda' else 'CPU (local code test; not GPU evidence)'}. "
             f"C3B code {s.code}; C3 code {s.R.code}; data {s.R.data}; split {s.R.split}. No diagnostic training was launched.", "",
             "## C3 ledger audit (read-only)", "```", json.dumps({k: v for k, v in audit.items() if k != "c3_status"}, indent=1, default=str), "```", "",
             "## Matched control: C3 B09 inner checkpoints (no refit)", f(pd.DataFrame(compat)), "",
             "## Throughput and memory (F3 inner training window, real loss, all stations)",
             f(prof.drop(columns=[c for c in ("autotune", "traceback") if c in prof])), "",
             "`train_s_per_origin` is the fused rate (no per-phase synchronisation); the per-phase columns are measured with "
             "synchronisation and add up to `phase_sum_s_per_origin`. `graph_prop_share` = device time inside graph propagation / "
             "total device time of one effective batch (torch profiler).", "",
             "## Runtime estimates per job (conservative = all epochs run, x margin)", f(est), "",
             f"- 12 jobs: conservative {summ['conservative_gpu_h_12_jobs']} GPU-h, best case {summ['best_case_gpu_h_12_jobs']} GPU-h; "
             f"rate {summ['units_per_hour']} CU/h; C3B units spent so far {summ['units_spent_c3b']}; remaining batch budget "
             f"{summ['units_remaining']} of {summ['units_budget']} CU.", "",
             "## Schedule options", f(pd.DataFrame(summ["options"])), "",
             f"**Recommended schedule** (first option, in the order listed, that fits the remaining budget; keeps all architectures "
             f"and both folds when possible): {summ['recommended_schedule']}.", "",
             "## Storage (upper bound, Drive)", "```", json.dumps(summ["storage"], indent=1), "```", "",
             "Diagnostic training is NOT started automatically. Amine approves the schedule, then sets MODE='diagnostic'."]
        return "\n".join(L) + "\n"

    # ------------------------------------------------------------------ diagnostic jobs
    def gate(s, mid, task, fold):
        rate = s.S["units_per_hour"]
        est = pd.read_csv(s.out / "profile" / "runtime_estimates.csv") if (s.out / "profile" / "runtime_estimates.csv").exists() else None
        if mid == CONTROL:
            return
        if est is None or not len(est):
            raise SystemExit("STOP: run MODE='profile' first: no measured runtime estimate")
        r = est[(est.model == mid) & (est.task == task) & (est.fold == fold)]
        if not len(r):
            raise SystemExit(f"STOP: no profiled estimate for {mid}/{task}/{fold}")
        e = float(r.conservative_job_s.iloc[0]) / 3600
        gh = s.S["gpu_hours_budget"]
        if gh and s.R.spent_hours() + e > gh:
            raise BudgetStop(f"{mid}/{task}/{fold}: {s.R.spent_hours():.2f} GPU-h + estimated {e:.2f} > GPU-hour cap {gh}")
        spent = s.units_spent()
        if spent + e * rate > s.S["units_budget"]:
            raise BudgetStop(f"{mid}/{task}/{fold}: spent {spent:.2f} CU + estimated {e * rate:.2f} CU > batch budget {s.S['units_budget']} CU")

    def _evaluate_store(s, mid, task, fold, seed, key, pred, y, m, jd):
        pred = np.asarray(pred, np.float32)
        num = monitor.check_predictions(pred, m, task, rate_model=True)
        ectx = s.R.eval_ctx(fold, task)
        meta = dict(model=mid, task=task, fold=fold, seed=seed)
        rows, extras = EV.evaluate(ectx, pred, y, m, meta)
        pd.DataFrame(rows).to_csv(jd / "metrics.csv", index=False)
        np.savez_compressed(jd / "eval_extras.npz", **extras)
        sub = pd.DataFrame(DG.subgroups(pred, y, m)).assign(horizon=lambda d: [BC.H[i] for i in d.h_index], **meta)
        sub.to_csv(jd / "subgroups.csv", index=False)
        sc = s.R.sample_counts(fold, task)
        ev = {f"h{h}": int(m[:, hi].sum()) for hi, h in enumerate(BC.H)}
        if any(ev[k] != sc["eval"][k] for k in ev):
            raise ValueError(f"evaluation cells {ev} differ from the fold sample counts {sc['eval']}")
        tp = store.save_targets(s.out, fold, task, ectx.origins, y, ectx.masks)
        pp = store.save_oof(s.out, mid, fold, task, seed, ectx.origins, pred, dict(meta, key=key, code_hash=s.code, data_hash=s.R.data,
                            split_hash=s.R.split, targets=tp.name), s.S["oof_dtype"])
        store.append_manifest(s.out, pp, dict(model=mid, fold=fold, task=task, seed=seed, shape="x".join(map(str, pred.shape)),
                                              dtype=s.S["oof_dtype"], job_key=key))
        full = {(r["horizon"], r["metric"]): r["value"] for r in rows if r["population"] == "full" and r["metric"] in ("mae", "rmse")}
        return num, dict(eval=ev, inner=sc["inner"], holdout=sc["holdout"]), pp, tp, full

    def run_job(s, mid, task, fold, seed=0):
        key, cfg = s.key(mid, task, fold, seed)
        jd = s.jobdir(mid, task, fold, seed); jd.mkdir(parents=True, exist_ok=True)
        jid = f"{mid}/{task}/{fold}/s{seed}"
        if s.is_done(mid, task, fold, seed):
            return "skipped"
        s.gate(mid, task, fold)
        jdump(dict(cfg, job=jid, key=key, task=task, fold=fold, seed=seed, code_hash=s.code, c3_code_hash=s.R.code, data_hash=s.R.data,
                   split_hash=s.R.split, protocol="inner training, inner-holdout checkpoint selection, no refit, outer-month evaluation",
                   reference=C.REFERENCES[mid], deviations=C.DEVIATIONS["common"] + C.DEVIATIONS[mid], created_utc=utc()), jd / "config.json")
        s.lg(f"job {jid} ({cfg['name']}) ...")
        t0 = time.time(); s.R.peak_reset()
        E, ie, val = s.windows(fold)
        cap_units = s.S["units_budget"]
        rate = s.S["units_per_hour"]
        u0 = s.units_spent() or 0.0

        def check():
            if rate and u0 + (time.time() - t0) / 3600 * rate > cap_units:
                raise BudgetStop(f"C3B batch budget {cap_units} CU reached during {jid}")
            gh = s.S["gpu_hours_budget"]
            if gh and s.R.spent_hours() + (time.time() - t0) / 3600 > gh:
                raise BudgetStop(f"GPU-hour cap {gh} reached during {jid}")
        try:
            v_in = s.R.dd.view(s.R.fold_state(ie))
            make = s.make(cfg, task)
            mb, _ = s.micro_batch(mid, task, cfg, v_in, (0, ie))
            tr = cfg["train"]
            oom = []
            while True:
                try:
                    _, hist, best = train_phase(make, v_in, task, cfg, (0, ie), tr["max_epochs"], seed, mb, jd / "ckpt", "inner", log=s.lg,
                                                holdout=(ie, E), patience=tr["patience"], check=check)
                    break
                except Exception as e:
                    if not is_oom(e) or mb == 1:
                        raise
                    oom.append(dict(micro_batch=mb, error=repr(e)[:200], utc=utc())); mb //= 2; s.R.free()
                    s.lg(f"    OOM: resuming from the last checkpoint with micro-batch {mb} (effective batch unchanged)")
            if best < 1:
                raise RuntimeError("inner phase produced no finite holdout loss")
            t_train = time.time() - t0
            model = make().to(s.dev)
            ckb = torch.load(jd / "ckpt" / "inner_best.pt", map_location=s.dev, weights_only=False)
            model.load_state_dict(ckb["model"]); assert ckb["epoch"] == best
            pred, y, m = predict(model, v_in, task, cfg, val, max(2 * mb, 4))
            num, samples, pp, tp, full = s._evaluate_store(mid, task, fold, seed, key, pred, y, m, jd)
            warn = monitor.warnings_from(num, hist)
            t_eval = time.time() - t0 - t_train
            gl, gst = DG.learned_graph(model, s.R.dist, s.adj)
            if gl:
                last = make().to(s.dev)
                last.load_state_dict(torch.load(jd / "ckpt" / "inner_last.pt", map_location=s.dev, weights_only=False)["model"])
                gl2, gst2 = DG.learned_graph(last, s.R.dist, s.adj)
                np.savez_compressed(jd / "graph_learned.npz", **{f"best_{k}": v for k, v in gl.items()}, **{f"last_{k}": v for k, v in gl2.items()},
                                    best_epoch=best, last_epoch=len(hist))
                jdump(dict(best=gst, last=gst2, best_epoch=best, last_epoch=len(hist)), jd / "graph_stats.json")
                del last
            so = DG.sample_origins(val, s.S["diag_origins"])
            reps, rrows = DG.representations(model, v_in, task, cfg, val, so, max(mb, 2), s.R.nbr)
            np.savez_compressed(jd / "representations.npz", origins=so, **reps)
            pd.DataFrame(rrows).assign(model=mid, task=task, fold=fold).to_csv(jd / "representation_metrics.csv", index=False)
            pd.DataFrame(hist).to_csv(jd / "curves.csv", index=False)
            hl = [r["holdout_loss"] for r in hist]
            cap = tr["max_epochs"]
            reason = ("early_stop_patience" if len(hist) < cap else "epoch_cap_still_improving" if best == cap else "epoch_cap")
            secs = time.time() - t0
            done = dict(job=jid, key=key, model=mid, task=task, fold=fold, seed=seed, protocol="no_refit", seconds=round(secs, 2),
                        train_seconds=round(t_train, 2), eval_seconds=round(t_eval, 2), diag_seconds=round(secs - t_train - t_eval, 2),
                        utc=utc(), device=str(s.dev), best_epoch=best, epochs_inner=len(hist), epoch_cap=cap, patience=tr["patience"],
                        stop_reason=reason, best_holdout_loss=float(np.nanmin(hl)), lr=tr["lr"], micro_batch=mb,
                        effective_batch=tr["effective_batch"], n_params=MD.count(model), oom_retries=oom,
                        optimizer_updates=int(sum(r["steps"] for r in hist)),
                        amp_skipped_steps=int(sum(r.get("amp_skipped_steps", 0) for r in hist)),
                        nonfinite_grad_steps=int(sum(r.get("nonfinite_grad_steps", 0) for r in hist)),
                        clipped_steps=int(sum(r.get("clipped_steps", 0) for r in hist)),
                        grad_norm_median=[r.get("grad_norm_median") for r in hist], grad_norm_max=[r.get("grad_norm_max") for r in hist],
                        prediction_file=pp.relative_to(s.out).as_posix(), targets_file=tp.relative_to(s.out).as_posix(),
                        n_eval_cells=int(m.sum()), samples=samples, numerics=num, numerical_warnings=warn,
                        full_population={f"h{h}_{k}": v for (h, k), v in full.items()},
                        fold_state_inner=s.R.fold_state(ie).fingerprint(), diag_origins=so.tolist(), **s.R.peaks())
            jdump(done, jd / "done.json")
            (jd / "failed.json").unlink(missing_ok=True)
            s.R.charge(jid, secs, kind="job", model=mid, task=task, fold=fold)
            s.lg(f"job {jid} done in {secs:.0f} s (best epoch {best}/{len(hist)}); full MAE " +
                 ", ".join(f"h{h}={full[(h, 'mae')]:.4f}" for h in BC.H))
            return "done"
        except BudgetStop as e:
            s.R.charge(jid + " (budget stop)", time.time() - t0, kind="partial")
            jdump(dict(job=jid, key=key, state="budget_stop", error=str(e), utc=utc()), jd / "stopped.json")
            raise
        except Exception as e:
            s.R.charge(jid + " (failed)", time.time() - t0, kind="failed")
            jdump(dict(job=jid, key=key, state="oom" if is_oom(e) else "failed", error=repr(e)[:2000],
                       traceback=traceback.format_exc()[-6000:], utc=utc(), **s.R.peaks()), jd / "failed.json")
            s.lg(f"job {jid} FAILED: {e!r}"[:400])
            return "failed"
        finally:
            s.R.free()

    def control_job(s, task, fold, seed=0):
        """B09NR: the C3 B09 GRU inner checkpoint (selected on the inner holdout) evaluated on the outer month without refit, with
        the C3B pipeline. Inference only; no training."""
        key, _ = s.key(CONTROL, task, fold, seed)
        jd = s.jobdir(CONTROL, task, fold, seed); jd.mkdir(parents=True, exist_ok=True)
        if s.is_done(CONTROL, task, fold, seed):
            return "skipped"
        info, why = s.control_source(task, fold)
        if info is None:
            jdump(dict(task=task, fold=fold, state="unavailable", reasons=why, utc=utc()), jd / "unavailable.json")
            s.lg(f"control {CONTROL}/{task}/{fold} unavailable: {'; '.join(why)}")
            return "unavailable"
        t0 = time.time()
        E, ie, val = s.windows(fold)
        cfg = BC.model_config("B09")
        model = nets.build(cfg, task).to(s.dev)
        ck = torch.load(Path(info["source"]) / "ckpt" / "inner_best.pt", map_location=s.dev, weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        curves = pd.read_csv(Path(info["source"]) / "curves.csv") if (Path(info["source"]) / "curves.csv").exists() else None
        inner = curves[curves.phase == "inner"] if curves is not None else None
        best_cap = int(inner[inner.epoch <= s.S["max_epochs"]].sort_values("holdout_loss").epoch.iloc[0]) if inner is not None and len(inner) else None
        matched = best_cap is not None and int(ck["epoch"]) == best_cap
        v_in = s.R.dd.view(s.R.fold_state(ie))
        pred, y, m = predict(model, v_in, task, cfg, val, 32 if s.dev.type == "cuda" else 4)
        num, samples, pp, tp, full = s._evaluate_store(CONTROL, task, fold, seed, key, pred, y, m, jd)
        so = DG.sample_origins(val, s.S["diag_origins"])
        secs = time.time() - t0
        jdump(dict(job=f"{CONTROL}/{task}/{fold}/s{seed}", key=key, model=CONTROL, task=task, fold=fold, seed=seed, protocol="no_refit",
                   source=info, selected_epoch=int(ck["epoch"]), best_epoch_within_c3b_cap=best_cap, selection_matches_c3b_cap=matched,
                   protocol_note=("identical selection rule (B09 inner best epoch <= C3B cap)" if matched else
                                  f"B09 inner run used cap {info['c3_epoch_cap']}; its selected epoch {ck['epoch']} differs from the "
                                  f"C3B 5-epoch selection ({best_cap}); 5-epoch checkpoint not stored"),
                   seconds=round(secs, 2), utc=utc(), numerics=num, samples=samples, prediction_file=pp.relative_to(s.out).as_posix(),
                   targets_file=tp.relative_to(s.out).as_posix(), full_population={f"h{h}_{k}": v for (h, k), v in full.items()},
                   n_params=nets.n_params(model), diag_origins=so.tolist()), jd / "done.json")
        s.R.charge(f"{CONTROL}/{task}/{fold}", secs, kind="control")
        s.lg(f"control {CONTROL}/{task}/{fold}: epoch {ck['epoch']} (matched selection {matched}); full MAE " +
             ", ".join(f"h{h}={full[(h, 'mae')]:.4f}" for h in BC.H))
        return "done"

    def diagnostic(s):
        if not s.S["units_per_hour"]:
            raise SystemExit("STOP: set UNITS_PER_HOUR (Colab Resources panel) before diagnostic training")
        if not s.S["resume"] and any(s.out.glob("jobs/*/*/*_s*/done.json")):
            raise SystemExit("STOP: RESUME=False but completed C3B jobs exist in this output directory (nothing is deleted); "
                             "use RESUME=True or a new DRIVE_OUT")
        s.reuse_contract_checks()
        s.R.boundary_checks()
        counts = dict(done=0, skipped=0, failed=0, unavailable=0)
        for task in s.S["tasks"]:
            for fold in s.S["folds"]:
                counts[s.control_job(task, fold)] += 1
        stop = None
        todo = [(m, t, f, sd) for m in s.S["models"] for t in s.S["tasks"] for f in s.S["folds"] for sd in s.S["seeds"]]
        s.lg(f"diagnostic: {len(todo)} jobs; budget {s.S['units_budget']} CU; spent {s.units_spent():.2f} CU")
        for j in todo:
            try:
                counts[s.run_job(*j)] += 1
            except BudgetStop as e:
                stop = str(e); s.lg(f"BUDGET STOP: {e}"); break
        st = dict(utc=utc(), counts=counts, budget_stop=stop, units_spent=s.units_spent(), gpu_hours=s.R.spent_hours(),
                  pending=[f"{m}/{t}/{f}/s{sd}" for m, t, f, sd in todo if not s.is_done(m, t, f, sd)])
        jdump(st, s.out / "status.json")
        return st

    # ------------------------------------------------------------------ report
    def report(s):
        from . import report as RP
        return RP.run(s)


def execute(mode, cache, device, drive_out, settings, proj, package_zip=None, log=print, gpu=None, ver=None, t0=None):
    t0 = t0 or time.time()
    pkg = store.sha256(package_zip) if package_zip and Path(package_zip).exists() else None
    x = C3B(drive_out, cache, device, log=log, settings=settings)
    code = C.code_hash(proj)
    d = Path(drive_out) / "code" / code
    if not d.exists():
        d.mkdir(parents=True)
        for sub in ("src", "tests"):
            if (Path(proj) / sub).exists():
                shutil.copytree(Path(proj) / sub, d / sub, ignore=shutil.ignore_patterns("__pycache__"))
        if package_zip and Path(package_zip).exists():
            shutil.copy(package_zip, d / Path(package_zip).name)
    jdump(dict(utc=utc(), mode=mode, settings=x.S, gpu=gpu, cache_verification=ver, package_sha256=pkg, c3b_code_hash=x.code,
               c3_code_hash=x.R.code, data_hash=x.R.data, split_hash=x.R.split, setup_seconds=round(time.time() - t0, 1)),
          Path(drive_out) / "config" / f"session_{x.R.session.replace(':', '')}_{mode}.json")
    x.R.preflight(pkg)
    out = {}
    if mode == "profile":
        out["profile"] = x.profile()
    elif mode == "diagnostic":
        out["status"] = x.diagnostic()
    elif mode != "report":
        raise ValueError(mode)
    out["archive"] = x.report()
    return x, out


def main(mode, drive_in, drive_out, settings, proj="/content/c3bproj", package_zip=None, log=print):
    """Colab entry point (NVIDIA L4 only; reuses the verified UM-C0-003 cache in MyDrive/UM-C1-001)."""
    from ..research import setup
    from ..research.common import require_l4
    device, gpu = require_l4()
    t0 = time.time()
    cache, root, ver = setup.prepare(drive_in, proj=proj, log=log)
    return execute(mode, cache, device, drive_out, settings, proj, package_zip, log, gpu, ver, t0)


def record_units(drive_out, units_after=None, units_before=None, units_per_hour=None, note=""):
    p = Path(drive_out) / "config" / "compute_units.json"
    rec = jload(p, dict(records=[]))
    rec["records"].append(dict(utc=utc(), units_before=units_before, units_after=units_after, units_per_hour=units_per_hour, note=note))
    jdump(rec, p)
    return rec
