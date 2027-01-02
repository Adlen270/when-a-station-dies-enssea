"""UM-FINAL campaign runner (development stages C5G, C5R, C6) on top of the verified C5 / C3 runners.

The runner inherits the C3 machinery (development rows [0, 29184) only, frozen folds, contract and boundary checks, C0
populations, evaluation, OOF store, key identity with the C3 targets) through C5Runner. Official validation and test rows can
never be loaded here (DevData asserts T <= 29184); C7 uses src/campaign/official.py behind its own gates.

Units: every investigation unit has a key (configuration + campaign code + data hash) and a directory units/<stage>/<uid>/;
done units are skipped on resume; a unit starts only if its profiled cost (x MARGIN) fits the remaining stage budget and the
protected reserve; multi-job sets (all folds of a model) start only if the whole set fits. Outcomes are recorded in the ledger.
"""

import json
import math
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..architectures import config as AC
from ..architectures import models as M
from ..architectures import train as TR
from ..architectures.runner import C5Runner
from ..baselines import config as BC
from ..baselines import evaluate as EV
from ..baselines import monitor, store
from ..baselines.data import targets
from ..baselines.train import BudgetStop, is_oom
from . import artifacts as AR
from . import c6 as C6
from . import config as C
from . import core as CO
from . import probes as PR
from . import reps as RP
from . import stats as SS
from .inputs import c5_inputs_st, scenario_mask
from .ledger import BudgetSkip, Ledger, jdump, jload, utc

FOLD_OD = Path(__file__).resolve().parents[2] / "experiments/UM-C2/fold_od.npz"


class CampaignRunner(C5Runner):
    def __init__(s, out, cache=None, root=None, device="cuda", log=print, settings=None, t0=None, **kw):
        CS = {**C.SETTINGS, **(settings or {})}
        S5 = dict(capacity=C.C5_CAPACITY, max_epochs=C.C5_EPOCHS, patience=C.C5_PATIENCE, budget_gpu_hours=None, approved_full=True,
                  c3_dir=CS.get("c3_dir"), require_c3_targets=CS.get("require_c3_targets", True), models=list(AC.PRINCIPAL),
                  evidence_dir=CS.get("evidence_dir", ""))
        super().__init__(out, cache, root, device, log=log, settings=S5, **kw)
        s.CS = CS
        s.code_c = C.code_hash()
        s.L = Ledger(s.out / "budget_ledger.json", CS, session=s.session, t0=t0)
        s._adj_geo = kw.get("adj") if kw.get("adj") is not None else np.asarray(s.cd.adjacency("distance"))
        s.roots = {"C3": AR.locate("C3", CS.get("c3_dir")), "C5": AR.locate("C5", CS.get("c5_dir"))}
        s._cur, s._caches, s._sg, s._tbank, s._th = None, {}, {}, None, {}
        s.dev_folds = {k: dict(v) for k, v in s.folds.items()}                 # immutable development folds (fit cutoffs)
        s.sealed = False                                                       # SealedRunner: state is loaded, never refitted
        s.prof = jload(s.out / "profile" / "campaign_profile.json", {})
        s.declared = jload(s.out / "preflight" / "declared_schedule.json")
        for d in ("units", "profile", "report", "decisions", "state"):
            (s.out / d).mkdir(exist_ok=True)

    # ================================================================= registry of new C6 job models
    def campaign_cfg(s, mid):
        cfg = AC.arch_config("A3", C.C5_CAPACITY)
        cfg["train"].update(max_epochs=C.C5_EPOCHS, patience=C.C5_PATIENCE)
        cfg.update(id=mid, family="campaign", version=C.VERSION)
        if mid == "A3T":
            cfg.update(status_anchor="transition", name="RASP-Net status with persistence-aware transition anchor")
        elif mid.startswith("A3G-"):
            cfg.update(graph=mid[4:], name=f"RASP-Net + {mid[4:]} spatial route (joint training)")
        elif mid.startswith("A3R-"):
            r = mid[4:]
            cfg.update(reps=[dict(C.REPS[r])], rep_id=r, name=f"RASP-Net + {r} representation branch (joint training)")
        elif mid == "A3S":
            cfg.update(arch="rasp_shared", name="RASP-Net selective departure/arrival sharing")
        else:
            raise KeyError(mid)
        return cfg

    def key(s, mid, task, fold, seed):
        if mid in AC.PRINCIPAL or mid in AC.A3_VARIANTS:
            return super().key(mid, task, fold, seed)
        cfg = s.campaign_cfg(mid)
        return BC.job_key(cfg, task, fold, seed, s.code_c, s.data, s.split), cfg

    def run_job(s, mid, task, fold, seed, gate=True):
        if mid not in BC.MODELS:                                                  # name for the shared C3 run_job log line
            BC.MODELS[mid] = dict(name=s.campaign_cfg(mid)["name"], family="campaign")
        s._cur = (mid, task, fold, seed)
        try:
            return super().run_job(mid, task, fold, seed, gate)
        finally:
            s._cur = None

    def maker(s, cfg, task):
        if cfg.get("family") != "campaign":
            return super().maker(cfg, task)
        g = cfg.get("graph", "none")
        graph = None
        if g not in ("none", "self", "network"):
            graph = s.graph_set(s._cur[2], task)[g]
        th = s.thresholds_for(s._cur[2]) if cfg.get("reps") else None
        return lambda: C6.RASPPlus(cfg, task, s.cd.N, graph, cfg.get("reps"), th) if task != "status" else M.RASPStatus(cfg, task, s.cd.N)

    def inp(s, task):
        base = super().inp(task)
        cur = s._cur
        if cur is None or cur[0] in AC.PRINCIPAL:
            return base
        cfg = s.campaign_cfg(cur[0])
        if cfg.get("status_anchor") == "transition":
            tb = s.transition_bank()

            def f(v, t, period, freeze, fm=None):
                b, y, m = base(v, t, period, freeze, fm)
                b["p0"] = tb.anchor(t, freeze)
                return b, y, m
            return f
        if cfg.get("reps"):
            L = max(r["L"] for r in cfg["reps"])

            def g(v, t, period, freeze, fm=None):
                b, y, m = base(v, t, period, freeze, fm)
                z, a, cnt = RP.hist_inputs(v, t, L)
                b.update(z=z, a=a, cnt=cnt)
                return b, y, m
            return g
        return base

    def transition_bank(s):
        if s._tbank is None:
            s._tbank = C6.TransitionBank(s.dd, s.dd.T)
        return s._tbank

    def gate(s, mid, task, fold):
        s.L.gate(s.L.stage, s.est_job(mid, task, fold), f"{mid}/{task}/{fold}")

    def guard(s, what=""):
        """Per-epoch / per-chunk budget guard for long loops (persists elapsed time; BudgetSkip at the cap)."""
        st = s.L.stage
        return lambda: s.L.check(st, what)

    def _neural(s, mid, task, E, val, cfg, seed, jd, check):
        g = s.guard(f"{mid}/{task}/{jd.name}")

        def chk():                                                             # C3 run_job records BudgetStop as a budget stop
            try:
                g()
            except BudgetSkip as e:
                raise BudgetStop(str(e)) from e
        return super()._neural(mid, task, E, val, cfg, seed, jd, chk)

    def verify_c5_keys(s):
        """Every stored C5 A1/A2/A3 job key must equal the key this runner computes (code, configuration, data and split hashes)."""
        rows = []
        for mid in AC.PRINCIPAL:
            for task in C.TASKS:
                for fold in s.CS["folds"]:
                    d = jload(s.roots["C5"] / "jobs" / mid / task / f"{fold}_s0" / "done.json") if s.roots.get("C5") else None
                    want = super().key(mid, task, fold, 0)[0]
                    rows.append(dict(model=mid, task=task, fold=fold, stored=(d or {}).get("key"), expected=want,
                                     verified=bool(d and d.get("key") == want)))
        pd.DataFrame(rows).to_csv(s.out / "preflight" / "c5_key_identity.csv", index=False)
        bad = [r for r in rows if not r["verified"]]
        if bad:
            raise SystemExit("STOP: stored C5 job keys differ from the frozen C5 configuration/data/split: "
                             + ", ".join(f"{r['model']}/{r['task']}/{r['fold']}" for r in bad[:8]))
        s.lg(f"C5 key identity: {len(rows)}/{len(rows)} jobs")
        return len(rows)

    # ================================================================= units
    def unit_dir(s, stage, uid):
        return s.out / "units" / stage / uid.replace("/", "_")

    def unit_done(s, stage, uid, key):
        d = jload(s.unit_dir(stage, uid) / "done.json")
        return d is not None and d.get("key") == key

    def run_unit(s, stage, uid, est_s, fn, key_extra=None):
        """fn(dir) -> dict (summary). Returns outcome."""
        key = C.unit_key(uid=uid, stage=stage, code=s.code_c, data=s.data, extra=key_extra)
        d = s.unit_dir(stage, uid); d.mkdir(parents=True, exist_ok=True)
        if s.unit_done(stage, uid, key):
            return "skipped"
        free = shutil.disk_usage(s.out).free / 2 ** 30
        need = C.STORAGE["min_free_gb"] + C.STORAGE["unit_mb"][stage] / 1024
        if free < need:
            msg = f"Drive free {free:.2f} GB < {need:.2f} GB required (nothing is deleted automatically)"
            jdump(dict(uid=uid, outcome="skipped_storage", reason=msg, utc=utc()), d / "status.json")
            s.L.unit(stage, uid, "skipped_storage", note=msg)
            s.lg(f"    {uid}: skipped_storage ({msg})")
            return "skipped_storage"
        try:
            s.L.gate(stage, est_s, uid)
        except BudgetSkip as e:
            jdump(dict(uid=uid, outcome="skipped_budget", reason=str(e), utc=utc()), d / "status.json")
            s.L.unit(stage, uid, "skipped_budget", note=str(e)[:300])
            s.lg(f"    {uid}: skipped_budget ({e})")
            return "skipped_budget"
        t0 = time.time()
        try:
            res = fn(d) or {}
            sec = time.time() - t0
            jdump(dict(uid=uid, key=key, stage=stage, seconds=round(sec, 2), estimate_s=round(float(est_s), 1), utc=utc(), **res), d / "done.json")
            (d / "failed.json").unlink(missing_ok=True); (d / "status.json").unlink(missing_ok=True)
            s.L.unit(stage, uid, "done", sec, estimate_s=round(float(est_s), 1))
            s.lg(f"    {uid}: done in {sec:.0f} s (estimate {est_s:.0f} s)")
            return "done"
        except (BudgetSkip, BudgetStop) as e:
            s.L.unit(stage, uid, "partial_budget_stop", time.time() - t0, note=str(e)[:300])
            jdump(dict(uid=uid, outcome="partial_budget_stop", reason=str(e), utc=utc()), d / "status.json")
            return "partial_budget_stop"
        except Exception as e:                                                   # noqa: BLE001  recorded, never silent
            jdump(dict(uid=uid, error=repr(e)[:2000], traceback=traceback.format_exc()[-6000:], utc=utc()), d / "failed.json")
            s.L.unit(stage, uid, "failed", time.time() - t0, error=repr(e)[:300])
            s.lg(f"    {uid}: FAILED {e!r}"[:400])
            return "failed"
        finally:
            s.free()

    def skip_design(s, stage, uid, reason):
        d = s.unit_dir(stage, uid); d.mkdir(parents=True, exist_ok=True)
        jdump(dict(uid=uid, outcome="skipped_design", reason=reason, utc=utc()), d / "status.json")
        s.L.unit(stage, uid, "skipped_design", note=reason[:300])

    def blocked(s, stage, uid, reason):
        d = s.unit_dir(stage, uid); d.mkdir(parents=True, exist_ok=True)
        jdump(dict(uid=uid, outcome="blocked", reason=reason, utc=utc()), d / "status.json")
        s.L.unit(stage, uid, "blocked", note=reason[:300])
        s.lg(f"    {uid}: BLOCKED ({reason})")

    # ================================================================= shared helpers
    def sg(s, fold, task):
        k = (fold, task)
        if k not in s._sg:
            s._sg = {k: SS.subgroups(s, fold, task)}                        # keep only the current fold/task on the device
        return s._sg[k]

    def save_stats(s, d, st):
        """Paired sufficient statistics (day blocks x subgroups x horizons, community blocks): with the unit checkpoint and its
        manifest they suffice for every registered comparison, so per-cell prediction files are not stored (review 3)."""
        np.savez_compressed(d / "stats.npz", **{k.replace("/", "__"): v for k, v in st.items()})

    def fold_od(s, fold):
        p = Path(s.CS.get("fold_od") or FOLD_OD)
        if not p.exists():
            return None
        z = np.load(p)
        E = s.fold_end(fold)
        b = list(z["bounds"])
        return z["od"][b.index(E)] if E in b and b.index(E) < len(z["od"]) and z["od"].shape[1] == s.cd.N else None

    def fold_end(s, fold):
        return s.dev_folds[fold]["train"][1]

    def state_path(s, kind, E, task=None):
        return s.out / "state" / (f"thresholds_E{E}.npz" if kind == "thresholds" else f"graphs_E{E}_{task}.npz")

    def graph_set(s, fold, task, cache=None):
        """Graphs fitted on the fold's training rows (functional graph: residual correlations of that task's frozen core), saved
        under state/graphs_E<cutoff>_<task>.npz and bound to every checkpoint trained with them (review 1). A sealed runner only
        loads them."""
        E = s.fold_end(fold)
        k = ("graphs", E, task)
        p = s.state_path("graphs", E, task)
        if k not in s._caches:
            if p.exists():
                z = np.load(p, allow_pickle=False)
                g = {n[:-4]: (z[n], z[n[:-4] + "_w"] if n[:-4] + "_w" in z.files else None) for n in z.files if n.endswith("_idx")}
            elif s.sealed:
                raise SystemExit(f"STOP: graph state {p.name} (bound to the frozen checkpoint) not found")
            else:
                func = CO.residual_corr(cache, s, task) if cache is not None and task != "status" else None
                g = CO.graphs_for_fold(s._adj_geo, s.dist, s.fold_od(fold), func)
                if func is not None or task == "status" or cache is None:
                    arr = {}
                    for n, (i, w) in g.items():
                        arr[n + "_idx"] = i
                        if w is not None:
                            arr[n + "_w"] = w
                    np.savez_compressed(p, **arr)
            s._caches = {kk: vv for kk, vv in s._caches.items() if kk[1] == E}
            s._caches[k] = g
        return s._caches[k]

    def thresholds_at(s, E):
        """Fold-local representation thresholds for fit cutoff E (training windows < E), saved under state/ and bound to the
        checkpoints trained with them; a sealed runner only loads them."""
        if E not in s._th:
            p = s.state_path("thresholds", E)
            if p.exists():
                z = np.load(p, allow_pickle=False)
                s._th[E] = {k: z[k] for k in z.files}
            elif s.sealed:
                raise SystemExit(f"STOP: representation thresholds {p.name} (bound to the frozen checkpoint) not found")
            else:
                th = RP.thresholds(s.dd.view(s.fold_state(E)), E)
                np.savez(p, **{k: np.asarray(v) for k, v in th.items()})
                s._th[E] = th
        return s._th[E]

    def thresholds_for(s, fold, inner=False):
        return s.thresholds_at(s.fold_end(fold) - (BC.INNER_STEPS if inner else 0))

    def c5_ckpt(s, mid, fold, task):
        r = s.roots.get("C5")
        p = None if r is None else r / "jobs" / mid / task / f"{fold}_s0" / "final_model.pt"
        return p if p is not None and p.exists() else None

    def c5_oof(s, mid, fold, task):
        return AR.oof(s.roots["C5"], mid, fold, task)["values"]

    def n_val(s, fold):
        a, b = s.folds[fold]["validation"]
        return b - a

    # ================================================================= cost estimates (profiled)
    def est(s, kind, fold, task=None, sub=None):
        P = s.prof
        if not P:
            raise BudgetSkip("no campaign profile: run MODE='preflight' first")
        E = s.folds[fold]["train"][1]; nv = s.n_val(fold); steps = math.ceil(E / 16)
        tk = "status" if task == "status" else "flow"
        ev = P["stats_s"]
        if kind == "cache":
            return P["core_s_per_origin"][tk] * (E + nv)
        if kind == "branch":
            return C.BRANCH["epochs"] * steps * P["branch_s_per_step"].get(sub, P["branch_s_per_step"]["geo"]) + nv * 1e-3 + ev
        if kind == "perturb":
            return len(C.PERTURB) * (ev + nv * 1e-3)
        if kind == "probe":
            return C.PROBE["epochs"] * steps * P["probe_s_per_step"] + 5 * (ev + nv * 2e-3)
        if kind == "rep_screen":
            ie = E - BC.INNER_STEPS
            return C.REP["epochs"] * math.ceil(ie / 16) * P["rep_s_per_step"][sub] + BC.INNER_STEPS * P["rep_pred_s_per_origin"][sub]
        if kind == "rep":
            return C.REP["epochs"] * steps * P["rep_s_per_step"][sub] + 3 * (nv * P["rep_pred_s_per_origin"][sub] + ev)
        if kind == "rep_branch":
            return C.BRANCH["epochs"] * steps * P["rep_s_per_step"][sub] + nv * P["rep_pred_s_per_origin"][sub] + ev
        if kind == "robust":
            return (len(C.ROBUST) + 1) * (nv * P["predict_s_per_origin"][f"{sub}/{tk}"] + ev)
        raise KeyError(kind)

    def est_job(s, mid, task, fold):
        """C3-protocol job (inner <= 4 epochs + holdout, refit <= 4 epochs, prediction, C3 evaluation) from the profiled step."""
        P = s.prof
        E = s.folds[fold]["train"][1]; ie = E - BC.INNER_STEPS; nv = s.n_val(fold)
        tk = "status" if task == "status" else "flow"
        step = P["job_step_s"].get(f"{mid}/{tk}") or P["job_step_s"][f"A3/{tk}"]
        hold = P["job_hold_s_per_origin"].get(tk, 3e-3)
        n = C.C5_EPOCHS
        ev = P["ev_s"].get(tk, 120.0)
        mult = 2 if mid == "A3S" else 1
        return n * (math.ceil(ie / 16) * step + BC.INNER_STEPS * hold) + n * math.ceil(E / 16) * step + nv * hold * 2 + ev * mult

    # ================================================================= profiling (real losses, F4, all stations)
    def profile(s, force=False):
        if s.prof and s.prof.get("code_hash") == s.code_c and s.prof.get("device") == s.dd.device.type and not force:
            s.lg("campaign profile: reusing the measurement for this code/device")
            return s.prof
        t_start = time.time()
        dev = s.dd.device
        f4 = "F4" if "F4" in s.folds else list(s.folds)[-1]
        E = s.folds[f4]["train"][1]; val = s.folds[f4]["validation"]
        v = s.dd.view(s.fold_state(E))
        n = s.CS["profile_steps"]
        sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
        P = dict(code_hash=s.code_c, device=dev.type, n_stations=s.cd.N, utc=utc(), core_s_per_origin={}, branch_s_per_step={},
                 rep_s_per_step={}, rep_pred_s_per_origin={}, predict_s_per_origin={}, job_step_s={}, job_hold_s_per_origin={}, ev_s={})
        rows = []

        def timed(fn):
            sync(); t0 = time.time(); r = fn(); sync()
            return time.time() - t0, r
        # core cache rate + branch / probe step (fresh A3 model: identical cost to the trained one)
        for task in ("departures", "status"):
            cfg = AC.arch_config("A3", C.C5_CAPACITY)
            model = M.build(cfg, task, s.cd.N).to(dev).eval()
            o = torch.arange(max(0, E - 16 * (n + 2)), E, device=dev)
            sec, cache = timed(lambda: CO.build_cache(s, f4, task, model, origins=torch.cat([o, torch.arange(val[0], val[0] + 64, device=dev)])))
            P["core_s_per_origin"]["status" if task == "status" else "flow"] = sec / (len(o) + 64)
            cache.E = E
            if task != "status":
                g = CO.graphs_for_fold(s._adj_geo, s.dist, s.fold_od(f4), None)
                for kind in ("geo", "adaptive", "network"):
                    idx, w = g[kind] if kind in g else (None, None)
                    mk = lambda kind=kind, idx=idx, w=w: CO.Branch(cache.a.shape[-1], 1, kind, s.cd.N, idx, w)
                    sec, _ = timed(lambda: CO.train_branch(mk, cache, v, task, epochs=1))
                    P["branch_s_per_step"][kind] = sec / max(1, len(o) // 16)
                bank = PR.ResidualBank(cache, v, task)
                gs = PR.graph_spec("geo", g, dev)
                sec, _ = timed(lambda: CO.train_branch(lambda: PR.Probe(1), cache, v, task, epochs=1, extra=PR.extra_fn(bank, gs)))
                P["probe_s_per_step"] = sec / max(1, len(o) // 16)
            del cache
            s.free()
        # representations
        banks = s.banks()
        for r, rep in C.REPS.items():
            th = s.thresholds_for(f4)
            mk = lambda rep=rep, th=th: RP.RepNet([rep], "departures", s.cd.N, th)
            try:
                sec, (m_, h) = timed(lambda: RP.train_rep(mk, v, s.dd, banks, "departures", E, E, rep["L"], epochs=1, max_steps=n))
                P["rep_s_per_step"][r] = sec / max(1, h[-1]["steps"])
                sec, _ = timed(lambda: RP.predict_rep(m_, v, s.dd, banks, "departures", (val[0], val[0] + 64), E, rep["L"]))
                P["rep_pred_s_per_origin"][r] = sec / 64
                rows.append(dict(unit=f"rep/{r}", status="ok", params=RP.n_params(m_)))
            except Exception as e:                                               # noqa: BLE001  recorded; the representation is not scheduled
                rows.append(dict(unit=f"rep/{r}", status="oom" if is_oom(e) else "failed", error=repr(e)[:300]))
                s.lg(f"    profile rep {r}: {e!r}"[:300])
            s.free()
        # C3-protocol jobs: measured short training bursts with the real C5 inputs and losses
        for mid, task in (("A3", "departures"), ("A3", "status"), ("A1", "departures"), ("A2", "departures")):
            cfg = AC.arch_config(mid, C.C5_CAPACITY)
            mk = lambda cfg=cfg, task=task: M.build(cfg, task, s.cd.N)
            inp = s.inp(task)
            sec, (m_, h, _) = timed(lambda: TR.train_phase(mk, inp, v, task, cfg, (0, E), 1, 0, 16 if dev.type == "cuda" else 4,
                                                            s.out / "profile" / "tmp", "prof", log=lambda *a: None, max_steps=n))
            tk = "status" if task == "status" else "flow"
            P["job_step_s"][f"{mid}/{tk}"] = sec / max(1, h[-1]["steps"])
            sec, _ = timed(lambda: TR.predict(m_, inp, v, task, (val[0], val[0] + 64), E, 32))
            P["job_hold_s_per_origin"][tk] = sec / 64
            for t2 in (("departures", "status") if mid == "A3" else ("departures",)):
                P["predict_s_per_origin"][f"{mid}/{'status' if t2 == 'status' else 'flow'}"] = sec / 64
            s.free()
        for mid in ("A1", "A2"):
            P["predict_s_per_origin"].setdefault(f"{mid}/status", P["predict_s_per_origin"][f"{mid}/flow"] * 1.2)
        mk = lambda: C6.RASPShared(AC.arch_config("A3", C.C5_CAPACITY), s.cd.N)
        sec, (_, h, _, _) = timed(lambda: C6.train_shared(mk, v, s.dd, banks, (0, E), E, 1, 0, s.out / "profile" / "tmp", "shared",
                                                           log=lambda *a: None, max_steps=n))
        P["job_step_s"]["A3S/flow"] = sec / max(1, h[-1]["steps"])
        P["job_step_s"]["A3T/status"] = P["job_step_s"]["A3/status"] * 1.05
        for g_ in ("geo", "od", "func", "random_deg", "random_dist", "network", "self"):
            P["job_step_s"][f"A3G-{g_}/flow"] = P["job_step_s"]["A3/flow"] * 1.15
        for r in C.REPS:
            if r in P["rep_s_per_step"]:
                P["job_step_s"][f"A3R-{r}/flow"] = P["job_step_s"]["A3/flow"] + P["rep_s_per_step"][r]
        # evaluation cost: fast statistics (measured) and the C3 evaluation (C5 measured values when available)
        sg = s.sg(f4, "departures")
        o = torch.arange(*val, device=dev)
        y, m = targets(v, o, val[1], "departures")
        sec, _ = timed(lambda: SS.unit_stats(torch.ones_like(y), y, m, sg, "departures"))
        P["stats_s"] = sec * 3                                                  # status statistics are slower
        P["ev_s"] = s._ev_seconds()
        P["seconds"] = round(time.time() - t_start, 1)
        jdump(P, s.out / "profile" / "campaign_profile.json")
        pd.DataFrame(rows).to_csv(s.out / "profile" / "profile_units.csv", index=False)
        shutil.rmtree(s.out / "profile" / "tmp", ignore_errors=True)
        s.prof = P
        s.lg(f"campaign profile: {P['seconds']} s; core {P['core_s_per_origin']}; reps {len(P['rep_s_per_step'])}/{len(C.REPS)}")
        return P

    def _ev_seconds(s):
        out = {}
        r = s.roots.get("C5")
        if r is not None:
            for tk, task in (("flow", "departures"), ("status", "status")):
                v = [json.loads(p.read_text(encoding="utf-8")).get("eval_seconds") for p in (r / "jobs" / "A3" / task).glob("*/done.json")]
                v = [x for x in v if x]
                if v:
                    out[tk] = float(max(v))
        out.setdefault("flow", 30.0); out.setdefault("status", 100.0)
        return out

    # ================================================================= declared schedule and complete-group gating (review 3, 4)
    def _done(s, st, uid):
        return (s.unit_dir(st, uid) / "done.json").exists()

    def stage_items(s, st):
        """[(group, mandatory, [(uid, seconds, shared_key, done)], {shared_key: seconds})] in registered priority order. Shared
        costs (frozen-core caches) are charged once, to the first included group that needs them."""
        G = {g: [] for g, _ in C.GROUPS[st]}
        shared = {}
        F = s.CS["folds"]
        if st == "C5G":
            for task in C.TASKS:
                kinds = C.GRAPHS if task != "status" else C.GRAPHS_STATUS
                for f in F:
                    ck = f"cache/{task}/{f}"
                    shared[ck] = s.est("cache", f, task)
                    tag = f"{task}/{f}"
                    G["g2_matched"].append((f"core/{tag}", s.prof["stats_s"], ck))
                    for k in kinds:
                        G["g2_adaptive" if k == "adaptive" else "g2_matched"].append((f"g2/{k}/{tag}", s.est("branch", f, task, k), ck))
                    G["g3_interventions"].append((f"g3/{tag}", s.est("perturb", f, task), ck))
                    if task != "status":
                        G["g1_probes"] += [(f"g1/{q}/{tag}", s.est("probe", f, task), ck) for q in C.PROBES]
                        G["g4_corruption"].append((f"g4corr/{tag}", s.est("perturb", f, task) + s.prof["core_s_per_origin"]["flow"] * s.n_val(f), ck))
        elif st == "C5R":
            sf = C.SCREEN["fold"]
            okr = [r for r in C.REPS if r in s.prof.get("rep_s_per_step", {})]
            alts = [r for r in okr if r not in ("R0", "R0L", "R2N")]
            worst = max(alts, key=lambda r: s.prof["rep_s_per_step"][r]) if alts else "R0"
            promo = jload(s.out / "decisions" / "c5r_promotion.json") or {}
            G["screen"] = [(f"screen/{r}/{t}", s.est("rep_screen", sf, t, r), None) for r in okr for t in C.FLOW_TASKS]
            G["controls"] = [(f"rep/{r}/{t}/{f}", s.est("rep", f, t, r), None) for r in ("R0", "R0L") if r in okr for t in C.FLOW_TASKS for f in F]
            pr = promo.get("promoted")
            for i in range(C.SCREEN["max_promote"]):
                r = pr[i] if pr is not None and i < len(pr) else (None if pr is not None else worst)
                G[f"alt{i + 1}"] = [] if r is None else [(f"rep/{r}/{t}/{f}", s.est("rep", f, t, r), None) for t in C.FLOW_TASKS for f in F]
            hy = promo.get("hybrid") if pr is not None else ["R0", worst]
            G["hybrid"] = [] if not hy else [(f"rep/R9/{t}/{f}", s.est("rep", f, t, hy[1]), None) for t in C.FLOW_TASKS for f in F]
            best = (pr[0] if pr else None) if pr is not None else worst
            for t in C.FLOW_TASKS:
                for f in F:
                    shared[f"cache/{t}/{f}"] = s.est("cache", f, t)
                    if best:
                        G["incremental"] += [(f"inc/{r}/{t}/{f}", s.est("rep_branch", f, t, r), f"cache/{t}/{f}") for r in (C.REP_CONTROL[best], best)]
        elif st == "C6":
            G["robustness"] = [(f"robust/{m}/{t}/{f}", s.est("robust", f, t, m), None) for m in C.ROBUST_MODELS for t in C.TASKS for f in F]
            G["diagnosis"] = [("status_diagnosis", 600.0, None)]
            G["A3S"] = [(f"job/A3S/departures/{f}/s0", s.est_job("A3S", "departures", f), None) for f in F]
            G["A3T"] = [(f"job/A3T/status/{f}/s0", s.est_job("A3T", "status", f), None) for f in F]
            comp = (jload(s.out / "decisions" / "c6a_component.json") or {}).get("mid") or "A3G-geo"
            G["A3plus"] = [(f"job/{comp}/{t}/{f}/s0", s.est_job(comp, t, f), None) for t in C.FLOW_TASKS for f in F]
            G["seed1"] = [(f"job/A3/{t}/{f}/s1", s.est_job("A3", t, f), None) for t in C.FLOW_TASKS for f in F] if s.CS.get("extra_seed") else []
        elif st == "C7":
            from . import official as OF
            G.update(OF.c7_items(s))
        out = []
        for g, mand in C.GROUPS[st]:
            out.append((g, mand, [(u, float(e), k, s._item_done(st, u)) for u, e, k in G[g]], shared))
        return out

    def _item_done(s, st, uid):
        if uid.startswith("job/"):
            _, mid, t, f, sd = uid.split("/")
            return s.is_done(mid, t, f, int(sd[1:])) if mid != "A3S" else s.shared_done(f)
        if st == "C7":
            return False
        return s._done(st, uid)

    def plan_stage(s, st, declare=False):
        """Included groups: registered priority order; a group is included only if its complete pending cost (x margin) fits what
        remains of the stage cap after the groups before it; mandatory groups must all fit, else the stage does not start."""
        items = s.stage_items(st)
        decl = None if declare or not s.declared else s.declared["stages"][st]["included"]
        rem = s.L.remaining_h(st) * 3600 / s.CS["margin"]
        cum, covered, inc, rows, ok = 0.0, set(), [], [], True
        for g, mand, its, shared in items:
            pend = [x for x in its if not x[3]]
            keys = {x[2] for x in pend if x[2]} - covered
            cost = sum(x[1] for x in pend) + sum(shared[k] for k in keys)
            allowed = decl is None or g in decl
            fits = cum + cost <= rem
            take = allowed and fits and (len(its) > 0)
            if mand and not (allowed and fits):
                ok = False
            if take or (mand and not len(its)):
                inc.append(g); cum += cost; covered |= keys
            rows.append(dict(stage=st, group=g, mandatory=mand, units=len(its), pending=len(pend), pending_seconds=round(cost, 1),
                             upper_seconds=round(cost * s.CS["margin"], 1), declared=allowed, fits=fits, included=g in inc))
        return dict(stage=st, included=inc if ok else [], mandatory_ok=ok, rows=rows, remaining_s=round(rem * s.CS["margin"], 1))

    def begin_stage(s, st):
        """Plan at stage start; record excluded groups once (whole groups, never partial). Returns the included set or None."""
        s.L.begin(st)
        pl = s.plan_stage(st)
        jdump(pl, s.out / "decisions" / f"{st.lower()}_plan.json")
        if not pl["mandatory_ok"]:
            msg = f"{st}: the mandatory confirmatory groups do not fit the remaining stage budget; stage not started"
            s.L.unit(st, f"group/{st}/mandatory", "skipped_budget", note=msg)
            s.L.set_stage_status(st, "partial_budget_stop", msg)
            s.lg(msg)
            return None
        for r in pl["rows"]:
            if not r["included"] and r["pending"]:
                s.L.unit(st, f"group/{st}/{r['group']}", "not_declared" if not r["declared"] else "skipped_budget",
                         note=f"complete group ({r['pending']} units, {r['upper_seconds']:.0f} s with margin) not started")
        s.lg(f"{st}: included groups {pl['included']}")
        return set(pl["included"])

    # ================================================================= C5G
    def run_c5g(s):
        st = "C5G"
        inc = s.begin_stage(st)
        if inc is None:
            return dict(decision=s.decide_c5g())
        for task in C.TASKS:
            kinds = [k for k in (C.GRAPHS if task != "status" else C.GRAPHS_STATUS) if k != "adaptive" or "g2_adaptive" in inc]
            for fold in s.CS["folds"]:
                tag = f"{task}/{fold}"
                uids = ([f"core/{tag}"] + [f"g2/{k}/{tag}" for k in kinds] + ([f"g3/{tag}"] if "g3_interventions" in inc else [])
                        + ([f"g1/{q}/{tag}" for q in C.PROBES] if task != "status" and "g1_probes" in inc else [])
                        + ([f"g4corr/{tag}"] if task != "status" and "g4_corruption" in inc else []))
                if all(s._done(st, u) for u in uids):
                    continue
                ck = s.c5_ckpt("A3", fold, task)
                if ck is None:
                    for u in uids:
                        s.blocked(st, u, "C5 A3 checkpoint not found on Drive")
                    continue
                try:
                    s.L.gate(st, s.est("cache", fold, task), f"cache/{tag}")
                except BudgetSkip as e:
                    for u in uids:
                        s.L.unit(st, u, "skipped_budget", note=str(e)[:300])
                    s.lg(f"C5G {tag}: skipped_budget ({e})")
                    continue
                model, _ = CO.load_core(s, fold, task, ck)
                cache = CO.build_cache(s, fold, task, model)
                rep = CO.reproduce_check(cache, s.c5_oof("A3", fold, task), task)
                jdump(rep, s.unit_dir(st, f"core/{tag}") / "reproduce.json")
                if not rep["ok"]:
                    for u in uids:
                        s.blocked(st, u, f"cached core does not reproduce the stored C5 OOF ({rep})")
                    del cache; s.free(); continue
                s._g_fold_task(st, task, fold, cache, kinds, inc)
                del cache, model
                s.free()
        out = dict(decision=s.decide_c5g())
        s.L.set_stage_status(st, s.stage_outcome(st))
        return out

    def _g_fold_task(s, st, task, fold, cache, kinds, inc):
        v = s.dd.view(s.fold_state(cache.E))
        tag = f"{task}/{fold}"
        sg = s.sg(fold, task)
        graphs = s.graph_set(fold, task, cache)
        kout = 3 if task == "status" else 1
        wl = cache.a.shape[-1]

        def ev(pred, y, m):
            return SS.unit_stats(pred, y, m, sg, task)

        def core_unit(d):
            p, y, m = CO.predict_branch(None, cache, v, task, core_only=True)
            s.save_stats(d, ev(p, y, m))
            return dict(kind="core")
        s.run_unit(st, f"core/{tag}", s.prof["stats_s"], core_unit)
        trained = {}
        for k in kinds:
            if k not in ("self", "network") and k not in graphs:
                s.blocked(st, f"g2/{k}/{tag}", f"{k} graph unavailable for {fold}"); continue
            idx, w = graphs.get(k, (None, None)) if k not in ("self", "network") else (None, None)
            mk = lambda k=k, idx=idx, w=w: CO.Branch(wl, kout, k, s.cd.N, idx, w, C.BRANCH["adaptive_rank"])

            def g2(d, mk=mk, k=k):
                m_, hist = CO.train_branch(mk, cache, v, task, seed=0, check=s.guard(f"g2/{k}/{tag}"))
                p, y, m = CO.predict_branch(m_, cache, v, task)
                s.save_stats(d, ev(p, y, m))
                torch.save(m_.state_dict(), d / "branch.pt")
                pd.DataFrame(hist).to_csv(d / "curves.csv", index=False)
                trained[k] = m_
                return dict(kind=k, n_params=CO.n_params(m_), epochs=len(hist), final_train_loss=hist[-1]["train_loss"])
            s.run_unit(st, f"g2/{k}/{tag}", s.est("branch", fold, task, k), g2)
            if k not in trained and (s.unit_dir(st, f"g2/{k}/{tag}") / "branch.pt").exists():
                m_ = mk().to(s.dd.device)
                m_.load_state_dict(torch.load(s.unit_dir(st, f"g2/{k}/{tag}") / "branch.pt", map_location=s.dd.device, weights_only=True))
                trained[k] = m_.eval()

        def g3(d):
            res = {}
            for gk in [g for g in ("geo", "od") if g in trained]:
                for pk in C.PERTURB:
                    m_ = trained[gk]
                    kind, idx, w = CO.perturb(pk, graphs[gk], seed=0)
                    m_.set_graph(kind, idx, w)
                    p, y, m = CO.predict_branch(m_, cache, v, task)
                    stt = ev(p, y, m)
                    np.savez_compressed(d / f"stats_{gk}_{pk}.npz", **{a.replace("/", "__"): b for a, b in stt.items()})
                    m_.set_graph(gk, *graphs[gk])
                    res[f"{gk}/{pk}"] = SS.metrics_of(SS.pooled_h(stt, "full"), task)
            return dict(interventions=res, note="frozen-checkpoint inference-only interventions")
        if "g3_interventions" in inc:
            s.run_unit(st, f"g3/{tag}", s.est("perturb", fold, task), g3)
        if task == "status":
            return
        bank = PR.ResidualBank(cache, v, task)
        for pk in (C.PROBES if "g1_probes" in inc else ()):
            if pk == "od" and "od" not in graphs:
                s.blocked(st, f"g1/{pk}/{tag}", "OD graph unavailable"); continue

            def g1(d, pk=pk):
                gsp = PR.graph_spec(pk, graphs, s.dd.device)
                m_, hist = CO.train_branch(lambda: PR.Probe(1), cache, v, task, extra=PR.extra_fn(bank, gsp), check=s.guard(f"g1/{pk}/{tag}"))
                p, y, m = CO.predict_branch(m_, cache, v, task, extra=PR.extra_fn(bank, gsp))
                s.save_stats(d, ev(p, y, m))
                lag = {}
                if pk == "geo":
                    for k in range(1, C.PROBE["lags"] + 1):
                        p2, _, _ = CO.predict_branch(m_, cache, v, task, extra=PR.extra_fn(bank, gsp, drop_lag=k))
                        st2 = ev(p2, y, m)
                        np.savez_compressed(d / f"stats_droplag{k}.npz", **{a.replace("/", "__"): b for a, b in st2.items()})
                        lag[k] = SS.metrics_of(SS.pooled_h(st2, "full"), task)
                return dict(probe=pk, epochs=len(hist), lag_removal=lag)
            s.run_unit(st, f"g1/{pk}/{tag}", s.est("probe", fold, task), g1)

        def g4corr(d):
            keep, _ = scenario_mask("station_missing20_3h", torch.arange(1, device=s.dd.device), s.cd.N, AC.LOOKBACK, s.geo_comm, 0)
            model, _ = CO.load_core(s, fold, task, s.c5_ckpt("A3", fold, task))
            val = cache.val
            cc = CO.build_cache(s, fold, task, model, avail_fn=lambda o: keep.expand(len(o), -1, -1), origins=torch.arange(*val, device=s.dd.device))
            cc.E = cache.E
            res = {}
            for k in ["core"] + [g for g in ("self", "geo", "od", "network") if g in trained]:
                p, y, m = CO.predict_branch(trained.get(k), cc, v, task, core_only=k == "core")
                stt = ev(p, y, m)
                np.savez_compressed(d / f"stats_{k}.npz", **{a.replace("/", "__"): b for a, b in stt.items()})
                res[k] = SS.metrics_of(SS.pooled_h(stt, "full"), task)
            return dict(scenario="station_missing20_3h (simulated)", results=res)
        if "g4_corruption" in inc:
            s.run_unit(st, f"g4corr/{tag}", s.est("perturb", fold, task) + s.prof["core_s_per_origin"]["flow"] * s.n_val(fold), g4corr)

    # ================================================================= C5R
    def run_c5r(s):
        st = "C5R"
        inc = s.begin_stage(st)
        if inc is None:
            return dict(promotion=None, decision=None)
        banks = s.banks()
        sf = C.SCREEN["fold"]                                                    # F1 inner holdout: precedes every outer month
        E1 = s.fold_end(sf); ie = E1 - BC.INNER_STEPS
        v_in = s.dd.view(s.fold_state(ie))
        okr = [r for r in C.REPS if r in s.prof.get("rep_s_per_step", {})]
        for r in C.REPS:
            if r not in okr:
                s.blocked(st, f"screen/{r}", "representation failed or ran out of memory in profiling")
        for r in okr:
            for task in C.FLOW_TASKS:
                def scr(d, r=r, task=task):
                    th = s.thresholds_for(sf, inner=True)
                    m_, hist = RP.train_rep(lambda: RP.RepNet([C.REPS[r]], task, s.cd.N, th), v_in, s.dd, banks, task, ie, ie, C.REPS[r]["L"],
                                            check=s.guard(f"screen/{r}/{task}"))
                    p, y, m = RP.predict_rep(m_, v_in, s.dd, banks, task, (ie, E1), ie, C.REPS[r]["L"])
                    nll, mae = RP.holdout_nll(p, y, m)
                    pd.DataFrame(hist).to_csv(d / "curves.csv", index=False)
                    return dict(rep=r, task=task, holdout_nll=nll, holdout_mae=mae, n_params=RP.n_params(m_), holdout=[ie, E1], screen_fold=sf)
                s.run_unit(st, f"screen/{r}/{task}", s.est("rep_screen", sf, task, r), scr)
        promo = jload(s.out / "decisions" / "c5r_promotion.json")
        if promo is None:                                                        # frozen once written (resume never re-promotes)
            promo = s.promote_reps()
            jdump(promo, s.out / "decisions" / "c5r_promotion.json")
        run = [r for r in ("R0", "R0L") if r in okr and "controls" in inc]
        run += [r for i, r in enumerate(promo["promoted"]) if f"alt{i + 1}" in inc]
        run += ["R9"] if promo.get("hybrid") and "hybrid" in inc else []
        for r in run:
            reps = [C.REPS[x] for x in (promo["hybrid"] if r == "R9" else [r])]
            sub = r if r != "R9" else promo["hybrid"][1]
            for task in C.FLOW_TASKS:
                for fold in s.CS["folds"]:
                    def pr(d, r=r, task=task, fold=fold, reps=reps):
                        E = s.fold_end(fold); val = tuple(s.folds[fold]["validation"])
                        v = s.dd.view(s.fold_state(E))
                        th = s.thresholds_for(fold)
                        L = max(x["L"] for x in reps)
                        m_, hist = RP.train_rep(lambda: RP.RepNet(reps, task, s.cd.N, th), v, s.dd, banks, task, E, E, L,
                                                check=s.guard(f"rep/{r}/{task}/{fold}"))
                        sg = s.sg(fold, task)
                        res = {}
                        for sc in C.CORRUPT_EVAL:
                            keep, _ = scenario_mask(sc, torch.arange(1, device=s.dd.device), s.cd.N, L, s.geo_comm, 0)
                            fn = None if sc == "clean" else (lambda o, keep=keep: keep.expand(len(o), -1, -1))
                            p, y, m = RP.predict_rep(m_, v, s.dd, banks, task, val, E, L, fn)
                            stt = SS.unit_stats(p, y, m, sg, task)
                            if sc == "clean":
                                s.save_stats(d, stt)
                            else:
                                np.savez_compressed(d / f"stats_{sc}.npz", **{a.replace("/", "__"): b for a, b in stt.items()})
                            res[sc] = SS.metrics_of(SS.pooled_h(stt, "full"), task)
                        torch.save(m_.state_dict(), d / "model.pt")
                        pd.DataFrame(hist).to_csv(d / "curves.csv", index=False)
                        return dict(rep=r, components=[x["kind"] for x in reps], n_params=RP.n_params(m_), results=res,
                                    thresholds_state=s.state_path("thresholds", E).name)
                    s.run_unit(st, f"rep/{r}/{task}/{fold}", s.est("rep", fold, task, sub), pr)
        if promo["promoted"] and "incremental" in inc:
            s._rep_incremental(st, promo)
        out = dict(promotion=promo, decision=s.decide_c5r(promo))
        s.L.set_stage_status(st, s.stage_outcome(st))
        return out

    def _rep_incremental(s, st, promo):
        """Best promoted representation vs its matched raw control as a branch on the frozen RASP-Net core (flows, F1-F4)."""
        best = promo["promoted"][0]
        ctrl = C.REP_CONTROL[best]
        for task in C.FLOW_TASKS:
            for fold in s.CS["folds"]:
                uids = [f"inc/{r}/{task}/{fold}" for r in (ctrl, best)]
                if all((s.unit_dir(st, u) / "done.json").exists() for u in uids):
                    continue
                ck = s.c5_ckpt("A3", fold, task)
                if ck is None:
                    for u in uids:
                        s.blocked(st, u, "C5 A3 checkpoint not found")
                    continue
                try:
                    s.L.gate(st, s.est("cache", fold, task) + sum(s.est("rep_branch", fold, task, r) for r in (ctrl, best)), f"inc/{task}/{fold}")
                except BudgetSkip as e:
                    for u in uids:
                        s.L.unit(st, u, "skipped_budget", note=str(e)[:300])
                    continue
                model, _ = CO.load_core(s, fold, task, ck)
                cache = CO.build_cache(s, fold, task, model)
                v = s.dd.view(s.fold_state(cache.E))
                th = s.thresholds_for(fold)
                for r in (ctrl, best):
                    L = C.REPS[r]["L"]

                    def inc(d, r=r, L=L):
                        ex = lambda o: dict(zip(("z", "a", "cnt"), RP.hist_inputs(v, o, L)))
                        m_, hist = CO.train_branch(lambda: RP.RepBranch([C.REPS[r]], th), cache, v, task, extra=ex, check=s.guard(f"inc/{r}"))
                        p, y, m = CO.predict_branch(m_, cache, v, task, extra=ex)
                        s.save_stats(d, SS.unit_stats(p, y, m, s.sg(fold, task), task))
                        return dict(rep=r, n_params=CO.n_params(m_))
                    s.run_unit(st, f"inc/{r}/{task}/{fold}", s.est("rep_branch", fold, task, r), inc)
                del cache, model
                s.free()

    def promote_reps(s):
        """Pre-registered screening rule (F1 inner holdout [16032, 17376), both flow tasks; precedes all outer months): rel = NLL(rep) / NLL(matched control) - 1 averaged over
        tasks; promote <= 3 alternatives with the lowest rel, none with rel > 2%; hybrid R9 = control + best only if best rel <= 0."""
        rows = []
        for r in C.REPS:
            for t in C.FLOW_TASKS:
                d = jload(s.unit_dir("C5R", f"screen/{r}/{t}") / "done.json")
                if d:
                    rows.append(dict(rep=r, task=t, nll=d["holdout_nll"], mae=d["holdout_mae"], n_params=d["n_params"]))
        df = pd.DataFrame(rows)
        if not len(df):
            return dict(promoted=[], hybrid=None, table=[], reason="no screening results")
        piv = df.pivot_table(index="rep", columns="task", values="nll")
        rel = {}
        for r in piv.index:
            c = C.REP_CONTROL[r]
            if r in ("R0", "R0L") or c not in piv.index or piv.loc[r].isna().any():
                continue
            rel[r] = float(np.mean([piv.loc[r, t] / piv.loc[c, t] - 1 for t in piv.columns]))
        cand = sorted([r for r, x in rel.items() if x <= C.SCREEN["max_worse"] and r != "R2N"], key=lambda r: rel[r])[:C.SCREEN["max_promote"]]
        hyb = [C.REP_CONTROL[cand[0]], cand[0]] if cand and rel[cand[0]] <= 0 else None
        df.to_csv(s.out / "decisions" / "c5r_screening.csv", index=False)
        return dict(promoted=cand, hybrid=hyb, rel_to_control=rel,
                    magnitude_test=dict(R2_minus_R2N=(rel.get("R2", np.nan) - rel.get("R2N", np.nan)) if "R2" in rel and "R2N" in rel else None),
                    rule="<= 3 lowest NLL relative to matched control, none worse than +2%; R2N diagnostic only; hybrid if best <= 0",
                    screen_holdout=f"{C.SCREEN['fold']} inner holdout", interpretation="F1-F4 comparisons of promoted representations are "
                    "selection-conditioned (promotion used development data); they are not independent confirmation")

    def _set_fits(s, st, est_s, what):
        try:
            s.L.gate(st, est_s, what)
            return True
        except BudgetSkip as e:
            s.lg(f"    {what}: whole set does not fit ({e}); not started")
            return False

    # ================================================================= C6
    def run_c6(s):
        st = "C6"
        inc = s.begin_stage(st)
        if inc is None:
            return dict(acceptance=s.c6_acceptance())
        out = {}
        # D: robustness of the frozen C5 architectures (central contribution) -------------------------------------
        for mid in C.ROBUST_MODELS:
            for task in C.TASKS:
                for fold in s.CS["folds"]:
                    uid = f"robust/{mid}/{task}/{fold}"
                    ck = s.c5_ckpt(mid, fold, task)
                    if ck is None:
                        s.blocked(st, uid, "C5 checkpoint not found"); continue

                    def rob(d, mid=mid, task=task, fold=fold, ck=ck):
                        E = s.folds[fold]["train"][1]; val = tuple(s.folds[fold]["validation"])
                        v = s.dd.view(s.fold_state(E))
                        cfg = AC.arch_config(mid, C.C5_CAPACITY)
                        model = M.build(cfg, task, s.cd.N).to(s.dd.device)
                        model.load_state_dict(torch.load(ck, map_location=s.dd.device, weights_only=True))
                        sg = s.sg(fold, task)
                        res = {}
                        for sc in ("clean",) + C.ROBUST:
                            p, y, m = C6.predict_corrupted(model, v, s.dd, s.banks(), task, val, E, sc, s.geo_comm)
                            stt = SS.unit_stats(p, y, m, sg, task)
                            np.savez_compressed(d / f"stats_{sc}.npz", **{a.replace("/", "__"): b for a, b in stt.items()})
                            res[sc] = SS.metrics_of(SS.pooled_h(stt, "full"), task)
                        return dict(model=mid, results=res, simulated=True)
                    s.run_unit(st, uid, s.est("robust", fold, task, mid), rob)
        # B: status diagnosis (stored OOF, no training) ---------------------------------------------------------------
        def diag(d):
            df, trig = C6.status_diagnosis(s.cd, s.roots["C3"], s.roots["C5"], d, s.CS["folds"], log=s.lg)
            fp = C6.flow_info_probe(s.cd, s.roots["C3"], s.roots["C5"], s.CS["folds"], device=str(s.dd.device))
            fp.to_csv(d / "flow_information_probe.csv", index=False)
            return dict(trigger=trig, rows=len(df))
        if s.roots.get("C3") is None or s.roots.get("C5") is None:
            s.blocked(st, "status_diagnosis", "C3 or C5 artifacts not found")
        else:
            s.run_unit(st, "status_diagnosis", 600.0, diag)
        trig = (jload(s.unit_dir(st, "status_diagnosis") / "done.json") or {}).get("trigger", {"train": False, "reason": "diagnosis not run"})
        # C: selective sharing ---------------------------------------------------------------------------------------
        if "A3S" in inc:
            s._job_set(st, "A3S", C.FLOW_TASKS[:1], shared=True)
        # B: persistence-aware status model (only if the diagnosis supports it) ------------------------------------------
        if trig.get("train") and "A3T" in inc:
            s._job_set(st, "A3T", ("status",))
        elif trig.get("train"):
            s.skip_design(st, "A3T", "status mechanism supported but its complete four-fold set was not declared within the C6 cap")
        else:
            s.skip_design(st, "A3T", f"diagnosis does not support a new status mechanism: {trig.get('reason')}")
        # A: RASP-Net + component supported by C5G / C5R --------------------------------------------------------------
        comp = jload(s.out / "decisions" / "c6a_component.json") or s.c6a_component()
        jdump(comp, s.out / "decisions" / "c6a_component.json")
        if comp["mid"] and "A3plus" not in inc:
            s.skip_design(st, "A3+", f"{comp['mid']} supported but its complete four-fold set was not declared within the C6 cap")
        elif comp["mid"]:
            s._job_set(st, comp["mid"], C.FLOW_TASKS)
        else:
            s.skip_design(st, "A3+", comp["reason"])
        # E: additional seed for the principal finalist (A3 flows) if the complete set fits ------------------------
        if s.CS.get("extra_seed") and "seed1" in inc:
            s._job_set(st, "A3", C.FLOW_TASKS, seed=1)
        out["acceptance"] = s.c6_acceptance()
        s.L.set_stage_status(st, s.stage_outcome(st))
        return out

    def _job_set(s, st, mid, tasks, seed=0, shared=False):
        """All folds x tasks of one model start only if the complete set fits; then each job is gated again."""
        jobs = [(t, f) for t in tasks for f in s.CS["folds"]]
        pend = [(t, f) for t, f in jobs if not (s.is_done(mid, t, f, seed) if not shared else s.shared_done(f))]
        if not pend:
            return "done"
        est = sum(s.est_job(mid, t, f) for t, f in pend)
        if not s._set_fits(st, est, f"{mid} s{seed} set"):
            for t, f in pend:
                s.L.unit(st, f"job/{mid}/{t}/{f}/s{seed}", "skipped_budget", note="complete set does not fit")
            return "skipped_budget"
        for t, f in pend:
            t0 = time.time()
            try:
                r = s.run_shared(f) if shared else s.run_job(mid, t, f, seed)
            except BudgetSkip as e:
                s.L.unit(st, f"job/{mid}/{t}/{f}/s{seed}", "skipped_budget", note=str(e)[:300]); return "partial_budget_stop"
            except BudgetStop as e:
                s.L.unit(st, f"job/{mid}/{t}/{f}/s{seed}", "partial_budget_stop", note=str(e)[:300]); return "partial_budget_stop"
            except Exception as e:                                               # noqa: BLE001  (shared job) recorded, set continues
                jdump(dict(error=repr(e)[:2000], traceback=traceback.format_exc()[-6000:], utc=utc()), s.jobdir(mid, "shared", f, seed) / "failed.json")
                s.lg(f"    {mid}/{f}: FAILED {e!r}"[:400])
                r = "failed"
            s.L.unit(st, f"job/{mid}/{t}/{f}/s{seed}", "done" if r in ("done", "skipped") else "failed", time.time() - t0)
        return "done"

    # ---- shared model job (both flow tasks from one training run)
    def shared_done(s, fold):
        return all(s.is_done("A3S", t, fold, 0) for t in C.FLOW_TASKS)

    def run_shared(s, fold):
        s.L.gate(s.L.stage, s.est_job("A3S", "departures", fold), f"A3S/{fold}")
        E = s.folds[fold]["train"][1]; ie = E - BC.INNER_STEPS; val = tuple(s.folds[fold]["validation"])
        v_in, v = s.dd.view(s.fold_state(ie)), s.dd.view(s.fold_state(E))
        banks = s.banks()
        cfg = AC.arch_config("A3", C.C5_CAPACITY)
        mk = lambda: C6.RASPShared(cfg, s.cd.N)
        jd = s.jobdir("A3S", "shared", fold, 0); jd.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        g = s.guard(f"A3S/{fold}")

        def chk():
            try:
                g()
            except BudgetSkip as e:
                raise BudgetStop(str(e)) from e
        _, h_in, best, cos_in = C6.train_shared(mk, v_in, s.dd, banks, (0, ie), ie, C.C5_EPOCHS, 0, jd / "ckpt", "inner",
                                                 holdout=(ie, E), patience=C.C5_PATIENCE, log=s.lg, check=chk)
        model, h_ref, _, cos_ref = C6.train_shared(mk, v, s.dd, banks, (0, E), E, best, 0, jd / "ckpt", "refit", log=s.lg, check=chk)
        pr = C6.shared_predict(model, v, s.dd, banks, val, E)
        torch.save(model.state_dict(), jd / "final_model.pt")
        pd.DataFrame(h_in + h_ref).to_csv(jd / "curves.csv", index=False)
        pd.DataFrame(cos_in + cos_ref).to_csv(jd / "gradient_alignment.csv", index=False)
        info = dict(best_epoch=best, epochs_inner=len(h_in), epochs_refit=len(h_ref), n_params=CO.n_params(model),
                    train_seconds_both_tasks=round(time.time() - t0, 1),
                    grad_cosine_mean=float(np.mean([c["cosine"] for c in cos_in + cos_ref])) if cos_in + cos_ref else None,
                    loss_weights=C.SHARE["loss_weights"], seconds=round((time.time() - t0) / 2, 1),
                    note="one training run serves both flow tasks; seconds = half of the shared wall clock")
        for task in C.FLOW_TASKS:
            p, y, m = pr[task]
            s.finish_job("A3S", task, fold, 0, p, y, m, info)
        return "done"

    def finish_job(s, mid, task, fold, seed, pred, y, m, info):
        """run_job post-processing for jobs trained outside run_job: numerics, key identity, C3 evaluation, OOF store, done.json."""
        key, cfg = s.key(mid, task, fold, seed)
        jd = s.jobdir(mid, task, fold, seed); jd.mkdir(parents=True, exist_ok=True)
        pred = np.asarray(pred, np.float32)
        num = monitor.check_predictions(pred, m, task, rate_model=True)
        ident = s.verify_job_targets(fold, task, y, m)
        ectx = s.eval_ctx(fold, task)
        rows, extras = EV.evaluate(ectx, pred, y, m, dict(model=mid, task=task, fold=fold, seed=seed))
        pd.DataFrame(rows).to_csv(jd / "metrics.csv", index=False)
        np.savez_compressed(jd / "eval_extras.npz", **extras)
        tp = store.save_targets(s.out, fold, task, ectx.origins, y, ectx.masks)
        pp = store.save_oof(s.out, mid, fold, task, seed, ectx.origins, pred, dict(model=mid, task=task, fold=fold, seed=seed, key=key,
                            code_hash=s.code_c, data_hash=s.data, split_hash=s.split, targets=tp.name), s.S["oof_dtype"])
        store.append_manifest(s.out, pp, dict(model=mid, fold=fold, task=task, seed=seed, shape="x".join(map(str, pred.shape)),
                                              dtype=s.S["oof_dtype"], job_key=key))
        jdump(dict(cfg, job=f"{mid}/{task}/{fold}/s{seed}", key=key, model=mid, task=task, fold=fold, seed=seed, utc=utc(),
                   numerics=num, key_identity=ident, prediction_file=pp.relative_to(s.out).as_posix(), n_eval_cells=int(m.sum()), **info),
              jd / "done.json")

    # ================================================================= decisions
    def stage_outcome(s, st):
        us = [u for u in s.L.d["units"] if u["stage"] == st]
        if any(u["outcome"] in ("skipped_budget", "partial_budget_stop") for u in us):
            return "partial_budget_stop"
        if any(u["outcome"] == "failed" for u in us):
            return "completed_with_failures"
        return "complete"

    def load_unit_stats(s, st, uid, name="stats.npz"):
        p = s.unit_dir(st, uid) / name
        if not p.exists():
            return None
        z = np.load(p)
        return {k.replace("__", "/"): z[k] for k in z.files}

    def decide_c5g(s):
        from . import analysis as AN
        return AN.c5g(s)

    def decide_c5r(s, promo):
        from . import analysis as AN
        return AN.c5r(s, promo)

    def c6a_component(s):
        from . import analysis as AN
        return AN.c6a_component(s)

    def c6_acceptance(s):
        from . import analysis as AN
        return AN.c6_acceptance(s)
