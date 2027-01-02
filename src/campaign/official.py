"""UM-C7: official validation and final test behind explicit gates.

Order (never reversed):
  1. freeze_development (development runner, rows < 29184 only): contender portfolio (<= 6) + required comparators, F4-fold
     checkpoints with SHA-256, configurations, selection rule, metrics, populations, campaign decisions -> c7/freeze_manifest.json
     (+ .sha256). Written once; a later run with a different portfolio STOPs.
  2. validation (SealedRunner, rows < 35040; test rows never loaded): every frozen model evaluated ONCE on [29184, 35040) with
     the frozen F4-fold checkpoints (train window [0, 26208), F4 fold state, profile frozen at 26208; validation inputs use the
     observed preceding history). Results are stored with the freeze-manifest hash and reused, never recomputed.
  3. selection (pre-registered): per task, flows: lowest mean over horizons of (MAE/MAE_B05 + RMSE/RMSE_B05)/2; status: highest
     mean macro-F1. Relative ties (< 0.25%) -> lower measured C5 training time. Confirmation vs comparators with the C2 rule on
     validation day blocks (no redesign after inspection).
  4. two frozen decisions per task: the RESEARCH arm (best custom architecture) and the OPERATIONAL arm (best of the custom
     contenders and the simple baselines B02, B05, B09, BLEND); a baseline win is reported as such.
     Optional secondary arm (predeclared in c7/c7_plan.json before validation, budget-gated): unequal-data deployment refit of the
     research-arm model on [0, 35040) for the F4 selected epoch count; never the primary comparison, never chosen from test.
  5. selection manifest (c7/selection_manifest.json + .sha256) and the selection report. STOP: final-test approval gate.
  6. final_test (SealedRunner, rows < 40896) only if APPROVED_FINAL_TEST is True AND FROZEN_MANIFEST_SHA256 equals the selection
     manifest hash AND every checkpoint / bound-state hash matches; all checked BEFORE the full-period data is constructed.
     Every test arm is gated separately. Evaluated once; no tuning afterwards.
Integrity (review 2): every stored evaluation carries an evaluation key (freeze sha, model, task, period, checkpoint and state
hashes) and the hashes of its files; a resumed evaluation that does not verify STOPs (never silently recomputed or reused).
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..architectures import config as AC
from ..architectures import models as M
from ..architectures import train as TR
from ..baselines import config as BC
from ..baselines import evaluate as EV
from ..baselines import nets
from ..baselines import train as BT
from ..baselines.data import DevData, truncate
from ..contract.gpu_loader import DeviceContract
from ..contract.populations import Populations
from ..validation.c2 import calendar_keys
from . import artifacts as AR
from . import config as C
from . import stats as SS
from .ledger import BudgetSkip, jdump, jload, utc
from .runner import CampaignRunner

FROZEN_FOLD = C.TRAIN_WINDOW_FOLD


class SealedData(DevData):
    """DevData for an explicitly unlocked row range [0, end) (end = 35040 validation phase, 40896 final test)."""

    def __init__(self, cd, device, cal_full, end):
        assert cd.T == end, (cd.T, end)
        self.device = torch.device(device)
        self.cd = cd
        self.T, self.N = cd.T, cd.N
        base = DeviceContract.from_data(cd, device)
        nan = torch.tensor(float("nan"), device=self.device)
        base.flow_mean = base.flow_mean * nan; base.flow_std = base.flow_std * nan; base.static = base.static * nan
        base.log_age_mean = base.log_age_std = float("nan")
        self.base = base
        kk = calendar_keys(np.asarray(cal_full, np.float32))["key"]
        Lp = base.t["flows"].shape[0]
        key = np.zeros(Lp, np.int64)
        from ..baselines.data import P0
        n = min(len(kk), Lp - P0)
        key[P0:P0 + n] = kk[:n]
        self.key = torch.as_tensor(key, device=self.device)
        self.time_cols = torch.as_tensor(BC.TIME_COLS, device=self.device)


# ================================================================== helpers
def sha_file(p):
    return AR.sha256(p)


def manifest_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _h(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def hashed_files(e):
    """[(label, path, sha)] of every file an entry depends on (checkpoint + bound graph/threshold state)."""
    out = [("checkpoint", e["checkpoint"], e.get("sha256"))] if e.get("checkpoint") else []
    out += [(f"state:{k}", v["path"], v["sha256"]) for k, v in (e.get("state") or {}).items()]
    return out


def verify_files(entries, what):
    """STOP if any checkpoint / bound state of the entries is missing or changed."""
    bad = []
    for e in entries:
        for lab, path, want in hashed_files(e):
            if not want or not Path(path).exists() or sha_file(path) != want:
                bad.append(f"{e['model']}/{e['task']} {lab}")
    if bad:
        raise SystemExit(f"STOP ({what}): checkpoint or bound-state hash mismatch / missing: " + ", ".join(bad[:12]))
    return sum(len(hashed_files(e)) for e in entries)


def _all_frozen(man):
    return [dict(e) for e in man["entries"]] + [dict(e) for e in man["comparator_checkpoints"]]


# ================================================================== 1. freeze (development runner)
def contenders(r):
    acc = (jload(r.out / "decisions" / "c6_decision.json") or {}).get("acceptance", {})
    out = [dict(model=m, tasks=list(C.TASKS), source="C5") for m in ("A1", "A2", "A3")]
    for mid in sorted(acc, key=lambda x: (not x.startswith("A3G") and not x.startswith("A3R"), x)):
        if acc[mid].get("accepted"):
            out.append(dict(model=mid, tasks=acc[mid]["tasks"], source="campaign"))
    return out[:C.CONTENDER_CAP]


def bound_state(r, mid, task, E):
    """Graph / threshold state a campaign checkpoint was trained with (fit cutoff E), with hashes."""
    if mid in AC.PRINCIPAL or mid in ("B09",):
        return {}
    cfg = r.campaign_cfg(mid)
    st = {}
    if cfg.get("graph", "none") not in ("none", "self", "network"):
        p = r.state_path("graphs", E, task)
        st["graphs"] = dict(path=str(p), sha256=sha_file(p) if p.exists() else None, fit_end=E)
    if cfg.get("reps"):
        p = r.state_path("thresholds", E)
        st["thresholds"] = dict(path=str(p), sha256=sha_file(p) if p.exists() else None, fit_end=E)
    return st


def freeze_development(r):
    """Writes the frozen portfolio once. Returns (manifest, sha)."""
    p = r.out / "c7" / "freeze_manifest.json"
    cons = contenders(r)
    E4 = r.fold_end(FROZEN_FOLD)
    entries = []
    for c in cons:
        root = r.roots["C5"] if c["source"] == "C5" else r.out
        for task in c["tasks"]:
            jt = "shared" if c["model"] == "A3S" else task
            ck = Path(root) / "jobs" / c["model"] / jt / f"{FROZEN_FOLD}_s0" / "final_model.pt"
            dj = Path(root) / "jobs" / c["model"] / task / f"{FROZEN_FOLD}_s0" / "done.json"
            d = jload(dj) or {}
            entries.append(dict(model=c["model"], task=task, checkpoint=str(ck), sha256=sha_file(ck) if ck.exists() else None,
                                job_key=d.get("key"), best_epoch=d.get("best_epoch"), train_seconds=d.get("seconds"), fit_end=E4,
                                state=bound_state(r, c["model"], task, E4),
                                config={k: v for k, v in d.items() if k in ("arch", "capacity", "width", "local", "hidden", "d", "graph", "anchor",
                                                                            "status_anchor", "reps", "train")}))
    b09 = [dict(model="B09", task=t, checkpoint=str(Path(r.roots["C3"]) / "jobs" / "B09" / t / f"{FROZEN_FOLD}_s0" / "final_model.pt"))
           for t in C.TASKS] if r.roots.get("C3") else []
    for b in b09:
        b["sha256"] = sha_file(b["checkpoint"]) if Path(b["checkpoint"]).exists() else None
    man = dict(version=C.VERSION, campaign_code_hash=r.code_c, c5_code_hash=C.FROZEN["C5"], c3_code_hash=C.FROZEN["C3"], data_hash=r.data,
               split_hash=r.split, train_window=[0, E4], fold_state=FROZEN_FOLD, contenders=cons, entries=entries,
               comparators=dict(C.COMPARATORS), comparator_checkpoints=b09, contender_cap=C.CONTENDER_CAP,
               operational_candidates={t: list(OPERATIONAL[t]) for t in C.TASKS},
               selection_rule="flows: min mean_h (MAE/MAE_B05 + RMSE/RMSE_B05)/2; status: max mean_h macro-F1; tie < 0.25% -> lower C5 training time "
                              "(baselines: tie -> simpler model). research arm: custom contenders only; operational arm: contenders + B02/B05/B09/BLEND",
               confirmation_rule="C2: paired day-block bootstrap (7 flows / 3 status days, B=1000), 1% minimum, MAE and RMSE agreement, Bonferroni over horizons",
               metrics=["mae", "rmse", "wape", "station_macro_nmae", "poisson_deviance", "macro_f1", "per-class precision/recall", "balanced_accuracy",
                        "log_loss", "brier", "ece", "ap_empty", "ap_full", "transition/no_transition", "reported-disruption populations"],
               refit=dict(arm=C.REFIT_ARM, window=[0, C.OFFICIAL["validation"][1]], epochs="F4 selected epoch", models="principal C5 architectures only",
                          label="secondary unequal-data deployment experiment (predeclared; never the primary comparison)"),
               decisions={k: jload(r.out / "decisions" / f"{k}.json") for k in ("c5g_decision", "c5r_decision", "c6_decision", "c6a_component")})
    missing = [f"{e['model']}/{e['task']} {lab}" for e in entries + b09 for lab, _, sha in hashed_files(e) if not sha]
    missing += [f"{e['model']}/{e['task']} checkpoint" for e in entries + b09 if not e.get("sha256")]
    if missing:
        raise SystemExit("STOP: frozen checkpoints / bound state missing for C7: " + ", ".join(sorted(set(missing))))
    old = jload(p)
    if old is not None:
        sig = lambda es: [(e["model"], e["task"], e["sha256"], json.dumps(e.get("state") or {}, sort_keys=True)) for e in es]
        if sig(old["entries"]) != sig(entries):
            raise SystemExit("STOP: the development portfolio differs from the frozen C7 manifest (official validation may already "
                             "have been used); report this inconsistency instead of re-freezing")
        return old, manifest_sha(p)
    if (r.out / "c7" / "validation").exists():
        raise SystemExit("STOP: c7/validation exists without a freeze manifest; report the inconsistency")
    man["frozen_utc"] = utc()
    jdump(man, p)
    sha = manifest_sha(p)
    (r.out / "c7" / "freeze_manifest.sha256").write_text(sha, encoding="utf-8")
    r.lg(f"C7 freeze: {len(cons)} contenders, {len(entries)} checkpoints; manifest {sha[:16]}")
    return man, sha


OPERATIONAL = {t: (("B02", "B05", "B09", "BLEND") if t != "status" else ("B02", "B05", "B09")) for t in C.TASKS}


# ================================================================== 2-6. sealed runner
class SealedRunner(CampaignRunner):
    """Campaign runner over [0, end): a cheap development-sized initialisation, then the data, populations and device arrays
    are replaced by the explicitly unlocked range; folds = VAL / TEST outer periods with the frozen F4 training window. The
    development folds (fit cutoffs) are kept immutable in dev_folds; bound graph/threshold state is loaded, never refitted."""

    def __init__(s, out, cache, root, device, phase, log=print, settings=None, cd_full=None, pops_factory=None, t0=None, **kw):
        from ..contract.loader import ContractData
        assert phase in ("validation", "test")
        S = dict(settings or {})
        per = kw.pop("periods", None) or C.OFFICIAL
        end = kw.pop("end", None) or per[phase][1]
        assert end in (per["validation"][1], per["test"][1]) and (phase == "test" or end <= per["validation"][1])
        # ---- every gate BEFORE any official-period data is constructed (review 2)
        if phase == "test":
            gate_test(out, S)
        else:
            fm = Path(out) / "c7" / "freeze_manifest.json"
            if not fm.exists():
                raise SystemExit("STOP: official validation requires the frozen development manifest (c7/freeze_manifest.json)")
            if (Path(out) / "c7" / "test").exists():
                raise SystemExit("STOP: c7/test exists during the validation phase; report the inconsistency")
            verify_files(_all_frozen(json.loads(fm.read_text(encoding="utf-8"))), "before official validation")
        full = cd_full if cd_full is not None else ContractData(cache)
        small = truncate(full, min(4096, per["validation"][0]))                 # init on development rows only (no official rows)
        if pops_factory is not None:
            kw["pops"] = pops_factory(small)
        folds0 = kw.pop("folds", None)
        super().__init__(out, cache, root, device, log=log, settings=S, t0=t0, cd=small, folds=folds0, **kw)
        s.phase, s.end, s.periods = phase, end, per
        s.cal_full = np.asarray(full.calendar, np.float32)
        s.cd = truncate(full, end)
        s.pops = pops_factory(s.cd) if pops_factory else Populations(cache, s.cd)
        s.dd = SealedData(s.cd, device, s.cal_full, end)
        E4 = s.fold_end(FROZEN_FOLD)
        s.folds = {"VAL": dict(train=(0, E4), validation=tuple(per["validation"])), "TEST": dict(train=(0, E4), validation=tuple(per["test"]))}
        if phase == "validation":
            s.folds.pop("TEST")
        s.sealed = True
        s._fs, s._ectx, s._banks, s._sg, s._tbank, s._th, s._caches = {}, {}, None, {}, None, {}, {}
        s.free()
        s.lg(f"sealed runner: phase {phase}; rows [0, {end}) on device; evaluation periods {list(s.folds)}; fit end {E4}")

    # ---------------------------------------------------------- model evaluation on an official period
    def eval_model(s, mid, task, period_name, ck, refit=False):
        E = s.folds[period_name]["train"][1] if not refit else s.periods["validation"][1]
        val = tuple(s.folds[period_name]["validation"])
        v = s.dd.view(s.fold_state(E))
        if mid in ("B02", "B05"):
            p, y, m, info = s._naive(mid, task, E, val)
        elif mid == "B09":
            cfg = BC.model_config("B09")
            model = nets.build(cfg, task, graph=s.nbr).to(s.dd.device)
            model.load_state_dict(torch.load(ck, map_location=s.dd.device, weights_only=True))
            p, y, m = BT.predict(model, v, task, cfg, val, 32)
        else:
            cfg = AC.arch_config(mid, C.C5_CAPACITY) if mid in AC.PRINCIPAL else s.campaign_cfg(mid)
            if mid == "A3S":
                from . import c6 as C6
                model = C6.RASPShared(AC.arch_config("A3", C.C5_CAPACITY), s.cd.N).to(s.dd.device)
                model.load_state_dict(torch.load(ck, map_location=s.dd.device, weights_only=True))
                p, y, m = C6.shared_predict(model, v, s.dd, s.banks(), val, E)[task]
            else:
                s._cur = (mid, task, FROZEN_FOLD, 0)                                   # bound state of the F4 fit (dev_folds)
                try:
                    model = (s.maker(cfg, task) if mid not in AC.PRINCIPAL else (lambda: M.build(cfg, task, s.cd.N)))().to(s.dd.device)
                    model.load_state_dict(torch.load(ck, map_location=s.dd.device, weights_only=True))
                    p, y, m = TR.predict(model, s.inp(task), v, task, val, E, 32)
                finally:
                    s._cur = None
        return np.asarray(p, np.float32), np.asarray(y), np.asarray(m, bool)

    def eval_key(s, e, period_name, fsha):
        return _h(dict(freeze=fsha, model=e["model"], task=e["task"], period=list(s.folds[period_name]["validation"]),
                       refit=bool(e.get("refit")), files=[(l, sh) for l, _, sh in hashed_files(e)], parts=e.get("parts")))

    def load_done(s, d, key):
        """Verified stored evaluation or None (absent / incomplete). STOP if a completed one does not verify."""
        rec = jload(Path(d) / "done.json")
        if rec is None:
            return None
        bad = [] if rec.get("eval_key") == key else ["evaluation key"]
        for f, sh in (rec.get("files") or {}).items():
            if not (Path(d) / f).exists() or sha_file(Path(d) / f) != sh:
                bad.append(f)
        if not rec.get("files"):
            bad.append("file hashes")
        if bad:
            raise SystemExit(f"STOP: stored evaluation {d} does not verify ({', '.join(bad)}); report it, never recompute silently")
        return Path(d)

    def evaluate_set(s, period_name, entries, outdir, tag, fsha):
        """Evaluates (model, task, checkpoint) entries (+ BLEND for flows) once; saves metrics, extras and predictions with
        an evaluation key and file hashes; verified on resume (including BLEND)."""
        res = {}
        outdir = Path(outdir)
        for e in entries:
            mid, task = e["model"], e["task"]
            d = outdir / mid / task
            key = s.eval_key(e, period_name, fsha)
            if s.load_done(d, key) is not None:
                res[(mid, task)] = d; continue
            verify_files([e], f"{tag} {mid}/{task}")
            t0 = time.time()
            p, y, m = s.eval_model(mid, task, period_name, e.get("checkpoint"), refit=e.get("refit", False))
            res[(mid, task)] = s._save_eval(d, mid, task, period_name, p, y, m, dict(e, seconds=round(time.time() - t0, 1), tag=tag), key)
        for task in C.FLOW_TASKS:                                                     # BLEND = 0.5 B05 + 0.5 B09 (fixed)
            if not ((("B05", task) in res) and (("B09", task) in res)):
                continue
            d = outdir / "BLEND" / task
            parts = [jload(res[(b, task)] / "done.json")["eval_key"] for b in ("B05", "B09")]
            e = dict(model="BLEND", task=task, parts=parts)
            key = s.eval_key(e, period_name, fsha)
            if s.load_done(d, key) is not None:
                res[("BLEND", task)] = d; continue
            a = np.load(res[("B05", task)] / "pred.npz")["values"].astype(np.float32)
            b = np.load(res[("B09", task)] / "pred.npz")["values"].astype(np.float32)
            _, y, m = s.eval_model("B02", task, period_name, None)
            res[("BLEND", task)] = s._save_eval(d, "BLEND", task, period_name, 0.5 * (a + b), y, m,
                                                dict(definition="0.5 B05 + 0.5 B09", tag=tag, parts=parts), key)
        return res

    def _save_eval(s, d, mid, task, period_name, p, y, m, info, key):
        from ..baselines import monitor
        d.mkdir(parents=True, exist_ok=True)
        (d / "done.json").unlink(missing_ok=True)
        num = monitor.check_predictions(p, m, task, rate_model=mid not in ("B02", "B05"))
        ectx = s.eval_ctx(period_name, task)
        rows, extras = EV.evaluate(ectx, p, y, m, dict(model=mid, task=task, fold=period_name, seed=0))
        pd.DataFrame(rows).to_csv(d / "metrics.csv", index=False)
        np.savez_compressed(d / "eval_extras.npz", **extras)
        np.savez_compressed(d / "pred.npz", values=p.astype(np.float32))
        rec = {k: v for k, v in info.items() if k != "config"}
        rec.update(model=mid, task=task, period=period_name, period_rows=list(s.folds[period_name]["validation"]), utc=utc(), numerics=num,
                   n_cells=int(m.sum()), eval_key=key, files={f: sha_file(d / f) for f in ("metrics.csv", "eval_extras.npz", "pred.npz")})
        jdump(rec, d / "done.json")
        return d


# ================================================================== gates
def gate_test(out, S):
    """Both approval gates + manifest chain + every frozen file hash; called before any test-period data exists."""
    if not S.get("approved_final_test"):
        raise SystemExit("STOP: final test requires APPROVED_FINAL_TEST = True (Amine's explicit approval of the frozen selection)")
    p = Path(out) / "c7" / "selection_manifest.json"
    if not p.exists():
        raise SystemExit("STOP: no frozen selection manifest (c7/selection_manifest.json); run MODE='campaign' to the test gate first")
    sha = manifest_sha(p)
    want = (S.get("frozen_manifest_sha256") or "").strip().lower()
    if not want or want != sha:
        raise SystemExit(f"STOP: FROZEN_MANIFEST_SHA256 ({want[:16] or 'unset'}) does not equal the selection manifest hash ({sha[:16]})")
    man = json.loads(p.read_text(encoding="utf-8"))
    fm = Path(out) / "c7" / "freeze_manifest.json"
    if not fm.exists() or manifest_sha(fm) != man["freeze_manifest_sha256"]:
        raise SystemExit("STOP: the freeze manifest changed after selection")
    if not (Path(out) / "c7" / "c7_plan.json").exists() or manifest_sha(Path(out) / "c7" / "c7_plan.json") != man["c7_plan_sha256"]:
        raise SystemExit("STOP: the predeclared C7 plan changed after selection")
    verify_files(man["final_entries"] + man["descriptive_entries"], "before the final test")
    return man


# ================================================================== validation, selection, refit, selection manifest
def _summary(d, task):
    df = pd.read_csv(Path(d) / "metrics.csv")
    f = df[df.population == "full"]
    keys = ("mae", "rmse") if task != "status" else ("macro_f1",)
    return {(k, int(h)): float(f[(f.metric == k) & (f.horizon == h)].value.iloc[0]) for k in keys for h in C.H}


def _days(d, h, pop="full"):
    return np.load(Path(d) / "eval_extras.npz")[f"boot_{pop}_h{h}"]


SIMPLICITY = {"B02": 0, "B05": 1, "BLEND": 2, "B09": 3}


def select(res, man, task, pool=None):
    """Pre-registered score over `pool` (default: the custom contenders = research arm)."""
    cons = pool if pool is not None else [c["model"] for c in man["contenders"] if task in c["tasks"]]
    cons = [c for c in cons if (c, task) in res]
    secs = {e["model"]: e.get("train_seconds") or 0 for e in man["entries"] if e["task"] == task}
    sc = {}
    if task == "status":
        for c in cons:
            s_ = _summary(res[(c, task)], task)
            sc[c] = -np.mean([s_[("macro_f1", h)] for h in C.H])
    else:
        ref = _summary(res[("B05", task)], task)
        for c in cons:
            s_ = _summary(res[(c, task)], task)
            sc[c] = np.mean([(s_[("mae", h)] / ref[("mae", h)] + s_[("rmse", h)] / ref[("rmse", h)]) / 2 for h in C.H])
    if not sc:
        return None, {}
    best = min(sc, key=sc.get)
    ties = [c for c in sc if abs(sc[c] - sc[best]) / max(abs(sc[best]), 1e-12) < C.SELECTION_TIE]
    chosen = min(ties, key=lambda c: (c not in SIMPLICITY, SIMPLICITY.get(c, 0), secs.get(c, 0)))
    return chosen, sc


def confirm(res, chosen, task, comparators, arm="research"):
    rows = []
    comps = [b for b in comparators if b != chosen and (b, task) in res]
    for b in comps:
        for h in C.H:
            rows.append(dict(arm=arm, task=task, A=chosen, B=b, horizon=h, **SS.compare({"P": _days(res[(chosen, task)], h)}, {"P": _days(res[(b, task)], h)},
                                                                                         task, m_family=len(C.H) * max(1, len(comps)))))
    return rows


def eval_estimate(r, entries, period):
    """Seconds for evaluating `entries` on `period`: profiled prediction rate (slowest architecture for unknown models) + C3
    evaluation time per entry (+1 for each BLEND)."""
    P = r.prof or {}
    n = period[1] - period[0]
    ps, ev = P.get("predict_s_per_origin", {}), P.get("ev_s", {})
    tot = 0.0
    for e in entries + [dict(model="BLEND", task=t) for t in C.FLOW_TASKS]:
        tk = "status" if e["task"] == "status" else "flow"
        rate = ps.get(f"{e['model']}/{tk}") or max([v for k, v in ps.items() if k.endswith(tk)] or [0.05])
        tot += n * rate + ev.get(tk, 120.0)
    return tot


def _val_entries(man):
    out = [dict(e) for e in man["entries"]]
    for t in C.TASKS:
        out += [dict(model="B02", task=t), dict(model="B05", task=t)]
    return out + [dict(e) for e in man["comparator_checkpoints"]]


def _refit_s(r, man):
    E = C.OFFICIAL["validation"][1] if not hasattr(r, "periods") else r.periods["validation"][1]
    worst = 0.0
    for t in C.TASKS:
        for mid in AC.PRINCIPAL:
            e = next((x for x in man["entries"] if x["model"] == mid and x["task"] == t), None)
            if e:
                step = (r.prof.get("job_step_s") or {}).get(f"{mid}/{'status' if t == 'status' else 'flow'}", 0.3)
                worst = max(worst, int(e.get("best_epoch") or C.C5_EPOCHS) * (E / 16) * step + 600)
    return worst


def c7_plan(vr, man):
    """Predeclared C7 schedule, written once before validation: mandatory = validation + primary test (+ report reserve);
    optional arms (descriptive test, secondary refit) are declared only if their complete upper bound fits too."""
    p = vr.out / "c7" / "c7_plan.json"
    old = jload(p)
    if old is not None:
        return old, manifest_sha(p)
    val, test_t = vr.periods["validation"], vr.periods["test"]
    allv = _val_entries(man)
    prim_upper = eval_estimate(vr, [dict(model="X", task=t) for t in C.TASKS for _ in range(2)]
                               + [x for x in allv if x["model"] in ("B02", "B05", "B09")], test_t)
    mand = eval_estimate(vr, allv, val) + prim_upper
    desc = eval_estimate(vr, [dict(e) for e in man["entries"]], test_t)
    refit = len(C.TASKS) * (_refit_s(vr, man) + eval_estimate(vr, [dict(model="A3", task="status")], test_t)) if vr.CS.get("refit") else 0.0
    rem = vr.L.remaining_h("C7") * 3600 / vr.CS["margin"]
    decl = ((vr.declared or {}).get("stages") or {}).get("C7", {}).get("included")      # preflight declaration bounds the arms
    ok = lambda g: decl is None or g in decl
    inc = []
    if mand <= rem:
        inc.append("validation_test_primary")
        if desc and ok("test_descriptive") and mand + desc <= rem:
            inc.append("test_descriptive")
        if refit and ok("refit_secondary") and mand + desc * ("test_descriptive" in inc) + refit <= rem:
            inc.append("refit_secondary")
    plan = dict(version=C.VERSION, freeze_manifest_sha256=manifest_sha(vr.out / "c7" / "freeze_manifest.json"), utc=utc(),
                seconds=dict(mandatory=round(mand, 1), test_descriptive=round(desc, 1), refit_secondary=round(refit, 1)),
                remaining_seconds_after_margin=round(rem, 1), included=inc, mandatory_ok="validation_test_primary" in inc,
                rule="declared before any official-period access; optional arms never added later; each test arm gated again")
    if plan["mandatory_ok"]:
        jdump(plan, p)
        (vr.out / "c7" / "c7_plan.sha256").write_text(manifest_sha(p), encoding="utf-8")
        return plan, manifest_sha(p)
    return plan, None


def c7_items(r):
    """Groups for the preflight schedule (estimate only)."""
    man = jload(r.out / "c7" / "freeze_manifest.json")
    if man is None:
        ent = [dict(model=m, task=t) for m in ("A1", "A2", "A3") for t in C.TASKS]
    else:
        ent = [dict(e) for e in man["entries"]]
    val, test_t = C.OFFICIAL["validation"], C.OFFICIAL["test"]
    base = [dict(model=b, task=t) for t in C.TASKS for b in ("B02", "B05", "B09")]
    G = {"validation_test_primary": [("c7/validation", eval_estimate(r, ent + base, val), None),
                                     ("c7/test_primary", eval_estimate(r, [dict(model="X", task=t) for t in C.TASKS for _ in range(2)] + base, test_t), None)],
         "test_descriptive": [("c7/test_descriptive", eval_estimate(r, ent, test_t), None)],
         "refit_secondary": [("c7/refit", len(C.TASKS) * (_refit_s(r, man) if man else 3 * 3600.0), None)] if r.CS.get("refit") else []}
    return G


def run_validation(vr, log=print):
    """Validation phase in a SealedRunner(phase='validation'). Returns the selection manifest sha (stops at the test gate)."""
    fm = vr.out / "c7" / "freeze_manifest.json"
    man = json.loads(fm.read_text(encoding="utf-8"))
    fsha = manifest_sha(fm)
    vdir = vr.out / "c7" / "validation"
    sp = vr.out / "c7" / "selection_manifest.json"
    rec = jload(vdir / "VALIDATION_DONE.json")
    if rec and rec.get("freeze_sha256") != fsha:
        raise SystemExit("STOP: official validation was already evaluated under a different frozen manifest")
    verify_files(_all_frozen(man), "before official validation")
    vr.L.begin("C7")
    if sp.exists():                                                                    # authoritative: no refit, no new report
        old = json.loads(sp.read_text(encoding="utf-8"))
        if old.get("freeze_manifest_sha256") != fsha:
            raise SystemExit("STOP: the existing selection manifest belongs to a different freeze manifest")
        sha = manifest_sha(sp)
        stored = (vr.out / "c7" / "selection_manifest.sha256")
        if stored.exists() and stored.read_text(encoding="utf-8").strip() != sha:
            raise SystemExit("STOP: the selection manifest was modified after it was written")
        verify_files(old["final_entries"] + old["descriptive_entries"], "resumed selection")
        log(f"C7: selection manifest already frozen ({sha}); nothing re-run. STOP at the final-test approval gate.")
        return sha
    plan, psha = c7_plan(vr, man)
    if psha is None:
        msg = (f"mandatory C7 schedule ({plan['seconds']['mandatory']:.0f} s x margin) does not fit the remaining C7 budget; "
               "official validation not started")
        vr.L.unit("C7", "official_validation", "skipped_budget", note=msg)
        vr.L.set_stage_status("C7", "partial_budget_stop", msg)
        log(f"C7: {msg}; no selection manifest")
        return None
    entries = _val_entries(man)
    try:
        vr.L.gate("C7", plan["seconds"]["mandatory"], "official validation evaluation (+ reserved primary final-test evaluation)")
    except BudgetSkip as e:
        vr.L.unit("C7", "official_validation", "skipped_budget", note=str(e)[:300])
        vr.L.set_stage_status("C7", "partial_budget_stop", str(e)[:300])
        log(f"C7: official validation not started ({e}); no selection manifest")
        return None
    res = vr.evaluate_set("VAL", entries, vdir, "official_validation", fsha)
    jdump(dict(freeze_sha256=fsha, utc=utc(), n=len(res), evaluations={f"{m}/{t}": jload(d / "done.json")["eval_key"] for (m, t), d in res.items()}),
          vdir / "VALIDATION_DONE.json")
    sel, op, rows, scores, ops = {}, {}, [], {}, {}
    for task in C.TASKS:
        chosen, sc = select(res, man, task)
        sel[task] = chosen; scores[task] = sc
        cust = [c["model"] for c in man["contenders"] if task in c["tasks"]]
        o, osc = select(res, man, task, pool=cust + list(OPERATIONAL[task]))
        op[task] = o; ops[task] = osc
        if chosen:
            rows += confirm(res, chosen, task, man["comparators"][task], "research")
            if o and o != chosen:
                rows += confirm(res, o, task, [chosen], "operational_vs_research")
    pd.DataFrame(rows).to_csv(vdir / "confirmation.csv", index=False)
    final, ent = [], {(x["model"], x["task"]): x for x in man["entries"] + man["comparator_checkpoints"]}
    for task in C.TASKS:
        if sel[task]:
            final.append(dict(ent[(sel[task], task)], role="research_arm_F4_checkpoint"))
        if op[task] and op[task] != sel[task] and op[task] not in ("B02", "B05", "BLEND", "B09"):
            final.append(dict(ent[(op[task], task)], role="operational_arm_F4_checkpoint"))
        for e in man["comparator_checkpoints"]:
            if e["task"] == task:
                final.append(dict(e, role="comparator"))
    refit = refit_selected(vr, man, sel, plan) if "refit_secondary" in plan["included"] else []
    final += refit
    in_final = {(e["model"], e["task"]) for e in final if not e.get("refit")}
    desc = [dict(e, role="descriptive") for e in man["entries"] if (e["model"], e["task"]) not in in_final] if "test_descriptive" in plan["included"] else []
    baseline_wins = {t: op[t] for t in C.TASKS if op[t] in OPERATIONAL[t]}
    smf = dict(version=C.VERSION, freeze_manifest_sha256=fsha, c7_plan_sha256=psha, c7_plan_included=plan["included"],
               selected=sel, research_arm=sel, operational_arm=op, baseline_wins=baseline_wins,
               scores={t: {k: float(v) for k, v in s.items()} for t, s in scores.items()},
               operational_scores={t: {k: float(v) for k, v in s.items()} for t, s in ops.items()},
               final_entries=final, descriptive_entries=desc, comparators=man["comparators"],
               primary_arm="frozen F4-fold checkpoints for every model (equal training window [0, 26208)): research arm, operational arm, "
                           "B02, B05, B09, BLEND",
               secondary_arm=("unequal-data deployment experiment: refit on [0, 35040), F4 selected epochs (predeclared)" if refit
                              else "refit not declared or not applicable"),
               test_protocol=dict(period=list(vr.periods["test"]), metrics=man["metrics"], comparisons=man["confirmation_rule"],
                                  rule="evaluated once; no tuning after test access; each arm gated separately"), utc=utc())
    if sp.exists():
        raise SystemExit("STOP: a selection manifest appeared during validation; report the inconsistency")
    jdump(smf, sp)
    sha = manifest_sha(sp)
    (vr.out / "c7" / "selection_manifest.sha256").write_text(sha, encoding="utf-8")
    write_selection_report(vr, man, smf, res, rows, sha)
    vr.L.unit("C7", "official_validation", "done")
    vr.L.set_stage_status("C7", "validation_complete_awaiting_test_approval", f"selection manifest {sha}")
    log(f"C7: research arm {sel}; operational arm {op}; selection manifest SHA-256 {sha}. STOP at the final-test approval gate.")
    return sha


def refit_selected(vr, man, sel, plan):
    """Secondary unequal-data deployment experiment (principal C5 architectures only, predeclared, budget-gated with the primary
    test kept reserved); never the primary comparison. Checkpoints reused only if their recorded key verifies."""
    out = []
    E = vr.periods["validation"][1]
    prim_reserve = plan["seconds"]["mandatory"] - eval_estimate(vr, _val_entries(man), vr.periods["validation"])
    for task, mid in sel.items():
        if mid not in AC.PRINCIPAL:
            continue
        e = next(x for x in man["entries"] if x["model"] == mid and x["task"] == task)
        n_ep = int(e.get("best_epoch") or C.C5_EPOCHS)
        d = vr.out / "c7" / "refit" / mid / task
        ck = d / "final_model.pt"
        key = _h(dict(model=mid, task=task, epochs=n_ep, window=[0, E], freeze=plan["freeze_manifest_sha256"], code=vr.code_c))
        rec = jload(d / "done.json")
        if not (rec and rec.get("key") == key and ck.exists() and sha_file(ck) == rec.get("sha256")):
            step = vr.prof.get("job_step_s", {}).get(f"{mid}/{'status' if task == 'status' else 'flow'}", 0.3)
            try:
                vr.L.gate("C7", n_ep * (E / 16) * step + 600 + prim_reserve + eval_estimate(vr, [dict(model=mid, task=task)], vr.periods["test"]),
                          f"refit {mid}/{task} (+ reserved primary and secondary final-test evaluation)")
            except BudgetSkip as ex:
                vr.L.unit("C7", f"refit/{mid}/{task}", "skipped_budget", note=str(ex)[:300]); continue
            cfg = AC.arch_config(mid, C.C5_CAPACITY)
            v = vr.dd.view(vr.fold_state(E))
            try:
                model, hist, _ = TR.train_phase(lambda: M.build(cfg, task, vr.cd.N), vr.inp(task), v, task, cfg, (0, E), n_ep, 0,
                                                16 if vr.dd.device.type == "cuda" else 4, d / "ckpt", "deploy", log=vr.lg,
                                                check=vr.guard(f"refit/{mid}/{task}"))
            except BudgetSkip as ex:
                vr.L.unit("C7", f"refit/{mid}/{task}", "partial_budget_stop", note=str(ex)[:300]); continue
            torch.save(model.state_dict(), ck)
            pd.DataFrame(hist).to_csv(d / "curves.csv", index=False)
            jdump(dict(key=key, sha256=sha_file(ck), epochs=n_ep, utc=utc()), d / "done.json")
            vr.L.unit("C7", f"refit/{mid}/{task}", "done")
        out.append(dict(model=mid, task=task, checkpoint=str(ck), sha256=sha_file(ck), role="secondary_refit", refit=True, epochs=n_ep))
        for b in ("B02", "B05"):
            out.append(dict(model=b, task=task, role="secondary_refit_comparator", refit=True))
    return out


def write_selection_report(vr, man, smf, res, rows, sha):
    lines = ["# UM-C7 official validation and frozen selection (before any test access)\n",
             f"Freeze manifest `{smf['freeze_manifest_sha256'][:16]}`; predeclared C7 plan `{smf['c7_plan_sha256'][:16]}` "
             f"(arms: {', '.join(smf['c7_plan_included'])}); selection manifest SHA-256 **`{sha}`**.\n",
             "Validation: frozen F4-fold checkpoints (training window [0, 26208)), evaluated once on [29184, 35040). "
             "The selection used the validation period; the validation numbers are therefore optimistic for the selected models.\n",
             "## Frozen decisions\n"]
    for t in C.TASKS:
        lines.append(f"- {t}: research arm (custom) **{smf['research_arm'][t]}**; operational arm (custom + simple baselines) "
                     f"**{smf['operational_arm'][t]}**" + (" — a simple baseline wins on validation" if t in smf["baseline_wins"] else ""))
        lines.append("  - scores: " + ", ".join(f"{k} {v:.4f}" for k, v in sorted(smf["operational_scores"][t].items(), key=lambda x: x[1])))
    lines += ["\n## Validation metrics (full population)\n"]
    for (mid, task), d in sorted(res.items()):
        s_ = _summary(d, task)
        lines.append(f"- {mid}/{task}: " + ", ".join(f"{k}@{h}={v:.4f}" for (k, h), v in sorted(s_.items())))
    if rows:
        df = pd.DataFrame(rows)
        lines += ["\n## Confirmation (C2 rule on validation day blocks; descriptive for a single period)\n"]
        for r in df.to_dict("records"):
            lines.append(f"- [{r['arm']}] {r['task']} h={r['horizon']}: {r['A']} vs {r['B']}: {r.get('class')} (MAE/macro-F1 rel "
                         f"{r.get('mae_rel', r.get('macro_f1_rel', float('nan'))):+.4f})")
    lines += ["\n## Final test plan (frozen)\n", f"Primary: {smf['primary_arm']}. Secondary: {smf['secondary_arm']}. "
              f"Descriptive: {len(smf['descriptive_entries'])} other contender checkpoints.",
              "Metrics: " + ", ".join(man["metrics"]) + ".",
              "\nTo open the test, Amine sets `APPROVED_FINAL_TEST = True` and `FROZEN_MANIFEST_SHA256` to the hash above, with `MODE = \"final_test\"`.\n"]
    (vr.out / "c7" / "SELECTION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run_test(tr, log=print):
    """Final test (SealedRunner phase='test'; gates passed in its constructor and re-checked here). Each arm gated separately."""
    man = gate_test(tr.out, tr.CS)
    ssha = manifest_sha(tr.out / "c7" / "selection_manifest.json")
    tdir = tr.out / "c7" / "test"
    rec = jload(tdir / "TEST_DONE.json")
    if rec and rec.get("selection_sha256") != ssha:
        raise SystemExit("STOP: the final test was already evaluated under a different selection manifest")
    tr.L.begin("C7")
    prim = [dict(e) for e in man["final_entries"] if e["role"] in ("research_arm_F4_checkpoint", "operational_arm_F4_checkpoint", "comparator")]
    for t in C.TASKS:
        prim += [dict(model="B02", task=t), dict(model="B05", task=t)]
    tr.L.gate("C7", eval_estimate(tr, prim, tr.periods["test"]), "final test (primary)")   # STOP if it cannot fit: never partial
    res = tr.evaluate_set("TEST", prim, tdir / "primary", "final_test_primary", ssha)
    out = dict(primary=len(res))
    for arm, ents, sub in (("secondary", [dict(e) for e in man["final_entries"] if e["role"].startswith("secondary")], "secondary_refit"),
                           ("descriptive", [dict(e) for e in man["descriptive_entries"]], "descriptive")):
        if not ents:
            out[arm] = 0; continue
        try:
            tr.L.gate("C7", eval_estimate(tr, ents, tr.periods["test"]), f"final test ({arm})")
        except BudgetSkip as e:
            tr.L.unit("C7", f"test/{arm}", "skipped_budget", note=str(e)[:300]); out[arm] = "skipped_budget"; continue
        out[arm] = len(tr.evaluate_set("TEST", ents, tdir / sub, f"final_test_{arm}", ssha))
    rows = []
    for task in C.TASKS:
        mid, op = man["research_arm"][task], man["operational_arm"][task]
        if mid:
            rows += confirm(res, mid, task, man["comparators"][task], "research")
            if op and op != mid:
                rows += confirm(res, op, task, [mid], "operational_vs_research")
    pd.DataFrame(rows).to_csv(tdir / "comparisons.csv", index=False)
    jdump(dict(selection_sha256=ssha, utc=utc(), **out), tdir / "TEST_DONE.json")
    tr.L.set_stage_status("C7", "final_test_complete")
    log(f"C7 final test: {out}")
    return out
