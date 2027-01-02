"""UM-C2 resumable runner (called from the master notebook through run_c1.run_all, or directly).
Order: B leakage audit first (critical failures block training), then A coverage, E strata, D uncertainty, P profiling."""

import json
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..contract import spec
from ..contract.loader import ContractData
from ..contract.populations import Populations, activity_quintile
from . import c2 as X
from . import folds as F
from .preprocess import fit_fold_state

PKG_FOLD_OD = Path(__file__).resolve().parents[2] / "experiments/UM-C2/fold_od.npz"
EXPERIMENTS = [("UM-C2-B", X.run_leakage, "Leakage and preprocessing adversarial audit"),
               ("UM-C2-A", X.run_coverage, "Temporal validation design: folds, purging, coverage, shift"),
               ("UM-C2-E", X.run_strata, "Evaluation strata and robustness protocol coverage"),
               ("UM-C2-D", X.run_uncertainty, "Metric and uncertainty framework diagnostics"),
               ("UM-C2-P", lambda ctx: __import__("src.validation.profile_c2", fromlist=["x"]).run_in_ctx(ctx),
                "Synthetic-loss L4 profiling for cost estimates (OOM-safe, profile_c2.py)")]


class Ctx:
    pass


def md_table(df):
    """Markdown table without the optional 'tabulate' dependency."""
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def _subset(d, pops, st):
    """In-memory station subset (local CPU code tests only)."""
    from ..contract.populations import Populations as P
    e = ContractData.from_arrays(**{k: np.asarray(getattr(d, k))[:, st] if np.ndim(getattr(d, k)) >= 2 and k not in ("calendar", "weather") else np.asarray(getattr(d, k))
                                    for k in ("flows", "flow_time_valid", "status", "status_class", "age_min", "trips_since", "reliability", "cls_valid", "calendar", "weather")},
                                 static=d.static[st], capacity_ref=d.capacity_ref[st], flow_mean=d.flow_mean[st], flow_std=d.flow_std[st], norm=d.norm)
    adj = d.adjacency("distance")[np.ix_(st, st)]
    e.adjacency = lambda name: adj if name == "distance" else (_ for _ in ()).throw(PermissionError("subset"))
    remap = {int(s): i for i, s in enumerate(st)}
    iv = pops.intervals[pops.intervals.node_index.isin(remap)].copy(); iv["node_index"] = iv.node_index.map(remap)
    return e, P.from_arrays(pops.oos_day[st], iv, pops.dist[np.ix_(st, st)], e)


def build_ctx(cache, root, out, device, log, stations=None, fold_od=None):
    c = Ctx()
    c.device, c.log, c.out = device, log, Path(out)
    c.figdir = c.out / "figures"; c.figdir.mkdir(parents=True, exist_ok=True)
    c.expdir = lambda e: (c.out / e).mkdir(parents=True, exist_ok=True) or (c.out / e)
    d = ContractData(cache)
    pops = Populations(cache, d)
    sel = pd.read_csv(Path(root) / "selected_stations_1200.csv").sort_values("node_index")
    lat, lon = sel.latitude.values, sel.longitude.values
    od_full = np.load(Path(root) / "processed_flows/OD_training_counts.npy")
    z = np.load(fold_od or PKG_FOLD_OD)
    fod = z["od"]
    q = activity_quintile(cache)
    if stations is not None:
        st = np.asarray(stations)
        d, pops = _subset(d, pops, st)
        lat, lon, od_full, fod, q = lat[st], lon[st], od_full[np.ix_(st, st)], fod[:, st][:, :, st], q[st]
        p = c.out / "fold_od_subset.npz"
        np.savez(p, bounds=z["bounds"], od=fod)
        Path(p).with_suffix(".json").write_text(Path(fold_od or PKG_FOLD_OD).with_suffix(".json").read_text())
        fold_od = p
    c.cd = c.cd_mem = d
    c.pops = pops
    c.lat, c.lon, c.od_full, c.full_quintile = lat, lon, od_full, q
    c.fold_od = str(fold_od or PKG_FOLD_OD)
    c.keys = X.calendar_keys(np.asarray(d.calendar))
    c.adj_distance = d.adjacency("distance")
    c.dist = pops.dist
    t0 = time.time()
    c.fold_states = {f: fit_fold_state(d, sp["train"][1], od=fod[k], lat=lat, lon=lon) for k, (f, sp) in enumerate(F.FOLDS.items())}
    c.full_state = fit_fold_state(d, spec.SPLITS["train"][1], od=od_full, lat=lat, lon=lon)
    log(f"fold-local states fitted ({time.time() - t0:.0f} s): " + ", ".join(f"{f}={s.fingerprint()}" for f, s in c.fold_states.items()))
    return c


def dashboard(out):
    out = Path(out)
    st = json.loads((out / "status.json").read_text(encoding="utf-8"))
    L = ["# UM-C2 dashboard (validation strategy checks; no model trained or selected)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}.", "", "| check | state | elapsed s |", "|---|---|---|"]
    L += [f"| {e} {t} | {st.get(e, {}).get('state', 'not run')} | {st.get(e, {}).get('elapsed_s', '')} |" for e, _, t in EXPERIMENTS]
    B = out / "UM-C2-B/result.json"
    if B.exists():
        b = json.loads(B.read_text())
        L += ["", f"## Leakage audit: {b['passed']}/{b['n_checks']} checks passed; training blocked: **{b['training_blocked']}**"]
        for c in pd.read_csv(out / "UM-C2-B/leakage_checks.csv").itertuples():
            L.append(f"- {'PASS' if c.passed else 'FAIL'} {c.check}: {c.detail}")
    A = out / "UM-C2-A"
    if (A / "result.json").exists():
        a = json.loads((A / "result.json").read_text())
        L += ["", f"## Folds: manifest {a['manifest_sha']}; zero-coverage (period, task, h, population) cells: {len(a['zero_coverage'])}"]
        L += ["", md_table(pd.read_csv(A / "period_stats.csv").round(4))]
    D = out / "UM-C2-D/result.json"
    if D.exists():
        L += ["", "## Block-length recommendation (registered rule)", "", "```", json.dumps(json.loads(D.read_text())["block_length_recommendation"], indent=1), "```"]
    P = out / "UM-C2-P/result.json"
    if P.exists():
        L += ["", "## Cost model (GPU hours; synthetic loss; upper bound without early stopping)", "",
              md_table(pd.DataFrame(json.loads(P.read_text())["cost_hours"]).round(3))]
    (out / "dashboard.md").write_text("\n".join(L), encoding="utf-8")


def run_all(out, cache, root, device, log=print, select="all", force=False, stations=None, fold_od=None, archive_to=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    sp = out / "status.json"
    status = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    todo = [e for e in EXPERIMENTS if (select == "all" or e[0] in select) and (force or status.get(e[0], {}).get("state") != "done")]
    if todo:
        ctx = build_ctx(cache, root, out, device, log, stations, fold_od)
        for eid, fn, title in todo:
            (out / eid).mkdir(parents=True, exist_ok=True)
            from ..research.common import jdump
            jdump(dict(experiment_id=eid, title=title, registered_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       protocol="tasks/UM-C2.md"), out / eid / "prereg.json")
            log(f"{eid} {title}: running ...")
            t0 = time.time()
            try:
                r = fn(ctx)
                status[eid] = dict(state="done", elapsed_s=round(time.time() - t0, 1))
                if eid == "UM-C2-B" and r.get("training_blocked"):
                    log("CRITICAL leakage failure: model training is BLOCKED (see UM-C2-B/leakage_checks.csv)")
            except Exception as e:
                status[eid] = dict(state="failed", elapsed_s=round(time.time() - t0, 1), error=repr(e), traceback=traceback.format_exc())
                log(f"{eid} FAILED: {e!r}")
            jdump(status, sp)
    else:
        log("UM-C2: all checks already done (force=True to rerun)")
    from .c2_figures import make_all
    try:
        figs = make_all(out, out / "figures")
        log(f"UM-C2 figures: {len(figs)}")
    except Exception as e:
        log(f"UM-C2 figures FAILED: {e!r}")
    dashboard(out)
    B = out / "UM-C2-B/result.json"
    if B.exists():
        b = json.loads(B.read_text())
        log(f"UM-C2 leakage audit: {b['passed']}/{b['n_checks']} passed; training blocked: {b['training_blocked']}; dashboard: {out / 'dashboard.md'}")
    if archive_to:
        with zipfile.ZipFile(archive_to, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(out.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(out.parent).as_posix())
        log(f"UM-C2 review archive: {archive_to}")
    return status
