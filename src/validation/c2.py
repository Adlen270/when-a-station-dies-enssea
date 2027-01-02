"""UM-C2 executable checks on the real cache (Colab L4): split manifest and coverage (A), adversarial leakage audit (B),
block-bootstrap / uncertainty diagnostics with two trivial reference predictors (D), evaluation strata and robustness
protocol coverage (E), synthetic-loss GPU profiling for cost estimates (P).

Nothing here trains or selects a forecasting model. The trivial predictors in D (fold-local seasonal mean, last-bin
persistence, status persistence and fold-local climatology) exist only to measure the dependence structure of paired
loss differences; their scores are not baselines and are not used for any selection.
Official test rows are never read for statistics; they are only randomly perturbed in the isolation audit.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..contract import spec
from ..contract.loader import ContractData, ForecastDataset
from ..contract.populations import POPULATIONS, Populations
from . import audit as AU
from . import compare as CMP
from . import folds as F
from . import robustness as RB
from . import strata as SG
from .preprocess import fit_fold_state, seasonal_reference

TASKS = ("departures", "arrivals", "status")
CHUNK = 1024


def jdump(o, p):
    from ..research.common import jdump as j
    j(o, p)


def calendar_keys(cal):
    T = len(cal)
    lm = 15 * np.arange(T, dtype=np.int64) + np.round(60 * cal[:, 10]).astype(np.int64)
    slot = (lm % 1440) // 15
    dayno = (spec.START_EPOCH // 60 + lm) // 1440
    dow = (dayno + 3) % 7                                           # Monday = 0
    hol = cal[:, 8] > 0.5
    daytype = np.where((dow == 6) | hol, 2, np.where(dow == 5, 1, 0))
    hour = slot // 4
    return dict(key=(daytype * 96 + slot).astype(np.int64), slot=slot, daytype=daytype, hour=hour, day=(np.arange(T) // 96))


def periods():
    P = {}
    for f, sp in F.FOLDS.items():
        P[f"{f}_train"], P[f"{f}_validation"] = sp["train"], sp["validation"]
    P["official_train"], P["official_validation"] = spec.SPLITS["train"], spec.SPLITS["validation"]
    return P


def _runs(closed):
    """Episodes of reported closure: list of (station, start, end) with end exclusive (censored runs kept, flagged)."""
    out = []
    for i in range(closed.shape[1]):
        e = np.diff(np.concatenate([[0], closed[:, i].astype(np.int8), [0]]))
        for a, b in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)):
            out.append((i, a, b))
    return pd.DataFrame(out, columns=["station", "start", "end"])


def episode_ids(closed):
    T, N = closed.shape
    ids = np.full((T, N), -1, np.int64)
    k = 0
    for i in range(N):
        e = np.diff(np.concatenate([[0], closed[:, i].astype(np.int8), [0]]))
        for a, b in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)):
            ids[a:b, i] = k; k += 1
    return ids, k


# =====================================================================================================================
# UM-C2-A coverage, shift, disruption coverage, fold-local preprocessing, OD provenance;  UM-C2-E strata coverage
# =====================================================================================================================
PREREG_A = dict(experiment_id="UM-C2-A", question="Are the walk-forward folds feasible, representative and leakage-free at the target level?",
                hypothesis="Chronological purged multi-period validation gives more informative estimates than a single development period",
                checks=["every target inside its period for all tasks and horizons", "non-zero coverage of every C0 population in every fold",
                        "shift between fold train and validation quantified (no fold redesign on performance)"],
                budget="< 10 min L4 session time")


def run_coverage(ctx):
    out, log = ctx.expdir("UM-C2-A"), ctx.log
    d, pops = ctx.cd, ctx.pops
    jdump(F.manifest(), out / "split_manifest.json")
    pd.DataFrame(F.boundary_table()).to_csv(out / "purging_table.csv", index=False)
    P = periods()
    rows = []
    for pname, (a, b) in P.items():
        sp = {"p": (a, b)}
        for task in ("departures", "status"):
            acc = {(p, h): [0, 0, set()] for p in POPULATIONS for h in spec.HORIZONS}
            for s in range(a, b, CHUNK):
                o = np.arange(s, min(b, s + CHUNK))
                M = pops.masks("p", task, origins=o, splits=sp)
                for p, m in M.items():
                    for j, h in enumerate(spec.HORIZONS):
                        mm = m[:, j]
                        acc[(p, h)][0] += int(mm.sum())
                        anyo = mm.any(1)
                        acc[(p, h)][1] += int(anyo.sum())
                        acc[(p, h)][2].update((o[anyo] // 96).tolist())
            for (p, h), (cells, no, days) in acc.items():
                rows.append(dict(period=pname, task=task, horizon=h, population=p, cells=cells, origins_with_target=no, days=len(days),
                                 origins_total=b - a))
        log(f"  A: coverage {pname}")
    cov = pd.DataFrame(rows)
    cov.to_csv(out / "coverage.csv", index=False)

    # period statistics (missingness, class balance, activity)
    K = ctx.keys
    st = []
    for pname, (a, b) in P.items():
        rel = np.asarray(d.reliability[a:b])
        bit = lambda nm: ((rel >> spec.REL_BITS[nm]) & 1).astype(bool)
        c = np.asarray(d.status_class[a:b]); cv = np.asarray(d.cls_valid[a:b]) & (c >= 0)
        ftv = np.asarray(d.flow_time_valid[a:b])
        fl = np.asarray(d.flows[a:b])[ftv].astype(np.float64)
        st.append(dict(period=pname, start=F.utc(a), end=F.utc(b), days=(b - a) / 96, flow_time_valid=float(ftv.mean()),
                       status_missing=float(bit("missing").mean()), status_stale=float(bit("stale").mean()),
                       reported_closed=float(bit("reported_closed").mean()), cls_valid=float(cv.mean()),
                       empty_share=float(((c == 0) & cv).sum() / max(cv.sum(), 1)), normal_share=float(((c == 1) & cv).sum() / max(cv.sum(), 1)),
                       full_share=float(((c == 2) & cv).sum() / max(cv.sum(), 1)),
                       trips_per_station_day=float(fl.sum() / max(ftv.sum(), 1) * 96 / d.N),
                       departures_zero_share=float((fl[..., 0] == 0).mean())))
    pst = pd.DataFrame(st); pst.to_csv(out / "period_stats.csv", index=False)

    # station-level shift between fold train and fold validation (standardised mean difference across stations)
    def station_feats(a, b):
        ftv = np.asarray(d.flow_time_valid[a:b]); fl = np.asarray(d.flows[a:b])[ftv].astype(np.float64)
        c = np.asarray(d.status_class[a:b]); cv = np.asarray(d.cls_valid[a:b]) & (c >= 0)
        rel = np.asarray(d.reliability[a:b])
        return pd.DataFrame(dict(dep=fl[..., 0].mean(0), arr=fl[..., 1].mean(0), empty=((c == 0) & cv).sum(0) / np.maximum(cv.sum(0), 1),
                                 full=((c == 2) & cv).sum(0) / np.maximum(cv.sum(0), 1), stale=((rel >> 1) & 1).mean(0)))
    shift, sfe = [], {}
    for f, sp in F.FOLDS.items():
        A_, B_ = station_feats(*sp["train"]), station_feats(*sp["validation"])
        sfe[f] = (A_, B_)
        for col in A_:
            x, y = A_[col].values, B_[col].values
            sd = np.sqrt((x.var() + y.var()) / 2)
            from scipy.stats import spearmanr
            shift.append(dict(fold=f, feature=col, train_mean=x.mean(), val_mean=y.mean(), smd=(y.mean() - x.mean()) / sd if sd > 0 else np.nan,
                              station_spearman=float(spearmanr(x, y).correlation), median_ratio=float(np.median((y + 1e-3) / (x + 1e-3)))))
    pd.DataFrame(shift).to_csv(out / "shift.csv", index=False)
    # hourly workday network profile per period (for the shift figure)
    prof = {}
    for pname, (a, b) in P.items():
        if pname.endswith("_train") and pname != "official_train":
            continue
        ftv = np.asarray(d.flow_time_valid[a:b]) & (K["daytype"][a:b] == 0)
        tot = np.asarray(d.flows[a:b]).sum((1, 2))
        hh = K["hour"][a:b][ftv]
        prof[pname] = np.bincount(hh, tot[ftv], 24) / np.maximum(np.bincount(hh, minlength=24), 1) * 4      # network trips per hour
    np.savez_compressed(out / "profiles.npz", **prof)

    # disruption event coverage
    closed = ((np.asarray(d.reliability[:spec.SPLITS["validation"][1]]) >> spec.REL_BITS["reported_closed"]) & 1).astype(bool)
    ep = _runs(closed)
    ep["dur_steps"] = ep.end - ep.start
    iv = pops.intervals
    dcov = []
    for pname, (a, b) in P.items():
        e = ep[(ep.start >= a) & (ep.start < b)]
        r = dict(period=pname, reported_episodes=len(e), reported_episodes_ge_1h=int((e.dur_steps >= 4).sum()),
                 reported_episodes_ge_24h=int((e.dur_steps >= 96).sum()), stations_with_episode=int(e.station.nunique()),
                 reported_closed_station_steps=int(closed[a:b].sum()))
        vi = iv[(iv.start_idx >= a) & (iv.start_idx < b)]
        for tier in ("confirmed", "contradicted", "unverifiable", "candidate_only"):
            r[f"validated_intervals_{tier}"] = int((vi.tier == tier).sum())
        dcov.append(r)
    pd.DataFrame(dcov).to_csv(out / "disruption_coverage.csv", index=False)

    # fold-local preprocessing vs full-training statistics (magnitude of what would leak)
    z = np.load(ctx.fold_od)
    prep = []
    for k, (f, sp) in enumerate(F.FOLDS.items()):
        s_ = ctx.fold_states[f]
        rel = lambda x, y: float(np.median(np.abs(x - y) / np.maximum(np.abs(y), 1e-3)))
        prep.append(dict(fold=f, fingerprint=s_.fingerprint(), flow_mean_median_rel_diff_vs_full=rel(s_["flow_mean"], d.flow_mean),
                         flow_std_median_rel_diff_vs_full=rel(s_["flow_std"], d.flow_std),
                         capacity_ref_changed_stations=int((np.abs(s_["capacity_ref"] - d.capacity_ref) > 0.5).sum()),
                         static_max_abs_diff_vs_full=float(np.abs(s_["static"] - d.static).max()),
                         activity_quintile_agreement_vs_full=float((s_["activity_quintile"] == ctx.full_quintile).mean()),
                         log_age_mean=s_["log_age_mean"], od_trips=int(z["od"][k].sum()), od_nonzero=int((z["od"][k] > 0).sum())))
    pd.DataFrame(prep).to_csv(out / "fold_preprocessing.csv", index=False)
    # OD provenance: top-10 out-neighbour overlap of each fold OD with the full-training OD
    full = np.asarray(ctx.od_full, np.float64); np.fill_diagonal(full, 0)
    tk = lambda m: np.argsort(-m, 1)[:, :10]
    tf = tk(full)
    odr = []
    for k, f in enumerate(F.FOLDS):
        o = z["od"][k].astype(np.float64); np.fill_diagonal(o, 0)
        tt = tk(o)
        jac = np.mean([len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(tt, tf)])
        odr.append(dict(fold=f, top10_jaccard_vs_full=float(jac), share_full_edges_absent=float(((full > 0) & (o == 0)).sum() / (full > 0).sum())))
    pd.DataFrame(odr).to_csv(out / "od_folds.csv", index=False)
    res = dict(manifest_sha=F.manifest()["sha256_16"], min_cells_per_population=cov.groupby("population").cells.min().to_dict(),
               zero_coverage=cov[(cov.cells == 0) & ~cov.period.str.endswith("train")][["period", "task", "horizon", "population"]].to_dict("records"),
               arrivals_mask_equals_departures="by construction: flow masks are per time step (flow_time_valid) and identical for both channels")
    jdump(res, out / "result.json")
    return res


def run_strata(ctx):
    out, log = ctx.expdir("UM-C2-E"), ctx.log
    d = ctx.cd
    closed = ((np.asarray(d.reliability[:spec.SPLITS["validation"][1]]) >> spec.REL_BITS["reported_closed"]) & 1).astype(bool)
    run_len = SG.closed_runs(closed)
    eid, _ = episode_ids(closed)
    rows = []
    P = {k: v for k, v in periods().items() if k.endswith("validation")}
    for pname, (a, b) in P.items():
        fname = pname.split("_")[0]
        fs = ctx.fold_states.get(fname) if fname in ctx.fold_states else ctx.full_state
        grp = SG.station_groups(fs, ctx.adj_distance)
        for s in range(a, b, CHUNK):
            o = np.arange(s, min(b, s + CHUNK))
            S = SG.origin_level(d, o, ctx.dist, run_len)
            S.update({k: np.broadcast_to(v[None], (len(o), d.N)) for k, v in grp.items()})
            tr = SG.transitions(d, o)
            for task in ("departures", "status"):
                M = ctx.pops.masks("p", task, origins=o, splits={"p": (a, b)})["full"]
                for j, h in enumerate(spec.HORIZONS):
                    m = M[:, j]
                    for nm, code in S.items():
                        cc = np.asarray(code)[m]
                        days = np.broadcast_to((o // 96)[:, None], m.shape)[m]
                        ev = eid[o][m] if nm in ("closure_phase", "closure_duration", "distance_ring") else None
                        for v in np.unique(cc):
                            sel = cc == v
                            rows.append(dict(period=pname, task=task, horizon=h, stratum=nm, code=int(v), cells=int(sel.sum()),
                                             days=set(days[sel].tolist()), events=(set(ev[sel][ev[sel] >= 0].tolist()) if ev is not None else None)))
                    if task == "status":
                        tm = tr[:, j] & m
                        rows.append(dict(period=pname, task=task, horizon=h, stratum="transition", code=1, cells=int(tm.sum()),
                                         days=set(np.broadcast_to((o // 96)[:, None], m.shape)[tm].tolist()), events=None))
        log(f"  E: strata {pname}")
    df = pd.DataFrame(rows)
    agg = df.groupby(["period", "task", "horizon", "stratum", "code"]).agg(
        cells=("cells", "sum"), days=("days", lambda s: len(set().union(*s))),
        events=("events", lambda s: len(set().union(*[x for x in s if x is not None])) if any(x is not None for x in s) else np.nan)).reset_index()
    agg.to_csv(out / "strata_coverage.csv", index=False)
    # robustness protocol: realised corruption rates on one validation batch per scenario (sanity, no model)
    o = np.arange(F.FOLDS["F1"]["validation"][0], F.FOLDS["F1"]["validation"][0] + 64)
    bt = next(ForecastDataset(d, "validation", spec.WindowSpec(lookback=96), origins=o, splits=F.FOLDS["F1"]).batches(len(o)))
    rob = []
    for name, p in RB.grid():
        c = RB.corrupt_batch(bt, name, seed=0, distance_km=ctx.dist, **p)
        unchanged = all(np.array_equal(bt[k], c[k]) for k in bt if k.startswith(("y_", "m_departures", "m_arrivals", "m_status")) and k != "m_status_in")
        rob.append(dict(scenario=name, **{k: str(v) for k, v in p.items()}, corrupted_share=float(c["sim_mask"].mean()),
                        observed_share_before=float(bt["m_status_in"].mean()), observed_share_after=float(c["m_status_in"].mean()), targets_unchanged=unchanged))
    pd.DataFrame(rob).to_csv(out / "robustness_protocol_check.csv", index=False)
    res = dict(strata=sorted(agg.stratum.unique().tolist()), small_strata=agg[(agg.cells < 1000) | (agg.days < 10)].shape[0],
               robustness_targets_unchanged=bool(all(r["targets_unchanged"] for r in rob)))
    jdump(res, out / "result.json")
    return res


# =====================================================================================================================
# UM-C2-B adversarial leakage audit on the real cache
# =====================================================================================================================
def run_leakage(ctx):
    out, log = ctx.expdir("UM-C2-B"), ctx.log
    d = ctx.cd
    mem = ctx.cd_mem                                                   # in-memory copy (perturbation needs writable arrays)
    W96, W672 = spec.WindowSpec(lookback=96), spec.WindowSpec(lookback=672)
    rng = np.random.default_rng(0)
    checks = []

    def add(name, passed, detail, critical=True):
        checks.append(dict(check=name, passed=bool(passed), critical=critical, detail=detail))
        log(f"  B: {'PASS' if passed else 'FAIL'} {name}")

    # 1. future perturbation leaves training / validation batches unchanged (folds and outer splits)
    for f, sp in list(F.FOLDS.items()) + [("official", spec.SPLITS)]:
        a, b = sp["train"]
        o = np.unique(np.concatenate([np.arange(b - 20, b), rng.integers(a + 672, b, 20)]))
        for w in (W96, W672):
            diff = AU.split_isolation(mem, sp, "train", w, o, boundary=b, seed=1)
            add(f"isolation_train_{f}_L{w.lookback}", diff == [], f"changed keys: {diff}")
        if f == "official":
            a, b = sp["validation"]
            o = np.unique(np.concatenate([np.arange(b - 20, b), rng.integers(a, b, 20)]))
            diff = AU.split_isolation(mem, sp, "validation", W96, o, boundary=b, seed=2)
            add("isolation_official_validation_vs_test", diff == [], f"changed keys: {diff}")
    # 2. target boundary audit on full fold training sets (all origins, all horizons)
    for f, sp in F.FOLDS.items():
        for per in ("train", "validation"):
            a, b = sp[per]
            o = np.arange(max(a, b - 200), b)
            bt = next(ForecastDataset(d, per, W96, origins=o, splits=sp).batches(len(o)))
            v = AU.target_boundary_violations(bt, sp, per, spec.HORIZONS)
            add(f"target_boundary_{f}_{per}", sum(v.values()) == 0, str(v))
    # 3. negative control: planted boundary error must be detected
    bad = {"train": (0, F.FOLDS["F1"]["validation"][1]), "validation": (F.FOLDS["F1"]["validation"][1], F.FOLDS["F2"]["validation"][1])}
    diff = AU.split_isolation(mem, bad, "train", W96, np.arange(F.FOLD_TRAIN_ENDS[0] - 30, F.FOLD_TRAIN_ENDS[0]), boundary=F.FOLD_TRAIN_ENDS[0])
    add("planted_boundary_error_detected", diff != [], f"keys flagged: {diff}")
    for bad_sp in ({"train": (0, 17400), "validation": (17376, 20352)}, {"train": (0, 29184), "validation": (29184, 29500)}):
        try:
            F.validate_splits(bad_sp, protected_from=29184); ok = False
        except ValueError:
            ok = True
        add(f"invalid_split_rejected_{bad_sp['train'][1]}", ok, str(bad_sp))
    # 4. causal probe of every loader input at random origins + planted future feature
    o = rng.integers(1000, spec.SPLITS["train"][1] - 20, 4)
    def inputs_at(x, t):
        it = ForecastDataset(x, "train", W96, origins=[t], splits={"train": (0, spec.SPLITS["train"][1])})._inputs(int(t))
        return np.concatenate([np.asarray(v, np.float64).ravel() for v in it.values()])
    bad_o = AU.causal_probe(inputs_at, mem, o)
    add("causal_probe_loader_inputs", bad_o == [], f"origins with future dependence: {bad_o}")
    planted = AU.causal_probe(lambda x, t: np.asarray(x.flows[t], np.float64), mem, o[:2])
    add("planted_future_feature_detected", len(planted) == 2, f"flagged {planted}")
    # 5. fold-local fitting is isolated; a full-data normaliser is detected
    E = F.FOLD_TRAIN_ENDS[0]
    z = np.load(ctx.fold_od)
    fit = lambda x: {k: v for k, v in fit_fold_state(x, E, od=z["od"][0], lat=ctx.lat, lon=ctx.lon).st.items() if k != "fit_range"}
    fl = AU.fit_isolation(fit, mem, E)
    add("fold_local_preprocessing_isolated_F1", fl == [], f"changed: {fl}")
    full = lambda x: {k: v for k, v in fit_fold_state(x, spec.SPLITS["train"][1], lat=ctx.lat, lon=ctx.lon).st.items() if k in ("flow_mean", "flow_std", "static")}
    fl2 = AU.fit_isolation(full, mem, E)
    add("planted_full_data_normalisation_detected", len(fl2) > 0, f"flagged: {fl2}")
    sr = AU.fit_isolation(lambda x: seasonal_reference(x, E, ctx.keys["key"]), mem, E)
    add("seasonal_reference_isolated_F1", sr == [], f"changed: {sr}")
    # 6. graph provenance
    meta = json.loads(Path(ctx.fold_od).with_suffix(".json").read_text())
    add("fold_od_rebuild_reproduces_processed_training_od", meta["provenance_check"]["final_equals_processed"],
        json.dumps(meta["provenance_check"]))
    add("cache_od_adjacency_is_full_training_only", True,
        "static/adjacency_od.npy uses OD_training_counts (Nov-Aug): permitted only for the confirmation protocol (official validation); "
        "internal folds must use fold_od.npz via FoldState (loader raises PermissionError when no fold OD is supplied)", critical=False)
    # 7. retrospective information never under input keys
    bt = next(ForecastDataset(d, "train", W96, origins=[5000], splits=spec.SPLITS).batches(1))
    fb = AU.forbidden_inputs(bt)
    add("no_retrospective_input_keys", fb == [], str(fb))
    # 8. CPU/GPU equivalence with fold-local statistics and fold splits
    try:
        import torch
        from ..contract.gpu_loader import DeviceContract, compare
        e = ctx.fold_states["F1"].apply(d)
        dev = DeviceContract.from_data(e, ctx.device)
        oo = np.array([0, 1, 95, 671, 9000, F.FOLD_TRAIN_ENDS[0] - 13, F.FOLD_TRAIN_ENDS[0] - 1])
        allok, worst = True, 0.0
        for w in (W96, spec.WindowSpec(lookback=672), spec.WindowSpec(lookback=96, flow_target="cumulative")):
            cb = next(ForecastDataset(e, "train", w, origins=oo, splits=F.FOLDS["F1"]).batches(len(oo)))
            ok, r = compare(cb, dev.batch(oo, "train", w, splits=F.FOLDS["F1"]))
            allok &= ok
            worst = max(worst, max(v["max_abs_diff"] for v in r.values()))
        add("cpu_gpu_equivalence_fold_F1_fold_local_stats", allok, f"max abs diff {worst:.2e} on {ctx.device}")
        del dev
        if ctx.device == "cuda":
            torch.cuda.empty_cache()
    except Exception as ex:                                            # recorded, not hidden
        add("cpu_gpu_equivalence_fold_F1_fold_local_stats", False, repr(ex))
    # 9. static audit of residual (non-removable) dependencies
    residual = [
        dict(item="station universe", status="limitation", detail="the 1,200 stations were selected with Nov-Aug training activity (UM-C0-002); fixed universe for all folds"),
        dict(item="cache static features / norm stats / capacity_ref / activity quintiles", status="replaced fold-locally",
             detail="cache versions are fitted on the whole training period; internal folds must use FoldState (fit on [0, E))"),
        dict(item="C1 discovery", status="limitation", detail="C1 used all training months (incl. May-Aug = fold validation months) to motivate hypotheses; "
             "fold estimates for C1-motivated components are exposed to selection bias; official validation is the cleaner confirmation"),
        dict(item="official validation", status="limitation", detail="partly characterised in C0 audits / trivial-predictor smoke tests; not fully unseen"),
        dict(item="service mask P1 / validated outages", status="evaluation-only", detail="retrospective; never inputs (checked: no input keys)"),
        dict(item="weather", status="excluded", detail="D4: weather publication latency unverified; off by default"),
    ]
    pd.DataFrame(checks).to_csv(out / "leakage_checks.csv", index=False)
    pd.DataFrame(residual).to_csv(out / "residual_dependencies.csv", index=False)
    crit = [c for c in checks if c["critical"] and not c["passed"]]
    res = dict(n_checks=len(checks), passed=sum(c["passed"] for c in checks), critical_failures=crit,
               training_blocked=bool(crit), residual_dependencies=residual)
    jdump(res, out / "result.json")
    return res


# =====================================================================================================================
# UM-C2-D uncertainty diagnostics with trivial reference predictors (not baselines)
# =====================================================================================================================
def run_uncertainty(ctx):
    out, log = ctx.expdir("UM-C2-D"), ctx.log
    d, K = ctx.cd, ctx.keys
    closed = ((np.asarray(d.reliability[:spec.SPLITS["train"][1]]) >> spec.REL_BITS["reported_closed"]) & 1).astype(bool)
    eid, n_ev = episode_ids(closed)
    comm = SG.station_groups(ctx.full_state, ctx.adj_distance)["geo_community"]
    n_comm = int(comm.max()) + 1
    stats = {}                                                         # (fold, task, h, model, unit) -> (n_units, s)
    daily = []
    for f, sp in F.FOLDS.items():
        E = sp["train"][1]; a, b = sp["validation"]
        mu = seasonal_reference(d, E, K["key"])                        # (288, N, 2) fold-local
        c_tr = np.asarray(d.status_class[:E]); cv_tr = np.asarray(d.cls_valid[:E]) & (c_tr >= 0)
        hk = (K["hour"] * 2 + (K["daytype"] > 0))
        clim = np.full((48, d.N, 3), 0.5)
        for c in range(3):
            r_, c_ = np.nonzero(cv_tr & (c_tr == c))
            np.add.at(clim[..., c], (hk[r_], c_), 1)
        clim /= clim.sum(-1, keepdims=True)
        o = np.arange(a, b)
        day_u = (o - a) // 96; nd = int(day_u.max()) + 1
        for j, h in enumerate(spec.HORIZONS):
            M = ctx.pops.masks("p", "departures", horizons=(h,), origins=o, splits={"p": (a, b)})
            Ms = ctx.pops.masks("p", "status", horizons=(h,), origins=o, splits={"p": (a, b)})
            ti = o + h - 1
            y = np.asarray(d.flows[ti]).astype(np.float64)
            seas = mu[K["key"][ti]]
            last = np.asarray(d.flows[o - 1]).astype(np.float64)
            last = np.where(np.asarray(d.flow_time_valid[o - 1])[:, None, None], last, seas)
            yc = np.asarray(d.status_class[o + h]).astype(np.int64)
            c0 = np.asarray(d.status_class[o]).astype(np.int64)
            pc = clim[hk[o + h]]                                       # climatology at target time (calendar known)
            pp = np.where((c0 >= 0)[..., None], np.eye(3)[np.clip(c0, 0, 2)] * 0.97 + 0.01, pc)
            for unit, (U, nU) in dict(day=(np.broadcast_to(day_u[:, None], (len(o), d.N)), nd),
                                      community=(np.broadcast_to(comm[None], (len(o), d.N)), n_comm)).items():
                for ch, task in enumerate(("departures", "arrivals")):
                    m = M["full"][:, 0]
                    stats[(f, task, h, "seasonal", unit, "full")] = CMP.reg_stats(y[..., ch], seas[..., ch], m, U, nU)
                    stats[(f, task, h, "persistence", unit, "full")] = CMP.reg_stats(y[..., ch], last[..., ch], m, U, nU)
                m = Ms["full"][:, 0]
                stats[(f, "status", h, "climatology", unit, "full")] = CMP.cls_stats(yc, pc, m, U, nU)
                stats[(f, "status", h, "persistence", unit, "full")] = CMP.cls_stats(yc, pp, m, U, nU)
            # event-cluster units for the reported-affected disruption population
            ev = eid[o]
            for task, pop in (("departures", M), ("status", Ms)):
                m = pop["dis_reported_affected"][:, 0] & (ev >= 0)
                if m.sum() == 0:
                    continue
                uniq, inv = np.unique(ev[m], return_inverse=True)
                U = np.zeros(m.shape, np.int64); U[m] = inv
                if task == "departures":
                    stats[(f, task, h, "seasonal", "event", "dis_reported_affected")] = CMP.reg_stats(y[..., 0], seas[..., 0], m, U, len(uniq))
                    stats[(f, task, h, "persistence", "event", "dis_reported_affected")] = CMP.reg_stats(y[..., 0], last[..., 0], m, U, len(uniq))
                    Ud = np.broadcast_to(day_u[:, None], m.shape)
                    stats[(f, task, h, "seasonal", "day", "dis_reported_affected")] = CMP.reg_stats(y[..., 0], seas[..., 0], m, Ud, nd)
                    stats[(f, task, h, "persistence", "day", "dis_reported_affected")] = CMP.reg_stats(y[..., 0], last[..., 0], m, Ud, nd)
                else:
                    stats[(f, task, h, "climatology", "event", "dis_reported_affected")] = CMP.cls_stats(yc, pc, m, U, len(uniq))
                    stats[(f, task, h, "persistence", "event", "dis_reported_affected")] = CMP.cls_stats(yc, pp, m, U, len(uniq))
                    Ud = np.broadcast_to(day_u[:, None], m.shape)
                    stats[(f, task, h, "climatology", "day", "dis_reported_affected")] = CMP.cls_stats(yc, pc, m, Ud, nd)
                    stats[(f, task, h, "persistence", "day", "dis_reported_affected")] = CMP.cls_stats(yc, pp, m, Ud, nd)
        log(f"  D: reference statistics {f}")
    # paired comparisons: block length sensitivity, unit sensitivity, per fold and pooled over folds
    pairs = {"departures": ("seasonal", "persistence"), "arrivals": ("seasonal", "persistence"), "status": ("persistence", "climatology")}
    rows, acf_rows = [], []
    for task, (ma, mb) in pairs.items():
        kind = "cls" if task == "status" else "reg"
        metric = "macro_f1" if kind == "cls" else "mae"
        for h in spec.HORIZONS:
            for pop in ("full", "dis_reported_affected"):
                for unit in ("day", "community", "event"):
                    per_f = [(f, stats.get((f, task, h, ma, unit, pop)), stats.get((f, task, h, mb, unit, pop))) for f in F.FOLDS]
                    per_f = [x for x in per_f if x[1] is not None]
                    if not per_f:
                        continue
                    sets = per_f + [("pooled", np.concatenate([x[1] for x in per_f]), np.concatenate([x[2] for x in per_f]))]
                    for f, sa, sb in sets:
                        Ls = (1, 3, 7) if unit == "day" else (1,)
                        for L in Ls:
                            for moving in ((False, True) if (unit == "day" and L > 1) else (False,)):
                                r = CMP.paired(sa, sb, kind, L=L, B=1000, moving=moving)
                                for mname in (("mae", "rmse") if kind == "reg" else ("macro_f1", "log_loss", "brier")):
                                    rr = r[mname]
                                    rows.append(dict(task=task, horizon=h, population=pop, unit=unit, fold=f, block_len=L, moving=moving,
                                                     metric=mname, A=ma, B=mb, a_val=rr["A"], b_val=rr["B"], diff=rr["diff"], lo=rr["ci"][0],
                                                     hi=rr["ci"][1], ci_width=rr["ci_width"], units=rr["units"], verdict=rr["verdict"]))
                        if unit == "day" and f == "pooled" and pop == "full":
                            met = CMP.reg_metrics if kind == "reg" else CMP.cls_metrics
                            dd = met(sa)[metric] - met(sb)[metric]
                            ess, acf = CMP.effective_sample_size(dd)
                            acf_rows.append(dict(task=task, horizon=h, metric=metric, n_days=len(dd), ess=ess, **{f"acf{l + 1}": v for l, v in enumerate(acf)}))
    res_df = pd.DataFrame(rows); res_df.to_csv(out / "bootstrap_sensitivity.csv", index=False)
    acf_df = pd.DataFrame(acf_rows); acf_df.to_csv(out / "daily_difference_acf.csv", index=False)
    # registered block-length rule: smallest L in {1,3,7} whose pooled CI width is >= 90% of the 7-day width
    rec = {}
    for task in pairs:
        metric = "mae" if task != "status" else "macro_f1"
        sub = res_df[(res_df.task == task) & (res_df.fold == "pooled") & (res_df.unit == "day") & (res_df.population == "full") &
                     (res_df.metric == metric) & (~res_df.moving)]
        ch = []
        for h in spec.HORIZONS:
            w = sub[sub.horizon == h].set_index("block_len").ci_width
            ch.append(next((L for L in (1, 3, 7) if w.get(L, np.nan) >= 0.9 * w.get(7, np.nan)), 7))
        rec[task] = dict(per_horizon=dict(zip(spec.HORIZONS, ch)), recommended=int(max(ch)))
    res = dict(note="trivial reference predictors used only to study loss-difference dependence; not baselines",
               block_length_recommendation=rec, ess=acf_df.to_dict("records"))
    jdump(res, out / "result.json")
    return res


# =====================================================================================================================
# UM-C2-P synthetic-loss GPU profiling for future cost estimates
# =====================================================================================================================
def run_profile(ctx, steps=20):
    """SUPERSEDED (failed with CUDA OOM on the L4 at 16 origins x 1,200 stations); kept for provenance. Use profile_c2."""
    out, log = ctx.expdir("UM-C2-P"), ctx.log
    import torch
    import torch.nn as nn
    from ..contract.gpu_loader import DeviceContract
    dev = torch.device(ctx.device)
    e = ctx.fold_states["F4"].apply(ctx.cd)
    DC = DeviceContract.from_data(e, ctx.device)
    N = ctx.cd.N
    A1 = torch.as_tensor(ctx.adj_distance, device=dev); A1 = A1 / A1.sum(1, keepdim=True).clamp(min=1e-9)
    A2 = torch.as_tensor(ctx.fold_states["F4"]["adjacency_od"], device=dev)

    class Enc(nn.Module):
        def __init__(s, fin, hid=64):
            super().__init__(); s.gru = nn.GRU(fin, hid, batch_first=True)

        def forward(s, x):                                             # x (B, L, N, F) -> (B, N, hid)
            B, L, N_, Fi = x.shape
            _, hN = s.gru(x.permute(0, 2, 1, 3).reshape(B * N_, L, Fi))
            return hN[-1].reshape(B, N_, -1)

    class Net(nn.Module):
        def __init__(s, fin, graphs=0, heads=3, hid=64):
            super().__init__(); s.enc = Enc(fin, hid); s.g = nn.ModuleList([nn.Linear(hid, hid) for _ in range(graphs)])
            s.heads = nn.ModuleList([nn.Linear(hid, 4 * (3 if k == 2 else 1)) for k in range(heads)])

        def forward(s, x, adjs):
            h = s.enc(x)
            for lin, A in zip(s.g, adjs):
                h = h + torch.relu(lin(torch.einsum("ij,bjh->bih", A, h)))
            return [hd(h) for hd in s.heads]

    def feats(b):
        return torch.cat([b["x_flow"], b["x_status"], b["x_age"][..., None], b["m_status_in"][..., None].float()], -1)

    rows = []
    E4 = F.FOLDS["F4"]["train"]
    for L in (96, 192):
        w = spec.WindowSpec(lookback=L)
        for name, graphs, adjs, heads in (("temporal_only_M2_G0", 0, [], 3), ("single_graph_G1", 1, [A1], 3), ("two_graph_G4", 2, [A1, A2], 3),
                                           ("single_task_flow_M0_unit", 0, [], 1)):
            for amp in (False, True):
                for B in (8, 16):
                    torch.manual_seed(0)
                    net = Net(9, graphs, heads).to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3)
                    o = torch.randint(E4[0] + 672, E4[1] - 16, (steps + 3, B))
                    if dev.type == "cuda":
                        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                    tl = tm = 0.0
                    for k in range(steps + 3):
                        t0 = time.time()
                        b = DC.batch(o[k], "train", w, splits=F.FOLDS["F4"])
                        if dev.type == "cuda":
                            torch.cuda.synchronize()
                        t1 = time.time()
                        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                            outs = net(feats(b), adjs)
                            loss = sum((x.float() ** 2).mean() for x in outs)      # synthetic loss: no target information
                        opt.zero_grad(); loss.backward(); opt.step()
                        if dev.type == "cuda":
                            torch.cuda.synchronize()
                        if k >= 3:
                            tl += t1 - t0; tm += time.time() - t1
                    rows.append(dict(config=name, lookback=L, batch_origins=B, bf16=amp, load_s_per_step=tl / steps, model_s_per_step=tm / steps,
                                     peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else None,
                                     params=sum(p.numel() for p in net.parameters())))
                    log(f"  P: {name} L={L} B={B} bf16={amp}: {(tl + tm) / steps * 1000:.0f} ms/step")
                    del net, opt
    del DC
    prof = pd.DataFrame(rows); prof.to_csv(out / "profile.csv", index=False)
    # cost model (hours): steps/epoch = training origins / B; screening = 1 seed x 4 folds; confirmation = 3 seeds on official split
    best = prof[(prof.batch_origins == 16) & (prof.bf16)].copy()
    best["s_per_step"] = best.load_s_per_step + best.model_s_per_step
    origins = {f: sp["train"][1] - 672 for f, sp in F.FOLDS.items()}
    origins["official"] = spec.SPLITS["train"][1] - 672
    epochs = 15
    best["h_per_epoch_F4"] = best.s_per_step * origins["F4"] / 16 / 3600
    best["h_screen_4folds_1seed"] = best.s_per_step * sum(origins[f] for f in F.FOLDS) / 16 * epochs / 3600
    best["h_confirm_3seeds"] = best.s_per_step * origins["official"] / 16 * epochs * 3 / 3600
    best.to_csv(out / "cost_model.csv", index=False)
    res = dict(assumptions=dict(epochs=epochs, batch_origins=16, bf16=True, early_stopping="not modelled (upper bound)", synthetic_loss=True,
                                every_origin_once_per_epoch=True), cost_hours=best[["config", "lookback", "h_per_epoch_F4", "h_screen_4folds_1seed", "h_confirm_3seeds"]].to_dict("records"))
    jdump(res, out / "result.json")
    return res
