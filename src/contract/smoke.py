"""UM-C0-003 real-data CPU smoke test + contract statistics (no model training).

1. population sizes and pairwise overlaps by split x task x horizon (bin and cumulative flow targets);
2. loader throughput and peak memory for lookbacks 12 / 96 / 672;
3. end-to-end evaluator check with trivial predictors on a validation subsample (pipeline sanity, NOT C1 baselines);
4. target/coverage statistics for figures (train/validation outcomes only; test = mask counts only).

    python -m src.contract.smoke --cache work/UM-C0-003/cache --out evidence/UM-C0-003
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from . import spec
from .evaluate import Evaluator
from .loader import ContractData, ForecastDataset
from .populations import POPULATIONS, Populations

PROC = psutil.Process()


def rss():
    mi = PROC.memory_info()
    return round(mi.rss / 2**20), round(getattr(mi, "peak_wset", mi.rss) / 2**20)


def population_counts(d, P, out):
    rows, ov = [], []
    for split, (a, b) in spec.SPLITS.items():
        for task in ("departures", "status"):                      # arrivals share the departures mask exactly
            for ft in (("bin", "cumulative") if task != "status" else ("bin",)):
                cnt = {p: np.zeros(len(spec.HORIZONS), np.int64) for p in POPULATIONS}
                inter = np.zeros((len(spec.HORIZONS), len(POPULATIONS), len(POPULATIONS)), np.int64)
                st = {p: np.zeros((len(spec.HORIZONS), d.N), np.int64) for p in ("full", "operational")}
                for c0 in range(a, b, 2048):
                    o = np.arange(c0, min(b, c0 + 2048))
                    m = P.masks(split, task, spec.HORIZONS, ft, o)
                    for p in POPULATIONS:
                        cnt[p] += m[p].sum((0, 2))
                    for p in st:
                        st[p] += m[p].sum(0)
                    for i, p in enumerate(POPULATIONS):
                        for j, q in enumerate(POPULATIONS):
                            inter[:, i, j] += (m[p] & m[q]).sum((0, 2))
                for hj, h in enumerate(spec.HORIZONS):
                    rows.append(dict(split=split, task="flows" if task != "status" else "status", flow_target=ft if task != "status" else "-",
                                     horizon_steps=h, horizon_min=h * 15, potential=int((b - a) * d.N),
                                     **{p: int(cnt[p][hj]) for p in POPULATIONS},
                                     stations_with_operational_loss=int((st["full"][hj] > st["operational"][hj]).sum())))
                    for i, p in enumerate(POPULATIONS):
                        for j, q in enumerate(POPULATIONS):
                            ov.append(dict(split=split, task=task, flow_target=ft, horizon_steps=h, a=p, b=q, n=int(inter[hj, i, j])))
                if task != "status" and ft == "bin" and split != "test":
                    np.save(out / f"station_full_vs_operational_{split}.npy", np.stack([st["full"], st["operational"]]))
    pd.DataFrame(rows).to_csv(out / "population_sizes.csv", index=False)
    pd.DataFrame(ov).to_csv(out / "population_overlaps.csv", index=False)
    return pd.DataFrame(rows)


def throughput(d):
    res = []
    for L, B in ((12, 32), (96, 32), (672, 4)):
        ds = ForecastDataset(d, "train", spec.WindowSpec(lookback=L))
        t0 = time.time(); n = 0
        for k, b in enumerate(ds.batches(B, shuffle=True, seed=0)):
            n += len(b["origin"])
            if k == 4:
                break
        dt = time.time() - t0
        nbytes = sum(v.nbytes for v in b.values())
        res.append(dict(lookback=L, batch=B, megabytes_per_origin=round(nbytes / B / 2**20, 2), seconds_per_batch=round(dt / 5, 3), origins_per_second=round(n / dt, 1),
                        batch_megabytes=round(nbytes / 2**20, 1), rss_mb=rss()[0]))
    return res


def trivial_eval(d, P, out):
    """Validation subsample: every 8th origin. Flow: last-bin persistence; status: smoothed class persistence."""
    origins = np.arange(*spec.SPLITS["validation"])[::8]
    ds = ForecastDataset(d, "validation", spec.WindowSpec(lookback=1), origins=origins)
    ev = Evaluator(d, P, "validation", origins=origins)
    t0 = time.time()
    for b in ds.batches(64):
        last = b["x_flow"][:, -1] * d.flow_std + d.flow_mean                       # (B,N,2) raw last bin
        last = np.where(b["m_flow_in"][:, -1, None, None], last, d.flow_mean)
        H = len(spec.HORIZONS)
        c = b["x_status_class"][:, -1]                                             # class at origin t
        prob = np.full(c.shape + (3,), 1 / 3, np.float32)
        ok = c >= 0
        prob[ok] = 0.02
        prob[ok, c[ok]] = 0.96
        ev.add(b, {"departures": np.repeat(last[:, None, :, 0], H, 1), "arrivals": np.repeat(last[:, None, :, 1], H, 1),
                   "status": np.repeat(prob[:, None], H, 1)})
    ev.save(out / "smoke_eval", train_mean=d.flow_mean)
    S = ev.summary(d.flow_mean)
    chk = {}
    for task in ("departures", "status"):
        for r in S["tasks"][task]:
            if r["family"] == "all":
                hj = spec.HORIZONS.index(r["horizon"])
                chk[f"{task}|{r['population']}|h{r['horizon']}"] = (int(r["n"]), int(ev.masks[task][r["population"]][:, hj].sum()))
    assert all(a == b for a, b in chk.values()), "evaluator counts differ from population masks"
    keep = []
    for task in ("departures", "arrivals", "status"):
        for r in S["tasks"][task]:
            if r["family"] == "all" and r["population"] in ("full", "operational", "dis_confirmed_affected", "dis_confirmed_neighbor"):
                keep.append({k: r[k] for k in ("population", "horizon", "n", "mae", "rmse", "wape", "macro_f1", "log_loss", "balanced_accuracy") if k in r} | {"task": task})
    return dict(origins=len(origins), seconds=round(time.time() - t0, 1), counts_match_masks=True, sanity_metrics=keep)


def event_counts(d, P):
    """Distinct reported-closure episodes (input-visible) and validated outage intervals per split."""
    res = {}
    bit = spec.REL_BITS["reported_closed"]
    for split, (a, b) in spec.SPLITS.items():
        c = ((np.asarray(d.reliability[a:b]) >> bit) & 1).astype(np.int8)
        starts = ((c[1:] == 1) & (c[:-1] == 0)).sum() + (c[0] == 1).sum()
        iv = P.intervals[(P.intervals.start_idx >= a) & (P.intervals.start_idx < b)]
        res[split] = dict(reported_closure_episodes=int(starts), stations_with_reported_closure=int((c == 1).any(0).sum()),
                          **{f"validated_{k}": int(v) for k, v in iv.tier.value_counts().items()})
    return res


def ci_widths(out):
    from .uncertainty import bootstrap_mae, bootstrap_macro_f1
    o = np.load(out / "smoke_eval/origin_metrics.npz")
    res = {}
    for pi, pop in enumerate(POPULATIONS):
        r = bootstrap_mae(o["origins"], o["reg_departures"][:, 0, pi])
        c = bootstrap_macro_f1(o["origins"], o["cm_status"][:, 0, pi])
        res[pop] = dict(departures_h1=r, status_h1=c)
    return res


def figure_stats(d, out):
    """Train/validation target distributions, class shares, persistence by horizon (test outcomes not read)."""
    stats = {}
    bins = np.array([0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 1 << 15])
    for split in ("train", "validation"):
        a, b = spec.SPLITS[split]
        rng = np.random.default_rng(0)
        o = np.sort(rng.choice(np.arange(a, b - 12), 1500, replace=False))
        ftv = d.flow_time_valid
        win = np.stack([np.asarray(d.flows[t:t + 12], np.int32) for t in o])          # (n, 12, N, 2)
        cs = np.cumsum(win, 1)
        dist = {}
        for h in spec.HORIZONS:
            ok = np.array([ftv[t:t + h].all() for t in o])
            cum = cs[:, h - 1][ok]                                                     # (n, N, 2)
            binv = np.asarray(d.flows[o + h - 1])[ftv[o + h - 1]]
            dist[h] = dict(bin=[np.histogram(binv[..., c], bins)[0].tolist() for c in range(2)],
                           cum=[np.histogram(cum[..., c], bins)[0].tolist() for c in range(2)],
                           bin_mean=binv.mean((0, 1)).tolist(), cum_mean=cum.mean((0, 1)).tolist(),
                           bin_zero=(binv == 0).mean((0, 1)).tolist(), cum_zero=(cum == 0).mean((0, 1)).tolist())
        sc = np.asarray(d.status_class[a:b]); cv = np.asarray(d.cls_valid[a:b])
        share = [int(((sc == k) & cv).sum()) for k in range(3)]
        pers = {}
        for h in spec.HORIZONS:
            m = cv[:-h] & cv[h:]
            same = (sc[:-h] == sc[h:]) & m
            pers[h] = dict(overall=float(same.sum() / m.sum()),
                           by_class=[float(((sc[:-h] == k) & same).sum() / max(((sc[:-h] == k) & m).sum(), 1)) for k in range(3)])
        del sc, cv
        stats[split] = dict(hist_edges=bins.tolist(), flows=dist, class_counts=share, persistence=pers)
    (out / "target_stats.json").write_text(json.dumps(stats), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="work/UM-C0-003/cache")
    ap.add_argument("--out", default="evidence/UM-C0-003")
    ap.add_argument("--recount", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = ContractData(a.cache); P = Populations(a.cache, d)
    rep = dict(experiment_id="UM-C0-003", component="smoke", rss_after_open_mb=rss()[0])
    t1 = time.time()
    if (out / "population_sizes.csv").exists() and not a.recount:
        pop = pd.read_csv(out / "population_sizes.csv")
    else:
        pop = population_counts(d, P, out)
    rep["population_seconds"] = round(time.time() - t1, 1)
    rep["throughput"] = throughput(d)
    rep["trivial_eval"] = trivial_eval(d, P, out)
    rep["event_counts"] = event_counts(d, P)
    rep["trivial_bootstrap_ci_validation"] = ci_widths(out)
    t1 = time.time(); figure_stats(d, out); rep["figure_stats_seconds"] = round(time.time() - t1, 1)
    rep["rss_mb"], rep["peak_working_set_mb"] = rss()
    rep["elapsed_seconds"] = round(time.time() - t0, 1)
    (out / "smoke.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    print(pop[pop.flow_target != "cumulative"].to_string(index=False))
    print(json.dumps({k: v for k, v in rep.items() if k != "trivial_eval"}, indent=1, default=float))


if __name__ == "__main__":
    main()
