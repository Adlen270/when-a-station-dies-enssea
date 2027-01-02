"""Stratified, streaming evaluation on the fixed populations (UM-C0-003).

Usage per split (identical for every model):
    ev = Evaluator(data, pops, split, horizons, tasks, train_mean)
    for batch in ds.batches(...): ev.add(batch, preds)      # preds: {'departures': [B,H,N], 'arrivals': [B,H,N], 'status': [B,H,N,3] probs}
    ev.save(out_dir)   # summary.json, station_metrics.csv, origin_metrics.npz (for paired / block-bootstrap comparisons)

Strata: all, activity quintile (static, training), freshness and condition at origin (input-safe), disruption proximity
(retrospective: any-tier affected / neighbour / other). Populations come only from populations.Populations.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from . import spec
from .populations import COND, FRESH, POPULATIONS, activity_quintile, origin_strata

FAMILIES = (("all", ("all",)), ("activity_q", tuple(f"q{i + 1}" for i in range(5))), ("freshness", FRESH),
            ("condition", COND), ("proximity", ("affected", "neighbor", "other")))
OFFSETS = np.cumsum([0] + [len(v) for _, v in FAMILIES])
S = int(OFFSETS[-1])
PER_STATION_POPS = ("full", "operational")


class Evaluator:
    def __init__(self, data, pops, split, horizons=spec.HORIZONS, tasks=("departures", "arrivals", "status"),
                 flow_target=spec.PRIMARY_FLOW_TARGET, origins=None, splits=None, activity=None):
        self.d, self.split, self.H, self.tasks = data, split, np.asarray(horizons), tasks
        a, b = (splits or spec.SPLITS)[split]
        self.origins = np.arange(a, b) if origins is None else np.asarray(origins)
        self.pos = {int(t): j for j, t in enumerate(self.origins)}
        self.masks = {task: pops.masks(split, task, horizons, flow_target, self.origins, splits) for task in tasks}
        self.fresh, self.cond = origin_strata(data, self.origins)
        self.act = activity if activity is not None else activity_quintile(pops.c)
        self.N, self.nH, self.nP = data.N, len(self.H), len(POPULATIONS)
        G = self.nP * self.nH * S
        self.acc = {t: (M.ClassificationAccumulator(G) if t == "status" else M.RegressionAccumulator(G)) for t in tasks}
        Gs = len(PER_STATION_POPS) * self.nH * self.N
        self.st_acc = {t: (M.ClassificationAccumulator(Gs, light=True) if t == "status" else M.RegressionAccumulator(Gs)) for t in tasks}
        nO = len(self.origins)
        nPo = len(POPULATIONS)                                                     # per-origin stats for every population
        self.o_reg = {t: np.zeros((nO, self.nH, nPo, 3)) for t in tasks if t != "status"}  # n, sae, sse
        self.o_cls = {t: np.zeros((nO, self.nH, nPo, 3, 3)) for t in tasks if t == "status"}
        self.o_ll = {t: np.zeros((nO, self.nH, nPo, 2)) for t in tasks if t == "status"}
        self.seen = np.zeros(nO, bool)

    def _strata(self, js, task):
        """list over families of (B, H, N) stratum group offsets for origin rows js."""
        B = len(js); shp = (B, self.nH, self.N)
        prox = np.full(shp, 2, np.int64)
        prox[self.masks[task]["dis_any_neighbor"][js]] = 1
        prox[self.masks[task]["dis_any_affected"][js]] = 0
        cols = [np.zeros(shp, np.int64), np.broadcast_to(self.act[None, None, :], shp),
                np.broadcast_to(self.fresh[js][:, None, :], shp), np.broadcast_to(self.cond[js][:, None, :], shp), prox]
        return [OFFSETS[f] + c.astype(np.int64) for f, c in enumerate(cols)]

    def add(self, batch, preds):
        js = np.array([self.pos[int(t)] for t in batch["origin"]])
        assert not self.seen[js].any() and len(set(js.tolist())) == len(js), "origin evaluated twice"
        self.seen[js] = True
        B = len(js); shp = (B, self.nH, self.N)
        hidx = np.broadcast_to(np.arange(self.nH)[None, :, None], shp)
        sidx = np.broadcast_to(np.arange(self.N)[None, None, :], shp)
        bidx = np.broadcast_to(np.arange(B)[:, None, None], shp)
        for task in self.tasks:
            y = batch[f"y_{task}"]
            p = preds[task]
            assert p.shape[:3] == shp, (task, p.shape, shp)
            strata = self._strata(js, task)
            for pi, pop in enumerate(POPULATIONS):
                m = self.masks[task][pop][js]
                if not m.any():
                    continue
                for sv in strata:
                    self.acc[task].add(y, p, m, (pi * self.nH + hidx) * S + sv)
                if pop in PER_STATION_POPS:
                    q = PER_STATION_POPS.index(pop)
                    self.st_acc[task].add(y, p, m, (q * self.nH + hidx) * self.N + sidx)
                q = pi
                go = (bidx * self.nH + hidx)[m]                    # origin-horizon cell id
                nO = B * self.nH
                if task == "status":
                    yy = y[m].astype(np.int64); pp = p[m]
                    cm = np.bincount(go * 9 + yy * 3 + pp.argmax(1), minlength=nO * 9).reshape(B, self.nH, 3, 3)
                    ll = np.bincount(go, -np.log(np.clip(pp[np.arange(len(yy)), yy], M.EPS_P, 1)), nO).reshape(B, self.nH)
                    self.o_cls[task][js, :, q] += cm
                    self.o_ll[task][js, :, q, 0] += np.bincount(go, None, nO).reshape(B, self.nH)
                    self.o_ll[task][js, :, q, 1] += ll
                else:
                    e = (p - y)[m].astype(np.float64)
                    self.o_reg[task][js, :, q, 0] += np.bincount(go, None, nO).reshape(B, self.nH)
                    self.o_reg[task][js, :, q, 1] += np.bincount(go, np.abs(e), nO).reshape(B, self.nH)
                    self.o_reg[task][js, :, q, 2] += np.bincount(go, e * e, nO).reshape(B, self.nH)

    def summary(self, train_mean=None):
        out = dict(split=self.split, horizons_steps=self.H.tolist(), origins_evaluated=int(self.seen.sum()),
                   origins_total=len(self.origins), populations=list(POPULATIONS), strata={k: list(v) for k, v in FAMILIES}, tasks={})
        for task in self.tasks:
            r = self.acc[task].result()
            rows = []
            for pi, pop in enumerate(POPULATIONS):
                for hj, h in enumerate(self.H):
                    for (fam, vals), off in zip(FAMILIES, OFFSETS[:-1]):
                        for vi, v in enumerate(vals):
                            g = (pi * self.nH + hj) * S + off + vi
                            if task == "status":
                                rec = {k: v2 for k, v2 in r[g].items()}
                            else:
                                rec = {k: float(r[k][g]) for k in r}
                            rows.append(dict(population=pop, horizon=int(h), family=fam, stratum=v, **rec))
            if task != "status" and train_mean is not None:
                rs = self.st_acc[task].result()
                ch = spec.FLOW_CHANNELS.index(task)
                for q, pop in enumerate(PER_STATION_POPS):
                    for hj, h in enumerate(self.H):
                        sl = slice((q * self.nH + hj) * self.N, (q * self.nH + hj + 1) * self.N)
                        n, mae_i = rs["n"][sl], rs["mae"][sl]
                        ok = (n > 0) & (train_mean[:, ch] >= 0.01)
                        rows.append(dict(population=pop, horizon=int(h), family="station_macro", stratum="nmae",
                                         n=int(ok.sum()), station_macro_nmae=float(np.mean(mae_i[ok] / train_mean[ok, ch])) if ok.any() else np.nan))
            out["tasks"][task] = rows
        return out

    def save(self, out_dir, train_mean=None):
        o = Path(out_dir); o.mkdir(parents=True, exist_ok=True)
        (o / "summary.json").write_text(json.dumps(self.summary(train_mean), default=float), encoding="utf-8")
        recs = []
        for task in self.tasks:
            r = self.st_acc[task].result()
            for q, pop in enumerate(PER_STATION_POPS):
                for hj, h in enumerate(self.H):
                    for i in range(self.N):
                        g = (q * self.nH + hj) * self.N + i
                        if task == "status":
                            x = r[g]; recs.append(dict(task=task, population=pop, horizon=int(h), node=i, n=x["n"],
                                                       macro_f1=x["macro_f1"], log_loss=x["log_loss"]))
                        else:
                            recs.append(dict(task=task, population=pop, horizon=int(h), node=i, n=r["n"][g], mae=r["mae"][g], rmse=r["rmse"][g]))
        pd.DataFrame(recs).to_csv(o / "station_metrics.csv", index=False)
        np.savez_compressed(o / "origin_metrics.npz", origins=self.origins, **{f"reg_{k}": v for k, v in self.o_reg.items()},
                            **{f"cm_{k}": v for k, v in self.o_cls.items()}, **{f"ll_{k}": v for k, v in self.o_ll.items()})
