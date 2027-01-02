"""C6 building blocks: status-weakness diagnosis, persistence-aware status anchor, selective arrival/departure sharing with
gradient alignment, RASP-Net + accepted component, robustness scenarios.

Status diagnosis (no training): stored OOF probabilities of B02 (persistence), B09 and A1/A2/A3 on F1-F4 against the C3
targets: macro-F1 on all / transition / unchanged cells, per-class precision and recall, confusion by horizon, one-vs-rest ECE,
recall by transition type, and an exploratory chronological probe (earlier folds -> later fold) asking whether the stored A3
flow forecasts add status information beyond persistence (forecasts issued at the same origin: no target leakage).

Transition anchor (A3T): log P(class at t+h | class at t, station, h) from daily prefix counts of observed transitions whose
target instant lies before the origin's day (and before the fold end), hierarchically smoothed toward the network transition
matrix (a = 2). Unknown class at t -> the station's marginal target distribution. It replaces the profile anchor of the
independent C5 RASP status model; everything else (inputs, loss, protocol) is unchanged.

Sharing (A3S): one RASP flow model with a shared station embedding and local anomaly route, task-specific seasonal routes,
correction heads and anchors; loss = 0.5 x departures + 0.5 x arrivals (each the C3-normalised masked Poisson NLL); C3 protocol
(inner early stopping on the mean holdout loss, refit). Every SHARE['grad_every'] updates the cosine between the two task
gradients on the shared parameters is recorded (negative transfer diagnostic).
"""

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..architectures import config as AC
from ..architectures import features as FT
from ..architectures import models as M
from ..baselines.data import P0, targets
from ..baselines.train import _save, masked_loss, to_output
from ..contract import metrics as CM
from ..validation import strata as ST
from . import config as C
from .ledger import jdump

CLS = ("empty", "normal", "full")


# ------------------------------------------------------------------ status diagnosis
def _status_metrics(y, p, m):
    mm = m & (y >= 0)
    if not mm.any():
        return {}
    pred = p.argmax(-1)
    cm = CM.confusion(y, pred, mm)
    prec, rec, f1, sup = CM.per_class(cm)
    mf, _ = CM.macro_f1(cm)
    out = dict(n=int(mm.sum()), macro_f1=float(mf), balanced_accuracy=float(CM.balanced_accuracy(cm)))
    for c, nm in enumerate(CLS):
        out.update({f"precision_{nm}": float(prec[c]), f"recall_{nm}": float(rec[c]), f"support_{nm}": int(sup[c]),
                    f"ece_{nm}": float(CM.ece_ovr(y, p, mm, c))})
    out["confusion"] = cm.astype(int).tolist()
    return out


def status_diagnosis(cd, c3_root, c5_root, out_dir, folds=C.FOLDS, log=print):
    """Returns (rows DataFrame, trigger dict). Reads stored OOF only (no model training, no validation/test rows)."""
    from .artifacts import oof
    from ..baselines import store
    rows, conf = [], []
    for fold in folds:
        tf = Path(c3_root) / "targets" / f"{fold}_status.npz"
        if not tf.exists():
            continue
        t = np.load(tf, allow_pickle=False)
        shp = tuple(t["shape"].tolist())
        full = np.unpackbits(t["mask_full"])[:int(np.prod(shp))].reshape(shp).astype(bool)
        y = t["y"].astype(np.int64); o = t["origins"]
        trans = np.asarray(ST.transitions(cd, o), bool)
        c0 = np.asarray(cd.status_class[o])[:, None, :]
        for mid, root in (("B02", c3_root), ("B09", c3_root), ("A1", c5_root), ("A2", c5_root), ("A3", c5_root)):
            try:
                p = oof(root, mid, fold, "status")["values"].astype(np.float32)
            except FileNotFoundError:
                continue
            for hi, h in enumerate(C.H):
                for pop, mk in (("all", full[:, hi]), ("transition", full[:, hi] & trans[:, hi]), ("unchanged", full[:, hi] & ~trans[:, hi])):
                    r = _status_metrics(y[:, hi], p[:, hi], mk)
                    if r:
                        conf.append(dict(model=mid, fold=fold, horizon=h, population=pop, confusion=r.pop("confusion")))
                        rows.append(dict(model=mid, fold=fold, horizon=h, population=pop, **r))
                for a, b in ((0, 1), (1, 0), (1, 2), (2, 1)):
                    mk = full[:, hi] & (c0[:, 0] == a) & (y[:, hi] == b)
                    if mk.any():
                        pred = p[:, hi].argmax(-1)
                        rows.append(dict(model=mid, fold=fold, horizon=h, population=f"{CLS[a]}_to_{CLS[b]}", n=int(mk.sum()),
                                         recall_target=float((pred[mk] == b).mean())))
    df = pd.DataFrame(rows)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "status_diagnosis.csv", index=False)
    jdump(conf, out_dir / "status_confusions.json")
    trig = status_trigger(df)
    jdump(trig, out_dir / "status_trigger.json")
    log(f"C6-B diagnosis: {len(df)} rows; persistence-aware training {'TRIGGERED' if trig['train'] else 'not supported'} ({trig['reason']})")
    return df, trig


def status_trigger(df):
    """Pre-registered: train A3T only if B02 has the higher pooled macro-F1 than A3 at >= 2 horizons (all cells) AND A3 is
    below B02 on unchanged cells at those horizons (the neural model loses where the state persists)."""
    if df is None or not len(df) or "macro_f1" not in df:
        return dict(train=False, reason="diagnosis unavailable", horizons=[])
    g = df[df.population.isin(["all", "unchanged"])].groupby(["model", "population", "horizon"]).macro_f1.mean()
    hs = []
    for h in C.H:
        try:
            if g[("B02", "all", h)] > g[("A3", "all", h)] and g[("B02", "unchanged", h)] > g[("A3", "unchanged", h)]:
                hs.append(int(h))
        except KeyError:
            continue
    ok = len(hs) >= C.STATUS_TRIGGER["min_horizons_b02_better"]
    return dict(train=bool(ok), horizons=hs, reason=f"B02 above A3 (all and unchanged cells) at horizons {hs}")


def flow_info_probe(cd, c3_root, c5_root, folds=C.FOLDS, n_fit=200000, seed=0, device="cpu"):
    """Exploratory: multinomial logistic probes predicting the status class at t+h from (a) persistence one-hot, (b) (a) + stored
    A3 departures/arrivals forecasts for the same origin and horizon. Fitted on earlier folds, scored on the next fold."""
    from .artifacts import oof
    data = {}
    for fold in folds:
        try:
            s = oof(c3_root, "B02", fold, "status")
            d = oof(c5_root, "A3", fold, "departures")["values"]; a = oof(c5_root, "A3", fold, "arrivals")["values"]
        except FileNotFoundError:
            continue
        t = np.load(Path(c3_root) / "targets" / f"{fold}_status.npz", allow_pickle=False)
        shp = tuple(t["shape"].tolist())
        full = np.unpackbits(t["mask_full"])[:int(np.prod(shp))].reshape(shp).astype(bool)
        tf = np.load(Path(c3_root) / "targets" / f"{fold}_departures.npz", allow_pickle=False)
        if not np.array_equal(tf["origins"], t["origins"]):
            continue
        data[fold] = dict(pers=s["values"].astype(np.float32), dep=d.astype(np.float32), arr=a.astype(np.float32), y=t["y"].astype(np.int64), m=full)
    rows = []
    g = np.random.default_rng(seed)
    fl = [f for f in folds if f in data]
    for k in range(1, len(fl)):
        for hi, h in enumerate(C.H):
            def xy(fs, n=None):
                X0, X1, Y = [], [], []
                for f in fs:
                    D = data[f]
                    mk = D["m"][:, hi]
                    idx = np.flatnonzero(mk.ravel())
                    if n is not None and len(idx) > n:
                        idx = g.choice(idx, n, replace=False)
                    p = D["pers"][:, hi].reshape(-1, 3)[idx]
                    ex = np.stack([np.log1p(D["dep"][:, hi].ravel()[idx]), np.log1p(D["arr"][:, hi].ravel()[idx])], 1)
                    X0.append(np.log(np.clip(p, 1e-6, 1))); X1.append(ex); Y.append(D["y"][:, hi].ravel()[idx])
                X0, X1, Y = np.concatenate(X0), np.concatenate(X1), np.concatenate(Y)
                return X0, np.concatenate([X0, X1, X1 * X0[:, :1], X1 * X0[:, 2:3]], 1), Y
            a0, a1, ay = xy(fl[:k], n_fit)
            b0, b1, by = xy([fl[k]], n_fit)
            res = {}
            for nm, Xa, Xb in (("persistence", a0, b0), ("persistence+flow_forecasts", a1, b1)):
                W = _fit_mlogit(Xa, ay, device)
                pb = _predict_mlogit(W, Xb, device)
                res[nm] = _status_metrics(by[:, None], pb[:, None], np.ones((len(by), 1), bool))
            rows.append(dict(fold=fl[k], horizon=h, macro_f1_persistence=res["persistence"].get("macro_f1"),
                             macro_f1_with_flows=res["persistence+flow_forecasts"].get("macro_f1"), n=len(by)))
    return pd.DataFrame(rows)


def _fit_mlogit(X, y, device, steps=300, lr=0.1, l2=1e-4):
    X = torch.as_tensor(X, dtype=torch.float32, device=device); y = torch.as_tensor(y, device=device)
    mu, sd = X.mean(0), X.std(0).clamp(min=1e-6)
    Xs = torch.cat([(X - mu) / sd, torch.ones(len(X), 1, device=device)], 1)
    W = torch.zeros(Xs.shape[1], 3, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([W], lr=lr, max_iter=steps)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(Xs @ W, y) + l2 * (W[:-1] ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return (W.detach(), mu, sd)


def _predict_mlogit(Wt, X, device):
    W, mu, sd = Wt
    X = torch.as_tensor(X, dtype=torch.float32, device=device)
    Xs = torch.cat([(X - mu) / sd, torch.ones(len(X), 1, device=device)], 1)
    return torch.softmax(Xs @ W, -1).cpu().numpy()


# ------------------------------------------------------------------ transition anchor
class TransitionBank:
    A = 2.0

    def __init__(s, dd, end):
        X = dd.base.t
        T, N = dd.T, dd.N
        dev = dd.device
        cls = X["status_class"][P0:P0 + T].long()
        ok = (cls >= 0) & X["cls_valid"][P0:P0 + T].bool()
        D = math.ceil(T / 96)
        cnt = torch.zeros(D + 1, N, C.NH, 3, 3, dtype=torch.int32, device=dev)
        st = torch.arange(N, device=dev)
        for hi, h in enumerate(C.H):
            fr, to = cls[:-h], cls[h:]
            v = (ok[:-h] & ok[h:]).int()
            day = (torch.arange(h, T, device=dev) // 96) + 1                               # target instant r -> counted from day d+1
            idx = (fr.clamp(0, 2) * 3 + to.clamp(0, 2))                                     # (T-h, N)
            lin = (day[:, None] * N + st[None]) * 9 + idx
            daily = torch.zeros((D + 1) * N * 9, dtype=torch.int32, device=dev)
            daily.index_add_(0, lin.reshape(-1), v.reshape(-1))
            cnt[:, :, hi] = torch.cumsum(daily.reshape(D + 1, N, 9), 0, dtype=torch.int32).reshape(D + 1, N, 3, 3)
        s.cnt, s.end, s.cls = cnt, end, X["status_class"]

    def anchor(s, t, freeze):
        """(B, N, H, 3) log probabilities; counts from target instants < 96 * floor(min(t + 1, freeze) / 96)."""
        c = torch.minimum(t + 1, torch.as_tensor(freeze, device=t.device))
        d = (c // 96).clamp(max=s.cnt.shape[0] - 1)
        n = s.cnt[d].float()                                                                # (B, N, H, 3, 3)
        net = n.sum(1, keepdim=True)
        pn = (net + 1) / (net.sum(-1, keepdim=True) + 3)
        P = (n + s.A * pn) / (n.sum(-1, keepdim=True) + s.A)
        cur = s.cls[t + P0].long()                                                         # class at the origin instant (B, N)
        marg = P.mean(-2)                                                                  # unknown current class
        sel = torch.gather(P, 3, cur.clamp(0, 2)[:, :, None, None, None].expand(-1, -1, C.NH, 1, 3))[:, :, :, 0]
        out = torch.where((cur >= 0)[:, :, None, None], sel, marg)
        return torch.log(out.clamp(min=1e-4))


# ------------------------------------------------------------------ RASP + component (C6-A joint retraining)
class RASPPlus(M.RASPNet):
    """C5 RASP-Net flow model + one accepted component: a sparse graph (idx, w) through the C5 spatial route and/or a
    representation encoder whose delta is added to the score."""

    def __init__(s, cfg, task, N, graph=None, reps=None, th=None):
        super().__init__(cfg, task, N, graph)
        s.rep = None
        if reps:
            from .reps import RepBranch
            s.rep = RepBranch(reps, th or {})

    def forward(s, b):
        out = super().forward(b)
        if s.rep is not None:
            out = out + s.rep(None, None, b["z"], b["a"], b["cnt"]).float()
        return out


# ------------------------------------------------------------------ selective sharing (C6-C)
class RASPShared(nn.Module):
    def __init__(s, cfg, N):
        super().__init__()
        w, wl = cfg["width"], cfg["local"]
        s.emb = M.Embed(N)
        s.local = nn.Sequential(nn.Linear(AC.LOCAL_BINS * FT.N_LOC + FT.N_R + len(M.STATE_CH) + AC.EMB_DIM + M.N_CTX, wl), nn.GELU(),
                                nn.Linear(wl, wl), nn.GELU())
        mk = lambda: nn.ModuleDict(dict(season=nn.Sequential(nn.Linear(FT.N_R + FT.n_hb("departures") + AC.EMB_DIM + M.N_CTX + C.NH, w),
                                                             nn.GELU(), M.ResMLP(w)),
                                        season_out=M.small_init(nn.Linear(w, 1)), local_h=nn.Sequential(nn.Linear(wl + C.NH, wl), nn.GELU()),
                                        local_out=M.small_init(nn.Linear(wl, 1))))
        s.heads = nn.ModuleDict(dict(departures=mk(), arrivals=mk()))
        s.register_buffer("oh", torch.eye(C.NH), persistent=False)

    def shared_params(s):
        return list(s.emb.parameters()) + list(s.local.parameters())

    def forward(s, b, anchors):
        """b: C5 batch dict for departures (x, ctx, r, loc, q shared); anchors: task -> (hb, p0). Returns task -> (B, N, H, 1)."""
        B, N = b["q"].shape
        oh = s.oh[None, None].expand(B, N, C.NH, C.NH)
        e, ctx, r = s.emb(B), b["ctx"], b["r"]
        a = s.local(torch.cat([b["loc"].reshape(B, N, -1), r, b["x"][:, :, -1, M.STATE_CH], e, ctx], -1))
        out = {}
        for task, hd in s.heads.items():
            hb, p0 = anchors[task]
            zs = torch.cat([r[:, :, None].expand(B, N, C.NH, r.shape[-1]), hb, e[:, :, None].expand(B, N, C.NH, AC.EMB_DIM),
                            ctx[:, :, None].expand(B, N, C.NH, ctx.shape[-1]), oh], -1)
            d_s = hd["season_out"](hd["season"](zs))[..., 0]
            d_l = hd["local_out"](hd["local_h"](torch.cat([a[:, :, None].expand(B, N, C.NH, a.shape[-1]), oh.to(a.dtype)], -1)))[..., 0]
            out[task] = (M.inv_softplus(p0) + d_s.float() + b["q"][..., None] * d_l.float())[..., None]
        return out


def shared_batch(v, dd, banks, o, period, freeze):
    from .inputs import bank_features_st, c5_inputs_st
    b, yd, md = c5_inputs_st(v, dd, banks, o, period, "departures", freeze)
    ba = bank_features_st(v, dd, banks, o, "arrivals", freeze)
    ya, ma = targets(v, o, period[1], "arrivals")
    return b, {"departures": (b["hb"], b["p0"]), "arrivals": (ba["hb"], ba["p0"])}, {"departures": (yd, md), "arrivals": (ya, ma)}


def _grad_cos(model, losses):
    sp = model.shared_params()
    gs = []
    for L in losses:
        g = torch.autograd.grad(L, sp, retain_graph=True, allow_unused=True)
        gs.append(torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1) for x, p in zip(g, sp)]).float())
    return float(F.cosine_similarity(gs[0], gs[1], 0))


def train_shared(make, v, dd, banks, period, freeze, n_epochs, seed, ckdir, phase, holdout=None, patience=None, log=print, check=None,
                 max_steps=None):
    dev = v.flow_mean.device
    cuda = dev.type == "cuda"
    tr = AC.TRAIN
    torch.manual_seed(seed)
    model = make().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    ckdir = Path(ckdir); ckdir.mkdir(parents=True, exist_ok=True)
    last, bestp = ckdir / f"{phase}_last.pt", ckdir / f"{phase}_best.pt"
    hist, start, best_ep, best_val, cos = [], 0, 0, float("inf"), []
    if last.exists() and max_steps is None:
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        hist, start, best_ep, best_val, cos = ck["hist"], ck["epoch"], ck["best_epoch"], ck["best_val"], ck.get("cos", [])
        log(f"    resume {phase} from epoch {start}")
    a, b_ = period
    org = torch.arange(a, b_)
    E = tr["effective_batch"]
    w = C.SHARE["loss_weights"]
    for ep in range(start, n_epochs):
        if holdout is not None and patience is not None and ep - best_ep >= patience and ep > 0:
            break
        t0 = time.time()
        g = torch.Generator().manual_seed(int(seed) * 100003 + ep + (0 if phase.startswith("inner") else 50021))
        order = org[torch.randperm(len(org), generator=g)].to(dev)
        tot, steps = 0.0, 0
        model.train()
        for s in range(0, len(order), E):
            if max_steps is not None and steps >= max_steps:
                break
            o = order[s:s + E]
            bb, anc, ym = shared_batch(v, dd, banks, o, period, freeze)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=cuda):
                out = model(bb, anc)
            losses = []
            for task in C.FLOW_TASKS:
                y, m = ym[task]
                cnt = m.sum((0, 2)).float()
                losses.append(masked_loss(out[task], y, m, task, cnt))
            loss = w[0] * losses[0] + w[1] * losses[1]
            if steps % C.SHARE["grad_every"] == 0:
                cos.append(dict(phase=phase, epoch=ep + 1, step=steps, cosine=_grad_cos(model, losses)))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            scaler.step(opt); scaler.update()
            tot += float(loss.detach()); steps += 1
        tl = tot / max(steps, 1)
        if not math.isfinite(tl):
            raise FloatingPointError(f"non-finite shared training loss at epoch {ep + 1}")
        rec = dict(phase=phase, epoch=ep + 1, train_loss=tl, steps=steps, seconds=round(time.time() - t0, 2))
        if max_steps is not None:
            hist.append(rec)
            return model, hist, ep + 1, cos
        if holdout is not None:
            rec["holdout_loss"] = shared_holdout(model, v, dd, banks, holdout, b_)
            if rec["holdout_loss"] < best_val:
                best_val, best_ep = rec["holdout_loss"], ep + 1
                _save(dict(model=model.state_dict(), epoch=ep + 1), bestp)
        else:
            best_ep = ep + 1
        hist.append(rec)
        _save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), hist=hist, epoch=ep + 1,
                   best_epoch=best_ep, best_val=best_val, cos=cos), last)
        log(f"    {phase} epoch {ep + 1}: train {tl:.5f}" + (f", holdout {rec['holdout_loss']:.5f}" if holdout is not None else ""))
        if check is not None:
            check()
    return model, hist, best_ep, cos


@torch.no_grad()
def shared_holdout(model, v, dd, banks, holdout, freeze, mb=32):
    a, b_ = holdout
    dev = v.flow_mean.device
    S = {t: [0.0, 0.0] for t in C.FLOW_TASKS}
    model.eval()
    for s in range(a, b_, mb):
        o = torch.arange(s, min(b_, s + mb), device=dev)
        bb, anc, ym = shared_batch(v, dd, banks, o, holdout, freeze)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out = model(bb, anc)
        for task in C.FLOW_TASKS:
            y, m = ym[task]
            mu = F.softplus(out[task].float()[..., 0].permute(0, 2, 1)) + 1e-6
            S[task][0] += float(((mu - y * torch.log(mu)) * m).sum()); S[task][1] += float(m.sum())
    model.train()
    return float(np.mean([S[t][0] / max(S[t][1], 1) for t in C.FLOW_TASKS]))


@torch.no_grad()
def shared_predict(model, v, dd, banks, period, freeze, mb=32):
    a, b_ = period
    dev = v.flow_mean.device
    out = {t: ([], [], []) for t in C.FLOW_TASKS}
    model.eval()
    for s in range(a, b_, mb):
        o = torch.arange(s, min(b_, s + mb), device=dev)
        bb, anc, ym = shared_batch(v, dd, banks, o, period, freeze)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            pr = model(bb, anc)
        for t in C.FLOW_TASKS:
            out[t][0].append(to_output(pr[t], t).cpu().numpy()); out[t][1].append(ym[t][0].cpu().numpy()); out[t][2].append(ym[t][1].cpu().numpy())
    return {t: tuple(np.concatenate(x) for x in out[t]) for t in C.FLOW_TASKS}


# ------------------------------------------------------------------ robustness inference (C6-D)
@torch.no_grad()
def predict_corrupted(model, v, dd, banks, task, period, freeze, scenario, geo_comm, seed=0, mb=32, inp=None):
    """Frozen C5-family model under a simulated scenario. Targets always from the clean view."""
    from .inputs import c5_inputs_st, scenario_mask, stale_view
    a, b_ = period
    dev = v.flow_mean.device
    keep0, k = scenario_mask(scenario, torch.arange(1, device=dev), v.N, AC.LOOKBACK, geo_comm, seed)
    vs = stale_view(v, k)
    P, Y, Mk = [], [], []
    model.eval()
    for s in range(a, b_, mb):
        o = torch.arange(s, min(b_, s + mb), device=dev)
        keep = keep0.expand(len(o), -1, -1)
        bb, _, _ = (inp or c5_inputs_st)(vs, dd, banks, o, period, task, freeze, None if bool(keep.all()) else keep)
        y, m = targets(v, o, b_, task)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out = model(bb)
        P.append(to_output(out, task)); Y.append(y); Mk.append(m)
    return torch.cat(P), torch.cat(Y), torch.cat(Mk)
