"""UM-C4-D: multi-task structure (departures, arrivals, status).

1. Conditional residual dependence of B09 errors after removing common factors (origin-wide network factor and station factor).
2. Shared-encoder gradient pilot (F1 inner-training window only): B09-sized GRU encoder shared by three heads, the existing masked
   Poisson / CE losses with FIXED training-only scaling (1 / initial loss of each task on 4 training batches).
   Every `pilot_probe_every` steps on separate training batches: per-task gradient norms on the shared parameters, pairwise cosine
   (all shared parameters and per layer), conflict frequency (cos < 0), and Fifty et al. (2021) lookahead affinity
   Z(i->j) = 1 - L_j(theta - lr g_i) / L_j(theta) on another batch.
3. Standley-style short transfer check: shared vs single-task encoders, identical seeds, batches and steps; inner-holdout loss.
   Optimisation interference (negative cosine) is reported separately from negative transfer (shared worse than single).
Short pilot: conclusions are about early-training compatibility, not about converged models.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ..baselines import config as BC
from ..baselines.nets import GRUEnc, Head
from ..baselines.data import N_X
from ..baselines.train import masked_loss
from . import common as U
from . import config as C
from . import engine as EN

TASKS = ("departures", "arrivals", "status")


class Shared(nn.Module):
    def __init__(s, hid=64, tasks=TASKS):
        super().__init__()
        s.enc = GRUEnc(N_X, hid)
        s.heads = nn.ModuleDict({t: Head(hid, 3 if t == "status" else 1) for t in tasks})

    def forward(s, x, ctxs):
        h = s.enc(x)
        return {t: s.heads[t](h, ctxs[t]) for t in ctxs}


def batch(v, o, period, tasks):
    out = {}
    for t in tasks:
        x, cx, y, m = EN.inputs_hooked(v, o, 96, period, t)
        out[t] = (x, cx, y, m)
    return out


def losses(model, b, amp=True):
    x = next(iter(b.values()))[0]
    dev = x.device
    with torch.autocast(dev.type, dtype=torch.float16, enabled=amp and dev.type == "cuda"):
        out = model(x, {t: v[1] for t, v in b.items()})
    return {t: masked_loss(out[t], b[t][2], b[t][3], t) for t in b}


def grads(model, L, params):
    return [torch.autograd.grad(L, params, retain_graph=True, allow_unused=True)]


def flat(gs, params):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)]).float()


def pilot(ctx, fold="F1"):
    S = ctx.S
    R = ctx.R
    E = R.folds[fold]["train"][1]
    ie = E - BC.INNER_STEPS
    v = R.dd.view(R.fold_state(ie))
    period = (0, ie)
    dev = v.device
    g = torch.Generator().manual_seed(S["seed"])
    lo = 4 * 672 + 96
    bs = S.get("pilot_batch", 8)
    draw = lambda: torch.randint(lo, ie - 13, (bs,), generator=g).to(dev)
    torch.manual_seed(S["seed"])
    model = Shared().to(dev)
    with torch.no_grad():
        init = {t: [] for t in TASKS}
        for _ in range(4):
            for t, l_ in losses(model, batch(v, draw(), period, TASKS)).items():
                init[t].append(float(l_))
    scale = {t: 1 / max(np.mean(init[t]), 1e-6) for t in TASKS}
    shared = list(model.enc.parameters())
    names = [n for n, _ in model.enc.named_parameters()]
    opt = torch.optim.Adam(model.parameters(), lr=BC.TRAIN["lr"])
    rec, aff, layer = [], [], []
    seq = [draw() for _ in range(S["pilot_steps"])]
    for step, o in enumerate(seq):
        if step % S["pilot_probe_every"] == 0 or step == len(seq) - 1:
            bp = batch(v, draw(), period, TASKS)
            Lp = losses(model, bp)
            G = {t: torch.autograd.grad(Lp[t] * scale[t], shared, retain_graph=True, allow_unused=True) for t in TASKS}
            Fg = {t: flat(G[t], shared) for t in TASKS}
            r = dict(step=step, **{f"loss_{t}": float(Lp[t]) for t in TASKS}, **{f"gnorm_{t}": float(Fg[t].norm()) for t in TASKS})
            for i, a in enumerate(TASKS):
                for c in TASKS[i + 1:]:
                    r[f"cos_{a}_{c}"] = float(torch.nn.functional.cosine_similarity(Fg[a], Fg[c], 0))
                    for n, ga, gc in zip(names, G[a], G[c]):
                        if ga is not None and gc is not None:
                            layer.append(dict(step=step, pair=f"{a}-{c}", layer=n, cos=float(torch.nn.functional.cosine_similarity(ga.reshape(-1).float(), gc.reshape(-1).float(), 0))))
            rec.append(r)
            # lookahead affinity on another batch
            bq = batch(v, draw(), period, TASKS)
            with torch.no_grad():
                base = {t: float(l_) for t, l_ in losses(model, bq).items()}
                lr_look = BC.TRAIN["lr"] * 10
                for i in TASKS:
                    bk = [p.detach().clone() for p in shared]
                    for p, gi in zip(shared, G[i]):
                        if gi is not None:
                            p -= lr_look * gi / scale[i]
                    after = {t: float(l_) for t, l_ in losses(model, bq).items()}
                    for p, q in zip(shared, bk):
                        p.copy_(q)
                    for j in TASKS:
                        aff.append(dict(step=step, source=i, target=j, affinity=1 - after[j] / base[j]))
            del Lp, G, Fg, bp, bq
        L = losses(model, batch(v, o, period, TASKS))                    # built after the probe (probe edits parameters in place)
        opt.zero_grad(set_to_none=True)
        tot = sum(L[t] * scale[t] for t in TASKS)
        tot.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), BC.TRAIN["grad_clip"])
        opt.step()
        ctx.budget.check("D/pilot")
    # Standley-style transfer check
    hold = torch.arange(ie, E - 13, max((E - 13 - ie) // 48, 1), device=dev)[:48]
    vh = v

    def hold_loss(m_, tasks):
        out = {t: [] for t in tasks}
        with torch.no_grad():
            for s in range(0, len(hold), bs):
                for t, l_ in losses(m_, batch(vh, hold[s:s + bs], (ie, E), tasks)).items():
                    out[t].append(float(l_))
        return {t: float(np.mean(x)) for t, x in out.items()}
    tr = [dict(model="shared", **hold_loss(model, TASKS))]
    for t in TASKS:
        torch.manual_seed(S["seed"])
        m1 = Shared(tasks=(t,)).to(dev)
        o1 = torch.optim.Adam(m1.parameters(), lr=BC.TRAIN["lr"])
        for o in seq:
            Lx = losses(m1, batch(v, o, period, (t,)))[t]
            o1.zero_grad(set_to_none=True); Lx.backward()
            torch.nn.utils.clip_grad_norm_(m1.parameters(), BC.TRAIN["grad_clip"]); o1.step()
        tr.append(dict(model=f"single_{t}", **hold_loss(m1, (t,))))
        ctx.budget.check("D/single")
        del m1
    return pd.DataFrame(rec), pd.DataFrame(aff), pd.DataFrame(layer), pd.DataFrame(tr), scale


def residual_dependence(ctx):
    rows = []
    for fold in ctx.S["folds"]:
        kd = ctx.load(fold, "departures", ("B05", "B09")); ka = None
        if kd is None or "B09" not in kd["preds"]:
            continue
        ed = {m_: np.where(kd["masks"]["full"], kd["preds"][m_] - kd["y"], np.nan) for m_ in kd["preds"]}
        md = kd["masks"]["full"]
        ka = ctx.load(fold, "arrivals", ("B05", "B09"))
        if ka is None or not np.array_equal(ka["origins"], kd["origins"]):
            continue
        for m_ in ("B05", "B09"):
            if m_ not in ka["preds"]:
                continue
            ea = np.where(ka["masks"]["full"], ka["preds"][m_] - ka["y"], np.nan)
            for hi, h in enumerate(C.H):
                x, y = ed[m_][:, hi], ea[:, hi]
                ok = np.isfinite(x) & np.isfinite(y)
                raw = np.corrcoef(x[ok], y[ok])[0, 1]
                xr = x - np.nanmean(x, 1, keepdims=True); yr = y - np.nanmean(y, 1, keepdims=True)            # network (origin) factor
                xr = xr - np.nanmean(xr, 0, keepdims=True); yr = yr - np.nanmean(yr, 0, keepdims=True)        # station factor
                part = np.corrcoef(xr[ok], yr[ok])[0, 1]
                rows.append(dict(fold=fold, model=m_, horizon=h, raw_corr=float(raw), corr_after_common_factors=float(part)))
        ctx.free()
    return pd.DataFrame(rows)


def run(ctx):
    io = U.IO(ctx.out, "D")
    S = ctx.S
    findings, figs = [], []
    RD = io.table("conditional_residual_dependence", residual_dependence(ctx))
    ctx.budget.check("D/pilot-start")
    rec, aff, layer, tr, scale = pilot(ctx, S["discovery_fold"])
    io.table("gradient_pilot", rec); io.table("lookahead_affinity", aff); io.table("layer_cosine", layer); io.table("transfer_check", tr)
    io.json("loss_scaling", scale)
    if len(RD):
        b = RD[RD.model == "B09"]
        findings.append(U.finding("C4-D1", "D", "Departure and arrival errors share variation beyond common demand factors",
                                  f"B09 residual corr raw {b.raw_corr.mean():.3f}, after removing network and station factors {b.corr_after_common_factors.mean():.3f}",
                                  f"{b.corr_after_common_factors.mean():.3f}", "all folds", "descriptive", f"{b.fold.nunique()} folds",
                                  "shared exogenous shocks (weather, events)", "shared encoder with task-specific heads", "separate models", "none",
                                  "motivates sharing; see D2/D3", "descriptive"))
    if len(rec):
        cc = [c for c in rec.columns if c.startswith("cos_")]
        conf = {c[4:]: float((rec[c] < 0).mean()) for c in cc}
        A = aff.groupby(["source", "target"]).affinity.mean().unstack()
        findings.append(U.finding("C4-D2", "D", "Gradient compatibility of the three tasks on a shared encoder (pilot)",
                                  f"mean cosine {_r(rec[cc].mean().to_dict())}; conflict frequency {_r(conf)}; lookahead affinity {_r(A.stack().to_dict())}",
                                  f"min mean cosine {rec[cc].mean().min():.3f}", f"F1 inner window, {S['pilot_steps']} steps",
                                  f"{len(rec)} probe points", "single fold, seed 0 (exploratory)", "early-training dynamics only",
                                  "shared encoder (+ gradient surgery only if conflict is frequent)", "single-task encoders", "minutes",
                                  "requires matched C5 confirmation", "requires_C5_confirmation"))
    if len(tr):
        sh = tr[tr.model == "shared"].iloc[0]
        nt = {t: float(sh[t] / tr[tr.model == f"single_{t}"].iloc[0][t] - 1) for t in TASKS if f"single_{t}" in set(tr.model)}
        findings.append(U.finding("C4-D3", "D", "Negative transfer check: shared vs single-task encoders (short pilot)",
                                  f"inner-holdout loss ratio shared/single - 1: {_r(nt)} (negative = sharing helps)", "descriptive",
                                  "48 inner-holdout origins", "no CI", "single fold", "very short training; loss scaling fixed",
                                  "task grouping decision", "single-task", "minutes", "requires matched C5 confirmation", "requires_C5_confirmation"))
        plt = U.plt()
        fig, axs = plt.subplots(1, 2, figsize=(7.5, 3))
        A = aff.groupby(["source", "target"]).affinity.mean().unstack().reindex(index=TASKS, columns=TASKS)
        lim = np.nanmax(np.abs(A.values)) or 1e-3
        im = axs[0].imshow(A.values, cmap="RdBu", vmin=-lim, vmax=lim); axs[0].grid(False)
        for i in range(3):
            for j in range(3):
                axs[0].text(j, i, f"{A.values[i, j]:.4f}", ha="center", va="center", fontsize=6.5)
        axs[0].set_xticks(range(3)); axs[0].set_xticklabels(TASKS, fontsize=7); axs[0].set_yticks(range(3)); axs[0].set_yticklabels(TASKS, fontsize=7)
        axs[0].set_xlabel("target task j"); axs[0].set_ylabel("lookahead on task i"); fig.colorbar(im, ax=axs[0], shrink=0.8)
        for c in [c for c in rec.columns if c.startswith("cos_")]:
            axs[1].plot(rec.step, rec[c], marker="o", ms=3, label=c[4:].replace("_", " vs "))
        axs[1].axhline(0, color="#888", lw=0.6); axs[1].set_xlabel("pilot step"); axs[1].set_ylabel("gradient cosine (shared encoder)"); axs[1].legend(fontsize=6)
        figs.append(io.fig(fig, "D_task_affinity", f"F1 inner-training pilot ({S['pilot_steps']} Adam steps, batch {S.get('pilot_batch', 8)} origins x 1200 "
                           "stations). Left: Fifty et al. lookahead affinity (positive = step on i lowers loss j). Right: conflict = cosine < 0."))
    return findings, figs


def _r(d):
    return {str(k): round(float(v), 4) for k, v in d.items()}
