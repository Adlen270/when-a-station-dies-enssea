"""UM-C46-A: efficient conditional expert fusion of existing C3 OOF forecasts (no retraining).

Schedule (chronological): fit on F1 -> evaluate F2; F1-F2 -> F3; F1-F3 -> F4. Everything that is fitted (strongest-model choice,
blend weights, gate parameters, disagreement terciles) uses earlier folds only; every condition code of a cell is computed with
its own fold's features (profile and thresholds from [0, E_fold)), i.e. only with information available at that cell's origin.
Gate training uses a deterministic stratified sample (C.SETTINGS gate_fit_cells, identical cells for every fitted blend);
evaluation uses the ENTIRE eligible population of the evaluated outer month. The oracle is descriptive and non-deployable.
"""

import time

import numpy as np
import pandas as pd
import torch

from ..conditional import cells as CE
from ..conditional import stats as ST
from ..diagnostics import common as DU
from ..validation import compare as CP
from . import common as CM_
from . import config as C

LEVELS = {"tod_block": 6, "daytype": 3, "activity_q": 5, "recent_dev": 3, "volatility_t": 3, "age_bin": 4, "avail": 2, "disagreement_t": 3}
P_A = C.PREREG["A"]
STATE, CAL = P_A["state_vars"], P_A["calendar_vars"]


class Cells:
    """One (fold, task): verified OOF predictions of the constituents, targets, masks and origin-observable condition codes."""

    def __init__(s, ctx, fold, task):
        s.task, s.fold = task, fold
        s.models = P_A["constituents"][task]
        s.k = ctx.load(fold, task, s.models)
        s.ok = s.k is not None and all(m in s.k["preds"] for m in s.models)
        if not s.ok:
            return
        s.a, s.b, s.nd = ctx.month(fold)
        s.origins = np.asarray(s.k["origins"])
        codes, _ = CE.condition_codes(ctx, fold, task, s.origins, ctx.features(fold, task))
        s.codes = {v: np.asarray(codes[v]) for v in STATE if v != "disagreement_t"}
        s.day = ((s.origins - s.a) // 96).astype(np.int64)

    def valid(s, hi):
        m = np.asarray(s.k["masks"]["full"][:, hi]).astype(bool)
        return m & (np.asarray(s.k["y"][:, hi]) >= 0) if s.task == "status" else m

    def flat(s, hi, sel=None):
        """Flattened eligible cells: rows/cols, P (R, K[, 3]), y (R,), raw disagreement (R,)."""
        r, c = np.nonzero(s.valid(hi))
        if sel is not None:
            r, c = r[sel], c[sel]
        P = np.stack([np.asarray(s.k["preds"][m][:, hi])[r, c] for m in s.models], 1).astype(np.float32)
        y = np.asarray(s.k["y"][:, hi])[r, c]
        return r, c, P, y, disagreement(s.task, P, s.models)


def disagreement(task, P, models):
    i5, i9 = models.index("B05"), models.index("B09")
    if task == "status":
        return 0.5 * np.abs(P[:, i5] - P[:, i9]).sum(-1)
    return np.abs(P[:, i5] - P[:, i9]) / (0.5 * (P[:, i5] + P[:, i9]) + 0.25)


def codes_for(cl, r, c, dis, cuts, vars_):
    cols = []
    for v in vars_:
        cols.append(np.searchsorted(cuts, dis, side="right") if v == "disagreement_t" else cl.codes[v][r, c])
    return np.stack(cols, 1).astype(np.int64) if cols else np.zeros((len(r), 0), np.int64)


def stratified_sample(cells, hi, n, seed):
    """Deterministic: equal share per earlier fold, equal share per time-of-day block within the fold (eligible cells only)."""
    rng = np.random.default_rng(seed)
    out = []
    per_fold = n // len(cells)
    for cl in cells:
        r, c = np.nonzero(cl.valid(hi))
        tod = cl.codes["tod_block"][r, c]
        idx = []
        blocks = [np.flatnonzero(tod == b) for b in range(LEVELS["tod_block"])]
        blocks = [b for b in blocks if len(b)]
        q = per_fold // max(len(blocks), 1)
        for b in blocks:
            idx.append(rng.choice(b, size=min(q, len(b)), replace=False))
        out.append(np.sort(np.concatenate(idx)) if idx else np.zeros(0, np.int64))
    return out


def simplex_grid(K, step):
    n = int(round(1 / step))
    if K == 2:
        a = np.arange(n + 1) / n
        return np.stack([a, 1 - a], 1)
    pts = [(i / n, j / n, (n - i - j) / n) for i in range(n + 1) for j in range(n + 1 - i)]
    return np.asarray(pts)


@torch.no_grad()
def fit_convex(P, y, task, dev, step=None):
    """Exact horizon-specific convex blend: grid search over the weight simplex (step 0.01 for 2 models, 0.05 for 3) on the
    fit sample. Flows: MAE; status: mixture log loss. Returns a gate dict (no condition variables)."""
    K = P.shape[1]
    Wg = torch.as_tensor(simplex_grid(K, step or (0.01 if K == 2 else 0.05)), dtype=torch.float32, device=dev)
    Pt = torch.as_tensor(P, device=dev)
    yt = torch.as_tensor(y.astype(np.int64 if task == "status" else np.float32), device=dev)
    loss = torch.zeros(len(Wg), dtype=torch.float64, device=dev)
    ch = max(1_000, 8_000_000 // (len(Wg) * (3 if task == "status" else 1)))        # bounded intermediate (grid x chunk x classes)
    for s0 in range(0, len(Pt), ch):
        p, t = Pt[s0:s0 + ch], yt[s0:s0 + ch]
        if task == "status":
            mix = torch.einsum("gk,nkc->gnc", Wg, p)
            loss += -torch.log(mix.gather(2, t[None, :, None].expand(len(Wg), -1, 1))[..., 0].clamp(min=1e-7)).double().sum(1)
        else:
            loss += (Wg @ p.T - t[None]).abs().double().sum(1)
    w = Wg[int(loss.argmin())]
    return dict(theta=torch.zeros(0, K, device=dev), bias=torch.log(w.clamp(min=1e-6)), offs=np.zeros(1, np.int64), vars=(),
                loss=float(loss.min() / len(Pt)), weights=w.cpu().numpy())


def fit_gate(Z, P, y, task, vars_, S, dev, init=None):
    """Softmax weights over constituents: bias (+ one embedding per condition level, summed). Flows: L1; status: mixture log loss.
    The bias starts at the horizon-convex solution (init), so the conditional gate nests the unconditional blend."""
    K = P.shape[1]
    offs = np.cumsum([0] + [LEVELS[v] for v in vars_])
    Zt = torch.as_tensor(Z + offs[:-1], device=dev)
    Pt = torch.as_tensor(P, device=dev)
    yt = torch.as_tensor(y.astype(np.int64 if task == "status" else np.float32), device=dev)
    theta = torch.zeros(int(offs[-1]), K, device=dev, requires_grad=True)
    bias = (init.clone().float() if init is not None else torch.zeros(K, device=dev)).requires_grad_(True)
    opt = torch.optim.Adam([theta, bias], lr=S["gate_lr"])
    for _ in range(S["gate_steps"]):
        lg = bias + (theta[Zt].sum(1) if len(vars_) else 0)
        w = torch.softmax(lg, -1) if len(vars_) else torch.softmax(lg, -1).expand(len(yt), K)
        if task == "status":
            loss = -torch.log((w[..., None] * Pt).sum(1).gather(1, yt[:, None])[:, 0].clamp(min=1e-7)).mean()
        else:
            loss = ((w * Pt).sum(1) - yt).abs().mean()
        loss = loss + S["gate_ridge"] * (theta ** 2).sum() / max(len(vars_), 1)
        opt.zero_grad(); loss.backward(); opt.step()
    return dict(theta=theta.detach(), bias=bias.detach(), offs=offs, vars=tuple(vars_), loss=float(loss.detach()))


@torch.no_grad()
def apply_gate(G, Z, P, dev, chunk=1_000_000):
    outs, ws = [], []
    for s0 in range(0, len(P), chunk):
        Pt = torch.as_tensor(P[s0:s0 + chunk], device=dev)
        if len(G["vars"]):
            Zt = torch.as_tensor(Z[s0:s0 + chunk] + G["offs"][:-1], device=dev)
            w = torch.softmax(G["theta"][Zt].sum(1) + G["bias"], -1)
        else:
            w = torch.softmax(G["bias"], -1).expand(len(Pt), -1)
        outs.append(((w[..., None] * Pt).sum(1) if Pt.dim() == 3 else (w * Pt).sum(1)).cpu().numpy())
        ws.append(w.cpu().numpy())
    return np.concatenate(outs), np.concatenate(ws)


def day_stats(task, pred, y, day, nd, dev):
    one = torch.ones(len(y), 1, dtype=torch.bool, device=dev)
    if task == "status":
        return ST.cls_stats_t(torch.as_tensor(y[:, None], device=dev), torch.as_tensor(pred[:, None], device=dev), one,
                              torch.as_tensor(day, device=dev), nd)
    return ST.reg_stats_t(torch.as_tensor(y[:, None], device=dev), torch.as_tensor(pred[:, None], device=dev), one,
                          torch.as_tensor(day, device=dev), nd)


def primary(task, st):
    """Lower-is-better selection score from summed sufficient statistics (MAE for flows, -macro-F1 for status)."""
    s = st.sum(0)
    return -float(CP.cls_metrics(s)["macro_f1"]) if task == "status" else float(s[1] / max(s[0], 1))


def cell_score(task, pred, y):
    if task == "status":
        return -np.log(np.clip(pred[np.arange(len(y)), y.astype(np.int64)], 1e-7, 1))
    return np.abs(pred - y)


def oracle(task, P, y):
    e = np.stack([cell_score(task, P[:, i], y) for i in range(P.shape[1])], 1)
    return P[np.arange(len(y)), e.argmin(1)]


def run_task(ctx, task, rec, dev, t_start):
    """Returns False if the profiling gate stopped the investigation."""
    S = ctx.S
    folds = list(S["folds"])
    tc = time.time()
    cells = {}
    for f in folds:
        cl = Cells(ctx, f, task)
        if cl.ok:
            cells[f] = cl
        else:
            rec["info"].append(dict(task=task, kind="missing_constituents", value=f, detail=f"constituents {P_A['constituents'][task]}"))
    t_cells = (time.time() - tc) / max(len(folds), 1)
    avail = [f for f in folds if f in cells]
    models = P_A["constituents"][task]
    for kf, fold in enumerate(folds):
        if fold not in cells:
            continue
        earlier = [f for f in folds[:kf] if f in cells]
        if not earlier:
            rec["info"].append(dict(task=task, kind="missing_comparison", value=fold, detail="no earlier OOF fold (first fold)"))
            continue
        ev = cells[fold]
        for hi, h in enumerate(C.H):
            ctx.budget.check(f"A/{task}/{fold}/h{h}")
            t0 = time.time()
            # ---- everything fitted from earlier folds only
            fl = {f: cells[f].flat(hi) for f in earlier}                     # full eligible earlier-fold cells (nonzero order)
            dsample = np.concatenate([fl[f][4][::50] for f in earlier])
            cuts = np.quantile(dsample, [1 / 3, 2 / 3]) if len(dsample) else np.array([0.0, 0.0])
            sel = stratified_sample([cells[f] for f in earlier], hi, S["gate_fit_cells"], seed=1000 * C.FOLDS.index(fold) + 10 * hi + len(task))
            parts = [tuple(x[s_] for x in fl[f]) for f, s_ in zip(earlier, sel)]
            Pf = np.concatenate([p[2] for p in parts]); yf = np.concatenate([p[3] for p in parts])
            Zs = {name: np.concatenate([codes_for(cells[f], p[0], p[1], p[4], cuts, vs) for f, p in zip(earlier, parts)])
                  for name, vs in (("horizon_convex", ()), ("calendar", CAL), ("state", STATE))}
            # strongest constituent on the FULL earlier population
            esc = {}
            for i, m in enumerate(models):
                st = sum(day_stats(task, fl[f][2][:, i], fl[f][3], np.zeros(len(fl[f][3]), np.int64), 1, dev) for f in earlier)
                esc[m] = primary(task, st)
            del fl
            best = min(esc, key=esc.get)
            gates = {}
            tfit = time.time()
            gates["horizon_convex"] = fit_convex(Pf, yf, task, dev)
            for name in ("calendar", "state"):
                gates[name] = fit_gate(Zs[name], Pf, yf, task, CAL if name == "calendar" else STATE, S, dev,
                                       init=gates["horizon_convex"]["bias"])
            tfit = time.time() - tfit
            rec["info"].append(dict(task=task, kind="fit", value=f"{fold} h{h}", detail=f"strongest {best}; earlier {','.join(earlier)}; "
                                    f"sample {len(yf)} cells; disagreement cuts {np.round(cuts, 4).tolist()}"))
            for name, G in gates.items():
                wb = torch.softmax(G["bias"], -1).cpu().numpy()
                rec["weights"].append(dict(task=task, fold=fold, horizon=h, method=name, kind="bias_weights",
                                           **{f"w_{m}": float(wb[i]) for i, m in enumerate(models)}, train_loss=G["loss"]))
            # ---- evaluation on the entire eligible population of the evaluated month
            te = time.time()
            r, c, P, y, dis = ev.flat(hi)
            day = ev.day[r]
            preds = {"strongest": P[:, models.index(best)], "equal": P.mean(1), "oracle_nondeployable": oracle(task, P, y)}
            W = {}
            for name, G in gates.items():
                vs = G["vars"]
                preds[name], W[name] = apply_gate(G, codes_for(ev, r, c, dis, cuts, vs), P, dev)
            for i, m in enumerate(models):
                preds[f"const_{m}"] = P[:, i]
            for name, p in preds.items():
                rec["stats"][(task, h, name)][fold] = day_stats(task, p, y, day, ev.nd, dev)
            te = time.time() - te
            # ---- conditional weights, subgroup diagnostics
            Zst = codes_for(ev, r, c, dis, cuts, STATE)
            ws = W["state"]
            hist = np.histogram(ws[:, models.index("B09")], bins=20, range=(0, 1))[0]
            rec["weights"].append(dict(task=task, fold=fold, horizon=h, method="state", kind="B09_weight_histogram",
                                       detail=",".join(map(str, hist.tolist()))))
            for vi, v in enumerate(STATE):
                lv = Zst[:, vi]
                cnt = np.bincount(lv, minlength=LEVELS[v])
                for i, m in enumerate(models):
                    sw = np.bincount(lv, ws[:, i], LEVELS[v])
                    for L in range(LEVELS[v]):
                        if cnt[L]:
                            rec["wcond"].append(dict(task=task, fold=fold, horizon=h, variable=v, level=L, model=m, mean_weight=sw[L] / cnt[L], n=int(cnt[L])))
                for name in ("strongest", "equal", "horizon_convex", "calendar", "state", *[f"const_{m}" for m in models]):
                    sc = np.bincount(lv, cell_score(task, preds[name], y), LEVELS[v])
                    for L in range(LEVELS[v]):
                        if cnt[L]:
                            rec["cond"].append(dict(task=task, fold=fold, horizon=h, variable=v, level=L, method=name, score=sc[L] / cnt[L], n=int(cnt[L])))
            unit = time.time() - t0
            rec["cost"].append(dict(task=task, fold=fold, horizon=h, fit_seconds=round(tfit, 2), eval_seconds=round(te, 2),
                                    unit_seconds=round(unit, 2), eval_cells=int(len(y)), fit_cells=int(len(yf))))
            ctx.log(f"    A {task} {fold} h{h}: strongest {best}; fit {tfit:.1f} s, eval {te:.1f} s on {len(y)} cells")
            if not rec.get("profiled"):
                rec["profiled"] = True
                n_units = sum(len([f for f in avail[1:]]) * len(C.H) * (2 if t == "status" else 1) for t in C.FLOW + ("status",)) - 1
                n_cells = 3 * len(folds) - len(folds)                          # remaining (fold, task) cell builds
                secs = unit + t_cells * n_cells / max(n_units, 1)
                from .runner import project_or_stop
                if not project_or_stop(ctx, "A", secs, n_units, "fit + full evaluation"):
                    return False
    return True


def run(ctx):
    from collections import defaultdict
    io = DU.IO(ctx.out, "A")
    dev = ctx.D.flows.device
    rec = dict(info=[], weights=[], wcond=[], cond=[], cost=[], stats=defaultdict(dict))
    from ..diagnostics.runner import BudgetStop
    t_start = time.time()
    for task in C.FLOW + ("status",):
        try:
            if not run_task(ctx, task, rec, dev, t_start):
                break
        except BudgetStop as e:
            ST.mark_partial(ctx, "A", task, e); break
        finally:
            ctx.checkpoint("A", dict(info=rec["info"], cost=rec["cost"]))
            ctx.free()
    io.table("fusion_info", rec["info"]); io.table("inference_cost", rec["cost"])
    io.table("gate_weights", rec["weights"]); WC = io.table("weights_by_condition", rec["wcond"])
    CM = io.table("subgroup_diagnostics", rec["cond"])
    CT = io.table("chronological_comparisons", compare(rec["stats"]))
    io.table("population_metrics", population(rec["stats"]))
    findings = decide(CT)
    figs = figures(io, CM, WC, CT)
    return findings, figs


ACCEPT_REFS = ("strongest", "equal", "horizon_convex")
EXPLORATORY = (("state", "calendar"), ("calendar", "strongest"), ("calendar", "horizon_convex"), ("horizon_convex", "strongest"),
               ("horizon_convex", "const_B09"), ("state", "const_B09"))


def compare(stats):
    rows = []
    for task in C.FLOW + ("status",):
        kind = "cls" if task == "status" else "reg"
        for h in C.H:
            for a_, b_, fam in [("state", r, f"{task}|h{h}|acceptance") for r in ACCEPT_REFS] + [(a, b, f"{task}|h{h}|exploratory") for a, b in EXPLORATORY]:
                A, B = stats.get((task, h, a_)), stats.get((task, h, b_))
                if A and B:
                    rows.append(dict(task=task, horizon=h, method=a_, reference=b_, family=fam, **ST.registered(A, B, kind, task)))
    return pd.DataFrame(ST.decide(rows, C.MIN_FOLDS_A))


def population(stats):
    rows = []
    for (task, h, name), d in stats.items():
        for fold, st in d.items():
            s = st.sum(0)
            m = CP.cls_metrics(s) if task == "status" else CP.reg_metrics(s)
            rows.append(dict(task=task, horizon=h, method=name, fold=fold, cells=int(s[-1] if task == "status" else s[0]),
                             **{k: float(v) for k, v in m.items()}))
    return pd.DataFrame(rows)


def passes(r):
    return CM_.passes(r, C.MIN_FOLDS_A)


def decide(CT):
    f = []
    if not len(CT):
        return f
    acc = CT[CT.family.str.endswith("acceptance")]
    for task in C.FLOW + ("status",):
        x = acc[acc.task == task]
        if not len(x):
            continue
        by_h = {h: (len(g) == len(ACCEPT_REFS) and all(passes(r) for r in g.to_dict("records"))) for h, g in x.groupby("horizon")}
        worse = bool(x.registered_worse.any())
        key = "macro_f1_rel" if task == "status" else "mae_rel"
        good = [h for h, v in by_h.items() if v]
        f.append(ST.finding(
            f"C46-A-{task}", "A", f"Observable-state gate ({task}) vs strongest earlier-fold constituent, equal weights and horizon blend",
            "; ".join(f"h{r.horizon} vs {r.reference}: {getattr(r, key):+.4f} ({r.verdict}, folds+ {r.folds_pos}/3)" for r in x.itertuples()),
            f"horizons passing all three: {good}", "F2-F4 entire eligible outer-month populations (weights from earlier folds); F1 has no "
            "earlier fold", ST.PROTO_C2, "3 chronological folds (limited replication); Holm over the 3 references per task x horizon",
            "constituents trained on different windows; sample of 100k earlier-fold cells per fit; 100 Adam steps",
            "conditional expert gate", "strongest constituent; equal weights; horizon-specific convex blend", "see inference_cost.csv",
            "C5 gate only if all three controls are beaten; otherwise keep the horizon-specific blend",
            "requires_C5_confirmation" if good and not worse else ("rejected" if worse and not good else "inconclusive"),
            "chronological_stacking_limited"))
    ex = CT[CT.family.str.endswith("exploratory")]
    hc = ex[(ex.method == "horizon_convex") & (ex.reference == "strongest")]
    if len(hc):
        f.append(ST.finding("C46-A-hconvex", "A", "Horizon-specific convex blend vs strongest earlier-fold constituent",
                            "; ".join(f"{r.task[:3]} h{r.horizon}: {(r.macro_f1_rel if r.task == 'status' else r.mae_rel):+.4f} ({r.verdict})"
                                      for r in hc.itertuples()),
                            f"passes {int(sum(passes(r) for r in hc.to_dict('records')))}/{len(hc)}", "F2-F4", ST.PROTO_C2,
                            "3 chronological folds", "", "horizon-specific fusion", "strongest constituent", "negligible",
                            "simplest fusion for C5", CM_.secondary_status([passes(r) for r in hc.to_dict("records")], hc.registered_worse),
                            "chronological_stacking_limited"))
    sc = ex[(ex.method == "state") & (ex.reference == "calendar")]
    if len(sc):
        f.append(ST.finding("C46-A-calendar", "A", "Increment of observable-state conditions over a calendar-only gate (regime information)",
                            "; ".join(f"{r.task[:3]} h{r.horizon}: {(r.macro_f1_rel if r.task == 'status' else r.mae_rel):+.4f} ({r.verdict})"
                                      for r in sc.itertuples()),
                            f"passes {int(sum(passes(r) for r in sc.to_dict('records')))}/{len(sc)}", "F2-F4", ST.PROTO_C2,
                            "3 chronological folds; exploratory family", "", "state-conditioned (regime) gating", "calendar-conditioned gate",
                            "negligible", "regime conditioning only if it beats calendar",
                            CM_.secondary_status([passes(r) for r in sc.to_dict("records")], sc.registered_worse), "chronological_stacking_limited"))
    return f


@ST.guard_figs
def figures(io, CM, WC, CT):
    plt = DU.plt()
    figs = []
    if len(CM):
        for task in CM.task.unique():
            x = CM[(CM.task == task) & CM.method.str.startswith("const_")]
            if not len(x):
                continue
            g = x.groupby(["variable", "level", "horizon", "method"]).apply(lambda z: np.average(z.score, weights=z.n)).reset_index(name="s")
            piv = g.pivot_table(index=["variable", "level"], columns=["horizon", "method"], values="s")
            hs = sorted(g.horizon.unique())
            ms = sorted(g.method.unique())
            fig, axs = plt.subplots(1, len(hs), figsize=(2.4 * len(hs) + 1.5, 0.22 * len(piv) + 1.6), squeeze=False, layout="constrained")
            for ax, h in zip(axs[0], hs):
                sub = piv[h][ms]
                rel = (sub.values - sub.values.min(1, keepdims=True)) / np.maximum(sub.values.min(1, keepdims=True), 1e-9)
                im = ax.imshow(rel, cmap="Greys", vmin=0, vmax=max(np.nanpercentile(rel, 95), 1e-3), aspect="auto"); ax.grid(False)
                ax.set_xticks(range(len(ms))); ax.set_xticklabels([m[6:] for m in ms], fontsize=7)
                ax.set_yticks(range(len(sub))); ax.set_yticklabels([f"{a}={b}" for a, b in sub.index], fontsize=5.5)
                ax.set_title(f"{15 * h} min", fontsize=8)
            fig.colorbar(im, ax=axs[0].tolist(), shrink=0.6, label="relative excess error over the best constituent")
            figs.append(io.fig(fig, f"A_specialization_{task}", f"{task}: excess error of each constituent relative to the best one per "
                               "origin-observable condition level (white = best), F2-F4 evaluated outer months pooled (descriptive). Error: "
                               "MAE (flows) or log loss (status)."))
    if len(WC):
        x = WC[WC.model == "B09"]
        g = x.groupby(["task", "variable", "level", "horizon"]).apply(lambda z: np.average(z.mean_weight, weights=z.n)).reset_index(name="w")
        tasks = list(g.task.unique())
        fig, axs = plt.subplots(1, len(tasks), figsize=(3.4 * len(tasks), 4.6), squeeze=False, layout="constrained")
        for ax, t in zip(axs[0], tasks):
            piv = g[g.task == t].pivot_table(index=["variable", "level"], columns="horizon", values="w")
            im = ax.imshow(piv.values, cmap="Blues", vmin=0, vmax=1, aspect="auto"); ax.grid(False)
            ax.set_yticks(range(len(piv))); ax.set_yticklabels([f"{a}={b}" for a, b in piv.index], fontsize=5.5)
            ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([f"{15 * h}m" for h in piv.columns], fontsize=7)
            ax.set_title(t, fontsize=8)
        fig.colorbar(im, ax=axs[0].tolist(), shrink=0.6, label="mean gate weight on B09")
        figs.append(io.fig(fig, "A_conditional_weights", "Mean observable-state gate weight on B09 by condition level and horizon "
                           "(evaluated cells, F2-F4; gate fitted on earlier folds)."))
    if len(CT):
        x = CT[CT.family.str.endswith("acceptance")]
        if len(x):
            fig, ax = plt.subplots(figsize=(6.0, 3.2), layout="constrained")
            for i, (task, g) in enumerate(x.groupby("task")):
                key = "macro_f1" if task == "status" else "mae"
                for j, ref in enumerate(ACCEPT_REFS):
                    z = g[g.reference == ref].sort_values("horizon")
                    xs = np.arange(len(z)) + 0.25 * j + 5 * i
                    ax.errorbar(xs, z[f"{key}_rel"], yerr=[z[f"{key}_rel"] - z[f"{key}_rel_ci_lo"], z[f"{key}_rel_ci_hi"] - z[f"{key}_rel"]],
                                fmt="o", ms=3, color=DU.MODEL_COLORS.get(["B01", "B05", "B09"][j], None), label=ref if i == 0 else None)
            ax.axhline(0, color="0.5", lw=0.8); ax.axhline(0.01, color="0.7", lw=0.6, ls="--")
            ax.set_ylabel("relative gain of the state gate"); ax.set_xticks([])
            ax.legend(fontsize=6, frameon=False)
            figs.append(io.fig(fig, "A_gate_vs_controls", "Relative gain (95% day-block bootstrap CI, F2-F4) of the observable-state gate over "
                               "each pre-registered control; groups = departures | arrivals | status, points within a group = horizons "
                               "15/30/60/180 min. Dashed: 1% registered minimum (MAE for flows, macro-F1 for status)."))
    return figs
