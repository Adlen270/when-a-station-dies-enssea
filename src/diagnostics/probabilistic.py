"""UM-C4-G: probabilistic assessment (Czado, Gneiting & Held 2009) of the saved predictions.

Flows: each model mean is read as a Poisson predictive distribution. Mean-variance relation (binned by predicted mean), Pearson
dispersion, predicted vs observed zero frequency, non-randomised PIT histogram, central 80/95% interval coverage, deviance.
Misspecification is separated from mean error by repeating the checks on B05/B09 after a cross-fitted NB dispersion probe: a
negative-binomial dispersion per predicted-mean bin is estimated on the PREVIOUS fold's outer month (strictly earlier) and its
log score is compared with Poisson on the current fold (no automatic adoption).
Status: reliability per class and horizon (10 bins), log loss, Brier, ECE, AP for empty/full, confidence at transitions.
"""

import numpy as np
import pandas as pd
from scipy import special, stats

from ..contract import metrics as M
from . import common as U
from . import config as C

MEAN_BINS = np.array([0, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 1e9])


def pit_hist(y, mu, bins=10):
    """Non-randomised PIT (Czado et al. 2009, eq. 2) for Poisson(mu): mean histogram over cells."""
    Fm = stats.poisson.cdf(y - 1, mu); F = stats.poisson.cdf(y, mu)
    u = np.linspace(0, 1, bins + 1)[1:]
    Fu = np.clip((u[None] - Fm[:, None]) / np.maximum(F - Fm, 1e-12)[:, None], 0, 1)
    Fu = np.where(u[None] <= Fm[:, None], 0, np.where(u[None] >= F[:, None], 1, Fu))
    cdf = Fu.mean(0)
    return np.diff(np.r_[0, cdf])


def nb_logpmf(y, mu, r):
    return (special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))


def fit_nb_r(y, mu):
    """Method-of-moments NB size per bin: Var = mu + mu^2 / r."""
    ex = np.mean((y - mu) ** 2 - mu)
    m2 = np.mean(mu ** 2)
    return np.inf if ex <= 0 else m2 / ex


def flow_checks(k, models, rng, n_sample=150000):
    rows, pits, mv = [], {}, []
    m = k["masks"]["full"]
    for mid in models:
        for hi, h in enumerate(C.H):
            mk = m[:, hi]
            y = k["y"][:, hi][mk].astype(np.float64); mu = np.maximum(k["preds"][mid][:, hi][mk].astype(np.float64), 1e-6)
            sel = rng.choice(len(y), min(n_sample, len(y)), replace=False)
            ys, ms = y[sel], mu[sel]
            Fy, Fy1 = stats.poisson.cdf(ys, ms), stats.poisson.cdf(ys - 1, ms)
            inside = lambda a_: (Fy >= a_) & (Fy1 < 1 - a_)              # y in [q_a, q_{1-a}] of the discrete predictive law
            rows.append(dict(fold=k["fold"], task=k["task"], model=mid, horizon=h, n=len(y), pearson_dispersion=float(np.mean((y - mu) ** 2 / mu)),
                             obs_zero=float((y == 0).mean()), pred_zero_poisson=float(np.exp(-mu).mean()),
                             cover80=float(inside(0.1).mean()), cover95=float(inside(0.025).mean()),
                             poisson_logscore=float(-stats.poisson.logpmf(ys, ms).mean()), tail_obs_ge10=float((y >= 10).mean()),
                             tail_pred_ge10=float(stats.poisson.sf(9, ms).mean())))
            if hi == 0:
                pits[mid] = pit_hist(ys[:50000], ms[:50000])
                b = np.digitize(mu, MEAN_BINS) - 1
                for j in np.unique(b):
                    s = b == j
                    if s.sum() > 100:
                        mv.append(dict(fold=k["fold"], task=k["task"], model=mid, bin=int(j), mean_pred=float(mu[s].mean()), mean_obs=float(y[s].mean()),
                                       var_obs=float(y[s].var()), n=int(s.sum())))
    return rows, pits, mv


def nb_probe(prev, cur, mid, hi):
    """Dispersion per predicted-mean bin from the previous fold's outer month, scored on the current fold."""
    def flat(k):
        mk = k["masks"]["full"][:, hi]
        return k["y"][:, hi][mk].astype(np.float64), np.maximum(k["preds"][mid][:, hi][mk].astype(np.float64), 1e-6)
    yp, mp = flat(prev); yc, mc = flat(cur)
    bp, bc = np.digitize(mp, MEAN_BINS) - 1, np.digitize(mc, MEAN_BINS) - 1
    r = {j: fit_nb_r(yp[bp == j], mp[bp == j]) for j in np.unique(bp) if (bp == j).sum() > 200}
    rr = np.array([r.get(j, np.inf) for j in bc])
    ls_p = -stats.poisson.logpmf(yc, mc)
    ls_nb = np.where(np.isfinite(rr), -nb_logpmf(yc, mc, np.where(np.isfinite(rr), rr, 1.0)), ls_p)
    return float(ls_p.mean()), float(ls_nb.mean())


def ap_hist(yb, score, bins=M.N_PR_BINS):
    """Contract streaming AP (score histograms over [0, 1], N_PR_BINS bins), linear time."""
    b = np.minimum((np.clip(score, 0, 1) * bins).astype(np.int64), bins - 1)
    return M.average_precision_from_hist(np.bincount(b[yb], minlength=bins), np.bincount(b[~yb], minlength=bins))


def status_checks(k, models):
    rows, rel = [], []
    m = k["masks"]["full"]
    o = k["origins"]
    for mid in models:
        P = k["preds"][mid]
        for hi, h in enumerate(C.H):
            ok = m[:, hi] & (k["y"][:, hi] >= 0)
            y = k["y"][:, hi]
            p = P[:, hi]
            row = dict(fold=k["fold"], task="status", model=mid, horizon=h, n=int(ok.sum()), log_loss=M.log_loss(y, p, ok), brier=M.brier(y, p, ok))
            for c, name in enumerate(("empty", "normal", "full")):
                row[f"ece_{name}"] = M.ece_ovr(y, p, ok, c)
                if name != "normal":
                    row[f"ap_{name}"] = ap_hist(y[ok] == c, p[..., c][ok])
                pc, yc = p[..., c][ok], (y[ok] == c)
                b = np.minimum((pc * 10).astype(int), 9)
                for j in range(10):
                    s = b == j
                    if s.sum() > 50:
                        rel.append(dict(fold=k["fold"], model=mid, horizon=h, cls=name, bin=j, conf=float(pc[s].mean()), freq=float(yc[s].mean()), n=int(s.sum())))
            rows.append(row)
    return rows, rel


def run(ctx):
    io = U.IO(ctx.out, "G")
    S = ctx.S
    rng = np.random.default_rng(S["seed"])
    fr, pits, mv, nb, sr, rel, findings = [], {}, [], [], [], [], []
    prev = {}
    for task in C.FLOW:
        for fold in S["folds"]:
            ctx.budget.check(f"G/{task}/{fold}")
            k = ctx.load(fold, task, C.C3_MODELS + C.C3B_MODELS)
            if k is None:
                continue
            models = [x for x in ("B02", "B05", "B06", "B09", "B13", "B14", "B15") if x in k["preds"]]
            r, p, v = flow_checks(k, models, rng)
            fr += r; mv += v
            if fold == S["discovery_fold"]:
                pits[task] = p
            if task in prev:
                for mid in ("B05", "B06", "B09"):
                    if mid in k["preds"] and mid in prev[task]["preds"]:
                        for hi, h in enumerate(C.H):
                            lp, ln = nb_probe(prev[task], k, mid, hi)
                            nb.append(dict(fold=fold, task=task, model=mid, horizon=h, poisson_logscore=lp, nb_logscore=ln, rel_gain=1 - ln / lp))
            prev[task] = k
        prev.pop(task, None)
    for fold in S["folds"]:
        k = ctx.load(fold, "status", C.C3_MODELS)
        if k is None:
            continue
        models = [x for x in ("B02", "B05", "B06", "B09") if x in k["preds"]]
        r, rl = status_checks(k, models)
        sr += r; rel += rl
    FR = io.table("flow_distribution_checks", fr); io.table("mean_variance", mv); NB = io.table("nb_dispersion_probe", nb)
    SR = io.table("status_calibration", sr); REL = io.table("status_reliability_bins", rel)
    io.json("pit_histograms", {t: {m_: v.tolist() for m_, v in d.items()} for t, d in pits.items()})
    if len(FR):
        b = FR[FR.model == "B09"]
        findings.append(U.finding("C4-G1", "G", "Overdispersion and zero mismatch around the B09 mean under a Poisson reading",
                                  f"Pearson dispersion {b.pearson_dispersion.mean():.2f}; zeros obs {b.obs_zero.mean():.3f} vs Poisson {b.pred_zero_poisson.mean():.3f}; "
                                  f"95% coverage {b.cover95.mean():.3f}", f"dispersion {b.pearson_dispersion.mean():.2f}", "all folds, flows",
                                  "descriptive", f"{b.fold.nunique()} folds", "mean error inflates dispersion", "count likelihood (NB) head",
                                  "Poisson head", "none", "see C4-G2", "descriptive"))
    if len(NB):
        g = NB[NB.model == "B09"].groupby("fold").rel_gain.mean().to_dict()
        st = C.classify(g, None, S.get("threshold", 0.01))
        findings.append(U.finding("C4-G2", "G", "Negative-binomial dispersion improves the log score of the B09 mean (cross-fold probe)",
                                  f"rel. log-score gain NB vs Poisson by fold {_r(g)}", f"mean {np.mean(list(g.values())):.4f}",
                                  "F2-F4 (dispersion from previous fold)", "no CI (deterministic plug-in)", f"{sum(v > 0 for v in g.values())}/{len(g)} folds",
                                  "mean unchanged: only the distribution", "NB (or mixture) likelihood head; keep MAE reporting",
                                  "Poisson head", "negligible", "requires matched C5 confirmation" if st != "rejected" else "keep Poisson", st))
    if len(SR):
        b = SR[SR.model == "B09"]
        findings.append(U.finding("C4-G3", "G", "Status calibration of B09 by class and horizon",
                                  f"ECE empty {b.ece_empty.mean():.4f}, full {b.ece_full.mean():.4f}; AP empty {b.ap_empty.mean():.3f}, full {b.ap_full.mean():.3f}",
                                  "descriptive", "all folds", "descriptive", f"{b.fold.nunique()} folds", "class imbalance",
                                  "post-hoc temperature / class calibration", "uncalibrated", "negligible", "descriptive", "descriptive"))
    if len(SR) and {"B02", "B09"} <= set(SR.model):
        pv = SR.pivot_table(index=["fold", "horizon"], columns="model", values="brier")
        rel = (1 - pv.B09 / pv.B02)
        byh = rel.groupby(level=1).mean().to_dict()
        beyond = rel[rel.index.get_level_values(1) > 1].groupby(level=0).mean().to_dict()
        nb = sum(v < S.get("threshold", 0.01) for v in beyond.values())
        st = ("supported_candidate" if nb == len(beyond) and len(beyond) >= 3 else "requires_C5_confirmation" if nb == len(beyond)
              else "rejected" if nb == 0 else "inconclusive")
        findings.append(U.finding("C4-G4", "G", "The GRU does not beat status persistence beyond 15 min (Brier)",
                                  f"1 - Brier(B09)/Brier(B02) by horizon {_r(byh)}; for h > 15 min by fold {_r(beyond)}",
                                  f"h>15 mean {np.mean(list(beyond.values())):.4f}", "all folds, status, C0 full population", "fold spread (no CI)",
                                  f"{nb}/{len(beyond)} folds below +1%", "persistence is strong at short horizons; class imbalance",
                                  "persistence-anchored status head (predict departures from the current state)", "B02 persistence", "none",
                                  "accept for C5 investigation" if st != "rejected" else "no action", st))
    figs = figures(ctx, io, pits, REL)
    return findings, figs


def _r(d):
    return {k: round(float(v), 4) for k, v in d.items()}


@U.guard_figs
def figures(ctx, io, pits, REL):
    plt = U.plt()
    out = []
    if pits:
        fig, axs = plt.subplots(1, len(pits), figsize=(4 * len(pits), 2.6), sharey=True)
        axs = np.atleast_1d(axs)
        for ax, (task, d) in zip(axs, pits.items()):
            for mid, h in d.items():
                ax.step(np.arange(10) / 10, np.r_[h[:-1] * 10, h[-1] * 10], where="post", color=U.MODEL_COLORS.get(mid, "k"), label=mid)
            ax.axhline(1, color="#888", lw=0.6); ax.set_xlabel("PIT"); ax.set_title(task)
        axs[0].set_ylabel("density (uniform = 1)"); axs[-1].legend(fontsize=6)
        out.append(io.fig(fig, "G_pit_histograms", "Non-randomised Poisson PIT (Czado et al. 2009), h=15 min, discovery fold, 50k sampled cells. "
                          "U-shape = under-dispersed predictive distribution."))
    if len(REL):
        fig, axs = plt.subplots(1, 2, figsize=(7, 3), sharey=True)
        for ax, cls in zip(axs, ("empty", "full")):
            for (mid, h), g in REL[(REL.cls == cls) & (REL.horizon.isin([1, 12]))].groupby(["model", "horizon"]):
                g = g.groupby("bin").apply(lambda x: pd.Series(dict(conf=np.average(x.conf, weights=x.n), freq=np.average(x.freq, weights=x.n))))
                ax.plot(g.conf, g.freq, marker="o", ms=2.5, ls="-" if h == 1 else "--", color=U.MODEL_COLORS.get(mid, "k"), label=f"{mid} h{h}")
            ax.plot([0, 1], [0, 1], color="#888", lw=0.6); ax.set_xlabel(f"predicted P({cls})"); ax.set_title(cls)
        axs[0].set_ylabel("observed frequency"); axs[1].legend(fontsize=6)
        out.append(io.fig(fig, "G_status_reliability", "Reliability diagrams, all folds pooled (bins with > 50 cells), C0 full population."))
    return out
