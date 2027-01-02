"""B06: regularised generalised linear models fitted on the GPU by Newton/IRLS over streamed feature chunks (no expanded
lag table is materialised). One model per task and horizon, fitted on the full fold training slice (no early stopping).

Counts : Poisson, log link, mu = exp(clamp(x'b, max=15)); objective sum(mu - y*eta) + 0.5*lam*||b[1:]||^2.
Status : multinomial logistic, softmax over the 3 contract classes with 'normal' as reference (its logit fixed at 0; identifiable).
lam = ridge * n_train_rows (fixed, predeclared; features standardised with training-row statistics, intercept unpenalised).
Newton steps with step halving on the penalised objective; float64 accumulation of gradients/Hessians.
"""

import time

import numpy as np
import torch

from . import config as C
from .data import N_TAB, origin_chunks, tab_features, targets


def _rows(v, t, h, hi, task, end):
    X = tab_features(v, t, h, task)
    y, m = targets(v, t, end, task)
    mm = m[:, hi]
    return X[mm], y[:, hi][mm]


def _stream(v, a, b, hi, h, task, end, chunk):
    for t in origin_chunks(a, b, chunk, v.device):
        X, y = _rows(v, t, h, hi, task, end)
        if len(y):
            yield X, y


def standardiser(v, a, b, task, chunk):
    out = []
    for hi, h in enumerate(C.H):
        s1 = torch.zeros(N_TAB, dtype=torch.float64, device=v.device); s2 = torch.zeros_like(s1); n = 0
        for X, _ in _stream(v, a, b, hi, h, task, b, chunk):
            Xd = X.double(); s1 += Xd.sum(0); s2 += (Xd ** 2).sum(0); n += len(X)
        mu = s1 / max(n, 1); sd = torch.sqrt((s2 / max(n, 1) - mu ** 2).clamp(min=0))
        out.append((mu.float(), torch.where(sd > 1e-6, sd, torch.ones_like(sd)).float(), n))
    return out


def _full_logits(eta2):
    """(n, 2) free logits for (empty, full) -> (n, 3) with the reference class 'normal' at 0."""
    return torch.stack([eta2[:, 0], torch.zeros_like(eta2[:, 0]), eta2[:, 1]], 1)


def _design(X, mu, sd):
    return torch.cat([torch.ones(len(X), 1, device=X.device), (X - mu) / sd], 1)


def fit(v, task, fit_end, cfg, log=print, chunk=256, a=0, horizons=C.H, std=None):
    """Fit the four horizon models on origins [a, fit_end) (targets inside [0, fit_end)). Returns a dict of tensors."""
    t0 = time.time()
    status = task == "status"
    K = 2 if status else 1
    FREE = (0, 2)
    p = N_TAB + 1
    std = standardiser(v, a, fit_end, task, chunk) if std is None else std
    models = []
    for hi, h in enumerate(C.H):
        if h not in horizons:
            continue
        mu_x, sd_x, n = std[hi]
        lam = cfg["ridge"] * n
        pen = torch.ones(p, K, dtype=torch.float64, device=v.device); pen[0] = 0
        beta = torch.zeros(p, K, dtype=torch.float64, device=v.device)
        prev, step, hist = None, None, []
        for it in range(cfg["max_iter"]):
            G = torch.zeros(p, K, dtype=torch.float64, device=v.device)
            Hs = torch.zeros(p * K, p * K, dtype=torch.float64, device=v.device)
            obj = 0.0
            bf = beta.float()
            for X, y in _stream(v, a, fit_end, hi, h, task, fit_end, chunk):
                Z = _design(X, mu_x, sd_x)
                eta = Z @ bf
                if status:
                    lp = torch.log_softmax(_full_logits(eta), 1); pr = lp.exp()
                    Y = torch.nn.functional.one_hot(y.long(), 3).float()
                    obj -= float(lp.gather(1, y.long()[:, None]).double().sum())
                    G += (Z.T @ (pr - Y)[:, FREE]).double()
                    for i in range(2):
                        for j in range(i, 2):
                            ci, cj = FREE[i], FREE[j]
                            w = pr[:, ci] * ((1.0 if i == j else 0.0) - pr[:, cj])
                            blk = (Z.T @ (Z * w[:, None])).double()
                            Hs[i * p:(i + 1) * p, j * p:(j + 1) * p] += blk
                            if i != j:
                                Hs[j * p:(j + 1) * p, i * p:(i + 1) * p] += blk.T
                else:
                    e = eta[:, 0].clamp(max=15.0); muy = torch.exp(e)
                    obj += float((muy - y * e).double().sum())
                    G[:, 0] += (Z.T @ (muy - y)).double()
                    Hs += (Z.T @ (Z * muy[:, None])).double()
            # Hessian/gradient layout: column-major blocks per class (index c*p + j)
            obj += 0.5 * lam * float((pen * beta ** 2).sum())
            hist.append(obj)
            if prev is not None and obj > prev[0] + 1e-9 * abs(prev[0]):          # step halving
                if prev[2] >= 6:
                    beta = prev[1]; break
                step = step / 2
                beta = prev[1] - step
                prev = (prev[0], prev[1], prev[2] + 1)
                continue
            if prev is not None and abs(prev[0] - obj) <= cfg["tol"] * max(abs(obj), 1.0):
                break
            g = (G + lam * pen * beta).T.reshape(-1)
            Hp = Hs + torch.diag((lam * pen).T.reshape(-1)) + 1e-8 * torch.eye(p * K, dtype=torch.float64, device=v.device)
            d = torch.linalg.solve(Hp, g).reshape(K, p).T
            prev, step = (obj, beta.clone(), 0), d
            beta = beta - d
        models.append(dict(beta=beta.float(), mu=mu_x, sd=sd_x, n=n, iterations=len(hist), objective=hist))
        log(f"    B06 {task} h={h}: {len(hist)} passes, n={n:,}")
    return dict(models=models, task=task, fit_end=fit_end, seconds=time.time() - t0)


@torch.no_grad()
def predict(model, v, t, task):
    out = []
    for hi, h in enumerate(C.H):
        md = model["models"][hi]
        X = tab_features(v, t, h, task)
        B, N, _ = X.shape
        eta = _design(X.reshape(B * N, -1), md["mu"], md["sd"]) @ md["beta"]
        out.append(torch.softmax(_full_logits(eta), 1).reshape(B, N, 3) if task == "status" else torch.exp(eta[:, 0].clamp(max=15.0)).reshape(B, N))
    return torch.stack(out, 1)
