"""Penalised Newton (IRLS) GLMs on the GPU: Poisson, binomial with trials, multinomial (3 classes), Gaussian.

Exact second-order fits with step halving on the penalised mean loss: each iteration costs one (d+1)^2 Gram product over the fit rows,
so hundreds of matched probes fit in seconds (C4 used LBFGS at ~6.5 s per fit). Standardisation statistics come from the fit rows
only; the intercept is not penalised. Weights `w` are row weights (0 excludes a row).
"""

import torch

FAMILIES = ("poisson", "binomial", "multinomial", "gaussian")


def _design(X, mu, sd):
    Z = (X - mu) / sd
    return torch.cat([torch.ones(len(Z), 1, device=Z.device, dtype=Z.dtype), Z], 1)


def _loss_grad_hess(Z, y, w, off, B, family, n=None, need_h=True):
    """Mean penalised-free loss, gradient and Hessian for parameters B ((d+1,) or (d+1, 2))."""
    sw = w.sum().clamp(min=1e-12)
    if family == "poisson":
        eta = (Z @ B + (0 if off is None else off)).clamp(max=20)
        mu = torch.exp(eta)
        loss = ((mu - y * eta) * w).sum() / sw
        if not need_h:
            return loss, None, None
        g = Z.T @ (w * (mu - y)) / sw
        Hm = (Z * (w * mu)[:, None]).T @ Z / sw
        return loss, g, Hm
    if family == "binomial":                                                      # y successes out of n trials
        eta = Z @ B + (0 if off is None else off)
        p = torch.sigmoid(eta)
        loss = ((n * torch.nn.functional.softplus(eta) - y * eta) * w).sum() / sw
        if not need_h:
            return loss, None, None
        g = Z.T @ (w * (n * p - y)) / sw
        Hm = (Z * (w * n * p * (1 - p))[:, None]).T @ Z / sw
        return loss, g, Hm
    if family == "gaussian":
        r = Z @ B + (0 if off is None else off) - y
        loss = 0.5 * (w * r * r).sum() / sw
        if not need_h:
            return loss, None, None
        return loss, Z.T @ (w * r) / sw, (Z * w[:, None]).T @ Z / sw
    # multinomial, class 0 is the reference: logits [0, Z B_1, Z B_2]
    E = Z @ B
    if off is not None:
        E = E + off[:, 1:] - off[:, :1]
    logits = torch.cat([torch.zeros(len(Z), 1, device=Z.device, dtype=Z.dtype), E], 1)
    lp = torch.log_softmax(logits, 1)
    yc = y.long().clamp(min=0)
    loss = -(lp.gather(1, yc[:, None])[:, 0] * w).sum() / sw
    if not need_h:
        return loss, None, None
    P = lp.exp()[:, 1:]
    Y = torch.nn.functional.one_hot(yc, 3)[:, 1:].to(Z.dtype)
    g = (Z.T @ ((P - Y) * w[:, None]) / sw).T.reshape(-1)                       # [class1 params, class2 params]
    d1 = Z.shape[1]
    Hm = torch.zeros(2 * d1, 2 * d1, device=Z.device, dtype=Z.dtype)
    for a in range(2):
        for b in range(2):
            c = P[:, a] * ((1.0 if a == b else 0.0) - P[:, b]) * w
            Hm[a * d1:(a + 1) * d1, b * d1:(b + 1) * d1] = (Z * c[:, None]).T @ Z / sw
    return loss, g, Hm


def fit(X, y, w, family, offset=None, trials=None, ridge=1e-3, iters=12, tol=1e-7):
    """Returns a params dict usable by predict(). X (R, d) float32 tensor; y (R,); w (R,) float/bool; trials (R,) for binomial."""
    assert family in FAMILIES
    dev = X.device
    w = w.float()
    sw = w.sum().clamp(min=1)
    mu = (X * w[:, None]).sum(0) / sw
    sd = (((X - mu) ** 2 * w[:, None]).sum(0) / sw).sqrt().clamp(min=1e-4)
    Z = _design(X, mu, sd)
    d1 = Z.shape[1]
    y = y.float()
    n = None if trials is None else trials.float()
    if family == "multinomial":
        B = torch.zeros(d1, 2, device=dev)
    else:
        B = torch.zeros(d1, device=dev)
        if family == "poisson" and offset is None:
            B[0] = torch.log(((y * w).sum() / sw).clamp(min=1e-4))
        if family == "binomial" and offset is None:
            p0 = ((y * w).sum() / (n * w).sum().clamp(min=1e-6)).clamp(1e-4, 1 - 1e-4)
            B[0] = torch.log(p0 / (1 - p0))
        if family == "gaussian" and offset is None:
            B[0] = (y * w).sum() / sw
    pen = torch.ones(d1, device=dev); pen[0] = 0
    penv = pen if family != "multinomial" else torch.cat([pen, pen])

    def flatB(B_):
        return B_.T.reshape(-1) if family == "multinomial" else B_

    def unflat(v):
        return v.reshape(2, d1).T if family == "multinomial" else v

    def obj(B_):
        l_, _, _ = _loss_grad_hess(Z, y, w, offset, B_, family, n, need_h=False)
        return l_ + 0.5 * ridge * (penv * flatB(B_) ** 2).sum()
    cur = obj(B)
    hist = [float(cur)]
    for _ in range(iters):
        _, g, Hm = _loss_grad_hess(Z, y, w, offset, B, family, n)
        g = g + ridge * penv * flatB(B)
        Hm = Hm + ridge * torch.diag(penv) + 1e-8 * torch.eye(len(g), device=dev)
        step = torch.linalg.solve(Hm.double(), g.double()).float()
        t = 1.0
        for _ in range(20):                                                       # step halving: guaranteed descent
            Bn = unflat(flatB(B) - t * step)
            new = obj(Bn)
            if torch.isfinite(new) and new <= cur + 1e-12:
                break
            t *= 0.5
        else:
            break
        rel = float((cur - new).abs() / cur.abs().clamp(min=1e-12))
        B, cur = Bn, new
        hist.append(float(cur))
        if rel < tol:
            break
    return dict(B=B.detach(), mu=mu, sd=sd, family=family, loss=hist, n_params=int(B.numel()))


@torch.no_grad()
def predict(P, X, offset=None):
    """Poisson/Gaussian: mean; binomial: probability; multinomial: (R, 3) probabilities."""
    Z = _design(X, P["mu"], P["sd"])
    if P["family"] == "multinomial":
        E = Z @ P["B"]
        if offset is not None:
            E = E + offset[:, 1:] - offset[:, :1]
        return torch.softmax(torch.cat([torch.zeros(len(Z), 1, device=Z.device), E], 1), 1)
    e = Z @ P["B"] + (0 if offset is None else offset)
    if P["family"] == "poisson":
        return torch.exp(e.clamp(max=20))
    if P["family"] == "binomial":
        return torch.sigmoid(e)
    return e
