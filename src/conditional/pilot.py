"""Matched short neural pilots for C45-C (flow target parameterisation) and C45-E (task grouping).

Setting (identical for every configuration): fold F1 inner window (train origins in [lo, E-1344-13), holdout origins in
[E-1344, E-13)), normalisation fitted on [0, E-1344) (C3 fold_state), C3 neural inputs (32 channels, lookback 96, all 1,200
stations), B09 encoder family (GRU) and Head, Adam lr 1e-3, grad clip 1.0, fp16 autocast, the same batch sequence per seed, the
same holdout origins. Loss-scaling rule: each loss term is divided by its own value at initialisation (mean of 4 fixed training
batches), then summed. Parameter budget: hidden sizes are solved so that every configuration's total parameter count is within
`param_tol` of the reference (independent) configuration.

Flow parameterisations (heads per horizon):
  direct    D, A rates (softplus), Poisson NLL each
  q_p       Q rate (Poisson on Q = A + D) and allocation p = sigmoid (binomial NLL with n = Q: -[A log p + D log(1-p)]);
            reconstruction D = Q(1-p), A = Q p. Under A | Q, x ~ Bin(Q, p(x)) this gives E[A | x] = p(x) E[Q | x]; the
            Q-weighted binomial loss targets the ratio of means (correct even where Q is often 0); zero-total cells add 0.
  q_n       Q rate (Poisson) and net N = A - D (squared error), reconstruction with |N| <= Q enforced by clipping.
Evaluation always on the ORIGINAL targets (Poisson NLL and MAE of D and A; status CE and macro-F1).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from ..baselines import config as BC
from ..baselines.data import N_X, N_CTX
from ..baselines.nets import GRUEnc, Head
from ..diagnostics import engine as EN

FLOW_CONFIGS = {  # name -> list of (encoder name, heads)
    "independent_flows": [("encD", ("D",)), ("encA", ("A",))],
    "shared_direct": [("encF", ("D", "A"))],
    "shared_q_p": [("encF", ("Q", "p"))],
    "shared_q_n": [("encF", ("Q", "N"))],
}
TASK_CONFIGS = {
    "independent": [("encD", ("D",)), ("encA", ("A",)), ("encS", ("S",))],
    "full_shared": [("encX", ("D", "A", "S"))],
    "flow_shared": [("encF", ("D", "A")), ("encS", ("S",))],
    "structured_flow": [("encF", ("Q", "p")), ("encS", ("S",))],
}
K = {"D": 1, "A": 1, "Q": 1, "p": 1, "N": 1, "S": 3}


def gru_params(d_in, h):
    return 3 * (h * d_in + h * h + 2 * h)


def head_params(d_in, k, hid=128):
    return (d_in + N_CTX) * hid + hid + hid * BC.NH * k + BC.NH * k


def total_params(spec, hid):
    return sum(gru_params(N_X, hid[e]) + sum(head_params(hid[e], K[t]) for t in heads) for e, heads in spec)


def solve_hidden(spec, ref_total, base=64):
    """Hidden size per encoder (all encoders of a configuration share one size) minimising |total - ref_total|."""
    best = None
    for h in range(8, 513):
        hid = {e: h for e, _ in spec}
        d = abs(total_params(spec, hid) - ref_total)
        if best is None or d < best[0]:
            best = (d, hid)
    return best[1]


class Net(nn.Module):
    def __init__(s, spec, hid):
        super().__init__()
        s.spec = spec
        s.enc = nn.ModuleDict({e: GRUEnc(N_X, hid[e]) for e, _ in spec})
        s.heads = nn.ModuleDict({t: Head(hid[e], K[t]) for e, heads in spec for t in heads})

    def forward(s, x, cf, cs):
        out = {}
        for e, heads in s.spec:
            h = s.enc[e](x)
            for t in heads:
                out[t] = s.heads[t](h, cs if t == "S" else cf)                     # (B, N, NH, k)
        return out

    def shared_groups(s):
        return {e: (list(s.enc[e].parameters()), heads) for e, heads in s.spec if len(heads) > 1}


def get_batch(v, o, period, with_status):
    x, cf, yd, md = EN.inputs_hooked(v, o, 96, period, "departures")
    _, _, ya, ma = EN.inputs_hooked(v, o, 96, period, "arrivals")
    b = dict(x=x, cf=cf, D=(yd.float(), md), A=(ya.float(), ma))
    if with_status:
        _, cs, ys, ms = EN.inputs_hooked(v, o, 96, period, "status")
        b.update(cs=cs, S=(ys, ms))
    else:
        b["cs"] = cf
    return b


def _mmean(v, m):
    m = m.float()
    return torch.where(m.bool(), v, torch.zeros((), dtype=v.dtype, device=v.device)).sum() / m.sum().clamp(min=1)


def rates(out):
    """Reconstructed (B, NH, N) departure and arrival rates from any flow parameterisation (float32)."""
    g = lambda t: out[t].float()[..., 0].permute(0, 2, 1)
    if "D" in out:
        return Fn.softplus(g("D")) + 1e-4, Fn.softplus(g("A")) + 1e-4
    q = Fn.softplus(g("Q")) + 2e-4
    if "p" in out:
        p = torch.sigmoid(g("p"))
        return q * (1 - p) + 1e-6, q * p + 1e-6
    n = torch.maximum(torch.minimum(g("N"), q), -q)
    return (q - n) / 2 + 1e-6, (q + n) / 2 + 1e-6


def loss_terms(out, b):
    """Training loss terms (unscaled, float32)."""
    yd, md = b["D"]; ya, ma = b["A"]
    L = {}
    g = lambda t: out[t].float()[..., 0].permute(0, 2, 1)                         # (B, NH, N)
    if "D" in out:
        for t, (y, m) in (("D", b["D"]), ("A", b["A"])):
            mu = Fn.softplus(g(t)) + 1e-4
            L[t] = _mmean(mu - y * torch.log(mu), m)
    elif "Q" in out:
        m = md & ma
        q = Fn.softplus(g("Q")) + 2e-4
        Q = yd + ya
        L["Q"] = _mmean(q - Q * torch.log(q), m)
        if "p" in out:
            lp = g("p")
            L["p"] = _mmean(ya * Fn.softplus(-lp) + yd * Fn.softplus(lp), m)      # -[A log p + D log(1-p)]
        else:
            L["N"] = _mmean(0.5 * (g("N") - (ya - yd)) ** 2, m)
    if "S" in out:
        ys, ms = b["S"]
        o = out["S"].float().permute(0, 2, 1, 3)
        ce = Fn.cross_entropy(o.reshape(-1, 3), ys.clamp(min=0).reshape(-1), reduction="none").reshape(ys.shape)
        L["S"] = _mmean(ce, ms)
    return L


def forward(net, b, amp=True):
    dev = b["x"].device
    with torch.autocast(dev.type, dtype=torch.float16, enabled=amp and dev.type == "cuda"):
        return net(b["x"], b["cf"], b["cs"])


@torch.no_grad()
def holdout_eval(net, v, hold, period, with_status, bs):
    acc = dict(nll_D=0.0, nll_A=0.0, ae_D=0.0, ae_A=0.0, n=0.0, ce_S=0.0, nS=0.0)
    cm = np.zeros((3, 3))
    for s in range(0, len(hold), bs):
        b = get_batch(v, hold[s:s + bs], period, with_status)
        out = forward(net, b)
        rd, ra = rates(out)
        m = (b["D"][1] & b["A"][1]).float()
        for t, r in (("D", rd), ("A", ra)):
            y = b[t][0]
            mb = m.bool(); z = torch.zeros((), dtype=r.dtype, device=r.device)              # where(), not * m: NaN-safe
            acc[f"nll_{t}"] += float(torch.where(mb, r - y * torch.log(r), z).sum()); acc[f"ae_{t}"] += float(torch.where(mb, (r - y).abs(), z).sum())
        acc["n"] += float(m.sum())
        if with_status:
            ys, ms = b["S"]
            o = out["S"].float().permute(0, 2, 1, 3)
            ok = ms & (ys >= 0)
            ce = Fn.cross_entropy(o[ok], ys[ok], reduction="sum")
            acc["ce_S"] += float(ce); acc["nS"] += float(ok.sum())
            pr = o[ok].argmax(-1).cpu().numpy(); tr = ys[ok].cpu().numpy()
            np.add.at(cm, (tr, pr), 1)
    r = {f"{k}": acc[k] / max(acc["n"], 1) for k in ("nll_D", "nll_A", "ae_D", "ae_A")}
    if with_status:
        from ..validation.compare import macro_f1_from_cm
        r["ce_S"] = acc["ce_S"] / max(acc["nS"], 1); r["macro_f1_S"] = float(macro_f1_from_cm(cm))
    return r


def train(ctx, configs, with_status, tag, grad_stats=False):
    """Trains every configuration for every seed on identical batches. Returns (results, curves, grads, affinity, params).
    Budget is checked before each run and every 25 steps; a stop returns what is complete, with the stopped run labelled
    'interrupted' / 'not_started' (status column) so it is never evaluated or compared."""
    S, R = ctx.S, ctx.R
    E = R.folds["F1"]["train"][1]
    ie = E - BC.INNER_STEPS
    v = R.dd.view(R.fold_state(ie))
    period, hperiod = (0, ie), (ie, E)
    dev = v.device
    lo = 4 * 672 + 96
    bs = S["pilot_batch"]
    hold = torch.linspace(ie, E - 14, S["pilot_holdout"], device=dev).long()
    ref_name = next(iter(configs))
    ref_total = total_params(configs[ref_name], {e: 64 for e, _ in configs[ref_name]})
    params = {}
    for name, spec in configs.items():
        hid = {e: 64 for e, _ in spec} if name == ref_name else solve_hidden(spec, ref_total)
        tot = total_params(spec, hid)
        params[name] = dict(config=name, hidden=dict(hid), params=tot, rel_to_reference=tot / ref_total - 1,
                            matched=abs(tot / ref_total - 1) <= S["param_tol"])
    res, curves, grads, aff = [], [], [], []
    for seed in S["pilot_seeds"]:
        g = torch.Generator().manual_seed(1000 + seed)
        seq = [torch.randint(lo, ie - 13, (bs,), generator=g).to(dev) for _ in range(S["pilot_steps"])]
        init_b = [torch.randint(lo, ie - 13, (bs,), generator=g).to(dev) for _ in range(4)]
        probe_b = [torch.randint(lo, ie - 13, (bs,), generator=g).to(dev) for _ in range(2)]
        for name, spec in configs.items():
            from ..diagnostics.runner import BudgetStop
            try:
                ctx.budget.check(f"{tag}/{name}/s{seed}")
            except BudgetStop as e:                                          # not started: recorded, never compared
                res.append(dict(config=name, seed=seed, status="not_started", steps_done=0, train_seconds=0.0))
                from . import stats as ST
                ST.mark_partial(ctx, tag.split("-")[0], f"{tag}/{name}/s{seed}", e)
                return res, curves, grads, aff, list(params.values())
            torch.manual_seed(seed)
            net = Net(spec, params[name]["hidden"]).to(dev)
            n_real = sum(p.numel() for p in net.parameters())
            params[name]["params_counted"] = n_real
            with torch.no_grad():
                init = {}
                for o in init_b:
                    bi = get_batch(v, o, period, with_status)
                    for t, l_ in loss_terms(forward(net, bi), bi).items():
                        init.setdefault(t, []).append(float(l_))
            scale = {t: 1 / max(np.mean(x), 1e-6) for t, x in init.items()}
            opt = torch.optim.Adam(net.parameters(), lr=BC.TRAIN["lr"])
            import time
            t0 = time.time()
            from ..diagnostics.runner import BudgetStop
            try:
              for step, o in enumerate(seq):
                if step and step % 25 == 0:
                    ctx.budget.check(f"{tag}/{name}/s{seed}/step{step}")
                if grad_stats and (step % S["pilot_probe_every"] == 0 or step == len(seq) - 1):
                    gs, af = gradient_probe(net, v, probe_b, period, with_status, scale, step, step % S["pilot_affinity_every"] == 0)
                    grads += [dict(r, config=name, seed=seed) for r in gs]; aff += [dict(r, config=name, seed=seed) for r in af]
                b = get_batch(v, o, period, with_status)
                L = loss_terms(forward(net, b), b)
                opt.zero_grad(set_to_none=True)
                sum(L[t] * scale[t] for t in L).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), BC.TRAIN["grad_clip"])
                opt.step()
                if (step + 1) % S["pilot_eval_every"] == 0 and step + 1 < len(seq):
                    curves.append(dict(config=name, seed=seed, step=step + 1, **holdout_eval(net, v, hold[::3], hperiod, with_status, bs)))
            except BudgetStop as e:                                          # interrupted pilot: never evaluated, never compared
                res.append(dict(config=name, seed=seed, status="interrupted", steps_done=step, train_seconds=round(time.time() - t0, 1)))
                from . import stats as ST
                ST.mark_partial(ctx, tag.split("-")[0], f"{tag}/{name}/s{seed} step {step}", e)
                return res, curves, grads, aff, list(params.values())
            train_s = time.time() - t0
            r = holdout_eval(net, v, hold, hperiod, with_status, bs)
            curves.append(dict(config=name, seed=seed, step=len(seq), **r))
            res.append(dict(config=name, seed=seed, status="completed", steps_done=len(seq), train_seconds=round(train_s, 1), **r, **{f"scale_{t}": v_ for t, v_ in scale.items()}))
            ctx.log(f"    {tag} {name} seed {seed}: {r} ({train_s:.0f} s)")
            del net, opt
            ctx.free()
    return res, curves, grads, aff, list(params.values())


def gradient_probe(net, v, probe_b, period, with_status, scale, step, do_affinity):
    """Per-loss-term gradients on each multi-task encoder: norms, pairwise cosine, conflict, norm ratio; Fifty lookahead affinity."""
    rows, aff = [], []
    b = get_batch(v, probe_b[0], period, with_status)
    L = loss_terms(forward(net, b), b)
    for e, (prm, heads) in net.shared_groups().items():
        terms = [t for t in L if t in heads]
        G = {t: torch.autograd.grad(L[t] * scale[t], prm, retain_graph=True, allow_unused=True) for t in terms}
        Fv = {t: torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1) for x, p in zip(G[t], prm)]).float() for t in terms}
        norms = {t: float(Fv[t].norm()) for t in terms}
        r = dict(step=step, encoder=e, **{f"gnorm_{t}": n for t, n in norms.items()},
                 norm_ratio=max(norms.values()) / max(min(norms.values()), 1e-12))
        for i, a in enumerate(terms):
            for c in terms[i + 1:]:
                r[f"cos_{a}_{c}"] = float(Fn.cosine_similarity(Fv[a], Fv[c], 0))
        rows.append(r)
        if do_affinity:
            b2 = get_batch(v, probe_b[1], period, with_status)
            with torch.no_grad():
                base = {t: float(x) for t, x in loss_terms(forward(net, b2), b2).items()}
                for i in terms:
                    bk = [p.detach().clone() for p in prm]
                    for p, gi in zip(prm, G[i]):
                        if gi is not None:
                            p -= BC.TRAIN["lr"] * 10 * gi / scale[i]
                    after = {t: float(x) for t, x in loss_terms(forward(net, b2), b2).items()}
                    for p, q in zip(prm, bk):
                        p.copy_(q)
                    for j in terms:
                        aff.append(dict(step=step, encoder=e, source=i, target=j, affinity=1 - after[j] / max(base[j], 1e-12)))
        del G, Fv
    return rows, aff
