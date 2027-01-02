"""Neural training for C3: masked task losses, inner early stopping, refit at the selected epoch count, epoch checkpoints.

Loss (float32 even under fp16 autocast):
  counts : mu = softplus(score) + 1e-6 ; NLL = mu - y log mu   (target-only constant log y! omitted; same convention everywhere)
  status : unweighted cross-entropy over the 3 contract classes (softmax), invalid labels excluded
Reduction: for each horizon, sum over valid (origin, station) cells / number of valid cells in the EFFECTIVE batch
(16 origins; counts computed before the micro-batches, so the gradient does not depend on the micro-batch size);
then the mean over horizons that have at least one valid cell. Early stopping uses the same loss on the inner holdout.
"""

import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .data import neural_inputs, targets


class BudgetStop(Exception):
    pass


def is_oom(e):
    return isinstance(e, getattr(torch.cuda, "OutOfMemoryError", ())) or "out of memory" in str(e).lower()


def masked_loss(out, y, m, task, counts=None):
    """out (B,N,H,K); y, m (B,H,N). Returns a scalar (see module doc)."""
    o = out.float().permute(0, 2, 1, 3)
    if task == "status":
        nll = F.cross_entropy(o.reshape(-1, 3), y.clamp(min=0).reshape(-1), reduction="none").reshape(y.shape)
    else:
        mu = F.softplus(o[..., 0]) + C.EPS_MU
        nll = mu - y * torch.log(mu)
    assert nll.dtype == torch.float32                                   # rate transform and reduction in float32 under autocast
    s = (nll * m).sum((0, 2))
    cnt = m.sum((0, 2)).float() if counts is None else counts
    ok = cnt > 0
    nok = ok.sum().clamp(min=1)
    return (torch.where(ok, s / cnt.clamp(min=1), torch.zeros_like(s))).sum() / nok + 0.0 * o.sum()


def accumulate(model, v, task, lookback, period, ob, mb, scaler=None, amp=True):
    """Backward pass of the EFFECTIVE-batch masked loss for origins `ob`, accumulated over micro-batches of `mb` origins (adds to
    .grad). Per-horizon valid counts are computed for the whole effective batch first, so the accumulated gradient equals the
    single-pass gradient (up to float summation order). Returns the effective-batch loss (tensor) or None if no valid target."""
    dev = v.device
    _, mm = targets(v, ob, period[1], task)
    counts = mm.sum((0, 2)).float()
    if counts.sum() == 0:
        return None
    tot = torch.zeros((), device=dev)
    for q in range(0, len(ob), mb):
        x, ctx, y, m = neural_inputs(v, ob[q:q + mb], lookback, period, task)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp and dev.type == "cuda"):
            out = model(x, ctx)
        loss = masked_loss(out, y, m, task, counts)
        (scaler.scale(loss) if scaler is not None else loss).backward()
        tot += loss.detach()
        del x, ctx, out, loss
    return tot


def to_output(out, task):
    o = out.float().permute(0, 2, 1, 3)                                 # (B,H,N,K)
    return torch.softmax(o, -1) if task == "status" else F.softplus(o[..., 0]) + C.EPS_MU


def _save(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def autotune(make_model, v, task, lookback, period, micro=C.TRAIN["micro_batches"], frac=C.TRAIN["mem_fraction"], log=print):
    """Largest micro-batch (dividing the effective batch) whose measured peak reserved memory stays below `frac` of VRAM.
    Real forward/backward with the real loss. Returns (mb, rows)."""
    dev = v.device
    rows, best = [], None
    if dev.type != "cuda":
        return 4, [dict(micro_batch=4, status="cpu default")]
    total = torch.cuda.get_device_properties(dev).total_memory
    a, b = period
    for mb in micro:
        if C.TRAIN["effective_batch"] % mb:
            continue
        model = None
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            model = make_model().to(dev)
            o = torch.arange(b - 2 * mb, b, device=dev) - 16
            for k in range(2):
                x, ctx, y, m = neural_inputs(v, o[k * mb:(k + 1) * mb], lookback, period, task)
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(x, ctx)
                masked_loss(out, y, m, task).backward()
                del x, ctx, out
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_reserved()
            rows.append(dict(micro_batch=mb, peak_reserved_gb=peak / 2 ** 30, peak_alloc_gb=torch.cuda.max_memory_allocated() / 2 ** 30, status="ok"))
            if peak <= frac * total:
                best = mb
            if peak > frac * total / 2:
                break
        except Exception as e:                                          # OOM isolated per candidate
            if not is_oom(e):
                raise
            rows.append(dict(micro_batch=mb, status="oom", error=repr(e)[:200]))
            break
        finally:
            del model
            torch.cuda.empty_cache()
    if best is None:
        raise RuntimeError(f"no micro-batch fits in memory: {rows}")
    log(f"    autotune {task}: micro-batch {best} ({rows[-1]})")
    return best, rows


@torch.no_grad()
def holdout_loss(model, v, task, lookback, period, mb):
    a, b = period
    dev = v.device
    S = torch.zeros(C.NH, device=dev, dtype=torch.float64); Cn = torch.zeros(C.NH, device=dev, dtype=torch.float64)
    model.eval()
    for s in range(a, b, mb):
        o = torch.arange(s, min(b, s + mb), device=dev)
        x, ctx, y, m = neural_inputs(v, o, lookback, period, task)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out = model(x, ctx)
        oo = out.float().permute(0, 2, 1, 3)
        if task == "status":
            nll = F.cross_entropy(oo.reshape(-1, 3), y.clamp(min=0).reshape(-1), reduction="none").reshape(y.shape)
        else:
            mu = F.softplus(oo[..., 0]) + C.EPS_MU
            nll = mu - y * torch.log(mu)
        S += (nll * m).sum((0, 2)).double(); Cn += m.sum((0, 2)).double()
    model.train()
    ok = Cn > 0
    return float((S[ok] / Cn[ok]).mean()) if ok.any() else float("nan")


def train_phase(make_model, v, task, cfg, period, n_epochs, seed, mb, ckdir, phase, log=print, holdout=None, patience=None,
                check=None, origins=None):
    """Train on origins in `period` (targets masked at period end). Returns (model, history, best_epoch).
    Resumes from <ckdir>/<phase>_last.pt (epoch granularity). With `holdout`, keeps <phase>_best.pt and stops early."""
    dev = v.device
    L = cfg["lookback"]
    tr = cfg["train"]
    cuda = dev.type == "cuda"
    torch.manual_seed(seed)
    model = make_model().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    ckdir = Path(ckdir); ckdir.mkdir(parents=True, exist_ok=True)
    last, bestp = ckdir / f"{phase}_last.pt", ckdir / f"{phase}_best.pt"
    hist, start, best_epoch, best_val = [], 0, 0, float("inf")
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        hist, start, best_epoch, best_val = ck["hist"], ck["epoch"], ck["best_epoch"], ck["best_val"]
        log(f"    resume {phase} from epoch {start}")
    a, b = period
    org = torch.arange(a, b) if origins is None else torch.as_tensor(origins)
    E = tr["effective_batch"]
    for ep in range(start, n_epochs):
        if holdout is not None and patience is not None and ep - best_epoch >= patience and ep > 0:
            break
        t0 = time.time()
        g = torch.Generator().manual_seed(int(seed) * 100003 + ep + (0 if phase.startswith("inner") else 50021))
        order = org[torch.randperm(len(org), generator=g)].to(dev)
        tot = torch.zeros((), device=dev); steps = 0
        gn = []; skipped = 0
        model.train()
        for s in range(0, len(order), E):
            ob = order[s:s + E]
            opt.zero_grad(set_to_none=True)
            loss = accumulate(model, v, task, L, period, ob, mb, scaler)
            if loss is None:
                continue
            tot += loss
            scaler.unscale_(opt)
            gn.append(torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"]).detach())
            sc = scaler.get_scale()
            scaler.step(opt); scaler.update()
            skipped += int(cuda and scaler.get_scale() < sc)              # GradScaler skipped this step (fp16 overflow)
            steps += 1
        tl = float(tot) / max(steps, 1)
        if not np.isfinite(tl):
            raise FloatingPointError(f"non-finite training loss at epoch {ep + 1}")
        g = torch.stack(gn).float().cpu().numpy() if gn else np.zeros(0)
        fin = g[np.isfinite(g)]
        rec = dict(phase=phase, epoch=ep + 1, train_loss=tl, steps=steps, origins=len(order), micro_batch=mb,
                   seconds=round(time.time() - t0, 2), amp_skipped_steps=skipped, nonfinite_grad_steps=int((~np.isfinite(g)).sum()),
                   clipped_steps=int((fin > tr["grad_clip"]).sum()), grad_norm_median=float(np.median(fin)) if fin.size else None,
                   grad_norm_max=float(fin.max()) if fin.size else None)
        if holdout is not None:
            rec["holdout_loss"] = holdout_loss(model, v, task, L, holdout, max(mb, 4) * 2)
            rec["holdout_seconds"] = round(time.time() - t0 - rec["seconds"], 2)
            if rec["holdout_loss"] < best_val:
                best_val, best_epoch = rec["holdout_loss"], ep + 1
                _save(dict(model=model.state_dict(), epoch=ep + 1), bestp)
        else:
            best_epoch = ep + 1
        if cuda:
            rec["peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
            rec["peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 2 ** 30
        hist.append(rec)
        t1 = time.time()
        _save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), hist=hist, epoch=ep + 1,
                   best_epoch=best_epoch, best_val=best_val), last)
        rec["checkpoint_seconds"] = round(time.time() - t1, 2)
        log(f"    {phase} epoch {ep + 1}: train {tl:.5f}" + (f", holdout {rec['holdout_loss']:.5f}" if holdout is not None else "")
            + f" ({rec['seconds']:.0f} s)")
        if check is not None:
            check()
    return model, hist, best_epoch


@torch.no_grad()
def predict(model, v, task, cfg, period, mb):
    """Out-of-fold predictions for every origin of `period`: (n, H, N) means or (n, H, N, 3) probabilities, y, m (numpy)."""
    a, b = period
    dev = v.device
    model.eval()
    P, Y, M = [], [], []
    for s in range(a, b, mb):
        o = torch.arange(s, min(b, s + mb), device=dev)
        x, ctx, y, m = neural_inputs(v, o, cfg["lookback"], period, task)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out = model(x, ctx)
        P.append(to_output(out, task).cpu().numpy()); Y.append(y.cpu().numpy()); M.append(m.cpu().numpy())
    return np.concatenate(P), np.concatenate(Y), np.concatenate(M)
