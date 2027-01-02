"""C5 training = the C3 protocol (src/baselines/train.py) with the C5 input dict. Same loss (C3 masked_loss: float32 Poisson NLL /
unweighted CE, per-horizon effective-batch denominators, mean over horizons with valid cells), same effective batch of 16
origins accumulated over micro-batches, Adam, gradient clipping, fp16 autocast with GradScaler, inner early stopping on the
purged 14-day holdout, refit on the full fold for the selected epoch count, epoch checkpoints and resume.

`inp(v, t, period, freeze)` -> (batch dict, y, m). freeze (profile cutoff, see features.py): training phases = their own
window end; inner holdout = inner fit end; outer prediction = full fold end.
"""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..baselines import config as BC
from ..baselines.data import targets
from ..baselines.train import BudgetStop, _save, is_oom, masked_loss, to_output  # noqa: F401  (re-exported)


def _amp(dev, enabled=True):
    return torch.autocast(dev.type, dtype=torch.float16, enabled=enabled and dev.type == "cuda")


def accumulate(model, inp, v, task, period, freeze, ob, mb, scaler=None, amp=True):
    """amp=False only for audits (strict FP32 gradient equivalence, as C3); training always uses amp=True."""
    dev = v.device
    _, mm = targets(v, ob, period[1], task)
    counts = mm.sum((0, 2)).float()
    if counts.sum() == 0:
        return None
    tot = torch.zeros((), device=dev)
    for q in range(0, len(ob), mb):
        b, y, m = inp(v, ob[q:q + mb], period, freeze)
        with _amp(dev, amp):
            out = model(b)
        loss = masked_loss(out, y, m, task, counts)
        (scaler.scale(loss) if scaler is not None else loss).backward()
        tot += loss.detach()
        del b, out, loss
    return tot


@torch.no_grad()
def holdout_loss(model, inp, v, task, period, freeze, mb):
    a, b_ = period
    dev = v.device
    S = torch.zeros(BC.NH, device=dev, dtype=torch.float64); Cn = torch.zeros(BC.NH, device=dev, dtype=torch.float64)
    model.eval()
    for s in range(a, b_, mb):
        o = torch.arange(s, min(b_, s + mb), device=dev)
        b, y, m = inp(v, o, period, freeze)
        with _amp(dev):
            out = model(b)
        oo = out.float().permute(0, 2, 1, 3)
        if task == "status":
            nll = F.cross_entropy(oo.reshape(-1, 3), y.clamp(min=0).reshape(-1), reduction="none").reshape(y.shape)
        else:
            mu = F.softplus(oo[..., 0]) + BC.EPS_MU
            nll = mu - y * torch.log(mu)
        S += (nll * m).sum((0, 2)).double(); Cn += m.sum((0, 2)).double()
    model.train()
    ok = Cn > 0
    return float((S[ok] / Cn[ok]).mean()) if ok.any() else float("nan")


def train_phase(make_model, inp, v, task, cfg, period, n_epochs, seed, mb, ckdir, phase, log=print, holdout=None, patience=None,
                check=None, origins=None, max_steps=None):
    """As C3 train_phase. Training rows: freeze = period end (each row's own causal prefix applies anyway); holdout rows: freeze =
    period end (= inner fit end). max_steps: profiling only (stops the epoch after that many optimizer updates, no checkpoint)."""
    dev = v.device
    tr = cfg["train"]
    cuda = dev.type == "cuda"
    torch.manual_seed(seed)
    model = make_model().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    ckdir = Path(ckdir); ckdir.mkdir(parents=True, exist_ok=True)
    last, bestp = ckdir / f"{phase}_last.pt", ckdir / f"{phase}_best.pt"
    hist, start, best_epoch, best_val = [], 0, 0, float("inf")
    if last.exists() and max_steps is None:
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
            if max_steps is not None and steps >= max_steps:
                break
            ob = order[s:s + E]
            opt.zero_grad(set_to_none=True)
            loss = accumulate(model, inp, v, task, period, b, ob, mb, scaler)
            if loss is None:
                continue
            tot += loss
            scaler.unscale_(opt)
            gn.append(torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"]).detach())
            sc = scaler.get_scale()
            scaler.step(opt); scaler.update()
            skipped += int(cuda and scaler.get_scale() < sc)
            steps += 1
        if cuda:
            torch.cuda.synchronize()
        tl = float(tot) / max(steps, 1)
        if not np.isfinite(tl):
            raise FloatingPointError(f"non-finite training loss at epoch {ep + 1}")
        gg = torch.stack(gn).float().cpu().numpy() if gn else np.zeros(0)
        fin = gg[np.isfinite(gg)]
        rec = dict(phase=phase, epoch=ep + 1, train_loss=tl, steps=steps, origins=min(len(order), steps * E), micro_batch=mb,
                   seconds=round(time.time() - t0, 3), amp_skipped_steps=skipped, nonfinite_grad_steps=int((~np.isfinite(gg)).sum()),
                   clipped_steps=int((fin > tr["grad_clip"]).sum()), grad_norm_median=float(np.median(fin)) if fin.size else None,
                   grad_norm_max=float(fin.max()) if fin.size else None)
        if max_steps is not None:
            hist.append(rec)
            return model, hist, ep + 1
        if holdout is not None:
            t1 = time.time()
            rec["holdout_loss"] = holdout_loss(model, inp, v, task, holdout, b, max(mb, 4) * 2)
            rec["holdout_seconds"] = round(time.time() - t1, 2)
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
def predict(model, inp, v, task, period, freeze, mb, flow_mask_fn=None):
    """Out-of-fold predictions for every origin of `period` with the profile frozen at `freeze` (the fold end).
    flow_mask_fn(o) -> (B, 96) bool: optional input corruption (robustness inference only)."""
    a, b_ = period
    dev = v.device
    model.eval()
    P, Y, M = [], [], []
    for s in range(a, b_, mb):
        o = torch.arange(s, min(b_, s + mb), device=dev)
        b, y, m = inp(v, o, period, freeze, None if flow_mask_fn is None else flow_mask_fn(o))
        with _amp(dev):
            out = model(b)
        P.append(to_output(out, task).cpu().numpy()); Y.append(y.cpu().numpy()); M.append(m.cpu().numpy())
    return np.concatenate(P), np.concatenate(Y), np.concatenate(M)


def autotune(make_model, inp, v, task, period, micro=BC.TRAIN["micro_batches"], frac=BC.TRAIN["mem_fraction"], log=print):
    """Largest micro-batch dividing the effective batch whose measured peak reserved memory (real forward/backward, real loss,
    real C5 inputs) stays below `frac` of VRAM. Returns (mb, rows)."""
    dev = v.device
    rows, best = [], None
    if dev.type != "cuda":
        return 4, [dict(micro_batch=4, status="cpu default")]
    total = torch.cuda.get_device_properties(dev).total_memory
    a, b = period
    for mb in micro:
        if BC.TRAIN["effective_batch"] % mb:
            continue
        model = None
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            model = make_model().to(dev)
            o = torch.arange(b - 2 * mb, b, device=dev) - 16
            for k in range(2):
                bb, y, m = inp(v, o[k * mb:(k + 1) * mb], period, b)
                with _amp(dev):
                    out = model(bb)
                masked_loss(out, y, m, task).backward()
                del bb, out
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_reserved()
            rows.append(dict(micro_batch=mb, peak_reserved_gb=peak / 2 ** 30, peak_alloc_gb=torch.cuda.max_memory_allocated() / 2 ** 30, status="ok"))
            if peak <= frac * total:
                best = mb
            if peak > frac * total / 2:
                break
        except Exception as e:                                          # noqa: BLE001  OOM isolated per candidate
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
