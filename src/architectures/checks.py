"""Adversarial checks on the ACTUAL C5 input/training path (fail closed). Run by tests on synthetic data and by MODE='profile'
on a real-cache station subset (CPU, plus CPU/GPU parity on the L4). Complements the C3 contract and boundary checks."""

import numpy as np
import torch

from ..baselines.data import P0, DevData, targets
from ..baselines.train import masked_loss
from ..validation import audit as A
from ..validation.preprocess import fit_fold_state
from . import config as C
from . import features as FT
from . import models as M
from . import train as TR

KEYS = ("x", "ctx", "hb", "r", "loc", "q", "p0")


def _same(a, b, keys=KEYS):
    return all(torch.equal(a[k], b[k]) for k in keys)


def _inputs(dd, st, t, period, task, freeze, fm=None):
    v = dd.view(st)
    return FT.c5_inputs(v, dd, FT.make_banks(dd, (task,)), t, period, task, freeze, fm)[0]


def run(d, E, val, device="cpu", log=print):
    """d: in-memory ContractData (small N); E: fold training end; val: outer evaluation window (a, b)."""
    res = []

    def rec(name, ok, detail=""):
        res.append(dict(check=name, passed=bool(ok), detail=str(detail)[:300]))
        log(f"    [{'ok' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail and not ok else ""))

    ie = E - min(C.INNER_STEPS, E // 4)
    st, st_in = fit_fold_state(d, E), fit_fold_state(d, ie)
    dd = DevData(d, device)
    dev = dd.device
    rec("protected rows absent (T <= DEV_END)", dd.T <= C.DEV_END, dd.T)

    # 1) future invariance: every C5 input at origin t is unchanged when flow bins >= t and instants >= t+1 are randomised,
    #    for training rows (freeze = window end > t: causal prefix) and frozen evaluation rows (freeze = E <= t).
    ok, leak = True, False
    for tt, freeze, period in ((ie - 30, ie, (0, ie)), (E - 40, E, (0, E)), (val[0] + 5, E, val), (val[0] + 60, E, val)):
        e = A.perturb_after(d, flow_from=tt, inst_from=tt + 1)
        de = DevData(e, device)
        o = torch.as_tensor([tt], device=dev)
        for task in C.TASKS:
            a, b = _inputs(dd, st, o, period, task, freeze), _inputs(de, st, o, period, task, freeze)
            ok &= _same(a, b)
        # planted leak: a profile queried with a cutoff after the target bin must be detected by the same perturbation
        bk, bke = FT.make_banks(dd, ("departures",)), FT.make_banks(de, ("departures",))
        key = dd.key[o + 3 + P0].long()
        leak |= not torch.equal(bk["flow"].query(key, o + 4)[0], bke["flow"].query(key, o + 4)[0])
    rec("C5 inputs (x, ctx, anchors, profile, R, local anomaly, q, p0) invariant to rows after the origin", ok)
    rec("planted leaky profile cutoff (after the target bin) is detected", leak)

    # 2) profile freeze: holdout / evaluation rows read the profile frozen at the fit end (invariant to every row >= fit end)
    ok = True
    for fit_end, o_ in ((ie, ie + 20), (E, val[0] + 30)):
        e = A.perturb_after(d, flow_from=fit_end, inst_from=fit_end)
        de = DevData(e, device)
        o = torch.as_tensor([o_], device=dev)
        for task in C.TASKS:
            kind = "status" if task == "status" else "flow"
            a =_inputs(dd, st, o, (fit_end, fit_end + 200), task, fit_end)
            b = _inputs(de, st, o, (fit_end, fit_end + 200), task, fit_end)
            ok &= torch.equal(a["p0"], b["p0"]) and torch.equal(a["hb"][..., -(5 if kind == "status" else 4):],
                                                                 b["hb"][..., -(5 if kind == "status" else 4):])
    rec("profile at holdout/evaluation rows frozen at the fit end (inner end / fold end)", ok)

    # 3) training gradient invariant to inner-holdout outcomes (rows >= ie), C5 path, all three architectures
    e = A.perturb_after(d, flow_from=ie, inst_from=ie)
    de = DevData(e, device)
    ok = True
    for mid in C.PRINCIPAL:
        for task in ("departures", "status"):
            gs = []
            for dd_ in (dd, de):
                v = dd_.view(st_in)
                torch.manual_seed(0)
                net = M.build(C.arch_config(mid), task, d.N).to(dev)
                o = torch.arange(ie - 8, ie, device=dev)
                b, y, m = FT.c5_inputs(v, dd_, FT.make_banks(dd_, (task,)), o, (0, ie), task, ie)
                masked_loss(net(b), y, m, task).backward()
                gs.append(torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None]))
            ok &= torch.equal(gs[0], gs[1])
    rec("training gradients invariant to inner-holdout outcomes (A1, A2, A3)", ok)

    # 4) real zero vs missing: a valid zero count is an observation (availability 1, negative anomaly), a missing bin is masked
    o = torch.as_tensor([val[0] + 10], device=dev)
    fv = np.asarray(d.flow_time_valid).copy(); fl = np.asarray(d.flows).copy()
    t0 = int(o) - 1
    fl[t0] = 0; fv[t0] = True
    e = A.perturb_after(d, flow_from=d.T, inst_from=d.T); e.flows, e.flow_time_valid = fl, fv
    z = _inputs(DevData(e, device), st, o, val, "departures", E)
    fv2 = fv.copy(); fv2[t0] = False
    e2 = A.perturb_after(d, flow_from=d.T, inst_from=d.T); e2.flows, e2.flow_time_valid = fl, fv2
    mm = _inputs(DevData(e2, device), st, o, val, "departures", E)
    ok = bool((z["loc"][0, :, -1, 2] == 1).all() and (z["loc"][0, :, -1, :2] <= 0).all()
              and (mm["loc"][0, :, -1] == 0).all() and float(mm["q"][0, 0]) < float(z["q"][0, 0]))
    rec("real zero demand distinguished from a missing measurement (availability, anomaly, q)", ok)

    # 5) corruption invariance: with the last k bins masked, inputs ignore the values in those bins
    ok = True
    for k in (4, 12):
        o = torch.as_tensor([val[0] + 40], device=dev)
        fm = torch.ones(1, C.LOOKBACK, dtype=torch.bool, device=dev); fm[:, -k:] = False
        e = A.perturb_after(d, flow_from=int(o) - k, inst_from=d.T, arrays=("flows",))
        for task in C.TASKS:
            a = _inputs(dd, st, o, val, task, E, fm); b = _inputs(DevData(e, device), st, o, val, task, E, fm)
            ok &= _same(a, b)
            ok &= bool((a["x"][0, :, -k:, :3] == 0).all())
            reached = not _same(_inputs(dd, st, o, val, task, E), _inputs(DevData(e, device), st, o, val, task, E), ("x", "r", "loc"))
            ok &= reached                                                   # the same perturbation is visible without the mask
    rec("masked (corrupted) recent bins never reach any input (k = 4, 12); visible when unmasked", ok)

    # 6) effective-batch gradient accumulation: micro-batch 2 == 8 (one optimizer step), all architectures. Strict audit in FP32
    #    (autocast disabled, on the check device incl. CUDA), relative gradient-norm tolerance 1e-4 as in C3; AMP is audited apart (6b).
    ok, worst = True, 0.0
    v = dd.view(st)
    banks = FT.make_banks(dd, C.TASKS)
    ob = torch.arange(E - 200, E - 192, device=dev)

    def grads(mid, task, mb, amp):
        inp = lambda vv, t, period, freeze, fm=None: FT.c5_inputs(vv, dd, banks, t, period, task, freeze, fm)
        torch.manual_seed(0)
        net = M.build(C.arch_config(mid), task, d.N).to(dev)
        loss = TR.accumulate(net, inp, v, task, (0, E), E, ob, mb, amp=amp)
        return loss, torch.cat([p.grad.flatten().float() for p in net.parameters() if p.grad is not None])
    amp_rows = []
    for mid in C.PRINCIPAL:
        for task in ("arrivals", "status"):
            _, g2 = grads(mid, task, 2, False); _, g8 = grads(mid, task, 8, False)
            rel = float((g2 - g8).norm() / g8.norm().clamp_min(1e-12))
            worst = max(worst, rel); ok &= rel <= 1e-4 and bool(torch.isfinite(g8).all())
            if dev.type == "cuda":                                          # 6b) diagnostic: AMP (fp16 autocast) vs FP32, same batch
                la, ga = grads(mid, task, 8, True); lf, gf = grads(mid, task, 8, False)
                amp_rows.append(dict(model=mid, task=task, loss_rel=float(abs(la - lf) / abs(lf).clamp_min(1e-12)),
                                     grad_rel=float((ga - gf).norm() / gf.norm().clamp_min(1e-12)),
                                     finite=bool(torch.isfinite(la) and torch.isfinite(ga).all())))
    rec("micro-batch accumulation equals the single effective-batch gradient (FP32, rel. grad norm <= 1e-4)", ok, f"worst {worst:.2e}")
    if amp_rows:
        fin = all(r["finite"] for r in amp_rows)
        rec("AMP diagnostic: fp16-autocast loss and gradients finite (relative differences to FP32 recorded, not thresholded)", fin,
            "; ".join(f"{r['model']}/{r['task']} loss {r['loss_rel']:.1e} grad {r['grad_rel']:.1e}" for r in amp_rows))
        res[-1]["amp"] = amp_rows

    # 7) finite outputs and the RASP anchor: at initialisation the flow mean equals the causal profile rate (corrections ~ 0)
    o = torch.arange(val[0], val[0] + 4, device=dev)
    ok_f, ok_a = True, True
    for mid in C.PRINCIPAL:
        for task in C.TASKS:
            b, y, m = FT.c5_inputs(v, dd, banks, o, val, task, E)
            out = M.build(C.arch_config(mid), task, d.N).to(dev)(b)
            ok_f &= bool(torch.isfinite(out).all())
            if mid == "A3" and task != "status":
                mu = TR.to_output(out, task).permute(0, 2, 1)                              # (B, N, H)
                ok_a &= bool(torch.allclose(mu, b["p0"] + 1e-6, rtol=0.05, atol=1e-3))
    rec("finite outputs for every architecture and task", ok_f)
    rec("RASP flow mean at initialisation = causal profile anchor (inverse softplus exact)", ok_a)
    return res


def parity(d, E, val):
    """CPU vs CUDA max abs difference of the C5 inputs and of each architecture's forward pass (float32, no autocast)."""
    st = fit_fold_state(d, E)
    out = {}
    dds = {dv: DevData(d, dv) for dv in ("cpu", "cuda")}
    for task in C.TASKS:
        ins = {}
        for dv, dd in dds.items():
            o = torch.arange(val[0], val[0] + 4, device=dv)
            ins[dv] = FT.c5_inputs(dd.view(st), dd, FT.make_banks(dd, (task,)), o, val, task, E)[0]
        out[f"inputs_{task}"] = max(float((ins["cpu"][k].float() - ins["cuda"][k].cpu().float()).abs().max()) for k in KEYS)
        for mid in C.PRINCIPAL:
            torch.manual_seed(0)
            net = M.build(C.arch_config(mid), task, d.N)
            sd = net.state_dict()
            a = net(ins["cpu"])
            net2 = M.build(C.arch_config(mid), task, d.N).cuda(); net2.load_state_dict(sd)
            out[f"{mid}_{task}"] = float((a - net2(ins["cuda"]).cpu()).abs().max())
    return out
