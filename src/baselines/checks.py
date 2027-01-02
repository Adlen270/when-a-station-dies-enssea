"""Adversarial contract checks on the ACTUAL C3 training path (neural inputs, tabular features, naive predictors, targets,
fold-local fitting, losses/gradients, availability extension, coverage). Used by tests (synthetic data) and by the L4 pilot
(real cache, station subset in memory, CPU and GPU). Any failure is critical: training is blocked (fail closed).
"""

import numpy as np
import torch

from ..contract import spec
from ..validation import audit as A
from ..validation.preprocess import fit_fold_state
from . import config as C
from . import naive, nets
from .data import DevData, assert_tab_causal, neural_inputs, tab_features, tab_source_offsets, targets
from .train import masked_loss


def _eq(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def _leaky_feature(v, t, h):
    """Deliberately illegal: reads the flow target bin t+h-1 (used to prove the perturbation test detects leakage)."""
    from .data import P0
    return v.t["flows"][t + h - 1 + P0].float()


def run(d, period_train_end, val_period, device="cpu", lookback=16, log=print):
    """d: in-memory ContractData (small N). period_train_end = fold training end E; val_period = outer month (a, b)."""
    res = []

    def rec(name, ok, detail=""):
        res.append(dict(check=name, passed=bool(ok), detail=str(detail)[:300]))
        log(f"    [{'ok' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail and not ok else ""))

    E = period_train_end
    ie = E - min(C.INNER_STEPS, E // 4)
    st = fit_fold_state(d, E)
    dd = DevData(d, device)
    v = dd.view(st)
    rec("protected rows absent (T <= DEV_END)", dd.T <= C.DEV_END, dd.T)
    b0 = dd.base.batch(torch.arange(5, 7), "p", spec.WindowSpec(lookback=4, tasks=("departures",)), splits={"p": (0, E)})
    rec("base statistics fail closed (NaN without fold view)", bool(torch.isnan(b0["x_flow"]).any()))
    dev = dd.device
    t = torch.as_tensor([val_period[0], val_period[0] + 5, val_period[0] + 40], device=dev)
    # 1) future invariance of every input path: flow bins >= t and instants >= t+1 randomised
    worst = []
    for tt in t.tolist():
        e = A.perturb_after(d, flow_from=tt, inst_from=tt + 1)
        de = DevData(e, device); ve = de.view(st)
        o = torch.as_tensor([tt], device=dev)
        ok = True
        for task in C.TASKS:
            ok &= _eq(neural_inputs(v, o, lookback, val_period, task)[:2], neural_inputs(ve, o, lookback, val_period, task)[:2])
            ok &= _eq(neural_inputs(v, o, 672, val_period, task)[:2], neural_inputs(ve, o, 672, val_period, task)[:2])
            for h in C.H:
                ok &= torch.equal(tab_features(v, o, h, task), tab_features(ve, o, h, task))
            prof = naive.fit_profile(v, dd.key, E); profe = naive.fit_profile(ve, de.key, E)
            for mid in ("B01", "B02", "B03", "B04", "B05"):
                ok &= torch.equal(naive.predict(mid, v, dd.key, prof, o, task)[0], naive.predict(mid, ve, de.key, profe, o, task)[0])
        worst.append(ok)
        if tt == t[0].item():
            leak_detected = not torch.equal(_leaky_feature(v, o, 4), _leaky_feature(ve, o, 4))
    rec("inputs/features/naive predictions invariant to future rows", all(worst))
    rec("planted leaky feature is detected by the perturbation test", leak_detected)
    # 2) target indexing: flow target = flows[t+h-1], status = class[t+h]
    ok = True
    o = torch.as_tensor([val_period[0] + 3], device=dev)
    for task in C.TASKS:
        y, m = targets(v, o, val_period[1], task)
        for hi, h in enumerate(C.H):
            if task == "status":
                k = int(o) + h; ref = np.asarray(d.status_class[k]).astype(np.int64); mm = np.asarray(d.cls_valid[k]) & (ref >= 0)
                ok &= np.array_equal(y[0, hi].cpu().numpy()[mm], ref[mm]) and np.array_equal(m[0, hi].cpu().numpy(), mm)
            else:
                k = int(o) + h - 1; ref = np.asarray(d.flows[k])[:, spec.FLOW_CHANNELS.index(task)]
                ok &= (not bool(d.flow_time_valid[k])) or np.array_equal(y[0, hi].cpu().numpy(), ref.astype(np.float32))
        b = v.batch(o, "p", spec.WindowSpec(lookback=4, tasks=(task,)), splits={"p": val_period})
        ok &= torch.equal(y, b["y_status"].long() if task == "status" else b[f"y_{task}"]) and torch.equal(m, b[f"m_{task}"])
    rec("target indexes (flow t+h-1, status t+h) and parity with DeviceContract.batch", ok)
    # 3) target poisoning outside the period: targets at/after the period end never enter (sanitised, masked)
    o = torch.arange(E - 6, E, device=dev)
    e = A.perturb_after(d, flow_from=E, inst_from=E)
    ve = DevData(e, device).view(st)
    ok = True
    for task in C.TASKS:
        ok &= _eq(targets(v, o, E, task), targets(ve, o, E, task))
    rec("targets beyond the training end are masked and sanitised", ok)
    # 4) train-only fitting: fold state, profile and GLM standardiser invariant to rows >= fit end
    e = A.perturb_after(d, flow_from=ie, inst_from=ie)
    st_e = fit_fold_state(e, ie)
    ok = fit_fold_state(d, ie).fingerprint() == st_e.fingerprint()
    de = DevData(e, device)
    ve, vi = de.view(st_e), dd.view(fit_fold_state(d, ie))
    p1, p2 = naive.fit_profile(vi, dd.key, ie), naive.fit_profile(ve, de.key, ie)
    ok_prof = torch.equal(p1["flow"], p2["flow"]) and torch.equal(p1["status"], p2["status"])
    from . import glm
    s1 = glm.standardiser(vi, 0, ie, "departures", 64); s2 = glm.standardiser(ve, 0, ie, "departures", 64)
    ok_std = all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(s1, s2))
    rec("fold/inner-local preprocessing, profile and GLM standardisation use rows < fit end only", ok and ok_prof and ok_std,
        dict(state=ok, profile=ok_prof, standardiser=ok_std))
    # 5) held-out (inner holdout) outcomes cannot influence a training step on [0, ie)
    torch.manual_seed(0)
    cfg = dict(C.model_config("B09"), lookback=lookback)
    grads = []
    for vv in (vi, ve):
        torch.manual_seed(0)
        mdl = nets.build(cfg, "departures").to(dev)
        o = torch.arange(ie - 8, ie, device=dev)
        x, ctx, y, m = neural_inputs(vv, o, lookback, (0, ie), "departures")
        masked_loss(mdl(x, ctx), y, m, "departures").backward()
        grads.append(torch.cat([p.grad.flatten() for p in mdl.parameters()]))
    rec("training gradients invariant to inner-holdout outcomes", torch.equal(grads[0], grads[1]))
    # 6) flow-availability extension
    o = torch.as_tensor([val_period[0] + 7], device=dev)
    x, *_ = neural_inputs(v, o, lookback, val_period, "departures")
    b = v.batch(o, "p", spec.WindowSpec(lookback=lookback, tasks=("departures",)), splits={"p": val_period})
    ok = torch.equal(x[0, :, :, 2].bool(), b["m_flow_in"][0][None].expand(d.N, lookback))
    sm = torch.ones(1, lookback, d.N, dtype=torch.bool, device=dev); sm[0, :, 0] = False
    x2, *_ = neural_inputs(v, o, lookback, val_period, "departures", station_flow_mask=sm)
    ok &= bool((x2[0, 0, :, :3] == 0).all()) and torch.equal(x2[0, 1:], x[0, 1:])
    rec("flow-availability channel = time validity; station masking zeroes only that station's flow history", ok)
    # 6b) availability is strictly causal: flipping ONLY the flow-validity of bins >= t (i.e. the future target availability)
    #     changes the target masks but leaves every input channel unchanged
    ok, reached = True, False
    for tt in (val_period[0] + 7, val_period[0] + 50):
        e = A.perturb_after(d, flow_from=tt, inst_from=d.T, arrays=("flow_time_valid",))
        ve = DevData(e, device).view(st)
        o = torch.as_tensor([tt], device=dev)
        for task in ("departures", "arrivals"):
            for L_ in (lookback, 672):
                a1, a2 = neural_inputs(v, o, L_, val_period, task), neural_inputs(ve, o, L_, val_period, task)
                ok &= _eq(a1[:2], a2[:2])
                reached |= not torch.equal(a1[3], a2[3])
            for h in C.H:
                ok &= torch.equal(tab_features(v, o, h, task), tab_features(ve, o, h, task))
    rec("flow-availability inputs invariant to future target availability (target masks do change)", ok and reached,
        dict(inputs_invariant=ok, target_mask_changed=reached))
    # 6c) seasonal anchors: declared source offsets <= origin for every horizon, and the guard rejects an anchor past the origin
    try:
        assert_tab_causal()
        ok = True
    except AssertionError:
        ok = False
    try:
        assert_tab_causal((97,)); guard = False                         # h=97 would read the day anchor at the origin bin
    except AssertionError:
        guard = True
    offs = {h: (max(max(x) for x in tab_source_offsets(h)[0].values()), max(max(x) for x in tab_source_offsets(h)[1].values())) for h in C.H}
    rec("seasonal anchors: max source offset flow <= -1, status <= 0 for every horizon; guard rejects a violating anchor",
        ok and guard, offs)
    # 7) loss hand checks
    mu = torch.nn.functional.softplus(torch.tensor([0.0, 1.0])) + C.EPS_MU
    o4 = torch.zeros(1, 1, C.NH, 1); o4[0, 0, 0, 0] = 0.0; o4[0, 0, 1, 0] = 1.0
    y4 = torch.zeros(1, C.NH, 1); y4[0, 0, 0] = 2.0; m4 = torch.zeros(1, C.NH, 1, dtype=torch.bool); m4[0, 0, 0] = True; m4[0, 1, 0] = True
    want = ((mu[0] - 2 * torch.log(mu[0])) + mu[1]) / 2
    ok = abs(float(masked_loss(o4, y4, m4, "departures")) - float(want)) < 1e-6
    lg = torch.zeros(1, 1, C.NH, 3); lg[0, 0, 0] = torch.tensor([2.0, 0.0, -1.0])
    ys = torch.full((1, C.NH, 1), -1, dtype=torch.long); ys[0, 0, 0] = 0; ms = ys >= 0
    ok &= abs(float(masked_loss(lg, ys, ms, "status")) - float(-torch.log_softmax(torch.tensor([2.0, 0.0, -1.0]), 0)[0])) < 1e-6
    rec("masked Poisson NLL and cross-entropy equal hand computations (zero-valid horizons excluded)", ok)
    # 8) architecture causality guards
    tcn = nets.build(C.model_config("B10"), "departures")
    rec("TCN receptive field covers the lookback; patch anchors causal", tcn.receptive_field() >= 96 and nets.build(C.model_config("B11"), "status") is not None)
    return res


def parity(d, E, val_period, lookback=16):
    """CPU vs CUDA equality of the C3 input/target/naive paths on the same data (max abs difference)."""
    st = fit_fold_state(d, E)
    out = {}
    vs = {dv: DevData(d, dv).view(st) for dv in ("cpu", "cuda")}
    o = {dv: torch.arange(val_period[0], val_period[0] + 6, device=dv) for dv in vs}
    for task in C.TASKS:
        a = [neural_inputs(vs[dv], o[dv], lookback, val_period, task) for dv in vs]
        out[f"neural_{task}"] = max(float((x.cpu().float() - y.cpu().float()).abs().max()) for x, y in zip(a[0], a[1]))
        out[f"tab_{task}"] = max(float((tab_features(vs["cpu"], o["cpu"], h, task) - tab_features(vs["cuda"], o["cuda"], h, task).cpu()).abs().max()) for h in C.H)
        keys = {dv: DevData(d, dv).key for dv in vs}
        pr = {dv: naive.fit_profile(vs[dv], keys[dv], E) for dv in vs}
        out[f"naive_{task}"] = max(float((naive.predict(m, vs["cpu"], keys["cpu"], pr["cpu"], o["cpu"], task)[0]
                                          - naive.predict(m, vs["cuda"], keys["cuda"], pr["cuda"], o["cuda"], task)[0].cpu()).abs().max())
                                   for m in ("B01", "B02", "B03", "B04", "B05"))
    return out
