"""Frozen-checkpoint inference with input transforms (occlusion, corruption, graph replacement), reusing the C3 contract.

`inputs_hooked` is a line-for-line copy of baselines.data.neural_inputs with one addition: an optional `hook(b)` applied to the
loader batch (inputs only) before the 32 channels are assembled. Targets, target masks and populations are never touched.
With hook=None it is tested to be identical to the C3 function. Every frozen model is first required to REPRODUCE its stored
out-of-fold predictions on sample origins (checkpoint, fold-local statistics and window verified) before any transform is run.
"""

import json
from pathlib import Path

import numpy as np
import torch

from ..baselines import config as BC
from ..baselines import nets
from ..baselines.data import N_CTX, N_X
from ..baselines.train import to_output
from ..contract import spec
from ..validation import robustness as RB

MISSING = int(1 << spec.REL_BITS["missing"])


def inputs_hooked(v, t, lookback, period, task, hook=None):
    w = spec.WindowSpec(lookback=lookback, tasks=(task,))
    b = v.batch(t, "p", w, splits={"p": period})
    if hook is not None:
        b = hook(b, t)
    B, L, N = b["x_flow"].shape[:3]
    avail = b["m_flow_in"][:, :, None].expand(B, L, N)
    if "station_flow_mask" in b:
        avail = avail & b["station_flow_mask"]
    xf = torch.where(avail[..., None], b["x_flow"], torch.zeros((), device=t.device))
    rel = v.unpack_reliability(b["x_rel"])
    cls = torch.nn.functional.one_hot((b["x_status_class"].long() + 1).clamp(0, 3), 4).float()
    tm = b["x_time"][..., BC.TIME_COLS][:, :, None].expand(B, L, N, len(BC.TIME_COLS))
    x = torch.cat([xf, avail[..., None].float(), b["x_status"], b["m_status_in"][..., None].float(), b["x_age"][..., None], rel,
                   b["x_trips_since"][..., None], cls, tm], -1).permute(0, 2, 1, 3)
    tt = b["time_target_status" if task == "status" else "time_target"][..., BC.TIME_COLS].reshape(B, -1)
    ctx = torch.cat([v.static[None].expand(B, N, -1), tt[:, None].expand(B, N, tt.shape[-1])], -1)
    if task == "status":
        y, m = b["y_status"].long(), b["m_status"]
    else:
        y, m = b[f"y_{task}"], b[f"m_{task}"]
    assert x.shape[-1] == N_X and ctx.shape[-1] == N_CTX
    return x.contiguous(), ctx, y, m


# ------------------------------------------------------------------ input transforms (inputs only)
def status_missing(b, M):
    """M (B, L, N) bool torch: status feed unavailable at those rows (C2-E semantics)."""
    b = dict(b)
    b["m_status_in"] = b["m_status_in"] & ~M
    z = torch.zeros((), device=M.device)
    b["x_status"] = torch.where(M[..., None], z, b["x_status"])
    b["x_age"] = torch.where(M, z, b["x_age"])
    b["x_rel"] = torch.where(M, torch.full_like(b["x_rel"], MISSING), b["x_rel"])
    b["x_status_class"] = torch.where(M, torch.full_like(b["x_status_class"], -1), b["x_status_class"])
    b["x_trips_since"] = torch.where(M, z, b["x_trips_since"])
    return b


def flow_missing_rows(b, R):
    """R (B, L) bool: flow bins unavailable for the whole network (contract-native representation)."""
    b = dict(b)
    b["m_flow_in"] = b["m_flow_in"] & ~R
    b["x_flow"] = torch.where(R[..., None, None], torch.zeros((), device=R.device), b["x_flow"])
    return b


def flow_missing_cells(b, M):
    """M (B, L, N): per-station flow history removed via the C3 station flow-availability extension (x_flow_avail)."""
    b = dict(b)
    b["station_flow_mask"] = b.get("station_flow_mask", torch.ones_like(M)) & ~M
    return b


def occlusion_hook(k, what):
    """Remove the most recent k steps of `what` in {'flow', 'status', 'both'} for every station."""
    def hook(b, t):
        B, L, N = b["x_status"].shape[:3]
        R = torch.zeros(B, L, dtype=torch.bool, device=t.device); R[:, L - k:] = True
        if what in ("flow", "both"):
            b = flow_missing_rows(b, R)
        if what in ("status", "both"):
            b = status_missing(b, R[:, :, None].expand(B, L, N))
        return b
    return hook


def scenario_hook(name, p, dist, seed=0, flows_too=False):
    """C2-E registered scenario applied on the device (same deterministic masks as validation.robustness.corrupt_batch)."""
    def hook(b, t):
        B, L, N = b["x_status"].shape[:3]
        M = np.stack([RB.scenario_mask(name, L, N, int(o), seed, dist, **p) for o in t.tolist()])
        Mt = torch.as_tensor(M, device=t.device)
        b = status_missing(b, Mt)
        if name == "network_gap":
            b = flow_missing_rows(b, Mt.all(-1))
        elif flows_too:
            b = flow_missing_cells(b, Mt)
        b["_sim_mask"] = Mt
        return b
    return hook


# ------------------------------------------------------------------ frozen models
def load_model(job_dir, source, task, n, supports=None, device="cuda"):
    """C3: final_model.pt (refit on [0, E)); C3B: ckpt/inner_best.pt (inner training, no refit); C3B_control (B09NR): the C3 B09
    inner_best checkpoint named in its done.json. Returns model, cfg, phase."""
    jd = Path(job_dir)
    if source == "C3B_control":                                     # B09NR: C3 B09 inner checkpoint, evaluated without refit
        done = json.loads((jd / "done.json").read_text(encoding="utf-8"))
        cfg = BC.model_config("B09")
        model = nets.build(cfg, task, graph=None)
        sd = torch.load(Path(done["source"]["source"]) / "ckpt" / "inner_best.pt", map_location=device, weights_only=False)["model"]
        model.load_state_dict(sd)
        return model.to(device).eval(), cfg, "inner (no refit)"
    cfg = json.loads((jd / "config.json").read_text(encoding="utf-8"))
    if source == "C3":
        model = nets.build(cfg, task, graph=None)
        sd = torch.load(jd / "final_model.pt", map_location=device, weights_only=False)
        phase = "refit"
    else:
        from ..stgnn import models as MD
        model = MD.build(cfg, task, supports, n)
        sd = torch.load(jd / "ckpt" / "inner_best.pt", map_location=device, weights_only=False)["model"]
        phase = "inner"
    model.load_state_dict(sd)
    return model.to(device).eval(), cfg, phase


@torch.no_grad()
def infer(model, v, task, lookback, period, origins, hook=None, mb=8, amp=True):
    dev = v.device
    P, Y, Mk = [], [], []
    o_all = torch.as_tensor(np.asarray(origins), device=dev)
    for s in range(0, len(o_all), mb):
        o = o_all[s:s + mb]
        x, ctx, y, m = inputs_hooked(v, o, lookback, period, task, hook)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp and dev.type == "cuda"):
            out = model(x, ctx)
        P.append(to_output(out, task).float().cpu().numpy()); Y.append(y.cpu().numpy()); Mk.append(m.cpu().numpy())
    return np.concatenate(P), np.concatenate(Y), np.concatenate(Mk)


def verify_reproduction(model, v, task, lookback, period, stored, stored_origins, n=24, mb=8, tol=0.02):
    """Re-predict n origins (first, last and spread) and compare with the stored OOF predictions (mean-relative max error)."""
    idx = np.unique(np.r_[0, len(stored_origins) - 1, np.linspace(0, len(stored_origins) - 1, n).astype(int)])
    p, _, _ = infer(model, v, task, lookback, period, stored_origins[idx], None, mb)
    ref = stored[idx]
    err = float(np.abs(p - ref).max() / (np.abs(ref).mean() + 1e-6))
    return err <= tol, err
