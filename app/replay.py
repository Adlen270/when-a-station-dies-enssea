"""Historical-replay CPU inference with the frozen A3 RASP-Net checkpoints (UM-CLOSEOUT-01).

Reuses the frozen research code without modification: ContractData -> baselines.data.truncate/DevData -> validation.preprocess
.fit_fold_state(F4 end) -> architectures.features.make_banks / c5_inputs -> architectures.models.build -> baselines.train.to_output.
This is exactly the path of architectures.train.predict (used for the saved C5 development predictions), restricted to an explicit
origin list and run on CPU in float32 (the C5 run used CUDA fp16 autocast; see TOLERANCE).

Replay window: origins inside the F4 development validation month [26208, 29184) (August 2025). The profile/normalisation state is
frozen at the F4 training end 26208, as in the C5 F4 jobs and the C7 frozen portfolio. Rows >= 29184 (official validation/test) are
never loaded: the contract is truncated to the last row a replay target needs, and every origin is checked.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.architectures import config as AC
from src.architectures import features as FT
from src.architectures import models as M
from src.baselines import config as BC
from src.baselines.data import DevData, truncate
from src.baselines.train import to_output
from src.contract import spec
from src.contract.loader import ContractData
from src.validation import folds as F
from src.validation.preprocess import fit_fold_state

FIT_END = F.FOLDS["F4"]["train"][1]                  # 26208
PERIOD = tuple(F.FOLDS["F4"]["validation"])          # (26208, 29184): F4 development validation month
DEV_END = BC.DEV_END                                 # 29184: official validation starts here
TASKS = ("departures", "arrivals", "status")
H = tuple(BC.H)                                      # (1, 2, 4, 12) steps of 15 min
# CPU float32 vs saved predictions (CUDA fp16 autocast, values stored as float16 for counts; status stored float32/float16):
# counts |cpu - ref| <= ATOL + RTOL * |ref|; status probabilities |cpu - ref| <= PROB_ATOL. Declared before any comparison.
TOLERANCE = dict(count_atol=2e-2, count_rtol=2e-2, prob_atol=2e-2, min_pass_fraction=0.999)
ARCH_FIELDS = ("arch", "width", "local", "anchor", "attenuation", "graph", "lookback")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def registered_config(task):
    """The registered A3 reduced-capacity configuration (C5 principal run)."""
    return AC.arch_config("A3", "reduced")


def check_checkpoint_config(cfg_saved, task):
    """The job's saved config.json must describe the registered A3 architecture (fails closed on any difference)."""
    reg = registered_config(task)
    diff = {k: (cfg_saved.get(k), reg.get(k)) for k in ARCH_FIELDS if cfg_saved.get(k) != reg.get(k)}
    if diff or cfg_saved.get("id") != "A3" or cfg_saved.get("fold") != "F4" or cfg_saved.get("task") != task:
        raise SystemExit(f"STOP: checkpoint config is not the registered A3/F4/{task} model: {diff or cfg_saved.get('job')}")
    return reg


def checkpoint_paths(ck_root, task):
    d = Path(ck_root) / "A3" / task / "F4_s0"
    return d / "final_model.pt", d / "config.json"


def load_model(ck_root, task, N):
    """Frozen A3 checkpoint -> model in eval mode (strict state-dict load; no fallback of any kind)."""
    ck, cj = checkpoint_paths(ck_root, task)
    if not ck.exists() or not cj.exists():
        raise SystemExit(f"STOP: frozen checkpoint missing: {ck} (synthetic substitutes are not allowed)")
    cfg = json.loads(cj.read_text(encoding="utf-8"))
    check_checkpoint_config(cfg, task)
    model = M.build(registered_config(task), task, N)
    state = torch.load(ck, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, dict(task=task, checkpoint=str(ck), sha256=sha256(ck), n_params=M.n_params(model), job=cfg.get("job"),
                       job_key=cfg.get("key"), code_hash=cfg.get("code_hash"), data_hash=cfg.get("data_hash"))


def replay_origins(start=FIT_END, days=7, step=1):
    o = np.arange(start, start + days * 96, step, dtype=np.int64)
    if o.size == 0 or o[0] < PERIOD[0] or o[-1] >= PERIOD[1] or o[-1] + max(H) > DEV_END:
        raise SystemExit(f"STOP: replay origins must lie in the F4 development month {PERIOD} (no official validation/test rows)")
    return o


class Replay:
    """Frozen-pipeline context for one contract cache (CPU)."""

    def __init__(s, cache, origins, device="cpu", log=print):
        s.log = log
        full = ContractData(cache)
        s.N = full.N
        s.origins = np.asarray(origins, np.int64)
        end = int(s.origins.max()) + max(H) + 1                         # last row any replay target needs (< DEV_END)
        assert end <= DEV_END
        s.cal_full = np.asarray(full.calendar, np.float32)
        s.cd = truncate(full, end)
        s.ts = np.asarray(np.load(Path(cache) / "inputs" / "timestamps_utc.npy"))[:end]
        s.dd = DevData(s.cd, device, cal_full=s.cal_full)
        s.st = fit_fold_state(s.cd, FIT_END)
        s.v = s.dd.view(s.st)
        s.banks = {}

    def banks_for(s, task):
        """Same banks as architectures.features.make_banks (flow always; status for the status task), built once."""
        if "flow" not in s.banks:
            s.banks["flow"] = FT.ProfileBank(s.dd, "flow")
        if task == "status" and "status" not in s.banks:
            s.banks["status"] = FT.ProfileBank(s.dd, "status")
        return dict(s.banks)

    @torch.no_grad()
    def predict(s, model, task, batch=8):
        """Same steps as architectures.train.predict (period = F4 validation month, freeze = F4 training end), explicit origins."""
        banks = s.banks_for(task)
        P, Y, Mk = [], [], []
        for i in range(0, len(s.origins), batch):
            o = torch.as_tensor(s.origins[i:i + batch], device=s.dd.device)
            b, y, m = FT.c5_inputs(s.v, s.dd, banks, o, PERIOD, task, FIT_END)
            P.append(to_output(model(b), task).cpu().numpy()); Y.append(y.cpu().numpy()); Mk.append(m.cpu().numpy())
        return np.concatenate(P), np.concatenate(Y), np.concatenate(Mk)

    def indicators(s):
        """Input-availability indicators known at each origin t (no future information):
        net_flow_avail_q: network flow-feed availability over the last 16 bins (the RASP-Net attenuation q, network-wide);
        net_flow_last: flow bin t-1 available; st_observed: status observed at t (class known, 'missing' bit off);
        st_stale / st_closed: reliability bits at t; st_age_min: minutes since the last status report."""
        o = s.origins
        ftv = np.asarray(s.cd.flow_time_valid, bool)
        q = np.stack([ftv[t - AC.LOCAL_BINS:t].mean() for t in o]).astype(np.float32)
        rel = np.asarray(s.cd.reliability[o]).astype(np.uint8)
        bit = lambda name: ((rel >> spec.REL_BITS[name]) & 1).astype(bool)
        cls = np.asarray(s.cd.status_class[o])
        age = np.asarray(s.cd.age_min[o], np.float32)
        return dict(net_flow_avail_q=q, net_flow_last=ftv[o - 1], st_observed=(cls >= 0) & ~bit("missing"), st_stale=bit("stale"),
                    st_closed=bit("reported_closed") | bit("reported_partial"), st_age_min=age.astype(np.float16), st_class_now=cls.astype(np.int8))


def load_reference(ref_root, task, origins):
    """Saved C5 development predictions (predictions/A3/F4_<task>_s0.npz) restricted to the replay origins, or None."""
    p = Path(ref_root) / "predictions" / "A3" / f"F4_{task}_s0.npz"
    if not p.exists():
        return None, None
    z = np.load(p, allow_pickle=False)
    pos = {int(t): i for i, t in enumerate(z["origins"])}
    missing = [int(t) for t in origins if int(t) not in pos]
    if missing:
        raise SystemExit(f"STOP: reference predictions lack {len(missing)} replay origins (first {missing[:3]})")
    return np.asarray(z["values"], np.float32)[[pos[int(t)] for t in origins]], dict(path=str(p), sha256=sha256(p))


def compare(pred, ref, task, tol=TOLERANCE):
    d = np.abs(pred.astype(np.float64) - ref.astype(np.float64))
    if task == "status":
        ok = d <= tol["prob_atol"]
    else:
        ok = d <= tol["count_atol"] + tol["count_rtol"] * np.abs(ref)
    frac = float(ok.mean())
    return dict(task=task, cells=int(d.size), max_abs_diff=float(d.max()), mean_abs_diff=float(d.mean()),
                p999_abs_diff=float(np.quantile(d, 0.999)), within_tolerance_fraction=frac, passed=bool(frac >= tol["min_pass_fraction"]))
