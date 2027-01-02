"""POST-01: reliability ablation of the frozen A3 flow checkpoints, normal q versus forced q = 1, no retraining.

Both arms are computed from ONE input batch per origin chunk (same corrupted inputs; targets and masks always from the clean
view, exactly as C6 predict_corrupted), so they differ only in the q gate of the local route (RASPNet.att). Checks:
  * checkpoint SHA-256 equals the closeout inventory, config equals arch_config('A3', 'reduced'), strict state-dict load;
  * targets / eligible cells equal the C3 targets ('full' population) for every fold x task;
  * clean inputs: predictions identical (<= EQ_TOL) wherever q == 1;
  * the normal arm reproduces the recorded C6 robustness metrics (relative <= PARITY_TOL) for every scenario.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..architectures import config as AC
from ..architectures import models as M
from ..baselines import evaluate as EV
from ..baselines.data import targets
from ..baselines.train import to_output
from ..campaign.inputs import c5_inputs_st, scenario_mask, stale_view
from ..validation import compare as CP
from . import config as C

EQ_TOL = 1e-6
PARITY_TOL = 1e-3
ARCH_FIELDS = ("arch", "width", "local", "anchor", "attenuation", "graph", "capacity", "lookback")


def check_a3_checkpoint(job_dir, task, fold):
    """STOP (ValueError) unless the job directory holds the frozen C5 A3 checkpoint for (task, fold)."""
    job_dir = Path(job_dir)
    cfg = json.loads((job_dir / "config.json").read_text(encoding="utf-8"))
    exp = AC.arch_config("A3", "reduced")
    bad = [k for k in ARCH_FIELDS if cfg.get(k) != exp.get(k)]
    if cfg.get("id", cfg.get("model")) != "A3" or cfg.get("task") != task or cfg.get("fold") != fold or bad:
        raise ValueError(f"STOP: {job_dir} is not the C5 A3 {task}/{fold} reduced checkpoint (fields {bad})")
    sh = C.sha256(job_dir / "final_model.pt")
    if sh != C.A3_CKPT_SHA[(task, fold)]:
        raise ValueError(f"STOP: {job_dir}/final_model.pt SHA-256 {sh[:16]} differs from the frozen inventory")
    return dict(config=cfg, sha256=sh)


def load_a3(job_dir, task, n, device):
    model = M.build(AC.arch_config("A3", "reduced"), task, n).to(device)
    model.load_state_dict(torch.load(Path(job_dir) / "final_model.pt", map_location=device, weights_only=True), strict=True)
    model.eval()
    return model


@torch.no_grad()
def predict_pair(model, v, dd, banks, task, period, freeze, scenario, mb=32):
    """-> normal (B,H,N), forced (B,H,N), y, m (numpy), q (B,) network q per origin (checked identical across stations)."""
    a, b_ = period
    dev = v.flow_mean.device
    keep0, k = scenario_mask(scenario, torch.arange(1, device=dev), v.N, AC.LOOKBACK, None, 0)
    vs = stale_view(v, k)
    Pn, Pf, Y, Mk, Q = [], [], [], [], []
    for s in range(a, b_, mb):
        o = torch.arange(s, min(b_, s + mb), device=dev)
        keep = keep0.expand(len(o), -1, -1)
        bb, _, _ = c5_inputs_st(vs, dd, banks, o, period, task, freeze, None if bool(keep.all()) else keep)
        y, m = targets(v, o, b_, task)
        q = bb["q"].float()
        if not torch.equal(q, q[:, :1].expand_as(q)):
            raise ValueError("q differs across stations (expected the network-wide A3 q)")
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            model.att = True
            on = model(bb)
            model.att = False
            of = model(bb)
        model.att = True
        Pn.append(to_output(on, task).cpu().numpy()); Pf.append(to_output(of, task).cpu().numpy())
        Y.append(y.cpu().numpy()); Mk.append(m.cpu().numpy()); Q.append(q[:, 0].cpu().numpy())
    return np.concatenate(Pn), np.concatenate(Pf), np.concatenate(Y), np.concatenate(Mk), np.concatenate(Q)


def pooled_metrics(extras, h=None):
    s = sum(np.asarray(extras[f"boot_full_h{x}"]).sum(0) for x in (h or AC.H))
    return {k: float(v) for k, v in CP.reg_metrics(s).items()}


def run_unit(r, task, fold, job_dir, out_dir, pred_dir=None, c6_ref=None, mb=32, log=print):
    """One (task, fold): both arms x scenarios. Writes eval_extras / metrics per (scenario, arm) and done.json. Resumable."""
    out_dir = Path(out_dir)
    done_p = out_dir / "done.json"
    ck = check_a3_checkpoint(job_dir, task, fold)
    key = dict(experiment="POST-01", task=task, fold=fold, ckpt_sha256=ck["sha256"], scenarios=list(C.Q_SCENARIOS), c5_code=r.code5,
               data=r.data, split=r.split, version=C.VERSION)
    if done_p.exists() and json.loads(done_p.read_text(encoding="utf-8")).get("key") == key:
        return json.loads(done_p.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    E = r.folds[fold]["train"][1]
    val = tuple(r.folds[fold]["validation"])
    v = r.dd.view(r.fold_state(E))
    model = load_a3(job_dir, task, r.cd.N, r.dd.device)
    ectx = r.eval_ctx(fold, task)
    res, checks = {}, {}
    for sc in C.Q_SCENARIOS:
        pn, pf, y, m, q = predict_pair(model, v, r.dd, r.banks(), task, val, E, sc, mb)
        ident = r.verify_job_targets(fold, task, y, m)                       # identical cells and targets (C3 'full')
        lt1 = q < 1
        chk = dict(target_identity=ident, origins=int(len(q)), q_mean=float(q.mean()), q_min=float(q.min()),
                   frac_origins_q_lt_1=float(lt1.mean()), max_abs_diff_all=float(np.abs(pn - pf).max()),
                   max_abs_diff_q_eq_1=float(np.abs(pn[~lt1] - pf[~lt1]).max()) if (~lt1).any() else None)
        if sc == "clean":
            chk["clean_equality_where_q_eq_1"] = chk["max_abs_diff_q_eq_1"] is None or chk["max_abs_diff_q_eq_1"] <= EQ_TOL
            if not chk["clean_equality_where_q_eq_1"]:
                raise ValueError(f"STOP: {task}/{fold}: q = 1 cells differ between arms ({chk['max_abs_diff_q_eq_1']:.3g})")
        for arm, p in (("normal", pn), ("forced_q1", pf)):
            rows, extras = EV.evaluate(ectx, p.astype(np.float32), y, m, dict(model=f"A3[{arm}]", task=task, fold=fold, seed=0))
            np.savez_compressed(out_dir / f"eval_extras_{sc}_{arm}.npz", **extras)
            pd.DataFrame(rows).to_csv(out_dir / f"metrics_{sc}_{arm}.csv", index=False)
            res[f"{sc}/{arm}"] = pooled_metrics(extras)
            if pred_dir is not None:
                Path(pred_dir).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(Path(pred_dir) / f"{task}_{fold}_{sc}_{arm}.npz", values=p.astype(np.float16), q=q.astype(np.float32))
        if c6_ref is not None:
            ref = c6_ref["results"][sc]
            got = res[f"{sc}/normal"]
            rel = {k: abs(got[k] - ref[k]) / abs(ref[k]) for k in ("mae", "rmse", "poisson_deviance")}
            chk["c6_parity_rel"] = rel
            chk["c6_parity_ok"] = max(rel.values()) <= PARITY_TOL
        checks[sc] = chk
        log(f"    POST-01 {task}/{fold}/{sc}: q<1 on {chk['frac_origins_q_lt_1']:.1%} of origins; MAE normal "
            f"{res[f'{sc}/normal']['mae']:.4f}, forced {res[f'{sc}/forced_q1']['mae']:.4f}")
    parity = all(c.get("c6_parity_ok", True) for c in checks.values())
    rec = dict(key=key, label=C.LABEL, task=task, fold=fold, results=res, checks=checks, c6_parity_ok=parity,
               seconds=round(time.time() - t0, 1), checkpoint=str(job_dir), note=C.PROTOCOL_NOTES["POST-01"])
    (done_p.with_suffix(".tmp")).write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    done_p.with_suffix(".tmp").replace(done_p)
    if not parity:
        raise ValueError(f"STOP: POST-01 {task}/{fold}: the normal arm does not reproduce the C6 robustness metrics "
                         f"(tolerance {PARITY_TOL}); results kept for review, comparisons withheld")
    return rec
