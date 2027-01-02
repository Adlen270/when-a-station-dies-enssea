"""Builds a small C4 test fixture from the REAL station-subset cache (all 40,896 rows, a few stations): C3 and C3B output
directories in the exact store format (targets, predictions, MANIFEST, jobs with done/config/metrics, checkpoints, learned graphs).
Neural models are randomly initialised (no training); their stored predictions are produced by the C3 predict() path so that
frozen-checkpoint reproduction is exercised. Naive models use the C3 naive implementation. For tests only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.baselines import config as BC, nets, store
from src.baselines.runner import Runner
from src.baselines.train import predict
from src.contract import metrics as M
from src.stgnn import config as SC, diagnostics as DG, graph as SG, models as MD

FLOW = ("departures", "arrivals")


def fake_root(cache, full_root, out):
    """selected_stations / OD restricted to the subset stations (C1Data reads them from `root`)."""
    st = json.loads((Path(cache) / "SUBSET_STATIONS.json").read_text())
    out = Path(out); (out / "processed_flows").mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(Path(full_root) / "selected_stations_1200.csv").sort_values("node_index").reset_index(drop=True)
    sel.iloc[st].assign(node_index=range(len(st))).to_csv(out / "selected_stations_1200.csv", index=False)
    od = np.load(Path(full_root) / "processed_flows/OD_training_counts.npy", mmap_mode="r")
    np.save(out / "processed_flows/OD_training_counts.npy", np.asarray(od)[np.ix_(st, st)])
    return out, st


def c1data(cache, root, device="cpu"):
    """C1Data on a subset cache (patches the module station count while constructing)."""
    from src.research import common as RC
    n = np.load(Path(cache) / "static/capacity_ref.npy").shape[0]
    old = RC.N_ALL
    RC.N_ALL = n
    try:
        return RC.C1Data(cache, root, device=device)
    finally:
        RC.N_ALL = old


def _metrics(mid, task, fold, pred, y, m):
    rows = []
    for hi, h in enumerate(BC.H):
        mk = m[:, hi]
        if task == "status":
            v = M.brier(y[:, hi], pred[:, hi], mk & (y[:, hi] >= 0)); key = "brier"
        else:
            v = M.mae(y[:, hi].astype(np.float32), pred[:, hi], mk); key = "mae"
        rows.append(dict(model=mid, task=task, fold=fold, seed=0, horizon=h, population="full", metric=key, value=v))
    return pd.DataFrame(rows)


def _store(root, R, mid, task, fold, pred, y, m, jd, extra=None):
    ectx = R.eval_ctx(fold, task)
    tp = store.save_targets(root, fold, task, ectx.origins, y, ectx.masks)
    pp = store.save_oof(root, mid, fold, task, 0, ectx.origins, pred, dict(model=mid), "float32")
    store.append_manifest(root, pp, dict(model=mid, fold=fold, task=task, seed=0, shape="x".join(map(str, pred.shape)), dtype="float32", job_key="test"))
    jd.mkdir(parents=True, exist_ok=True)
    _metrics(mid, task, fold, pred, y, m).to_csv(jd / "metrics.csv", index=False)
    done = dict(job=f"{mid}/{task}/{fold}/s0", model=mid, task=task, fold=fold, seed=0, seconds=1.0,
                prediction_file=pp.relative_to(root).as_posix(), targets_file=tp.relative_to(root).as_posix(), **(extra or {}))
    (jd / "done.json").write_text(json.dumps(done), encoding="utf-8")


def build(cache, out, folds=("F1", "F2"), c3_models=("B01", "B02", "B05", "B06", "B09"), c3b=True):
    out = Path(out)
    c3, c3bd = out / "c3", out / "c3b"
    R = Runner(out / "rt", cache, device="cpu", log=lambda *_: None, settings=dict(models=[]))
    adj = np.asarray(R.cd.adjacency("distance"), np.float32)
    sup = SG.supports(adj)[0]
    for fold in folds:
        E = R.folds[fold]["train"][1]; ie = E - BC.INNER_STEPS
        val = tuple(R.folds[fold]["validation"])
        for task in FLOW + ("status",):
            for mid in c3_models:
                jd = c3 / "jobs" / mid / task / f"{fold}_s0"
                if mid == "B09":
                    cfg = BC.model_config("B09")
                    torch.manual_seed(0)
                    model = nets.build(cfg, task)
                    v = R.dd.view(R.fold_state(E))
                    pred, y, m = predict(model, v, task, cfg, val, 16)
                    jd.mkdir(parents=True, exist_ok=True); (jd / "ckpt").mkdir(exist_ok=True)
                    torch.save(model.state_dict(), jd / "final_model.pt")
                    torch.save(dict(model=model.state_dict(), epoch=1), jd / "ckpt" / "inner_best.pt")
                    (jd / "config.json").write_text(json.dumps(dict(cfg, code_hash=SC.C3_CODE_HASH)), encoding="utf-8")
                elif mid == "B06":
                    jd.mkdir(parents=True, exist_ok=True)
                    pred, y, m, _ = R._glm(mid, task, E, val, BC.model_config("B06"), jd)
                    (jd / "config.json").write_text(json.dumps(dict(BC.model_config(mid), code_hash=SC.C3_CODE_HASH)), encoding="utf-8")
                else:
                    pred, y, m, _ = R._naive(mid, task, E, val)
                    jd.mkdir(parents=True, exist_ok=True)
                    (jd / "config.json").write_text(json.dumps(dict(BC.model_config(mid), code_hash=SC.C3_CODE_HASH)), encoding="utf-8")
                _store(c3, R, mid, task, fold, np.asarray(pred, np.float32), y, m, jd)
    (c3 / "jobs" / "B08" / "departures" / "F1_s0" / "ckpt").mkdir(parents=True, exist_ok=True)       # interrupted job
    torch.save({}, c3 / "jobs" / "B08" / "departures" / "F1_s0" / "ckpt" / "inner_last.pt")
    (c3 / "ledger.json").write_text(json.dumps(dict(entries=[dict(what="x", seconds=10.0)])), encoding="utf-8")
    if c3b:
        fold = folds[0]
        E = R.folds[fold]["train"][1]; ie = E - BC.INNER_STEPS
        val = tuple(R.folds[fold]["validation"])
        v = R.dd.view(R.fold_state(ie))
        for task in FLOW:
            for mid in ("B13", "B14", "B15"):
                cfg = SC.model_config(mid)
                torch.manual_seed(0)
                model = MD.build(cfg, task, sup, R.cd.N)
                pred, y, m = predict(model, v, task, cfg, val, 8)
                jd = c3bd / "jobs" / mid / task / f"{fold}_s0"
                (jd / "ckpt").mkdir(parents=True, exist_ok=True)
                torch.save(dict(model=model.state_dict(), epoch=1), jd / "ckpt" / "inner_best.pt")
                (jd / "config.json").write_text(json.dumps(dict(cfg, code_hash="test")), encoding="utf-8")
                gl, _ = DG.learned_graph(model, R.dist, adj)
                if gl:
                    np.savez_compressed(jd / "graph_learned.npz", **{f"best_{k}": x for k, x in gl.items()}, **{f"last_{k}": x for k, x in gl.items()})
                _store(c3bd, R, mid, task, fold, np.asarray(pred, np.float32), y, m, jd, dict(epoch_cap=3, best_epoch=1, protocol="no_refit"))
            cfg = BC.model_config("B09")
            torch.manual_seed(0)
            model = nets.build(cfg, task)
            pred, y, m = predict(model, v, task, cfg, val, 16)
            jd = c3bd / "jobs" / "B09NR" / task / f"{fold}_s0"
            _store(c3bd, R, "B09NR", task, fold, np.asarray(pred, np.float32), y, m, jd,
                   dict(protocol="no_refit", source=dict(source=str(c3 / "jobs" / "B09" / task / f"{fold}_s0")), epoch_cap=3))
        (c3bd / "ledger.json").write_text(json.dumps(dict(entries=[])), encoding="utf-8")
    return R, c3, c3bd
