"""B07: GPU XGBoost, one booster per task and horizon (count:poisson / multi:softprob), fitted on tabular features that are
streamed chunk-by-chunk from device memory into a QuantileDMatrix (no full expanded table in host RAM).

Protocol per fold: inner fit on origins [0, E-1344) with fold-inner preprocessing, early stopping on the purged 14-day inner
holdout (its own task loss: poisson-nloglik / mlogloss); refit on [0, E) with fold preprocessing for best_iteration+1 rounds.
Scientific fits require device='cuda' (no silent CPU fallback); CPU only for local code tests.
"""

import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import config as C
from .data import origin_chunks, tab_features, targets


def _cupy():
    try:
        import cupy
        return cupy
    except Exception:                                                     # pragma: no cover - depends on the runtime
        return None


def _rows(v, t, h, hi, task, end):
    X = tab_features(v, t, h, task)
    y, m = targets(v, t, end, task)
    mm = m[:, hi]
    return X[mm], y[:, hi][mm].float()


def make_iter(v, a, b, h, task, end, chunk, gpu):
    import xgboost as xgb
    cp = _cupy() if gpu else None
    hi = C.H.index(h)

    class It(xgb.DataIter):
        def __init__(s):
            s.starts = list(range(a, b, chunk)); s.i = 0; s.rows = 0
            super().__init__(cache_prefix=None)

        def next(s, input_data):
            while s.i < len(s.starts):
                st = s.starts[s.i]; s.i += 1
                t = torch.arange(st, min(b, st + chunk), device=v.device)
                X, y = _rows(v, t, h, hi, task, end)
                if len(y) == 0:
                    continue
                s.rows += len(y)
                if cp is not None:
                    Xc, yc = X.contiguous(), y.contiguous()
                    s._keep = (Xc, yc, cp.from_dlpack(Xc), cp.from_dlpack(yc))   # alive until the next call (XGBoost contract)
                    input_data(data=s._keep[2], label=s._keep[3])
                else:
                    s._keep = (X.cpu().numpy(), y.cpu().numpy())
                    input_data(data=s._keep[0], label=s._keep[1])
                return True
            return False

        def reset(s):
            s.i = 0; s._keep = None
    return It()


def params(cfg, task, seed, gpu):
    p = dict(cfg["params"], seed=int(seed), device="cuda" if gpu else "cpu", verbosity=0)
    if task == "status":
        p.update(objective="multi:softprob", num_class=3, eval_metric="mlogloss")
    else:
        p.update(objective="count:poisson", eval_metric="poisson-nloglik")
    return p


def _free(gpu):
    gc.collect()
    if gpu:
        cp = _cupy()
        if cp is not None:
            cp.get_default_memory_pool().free_all_blocks()
        torch.cuda.empty_cache()


def fit(v_inner, v_full, task, inner_end, fold_end, cfg, seed, ckdir, log=print, check=None, max_rounds=None):
    """Returns dict(boosters=[...per horizon], info=[...]). Per-horizon resume from <ckdir>/h<h>.ubj + .json."""
    import xgboost as xgb
    gpu = v_full.device.type == "cuda"
    ckdir = Path(ckdir); ckdir.mkdir(parents=True, exist_ok=True)
    P = params(cfg, task, seed, gpu)
    ch = cfg["chunk_origins"]
    R = max_rounds or cfg["max_rounds"]
    boosters, info = [], []
    for h in C.H:
        mp, ip = ckdir / f"h{h}.ubj", ckdir / f"h{h}.json"
        if mp.exists() and ip.exists():
            b = xgb.Booster(); b.load_model(str(mp)); boosters.append(b); info.append(json.loads(ip.read_text(encoding="utf-8")))
            log(f"    B07 {task} h={h}: resumed ({info[-1]['best_rounds']} rounds)")
            continue
        t0 = time.time()
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        it = make_iter(v_inner, 0, inner_end, h, task, inner_end, ch, gpu)
        dtr = xgb.QuantileDMatrix(it, max_bin=P["max_bin"])
        ih = make_iter(v_inner, inner_end, fold_end, h, task, fold_end, ch, gpu)
        dho = xgb.QuantileDMatrix(ih, ref=dtr)
        n_inner, n_hold = dtr.num_row(), dho.num_row()
        res = {}
        bst = xgb.train(P, dtr, num_boost_round=R, evals=[(dho, "holdout")], early_stopping_rounds=cfg["early_stop"],
                        evals_result=res, verbose_eval=False)
        best = int(bst.best_iteration) + 1
        curve = res["holdout"][P["eval_metric"]]
        t_inner = time.time() - t0
        del dtr, dho, bst
        _free(gpu)
        t1 = time.time()
        itf = make_iter(v_full, 0, fold_end, h, task, fold_end, ch, gpu)
        dfull = xgb.QuantileDMatrix(itf, max_bin=P["max_bin"])
        n_full = dfull.num_row()
        bst = xgb.train(P, dfull, num_boost_round=best, verbose_eval=False)
        del dfull
        _free(gpu)
        rec = dict(h=h, best_rounds=best, max_rounds=R, early_stopped=best < R, n_inner_rows=n_inner, n_holdout_rows=n_hold, n_refit_rows=n_full,
                   holdout_curve=[float(x) for x in curve], inner_seconds=round(t_inner, 1), refit_seconds=round(time.time() - t1, 1),
                   device=P["device"], xgboost=xgb.__version__,
                   booster_device=json.loads(bst.save_config())["learner"]["generic_param"].get("device"))
        if gpu:
            rec["peak_torch_alloc_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        bst.save_model(str(mp)); ip.write_text(json.dumps(rec), encoding="utf-8")
        boosters.append(bst); info.append(rec)
        log(f"    B07 {task} h={h}: {best} rounds (inner {n_inner:,} rows, {rec['inner_seconds']} s; refit {rec['refit_seconds']} s)")
        if check is not None:
            check()
    return dict(boosters=boosters, info=info)


@torch.no_grad()
def predict(model, v, t, task):
    gpu = v.device.type == "cuda"
    cp = _cupy() if gpu else None
    out = []
    for hi, h in enumerate(C.H):
        X = tab_features(v, t, h, task)
        B, N, Fd = X.shape
        Xf = X.reshape(B * N, Fd).contiguous()
        p = model["boosters"][hi].inplace_predict(cp.from_dlpack(Xf) if cp is not None else Xf.cpu().numpy())
        p = torch.as_tensor(cp.asnumpy(p) if cp is not None else np.asarray(p), device=v.device)
        out.append(p.reshape(B, N, 3) if task == "status" else p.reshape(B, N))
    return torch.stack(out, 1).float()
