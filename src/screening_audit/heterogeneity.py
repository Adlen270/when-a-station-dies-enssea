"""C47-F: inexpensive temporal-heterogeneity diagnostics between the outer months of F1-F4, related (descriptively) to how
often single-fold effects keep their sign between the same two folds. Similar distributions do not guarantee similar gains."""

import numpy as np
import pandas as pd
import torch
from scipy import stats as SS
from scipy.spatial.distance import jensenshannon

from ..validation import folds as VF
from . import config as C


def month_summary(D, fold):
    a, b = VF.FOLDS[fold]["validation"]
    if b > C.PROTECTED_START or D.T > C.PROTECTED_START:
        raise AssertionError("protected rows would be read")
    fv = D.fv[a:b]
    fl = D.flows[a:b][fv]                                                         # (valid bins, N, 2)
    act = fl.sum(-1).mean(0).cpu().numpy()                                       # station activity (mean flow per valid bin)
    key = D.key[a:b][fv]
    prof = torch.zeros(3 * 96, device=fl.device).index_add_(0, key, fl.sum((1, 2)))
    cnt = torch.zeros(3 * 96, device=fl.device).index_add_(0, key, torch.ones_like(key, dtype=torch.float32))
    prof = (prof / cnt.clamp(min=1)).cpu().numpy()
    cls = D.cls[a:b]
    freq = np.array([(cls == k).sum().item() for k in (0, 1, 2)], float)
    unknown = float((cls < 0).float().mean())
    return dict(fold=fold, rows=f"[{a},{b})", demand_per_station_bin=float(fl.mean()), departures=float(fl[..., 0].mean()),
                arrivals=float(fl[..., 1].mean()), flow_missing_share=float(1 - fv.float().mean()), status_unknown_share=unknown,
                reliability_flag_share=float((D.rel[a:b] != 0).float().mean()), empty_share=freq[0] / freq.sum(), full_share=freq[2] / freq.sum()), \
        dict(act=act, prof=prof, freq=freq / freq.sum())


def residual_profile(root, fold, task="departures"):
    p = root / f"results/UM-C3/jobs/B09/{task}/{fold}_s0/eval_extras.npz"
    if not p.exists():
        return None
    s = np.load(p)["station_h1"]                                                 # n, sum|e|, sum e^2, sum y per station
    return np.where(s[0] > 0, s[1] / np.maximum(s[0], 1), np.nan)


def run(D, root, T_units, stations=None):
    """T_units: per-unit single-fold primary gains (analysis.unit_transfer output)."""
    summ, raw = [], {}
    for f in C.FOLDS:
        a, b = month_summary(D, f)
        summ.append(a); raw[f] = b
    res = {f: residual_profile(root, f) for f in C.FOLDS}
    if stations is not None:
        res = {f: (v[np.asarray(stations)] if v is not None else None) for f, v in res.items()}
    rows = []
    for i, fa in enumerate(C.FOLDS):
        for fb in C.FOLDS[i + 1:]:
            A, B = raw[fa], raw[fb]
            r = dict(fold_a=fa, fold_b=fb,
                     activity_wasserstein=float(SS.wasserstein_distance(A["act"], B["act"])),
                     demand_ratio=float(B["act"].mean() / max(A["act"].mean(), 1e-9)),
                     profile_corr=float(np.corrcoef(A["prof"], B["prof"])[0, 1]),
                     status_js_distance=float(jensenshannon(A["freq"], B["freq"], base=2)))
            if res[fa] is not None and res[fb] is not None:
                ok = np.isfinite(res[fa]) & np.isfinite(res[fb])
                r["B09_station_mae_wasserstein"] = float(SS.wasserstein_distance(res[fa][ok], res[fb][ok]))
                r["B09_station_mae_spearman"] = float(SS.spearmanr(res[fa][ok], res[fb][ok]).statistic)
            if len(T_units):
                g1 = T_units.apply(lambda z: z[f"{z.primary}_{fa}"], axis=1); g2 = T_units.apply(lambda z: z[f"{z.primary}_{fb}"], axis=1)
                ok = np.isfinite(g1) & np.isfinite(g2)
                r["single_fold_sign_agreement"] = float((np.sign(g1[ok]) == np.sign(g2[ok])).mean())
                r["single_fold_gain_spearman"] = float(SS.spearmanr(g1[ok], g2[ok]).statistic)
                r["units"] = int(ok.sum())
            rows.append(r)
    P = pd.DataFrame(rows)
    rel = []
    if "single_fold_sign_agreement" in P:
        for col in ("activity_wasserstein", "profile_corr", "status_js_distance", "B09_station_mae_wasserstein"):
            if col in P and P[col].notna().sum() >= 4:
                rel.append(dict(fold_a="association", fold_b=col, note="descriptive Spearman over the 6 fold pairs (dependent; not inferential)",
                                single_fold_sign_agreement=float(SS.spearmanr(P[col], P.single_fold_sign_agreement).statistic)))
    return pd.DataFrame(summ), pd.concat([P, pd.DataFrame(rel)], ignore_index=True)
