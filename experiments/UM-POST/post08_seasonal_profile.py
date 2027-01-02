"""POST-08 (CPU, post-test supplementary analysis) — trailing four-week same-local-slot seasonal profile. PREPARED, NOT RUN.

    python experiments/UM-POST/post08_seasonal_profile.py --cache <cache> --out <new dir> [--folds F1 F2 F3 F4]

Forecast for origin o, horizon h (target bin k = o + h - 1, 15-min bins, timestamps in inputs/timestamps_utc.npy):
  mean of the observed counts at the SAME LOCAL WALL-CLOCK SLOT (America/New_York) 7, 14, 21 and 28 days earlier.
  * Daylight saving: the lag is taken on local wall-clock time, then converted back to UTC. A lagged local time that does not
    exist (spring-forward gap) is skipped; an ambiguous one (fall-back hour) uses its first occurrence (fold = 0).
  * Causality: a lagged bin is used only if it is < o (always true here: 7 days >> 3 h; asserted) and the network flow
    window is valid there (flow_time_valid), so missing measurements are never read as zero demand.
  * Missing-data fallback, recorded per cell: >= MIN_WEEKS valid lags -> their mean ('weeks'); else station x day-type
    (weekday / weekend, local) x local slot mean over the fold-training rows [0, E) ('slot_profile'); else the station's
    training mean ('station_mean'); else the network training mean ('network_mean').
Evaluation: development folds only (rows < 29184), frozen C0 populations and C2 sufficient statistics (eval_extras.npz) through
the frozen C3 runner on CPU. The per-job eval_extras.npz can be compared with B05 / B09 / A3 using src/post/compare.py."""

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

LABEL = "post-test supplementary analysis"
TZ = ZoneInfo("America/New_York")
H = (1, 2, 4, 12)
WEEKS = (1, 2, 3, 4)
MIN_WEEKS = 2
BIN = 900
LEVELS = ("weeks", "slot_profile", "station_mean", "network_mean")


def local_slot(ts):
    """Local 15-min slot (0..95) and weekend flag of UTC epoch seconds."""
    d = datetime.fromtimestamp(int(ts), timezone.utc).astimezone(TZ)
    return d.hour * 4 + d.minute // 15, d.weekday() >= 5


def lag_index(ts, t0, k, weeks):
    """Bin index of the same local wall-clock time `weeks` weeks before bin k, or None (nonexistent local time / out of range)."""
    loc = datetime.fromtimestamp(int(ts[k]), timezone.utc).astimezone(TZ).replace(tzinfo=None) - timedelta(days=7 * weeks)
    aware = loc.replace(tzinfo=TZ, fold=0)
    if aware.astimezone(timezone.utc).astimezone(TZ).replace(tzinfo=None) != loc:      # nonexistent (spring-forward gap)
        return None
    j = (int(aware.astimezone(timezone.utc).timestamp()) - int(t0)) // BIN
    return int(j) if 0 <= j < k else None


def training_profiles(flows, valid, ts, E, ch):
    """Station x (weekday/weekend) x local-slot means over rows [0, E) with valid flow windows; plus station / network means."""
    T, N = E, flows.shape[1]
    slot = np.zeros(T, np.int64); wk = np.zeros(T, np.int64)
    for t in range(T):
        s, w = local_slot(ts[t]); slot[t], wk[t] = s, int(w)
    m = np.asarray(valid[:T], bool)
    x = np.asarray(flows[:T, :, ch], np.float64)
    key = wk * 96 + slot
    sums = np.zeros((192, N)); cnt = np.zeros(192)
    np.add.at(sums, key[m], x[m]); np.add.at(cnt, key[m], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        prof = sums / cnt[:, None]
    st = x[m].mean(0) if m.any() else np.full(N, np.nan)
    net = float(np.nanmean(st)) if np.isfinite(st).any() else 0.0
    return prof, cnt, st, net


def predict(flows, valid, ts, origins, E, ch, period_end):
    """-> pred (B, H, N) float32, level (B, H) int8 index into LEVELS (station_mean / network_mean are per cell: see counts)."""
    t0 = ts[0]
    prof, cnt, st, net = training_profiles(flows, valid, ts, E, ch)
    N = flows.shape[1]
    pred = np.zeros((len(origins), len(H), N), np.float32)
    lev = np.zeros((len(origins), len(H)), np.int8)
    counts = {k: 0 for k in LEVELS}
    for i, o in enumerate(origins):
        for hi, h in enumerate(H):
            k = o + h - 1
            if k >= len(ts):
                continue
            js = []
            for w in WEEKS:
                j = lag_index(ts, t0, k, w)
                if j is not None:
                    assert j < o, "causality violated"
                    if valid[j]:
                        js.append(j)
            if len(js) >= MIN_WEEKS:
                pred[i, hi] = np.asarray(flows[js, :, ch], np.float64).mean(0); lev[i, hi] = 0; counts["weeks"] += N
                continue
            s, w = local_slot(ts[k])
            p = prof[int(w) * 96 + s] if cnt[int(w) * 96 + s] > 0 else np.full(N, np.nan)
            fin = np.isfinite(p)
            out = np.where(fin, p, np.where(np.isfinite(st), st, net))
            lev[i, hi] = 1 if fin.all() else 2
            counts["slot_profile"] += int(fin.sum()); counts["station_mean"] += int((~fin & np.isfinite(st)).sum())
            counts["network_mean"] += int((~fin & ~np.isfinite(st)).sum())
            pred[i, hi] = out
    return np.maximum(pred, 1e-3), lev, counts


def run(args):
    from src.baselines import evaluate as EV
    from src.baselines.runner import Runner
    from src.contract import spec
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"STOP: {out} exists")
    cache = Path(args.cache)
    flows = np.load(cache / "inputs/flows.npy", mmap_mode="r")
    valid = np.load(cache / "inputs/flow_time_valid.npy", mmap_mode="r")
    ts = np.load(cache / "inputs/timestamps_utc.npy")
    r = Runner(out / "runner", cache, device="cpu", settings=dict(models=[]))       # frozen folds, populations, eval contexts
    out.mkdir(parents=True, exist_ok=True)
    summ = {}
    for task in ("departures", "arrivals"):
        ch = spec.FLOW_CHANNELS.index(task)
        for f in args.folds:
            E = r.folds[f]["train"][1]; a, b = r.folds[f]["validation"]
            assert b <= 29184, "development folds only"
            origins = np.arange(a, b)
            pred, lev, counts = predict(flows, valid, ts, origins, E, ch, b)
            ectx = r.eval_ctx(f, task)
            import torch
            from src.baselines.data import targets
            v = r.dd.view(r.fold_state(E))
            y, m = targets(v, torch.as_tensor(origins), b, task)
            rows, extras = EV.evaluate(ectx, pred, y.numpy(), m.numpy(), dict(model="P4W", task=task, fold=f, seed=0))
            d = out / "jobs/P4W" / task / f"{f}_s0"; d.mkdir(parents=True)
            np.savez_compressed(d / "eval_extras.npz", **extras)
            import pandas as pd
            pd.DataFrame(rows).to_csv(d / "metrics.csv", index=False)
            (d / "done.json").write_text(json.dumps(dict(label=LABEL, task=task, fold=f, fallback_cells=counts,
                                                         levels=list(LEVELS), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), indent=1))
            summ[f"{task}/{f}"] = counts
    (out / "summary.json").write_text(json.dumps(dict(label=LABEL, min_weeks=MIN_WEEKS, timezone=str(TZ), fallback=summ), indent=1))
    print(f"POST-08 written to {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", nargs="+", default=["F1", "F2", "F3", "F4"])
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
