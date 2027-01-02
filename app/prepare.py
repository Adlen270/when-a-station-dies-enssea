"""Prepare the historical-replay assets (command 2 of the README).

    python -m app.prepare --source <DIR>

<DIR> is an authorised local copy of the project artifacts (never committed to Git). Recognised contents, in priority order:

  app_bundle.zip                         a bundle produced by notebooks/UM-CLOSEOUT_drive_export_cell.py (CPU inference already
                                         run and validated in Colab): verified (SHA-256 of every member) and installed as is.
  cache/manifest.json                    the processed contract cache (src/contract/build_cache.py output), or
  urban_mobility_1200.zip                the processed dataset package (the cache is then built under data/, gitignored)
  selected_stations_1200.csv             station identities (read from the package ZIP when absent)
  checkpoints/A3/<task>/F4_s0/           frozen A3 RASP-Net checkpoints: final_model.pt + config.json (from MyDrive/UM-C5/jobs)
  reference/predictions/A3/F4_<task>_s0.npz   saved C5 development predictions (from MyDrive/UM-C5/predictions) for validation
  freeze_manifest.json                   optional: C7 frozen portfolio (checkpoint SHA-256 cross-check)

Outputs app/assets/: replay.npz (forecasts, actuals, availability indicators), stations.csv, model_info.json. Without checkpoints
the assets contain observations only and the application states that forecasts are unavailable: no synthetic predictions.
Forecasts are written only when the CPU predictions agree with the saved development predictions within replay.TOLERANCE
(or, with --allow-unvalidated, explicitly labelled 'not validated').
"""

import argparse
import hashlib
import io
import json
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "app" / "assets"
BUNDLE_FILES = ("replay.npz", "stations.csv", "model_info.json")


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------- stations
def load_stations(src, cache):
    for c in (src / "selected_stations_1200.csv", Path(cache) / "selected_stations_1200.csv"):
        if c.exists():
            d = pd.read_csv(c); break
    else:
        z = src / "urban_mobility_1200.zip"
        if not z.exists():
            raise SystemExit("STOP: station identities not found (selected_stations_1200.csv or urban_mobility_1200.zip in --source)")
        d = pd.read_csv(io.BytesIO(zipfile.ZipFile(z).read("selected_stations_1200.csv")))
    d = d.sort_values("node_index").reset_index(drop=True)
    return d[["node_index", "id", "name", "latitude", "longitude", "total_activity"]]


def check_stations(st, N):
    if len(st) != N or not np.array_equal(st.node_index.to_numpy(), np.arange(N)):
        raise SystemExit(f"STOP: station table ({len(st)} rows) does not match the frozen node order 0..{N - 1}")


# ---------------------------------------------------------------------------------------------------------------- cache
def find_cache(src):
    if (src / "cache" / "manifest.json").exists():
        return src / "cache"
    built = ROOT / "data" / "cache"
    if (built / "manifest.json").exists():
        return built
    z = src / "urban_mobility_1200.zip"
    if not z.exists():
        raise SystemExit("STOP: no processed data: put cache/ or urban_mobility_1200.zip in --source")
    root = ROOT / "data" / "processed" / "urban_mobility_1200"
    if not (root / "dataset_manifest.json").exists():
        print(f"extracting {z.name} -> {root}")
        zipfile.ZipFile(z).extractall(root)
    from src.contract import build_cache
    print(f"building the contract cache -> {built} (one-time)")
    build_cache.build(root, built)
    return built


# ---------------------------------------------------------------------------------------------------------------- actuals
def actuals(cache, origins, period_end):
    """Targets exactly as src.baselines.data.targets (asserted equal in tests): flows y[t,h] = flows[t+h-1] valid iff
    flow_time_valid[t+h-1] and t+h-1 < period_end; status y[t,h] = status_class[t+h] valid iff cls_valid & class >= 0 & t+h < end."""
    from src.contract.loader import ContractData
    from src.baselines.config import H
    cd = ContractData(cache)
    o = np.asarray(origins)[:, None]
    k = o + np.asarray(H)[None] - 1
    ftv = np.asarray(cd.flow_time_valid)[k] & (k < period_end)
    fl = np.asarray(cd.flows[k.ravel()]).reshape(k.shape + (cd.N, 2))
    out = {}
    for j, task in enumerate(("departures", "arrivals")):
        m = np.broadcast_to(ftv[..., None], k.shape + (cd.N,))
        out[f"y_{task}"] = np.where(m, fl[..., j], -1).astype(np.int16)
    i = o + np.asarray(H)[None]
    cls = np.asarray(cd.status_class[i.ravel()]).reshape(i.shape + (cd.N,)).astype(np.int16)
    cv = np.asarray(cd.cls_valid[i.ravel()]).reshape(i.shape + (cd.N,)).astype(bool)
    m = cv & (cls >= 0) & (i < period_end)[..., None]
    out["y_status"] = np.where(m, cls, -1).astype(np.int8)
    return out


# ---------------------------------------------------------------------------------------------------------------- bundle
def install_bundle(z):
    with zipfile.ZipFile(z) as f:
        bad = f.testzip()
        if bad:
            raise SystemExit(f"STOP: bundle CRC failure in {bad}")
        sums = json.loads(f.read("SHA256SUMS.json"))
        for name in BUNDLE_FILES:
            if name not in sums or hashlib.sha256(f.read(name)).hexdigest() != sums[name]:
                raise SystemExit(f"STOP: bundle member {name} missing or SHA-256 mismatch")
        info = json.loads(f.read("model_info.json"))
        if info.get("forecasts_available") and not (info.get("validation", {}).get("all_passed") or info.get("allow_unvalidated")):
            raise SystemExit("STOP: bundle forecasts are not validated against the saved development predictions")
        ASSETS.mkdir(parents=True, exist_ok=True)
        for name in BUNDLE_FILES:
            (ASSETS / name).write_bytes(f.read(name))
    info["installed_from_bundle"] = dict(path=str(z), sha256=sha256(z), utc=utc())
    (ASSETS / "model_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"installed verified bundle {z.name} -> {ASSETS}")
    return info


def write_bundle(out_zip):
    sums = {n: sha256(ASSETS / n) for n in BUNDLE_FILES}
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as f:
        for n in BUNDLE_FILES:
            f.write(ASSETS / n, n)
        f.writestr("SHA256SUMS.json", json.dumps(sums, indent=1))
    with zipfile.ZipFile(out_zip) as f:
        assert f.testzip() is None
    return sha256(out_zip)


# ---------------------------------------------------------------------------------------------------------------- main
def prepare(src, days=7, start=None, allow_unvalidated=False, bundle_out=None, threads=None):
    import torch
    from app import replay as RP
    src = Path(src)
    if threads:
        torch.set_num_threads(threads)
    if (src / "app_bundle.zip").exists():
        return install_bundle(src / "app_bundle.zip")
    t0 = time.time()
    cache = find_cache(src)
    origins = RP.replay_origins(RP.FIT_END if start is None else start, days)
    ck_root, ref_root = src / "checkpoints", src / "reference"
    have_ck = all(RP.checkpoint_paths(ck_root, t)[0].exists() for t in RP.TASKS)
    info = dict(created_utc=utc(), kind="historical replay (not real time)", window=[int(origins[0]), int(origins[-1]) + 1],
                period=list(RP.PERIOD), fit_end=RP.FIT_END, horizons_steps=list(RP.H), horizons_minutes=[15 * h for h in RP.H],
                device="cpu", tolerance=RP.TOLERANCE, forecasts_available=False, allow_unvalidated=bool(allow_unvalidated),
                cache_manifest_sha256=sha256(Path(cache) / "manifest.json"), python=sys.version.split()[0], torch=torch.__version__)
    from src.contract.loader import ContractData
    N = ContractData(cache).N
    st = load_stations(src, cache)
    check_stations(st, N)
    arrays = actuals(cache, origins, RP.PERIOD[1])
    ts = np.asarray(np.load(Path(cache) / "inputs" / "timestamps_utc.npy"))
    arrays.update(origins=origins, origin_ts=ts[origins], h=np.asarray(RP.H))
    rp = None
    if have_ck:
        rp = RP.Replay(cache, origins)
        arrays.update({k: v for k, v in rp.indicators().items()})
        models, val = [], []
        for task in RP.TASKS:
            model, meta = RP.load_model(ck_root, task, rp.N)
            ts0 = time.time()
            P, Y, Mk = rp.predict(model, task)
            meta["cpu_seconds"] = round(time.time() - ts0, 1)
            yref = arrays[f"y_{task}"]
            if not (np.array_equal(Mk, yref >= 0) and np.array_equal(np.where(Mk, Y, -1).astype(yref.dtype), yref)):
                raise SystemExit(f"STOP: actuals differ from the frozen target function ({task})")
            ref, rmeta = RP.load_reference(ref_root, task, origins)
            if ref is None:
                v = dict(task=task, passed=False, reason="reference predictions absent")
            else:
                v = dict(RP.compare(P, ref, task), reference=rmeta)
            val.append(v)
            models.append(meta)
            arrays[f"pred_{task}"] = P.astype(np.float16)
            print(f"  {task}: {len(origins)} origins on CPU in {meta['cpu_seconds']} s; validation {v.get('passed')} "
                  f"(max |diff| {v.get('max_abs_diff', float('nan')):.2e})")
            del model
        info["models"] = models
        info["validation"] = dict(rows=val, all_passed=all(v["passed"] for v in val))
        fm = src / "freeze_manifest.json"
        if fm.exists():
            man = json.loads(fm.read_text(encoding="utf-8"))
            frozen = {e["task"]: e.get("sha256") for e in man["entries"] if e["model"] == "A3"}
            info["freeze_manifest"] = dict(sha256=sha256(fm), matches={m["task"]: frozen.get(m["task"]) == m["sha256"] for m in models})
            if not all(info["freeze_manifest"]["matches"].values()):
                raise SystemExit(f"STOP: checkpoint SHA-256 differs from the C7 frozen portfolio: {info['freeze_manifest']['matches']}")
        if info["validation"]["all_passed"] or allow_unvalidated:
            info["forecasts_available"] = True
        else:
            for t in RP.TASKS:
                arrays.pop(f"pred_{t}", None)
            print("Forecasts NOT installed: CPU inference was not validated against the saved development predictions "
                  "(add reference/ or rerun with --allow-unvalidated to install them labelled 'not validated').")
    else:
        print("No frozen checkpoints in --source/checkpoints: observations-only assets (the app shows no forecasts).")
        arrays.update(_obs_indicators(cache, origins))
    ASSETS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ASSETS / "replay.npz", **arrays)
    st.to_csv(ASSETS / "stations.csv", index=False)
    info["seconds"] = round(time.time() - t0, 1)
    info["files"] = {n: sha256(ASSETS / n) for n in ("replay.npz", "stations.csv")}
    (ASSETS / "model_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    if bundle_out:
        info["bundle_sha256"] = write_bundle(bundle_out)
        print(f"bundle {bundle_out} sha256 {info['bundle_sha256']}")
    print(f"assets written to {ASSETS} ({info['seconds']} s); forecasts_available={info['forecasts_available']}")
    return info


def _obs_indicators(cache, origins):
    """Indicators without the model pipeline (identical definitions to replay.Replay.indicators)."""
    from src.architectures import config as AC
    from src.contract import spec
    from src.contract.loader import ContractData
    cd = ContractData(cache)
    o = np.asarray(origins)
    ftv = np.asarray(cd.flow_time_valid, bool)
    rel = np.asarray(cd.reliability[o]).astype(np.uint8)
    bit = lambda name: ((rel >> spec.REL_BITS[name]) & 1).astype(bool)
    cls = np.asarray(cd.status_class[o])
    return dict(net_flow_avail_q=np.stack([ftv[t - AC.LOCAL_BINS:t].mean() for t in o]).astype(np.float32), net_flow_last=ftv[o - 1],
                st_observed=(cls >= 0) & ~bit("missing"), st_stale=bit("stale"), st_closed=bit("reported_closed") | bit("reported_partial"),
                st_age_min=np.asarray(cd.age_min[o], np.float32).astype(np.float16), st_class_now=cls.astype(np.int8))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", required=True, help="directory with app_bundle.zip, or cache/package + checkpoints/ + reference/")
    ap.add_argument("--days", type=int, default=7, help="replay length in days (origins every 15 min), within August 2025")
    ap.add_argument("--start", type=int, default=None, help="first origin row (default 26208 = 2025-08-01 00:00 UTC)")
    ap.add_argument("--allow-unvalidated", action="store_true", help="install forecasts even without a passing validation")
    ap.add_argument("--bundle-out", default=None, help="also write a verified app_bundle.zip")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    prepare(a.source, a.days, a.start, a.allow_unvalidated, a.bundle_out, a.threads)


if __name__ == "__main__":
    main()
