"""UM-C1 session setup on Colab: GPU gate, cache restore/build with hash verification against the UM-C0-003 reference
manifest, previous pilot inspection, lightweight device/loader sanity check, environment record."""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT_EXTRA = ("selected_stations_1200.csv", "processed_flows/OD_training_counts.npy")


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()[:16]


def environment(gpu_name):
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip() if shutil.which("nvidia-smi") else ""
    mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30 if hasattr(os, "sysconf") else None
    import numpy, pandas, scipy, sklearn
    return dict(gpu=gpu_name, nvidia_smi=q, python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                numpy=numpy.__version__, pandas=pandas.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                cpu_count=os.cpu_count(), host_ram_gb=None if mem is None else round(mem, 1), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def verify(cache, ref_manifest):
    new = json.loads((Path(cache) / "manifest.json").read_text())
    ref = json.loads(Path(ref_manifest).read_text())
    mism = [k for k in sorted(set(new["outputs"]) | set(ref["outputs"])) if new["outputs"].get(k) != ref["outputs"].get(k)]
    # recompute hashes of the files actually present (the manifest itself could be stale)
    actual = [k for k in ref["outputs"] if (Path(cache) / k).exists() and sha16(Path(cache) / k) != ref["outputs"][k]]
    return dict(outputs_compared=len(ref["outputs"]), manifest_mismatches=mism, recomputed_mismatches=actual,
                checks_equal=new["checks"] == ref["checks"])


# Outputs whose bytes are platform-dependent: CSV line endings (Windows reference vs Linux) and float32 reductions
# (CPU SIMD summation order). They are compared by content and, if equivalent, replaced by the reference copies so the
# cache becomes byte-identical to UM-C0-003. Every other output must match its reference hash exactly.
PLATFORM_DEPENDENT = ("retro/outage_intervals.csv", "static/norm_stats.json", "static/static_features.npy")


def _num_diff(a, b):
    """Max abs difference between two JSON-like structures with the same shape; raises if structure/strings differ."""
    if isinstance(a, dict):
        assert set(a) == set(b), "keys differ"
        return max([_num_diff(a[k], b[k]) for k in a] + [0.0])
    if isinstance(a, list):
        assert len(a) == len(b), "lengths differ"
        return max([_num_diff(x, y) for x, y in zip(a, b)] + [0.0])
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return float(abs(a - b)) if np.isfinite(a) or np.isfinite(b) else 0.0
    assert a == b, f"value differs: {a!r} vs {b!r}"
    return 0.0


def normalise_platform_outputs(cache, proj, log=print):
    """Content-check the platform-dependent outputs against the packaged reference copies; install the references."""
    import pandas as pd
    cache, refd = Path(cache), Path(proj) / "ref/cache"
    rep = {}
    for f in PLATFORM_DEPENDENT:
        new, ref = cache / f, refd / f
        if sha16(new) == sha16(ref):
            rep[f] = "identical"
            continue
        if f.endswith(".csv"):
            A, B = pd.read_csv(new), pd.read_csv(ref)
            pd.testing.assert_frame_equal(A, B, check_exact=False, rtol=1e-9, atol=1e-9)
            d = 0.0
        elif f.endswith(".json"):
            d = _num_diff(json.loads(new.read_text()), json.loads(ref.read_text()))
            if d > 1e-4:
                raise SystemExit(f"STOP: {f} differs from the reference beyond tolerance (max abs diff {d})")
        else:
            A, B = np.load(new), np.load(ref)
            if A.shape != B.shape or A.dtype != B.dtype:
                raise SystemExit(f"STOP: {f} shape/dtype differ from the reference")
            d = float(np.abs(A.astype(np.float64) - B).max())
            if d > 1e-4:
                raise SystemExit(f"STOP: {f} differs from the reference beyond tolerance (max abs diff {d})")
        shutil.copy(ref, new)
        rep[f] = f"content-equivalent (max abs diff {d:.2e}); reference copy installed"
    m = json.loads((cache / "manifest.json").read_text())
    ref_out = json.loads((Path(proj) / "ref/manifest.json").read_text())["outputs"]
    for f in PLATFORM_DEPENDENT:
        m["outputs"][f] = ref_out[f]
    m["platform_normalisation"] = rep
    (cache / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    log("platform-dependent outputs: " + "; ".join(f"{k}: {v}" for k, v in rep.items()))
    return rep


def prepare(drive_dir, proj="/content/proj", cache="/content/cache", data="/content/data", log=print):
    """Restore the verified cache from Drive if present; otherwise build it once from the uploaded package and store it.
    Returns (cache_path, root_path, verification dict). Never modifies the uploaded package."""
    drive_dir = Path(drive_dir)
    dcache = drive_dir / "c1_cache"
    ref = Path(proj) / "ref/manifest.json"
    t0 = time.time()
    root = Path(cache) / "root_extra"
    if (dcache / "manifest.json").exists() and not (Path(cache) / "manifest.json").exists():
        log("restoring verified cache from Drive ...")
        shutil.copytree(dcache, cache, dirs_exist_ok=True)
    if not (Path(cache) / "manifest.json").exists():
        log("building cache from the uploaded package (first session only) ...")
        Path(data).mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(drive_dir / "urban_mobility_1200.zip") as z:
            z.extractall(data)
        for f in ("validated_outages.csv", "candidate_outages.csv"):
            shutil.copy(drive_dir / f, Path(data) / f)
        cwd = os.getcwd(); os.chdir(proj)
        try:
            from ..contract.build_cache import build
            build(Path(data), Path(cache))
        finally:
            os.chdir(cwd)
        for f in ROOT_EXTRA:
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(Path(data) / f, root / f)
        normalise_platform_outputs(cache, proj, log)
        v = verify(cache, ref)
        if v["manifest_mismatches"] or v["recomputed_mismatches"]:
            raise SystemExit(f"STOP: rebuilt cache differs from the UM-C0-003 reference: {v}")
        log("saving verified cache to Drive for later sessions ...")
        shutil.copytree(cache, dcache, dirs_exist_ok=True)
    missing = [f for f in ROOT_EXTRA if not (root / f).exists()]
    if missing:                                    # e.g. a cache left by the pilot in the same runtime
        with zipfile.ZipFile(drive_dir / "urban_mobility_1200.zip") as z:
            for f in missing:
                (root / f).parent.mkdir(parents=True, exist_ok=True)
                (root / f).write_bytes(z.read(f))
        if (dcache / "manifest.json").exists():
            shutil.copytree(root, dcache / "root_extra", dirs_exist_ok=True)
    norm = normalise_platform_outputs(cache, proj, log)
    if (dcache / "manifest.json").exists():                 # keep the Drive copy byte-identical as well
        for f in PLATFORM_DEPENDENT + ("manifest.json",):
            if not (dcache / f).exists() or sha16(dcache / f) != sha16(Path(cache) / f):
                (dcache / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(Path(cache) / f, dcache / f)
    v = verify(cache, ref)
    v["platform_normalisation"] = norm
    v["root_extra"] = {f: sha16(root / f) for f in ROOT_EXTRA}
    v["seconds"] = round(time.time() - t0, 1)
    if v["manifest_mismatches"] or v["recomputed_mismatches"]:
        raise SystemExit(f"STOP: cache verification failed: {v}")
    log(f"cache verified: {v['outputs_compared']} outputs match the UM-C0-003 reference ({v['seconds']} s)")
    return Path(cache), root, v


def pilot_and_sanity(drive_dir, cache, out, log=print, device="cuda"):
    """Inspect a previous UM-C1-001 pilot archive if present; always run a light CPU-vs-GPU loader check on train origins."""
    rep = {}
    pz = Path(drive_dir) / "UM-C1-001_results.zip"
    if pz.exists():
        with zipfile.ZipFile(pz) as z:
            names = z.namelist()
            rep["pilot_archive"] = dict(sha16=sha16(pz), files=names)
            js = [n for n in names if n.endswith("l4_pilot.json")]
            if js:
                pj = json.loads(z.read(js[0]))
                (Path(out) / "UM-C1-001_l4_pilot.json").write_bytes(z.read(js[0]))
                rep["pilot_summary"] = dict(gpu=pj.get("env", {}).get("device_name"), equivalence_all_pass=pj.get("equivalence", {}).get("all_pass"),
                                            sanitisation=pj.get("sanitisation"), cache_verification=pj.get("cache_verification"),
                                            throughput=pj.get("throughput"), synthetic_model_timing=pj.get("synthetic_model_timing"),
                                            pilot_seconds=pj.get("pilot_seconds"))
    else:
        rep["pilot_archive"] = "not found in Drive: limitation recorded; lightweight sanity check only"
    from ..contract import spec
    from ..contract.gpu_loader import DeviceContract, compare
    from ..contract.loader import ContractData, ForecastDataset
    t0 = time.time()
    dev = DeviceContract.from_cache(cache, device)
    d = ContractData(cache)
    org = np.array([0, 1, 95, 671, 15000, 29150, 29183])
    ok_all, worst = True, 0.0
    for L, ft in ((12, "bin"), (96, "bin"), (96, "cumulative")):
        w = spec.WindowSpec(lookback=L, flow_target=ft)
        cb = next(ForecastDataset(d, "train", w, origins=org).batches(len(org)))
        ok, res = compare(cb, dev.batch(org, "train", w))
        ok_all &= ok
        worst = max(worst, max(max(v["max_abs_diff"], v.get("sanitise_violation", 0.0)) for v in res.values()))
    rep["loader_sanity"] = dict(origins=org.tolist(), split="train", all_pass=bool(ok_all), max_abs_diff=worst, seconds=round(time.time() - t0, 1))
    del dev
    if device == "cuda":
        torch.cuda.empty_cache()
    if not ok_all:
        raise SystemExit(f"STOP: device loader differs from the validated CPU loader: {rep['loader_sanity']}")
    log(f"loader sanity: GPU == CPU on {len(org)} train origins x 3 specs (max diff {worst:.1e})")
    return rep
