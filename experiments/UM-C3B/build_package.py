"""Build the versioned UM-C3B upload: outputs/UM-C3B_upload/UM-C3B_package.zip (+ SHA256SUMS.txt). Run from the project root:
    .venv/Scripts/python experiments/UM-C3B/build_package.py
Contents: src/{contract,research,validation,baselines,stgnn,viz,audit} (C3 code unchanged: same C3 code hash), tests, requirements, UM-C2 fold OD, cache reference
manifest + platform-dependent reference files (for setup.prepare), PACKAGE.json. No data, no credentials."""

import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.baselines import config as C  # noqa: E402
from src.stgnn import config as SC  # noqa: E402

VERSION = "UM-C3B-package-1"
CACHE = ROOT / "work/UM-C0-003/cache"
REFS = ["retro/outage_intervals.csv", "static/norm_stats.json", "static/static_features.npy"]


def write_architectures():
    """experiments/UM-C3B/architectures.json: frozen configs, references, deviations, parameters and analytic complexity at the
    real 1,200-station fixed graph (cache static/adjacency_distance.npy)."""
    import numpy as np
    from src.stgnn import graph as G, models as MD
    adj = np.load(CACHE / "static/adjacency_distance.npy")
    sup, gmeta = G.supports(adj)
    arch = {}
    for mid in SC.MODELS:
        cfg = SC.model_config(mid)
        arch[mid] = dict(config=cfg, reference=SC.REFERENCES[mid], deviations=SC.DEVIATIONS["common"] + SC.DEVIATIONS[mid],
                         params={t: MD.count(MD.build(cfg, t, sup, adj.shape[0])) for t in SC.TASKS},
                         complexity_macs_per_origin=MD.complexity(cfg, adj.shape[0]))
    arch["fixed_graph"] = gmeta
    arch["control"] = dict(id="B09NR", params={t: __import__("src.baselines.nets", fromlist=["x"]).n_params(
        __import__("src.baselines.nets", fromlist=["x"]).build(C.model_config("B09"), t)) for t in SC.TASKS},
        note="C3 B09 GRU inner checkpoint selected on the inner holdout, evaluated without refit (inference only)")
    (ROOT / "experiments/UM-C3B/architectures.json").write_text(json.dumps(arch, indent=1, default=str), encoding="utf-8")
    return arch


def main():
    write_architectures()
    files = [p for d in ("src/contract", "src/research", "src/validation", "src/baselines", "src/stgnn") for p in sorted((ROOT / d).glob("*.py"))]
    files += [ROOT / x for x in ("src/__init__.py", "src/viz/__init__.py", "src/viz/style.py", "src/audit/__init__.py", "src/audit/rebuild_flows.py",
                                 "evidence/UM-C0-002/service_mask_p1_station_days.csv", "tests/test_research.py", "tests/test_validation.py",
                                 "tests/test_baselines.py", "tests/test_stgnn.py", "requirements.txt", "experiments/UM-C2/fold_od.npz", "experiments/UM-C2/fold_od.json",
                                 "experiments/UM-C3B/build_package.py", "experiments/UM-C3B/architectures.json")]
    sha = lambda b: hashlib.sha256(b).hexdigest()
    rd = lambda p: p.read_bytes().replace(b"\r\n", b"\n") if p.suffix in (".py", ".txt", ".json", ".csv", ".md") else p.read_bytes()
    assert C.code_hash(ROOT) == SC.C3_CODE_HASH, "C3 code changed: completed C3 job keys would no longer match"
    meta = dict(version=VERSION, built_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), code_hash=SC.code_hash(ROOT),
                c3_code_hash=C.code_hash(ROOT), c3b_registry_version=SC.VERSION, files={p.relative_to(ROOT).as_posix(): sha(rd(p))[:16] for p in files},
                ref_files={f: sha((CACHE / f).read_bytes())[:16] for f in REFS})
    out = ROOT / "outputs/UM-C3B_upload"; out.mkdir(parents=True, exist_ok=True)
    z = out / "UM-C3B_package.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.writestr(zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), (2026, 12, 25, 0, 0, 0)), rd(p))
        zf.write(CACHE / "manifest.json", "ref/manifest.json")
        for f in REFS:
            zf.write(CACHE / f, f"ref/cache/{f}")
        zf.writestr("PACKAGE.json", json.dumps(meta, indent=1))
    nb = out / "UM-C3B_STGNN.ipynb"
    lines = [f"{sha(z.read_bytes())}  UM-C3B_package.zip"] + ([f"{sha(nb.read_bytes())}  UM-C3B_STGNN.ipynb"] if nb.exists() else [])
    (out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{z} {z.stat().st_size / 1e6:.2f} MB, {len(files)} files, C3B code hash {meta['code_hash']}, C3 code hash {meta['c3_code_hash']}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
