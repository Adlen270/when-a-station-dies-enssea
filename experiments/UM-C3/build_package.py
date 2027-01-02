"""Build the versioned UM-C3 upload: outputs/UM-C3_upload/c3_package.zip (+ SHA256SUMS.txt). Run from the project root:
    .venv/Scripts/python experiments/UM-C3/build_package.py
Contents: src/{contract,research,validation,baselines,viz,audit}, tests, requirements, UM-C2 fold OD, cache reference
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

VERSION = "UM-C3-package-3"
CACHE = ROOT / "work/UM-C0-003/cache"
REFS = ["retro/outage_intervals.csv", "static/norm_stats.json", "static/static_features.npy"]


def main():
    files = [p for d in ("src/contract", "src/research", "src/validation", "src/baselines") for p in sorted((ROOT / d).glob("*.py"))]
    files += [ROOT / x for x in ("src/__init__.py", "src/viz/__init__.py", "src/viz/style.py", "src/audit/__init__.py", "src/audit/rebuild_flows.py",
                                 "evidence/UM-C0-002/service_mask_p1_station_days.csv", "tests/test_research.py", "tests/test_validation.py",
                                 "tests/test_baselines.py", "requirements.txt", "experiments/UM-C2/fold_od.npz", "experiments/UM-C2/fold_od.json",
                                 "experiments/UM-C3/build_package.py")]
    sha = lambda b: hashlib.sha256(b).hexdigest()
    rd = lambda p: p.read_bytes().replace(b"\r\n", b"\n") if p.suffix in (".py", ".txt", ".json", ".csv", ".md") else p.read_bytes()
    meta = dict(version=VERSION, built_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), code_hash=C.code_hash(ROOT),
                c3_registry_version=C.VERSION, files={p.relative_to(ROOT).as_posix(): sha(rd(p))[:16] for p in files},
                ref_files={f: sha((CACHE / f).read_bytes())[:16] for f in REFS})
    out = ROOT / "outputs/UM-C3_upload"; out.mkdir(parents=True, exist_ok=True)
    z = out / "c3_package.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.writestr(zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), (2026, 12, 24, 0, 0, 0)), rd(p))
        zf.write(CACHE / "manifest.json", "ref/manifest.json")
        for f in REFS:
            zf.write(CACHE / f, f"ref/cache/{f}")
        zf.writestr("PACKAGE.json", json.dumps(meta, indent=1))
    nb = out / "UM-C3_Baselines.ipynb"
    lines = [f"{sha(z.read_bytes())}  c3_package.zip"] + ([f"{sha(nb.read_bytes())}  UM-C3_Baselines.ipynb"] if nb.exists() else [])
    (out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{z} {z.stat().st_size / 1e6:.2f} MB, {len(files)} files, code hash {meta['code_hash']}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
