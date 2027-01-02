"""Build the versioned UM-C4 upload: outputs/UM-C4_upload/{UM-C4_package.zip, UM-C4_Residual_Intelligence.ipynb, SHA256SUMS.txt}.
Run from the project root:  .venv/Scripts/python experiments/UM-C4/build_package.py
Contents: src/{contract,research,validation,baselines,stgnn,diagnostics,viz,audit} (C3 code unchanged: same C3 code hash; C3B code
unchanged), tests, requirements, UM-C2 fold OD, cache reference manifest + platform-dependent reference files (for setup.prepare),
PACKAGE.json. No data, no predictions, no credentials."""

import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.baselines import config as BC  # noqa: E402
from src.diagnostics import config as DC  # noqa: E402
from src.stgnn import config as SC  # noqa: E402

VERSION = "UM-C4-package-2"
CACHE = ROOT / "work/UM-C0-003/cache"
REFS = ["retro/outage_intervals.csv", "static/norm_stats.json", "static/static_features.npy"]
C3B_CODE_HASH = "61b29299a4ca0988"
NB = "UM-C4_Residual_Intelligence.ipynb"


def md(s):
    return dict(cell_type="markdown", metadata={}, source=s.strip("\n").splitlines(True))


def code(s):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n").splitlines(True))


def notebook():
    cells = [
        md("""
# UM-C4 — Residual intelligence and evidence-based architecture discovery (NVIDIA L4 only)

**Once:** upload `UM-C4_package.zip` to `MyDrive/UM-C4/`. The verified cache in `MyDrive/UM-C1-001/` and the C3 / C3B outputs
(`MyDrive/UM-C1-001/UM-C3/`, `MyDrive/UM-C3B/`) are only **read**; nothing is retrained and no data is uploaded.

Select the **L4** (one runtime only), set `UNITS_BEFORE` from `colab usage`, *Run all*. Results go to `MyDrive/UM-C4/`,
checkpointed after each investigation; a rerun resumes and skips finished investigations.

* `MODE = "default"`: preflight (artifact audit, contract/alignment checks, coverage, checkpoint reproduction, profiling, cost
  estimate), then the diagnostic investigations A, G, E, H_obs, B, C, F, D, then the frozen-checkpoint ones (occlusion, graph
  replacement, corruption), each gated by the 7 CU cap minus a 12 min reserve.
* `MODE = "preflight"`: checks and estimates only. `MODE = "report"`: rebuild register, figures index, report and
  `UM-C4_review.zip` from saved results (no GPU work).

Send `MyDrive/UM-C4/UM-C4_review.zip` for review. Do not start C5.
"""),
        code("""
# ---- settings ---------------------------------------------------------------------------------------------
import time; T0 = time.time()           # the whole session (setup included) is charged to the C4 budget
MODE = "default"                        # "default" | "preflight" | "diagnostic" | "report"
UNITS_BUDGET, UNITS_PER_HOUR = 7.0, 2.73  # C4 cap (CU) and the observed L4 rate
UNITS_BEFORE = None                     # balance from `colab usage` before this session (recorded in the ledger)
RUN = None                              # None = all investigations, else e.g. ["A", "G", "B"]
FOLDS = ("F1", "F2", "F3", "F4")        # F1 = discovery fold; others replicate where predictions exist
RESUME = True
DRIVE_IN, DRIVE_OUT = "/content/drive/MyDrive/UM-C1-001", "/content/drive/MyDrive/UM-C4"
C3_DIR = C3B_DIR = None                 # None = auto (MyDrive/UM-C1-001/UM-C3 or MyDrive/UM-C3; MyDrive/UM-C3B); read only
"""),
        code("""
# ---- setup: Drive, L4 gate, package (extracted once per version) -------------------------------------------
import os, sys, json, zipfile, hashlib
if not os.path.ismount("/content/drive"):
    from google.colab import drive; drive.mount("/content/drive")
import torch
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
assert "L4" in GPU, f"STOP: physical GPU is {GPU}, not an NVIDIA L4"
PKG, PROJ = f"{DRIVE_OUT}/UM-C4_package.zip", "/content/c4proj"
assert os.path.exists(PKG), f"upload UM-C4_package.zip to {DRIVE_OUT}/ first"
sha = hashlib.sha256(open(PKG, "rb").read()).hexdigest()
if not os.path.exists(f"{PROJ}/.sha") or open(f"{PROJ}/.sha").read() != sha:
    zipfile.ZipFile(PKG).extractall(PROJ); open(f"{PROJ}/.sha", "w").write(sha)
for m in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
    del sys.modules[m]                                   # never mix with another package imported in this runtime
sys.path = [p for p in sys.path if p not in ("/content/proj", "/content/c3proj", "/content/c3bproj", "")]; sys.path.insert(0, PROJ); os.chdir(PROJ)
print(GPU, "| package", sha[:16], json.load(open(f"{PROJ}/PACKAGE.json"))["version"])
"""),
        code("""
# ---- run ---------------------------------------------------------------------------------------------------
from src.diagnostics import runner, report, config
settings = dict(units_budget=UNITS_BUDGET, units_per_hour=UNITS_PER_HOUR, folds=tuple(FOLDS), resume=RESUME, c3_dir=C3_DIR, c3b_dir=C3B_DIR,
                run=tuple(RUN) if RUN else config.INVESTIGATIONS)
os.makedirs(DRIVE_OUT, exist_ok=True)
report.record_units(DRIVE_OUT, units_before=UNITS_BEFORE, units_per_hour=UNITS_PER_HOUR, note=f"session start, MODE={MODE}")
CTX, OUT = runner.main(MODE, DRIVE_IN, DRIVE_OUT, settings, proj=PROJ, package_zip=PKG, t0=T0)
print(json.dumps(OUT.get("status"), indent=1), f"\\nC4 units (wall-clock estimate, all sessions): {CTX.budget.units():.2f}")
"""),
        code("""
# ---- summary (compact) -------------------------------------------------------------------------------------
from IPython.display import Markdown, Image, display
display(Markdown(open(f"{DRIVE_OUT}/report/UM-C4_REPORT.md", encoding="utf-8").read()[:12000]))
p = f"{DRIVE_OUT}/report/C4_evidence_to_architecture.png"
if os.path.exists(p): display(Image(p, width=900))
print("review archive:", OUT["report"]["review_zip"])
"""),
        code("""
# ---- end of session: record the balance from `colab usage`, then release the runtime -----------------------
UNITS_AFTER = None
if UNITS_AFTER is not None:
    print(report.record_units(DRIVE_OUT, units_before=UNITS_BEFORE, units_after=UNITS_AFTER, units_per_hour=UNITS_PER_HOUR, note=f"session end, MODE={MODE}"))
"""),
    ]
    return dict(cells=cells, metadata=dict(accelerator="GPU", colab=dict(gpuType="L4", provenance=[]),
                                           kernelspec=dict(display_name="Python 3", name="python3"), language_info=dict(name="python")),
                nbformat=4, nbformat_minor=5)


def main():
    files = [p for d in ("src/contract", "src/research", "src/validation", "src/baselines", "src/stgnn", "src/diagnostics")
             for p in sorted((ROOT / d).glob("*.py"))]
    files += [ROOT / x for x in ("src/__init__.py", "src/viz/__init__.py", "src/viz/style.py", "src/audit/__init__.py", "src/audit/rebuild_flows.py",
                                 "evidence/UM-C0-002/service_mask_p1_station_days.csv", "tests/test_research.py", "tests/test_validation.py",
                                 "tests/test_baselines.py", "tests/test_stgnn.py", "tests/test_diagnostics.py", "tests/c4_fixture.py",
                                 "requirements.txt", "experiments/UM-C2/fold_od.npz", "experiments/UM-C2/fold_od.json",
                                 "experiments/UM-C4/build_package.py", "experiments/UM-C4/run_config.md")]
    sha = lambda b: hashlib.sha256(b).hexdigest()
    rd = lambda p: p.read_bytes().replace(b"\r\n", b"\n") if p.suffix in (".py", ".txt", ".json", ".csv", ".md") else p.read_bytes()
    assert BC.code_hash(ROOT) == DC.C3_CODE_HASH, "C3 code changed: completed C3 job keys would no longer match"
    assert SC.code_hash(ROOT) == C3B_CODE_HASH, "C3B code changed"
    meta = dict(version=VERSION, built_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), c4_code_hash=DC.code_hash(ROOT),
                c3_code_hash=BC.code_hash(ROOT), c3b_code_hash=SC.code_hash(ROOT), c4_registry_version=DC.VERSION,
                files={p.relative_to(ROOT).as_posix(): sha(rd(p))[:16] for p in files}, ref_files={f: sha((CACHE / f).read_bytes())[:16] for f in REFS})
    out = ROOT / "outputs/UM-C4_upload"; out.mkdir(parents=True, exist_ok=True)
    z = out / "UM-C4_package.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.writestr(zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), (2026, 12, 26, 0, 0, 0)), rd(p))
        zf.write(CACHE / "manifest.json", "ref/manifest.json")
        for f in REFS:
            zf.write(CACHE / f, f"ref/cache/{f}")
        zf.writestr("PACKAGE.json", json.dumps(meta, indent=1))
    nb = out / NB
    nb.write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    lines = [f"{sha(z.read_bytes())}  UM-C4_package.zip", f"{sha(nb.read_bytes())}  {NB}"]
    if (out / "README.md").exists():
        lines.append(f"{sha((out / 'README.md').read_bytes())}  README.md")
    (out / "SHA256SUMS.txt").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))              # LF: sha256sum -c
    print(f"{z} {z.stat().st_size / 1e6:.2f} MB, {len(files)} files, C4 {meta['c4_code_hash']}, C3 {meta['c3_code_hash']}, C3B {meta['c3b_code_hash']}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
