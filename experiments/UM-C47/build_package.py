"""Build the versioned UM-C4.7 upload: outputs/UM-C47_upload/{UM-C47_package.zip, UM-C47_Screening_Reliability.ipynb, README.md,
SHA256SUMS.txt}. Run from the project root:  .venv/Scripts/python experiments/UM-C47/build_package.py
Contents: src/{contract,research,validation,baselines,stgnn,diagnostics,conditional,architecture_discovery,screening_audit,viz,audit}
(C3, C3B, C4, C4.5 and C4.6 code unchanged: hashes asserted), tests, requirements, cache reference files (setup.prepare, used only by
C47-F), and a hashed EVIDENCE SNAPSHOT of existing per-fold results (C3 metrics + day statistics, C4 probe tables, C4.6 population
metrics). No raw data, no predictions, no model weights, no credentials, no official validation/test outcomes."""

import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.architecture_discovery import config as AC  # noqa: E402
from src.baselines import config as BC  # noqa: E402
from src.conditional import config as CC  # noqa: E402
from src.diagnostics import config as DC  # noqa: E402
from src.screening_audit import config as C  # noqa: E402
from src.screening_audit import inventory as IV  # noqa: E402
from src.stgnn import config as SC  # noqa: E402

VERSION = "UM-C47-package-1"
CACHE = ROOT / "work/UM-C0-003/cache"
REFS = ["retro/outage_intervals.csv", "static/norm_stats.json", "static/static_features.npy"]
NB = "UM-C47_Screening_Reliability.ipynb"
C4_TABLES = ["B/direct_representation_probes.csv", "B/residual_correction_probes.csv", "C/incremental_graph_information.csv",
             "A/oracle_and_ensembles.csv", "F/regime_gating.csv", "E/usefulness_probes.csv"]


def md(s):
    return dict(cell_type="markdown", metadata={}, source=s.strip("\n").splitlines(True))


def code(s):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n").splitlines(True))


def notebook():
    cells = [
        md("""
# UM-C4.7 — Empirical validation of single-fold architecture screening (NVIDIA L4 only)

**Once:** upload `UM-C47_package.zip` to `MyDrive/UM-C47/`. The package carries a hashed snapshot of the existing per-fold
evidence (C3, C4, C4.6); C4.5 per-fold probe tables are read from `MyDrive/UM-C45/` if present. The verified cache
(`MyDrive/UM-C1-001/`) is only **read**, for the C47-F heterogeneity diagnostics (rows [0, 29184) only). No model is trained;
no official validation or test outcome is loaded; no C5 run.

One L4 runtime only. Set `UNITS_BEFORE` from `colab usage`, then *Run all*. Hard cap 2.0 CU (setup and report included),
expected 10-20 min. Every table is saved immediately; a rerun resumes. `MODE="report"` rebuilds the report from saved tables.
"""),
        code("""
# ---- settings ---------------------------------------------------------------------------------------------
import time; T0 = time.time()             # the whole session (setup included) is charged to the C4.7 budget
MODE = "default"                          # "default" | "report"
UNITS_BUDGET, UNITS_PER_HOUR = 2.0, 2.73  # C4.7 hard cap (CU) and the observed L4 rate
UNITS_BEFORE = None                       # balance from `colab usage` before this session
RESUME = True
DRIVE_IN, DRIVE_OUT = "/content/drive/MyDrive/UM-C1-001", "/content/drive/MyDrive/UM-C47"
C45_DIR = "/content/drive/MyDrive/UM-C45"  # optional, read only
"""),
        code("""
# ---- setup: Drive, L4 gate, package (extracted once per version) -------------------------------------------
import os, sys, json, zipfile, hashlib
if not os.path.ismount("/content/drive"):
    from google.colab import drive; drive.mount("/content/drive")
import torch
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
assert "L4" in GPU, f"STOP: physical GPU is {GPU}, not an NVIDIA L4"
PKG, PROJ = f"{DRIVE_OUT}/UM-C47_package.zip", "/content/c47proj"
assert os.path.exists(PKG), f"upload UM-C47_package.zip to {DRIVE_OUT}/ first"
sha = hashlib.sha256(open(PKG, "rb").read()).hexdigest()
if not os.path.exists(f"{PROJ}/.sha") or open(f"{PROJ}/.sha").read() != sha:
    zipfile.ZipFile(PKG).extractall(PROJ); open(f"{PROJ}/.sha", "w").write(sha)
for m in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
    del sys.modules[m]
sys.path = [p for p in sys.path if not p.startswith("/content/c") and p not in ("/content/proj", "")]
sys.path.insert(0, PROJ); os.chdir(PROJ)
print(GPU, "| package", sha[:16], json.load(open(f"{PROJ}/PACKAGE.json"))["version"])
"""),
        code("""
# ---- run ---------------------------------------------------------------------------------------------------
from src.screening_audit import runner, report
settings = dict(units_budget=UNITS_BUDGET, units_per_hour=UNITS_PER_HOUR, resume=RESUME, evidence_dir=PROJ,
                c45_dir=C45_DIR if os.path.isdir(C45_DIR) else None)
os.makedirs(DRIVE_OUT, exist_ok=True)
report.record_units(DRIVE_OUT, units_before=UNITS_BEFORE, units_per_hour=UNITS_PER_HOUR, note=f"session start, MODE={MODE}")
CTX, OUT = runner.main(MODE, DRIVE_IN, DRIVE_OUT, settings, proj=PROJ, package_zip=PKG, t0=T0)
print(json.dumps(OUT.get("status"), indent=1), f"\\nC4.7 units (wall-clock estimate, all sessions): {CTX.budget.units():.2f}")
"""),
        code("""
# ---- summary (compact) -------------------------------------------------------------------------------------
from IPython.display import Markdown, display
import pandas as pd
d = pd.read_csv(f"{DRIVE_OUT}/tables/final_screening_decision.csv")
display(d[["strategy", "criterion", "value", "threshold_met"]])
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


def evidence_files():
    out = []
    for mid in IV.C3_MODELS:
        for task in C.TASKS:
            for f in C.FOLDS:
                d = ROOT / "results/UM-C3/jobs" / mid / task / f"{f}_s0"
                out += [d / x for x in ("metrics.csv", "eval_extras.npz", "done.json") if (d / x).exists()]
    out.append(ROOT / "results/UM-C3/tables/costs_by_job.csv")
    out += [ROOT / "results/UM-C4/investigations" / t for t in C4_TABLES]
    out += [ROOT / f"results/UM-C46/investigations/{x}/population_metrics.csv" for x in "ABC"]
    missing = [p for p in out if not p.exists()]
    assert not missing, f"evidence missing: {missing}"
    return out


def main():
    files = [p for d in ("src/contract", "src/research", "src/validation", "src/baselines", "src/stgnn", "src/diagnostics", "src/conditional",
                         "src/architecture_discovery", "src/screening_audit")
             for p in sorted((ROOT / d).glob("*.py"))]
    files += [ROOT / x for x in ("src/__init__.py", "src/viz/__init__.py", "src/viz/style.py", "src/audit/__init__.py", "src/audit/rebuild_flows.py",
                                 "evidence/UM-C0-002/service_mask_p1_station_days.csv", "tests/test_screening_audit.py", "tests/c4_fixture.py",
                                 "requirements.txt", "experiments/UM-C2/fold_od.npz", "experiments/UM-C2/fold_od.json",
                                 "experiments/UM-C47/build_package.py", "experiments/UM-C47/run_config.md")]
    ev = evidence_files()
    sha = lambda b: hashlib.sha256(b).hexdigest()
    rd = lambda p: p.read_bytes().replace(b"\r\n", b"\n") if p.suffix in (".py", ".txt", ".json", ".csv", ".md") and "results" not in p.parts else p.read_bytes()
    assert BC.code_hash(ROOT) == DC.C3_CODE_HASH == C.FROZEN["C3"], "C3 code changed"
    assert SC.code_hash(ROOT) == C.FROZEN["C3B"], "C3B code changed"
    assert DC.code_hash(ROOT) == C.FROZEN["C4"], "C4 code changed"
    assert CC.code_hash(ROOT) == C.FROZEN["C45"], "C4.5 code changed"
    assert AC.code_hash(ROOT) == C.FROZEN["C46"], "C4.6 code changed"
    meta = dict(version=VERSION, built_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), c47_code_hash=C.code_hash(ROOT),
                c47_registry_version=C.VERSION, frozen=C.FROZEN,
                files={p.relative_to(ROOT).as_posix(): sha(rd(p))[:16] for p in files},
                evidence_snapshot={p.relative_to(ROOT).as_posix(): sha(p.read_bytes())[:16] for p in ev},
                ref_files={f: sha((CACHE / f).read_bytes())[:16] for f in REFS})
    out = ROOT / "outputs/UM-C47_upload"; out.mkdir(parents=True, exist_ok=True)
    z = out / "UM-C47_package.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files + ev:
            data = rd(p) if p in files else p.read_bytes()
            zf.writestr(zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), (2026, 12, 26, 12, 0, 0)), data)
        zf.write(CACHE / "manifest.json", "ref/manifest.json")
        for f in REFS:
            zf.write(CACHE / f, f"ref/cache/{f}")
        zf.writestr("PACKAGE.json", json.dumps(meta, indent=1))
    nb = out / NB
    nb.write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    lines = [f"{sha(z.read_bytes())}  UM-C47_package.zip", f"{sha(nb.read_bytes())}  {NB}"]
    if (out / "README.md").exists():
        lines.append(f"{sha((out / 'README.md').read_bytes())}  README.md")
    (out / "SHA256SUMS.txt").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))              # LF: sha256sum -c
    print(f"{z} {z.stat().st_size / 1e6:.2f} MB, {len(files)} code files, {len(ev)} evidence files, C47 {meta['c47_code_hash']}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
