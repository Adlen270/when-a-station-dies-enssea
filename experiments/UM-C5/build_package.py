"""Build the versioned UM-C5 upload: outputs/UM-C5_upload/{UM-C5_package.zip, UM-C5_Architectures.ipynb, README.md, SHA256SUMS.txt}.
Run from the project root:  .venv/Scripts/python experiments/UM-C5/build_package.py
Contents: src/{contract,research,validation,baselines,diagnostics,conditional,architecture_discovery,architectures,viz,audit} (frozen
C3/C4/C4.5/C4.6 hashes asserted), tests, requirements, fold OD, cache reference files (setup.prepare), and a hashed snapshot of the
C3 baseline job metrics + day statistics (B02, B05, B06, B09) used for comparisons and evaluation-cost estimates. No raw data, no
predictions, no weights, no credentials, no official validation/test outcomes."""

import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.architecture_discovery import config as AC  # noqa: E402
from src.architectures import config as C  # noqa: E402
from src.baselines import config as BC  # noqa: E402
from src.conditional import config as CC  # noqa: E402
from src.diagnostics import config as DC  # noqa: E402

VERSION = "UM-C5-package-3"  # full-training safeguards (key identity, blend sources, config/profile/storage/budget gates, uncertainty); v2:  # review corrections: FP32 accumulation audit + AMP diagnostic; complete-profile gate
CACHE = ROOT / "work/UM-C0-003/cache"
REFS = ["retro/outage_intervals.csv", "static/norm_stats.json", "static/static_features.npy"]
NB = "UM-C5_Architectures.ipynb"


def md(s):
    return dict(cell_type="markdown", metadata={}, source=s.strip("\n").splitlines(True))


def code(s):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n").splitlines(True))


def notebook():
    cells = [
        md("""
# UM-C5 — Evidence-driven architectures: full training (NVIDIA L4 only)

Reads the verified cache (`MyDrive/UM-C1-001/`) and the C3 outputs (targets, B05/B09 OOF) **read-only**; writes everything to
`MyDrive/UM-C5/` (jobs, checkpoints, predictions, targets, configs, metrics, figures, `logs/run_log.txt`, `ledger.json`).
Development rows [0, 29184) only; official validation and test are never loaded.

`MODE = "full"` runs the 36 approved jobs (A1/A2/A3, reduced capacity, F1–F4, 3 tasks, seed 0, max 4 epochs, patience 2) only if
`APPROVED_FULL = True` and every gate passes **before the first job**: exact approved configuration, compatible L4 profile
(no reprofiling), C3 key/target/mask identity, blend-source validation, Drive space, and the whole 36-job schedule within 12
GPU-hours including setup and report. Each job is gated again and saved immediately; *Run all* after a disconnect resumes.
`MODE = "report"` rebuilds tables/figures; `MODE = "profile"` only if a reprofile is requested.
"""),
        code("""
# ---- settings (must equal the approved configuration; any difference stops before training) ------------------
import time; T0 = time.time()
MODE = "full"                             # "full" | "report" | "profile"
APPROVED_FULL = False                     # set True only after ChatGPT's final review and Amine's approval
CAPACITY, MAX_EPOCHS, PATIENCE = "reduced", 4, 2
BUDGET_GPU_HOURS = 12.0                   # hard cap incl. setup, checks, jobs and report (all sessions)
UNITS_PER_HOUR = 2.73
UNITS_BEFORE = None                       # balance from `colab usage` before this session
DRIVE_IN, DRIVE_OUT = "/content/drive/MyDrive/UM-C1-001", "/content/drive/MyDrive/UM-C5"
C3_DIR = None                             # None = auto (MyDrive/UM-C1-001/UM-C3 or MyDrive/UM-C3); read only
"""),
        code("""
# ---- setup: Drive, L4 gate, package (extracted once per version) -------------------------------------------
import os, sys, json, zipfile, hashlib
if not os.path.ismount("/content/drive"):
    from google.colab import drive; drive.mount("/content/drive")
import torch
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
assert "L4" in GPU, f"STOP: physical GPU is {GPU}, not an NVIDIA L4"
PKG, PROJ = f"{DRIVE_OUT}/UM-C5_package.zip", "/content/c5proj"
assert os.path.exists(PKG), f"upload UM-C5_package.zip to {DRIVE_OUT}/ first"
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
from src.architectures import runner
from src.baselines.runner import record_units
settings = dict(capacity=CAPACITY, max_epochs=MAX_EPOCHS, patience=PATIENCE, budget_gpu_hours=BUDGET_GPU_HOURS,
                approved_full=APPROVED_FULL, units_per_hour=UNITS_PER_HOUR, c3_dir=C3_DIR, evidence_dir=PROJ)
os.makedirs(DRIVE_OUT, exist_ok=True)
record_units(DRIVE_OUT, units_before=UNITS_BEFORE, units_per_hour=UNITS_PER_HOUR, note=f"session start, MODE={MODE}")
R, OUT = runner.main(MODE, DRIVE_IN, DRIVE_OUT, settings, proj=PROJ, package_zip=PKG, t0=T0)
print(json.dumps({k: v for k, v in OUT.items() if k != "report"}, indent=1, default=str)[:3000])
"""),
        code("""
# ---- summary (compact) -------------------------------------------------------------------------------------
from IPython.display import Markdown, display
p = f"{DRIVE_OUT}/profile/PROFILE_REPORT.md" if MODE == "profile" else f"{DRIVE_OUT}/report/UM-C5_REPORT.md"
if MODE == "full":
    print(json.dumps(OUT.get("status", {}), default=str)[:1500])
display(Markdown(open(p, encoding="utf-8").read()[:12000]))
print("review archive:", OUT["report"]["review_zip"])
"""),
        code("""
# ---- end of session: record the balance from `colab usage`, then release the runtime -----------------------
UNITS_AFTER = None
if UNITS_AFTER is not None:
    print(record_units(DRIVE_OUT, units_before=UNITS_BEFORE, units_after=UNITS_AFTER, units_per_hour=UNITS_PER_HOUR, note=f"session end, MODE={MODE}"))
"""),
    ]
    return dict(cells=cells, metadata=dict(accelerator="GPU", colab=dict(gpuType="L4", provenance=[]),
                                           kernelspec=dict(display_name="Python 3", name="python3"), language_info=dict(name="python")),
                nbformat=4, nbformat_minor=5)


def evidence_files():
    out = []
    for mid in ("B02", "B05", "B06", "B09"):
        for task in C.TASKS:
            for f in C.FOLDS:
                d = ROOT / "results/UM-C3/jobs" / mid / task / f"{f}_s0"
                out += [d / x for x in ("metrics.csv", "eval_extras.npz", "done.json") if (d / x).exists()]
    return out


def main():
    files = [p for d in ("src/contract", "src/research", "src/validation", "src/baselines", "src/stgnn", "src/diagnostics", "src/conditional",
                         "src/architecture_discovery", "src/architectures")
             for p in sorted((ROOT / d).glob("*.py"))]
    files += [ROOT / x for x in ("src/__init__.py", "src/viz/__init__.py", "src/viz/style.py", "src/audit/__init__.py", "src/audit/rebuild_flows.py",
                                 "evidence/UM-C0-002/service_mask_p1_station_days.csv", "tests/test_architectures.py",
                                 "requirements.txt", "experiments/UM-C2/fold_od.npz", "experiments/UM-C2/fold_od.json",
                                 "experiments/UM-C5/build_package.py", "experiments/UM-C5/run_config.md")]
    ev = evidence_files()
    assert len(ev) == 4 * 3 * 4 * 3, f"C3 baseline evidence incomplete: {len(ev)} files"
    sha = lambda b: hashlib.sha256(b).hexdigest()
    rd = lambda p: p.read_bytes().replace(b"\r\n", b"\n") if p.suffix in (".py", ".txt", ".json", ".csv", ".md") and "results" not in p.parts else p.read_bytes()
    assert BC.code_hash(ROOT) == DC.C3_CODE_HASH == C.FROZEN["C3"], "C3 code changed"
    assert DC.code_hash(ROOT) == C.FROZEN["C4"], "C4 code changed"
    assert CC.code_hash(ROOT) == C.FROZEN["C45"], "C4.5 code changed"
    assert AC.code_hash(ROOT) == C.FROZEN["C46"], "C4.6 code changed"
    from src.screening_audit import config as SA
    assert SA.code_hash(ROOT) == C.FROZEN["C47"], "C4.7 code changed"
    meta = dict(version=VERSION, built_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), c5_code_hash=C.code_hash(ROOT),
                c5_registry_version=C.VERSION, frozen=C.FROZEN, files={p.relative_to(ROOT).as_posix(): sha(rd(p))[:16] for p in files},
                evidence_snapshot={p.relative_to(ROOT).as_posix(): sha(p.read_bytes())[:16] for p in ev},
                ref_files={f: sha((CACHE / f).read_bytes())[:16] for f in REFS})
    out = ROOT / "outputs/UM-C5_upload"; out.mkdir(parents=True, exist_ok=True)
    z = out / "UM-C5_package.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files + ev:
            zf.writestr(zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), (2026, 12, 26, 12, 0, 0)), rd(p))
        zf.write(CACHE / "manifest.json", "ref/manifest.json")
        for f in REFS:
            zf.write(CACHE / f, f"ref/cache/{f}")
        zf.writestr("PACKAGE.json", json.dumps(meta, indent=1))
    nb = out / NB
    nb.write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    lines = [f"{sha(z.read_bytes())}  UM-C5_package.zip", f"{sha(nb.read_bytes())}  {NB}"]
    if (out / "README.md").exists():
        lines.append(f"{sha((out / 'README.md').read_bytes())}  README.md")
    (out / "SHA256SUMS.txt").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print(f"{z} {z.stat().st_size / 1e6:.2f} MB, {len(files)} code files, {len(ev)} evidence files, C5 {meta['c5_code_hash']}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
