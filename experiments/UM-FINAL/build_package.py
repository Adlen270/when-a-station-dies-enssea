"""Build the UM-FINAL upload: outputs/UM-FINAL_upload/{UM-FINAL_package.zip, UM-FINAL_Master_Research.ipynb, README.md, SHA256SUMS.txt}.
Run from the project root:  .venv/Scripts/python experiments/UM-FINAL/build_package.py
Contents: src/{contract,research,validation,baselines,stgnn,diagnostics,conditional,architecture_discovery,architectures,campaign,viz,
audit} (frozen C3/C4/C4.5/C4.6/C4.7/C5 hashes asserted), tests, requirements, fold OD, cache reference files (setup.prepare).
No raw data, predictions, weights, credentials or official validation/test outcomes."""

import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.architecture_discovery import config as ADC  # noqa: E402
from src.architectures import config as AC  # noqa: E402
from src.baselines import config as BC  # noqa: E402
from src.campaign import config as C  # noqa: E402
from src.conditional import config as CC  # noqa: E402
from src.diagnostics import config as DC  # noqa: E402

VERSION = "UM-FINAL-package-2"                 # corrections of the independent review (2026-12-27)
CACHE = ROOT / "work/UM-C0-003/cache"
REFS = ["retro/outage_intervals.csv", "static/norm_stats.json", "static/static_features.npy"]
NB = "UM-FINAL_Master_Research.ipynb"


def md(s):
    return dict(cell_type="markdown", metadata={}, source=s.strip("\n").splitlines(True))


def code(s):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n").splitlines(True))


def notebook():
    cells = [
        md("""
# UM-FINAL — integrated final campaign (C5G → C5R → C6 → C7), NVIDIA L4 only

Reads the verified cache (`MyDrive/UM-C1-001/`) and the C3 / C5 outputs **read-only** (located automatically, verified location
first: `MyDrive/UM-C1-001/UM-C3`, then `MyDrive/UM-C3`, accepted only with a complete inventory; `MyDrive/UM-C5`). Writes everything
to `MyDrive/UM-FINAL/`. Every unit is saved immediately; after a disconnect, *Run all* resumes (completed units are skipped by key;
stored evaluations are verified by hash, never silently recomputed).

| MODE | what it does |
|---|---|
| `preflight` | artifacts, L4, cache, contract/boundary/C5/campaign checks, short real-loss profiling, **declared schedule** (complete groups that fit each cap, written once), storage. No campaign training. |
| `campaign` | needs `APPROVED_CAMPAIGN = True`: C5G, C5R, C6 within their caps (declared groups only); freeze; official validation once; research + operational selection; predeclared secondary refit; **stops at the test gate**. |
| `final_test` | needs `APPROVED_FINAL_TEST = True` **and** `FROZEN_MANIFEST_SHA256` = the selection-manifest hash printed by `campaign`. |
| `report` | rebuilds tables, figures and the review archive from saved results (no training). |

Budget (CU): C5G 6, C5R 6, C6 10, C7 6 (28 total, reconciled with the measured balance); protected reserve 7.39 (never spent);
2.73 CU/h; ×1.25 margin on every profiled estimate; caps also enforced inside training loops. **Set `UNITS_BEFORE` from `colab usage`
at every session start.**
"""),
        code("""
# ---- settings ------------------------------------------------------------------------------------------------
import time; T0 = time.time()
MODE = "preflight"                        # "preflight" | "campaign" | "final_test" | "report"
APPROVED_CAMPAIGN = False                 # True only after ChatGPT's review and Amine's approval
APPROVED_FINAL_TEST = False               # True only after Amine approves the frozen selection
FROZEN_MANIFEST_SHA256 = None             # selection-manifest SHA-256 printed at the end of MODE="campaign"
UNITS_BEFORE = None                       # balance from `colab usage` at the start of this session (enables the reserve gate)
UNITS_PER_HOUR = 2.73
STAGE_CU = {"C5G": 6.0, "C5R": 6.0, "C6": 10.0, "C7": 6.0}
RESERVE_CU = 7.39
REFIT, EXTRA_SEED = True, True            # secondary unequal-data refit (C7) and A3 seed-1 flows (C6-E): declared only if they fit
DRIVE_IN, DRIVE_OUT = "/content/drive/MyDrive/UM-C1-001", "/content/drive/MyDrive/UM-FINAL"
C3_DIR, C5_DIR = None, None               # None = automatic location (read only)
"""),
        code("""
# ---- setup: Drive, L4 gate, package (extracted once per version) -----------------------------------------------
import os, sys, json, zipfile, hashlib
if not os.path.ismount("/content/drive"):
    from google.colab import drive; drive.mount("/content/drive")
import torch
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
assert "L4" in GPU, f"STOP: physical GPU is {GPU}, not an NVIDIA L4 (no CPU or other accelerator substitution)"
PKG, PROJ = f"{DRIVE_OUT}/UM-FINAL_package.zip", "/content/finalproj"
assert os.path.exists(PKG), f"upload UM-FINAL_package.zip to {DRIVE_OUT}/ first"
sha = hashlib.sha256(open(PKG, "rb").read()).hexdigest()
if not os.path.exists(f"{PROJ}/.sha") or open(f"{PROJ}/.sha").read() != sha:
    import shutil; shutil.rmtree(PROJ, ignore_errors=True)
    zipfile.ZipFile(PKG).extractall(PROJ); open(f"{PROJ}/.sha", "w").write(sha)
for m in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
    del sys.modules[m]                                         # no stale imports from an earlier package
sys.path = [p for p in sys.path if not p.startswith("/content/c") and not p.startswith("/content/finalproj") and p not in ("/content/proj", "")]
sys.path.insert(0, PROJ); os.chdir(PROJ)
print(GPU, "| package", sha[:16], json.load(open(f"{PROJ}/PACKAGE.json"))["version"])
"""),
        code("""
# ---- run --------------------------------------------------------------------------------------------------------
from src.campaign import master
from src.baselines.runner import record_units
settings = dict(approved_campaign=APPROVED_CAMPAIGN, approved_final_test=APPROVED_FINAL_TEST, frozen_manifest_sha256=FROZEN_MANIFEST_SHA256,
                units_before=UNITS_BEFORE, units_per_hour=UNITS_PER_HOUR, stage_cu=STAGE_CU, reserve_cu=RESERVE_CU, refit=REFIT,
                extra_seed=EXTRA_SEED, c3_dir=C3_DIR, c5_dir=C5_DIR, evidence_dir=PROJ)
os.makedirs(DRIVE_OUT, exist_ok=True)
record_units(DRIVE_OUT, units_before=UNITS_BEFORE, units_per_hour=UNITS_PER_HOUR, note=f"session start, MODE={MODE}")
R, OUT = master.main(MODE, DRIVE_IN, DRIVE_OUT, settings, proj=PROJ, package_zip=PKG, t0=T0)
print(json.dumps({k: v for k, v in OUT.items() if k not in ("report", "C5G", "C5R", "C6")}, indent=1, default=str)[:3000])
"""),
        code("""
# ---- summary (compact) ------------------------------------------------------------------------------------------
from IPython.display import Markdown, display
p = {"preflight": f"{DRIVE_OUT}/preflight/PREFLIGHT_REPORT.md"}.get(MODE, f"{DRIVE_OUT}/report/UM-FINAL_SYNTHESIS.md")
display(Markdown(open(p, encoding="utf-8").read()[:12000]))
if MODE == "campaign" and "selection_sha256" in OUT:
    print("STOP at the final-test gate. Selection manifest SHA-256:", OUT["selection_sha256"])
if "report" in OUT:
    print("review archive:", OUT["report"]["review_zip"])
"""),
        code("""
# ---- end of session: record the balance from `colab usage`, then release the runtime ---------------------------
UNITS_AFTER = None
if UNITS_AFTER is not None:
    print(record_units(DRIVE_OUT, units_before=UNITS_BEFORE, units_after=UNITS_AFTER, units_per_hour=UNITS_PER_HOUR, note=f"session end, MODE={MODE}"))
"""),
    ]
    return dict(cells=cells, metadata=dict(accelerator="GPU", colab=dict(gpuType="L4", provenance=[]),
                                           kernelspec=dict(display_name="Python 3", name="python3"), language_info=dict(name="python")),
                nbformat=4, nbformat_minor=5)


def main():
    dirs = ("src/contract", "src/research", "src/validation", "src/baselines", "src/stgnn", "src/diagnostics", "src/conditional",
            "src/architecture_discovery", "src/architectures", "src/screening_audit", "src/campaign")
    files = [p for d in dirs for p in sorted((ROOT / d).glob("*.py"))]
    files += [ROOT / x for x in ("src/__init__.py", "src/viz/__init__.py", "src/viz/style.py", "src/audit/__init__.py", "src/audit/rebuild_flows.py",
                                 "evidence/UM-C0-002/service_mask_p1_station_days.csv", "tests/test_architectures.py", "tests/test_campaign.py", "tests/test_campaign_corrections.py",
                                 "requirements.txt", "experiments/UM-C2/fold_od.npz", "experiments/UM-C2/fold_od.json",
                                 "experiments/UM-FINAL/build_package.py", "experiments/UM-FINAL/run_config.md", "tasks/UM-FINAL.md",
                                 "evidence/UM-FINAL-corrections.md")]
    missing = [p for p in files if not p.exists()]
    assert not missing, missing
    sha = lambda b: hashlib.sha256(b).hexdigest()
    rd = lambda p: p.read_bytes().replace(b"\r\n", b"\n") if p.suffix in (".py", ".txt", ".json", ".csv", ".md") else p.read_bytes()
    assert BC.code_hash(ROOT) == DC.C3_CODE_HASH == C.FROZEN["C3"], "C3 code changed"
    assert DC.code_hash(ROOT) == C.FROZEN["C4"], "C4 code changed"
    assert CC.code_hash(ROOT) == C.FROZEN["C45"], "C4.5 code changed"
    assert ADC.code_hash(ROOT) == C.FROZEN["C46"], "C4.6 code changed"
    from src.screening_audit import config as SA
    assert SA.code_hash(ROOT) == C.FROZEN["C47"], "C4.7 code changed"
    assert AC.code_hash(ROOT) == C.FROZEN["C5"], "C5 code changed (C5 job keys would no longer match)"
    for p in files:                                                    # no official outcome or credential can travel in the package
        assert "results" not in p.parts and p.suffix not in (".pt", ".env") and "credential" not in p.name.lower(), p
    meta = dict(version=VERSION, built_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), campaign_code_hash=C.code_hash(ROOT),
                campaign_version=C.VERSION, frozen=C.FROZEN, files={p.relative_to(ROOT).as_posix(): sha(rd(p))[:16] for p in files},
                ref_files={f: sha((CACHE / f).read_bytes())[:16] for f in REFS})
    out = ROOT / "outputs/UM-FINAL_upload"; out.mkdir(parents=True, exist_ok=True)
    z = out / "UM-FINAL_package.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.writestr(zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), (2026, 12, 27, 12, 0, 0)), rd(p))
        zf.write(CACHE / "manifest.json", "ref/manifest.json")
        for f in REFS:
            zf.write(CACHE / f, f"ref/cache/{f}")
        zf.writestr(zipfile.ZipInfo("PACKAGE.json", (2026, 12, 27, 12, 0, 0)), json.dumps(meta, indent=1))
    nb = out / NB
    nb.write_text(json.dumps(notebook(), indent=1), encoding="utf-8")
    lines = [f"{sha(z.read_bytes())}  UM-FINAL_package.zip", f"{sha(nb.read_bytes())}  {NB}"]
    if (out / "README.md").exists():
        lines.append(f"{sha((out / 'README.md').read_bytes())}  README.md")
    (out / "SHA256SUMS.txt").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print(f"{z} {z.stat().st_size / 1e6:.2f} MB, {len(files)} files, campaign code {meta['campaign_code_hash']}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
