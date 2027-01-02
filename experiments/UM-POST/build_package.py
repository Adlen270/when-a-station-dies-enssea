"""Build the UM-POST upload: outputs/UM-POST_upload/{UM-POST_package.zip, UM-POST_Supplementary.ipynb, SHA256SUMS.txt}.
Run from the project root:  .venv/Scripts/python experiments/UM-POST/build_package.py
Contents: the frozen src packages (hashes asserted), src/post (supplementary wrappers), tests/test_post.py, experiments/UM-POST
(reference statistics, POST-07/08 scripts), fold OD, cache reference files. No raw data, predictions, weights or credentials.
The notebook embeds the package SHA-256 and refuses any other package."""

import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.architectures import config as AC  # noqa: E402
from src.baselines import config as BC  # noqa: E402
from src.post import config as PCFG  # noqa: E402
from src.stgnn import config as SC  # noqa: E402

VERSION = "UM-POST-package-1"
CACHE = ROOT / "work/UM-C0-003/cache"
REFS = ["retro/outage_intervals.csv", "static/norm_stats.json", "static/static_features.npy"]
NB = "UM-POST_Supplementary.ipynb"
STAMP = (2026, 12, 27, 18, 0, 0)


def md(s):
    return dict(cell_type="markdown", metadata={}, source=s.strip("\n").splitlines(True))


def code(s):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n").splitlines(True))


def notebook(pkg_sha):
    exp, up = PCFG.estimates()
    r = PCFG.RATE_CU_PER_H
    rows = "\n".join(f"| {e} | {PCFG.EXPERIMENTS[e]['title']} | {exp[e]:.2f} h / {exp[e] * r:.2f} CU | {up[e]:.2f} h / {up[e] * r:.2f} CU |"
                     for e in PCFG.ORDER)
    cells = [
        md(f"""
# UM-POST — final supplementary experiments (*post-test supplementary analysis*), NVIDIA L4 only

The C0–C7 campaign is closed; A3 RASP-Net remains the selected architecture. Development folds only; no official validation or
test rows are loaded. **Google Drive is mounted read-only and nothing is ever written there.** The package is uploaded from your
PC into Colab temporary storage; all results are written to `/content/UM-POST/` and downloaded to your PC.

| MODE | what it does |
|---|---|
| `preflight` | L4 + read-only Drive gates, frozen code / reference / data / job-key parity, checkpoint SHA-256 + strict load, boundary, C3 key identity and C5 checks, q-intervention and diagonal-support checks, budget plan. No training. |
| `run` | needs `APPROVED = True` (ChatGPT review + Amine's approval) and `CU_BALANCE_NOW`: preflight, then POST-01 → POST-06 in order, each behind an upper-estimate gate. |

Estimated cost at {r} CU/h (expected / conservative upper = worst-case epochs × 1.25; setup ≈ 0.25 h, report reserve 0.1 h):

| ID | experiment | expected | upper |
|---|---|---|---|
{rows}

Hard maximum 12 CU including setup and reporting; effective cap = min(12, balance − 3). POST-06 is dropped first when the plan
does not fit; the first experiment that does not fit stops the sequence. **Interruption:** a verified resume snapshot
(`UM-POST_resume_*.zip`, checkpoints included) is downloaded after every job and every ≤ 15 min of training. In a new runtime set
`RESUME = True`, run all, and upload the newest snapshot when asked.
"""),
        code(f"""
# ---- settings ------------------------------------------------------------------------------------------------------
import time; T0 = time.time()
MODE = "preflight"                 # "preflight" | "run"
APPROVED = False                   # True only after ChatGPT's review AND Amine's explicit approval
CU_BALANCE_NOW = None              # compute units shown by Colab now (required for MODE="run"; protects >= 3 CU)
RATE = {r}                          # CU per hour of the L4 runtime (replace with the rate Colab shows, if different)
EXPERIMENTS = {list(PCFG.ORDER)}
RESUME = False                     # True in a new runtime after an interruption: upload the newest UM-POST_resume_*.zip
DOWNLOAD_PREDICTIONS = False       # prediction arrays are large; they stay in /content unless set True
PACKAGE_SHA256 = "{pkg_sha}"
"""),
        code("""
# ---- setup: L4 gate, READ-ONLY Drive, local package upload, cache copy (Drive is only read) ---------------------------
import os, sys, json, zipfile, hashlib, shutil
from pathlib import Path
import torch
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
assert "L4" in GPU, f"STOP: physical GPU is {GPU}; UM-POST runs only on an NVIDIA L4 (no substitution)"
from google.colab import drive, files
MOUNTED_RO = False
if os.path.ismount("/content/drive"):
    opts = [l.split()[3] for l in open("/proc/mounts") if l.split()[1] == "/content/drive"]
    assert opts and "ro" in opts[0].split(","), "STOP: Drive is already mounted read-write in this runtime: Runtime > Restart, then run all"
else:
    try:
        drive.mount("/content/drive", readonly=True); MOUNTED_RO = True
    except TypeError:
        raise SystemExit("STOP: this Colab cannot mount Drive read-only; do not continue")
OUT, PKG, PROJ = Path("/content/UM-POST"), Path("/content/UM-POST_package.zip"), Path("/content/UM-POST/code")
OUT.mkdir(parents=True, exist_ok=True)
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
if not PKG.exists() or sha256(PKG) != PACKAGE_SHA256:
    print("Upload UM-POST_package.zip from your PC:")
    up = files.upload()
    name = next(n for n in up if n.startswith("UM-POST_package"))
    Path(name).replace(PKG)
assert sha256(PKG) == PACKAGE_SHA256, "STOP: the uploaded package is not the reviewed UM-POST package"
if not (PROJ / ".sha").exists() or (PROJ / ".sha").read_text() != PACKAGE_SHA256:
    shutil.rmtree(PROJ, ignore_errors=True); zipfile.ZipFile(PKG).extractall(PROJ); (PROJ / ".sha").write_text(PACKAGE_SHA256)
for m in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
    del sys.modules[m]
sys.path.insert(0, str(PROJ)); os.chdir(PROJ)
from src.research import setup as SU
CACHE, DCACHE = Path("/content/cache"), Path("/content/drive/MyDrive/UM-C1-001/c1_cache")
if not (CACHE / "manifest.json").exists():
    assert (DCACHE / "manifest.json").exists(), f"STOP: {DCACHE} not found (read-only source of the verified cache)"
    shutil.copytree(DCACHE, CACHE)                                  # Drive -> /content (read only)
SU.normalise_platform_outputs(CACHE, PROJ, print)                    # writes only inside /content/cache
v = SU.verify(CACHE, PROJ / "ref/manifest.json")
assert not v["manifest_mismatches"] and not v["recomputed_mismatches"], f"STOP: cache verification failed: {v}"
if RESUME and not (OUT / "run" / "post_ledger.json").exists():
    from src.post import package as PK
    print("Upload the newest UM-POST_resume_*.zip:")
    up = files.upload()
    snap = sorted(n for n in up if n.startswith("UM-POST_resume_"))[-1]
    print("restored ledger:", PK.restore(snap, OUT / "run", OUT) is not None)
print(GPU, "| package", PACKAGE_SHA256[:16], "| cache verified | Drive read-only:", MOUNTED_RO or "ro (existing mount)")
"""),
        code("""
# ---- run ----------------------------------------------------------------------------------------------------------
from src.post import driver
S = dict(MODE=MODE, APPROVED=APPROVED, CU_BALANCE_NOW=CU_BALANCE_NOW, RATE=RATE, EXPERIMENTS=EXPERIMENTS, OUT=str(OUT), CACHE=str(CACHE),
         DOWNLOAD_PREDICTIONS=DOWNLOAD_PREDICTIONS, PACKAGE_SHA256=PACKAGE_SHA256, T0=T0, DRIVE_MOUNTED_READONLY_BY_NOTEBOOK=MOUNTED_RO)
RES = driver.execute(S, downloader=files.download)
print(json.dumps(dict(plan=RES["plan"]["included"], status=RES["status"], drive_unchanged=RES["checks"]["drive_unchanged"]["ok"]), indent=1)[:3000])
"""),
        code("""
# ---- summary ------------------------------------------------------------------------------------------------------
from IPython.display import Markdown, display
display(Markdown((OUT / "run/report/POST_REPORT.md").read_text(encoding="utf-8")[:15000]))
print("Downloaded to your PC: UM-POST_results_*.zip, UM-POST_checkpoints_*.zip, UM-POST_SHA256SUMS_*.txt (+ resume snapshots).")
print("Record the compute-unit balance now shown by Colab, then disconnect and delete the runtime.")
"""),
    ]
    return dict(cells=cells, metadata=dict(accelerator="GPU", colab=dict(gpuType="L4", provenance=[]),
                                           kernelspec=dict(display_name="Python 3", name="python3"), language_info=dict(name="python")),
                nbformat=4, nbformat_minor=5)


def main():
    dirs = ("src/contract", "src/research", "src/validation", "src/baselines", "src/stgnn", "src/diagnostics", "src/conditional",
            "src/architecture_discovery", "src/architectures", "src/screening_audit", "src/campaign", "src/post")
    files = [p for d in dirs for p in sorted((ROOT / d).glob("*.py"))]
    files += [ROOT / x for x in ("src/__init__.py", "src/viz/__init__.py", "src/viz/style.py", "src/audit/__init__.py", "src/audit/rebuild_flows.py",
                                 "evidence/UM-C0-002/service_mask_p1_station_days.csv", "tests/test_post.py", "requirements.txt",
                                 "experiments/UM-C2/fold_od.npz", "experiments/UM-C2/fold_od.json", "experiments/UM-POST/build_package.py",
                                 "experiments/UM-POST/post07_thresholds.py", "experiments/UM-POST/post08_seasonal_profile.py", "tasks/UM-POST.md")]
    files += sorted(p for p in (ROOT / "experiments/UM-POST/reference").rglob("*") if p.is_file())
    missing = [p for p in files if not p.exists()]
    assert not missing, missing
    got = dict(C3=BC.code_hash(ROOT), C5=AC.code_hash(ROOT), C3B=SC.code_hash(ROOT))
    assert got == PCFG.FROZEN_CODE, f"frozen code changed: {got}"
    for p in files:
        assert p.suffix not in (".pt", ".env") and "credential" not in p.name.lower(), p
    sha = lambda b: hashlib.sha256(b).hexdigest()                                       # noqa: E731
    text = (".py", ".txt", ".md", ".csv")
    rd = lambda p: p.read_bytes().replace(b"\r\n", b"\n") if p.suffix in text and "reference" not in p.parts else p.read_bytes()  # noqa: E731
    meta = dict(version=VERSION, label=PCFG.LABEL, frozen=got, files={p.relative_to(ROOT).as_posix(): sha(rd(p))[:16] for p in files},
                ref_files={f: sha((CACHE / f).read_bytes())[:16] for f in REFS}, estimates=dict(zip(("expected_h", "upper_h"), PCFG.estimates())))
    out = ROOT / "outputs/UM-POST_upload"
    out.mkdir(parents=True, exist_ok=True)
    z = out / "UM-POST_package.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.writestr(zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), STAMP), rd(p), zipfile.ZIP_DEFLATED)
        for name, src in [("ref/manifest.json", CACHE / "manifest.json")] + [(f"ref/cache/{f}", CACHE / f) for f in REFS]:
            zf.writestr(zipfile.ZipInfo(name, STAMP), src.read_bytes(), zipfile.ZIP_DEFLATED)
        zf.writestr(zipfile.ZipInfo("PACKAGE.json", STAMP), json.dumps(meta, indent=1, default=str), zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(z) as zf:
        assert zf.testzip() is None
    zsha = sha(z.read_bytes())
    nb = out / NB
    nb.write_text(json.dumps(notebook(zsha), indent=1), encoding="utf-8")
    lines = [f"{zsha}  UM-POST_package.zip", f"{sha(nb.read_bytes())}  {NB}"]
    (out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{z} {z.stat().st_size / 1e6:.2f} MB, {len(files)} files")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
