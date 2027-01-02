"""Builds notebooks/UM-CLOSEOUT_drive_export_cell.py: one self-contained Colab cell (CPU runtime; Google Drive read-only, archives on /content downloaded to the PC) embedding app/replay.py,
app/prepare.py and app/__init__.py verbatim (their SHA-256 are printed in the cell and checked at runtime).

    python experiments/UM-CLOSEOUT/build_export_cell.py
"""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = ("app/__init__.py", "app/replay.py", "app/prepare.py")

TEMPLATE = r'''# ==== UM-CLOSEOUT-01 (v2): READ-ONLY Drive export -> Colab /content -> direct download to your PC =========================
# Run in a NEW Colab runtime with NO accelerator (Runtime > Change runtime type > CPU), signed in to the Google account that owns
# MyDrive/UM-FINAL and MyDrive/UM-C5. Google Drive is only READ (mounted read-only when Colab allows it; this code never writes
# there). Archives are built in /content/closeout_export (temporary Colab disk) and downloaded by the browser to your PC.
# No GPU, no training, no tuning, no official validation/test evaluation: the app bundle runs the frozen A3 checkpoints on CPU over
# the F4 DEVELOPMENT month (August 2025) and validates them against the saved C5 development predictions.
# Keep this tab open until every download has finished; /content is erased when the runtime ends.
BACKUP_SCOPE = "essential"   # "essential": everything except per-job prediction/target arrays and intermediate ckpt/ folders
                             #  (A3 F4 predictions kept) | "full": every file
PART_GB = 1.0                # maximum size of one backup ZIP part (smaller parts download more reliably)
REPLAY_DAYS = 7              # app replay window from 2025-08-01 00:00 UTC, origins every 15 min (<= 30)
DOWNLOAD = True              # browser downloads (set False only to inspect sizes first)
SEAL = "c535dad31ad54c24531c70d130af60b9ef75406fe03d528c158a6bcd08818f43"     # C7 selection-manifest SHA-256 (reviewed)
PACKAGE_SHA = "8518b604169a042bc8a25de5433f0771e87c59bd8b6f3b8899b6c49a59f9915d"  # UM-FINAL package 2 (frozen src/)
APP_SHA = __APP_SHA__
APP_FILES = __APP_FILES__


def closeout_export():
    import csv, hashlib, json, os, shutil, sys, time, zipfile
    from datetime import datetime, timezone
    from pathlib import Path
    os.environ["CUDA_VISIBLE_DEVICES"] = ""                                    # CPU only
    if not os.path.ismount("/content/drive"):
        from google.colab import drive
        try:
            drive.mount("/content/drive", readonly=True)                       # read-only mount where supported
        except TypeError:
            drive.mount("/content/drive")                                      # older Colab: still never written below
    t0 = time.time()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    MY = Path("/content/drive/MyDrive")
    ROOTS = {"UM-FINAL": MY / "UM-FINAL", "UM-C5": MY / "UM-C5", "UM-C3": MY / "UM-C1-001" / "UM-C3"}
    DRIVE_IN = MY / "UM-C1-001"
    EXP = Path("/content/closeout_export") / ts                                # every output lives here (temporary disk)
    WORK = Path("/content/closeout_work")
    EXP.mkdir(parents=True); WORK.mkdir(exist_ok=True)
    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        return h.hexdigest()
    def free_gb():
        return shutil.disk_usage("/content").free / 2**30
    missing = [k for k, p in ROOTS.items() if not p.is_dir()]
    assert not missing, f"STOP: {missing} not found under {MY}: run this cell in the Google account that ran the campaign"
    for rel, src in APP_FILES.items():
        assert hashlib.sha256(src.encode("utf-8")).hexdigest() == APP_SHA[rel], f"embedded {rel} altered"
    F, C5 = ROOTS["UM-FINAL"], ROOTS["UM-C5"]

    # ---- 1. frozen selection seal (read-only) ------------------------------------------------------------------------------
    sm, fm, smh = F / "c7/selection_manifest.json", F / "c7/freeze_manifest.json", F / "c7/selection_manifest.sha256"
    seal = sha(sm)
    assert seal == SEAL == smh.read_text().strip(), f"STOP: selection seal {seal} != reviewed {SEAL}"
    sel, frz = json.loads(sm.read_text()), json.loads(fm.read_text())
    assert sel.get("freeze_manifest_sha256") == sha(fm), "STOP: freeze manifest does not match the selection manifest"
    print(f"selection seal verified {seal[:16]}...; freeze manifest {sel['freeze_manifest_sha256'][:16]}...")

    # ---- 2. SHA-256 inventory of every file (read-only walk) ----------------------------------------------------------------
    def category(rel):
        r = "/" + rel
        if r.endswith("/final_model.pt"): return "checkpoint"
        if "/ckpt/" in r or r.endswith(("_last.pt", "_best.pt")): return "intermediate_checkpoint"
        if "/predictions/" in r: return "prediction_array"
        if "/targets/" in r: return "target_array"
        if r.startswith("/c7/"): return "c7"
        if r.startswith(("/units/", "/jobs/")): return "unit_or_job"
        if r.endswith((".md", ".csv", ".json", ".txt", ".png", ".pdf", ".ipynb", ".log")): return "record"
        return "other"
    keep = {f"predictions/A3/F4_{t}_s0.npz" for t in ("departures", "arrivals", "status")}
    rows = []
    for name, root in ROOTS.items():
        files = sorted(p for p in root.rglob("*") if p.is_file())
        if name == "UM-C3":
            files = [p for p in files if "/jobs/B09/" in p.as_posix() and "/F4_s0/" in p.as_posix() and p.name == "final_model.pt"]
        for p in files:
            rel = p.relative_to(root).as_posix(); cat = category(rel)
            if name == "UM-FINAL" and rel == "UM-FINAL_package.zip":
                inb, why = False, "package 2 already on the PC (SHA-256 checked below)"
            elif BACKUP_SCOPE == "full" or cat not in ("prediction_array", "target_array", "intermediate_checkpoint") or rel in keep:
                inb, why = True, ""
            else:
                inb, why = False, f"{cat} excluded by scope '{BACKUP_SCOPE}'"
            rows.append(dict(root=name, path=rel, bytes=p.stat().st_size, sha256=sha(p), category=cat, in_backup=inb, excluded_reason=why))
        n = [r for r in rows if r["root"] == name]
        print(f"inventory {name}: {len(n)} files, {sum(r['bytes'] for r in n) / 2**30:.2f} GB "
              f"({sum(r['bytes'] for r in n if r['in_backup']) / 2**30:.2f} GB in backup)")
    have = {(r["root"], r["path"]): r for r in rows}
    need = [("UM-C5", f"jobs/A3/{t}/F4_s0/{n}") for t in ("departures", "arrivals", "status") for n in ("final_model.pt", "config.json", "done.json")]
    need += [("UM-C5", p) for p in sorted(keep)] + [("UM-FINAL", p) for p in ("c7/freeze_manifest.json", "c7/selection_manifest.json",
             "c7/selection_manifest.sha256", "c7/test/TEST_DONE.json")]
    absent = [f"{a}/{b}" for a, b in need if (a, b) not in have]
    stages = {s: sum(1 for r in rows if r["root"] == "UM-FINAL" and r["path"].startswith(("units/" + s, "jobs/" + s, s.lower())))
              for s in ("C5G", "C5R", "C6", "C7")}
    frozen = {e["task"]: e.get("sha256") for e in frz["entries"] if e["model"] == "A3"}
    ck_match = {t: have.get(("UM-C5", f"jobs/A3/{t}/F4_s0/final_model.pt"), {}).get("sha256") == frozen.get(t) for t in frozen}
    print("required artifacts missing:", absent or "none", "| A3 checkpoints match the C7 frozen portfolio:", ck_match,
          "| UM-FINAL files by stage prefix:", stages)
    pkg = F / "UM-FINAL_package.zip"
    assert sha(pkg) == PACKAGE_SHA, "STOP: unexpected UM-FINAL package"

    # ---- 3. archives on /content (never on Drive), each verified -------------------------------------------------------------
    STORE = (".npz", ".npy", ".pt", ".zip", ".png", ".pdf", ".parquet")
    made = []
    def write_zip(zp, members):                                    # members: [(source Path, arcname, expected sha256)]
        with zipfile.ZipFile(zp, "w", allowZip64=True) as z:
            for src, arc, _ in members:
                z.write(src, arc, compress_type=zipfile.ZIP_STORED if arc.endswith(STORE) else zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(zp) as z:                             # integrity: CRC of every member + member SHA-256 + count
            assert z.testzip() is None and len(z.namelist()) == len(members), f"STOP: ZIP integrity failure {zp.name}"
            for _, arc, h in members:
                if h:
                    d = hashlib.sha256()
                    with z.open(arc) as f:
                        for b in iter(lambda: f.read(1 << 24), b""):
                            d.update(b)
                    assert d.hexdigest() == h, f"STOP: member SHA-256 mismatch {zp.name}:{arc}"
        made.append(zp)
        print(f"  {zp.name}: {len(members)} files, {zp.stat().st_size / 2**20:.1f} MB, CRC + SHA-256 verified")
    # (a) frozen manifests + every checkpoint named by the C7 freeze manifest + A3 checkpoints/configs (small, downloaded first)
    mem = [(p, f"UM-FINAL/c7/{p.name}", sha(p)) for p in (sm, smh, fm)]
    for e in frz["entries"] + frz.get("comparator_checkpoints", []):
        ck = Path(e.get("checkpoint") or "")
        if ck.is_file():
            mem.append((ck, "freeze_checkpoints/" + ck.as_posix().split("/MyDrive/", 1)[-1], e.get("sha256") or sha(ck)))
    for t in ("departures", "arrivals", "status"):
        for n in ("final_model.pt", "config.json", "done.json"):
            p = C5 / "jobs/A3" / t / "F4_s0" / n
            if p.is_file():
                mem.append((p, f"checkpoints/A3/{t}/F4_s0/{n}", have[("UM-C5", f"jobs/A3/{t}/F4_s0/{n}")]["sha256"]))
    write_zip(EXP / f"UM-CLOSEOUT_frozen_manifests_checkpoints_{ts}.zip", list({a: (s, a, h) for s, a, h in mem}.values()))
    # (b) the app bundle (CPU replay, validated)
    if not absent:
        proj = WORK / "proj"
        shutil.rmtree(proj, ignore_errors=True); zipfile.ZipFile(pkg).extractall(proj)
        for rel, src in APP_FILES.items():
            (proj / rel).parent.mkdir(parents=True, exist_ok=True); (proj / rel).write_text(src, encoding="utf-8")
        cache = Path("/content/cache")
        if not (cache / "manifest.json").exists():
            assert free_gb() > 4, "STOP: not enough /content disk for the cache copy"
            shutil.copytree(DRIVE_IN / "c1_cache", cache, dirs_exist_ok=True)            # read from Drive, written to /content
        srcd = WORK / "src"; shutil.rmtree(srcd, ignore_errors=True); srcd.mkdir()
        (srcd / "cache").symlink_to(cache, target_is_directory=True)
        (srcd / "selected_stations_1200.csv").write_bytes(zipfile.ZipFile(DRIVE_IN / "urban_mobility_1200.zip").read("selected_stations_1200.csv"))
        for t in ("departures", "arrivals", "status"):
            d = srcd / "checkpoints/A3" / t / "F4_s0"; d.mkdir(parents=True)
            for n in ("final_model.pt", "config.json", "done.json"):
                shutil.copy2(C5 / "jobs/A3" / t / "F4_s0" / n, d / n)
            r = srcd / "reference/predictions/A3"; r.mkdir(parents=True, exist_ok=True)
            shutil.copy2(C5 / f"predictions/A3/F4_{t}_s0.npz", r)
        shutil.copy2(fm, srcd / "freeze_manifest.json")
        for m in [m for m in sys.modules if m in ("src", "app") or m.startswith(("src.", "app."))]:
            del sys.modules[m]
        sys.path.insert(0, str(proj))
        from app import prepare as PRP
        info = PRP.prepare(srcd, days=REPLAY_DAYS, bundle_out=EXP / "app_bundle.zip")
        made.append(EXP / "app_bundle.zip")
        print("app bundle:", json.dumps(dict(validation=info.get("validation"), forecasts=info["forecasts_available"],
                                             freeze=info.get("freeze_manifest")), default=str)[:1500])
    # (c) backup parts per root, <= PART_GB each (C5G / C5R / C6 / C7 units, decisions, reports live under UM-FINAL)
    for name, root in ROOTS.items():
        sel_rows = [r for r in rows if r["root"] == name and r["in_backup"]]
        parts, cur, size = [], [], 0
        for r in sel_rows:
            if cur and size + r["bytes"] > PART_GB * 2**30:
                parts.append(cur); cur, size = [], 0
            cur.append(r); size += r["bytes"]
        if cur:
            parts.append(cur)
        need_gb = sum(r["bytes"] for r in sel_rows) / 2**30
        assert free_gb() > need_gb + 1, f"STOP: /content has {free_gb():.1f} GB free, {name} needs {need_gb:.1f} GB (use smaller scope)"
        for i, part in enumerate(parts, 1):
            write_zip(EXP / f"{name}_{BACKUP_SCOPE}_{ts}_part{i:02d}of{len(parts):02d}.zip", [(root / r["path"], r["path"], r["sha256"]) for r in part])

    # ---- 4. records + checksums ----------------------------------------------------------------------------------------------
    with open(EXP / "inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summ = dict(utc=ts, scope=BACKUP_SCOPE, part_gb=PART_GB, seal=seal, freeze_manifest_sha256=sel["freeze_manifest_sha256"],
                files=len(rows), bytes=sum(r["bytes"] for r in rows), stage_files=stages, missing_required=absent,
                a3_checkpoints_match_freeze=ck_match, archives={p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in made},
                drive_written=False, gpu_used=False, seconds=round(time.time() - t0), app_files=APP_SHA,
                note="Drive read-only; development-month replay only; no official validation/test rows read by the app bundle")
    (EXP / "CLOSEOUT_EXPORT.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    files = sorted(p for p in EXP.iterdir() if p.is_file())
    (EXP / "SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.name}\n" for p in files), encoding="utf-8")
    print(f"export ready in {summ['seconds']} s: {EXP} ({sum(p.stat().st_size for p in files) / 2**30:.2f} GB)")
    if DOWNLOAD:                                                   # small, critical files first; backups last
        from google.colab import files as colab_files
        order = sorted(EXP.iterdir(), key=lambda p: (p.stat().st_size > 50 * 2**20, p.name))
        for p in order:
            print("downloading", p.name, f"{p.stat().st_size / 2**20:.1f} MB")
            colab_files.download(str(p))
    return summ


SUMMARY = closeout_export()
'''


def build():
    files = {f: (ROOT / f).read_text(encoding="utf-8") for f in FILES}
    shas = {f: hashlib.sha256(s.encode("utf-8")).hexdigest() for f, s in files.items()}
    cell = TEMPLATE.replace("__APP_SHA__", repr(shas)).replace("__APP_FILES__", repr(files))
    out = ROOT / "notebooks" / "UM-CLOSEOUT_drive_export_cell.py"
    out.write_text(cell, encoding="utf-8")
    compile(cell, str(out), "exec")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest(), shas)


if __name__ == "__main__":
    build()
