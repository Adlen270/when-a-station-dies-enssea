# UM-FINAL — C5R follow-up only (same L4 notebook, AFTER completed C7 final test).
# LOCAL COLAB DISK ONLY. The final ZIP downloads to your PC, not Drive.
# Keep the runtime connected until the ZIP download finishes. Update the actual CU balance.
UNITS_NOW = 19.7
FOLLOWUP_CAP_CU = 6.0

def run_c5r_followup():
    import gc, hashlib, json, math, shutil, time, zipfile
    from pathlib import Path
    import pandas as pd
    import torch
    from src.campaign import config as C
    from src.campaign.runner import CampaignRunner
    from src.campaign.ledger import jload, jdump, REPORT_RESERVE_H
    from src.research import setup
    from src.research.common import require_l4

    t0 = time.time()
    assert UNITS_NOW is not None and math.isfinite(float(UNITS_NOW)), "Set UNITS_NOW to the current Colab balance."
    assert 0 < FOLLOWUP_CAP_CU <= 6.0, "Follow-up cap must be in (0, 6] CU."
    device, gpu = require_l4()
    assert device == "cuda" and "L4" in gpu, "NVIDIA L4 required."
    src = Path("/content/drive/MyDrive/UM-FINAL")
    dst = Path("/content/UM-C5R-FOLLOWUP")
    proj = Path("/content/finalproj")
    pkg = src / "UM-FINAL_package.zip"
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    expected = "8518b604169a042bc8a25de5433f0771e87c59bd8b6f3b8899b6c49a59f9915d"
    assert pkg.is_file() and sha(pkg) == expected, "STOP: unexpected master package; request review."
    assert (proj / ".sha").read_text().strip() == expected, "Run the existing settings and setup cells first."
    assert C.code_hash(proj) == C.code_hash(), "STOP: different extracted campaign source."
    # Check only the seal/completion record, not any official-test metrics.
    seal = src / "c7/selection_manifest.json"
    seal_sha = sha(seal)
    assert (src / "c7/selection_manifest.sha256").read_text().strip() == seal_sha
    assert (jload(src / "c7/test/TEST_DONE.json") or {}).get("selection_sha256") == seal_sha, (
        "STOP: complete the approved C7 final test FIRST. This is supplemental development-only work.")
    promo_path = src / "decisions/c5r_promotion.json"
    promo = jload(promo_path)
    assert promo and promo["promoted"] == ["R1", "R3", "R7"] and promo.get("hybrid") is None, (
        "STOP: original screening promotion differs from the reviewed result.")
    profile_path = src / "profile/campaign_profile.json"
    profile = jload(profile_path)
    assert profile and all(r in profile["rep_s_per_step"] and r in profile["rep_pred_s_per_origin"] for r in C.REPS)
    assert tuple(C.FOLDS) == ("F1", "F2", "F3", "F4")
    assert tuple(sorted(C.FLOW_TASKS)) == ("arrivals", "departures")
    # This branch never writes to UM-FINAL and cannot update C6/C7 selection.
    dst.mkdir(exist_ok=True)
    plan_path = dst / "followup_config.json"
    reserve = float(C.PROTECTED_RESERVE_CU)
    # The original 28-CU campaign cap and 7.39-CU reserve are equivalent at the original 35.39 balance.
    cap = min(float(FOLLOWUP_CAP_CU), float(UNITS_NOW) - reserve)
    if plan_path.exists():
        plan = jload(plan_path)
        assert plan["package_sha256"] == expected and plan["selection_sha256"] == seal_sha
        assert plan["promotion_sha256"] == sha(promo_path) and plan["profile_sha256"] == sha(profile_path)
        assert plan["cap_cu"] <= float(FOLLOWUP_CAP_CU), "Keep the original follow-up cap on resume."
    else:
        assert cap > 0.5, "Not enough compute units above the protected reserve."
        plan = dict(cap_cu=cap, balance_at_approval=float(UNITS_NOW), package_sha256=expected,
                    selection_sha256=seal_sha, promotion_sha256=sha(promo_path), profile_sha256=sha(profile_path),
                    reps=promo["promoted"], folds=list(C.FOLDS), tasks=list(C.FLOW_TASKS),
                    scope="selection-conditioned supplemental development evaluation; no change to C7")
        jdump(plan, plan_path)
    assert float(UNITS_NOW) > reserve, "Protected reserve reached."
    assert float(UNITS_NOW) <= plan["balance_at_approval"] + 0.05, "Balance changed; review follow-up budget."
    assert shutil.disk_usage(dst).free / 2**30 > C.STORAGE["min_free_gb"] + 0.25, "Insufficient local Colab runtime disk space."
    def frozen_copy(a, b):
        b.parent.mkdir(parents=True, exist_ok=True)
        if b.exists():
            assert sha(a) == sha(b), f"Frozen source changed: {b.name}"
        else:
            shutil.copy2(a, b)
    frozen_copy(pkg, dst / "code/UM-FINAL_package.zip")
    frozen_copy(profile_path, dst / "profile/campaign_profile.json")
    frozen_copy(promo_path, dst / "decisions/c5r_promotion.json")
    screen_table = src / "decisions/c5r_screening.csv"
    if screen_table.exists():
        frozen_copy(screen_table, dst / "decisions/c5r_screening.csv")
    jdump({"stages": {"C5R": {"included": ["screen", "controls", "alt1", "alt2", "alt3"]}}},
          dst / "preflight/declared_schedule.json")
    # Release prior runner (may contain official-period GPU tensors). Build a fresh dev-only runner.
    globals().pop("R", None)
    globals().pop("CTX", None)
    globals().pop("OUT", None)
    gc.collect()
    torch.cuda.empty_cache()
    # Read-only restore: never call setup.prepare, which may synchronise files back to Drive.
    cache = Path("/content/cache")
    drive_cache = Path("/content/drive/MyDrive/UM-C1-001/c1_cache")
    if not (cache / "manifest.json").exists():
        assert (drive_cache / "manifest.json").is_file(), "STOP: verified source cache missing."
        shutil.copytree(drive_cache, cache, dirs_exist_ok=True)
    root = cache / "root_extra"
    ref = json.loads((proj / "ref/manifest.json").read_text())
    assert all((cache / k).is_file() for k in ref["outputs"]), "STOP: incomplete local verified cache."
    assert all((root / k).is_file() for k in setup.ROOT_EXTRA), "STOP: incomplete local root_extra."
    ver = setup.verify(cache, proj / "ref/manifest.json")
    assert not ver["manifest_mismatches"] and not ver["recomputed_mismatches"], f"Cache integrity mismatch: {ver}"
    jdump(ver, dst / "cache_verification.json")
    settings = dict(stages=("C5R",), folds=C.FOLDS, tasks=C.TASKS,
                    units_per_hour=C.UNITS_PER_HOUR, units_before=float(UNITS_NOW),
                    balance_at_approval=plan["balance_at_approval"], reserve_cu=reserve,
                    stage_cu={"C5G": 0.0, "C5R": plan["cap_cu"], "C6": 0.0, "C7": 0.0},
                    refit=False, extra_seed=False, approved_campaign=False, approved_final_test=False,
                    c3_dir="/content/drive/MyDrive/UM-C1-001/UM-C3",
                    c5_dir="/content/drive/MyDrive/UM-C5", evidence_dir=str(proj))

    class FollowupRunner(CampaignRunner):
        def key_for(self, uid):
            return C.unit_key(uid=uid, stage="C5R", code=self.code_c, data=self.data, extra=None)

        def load_unit_stats(self, st, uid, name="stats.npz"):
            # Never analyse orphaned statistics from a failed/partial job.
            if st != "C5R" or not self.unit_done(st, uid, self.key_for(uid)):
                return None
            return super().load_unit_stats(st, uid, name)

    runner = FollowupRunner(dst, cache, root, device, settings=settings, t0=t0)
    runner.L.begin("C5R")
    runner.L.reconcile(float(UNITS_NOW))
    # Whole-group budget planning must also account for measured CU since the first follow-up session.
    ledger_remaining = runner.L.remaining_h
    def bounded_remaining(stage):
        rate = float(C.UNITS_PER_HOUR)
        session_h = runner.L.session_h()
        measured_prior_cu = max(0.0, plan["balance_at_approval"] - float(UNITS_NOW))
        measured_h = (plan["cap_cu"] - measured_prior_cu) / rate - session_h - REPORT_RESERVE_H
        reserve_h = (float(UNITS_NOW) - reserve) / rate - session_h - REPORT_RESERVE_H
        return min(ledger_remaining(stage), measured_h, reserve_h)
    runner.L.remaining_h = bounded_remaining
    assert runner.cd.T == C.DEV_END == 29184 and runner.cd.N == 1200 and not runner.sealed
    # All copies must match code/data keys, and no completed source job is retrained.
    screens = [f"screen/{r}/{t}" for r in C.REPS for t in C.FLOW_TASKS]
    controls = [f"rep/{r}/{t}/{f}" for r in ("R0", "R0L") for t in C.FLOW_TASKS for f in C.FOLDS]
    wanted = [f"rep/{r}/{t}/{f}" for r in promo["promoted"] for t in C.FLOW_TASKS for f in C.FOLDS]
    rep_files = ["stats.npz", "model.pt", "curves.csv"] + [f"stats_{sc}.npz" for sc in C.CORRUPT_EVAL if sc != "clean"]
    def validate_done(d, uid):
        rec = jload(d / "done.json")
        assert rec and rec["uid"] == uid and rec["key"] == runner.key_for(uid), f"Invalid done record: {uid}"
        files = ["curves.csv"] if uid.startswith("screen/") else rep_files
        for name in files:
            p = d / name
            assert p.is_file() and p.stat().st_size > 0, f"Missing artifact: {uid}/{name}"
    for uid in screens + controls + wanted:
        a = src / "units/C5R" / uid.replace("/", "_")
        b = runner.unit_dir("C5R", uid)
        if (a / "done.json").exists():
            validate_done(a, uid)
            b.mkdir(parents=True, exist_ok=True)
            for p in a.iterdir():
                if p.is_file() and p.name != "done.json":
                    frozen_copy(p, b / p.name)
            frozen_copy(a / "done.json", b / "done.json")
        if (b / "done.json").exists():
            validate_done(b, uid)
        elif uid in screens or uid in controls:
            raise RuntimeError(f"STOP: missing original screening/control {uid}; not retraining.")
    missing = [uid for uid in wanted if not runner.unit_done("C5R", uid, runner.key_for(uid))]
    print(f"Verified {len(screens)} screening + {len(controls)} control jobs; {len(missing)}/{len(wanted)} alternative jobs pending.")
    for rep in promo["promoted"]:
        rem = [u for u in missing if u.startswith(f"rep/{rep}/")]
        upper_s = sum(runner.est("rep", u.split("/")[-1], u.split("/")[-2], rep) for u in rem) * runner.CS["margin"]
        print(f"{rep}: {len(rem)}/8 pending; profiled conservative estimate {upper_s/60:.1f} min / {upper_s/3600*C.UNITS_PER_HOUR:.2f} CU")
    runner.L.tick()
    print("Remaining follow-up cap:", round(runner.L.remaining_h("C5R") * C.UNITS_PER_HOUR, 2), "CU before report reserve")
    if missing:
        runner.run_c5r()
    else:
        runner.decide_c5r(promo)
    # Coverage is explicit; incomplete representation groups are not confirmatory.
    rows = []
    for uid in wanted:
        _, rep, task, fold = uid.split("/")
        ok = runner.unit_done("C5R", uid, runner.key_for(uid))
        if ok:
            validate_done(runner.unit_dir("C5R", uid), uid)
        rows.append(dict(rep=rep, task=task, fold=fold, completed=ok))
    cov = pd.DataFrame(rows)
    cov.to_csv(dst / "report/followup_coverage.csv", index=False)
    print(cov.groupby(["rep", "task"]).completed.agg(["sum", "count"]).to_string())
    assert sha(seal) == seal_sha, "The original seal changed externally; investigate."
    runner.L.tick()
    archive = dst / "UM-C5R_followup_review.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in [plan_path, dst / "budget_ledger.json", *sorted((dst / "report").glob("*.csv")),
                  *sorted((dst / "decisions").glob("*.json")), *sorted((dst / "decisions").glob("*.csv"))]:
            if p.is_file():
                z.write(p, p.relative_to(dst))
    print("Follow-up only:", archive)
    print("No official-test evaluation or C7 re-selection performed. Results are supplemental/exploratory.")

# Always preserve completed/partial artifacts locally, even if a later job raises an error.
# Only this new folder is archived; original Drive files are not altered.
def download_c5r_backup():
    import hashlib, shutil, time, zipfile
    from pathlib import Path
    from google.colab import files

    root = Path("/content/UM-C5R-FOLLOWUP")
    if not (root / "followup_config.json").is_file():
        print("No follow-up results to archive.")
        return
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    archive = Path(shutil.make_archive(
        f"/content/UM-C5R_FOLLOWUP_FULL_{stamp}", "zip", root_dir=root
    ))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None, "STOP: ZIP integrity check failed."
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print(f"PC backup: {archive.name} ({archive.stat().st_size/2**20:.1f} MiB)")
    print("SHA-256:", digest)
    print("Wait until the browser has finished downloading this ZIP before disconnecting.")
    files.download(str(archive))

try:
    run_c5r_followup()
finally:
    download_c5r_backup()
