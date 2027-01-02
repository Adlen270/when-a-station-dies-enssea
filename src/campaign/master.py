"""UM-FINAL master entry point (one notebook, four modes).

MODE = "preflight"  artifacts (C3 under MyDrive/UM-C1-001/UM-C3 or MyDrive/UM-C3, C5, C3B/C4/C4.5/C4.6/C4.7), L4, cache,
                    contract/boundary/C5 checks, campaign CUDA checks, short real-loss profiling, schedule and budget fit, storage.
MODE = "campaign"   (APPROVED_CAMPAIGN = True) C5G -> C5R -> C6 (each within its stage cap; resumable), development report,
                    C7 freeze, official validation (once), selection, secondary refit, selection manifest; STOPS at the test gate.
MODE = "final_test" (APPROVED_FINAL_TEST = True and FROZEN_MANIFEST_SHA256 = selection manifest hash) frozen test evaluation.
MODE = "report"     rebuild every table, figure and the review archive from saved results (no training).
"""

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..architectures import config as AC
from ..architectures import features as FT
from ..architectures import models as M
from ..baselines import config as BC
from ..baselines.runner import snapshot_code
from . import artifacts as AR
from . import config as C
from . import core as CO
from . import reps as RP
from .inputs import bank_features_st, scenario_mask, stale_view
from .ledger import jdump, jload, utc
from .runner import CampaignRunner


# ------------------------------------------------------------------ campaign CUDA / real-data checks (seconds)
def campaign_checks(r):
    prev = jload(r.out / "preflight" / "campaign_checks.json")
    if prev and prev.get("code_hash") == r.code_c and prev.get("data_hash") == r.data and prev.get("device") == r.dd.device.type and prev.get("all_passed"):
        r.lg("campaign checks: already passed for this code/data/device")
        return prev
    dev = r.dd.device
    f4 = "F4" if "F4" in r.folds else list(r.folds)[-1]
    E = r.folds[f4]["train"][1]; val = r.folds[f4]["validation"]
    v = r.dd.view(r.fold_state(E))
    banks = r.banks()
    o = torch.tensor([val[0], val[0] + 1, val[1] - 13, val[1] - 1], device=dev)
    rows = []

    def add(name, ok, detail=""):
        rows.append(dict(check=name, passed=bool(ok), detail=str(detail)[:300]))
    for task in ("departures", "status"):
        keep = torch.ones(len(o), AC.LOOKBACK, r.cd.N, dtype=torch.bool, device=dev)
        keep[:, -4:] = False
        a = FT.bank_features(v, r.dd, banks, o, task, E, keep[:, :, 0])
        b = bank_features_st(v, r.dd, banks, o, task, E, keep)
        d = max(float((a[k] - b[k]).abs().max()) for k in a)
        add(f"station-level feature bank equals C5 bank for uniform masks ({task})", d == 0.0, d)
        model = M.build(AC.arch_config("A3", C.C5_CAPACITY), task, r.cd.N).to(dev).eval()
        bb, y, m = FT.c5_inputs(v, r.dd, banks, o, (0, val[1]), task, E)
        with torch.no_grad():
            ref = model(bb).float()
            sc, aa, qq = CO.core_forward(model, bb)
        got = sc[..., None] if task != "status" else sc
        d = float((ref - got).abs().max())
        add(f"cached-core forward equals the RASP-Net forward ({task})", d <= 1e-5, d)
        add(f"end-of-period horizon targets masked ({task})", bool((~m[-1][-1]).all() if task != "status" else (~m[-1]).all()), "last origin")
    sv = stale_view(v, 8)
    add("stale status view delays status by 8 steps and keeps flows", bool(torch.equal(sv.t["status_class"][8 + 100], v.t["status_class"][100])
                                                                        and sv.t["flows"] is v.t["flows"]))
    keep, _ = scenario_mask("clustered_missing_3h", o, r.cd.N, AC.LOOKBACK, r.geo_comm, 0)
    add("clustered corruption removes ~20% of stations in whole communities", 0.15 <= float((~keep[0, -1]).float().mean()) <= 0.6 or r.cd.N < 50,
        float((~keep[0, -1]).float().mean()))
    th = RP.thresholds(v, E)
    for rid, rep in C.REPS.items():
        try:
            net = RP.RepNet([rep], "departures", r.cd.N, th).to(dev)
            with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                out = net(RP.batch(v, r.dd, banks, o[:2], "departures", E, rep["L"]))
            add(f"representation {rid} forward finite on real data", bool(torch.isfinite(out).all()), tuple(out.shape))
        except Exception as e:                                                     # noqa: BLE001
            add(f"representation {rid} forward finite on real data", False, repr(e))
    if dev.type == "cuda":                                                       # campaign-code CPU/GPU parity (fp32, no autocast)
        import copy
        worst = 0.0
        tf32 = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False   # exact fp32 for the comparison only
        for rid, rep in C.REPS.items():
            net = RP.RepNet([rep], "departures", r.cd.N, th).to(dev).eval()
            b = RP.batch(v, r.dd, banks, o[:2], "departures", E, rep["L"])
            with torch.no_grad():
                g = net(b).float().cpu()
                c = copy.deepcopy(net).cpu()({k: x.cpu() for k, x in b.items()}).float()
            worst = max(worst, float(((g - c).abs() / (c.abs() + 1e-3)).max()))
        gr = CO.graphs_for_fold(r._adj_geo, r.dist, None, None)
        for kind in ("geo", "random_dist", "network", "adaptive"):
            idx, w = gr[kind] if kind in gr else (None, None)
            br = CO.Branch(48, 1, kind, r.cd.N, idx, w).to(dev).eval()
            aa, qq = torch.randn(2, r.cd.N, 48, device=dev), torch.rand(2, r.cd.N, device=dev)
            with torch.no_grad():
                g = br(aa, qq).float().cpu(); c = copy.deepcopy(br).cpu()(aa.cpu(), qq.cpu()).float()
            worst = max(worst, float(((g - c).abs() / (c.abs() + 1e-3)).max()))
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = tf32
        add("CPU/GPU parity of representation encoders and spatial branches (rel <= 1e-3)", worst <= 1e-3, worst)
    res = dict(utc=utc(), code_hash=r.code_c, data_hash=r.data, device=dev.type, checks=rows, all_passed=all(x["passed"] for x in rows))
    jdump(res, r.out / "preflight" / "campaign_checks.json")
    if not res["all_passed"]:
        raise SystemExit("STOP: campaign checks failed: " + "; ".join(x["check"] for x in rows if not x["passed"]))
    r.lg(f"campaign checks: {len(rows)}/{len(rows)} passed")
    return res


# ------------------------------------------------------------------ declared schedule (review 3)
def schedule(r):
    """Per stage, registered groups in priority order with their complete pending cost (profiled x margin; C5R alternatives at
    worst case before promotion). Written ONCE to preflight/declared_schedule.json (+ .sha256): a group not declared there is
    never started later; mandatory groups must fit or the stage does not start (reduced schedule reported explicitly)."""
    rows, summ = [], []
    plans = {st: r.plan_stage(st, declare=True) for st in C.STAGES}
    for st, pl in plans.items():
        rows += pl["rows"]
        mb = C.STORAGE["unit_mb"][st]
        n = sum(x["units"] for x in pl["rows"] if x["included"])
        summ.append(dict(stage=st, cap_cu=r.CS["stage_cu"][st], cap_hours=round(C.stage_hours(st, r.CS), 3),
                         remaining_hours=round(pl["remaining_s"] / 3600, 3),
                         upper_hours_included=round(sum(x["upper_seconds"] for x in pl["rows"] if x["included"]) / 3600, 3),
                         upper_hours_all=round(sum(x["upper_seconds"] for x in pl["rows"]) / 3600, 3),
                         mandatory_ok=pl["mandatory_ok"], included=",".join(pl["included"]),
                         excluded=",".join(x["group"] for x in pl["rows"] if not x["included"]), est_storage_mb=round(n * mb, 1)))
    df, sm = pd.DataFrame(rows), pd.DataFrame(summ)
    df.to_csv(r.out / "preflight" / "schedule.csv", index=False)
    sm.to_csv(r.out / "preflight" / "schedule_summary.csv", index=False)
    p = r.out / "preflight" / "declared_schedule.json"
    if not p.exists():
        jdump(dict(utc=utc(), version=C.VERSION, code_hash=r.code_c, reserve_cu=r.CS["reserve_cu"], stage_cu=r.CS["stage_cu"],
                   units_before=r.CS.get("units_before"), stages={st: dict(included=pl["included"], mandatory_ok=pl["mandatory_ok"])
                                                                for st, pl in plans.items()}, rows=rows), p)
        (r.out / "preflight" / "declared_schedule.sha256").write_text(AR.sha256(p), encoding="utf-8")
    r.declared = jload(p)
    return df, sm


def preflight_report(r, inv, problems, summ, free_gb):
    from ..diagnostics.report import md_table
    lines = ["# UM-FINAL preflight (no campaign training)\n",
             f"Device {r.dd.device}; {r.cd.N} stations; development rows [0, {r.dd.T}); campaign code `{r.code_c}`; data `{r.data}`.\n",
             f"Drive free {free_gb:.1f} GB (minimum {C.STORAGE['min_free_gb']} GB kept free; estimated new artifacts "
             f"{summ.est_storage_mb.sum() / 1024:.2f} GB; nothing is deleted automatically). Balance before session: "
             f"{r.CS.get('units_before')} CU; protected reserve {r.CS['reserve_cu']} CU (never spent).\n",
             "## Artifacts\n", f"C3 root: `{r.roots.get('C3')}`; C5 root: `{r.roots.get('C5')}`.\n",
             ("**Problems:**\n" + "\n".join(f"- {p}" for p in problems[:40]) + "\n") if problems else "All required artifacts found and verified.\n",
             "## Declared schedule (profiled, x margin; C5R alternatives at worst case)\n", md_table(summ), "\n",
             "Groups are included in registered priority order only if their complete pending cost fits; excluded groups are listed "
             "above and recorded as not_declared (never started later). Mandatory groups: C5G matched four-fold graph set (core, self, "
             "geo, od, func, random_deg, random_dist, network), C5R screening + R0/R0L controls, C6 robustness + diagnosis, C7 "
             "validation + primary test. Units are gated again individually and inside training loops. No stage can use another "
             "stage's unspent budget.\n"]
    (r.out / "preflight" / "PREFLIGHT_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------ modes
def execute(mode, cache, root, device, gpu, ver, drive_out, settings, proj, package_zip=None, log=print, t0=None, contract_stations=64,
            runner_kw=None, sealed_kw=None):
    if mode not in ("preflight", "campaign", "final_test", "report"):
        raise ValueError(mode)
    if mode in ("campaign", "final_test") and (settings or {}).get("units_before") is None and (settings or {}).get("require_balance", True):
        raise SystemExit("STOP: set UNITS_BEFORE from `colab usage` (needed for the protected-reserve gate and the 28 CU reconciliation)")
    t0 = t0 or time.time()
    out = {}
    if mode == "report":
        from . import report as RE
        return None, dict(report=RE.build(Path(drive_out), settings, log=log))
    if mode == "final_test":
        from . import official as OF
        tr = OF.SealedRunner(drive_out, cache, root, device, "test", log=log, settings=settings, t0=t0, **(sealed_kw or {}))
        try:
            out["test"] = OF.run_test(tr, log=log)
        finally:
            tr.L.tick()
        from . import report as RE
        out["report"] = RE.build(Path(drive_out), settings, log=log)
        return tr, out
    r = CampaignRunner(drive_out, cache, root, device, log=log, settings=settings, t0=t0, **(runner_kw or {}))
    pkg_sha = AR.sha256(package_zip) if package_zip and Path(package_zip).exists() else None
    snapshot_code(drive_out, proj, package_zip)
    jdump(dict(utc=utc(), mode=mode, settings=r.CS, gpu=gpu, cache_verification=ver, package_sha256=pkg_sha, campaign_code_hash=r.code_c,
               data_hash=r.data, setup_seconds=round(time.time() - t0, 1)), Path(drive_out) / "config" / f"session_{r.session.replace(':', '')}_{mode}.json")
    first = next((st for st in r.CS["stages"] if r.L.d["stage_status"].get(st, {}).get("status") not in ("complete", "partial_budget_stop",
                                                                                                         "completed_with_failures")), "C7")
    r.L.begin(first if mode == "campaign" else "C5G")                            # setup/preflight charged to the first open stage
    try:
        r.preflight(pkg_sha)
        roots, inv, problems = AR.inventory(dict(r.CS), drive_out, log=log, check_sha=r.CS.get("check_artifact_sha", True))
        r.roots.update({k: roots[k] for k in ("C3", "C5")})
        r.contract_checks(n_stations=contract_stations)
        r.boundary_checks()
        r.c5_checks(n_stations=contract_stations)
        campaign_checks(r)
        r.profile()
        r.L.reconcile(r.CS.get("units_before"))
        df, summ = schedule(r)
        free_gb = shutil.disk_usage(r.out).free / 2 ** 30
        if r.CS.get("require_c5_keys", True) and r.roots.get("C5") is not None:
            r.verify_c5_keys()
        if mode == "preflight":
            preflight_report(r, inv, problems, summ, free_gb)
            out.update(problems=problems, schedule=summ.to_dict("records"))
            return r, out
        if not r.CS.get("approved_campaign"):
            raise SystemExit("STOP: MODE='campaign' requires APPROVED_CAMPAIGN = True (after ChatGPT's review and Amine's approval)")
        crit = [p for p in problems if p.startswith(("C3", "C5"))]
        if crit and r.CS.get("require_c5_checkpoints", True):
            raise SystemExit("STOP: required C3/C5 artifacts missing or invalid: " + "; ".join(crit[:10]))
        need_gb = C.STORAGE["min_free_gb"] + float(summ.est_storage_mb.sum()) / 1024
        if free_gb < need_gb:
            raise SystemExit(f"STOP: Drive free space {free_gb:.1f} GB is below the {need_gb:.1f} GB needed for the declared schedule "
                             "(nothing is deleted automatically; free space manually or reduce the stages)")
        if "C5G" in r.CS["stages"]:
            out["C5G"] = r.run_c5g()
        if "C5R" in r.CS["stages"]:
            out["C5R"] = r.run_c5r()
        if "C6" in r.CS["stages"]:
            out["C6"] = r.run_c6()
        if "C7" not in r.CS["stages"]:
            return r, out
        from . import official as OF
        man, fsha = OF.freeze_development(r)
        out["freeze_sha256"] = fsha
    finally:
        r.L.tick()
    del r
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    from . import official as OF
    vr = OF.SealedRunner(drive_out, cache, root, device, "validation", log=log, settings=settings, t0=time.time(), **(sealed_kw or {}))
    try:
        out["selection_sha256"] = OF.run_validation(vr, log=log)
    finally:
        vr.L.tick()
    from . import report as RE
    out["report"] = RE.build(Path(drive_out), settings, log=log)
    return vr, out


def main(mode, drive_in, drive_out, settings, proj="/content/finalproj", package_zip=None, log=print, t0=None):
    """Colab entry point: NVIDIA L4 only, verified cache from MyDrive/UM-C1-001 (no re-upload)."""
    from ..research import setup
    from ..research.common import require_l4
    device, gpu = require_l4()
    t0 = t0 or time.time()
    if mode == "report":
        return execute(mode, None, None, device, gpu, None, drive_out, settings, proj, package_zip, log, t0)
    cache, root, ver = setup.prepare(drive_in, proj=proj, log=log)
    return execute(mode, cache, root, device, gpu, ver, drive_out, settings, proj, package_zip, log, t0)
