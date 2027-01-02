# ==== UM-FINAL correction 1: warm graph re-profiling + prospective budget re-allocation (no campaign job, no official data) ====
# Run in the existing UM-FINAL notebook/runtime AFTER the preflight (uses the live `R`; package 2 already extracted).
# If the runtime was restarted: run only the settings and setup cells first; this cell rebuilds `R` with MODE="preflight"
# (profile reused, nothing trained) after backing up preflight/ and profile/.
UNITS_NOW =  34.72         # REQUIRED: current balance from `colab usage`, read right before running this cell
REPEATS, STEPS = 3, 24    # timed epochs per graph kind after one discarded warm-up epoch; 24 optimiser steps per epoch

import copy, hashlib, json, math, os, shutil, time
import numpy as np, pandas as pd, torch
from pathlib import Path
from src.campaign import config as C, core as CO, probes as PR, master
from src.campaign.ledger import Ledger, jdump, jload, utc, REPORT_RESERVE_H
from src.architectures import config as AC, models as M
from src.diagnostics.report import md_table

assert UNITS_NOW is not None, "set UNITS_NOW from `colab usage` first"
assert "L4" in torch.cuda.get_device_name(0), "STOP: not an NVIDIA L4"
OUTD = Path(DRIVE_OUT); TAG = "correction_1_" + utc().replace(":", "").replace("-", "")
CD = OUTD / "corrections" / TAG; CD.mkdir(parents=True, exist_ok=True)
SUMS = {}

def keep(src, name=None):                                   # copy-only backup; originals are never edited in place
    src = Path(src)
    if src.exists():
        dst = CD / "original" / (name or src.name)
        (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst)

# ---- 0. guards: nothing of the campaign may have started; no protected period touched ------------------------------
done_units = list((OUTD / "units").rglob("done.json")) if (OUTD / "units").exists() else []
done_jobs = list((OUTD / "jobs").rglob("done.json")) if (OUTD / "jobs").exists() else []
assert not done_units and not done_jobs and not (OUTD / "c7").exists(), \
    f"STOP: campaign work exists ({len(done_units)} units, {len(done_jobs)} jobs, c7={(OUTD / 'c7').exists()}); re-declaration not allowed"
for p in ("preflight", "profile", "budget_ledger.json", "config"):
    keep(OUTD / p)
try:                                                        # the code of this cell, for the record
    src = get_ipython().user_ns["_ih"][-1]
    (CD / "correction_cell.py").write_text(src, encoding="utf-8")
except Exception as e:                                      # noqa: BLE001
    print("cell source not captured:", e)
if "R" not in globals() or R is None or getattr(R, "dd", None) is None:
    print("rebuilding the runner with MODE='preflight' (profile reused; no training) ...")
    # The notebook's third (run) cell normally builds `settings`. It has
    # intentionally not been executed after a runtime restart.
    restart_settings = dict(approved_campaign=False, approved_final_test=False,
                            frozen_manifest_sha256=None, units_before=float(UNITS_NOW),
                            units_per_hour=UNITS_PER_HOUR, stage_cu=dict(STAGE_CU),
                            reserve_cu=RESERVE_CU, refit=REFIT, extra_seed=EXTRA_SEED,
                            c3_dir=C3_DIR, c5_dir=C5_DIR, evidence_dir=PROJ)
    R, _ = master.main("preflight", DRIVE_IN, DRIVE_OUT, restart_settings,
                       proj=PROJ, package_zip=PKG, t0=time.time())
assert R.dd.device.type == "cuda" and R.dd.T <= C.OFFICIAL["validation"][0], "STOP: runner is not the L4 development runner"

# ---- 1. ledger: measured reconciliation, then a fresh session for this correction --------------------------------------
L0 = Ledger(OUTD / "budget_ledger.json", R.CS, session="probe")
ledger_cu = sum(e["seconds"] for e in L0.d["entries"]) / 3600 * R.CS["units_per_hour"]
measured_cu = C.BALANCE_AT_APPROVAL - float(UNITS_NOW)
gap_cu = max(0.0, measured_cu - ledger_cu)
if gap_cu > 0:                                              # idle/setup runtime billed by Colab but not yet in the ledger
    L0.d["entries"].append(dict(session=f"reconciliation-{TAG}", stage="C5G", seconds=round(gap_cu / R.CS["units_per_hour"] * 3600, 2),
                                utc=utc(), note="measured balance minus ledger (preflight runtime incl. idle), charged like preflight setup"))
L0.d.setdefault("reconciliation", []).append(dict(session=TAG, utc=utc(), units_now=float(UNITS_NOW), measured_campaign_cu=round(measured_cu, 3),
                                                  ledger_campaign_cu=round(ledger_cu, 3), gap_charged_cu=round(gap_cu, 3)))
jdump(L0.d, L0.p)
R.CS["units_before"] = float(UNITS_NOW)
R.L = Ledger(OUTD / "budget_ledger.json", R.CS, session=TAG, t0=time.time())
R.L.begin("C5G")
COST = C.MARGIN * 0.5 * R.CS["units_per_hour"]             # this cell: <= 30 min x margin
assert measured_cu + COST <= sum(C.STAGE_CU.values()), "STOP: the correction would exceed the 28 CU campaign budget"
assert float(UNITS_NOW) - COST >= R.CS["reserve_cu"], "STOP: the correction would enter the protected reserve"
print(f"balance {UNITS_NOW} CU; measured campaign spend {measured_cu:.3f} CU (ledger {ledger_cu:.3f}, gap charged {gap_cu:.3f})")

def correction_guard():
    R.L.tick()
    if R.L.session_h() >= 0.5:
        raise SystemExit("STOP: correction exceeded its 30-minute profiling allowance; original schedule preserved")

# ---- 2. warm, repeated, synchronised graph-branch / probe / core-cache timing (F4, all 1200 stations) --------------------
dev = R.dd.device; f4 = "F4"; E = R.fold_end(f4); val = tuple(R.folds[f4]["validation"])
v = R.dd.view(R.fold_state(E))
sync = torch.cuda.synchronize
def timed(fn):
    correction_guard()
    sync(); torch.cuda.reset_peak_memory_stats(); t0 = time.time(); r = fn(); sync()
    return time.time() - t0, r, torch.cuda.max_memory_allocated() / 2 ** 20
rows, core = [], {}
origins = torch.cat([torch.arange(E - 16 * STEPS, E, device=dev), torch.arange(val[0], val[0] + 64, device=dev)])
for task in ("departures", "status"):
    tk = "status" if task == "status" else "flow"
    model = M.build(AC.arch_config("A3", C.C5_CAPACITY), task, R.cd.N).to(dev).eval()
    cache = CO.build_cache(R, f4, task, model, origins=origins)                     # warm-up (discarded)
    rep = []
    for _ in range(2):
        del cache; torch.cuda.empty_cache()
        sec, cache, mem = timed(lambda: CO.build_cache(R, f4, task, model, origins=origins))
        rep.append(sec / len(origins))
    core[tk] = max(rep); cache.E = E
    rows.append(dict(task=task, unit="core_cache", s_per_unit=core[tk], repeats=json.dumps([round(x, 6) for x in rep]), peak_mib=round(mem)))
    func = CO.residual_corr(cache, R, task) if task != "status" else None
    g = CO.graphs_for_fold(R._adj_geo, R.dist, R.fold_od(f4), func)
    kinds = C.GRAPHS if task != "status" else C.GRAPHS_STATUS
    wl, kout = cache.a.shape[-1], (3 if task == "status" else 1)
    for k in kinds:
        correction_guard()
        if k not in ("self", "network") and k not in g:
            raise SystemExit(f"STOP: required profiling graph {task}/{k} unavailable; original schedule preserved")
        idx, w = g[k] if k not in ("self", "network") else (None, None)
        mk = lambda k=k, idx=idx, w=w: CO.Branch(wl, kout, k, R.cd.N, idx, w, C.BRANCH["adaptive_rank"])
        CO.train_branch(mk, cache, v, task, epochs=1, log=lambda *a: None)          # warm-up epoch (discarded)
        per, mems, losses = [], [], []
        for _ in range(REPEATS):
            sec, (m_, h), mem = timed(lambda: CO.train_branch(mk, cache, v, task, epochs=1, log=lambda *a: None))
            per.append(sec / max(1, h[-1]["steps"])); mems.append(mem); losses.append(h[-1]["train_loss"])
        on_gpu = all(b.device.type == "cuda" for b in m_.buffers())
        rows.append(dict(task=task, unit=f"branch/{k}", s_per_unit=max(per), median=float(np.median(per)),
                         repeats=json.dumps([round(x, 6) for x in per]), steps=h[-1]["steps"], peak_mib=round(max(mems)),
                         finite_loss=bool(np.isfinite(losses).all()), graph_on_gpu=on_gpu, status="ok"))
        assert np.isfinite(losses).all() and on_gpu, f"STOP: {task}/{k} non-finite loss or graph not on the GPU"
        del m_; torch.cuda.empty_cache()
    if task != "status":
        bank = PR.ResidualBank(cache, v, task); gs = PR.graph_spec("geo", g, dev)
        fn = lambda: CO.train_branch(lambda: PR.Probe(1), cache, v, task, epochs=1, extra=PR.extra_fn(bank, gs), log=lambda *a: None)
        fn(); per = []
        for _ in range(REPEATS):
            sec, (_, h), mem = timed(fn); per.append(sec / max(1, h[-1]["steps"]))
        rows.append(dict(task=task, unit="probe/geo", s_per_unit=max(per), median=float(np.median(per)),
                         repeats=json.dumps([round(x, 6) for x in per]), peak_mib=round(mem), status="ok"))
        del bank
    del cache, model; R.free(); R.L.tick()
T = pd.DataFrame(rows); T.to_csv(CD / "graph_reprofile.csv", index=False)

# ---- 3. new profile (old one preserved): per-kind conservative rate = max over tasks and repeats -------------------------
pp = OUTD / "profile" / "campaign_profile.json"
old = json.loads(pp.read_text(encoding="utf-8"))
v1 = OUTD / "profile" / "campaign_profile.v1_cold_preflight.json"
if not v1.exists():
    shutil.copy2(pp, v1)
P = copy.deepcopy(old)
ok = T[T.get("status", "ok").fillna("ok") == "ok"]
P["branch_s_per_step"] = {k: float(ok[ok.unit == f"branch/{k}"].s_per_unit.max()) for k in C.GRAPHS if (ok.unit == f"branch/{k}").any()}
P["probe_s_per_step"] = float(ok[ok.unit == "probe/geo"].s_per_unit.max())
P["core_s_per_origin"] = {tk: max(core[tk], 0.0) for tk in core}
P["reprofile"] = dict(tag=TAG, utc=utc(), method=f"1 discarded warm-up + {REPEATS} timed epochs of {STEPS} steps, CUDA-synchronised; "
                      "rate = max over repeats and over flow/status tasks", previous=dict(branch_s_per_step=old["branch_s_per_step"],
                      probe_s_per_step=old.get("probe_s_per_step"), core_s_per_origin=old["core_s_per_origin"]), table="corrections/" + TAG + "/graph_reprofile.csv")
jdump(P, pp); R.prof = P
print("branch s/step old:", {k: round(x, 5) for k, x in old["branch_s_per_step"].items()})
print("branch s/step new:", {k: round(x, 5) for k, x in P["branch_s_per_step"].items()})
print("core s/origin old/new:", old["core_s_per_origin"], P["core_s_per_origin"])

# ---- 4. prospective allocation (28 CU total, 7.39 CU reserve): mandatory C5G + C5R screen/controls/1 promoted alternative --
upr = lambda x: math.ceil(x * 4 - 1e-9) / 4
rate = R.CS["units_per_hour"]
old_caps = dict(R.CS["stage_cu"])
R.CS["stage_cu"] = {s: 1000.0 for s in C.STAGES}           # cost table independent of caps (groups' complete pending cost)
U = {s: {r["group"]: r["upper_seconds"] for r in R.plan_stage(s, declare=True)["rows"]} for s in C.STAGES}
R.CS["stage_cu"] = old_caps
SETUP_H = {"C5G": 0.15, "C5R": 0.10, "C6": 0.10, "C7": 0.10}  # session setup / resume allowance charged to the open stage
REQ = {"C5G": ["g2_matched"], "C5R": ["screen", "controls", "alt1"], "C6": ["robustness", "diagnosis"], "C7": ["validation_test_primary"]}
need = {s: upr((R.L.spent_h(s) + REPORT_RESERVE_H + SETUP_H[s] + 0.10 * (s == "C5G") + sum(U[s][g] for g in REQ[s]) / 3600) * rate) for s in C.STAGES}
TOTAL = sum(C.STAGE_CU.values())
feasible = sum(need.values()) <= TOTAL + 1e-9
proposal = {"C5G": 4.0, "C5R": 9.0, "C6": 9.0, "C7": 6.0}
if feasible and all(proposal[s] >= need[s] for s in C.STAGES):
    alloc, how = dict(proposal), "reviewer proposal (all required groups fit)"
elif feasible:
    alloc, how = dict(need), "minimum requirements + optional groups in priority order"
    left = TOTAL - sum(alloc.values())
    for s, g in (("C6", "A3S"), ("C6", "A3T"), ("C7", "test_descriptive"), ("C5G", "g1_probes"), ("C5G", "g3_interventions"),
                 ("C5R", "incremental"), ("C6", "A3plus"), ("C5R", "alt2"), ("C5G", "g4_corruption"), ("C5G", "g2_adaptive")):
        c = upr(U[s].get(g, 0) / 3600 * rate)
        if 0 < c <= left:
            alloc[s] += c; left -= c
    alloc["C6"] += left
else:
    alloc, how = None, "INFEASIBLE"
dec = dict(tag=TAG, utc=utc(), units_now=float(UNITS_NOW), total_cu=TOTAL, reserve_cu=R.CS["reserve_cu"], old_caps=old_caps,
           required_cu=need, required_groups=REQ, setup_allowance_h=SETUP_H, group_upper_seconds=U, feasible=feasible, allocation=alloc, how=how)
if alloc:
    alloc = {s: round(alloc[s], 2) for s in C.STAGES}
    assert abs(sum(alloc.values()) - TOTAL) < 1e-6 and float(UNITS_NOW) - (TOTAL - measured_cu) >= R.CS["reserve_cu"] - 1e-6
    R.CS["stage_cu"] = dict(alloc)
    plans = {s: R.plan_stage(s, declare=True) for s in C.STAGES}
    dec["check"] = {s: dict(mandatory_ok=plans[s]["mandatory_ok"], included=plans[s]["included"]) for s in C.STAGES}
    good = all(plans[s]["mandatory_ok"] for s in C.STAGES) and "alt1" in plans["C5R"]["included"]
    dec["accepted"] = good
    if good:                                                # re-declare (old declaration preserved as .v1)
        dp = OUTD / "preflight" / "declared_schedule.json"
        for f in ("declared_schedule.json", "declared_schedule.sha256", "schedule.csv", "schedule_summary.csv"):
            q = OUTD / "preflight" / f
            if q.exists():
                os.replace(q, q.with_name(q.stem + ".v1" + q.suffix))
        R.declared = None
        _, summ = master.schedule(R)
        dec["declared_sha256"] = (OUTD / "preflight" / "declared_schedule.sha256").read_text().strip()
        dec["storage"] = dict(free_gb=round(shutil.disk_usage(OUTD).free / 2 ** 30, 2), est_new_gb=round(float(summ.est_storage_mb.sum()) / 1024, 2),
                              min_free_gb=C.STORAGE["min_free_gb"])
        jdump(dict(utc=utc(), tag=TAG, stage_cu=alloc, reason="correction 1: warm graph profile; C5G + C5R one promoted alternative on 4 folds",
                   previous=old_caps), OUTD / "config" / "stage_cu_amendment.json")
    else:
        R.CS["stage_cu"] = old_caps
jdump(dec, CD / "allocation_decision.json")
R.L.tick()

# ---- 5. compact report ---------------------------------------------------------------------------------------------------
L = [f"# UM-FINAL correction 1 ({TAG}) — no campaign job, no official data\n",
     f"Balance {UNITS_NOW} CU; measured campaign spend {measured_cu:.3f} CU (ledger {ledger_cu:.3f}; gap {gap_cu:.3f} charged to C5G). "
     f"Correction runtime {R.L.session_h() * 3600:.0f} s.\n", "## Warm graph re-profile (s per step / per origin; max of repeats)\n",
     md_table(T.drop(columns=[c for c in ("repeats",) if c in T])), "\n",
     f"## Allocation ({how})\nRequired (CU): {need}\nOld caps: {old_caps}\nNew caps: {alloc}\n"]
if alloc and dec.get("accepted"):
    L += [f"Declared schedule re-written (old kept as *.v1): {dec['check']}\nStorage: {dec['storage']}\n",
          "**Before MODE='campaign', edit the settings cell:** `STAGE_CU = " + json.dumps(alloc) + "` and set UNITS_BEFORE.\n"]
else:
    L += ["**No re-declaration.** The required groups do not fit 28 CU (or the check failed). Options for Amine: narrow the registered "
          "C5G scope prospectively (e.g. drop func/adaptive from the matched set) or accept C5R without a promoted alternative.\n"]
(OUTD / "preflight" / "PREFLIGHT_CORRECTION_1.md").write_text("\n".join(L), encoding="utf-8")
for f in sorted(CD.rglob("*")):
    if f.is_file():
        SUMS[str(f.relative_to(CD))] = hashlib.sha256(f.read_bytes()).hexdigest()
jdump(SUMS, CD / "SHA256SUMS.json")
print("\n".join(L)[:6000])
print("STOP here: send preflight/PREFLIGHT_CORRECTION_1.md and corrections/" + TAG + "/ for review before MODE='campaign'.")