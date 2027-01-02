"""UM-POST driver (one Colab cell calls execute(S)). MODE 'preflight' runs every check and stops; MODE 'run' requires APPROVED.

Order: environment (L4 only, read-only Drive) -> frozen code / reference / data / key parity -> budget plan (POST-06 dropped
first) -> preflight checks on the real data -> experiments POST-01..06 in order, each behind an upper-estimate gate (the first
experiment that does not fit stops the sequence; nothing later runs) -> comparisons, report, archives and resume snapshots after
each experiment -> final Drive integrity check. All outputs live under S['OUT'] (Colab /content/UM-POST); Drive is only read."""

import gc
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from ..architectures import config as AC
from ..baselines import config as BC
from ..campaign import artifacts as AR
from ..stgnn import config as SC
from ..stgnn import models as SM
from . import budget as B
from . import compare as PC
from . import config as C
from . import guard as G
from . import package as PK
from . import q_ablation as QA
from . import report as RP
from .runners import C3BPost, C3Post, C5Post, diag_support

DEFAULTS = dict(MODE="preflight", APPROVED=False, EXPERIMENTS=list(C.ORDER), CU_BALANCE_NOW=None, RATE=C.RATE_CU_PER_H,
                OUT="/content/UM-POST", CACHE="/content/cache", DRIVE="/content/drive", C5_DIR=None, C3_DIR=None, C3B_DIR=None,
                SAVE_Q_PREDICTIONS=True, DOWNLOAD_PREDICTIONS=False, MIRROR_MINUTES=C.BUDGET["mirror_minutes"], REQUIRE_L4=True,
                REQUIRE_READONLY_DRIVE=True, DEVICE="cuda", N_CHECK_STATIONS=64, TEST=False, PACKAGE_SHA256=None, T0=None,
                DRIVE_MOUNTED_READONLY_BY_NOTEBOOK=False)


class Stop(SystemExit):
    pass


def jdump(o, p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(o, indent=1, default=str), encoding="utf-8")
    tmp.replace(p)


def code_hashes():
    got = dict(C3=BC.code_hash(), C5=AC.code_hash(), C3B=SC.code_hash())
    return dict(got=got, expected=C.FROZEN_CODE, ok=got == C.FROZEN_CODE)


def verify_reference():
    man = json.loads((C.REF / "REFERENCE_SHA256.json").read_text(encoding="utf-8"))
    bad = [f for f, h in man["files"].items() if not (C.REF / f).exists() or C.sha256(C.REF / f) != h]
    return dict(files=len(man["files"]), mismatched=bad, ok=not bad)


def parity_keys(data, split):
    """Keys the POST runners would give the historical seed-0 jobs (same formulas as their key() methods)."""
    a3 = AC.arch_config("A3", "reduced"); a3["train"].update(max_epochs=4, patience=2)
    b9 = BC.model_config("B09"); b9["train"].update(**C.C3_PROTOCOL)
    b13 = SC.model_config("B13", C.STGCN_PROTOCOL)
    got = {"A3/departures/F1/s0": BC.job_key(a3, "departures", "F1", 0, AC.code_hash(), data, split),
           "B09/departures/F1/s0": BC.job_key(b9, "departures", "F1", 0, BC.code_hash(), data, split),
           "B13/departures/F1/s0": BC.job_key(b13, "departures", "F1", 0, SC.code_hash(), data, split)}
    return dict(got=got, expected=C.PARITY_KEYS, ok=got == C.PARITY_KEYS)


def stgcn_support_check(n, task="departures"):
    """B13S vs B13: identical parameter tensors (count, shapes, NodeLayerNorm) and the diagonal Chebyshev recursion."""
    cfg = SC.model_config("B13", C.STGCN_PROTOCOL)
    ref_sup = dict(cheb=np.zeros((n, n), np.float32))                      # shapes only (any support)
    m0, m1 = SM.build(cfg, task, ref_sup, n), SM.build(dict(cfg, id="B13S"), task, dict(cheb=diag_support(n)), n)
    shapes0 = [(k, tuple(v.shape)) for k, v in m0.state_dict().items()]
    shapes1 = [(k, tuple(v.shape)) for k, v in m1.state_dict().items()]
    n0, n1 = SM.count(m0), SM.count(m1)
    ln = sum(type(x).__name__ == "NodeLayerNorm" for x in m1.modules())
    conv = m1.blocks[0]["sp"]
    x = torch.randn(2, conv.theta.in_channels // conv.ks, n, 5)
    L = m1.L
    t1 = torch.matmul(L, x)
    t2 = 2 * torch.matmul(L, t1) - x
    rec_ok = bool(torch.allclose(t1, -x) and torch.allclose(t2, x))
    out = dict(n_params_B13=n0, n_params_B13S=n1, same_tensors=shapes0 == shapes1, node_layer_norms=ln, ks=cfg["ks"],
               chebyshev_terms_x_minus_x_x=rec_ok, expected_params_n1200=C.STGCN_PARAMS)
    out["ok"] = (n0 == n1 and shapes0 == shapes1 and ln == 3 and cfg["ks"] == 3 and rec_ok and (n != 1200 or n1 == C.STGCN_PARAMS))
    return out


class Ctx:
    """Lazy runners sharing one ContractData / Populations; one runner on the GPU at a time."""

    def __init__(s, S, run, ledger, mirror, roots, log):
        s.S, s.run, s.L, s.mirror, s.roots, s.log = S, run, ledger, mirror, roots, log
        s._cd = s._pops = s._r = None
        s._kind = None

    def data(s):
        if s._cd is None:
            from ..contract.loader import ContractData
            from ..contract.populations import Populations
            from ..baselines.data import truncate
            cd = ContractData(s.S["CACHE"])
            s._cal = np.asarray(cd.calendar, np.float32)
            s._cd = cd
            s._pops = Populations(s.S["CACHE"], truncate(cd) if cd.T > BC.DEV_END else cd)
        return s._cd, s._pops

    def drop(s):
        s._r, s._kind = None, None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _seed_autotune(s, dst, src, extra=None):
        dst = Path(dst)
        if dst.exists() or s.S["DEVICE"] != "cuda":
            return
        at = json.loads(Path(src).read_text(encoding="utf-8")) if src and Path(src).exists() else {}
        for new, old in (extra or {}).items():
            if old in at:
                at[new] = dict(at[old], note=f"micro-batch copied from {old} (accumulation is exact; memory identical)")
        if at:
            jdump(at, dst)

    def get(s, kind):
        if s._kind == kind:
            return s._r
        s.drop()
        cd, pops = s.data()
        kw = dict(device=s.S["DEVICE"], log=s.log, cd=cd, pops=pops)
        c3 = s.roots.get("C3")
        if kind == "c5":
            s._seed_autotune(s.run / "c5/config/autotune_c5.json", s.roots.get("C5") and s.roots["C5"] / "config/autotune_c5.json",
                             {"A3-direct/departures/reduced/cuda": "A3/departures/reduced/cuda"})
            r = C5Post(s.run / "c5", s.S["CACHE"], post=s.L, tick=s.mirror,
                       settings=dict(c3_dir=str(c3) if c3 else None, require_c3_targets=not s.S["TEST"]), **kw)
        elif kind == "c3":
            s._seed_autotune(s.run / "c3/config/autotune.json", c3 and c3 / "config/autotune.json")
            r = C3Post(s.run / "c3", s.S["CACHE"], post=s.L, tick=s.mirror, settings=dict(tasks=("departures",)), **kw)
        elif kind == "c3b":
            from ..baselines.runner import Runner
            s._seed_autotune(s.run / "c3b/config/autotune.json", C.REF / "c3b_autotune.json",
                             {"B13S/departures/dense/cuda": "B13/departures/dense/cuda"})
            base = Runner(s.run / "c3b_base", s.S["CACHE"], settings=dict(models=[], tasks=("departures",), folds=C.FOLDS4, seeds=(0,)), **kw)
            r = C3BPost(s.run / "c3b", s.S["CACHE"], post=s.L, tick=s.mirror, base=base, settings=dict(c3_dir=str(c3) if c3 else None,
                        tasks=("departures",), folds=C.FOLDS4))
        else:
            raise KeyError(kind)
        if hasattr(r, "arm"):
            r.arm()
        s._r, s._kind = r, kind
        return r


# ------------------------------------------------------------------ preflight on the real data (cheap)
def preflight(ctx):
    S, out = ctx.S, {}
    r5 = ctx.get("c5")
    fd = {f: dict(train=list(r5.folds[f]["train"]), validation=list(r5.folds[f]["validation"])) for f in C.FOLDS4}
    out["folds"] = fd
    out["fold_boundaries_ok"] = (r5.dd.T == BC.DEV_END == fd["F4"]["validation"][1] and fd["F4"]["train"][1] == 26208
                                 and all(v["validation"][1] <= BC.DEV_END for v in fd.values()))
    out["boundary_checks"] = bool(r5.boundary_checks()["all_passed"])
    out["c3_key_identity"] = r5.verify_c3_keys()["summary"]
    out["c5_checks"] = bool(r5.c5_checks(n_stations=S["N_CHECK_STATIONS"])["all_passed"])
    ref_cfg = json.loads((C.REF / "c5_A3_s0/departures/F1/config.json").read_text(encoding="utf-8"))
    out["data_identity"] = dict(run=r5.data, reference=ref_cfg["data_hash"], ok=r5.data == ref_cfg["data_hash"],
                                split_ok=r5.split == ref_cfg["split_hash"])
    out["key_parity"] = parity_keys(r5.data, r5.split)
    ck = {}
    c5 = ctx.roots.get("C5")
    for t in C.Q_TASKS:
        for f in C.FOLDS4:
            jd = c5 / "jobs/A3" / t / f"{f}_s0" if c5 else None
            try:
                QA.check_a3_checkpoint(jd, t, f)
                QA.load_a3(jd, t, r5.cd.N, r5.dd.device)
                ck[f"{t}/{f}"] = "ok"
            except Exception as e:                                       # noqa: BLE001
                ck[f"{t}/{f}"] = f"FAILED: {e}"[:300]
    out["a3_checkpoints"] = ck
    if c5 and ck.get("departures/F4") == "ok":                           # q intervention on real inputs (8 origins)
        jd = c5 / "jobs/A3/departures/F4_s0"
        E = r5.folds["F4"]["train"][1]; a = r5.folds["F4"]["validation"][0]
        v = r5.dd.view(r5.fold_state(E))
        model = QA.load_a3(jd, "departures", r5.cd.N, r5.dd.device)
        qc = {}
        for sc in ("clean", "contiguous_gap_6h"):
            pn, pf, _, _, q = QA.predict_pair(model, v, r5.dd, r5.banks(), "departures", (a, a + 8), E, sc, 8)
            eq = q >= 1
            qc[sc] = dict(q=q.round(4).tolist(), max_diff_q_eq_1=float(np.abs(pn[eq] - pf[eq]).max()) if eq.any() else None,
                          max_diff_q_lt_1=float(np.abs(pn[~eq] - pf[~eq]).max()) if (~eq).any() else None)
        qc["ok"] = (qc["clean"]["max_diff_q_eq_1"] is None or qc["clean"]["max_diff_q_eq_1"] <= QA.EQ_TOL) and \
            (qc["contiguous_gap_6h"]["max_diff_q_lt_1"] or 0) > 0
        out["q_intervention"] = qc
    out["stgcn_diagonal_support"] = stgcn_support_check(r5.cd.N)
    req = ["fold_boundaries_ok", "boundary_checks", "c5_checks"]
    fails = [k for k in req if not out[k]]
    if not out["stgcn_diagonal_support"]["ok"]:
        fails.append("stgcn_diagonal_support")
    if not S["TEST"]:
        fails += [k for k in ("data_identity", "key_parity") if not out[k]["ok"]]
        fails += [f"a3_checkpoint {k}" for k, v in ck.items() if v != "ok"]
        if not out.get("q_intervention", {}).get("ok"):
            fails.append("q_intervention")
    out["failures"] = fails
    out["ok"] = not fails
    return out


# ------------------------------------------------------------------ experiments
def run_experiment(ctx, e, status):
    S, run = ctx.S, ctx.run
    x = C.EXPERIMENTS[e]
    res = []
    if x["kind"] == "q_ablation":
        r5 = ctx.get("c5")
        for t in x["tasks"]:
            for f in x["folds"]:
                ref = json.loads((C.REF / f"c6_robust/A3_{t}_{f}.json").read_text(encoding="utf-8"))
                QA.run_unit(r5, t, f, ctx.roots["C5"] / "jobs/A3" / t / f"{f}_s0", run / "q" / t / f,
                            pred_dir=run / "q_predictions" if S["SAVE_Q_PREDICTIONS"] else None, c6_ref=ref, log=ctx.log)
                res.append(f"{t}/{f}")
                ctx.mirror()
    elif x["kind"] in ("c5", "c3"):
        r = ctx.get(x["kind"])
        for f in x["folds"]:
            r.arm()
            res.append(f"{f}:{r.run_job(x['model'], x['task'], f, x['seed'], gate=False)}")
            ctx.mirror(force=True)
    elif x["kind"] == "stgcn":
        r = ctx.get("c3b")
        for f in x["folds"]:
            res.append(f"{f}:{r.run_job(x['model'], x['task'], f, x['seed'])}")
            ctx.mirror(force=True)
        if e == "POST-06":
            try:
                res.append(f"B09NR F4:{r.control_job('departures', 'F4')}")
            except Exception as ex:                                       # noqa: BLE001
                res.append(f"B09NR F4 unavailable: {ex!r}"[:200])
    failed = [z for z in res if z.endswith(":failed")]
    return dict(state="partial (job failed)" if failed else "done", note="; ".join(res))


def comparisons(run):
    """All comparisons whose two sides exist (recomputed from stored statistics after every experiment)."""
    R, rows = C.REF, []
    ref = lambda d: (lambda f: PC.job_days(R / d / "departures" / f))           # noqa: E731
    A3 = PC.by_fold(ref("c5_A3_s0"), C.FOLDS4)
    B9 = PC.by_fold(ref("c3_B09_s0"), C.FOLDS4)
    for t in C.Q_TASKS:                                                         # POST-01
        for sc in C.Q_SCENARIOS:
            arm = {a: PC.by_fold(lambda f, a=a: PC.load_days(run / "q" / t / f / f"eval_extras_{sc}_{a}.npz")
                                 if (run / "q" / t / f / f"eval_extras_{sc}_{a}.npz").exists() else None, C.FOLDS4)
                   for a in ("normal", "forced_q1")}
            if arm["normal"]:
                rows += PC.compare("POST-01", f"{t} | {sc}: forced q=1 vs normal q", "A3 forced q=1", "A3 normal q", arm["forced_q1"],
                                   arm["normal"], t, m_pooled=6, m_h=24, note=C.PROTOCOL_NOTES["POST-01"])
    job = lambda sub, mid, seed: (lambda f: PC.job_days(run / sub / "jobs" / mid / "departures" / f"{f}_s{seed}"))  # noqa: E731
    D = PC.by_fold(job("c5", "A3-direct", 0), C.FOLDS4)
    if D:
        rows += PC.compare("POST-02", "A3-direct vs A3", "A3-direct", "A3 s0", D, A3, note=C.PROTOCOL_NOTES["POST-02"])
        rows += PC.compare("POST-02", "A3-direct vs B09", "A3-direct", "B09 s0", D, B9, horizons=("pooled",), note=C.PROTOCOL_NOTES["POST-02"])
    S1 = PC.by_fold(job("c5", "A3", 1), C.FOLDS4)
    if S1:
        rows += PC.compare("POST-03", "A3 seed 1 vs A3 seed 0", "A3 s1", "A3 s0", S1, A3, note=C.PROTOCOL_NOTES["POST-03"])
        rows += PC.compare("POST-03", "A3 seed 1 vs B09 seed 0", "A3 s1", "B09 s0", S1, B9, note=C.PROTOCOL_NOTES["POST-03"])
        rows += PC.compare("POST-03", "A3 seed 0 vs B09 seed 0 (reference)", "A3 s0", "B09 s0", A3, B9, horizons=("pooled",))
    G1 = PC.by_fold(job("c3", "B09", 1), ("F1", "F4"))
    if G1:
        sub = lambda d: {f: d[f] for f in G1 if f in d}                         # noqa: E731
        rows += PC.compare("POST-04", "B09 seed 1 vs B09 seed 0", "B09 s1", "B09 s0", G1, sub(B9), note=C.PROTOCOL_NOTES["POST-04"])
        rows += PC.compare("POST-04", "A3 seed 0 vs B09 seed 1", "A3 s0", "B09 s1", sub(A3), G1, note=C.PROTOCOL_NOTES["POST-04"])
        rows += PC.compare("POST-04", "A3 seed 0 vs B09 seed 0 (same folds, reference)", "A3 s0", "B09 s0", sub(A3), sub(B9),
                           horizons=("pooled",))
    S13 = PC.by_fold(job("c3b", "B13S", 0), ("F1",))
    if S13:
        G13 = PC.by_fold(ref("c3b_B13_s0"), ("F1",)); NR = PC.by_fold(ref("c3b_B09NR_s0"), ("F1",))
        n = C.PROTOCOL_NOTES["POST-05"]
        rows += PC.compare("POST-05", "geographic STGCN vs diagonal STGCN", "B13 geo", "B13S diagonal", G13, S13, note=n)
        rows += PC.compare("POST-05", "diagonal STGCN vs B09NR (matched no-refit GRU)", "B13S diagonal", "B09NR", S13, NR, note=n)
        rows += PC.compare("POST-05", "geographic STGCN vs B09NR (historical)", "B13 geo", "B09NR", G13, NR, horizons=("pooled",), note=n)
        rows += PC.compare("POST-05", "diagonal STGCN vs A3 (unmatched: A3 4 epochs + refit)", "B13S diagonal", "A3 s0", S13,
                           {"F1": A3["F1"]}, horizons=("pooled",), note=n)
    B13F4 = PC.by_fold(job("c3b", "B13", 0), ("F4",))
    if B13F4:
        n = C.PROTOCOL_NOTES["POST-06"]
        rows += PC.compare("POST-06", "geographic STGCN vs A3 (unmatched: refit)", "B13 geo", "A3 s0", B13F4, {"F4": A3["F4"]}, note=n)
        rows += PC.compare("POST-06", "geographic STGCN vs B09 (unmatched: refit, 8 epochs)", "B13 geo", "B09 s0", B13F4,
                           {"F4": B9["F4"]}, horizons=("pooled",), note=n)
        NR4 = PC.by_fold(job("c3b", "B09NR", 0), ("F4",))
        if NR4:
            rows += PC.compare("POST-06", "geographic STGCN vs B09NR (matched no-refit GRU)", "B13 geo", "B09NR", B13F4, NR4, note=n)
    return rows


def q_rows(run):
    out = []
    for p in sorted((run / "q").glob("*/*/done.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for k, m in d["results"].items():
            sc, arm = k.split("/")
            out.append(dict(label=C.LABEL, task=d["task"], fold=d["fold"], scenario=sc, arm=arm, simulated=sc != "clean", **m))
    return out


# ------------------------------------------------------------------ entry point
def execute(S=None, downloader=None, log=print):
    S = {**DEFAULTS, **(S or {})}
    out = Path(S["OUT"])
    G.assert_out(out, out, Path(S["DRIVE"]))
    run, dl = out / "run", out / "downloads"
    for d in (run, dl):
        G.assert_out(d, out, Path(S["DRIVE"])).mkdir(parents=True, exist_ok=True)
    checks = dict(label=C.LABEL, version=C.VERSION, mode=S["MODE"], package_sha256=S["PACKAGE_SHA256"], torch=torch.__version__)
    if S["REQUIRE_L4"]:
        name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        checks["gpu"] = name
        if not name or "L4" not in name:
            raise Stop(f"STOP: UM-POST runs only on a physical NVIDIA L4 (found {name}); do not switch accelerators")
    if S["REQUIRE_READONLY_DRIVE"]:
        ro = G.drive_is_readonly(S["DRIVE"])
        checks["drive_mount"] = dict(proc_mounts_ro=ro, mounted_readonly_by_notebook=bool(S["DRIVE_MOUNTED_READONLY_BY_NOTEBOOK"]),
                                     options=G.mount_options(S["DRIVE"]))
        if not (ro or S["DRIVE_MOUNTED_READONLY_BY_NOTEBOOK"]):
            raise Stop("STOP: Google Drive is not mounted read-only; restart the runtime and let the setup cell mount it with "
                       "drive.mount('/content/drive', readonly=True)")
    if S["MODE"] == "run" and not S["APPROVED"]:
        raise Stop("STOP: MODE='run' needs APPROVED=True, set only after ChatGPT's review and Amine's explicit approval")
    if S["MODE"] == "run" and S["CU_BALANCE_NOW"] is None:
        raise Stop("STOP: set CU_BALANCE_NOW to the current Colab compute-unit balance")
    checks["code_hashes"] = code_hashes()
    checks["reference"] = verify_reference()
    if not checks["code_hashes"]["ok"] or not checks["reference"]["ok"]:
        raise Stop(f"STOP: frozen code or reference statistics differ: {checks['code_hashes']} {checks['reference']}")
    roots = {"C5": Path(S["C5_DIR"]) if S["C5_DIR"] else AR.locate("C5"), "C3": Path(S["C3_DIR"]) if S["C3_DIR"] else AR.locate("C3"),
             "C3B": Path(S["C3B_DIR"]) if S["C3B_DIR"] else AR.locate("C3B")}
    roots = {k: (Path(v) if v else None) for k, v in roots.items()}
    checks["roots"] = {k: str(v) for k, v in roots.items()}
    for k in ("C5", "C3"):
        if roots[k] is None:
            raise Stop(f"STOP: {k} artifacts not found on Drive (read-only); set {k}_DIR")
    watched = [p for p in (roots["C5"] / "jobs/A3", roots["C5"] / "config", roots["C3"] / "jobs/B09", roots["C3"] / "targets",
                           roots["C3"] / "config", roots["C3B"] and roots["C3B"] / "jobs") if p]
    state0 = G.tree_state(watched)
    ledger = B.PostLedger(run / "post_ledger.json", rate=S["RATE"], balance_now=S["CU_BALANCE_NOW"], t_start=S["T0"])
    exp_h, up_h = C.estimates()
    setup_left = max(0.0, C.SETUP_H["session"] - (time.time() - (S["T0"] or time.time())) / 3600)
    plan = ledger.plan(S["EXPERIMENTS"], up_h, setup_h=setup_left)
    plan.update(setup_h_remaining=round(setup_left, 3), expected_h={k: round(v, 3) for k, v in exp_h.items()}, upper_h={k: round(v, 3) for k, v in up_h.items()},
                expected_cu={k: round(v * S["RATE"], 2) for k, v in exp_h.items()}, upper_cu={k: round(v * S["RATE"], 2) for k, v in up_h.items()})
    jdump(plan, run / "plan.json")
    log(f"UM-POST plan: {plan['included']} (dropped to fit: {plan['dropped_to_fit'] or 'none'}); projected upper "
        f"{plan['projected_upper_cu']} CU vs cap {plan['effective_cap_cu']} CU")
    mirror = PK.Mirror(run, dl, out, downloader, S["MIRROR_MINUTES"], ledger, log)
    ctx = Ctx(S, run, ledger, mirror, roots, log)
    status = {}
    try:
        checks["preflight"] = preflight(ctx)
        jdump(checks, run / "checks.json")
        if not checks["preflight"]["ok"]:
            raise Stop(f"STOP: preflight failed: {checks['preflight']['failures']}")
        if S["MODE"] == "run":
            pending = list(plan["included"])
            while pending:
                e = pending.pop(0)
                try:
                    ledger.gate(e, up_h[e])
                except B.BudgetSkip as ex:
                    status[e] = dict(state="skipped_budget", note=str(ex))
                    for rest in pending:
                        status[rest] = dict(state="not run (earlier experiment did not fit; order preserved)")
                    break
                ledger.event(e, "running")
                t0 = time.time()
                try:
                    status[e] = run_experiment(ctx, e, status)
                except B.BudgetStop as ex:
                    status[e] = dict(state="budget_stop (cap reached; partial results kept)", note=str(ex))
                    for rest in pending:
                        status[rest] = dict(state="not run (cap reached)")
                    pending = []
                except Exception as ex:                                   # noqa: BLE001 - recorded, later experiments continue
                    status[e] = dict(state="failed", note=repr(ex)[:400])
                    jdump(dict(error=repr(ex), traceback=traceback.format_exc()), run / "failures" / f"{e}.json")
                status[e]["hours"] = round((time.time() - t0) / 3600, 3)
                ledger.event(e, status[e]["state"], status[e].get("note", ""))
                _report(run, ledger, checks, plan, status)
                mirror(force=True)
            for e in plan["dropped_to_fit"]:
                status[e] = dict(state="omitted (plan did not fit on upper estimates; POST-06 dropped first)")
    finally:
        ctx.drop()
        state1 = G.tree_state(watched)
        changed = G.diff_state(state0, state1)
        checks["drive_unchanged"] = dict(watched=[str(p) for p in watched], files=len(state0), changed=changed[:50], ok=not changed)
        jdump(checks, run / "checks.json")
        jdump(status, run / "status.json")
        rep = _report(run, ledger, checks, plan, status)
        arc = PK.archives(run, dl, out, S["MODE"])
        jdump({k: {kk: vv for kk, vv in v.items() if kk != "path"} for k, v in arc.items()}, run / "archives.json")
        log(f"report: {rep}; archives: " + ", ".join(f"{v['name']}" for v in arc.values()))
        if downloader is not None:
            for k in ("sha256sums", "results", "checkpoints") + (("predictions",) if S["DOWNLOAD_PREDICTIONS"] else ()):
                if k in arc:
                    try:
                        downloader(arc[k]["path"])
                    except Exception as ex:                               # noqa: BLE001
                        log(f"download {arc[k]['name']} failed: {ex!r}")
        if changed:
            raise Stop(f"STOP: Drive files changed during the run: {changed[:5]}")
    return dict(checks=checks, status=status, plan=plan, out=str(out))


def _report(run, ledger, checks, plan, status):
    led = dict(spent_cu=ledger.spent_cu(), rate=ledger.rate, effective_cap_cu=ledger.effective_cap())
    ledger.save()
    return RP.write(run, comparisons(run), status, led, checks, plan, q_rows(run))
