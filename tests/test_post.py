"""UM-POST targeted tests (CPU): frozen identities and key parity, F1/F4 boundaries, checkpoint compatibility, q intervention,
diagonal STGCN support, budget gates, result persistence / resume, read-only Drive, comparisons, POST-07 / POST-08 scripts.
No training end-to-end (the wrappers' hooks are tested with stubs)."""

import importlib.util
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.architectures import config as AC  # noqa: E402
from src.architectures import models as M  # noqa: E402
from src.post import budget as B  # noqa: E402
from src.post import compare as PC  # noqa: E402
from src.post import config as C  # noqa: E402
from src.post import driver as D  # noqa: E402
from src.post import guard as G  # noqa: E402
from src.post import package as PK  # noqa: E402
from src.post import q_ablation as QA  # noqa: E402

SUB = Path(os.environ.get("UM_SUBSET_CACHE", r"private/cache_sub16"))
needs_sub = pytest.mark.skipif(not SUB.exists(), reason="16-station real subset cache not available")
needs_arrays = pytest.mark.skipif(not any(C.REF.rglob("eval_extras.npz")), reason="reference arrays are not in the public copy")


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments/UM-POST" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_drive(root, n=16, monkeypatch=None):
    """Simulated Drive with random A3 checkpoints sized for the subset; patches the expected checkpoint hashes."""
    my = Path(root) / "MyDrive"
    c5, c3 = my / "UM-C5", my / "UM-C1-001" / "UM-C3"
    (c3 / "jobs/B09").mkdir(parents=True)
    (c5 / "config").mkdir(parents=True)
    sha = {}
    for t in C.Q_TASKS:
        for f in C.FOLDS4:
            torch.manual_seed(0)
            d = c5 / "jobs/A3" / t / f"{f}_s0"
            d.mkdir(parents=True)
            torch.save(M.build(AC.arch_config("A3", "reduced"), t, n).state_dict(), d / "final_model.pt")
            (d / "config.json").write_text(json.dumps(dict(AC.arch_config("A3", "reduced"), task=t, fold=f, seed=0), default=str))
            sha[(t, f)] = C.sha256(d / "final_model.pt")
    if monkeypatch is not None:
        for k, v in sha.items():
            monkeypatch.setitem(C.A3_CKPT_SHA, k, v)
    return dict(drive=Path(root), C5=c5, C3=c3)


# ------------------------------------------------------------------ identities
def test_frozen_code_reference_and_key_parity():
    assert D.code_hashes()["ok"], D.code_hashes()
    unpublished = [f for f in D.verify_reference()["mismatched"] if f.endswith(".npz") and not (C.REF / f).exists()]
    assert D.verify_reference()["mismatched"] == unpublished               # the public copy leaves out arrays, nothing else may differ
    cfg = json.loads((C.REF / "c5_A3_s0/departures/F1/config.json").read_text())
    p = D.parity_keys(cfg["data_hash"], cfg["split_hash"])
    assert p["ok"], p                                                    # A3 s0, B09 s0, B13 keys reproduce the historical runs
    for rel, key in (("c5_A3_s0/departures/F1/done.json", "A3/departures/F1/s0"), ("c3_B09_s0/departures/F1/done.json", "B09/departures/F1/s0"),
                     ("c3b_B13_s0/departures/F1/done.json", "B13/departures/F1/s0")):
        assert json.loads((C.REF / rel).read_text())["key"] == C.PARITY_KEYS[key]
    # the supplementary jobs differ from their controls only by the declared factor
    from src.baselines import config as BC
    a3 = AC.arch_config("A3", "reduced"); dct = AC.arch_config("A3-direct", "reduced")
    assert {k for k in set(a3) | set(dct) if a3.get(k) != dct.get(k)} == {"anchor", "name", "id"}


def test_real_a3_checkpoint_config_and_strict_load(tmp_path):
    cfg = json.loads((C.REF / "c5_A3_s0/departures/F4/config.json").read_text())
    exp = AC.arch_config("A3", "reduced")
    assert all(cfg.get(k) == exp.get(k) for k in QA.ARCH_FIELDS)
    d = tmp_path / "F4_s0"; d.mkdir()
    (d / "config.json").write_text(json.dumps(cfg))
    torch.save(M.build(exp, "departures", 1200).state_dict(), d / "final_model.pt")
    with pytest.raises(ValueError, match="SHA-256"):                      # a non-frozen file with the right config is refused
        QA.check_a3_checkpoint(d, "departures", "F4")
    with pytest.raises(ValueError, match="not the C5 A3"):
        QA.check_a3_checkpoint(d, "arrivals", "F4")
    bad = dict(cfg, width=80); (d / "config.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="width"):
        QA.check_a3_checkpoint(d, "departures", "F4")


# ------------------------------------------------------------------ q intervention (synthetic)
def _rasp_batch(model, n, B=3):
    """Random inputs shaped exactly like the C5 batch the model expects (derived from its first layers)."""
    from src.architectures import models as MM
    H = len(AC.H)
    g = torch.Generator().manual_seed(0)
    r = torch.randn(B, n, MM.N_R, generator=g)
    hb = torch.randn(B, n, H, MM.n_hb("departures"), generator=g)
    ctx = torch.randn(B, n, MM.N_CTX, generator=g)
    loc = torch.randn(B, n, AC.LOCAL_BINS, MM.N_LOC, generator=g)
    x = torch.randn(B, n, 4, 40, generator=g)
    p0 = torch.rand(B, n, H, generator=g) + 0.1
    return dict(r=r, hb=hb, ctx=ctx, loc=loc, x=x, p0=p0)


def test_q_forced_equals_normal_where_q_is_one():
    torch.manual_seed(1)
    n = 6
    model = M.build(AC.arch_config("A3", "reduced"), "departures", n).eval()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.2)
    b = _rasp_batch(model, n)
    b["q"] = torch.tensor([1.0, 0.75, 0.0])[:, None].expand(3, n).contiguous()
    with torch.no_grad():
        model.att = True; on = model(b)
        model.att = False; of = model(b)
        model.att = True
    assert torch.equal(on[0], of[0])                                       # q = 1: identical
    assert (on[1] - of[1]).abs().max() > 0 and (on[2] - of[2]).abs().max() > 0
    assert model.att is True


# ------------------------------------------------------------------ STGCN diagonal support
def test_diagonal_support_preserves_parameters_k3_and_layernorm():
    r = D.stgcn_support_check(1200)
    assert r["ok"] and r["n_params_B13S"] == C.STGCN_PARAMS == r["n_params_B13"] and r["node_layer_norms"] == 3 and r["ks"] == 3
    from src.stgnn import graph as SG
    with pytest.raises(AssertionError):                                   # why the frozen builder is not used for A = I
        SG.scaled_laplacian(np.eye(5, dtype=np.float32))
    from src.post.runners import C3BPost, diag_support
    from src.stgnn import config as SC
    from src.stgnn import models as SM
    stub = object.__new__(C3BPost)
    stub.S, stub.N, stub.sup = dict(D.DEFAULTS, **C.STGCN_PROTOCOL, **{"gwn_prop": "dense"}), 8, dict(cheb=np.zeros((8, 8), np.float32))
    cfg = C3BPost.cfg(stub, "B13S")
    assert cfg["id"] == "B13S" and cfg["ks"] == 3 and cfg["train"]["max_epochs"] == 3
    m = C3BPost.make(stub, cfg, "departures")()
    assert torch.equal(m.L, torch.as_tensor(diag_support(8)))
    ref = SM.build(SC.model_config("B13", C.STGCN_PROTOCOL), "departures", dict(cheb=np.zeros((8, 8), np.float32)), 8)
    assert SM.count(m) == SM.count(ref)
    conv = m.blocks[0]["sp"]
    z = torch.randn(2, conv.theta.in_channels // conv.ks, 8, 5)
    with torch.no_grad():                                                 # diagonal support = per-station 1x1 mixing (W0 - W1 + W2)
        w = conv.theta.weight.view(conv.theta.out_channels, conv.ks, -1)
        lin = torch.nn.functional.conv2d(z, (w[:, 0] - w[:, 1] + w[:, 2])[..., None, None], conv.theta.bias)
        xi = conv.align(z) if conv.align is not None else z
        assert torch.allclose(conv(z, m.L), torch.relu(lin + xi), atol=1e-5)


# ------------------------------------------------------------------ budget gates
class Clock:
    def __init__(s, t=1_000_000.0):
        s.t = t

    def __call__(s):
        return s.t


def test_budget_plan_drops_post06_first_and_gates(tmp_path):
    clk = Clock()
    L = B.PostLedger(tmp_path / "l.json", rate=2.73, balance_now=30.0, clock=clk, pre_cell_minutes=0)
    _, up = C.estimates()
    p = L.plan(C.ORDER, up, setup_h=0.25)
    assert p["dropped_to_fit"] == ["POST-06"] and "POST-05" in p["included"]
    L.gate("POST-01", up["POST-01"])                                       # fits
    clk.t += 3600 * 3.9                                                     # 10.6 CU spent
    with pytest.raises(B.BudgetSkip):
        L.gate("POST-04", up["POST-04"])
    L.check()                                                               # 10.65 + reserve 0.27 < 12
    clk.t += 3600 * 0.45
    with pytest.raises(Exception, match="cap reached"):
        L.check()
    assert L.d["events"][-1]["state"] == "skipped_budget"


def test_budget_protects_three_units_and_counts_sessions(tmp_path):
    clk = Clock()
    L = B.PostLedger(tmp_path / "l.json", rate=2.0, balance_now=13.0, clock=clk, pre_cell_minutes=0)
    assert L.effective_cap() == 10.0                                       # 13 - 3 protected < 12
    clk.t += 3600                                                           # 2 CU in session 1
    L.save()
    clk.t += 7200                                                           # runtime lost: 2 h not heartbeated
    L2 = B.PostLedger(tmp_path / "l.json", rate=2.0, balance_now=6.0, clock=clk, pre_cell_minutes=0)
    assert abs(L2.spent_cu() - 7.0) < 1e-6                                   # measured drop 13 - 6 = 7 CU beats the ledger's 2 CU
    assert L2.remaining_job_hours() < 1.5


def test_wrappers_route_frozen_checks_through_the_ledger(tmp_path, monkeypatch):
    from src.architectures.runner import C5Runner
    from src.post.runners import C5Post
    clk = Clock()
    L = B.PostLedger(tmp_path / "l.json", balance_now=30.0, clock=clk, pre_cell_minutes=0)
    stub = object.__new__(C5Post)
    stub.post, ticks = L, []
    stub.tick = lambda jd: ticks.append(jd)
    stub.S = {}
    seen = []
    monkeypatch.setattr(C5Runner, "_neural", lambda s, *a: (a[-1](), seen.append(1)))
    C5Post._neural(stub, "A3", "departures", 1, (1, 2), {}, 1, tmp_path, lambda: seen.append("frozen"))
    assert seen == ["frozen", 1] and ticks == [tmp_path]
    C5Post.arm(stub)
    assert abs(stub.S["budget_gpu_hours"] - (L.effective_cap() - L.reserve_cu()) / L.rate) < 1e-9
    assert abs(C5Post.spent_hours(stub) - L.spent_cu() / L.rate) < 1e-9


# ------------------------------------------------------------------ read-only Drive, persistence, resume
def test_guard_refuses_drive_and_outside_paths(tmp_path):
    out, drive = tmp_path / "UM-POST", tmp_path / "drive"
    G.assert_out(out / "run/x.json", out, drive)
    for bad in (drive / "MyDrive/UM-POST/x", tmp_path / "elsewhere/x"):
        with pytest.raises(G.DriveWriteError):
            G.assert_out(bad, out, drive)
    mf = tmp_path / "mounts"
    mf.write_text(f"drive {drive} fuse.drive ro,nosuid,nodev 0 0\nother /x ext4 rw 0 0\n")
    assert G.drive_is_readonly(drive, mf)
    mf.write_text(f"drive {drive} fuse.drive rw,nosuid 0 0\n")
    assert not G.drive_is_readonly(drive, mf)
    (drive / "a").mkdir(parents=True); (drive / "a/f.txt").write_text("1")
    s0 = G.tree_state([drive])
    (drive / "a/f.txt").write_text("22")
    assert G.diff_state(s0, G.tree_state([drive]))


def test_archives_snapshot_restore(tmp_path):
    out = tmp_path / "UM-POST"; run = out / "run"
    for rel, data in (("post_ledger.json", b"{}"), ("c5/jobs/A3/departures/F1_s1/done.json", b"{}"),
                      ("c5/jobs/A3/departures/F1_s1/eval_extras.npz", b"x"), ("c5/jobs/A3/departures/F1_s1/ckpt/inner_last.pt", b"w"),
                      ("c5/predictions/A3/F1_departures_s1.npz", b"p" * 100), ("q_predictions/a.npz", b"q")):
        (run / rel).parent.mkdir(parents=True, exist_ok=True); (run / rel).write_bytes(data)
    arc = PK.archives(run, out / "downloads", out, "t")
    names = {k: set(zipfile.ZipFile(v["path"]).namelist()) for k, v in arc.items() if k != "sha256sums"}
    assert "c5/jobs/A3/departures/F1_s1/eval_extras.npz" in names["results"] and not any("predictions" in n for n in names["results"])
    assert names["checkpoints"] == {"c5/jobs/A3/departures/F1_s1/ckpt/inner_last.pt"}
    assert names["predictions"] == {"c5/predictions/A3/F1_departures_s1.npz", "q_predictions/a.npz"}
    snap = PK.Mirror(run, out / "downloads", out, downloader=None, minutes=0)(force=True)
    with pytest.raises(RuntimeError, match="not empty"):
        PK.restore(snap["path"], run, out)
    run2 = out / "run2"
    PK.restore(snap["path"], run2, out)
    assert (run2 / "c5/jobs/A3/departures/F1_s1/ckpt/inner_last.pt").read_bytes() == b"w" and not (run2 / "q_predictions").exists()


# ------------------------------------------------------------------ comparisons
@needs_arrays
def test_comparisons_reproduce_reference_and_label_partial_folds():
    a = PC.by_fold(lambda f: PC.job_days(C.REF / f"c5_A3_s0/departures/{f}"), C.FOLDS4)
    b = PC.by_fold(lambda f: PC.job_days(C.REF / f"c3_B09_s0/departures/{f}"), C.FOLDS4)
    rows = {r["horizon"]: r for r in PC.compare("t", "A3 vs B09", "A3", "B09", a, b)}
    rel = [rows[h]["mae_rel"] for h in AC.H]
    assert abs(min(rel) - 0.0209) < 5e-4 and abs(max(rel) - 0.0272) < 5e-4          # recorded 2.09-2.72%
    two = PC.compare("t", "x", "A3", "B09", {f: a[f] for f in ("F1", "F4")}, b, horizons=("pooled",))[0]
    assert two["n_folds"] == 2 and two["confirmation"].startswith("descriptive (2/4")
    rows = D.comparisons(Path("/nonexistent"))
    assert rows == []                                                       # nothing is compared before results exist


# ------------------------------------------------------------------ real subset: preflight, POST-01 unit, boundaries, no Drive writes
@needs_sub
def test_preflight_and_post01_on_real_subset(tmp_path, monkeypatch):
    fx = make_drive(tmp_path / "drive", monkeypatch=monkeypatch)
    before = G.tree_state([fx["drive"]])
    res = D.execute(dict(MODE="preflight", TEST=True, REQUIRE_L4=False, REQUIRE_READONLY_DRIVE=False, DEVICE="cpu", CACHE=str(SUB),
                         N_CHECK_STATIONS=16, OUT=str(tmp_path / "UM-POST"), DRIVE=str(fx["drive"]), C5_DIR=str(fx["C5"]),
                         C3_DIR=str(fx["C3"]), CU_BALANCE_NOW=20.0, T0=time.time()), log=lambda m: None)
    pf = res["checks"]["preflight"]
    assert pf["ok"] and pf["fold_boundaries_ok"] and pf["boundary_checks"] and pf["c5_checks"] and pf["q_intervention"]["ok"]
    assert pf["folds"]["F4"]["train"][1] == 26208 and pf["folds"]["F4"]["validation"][1] == 29184
    assert res["checks"]["drive_unchanged"]["ok"] and G.tree_state([fx["drive"]]) == before
    assert (tmp_path / "UM-POST/run/report/POST_REPORT.md").exists() and json.loads((tmp_path / "UM-POST/run/plan.json").read_text())["dropped_to_fit"] == ["POST-06"]
    # POST-01 unit (F4 departures): both arms, identical targets, clean equality, resumable, exact F4 boundary
    from src.post.runners import C5Post
    r = C5Post(tmp_path / "UM-POST/run/c5", str(SUB), post=B.PostLedger(tmp_path / "UM-POST/run/l.json", balance_now=20), device="cpu",
               log=lambda m: None, settings=dict(require_c3_targets=False))
    out = tmp_path / "UM-POST/run/q/departures/F4"
    rec = QA.run_unit(r, "departures", "F4", fx["C5"] / "jobs/A3/departures/F4_s0", out, log=lambda m: None)
    assert rec["checks"]["clean"]["clean_equality_where_q_eq_1"] and rec["checks"]["contiguous_gap_6h"]["q_mean"] == 0.0
    assert rec["checks"]["network_gap_1h"]["q_mean"] == 0.75 and rec["checks"]["network_gap_1h"]["max_abs_diff_all"] > 0
    assert len(list(out.glob("eval_extras_*.npz"))) == 6
    t0 = time.time()
    assert QA.run_unit(r, "departures", "F4", fx["C5"] / "jobs/A3/departures/F4_s0", out)["key"] == rec["key"] and time.time() - t0 < 2
    m = QA.load_a3(fx["C5"] / "jobs/A3/departures/F4_s0", "departures", r.cd.N, r.dd.device)
    *_, mk, _ = QA.predict_pair(m, r.dd.view(r.fold_state(26208)), r.dd, r.banks(), "departures", (29184 - 13, 29184), 26208, "clean", 13)
    t = np.arange(29184 - 13, 29184)
    assert all(not mk[(t + h - 1) >= 29184, hi].any() for hi, h in enumerate(AC.H)) and mk[(t + 11) < 29184, -1].any()
    rows = [x for x in D.comparisons(tmp_path / "UM-POST/run") if x["experiment"] == "POST-01"]
    assert rows and all(x["confirmation"].startswith("descriptive (1/4") for x in rows)
    assert G.tree_state([fx["drive"]]) == before


@needs_sub
def test_run_mode_requires_approval_balance_and_l4(tmp_path):
    base = dict(OUT=str(tmp_path / "UM-POST"), DRIVE=str(tmp_path / "drive"), REQUIRE_READONLY_DRIVE=False, REQUIRE_L4=False)
    with pytest.raises(SystemExit, match="APPROVED"):
        D.execute(dict(base, MODE="run"))
    with pytest.raises(SystemExit, match="CU_BALANCE_NOW"):
        D.execute(dict(base, MODE="run", APPROVED=True))
    if not torch.cuda.is_available():
        with pytest.raises(SystemExit, match="L4"):
            D.execute(dict(base, REQUIRE_L4=True))
    with pytest.raises(SystemExit, match="read-only"):
        D.execute(dict(base, REQUIRE_READONLY_DRIVE=True))


# ------------------------------------------------------------------ POST-07 / POST-08 (prepared CPU scripts)
@needs_sub
def test_post07_targets_equal_frozen_and_rule_tuning(tmp_path, monkeypatch):
    P7 = _script("post07_thresholds")
    from src.baselines.data import DevData, targets
    from src.contract.loader import ContractData
    cd = ContractData(str(SUB))
    from src.baselines.data import truncate
    cd = truncate(cd) if cd.T > 29184 else cd
    dd = DevData(cd, "cpu", cal_full=np.asarray(cd.calendar, np.float32))
    from src.validation.preprocess import fit_fold_state
    v = dd.view(fit_fold_state(cd, 26208))
    a, b = 29184 - 200, 29184
    y, m = targets(v, torch.arange(a, b), b, "status")
    yn = P7.status_targets(SUB, (a, b))
    assert np.array_equal(yn, y.numpy()) and np.array_equal(yn >= 0, m.numpy())
    g = np.random.default_rng(0)                                           # tuning recovers a planted rule; decision rule exact
    yy = g.integers(0, 3, (96 * 6, 20))
    p = np.full(yy.shape + (3,), 0.1); p[..., 1] = 0.8
    p[yy == 0, 0], p[yy == 0, 1] = 0.3, 0.6
    p[yy == 2, 2], p[yy == 2, 1] = 0.25, 0.65
    te, tf, f1 = P7.tune_one(p, yy)
    assert f1 == pytest.approx(1.0) and 0.1 < te <= 0.3 and 0.1 < tf <= 0.25
    ev = P7.evaluate(p, yy, te, tf)
    assert ev["macro_f1_tuned"] == pytest.approx(1.0) and ev["macro_f1_argmax"] < 0.5 and ev["ci95"][0] > 0
    monkeypatch.delenv("UM_POST_APPROVED_TEST", raising=False)
    with pytest.raises(SystemExit, match="approval"):
        P7.main(["apply", "--c7", str(tmp_path), "--cache", str(SUB), "--out", str(tmp_path / "o"), "--rule", "x", "--approve", "y"])


def test_post08_dst_causality_and_fallback():
    P8 = _script("post08_seasonal_profile")
    from datetime import datetime, timezone
    t0 = int(datetime(2025, 2, 1, 5, 0, tzinfo=timezone.utc).timestamp())          # 2025-02-01 00:00 New York
    T = 96 * 60
    ts = t0 + 900 * np.arange(T)
    # 2025-03-09 is the spring-forward day: local 12:00 on 2025-03-16 (EDT) <- local 12:00 on 03-09 (EDT) and 03-02 (EST)
    k = int((datetime(2025, 3, 16, 16, 0, tzinfo=timezone.utc).timestamp() - t0) // 900)    # 12:00 EDT
    j1, j2 = P8.lag_index(ts, t0, k, 1), P8.lag_index(ts, t0, k, 2)
    assert datetime.fromtimestamp(int(ts[j1]), timezone.utc).hour == 16 and datetime.fromtimestamp(int(ts[j2]), timezone.utc).hour == 17
    # a lag landing in the nonexistent 02:00-02:59 local hour on 2025-03-09 is skipped
    k2 = int((datetime(2025, 3, 16, 6, 30, tzinfo=timezone.utc).timestamp() - t0) // 900)    # 02:30 EDT on 03-16
    assert P8.lag_index(ts, t0, k2, 1) is None
    N = 3
    flows = np.zeros((T, N, 2), np.float32); flows[..., 0] = 2.0
    valid = np.ones(T, bool)
    o = np.array([96 * 40])
    pred, lev, cnt = P8.predict(flows, valid, ts, o, 96 * 30, 0, 96 * 45)
    assert np.allclose(pred, 2.0) and (lev == 0).all()
    valid[:96 * 40] = False                                                # no valid lags -> training-profile fallback
    valid[:96 * 10] = True
    pred, lev, cnt = P8.predict(flows, valid, ts, o, 96 * 30, 0, 96 * 45)
    assert (lev > 0).all() and np.allclose(pred, 2.0) and cnt["weeks"] == 0
