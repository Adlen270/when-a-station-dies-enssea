"""UM-C5 architecture tests (synthetic data on CPU; a real-cache test runs if the 16-station subset cache is present).
Profile causality (brute-force reference), fallbacks, planted leakage, corruption invariance, real zero vs missing, RASP anchor and
attenuation, mask-aware pooling, node independence and graph controls, finite outputs, gradient accumulation, resume, budget
gate, the production runner path (profile -> refused full -> approved full -> resume -> report), parameter matching."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.architectures import checks as CK  # noqa: E402
from src.architectures import config as C  # noqa: E402
from src.architectures import features as FT  # noqa: E402
from src.architectures import models as M  # noqa: E402
from src.architectures import train as TR  # noqa: E402
from src.baselines import data as D  # noqa: E402
from src.baselines.data import P0  # noqa: E402
from src.validation import audit as A  # noqa: E402
from src.validation.preprocess import fit_fold_state  # noqa: E402

E, VAL = 1800, (1800, 1900)


@pytest.fixture(scope="module")
def d():
    torch.set_num_threads(2)
    return A.synthetic_data(T=2100, N=6)


@pytest.fixture(scope="module")
def env(d):
    dd = D.DevData(d, "cpu")
    return dd, dd.view(fit_fold_state(d, E)), FT.make_banks(dd, C.TASKS)


def _inp(env, t, task, period=VAL, freeze=E, fm=None):
    dd, v, banks = env
    return FT.c5_inputs(v, dd, banks, torch.as_tensor(t), period, task, freeze, fm)


# ------------------------------------------------------------------ profile bank
def _ref_profile(d, dd, key, cut, i, ch):
    """Brute force: station x key mean over rows r < cut with valid flow, hierarchical shrinkage (config.PROFILE)."""
    P = C.PROFILE
    keys = dd.key[P0:P0 + dd.T].numpy()
    fv = np.asarray(d.flow_time_valid)[:dd.T].astype(bool)
    fl = np.asarray(d.flows)[:dd.T, :, ch].astype(np.float64) * fv[:, None]
    r = np.arange(dd.T) < cut
    sel = r & (keys == key) & fv
    n_key, s_key = sel.sum(), fl[r & (keys == key), i].sum()
    n_st, s_st = (r & fv).sum(), fl[r, i].sum()
    G = (fl[r].sum() + P["prior_flow"]) / (n_st * d.N + 1)
    m_st = (s_st + P["b_station"] * G) / (n_st + P["b_station"])
    return (s_key + P["a_key"] * m_st) / (n_key + P["a_key"]), n_key


def test_profile_bank_matches_brute_force_and_cutoff(d, env):
    dd, v, banks = env
    for key, cut in ((5, 700), (100, 1500), (250, 1799), (7, 0)):
        Pq, n = banks["flow"].query(torch.tensor([key]), torch.tensor([cut]))
        for i in (0, 3):
            for ch in (0, 1):
                ref, nref = _ref_profile(d, dd, key, cut, i, ch)
                assert float(Pq[0, i, ch]) == pytest.approx(ref, rel=1e-5), (key, cut, i, ch)
                assert int(n[0]) == nref


def test_profile_fallbacks_and_prior():
    P = C.PROFILE
    d = A.synthetic_data(T=1200, N=4)
    dd = D.DevData(d, "cpu")
    b = FT.ProfileBank(dd, "flow")
    Pq, n = b.query(torch.tensor([3]), torch.tensor([0]))                    # nothing observed yet: fixed prior
    assert int(n[0]) == 0 and torch.allclose(Pq, torch.full_like(Pq, P["prior_flow"]))
    sb = FT.ProfileBank(dd, "status")
    fr, ns = sb.query(torch.tensor([3]), torch.tensor([0]))
    assert torch.allclose(fr, torch.full_like(fr, 1 / 3)) and torch.allclose(fr.sum(-1), torch.ones(1, 4))
    fr, ns = sb.query(torch.tensor([3]), torch.tensor([1100]))
    assert torch.allclose(fr.sum(-1), torch.ones_like(fr.sum(-1)), atol=1e-5) and (fr > 0).all()


def test_planted_profile_leak_is_caught(d, monkeypatch):
    """A feature bank whose profile cutoff includes the target bin must fail the future-invariance check (fail closed)."""
    orig = FT.bank_features
    monkeypatch.setattr(FT, "bank_features", lambda v, dd, banks, t, task, freeze, flow_mask=None:
                        _leaky(orig, v, dd, banks, t, task, freeze, flow_mask))
    res = CK.run(d, E, VAL, log=lambda *a: None)
    assert not next(r for r in res if r["check"].startswith("C5 inputs"))["passed"]


def _leaky(orig, v, dd, banks, t, task, freeze, flow_mask):
    out = orig(v, dd, banks, t, task, freeze, flow_mask)
    kt = t + 3                                                               # target bin of h = 4
    Pt, _ = banks["flow"].query(dd.key[kt + P0].long(), kt + 1)              # cutoff AFTER the target bin: illegal
    if task != "status":
        out["p0"] = out["p0"] + Pt[..., 0][:, :, None]
        out["hb"] = out["hb"] + Pt[..., :1][:, :, None]
    return out


def test_all_contract_checks_pass_on_synthetic(d):
    res = CK.run(d, E, VAL, log=lambda *a: None)
    assert all(r["passed"] for r in res), [r["check"] for r in res if not r["passed"]]


# ------------------------------------------------------------------ features
def test_shapes_finiteness_and_zero_vs_missing(d, env):
    for task in C.TASKS:
        b, y, m = _inp(env, [1810, 1811], task)
        assert b["x"].shape == (2, 6, 96, 32) and b["ctx"].shape == (2, 6, 44)
        assert b["hb"].shape == (2, 6, 4, FT.n_hb(task)) and b["r"].shape == (2, 6, FT.N_R) and b["loc"].shape == (2, 6, 16, 3)
        assert all(torch.isfinite(x).all() for x in b.values())
        assert b["p0"].shape == ((2, 6, 4, 3) if task == "status" else (2, 6, 4))
    b, *_ = _inp(env, [1810], "departures")
    assert ((b["q"] >= 0) & (b["q"] <= 1)).all() and (b["p0"] >= C.PROFILE["floor"]).all()


def test_corruption_mask_zeroes_inputs_and_q(d, env):
    fm = torch.ones(1, 96, dtype=torch.bool); fm[:, -16:] = False
    b, *_ = _inp(env, [1850], "arrivals", fm=fm)
    assert float(b["q"].max()) == 0.0 and (b["loc"] == 0).all() and (b["x"][0, :, -16:, :3] == 0).all()
    assert (b["r"][..., 2] == 0).all()                                       # coverage of the 4-bin window


# ------------------------------------------------------------------ models
def test_rasp_anchor_attenuation_and_direct_control(d, env):
    b, *_ = _inp(env, [1820, 1830], "departures")
    net = M.build(C.arch_config("A3"), "departures", 6)
    mu = TR.to_output(net(b), "departures").permute(0, 2, 1)
    assert torch.allclose(mu, b["p0"] + 1e-6, rtol=0.05, atol=1e-3)         # corrections start near zero
    x = torch.tensor([1e-3, 0.5, 3.0, 40.0])
    assert torch.allclose(torch.nn.functional.softplus(M.inv_softplus(x)), x, rtol=1e-5)
    with torch.no_grad():                                                     # q = 0: the local route cannot affect the flow mean
        for p in net.local_out.parameters():
            p.normal_(0, 1.0)
        b0 = dict(b, q=torch.zeros_like(b["q"]))
        b1 = dict(b0, loc=b0["loc"] + 5.0)
        assert torch.equal(net(b0), net(b1))
        assert not torch.equal(net(dict(b, loc=b["loc"] + 5.0)), net(b))      # ...but does when observed
        noatt = M.build(C.arch_config("A3-noatt"), "departures", 6); noatt.load_state_dict(net.state_dict())
        assert not torch.equal(noatt(b0), noatt(b1))                         # no-attenuation control ignores q
    direct = M.build(C.arch_config("A3-direct"), "departures", 6)
    assert hasattr(direct, "intercept") and torch.isfinite(direct(b)).all()


def test_masked_pooling_ignores_unavailable_steps():
    x = torch.randn(1, 2, 96, 32)
    x[..., 2] = 1.0
    x[:, :, 10, 2] = 0.0
    x2 = x.clone(); x2[:, :, 10, :2] = 99.0
    a, b = M.masked_pool(x, 4), M.masked_pool(x2, 4)
    assert torch.equal(a[..., :3], b[..., :3]) and float(a[0, 0, 2, 2]) == 0.75


def test_node_independence_and_graph_controls(d, env):
    b, *_ = _inp(env, [1840], "departures")
    pert = {k: v.clone() for k, v in b.items()}
    for k in ("x", "hb", "r", "loc", "ctx"):
        pert[k][:, 0] = pert[k][:, 0] + 1.0
    for mid in C.PRINCIPAL:
        torch.manual_seed(0)
        net = M.build(C.arch_config(mid), "departures", 6).eval()
        with torch.no_grad():
            o1, o2 = net(b), net(pert)
        assert torch.equal(o1[:, 1:], o2[:, 1:]) and not torch.equal(o1[:, 0], o2[:, 0]), mid
    rng = np.random.default_rng(0)
    xy = rng.random((12, 2)); dist = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    adj = np.exp(-dist / 0.2) * (np.argsort(np.argsort(dist, 1), 1) <= 3); np.fill_diagonal(adj, 0)
    gi, gw = M.graph_controls(adj, dist, "geo")
    for kind in ("random_deg", "random_dist"):
        ri, rw = M.graph_controls(adj, dist, kind, seed=1)
        assert ri.shape == gi.shape and np.array_equal(rw, gw)              # same degree and weights
        assert all(not (set(ri[i]) & (set(gi[i]) | {i})) for i in range(12))
    torch.manual_seed(0)
    cfg = C.arch_config("A3-geo")
    net = M.RASPNet(cfg, "departures", 6, M.graph_controls(np.eye(6, k=1) + np.eye(6, k=-1), np.ones((6, 6)), "geo")).eval()
    for p in net.msg_out.parameters():
        torch.nn.init.normal_(p, 0, 1.0)
    with torch.no_grad():
        o1, o2 = net(b), net(pert)
    assert not torch.equal(o1[:, 1], o2[:, 1]) and torch.equal(o1[:, 3:], o2[:, 3:])   # neighbour 1 sees station 0; 3.. do not


def test_parameter_matching_within_10_percent():
    for cap in ("standard", "reduced"):
        n = {m: M.n_params(M.build(C.arch_config(m, cap), "departures", 1200)) for m in C.PRINCIPAL}
        ref = n["A1"]
        assert all(abs(v / ref - 1) <= 0.10 for v in n.values()), (cap, n)


# ------------------------------------------------------------------ training
def _closure(env, task):
    dd, _, banks = env
    return lambda v, t, period, freeze, fm=None: FT.c5_inputs(v, dd, banks, t, period, task, freeze, fm)


def test_resume_equals_uninterrupted_and_budget_stop(d, env, tmp_path):
    dd, v, _ = env
    cfg = C.arch_config("A2")
    make = lambda: M.build(cfg, "departures", 6)
    inp = _closure(env, "departures")
    org = np.arange(1500, 1564)
    m1, _, _ = TR.train_phase(make, inp, v, "departures", cfg, (0, 1600), 2, 0, 4, tmp_path / "a", "refit", log=lambda *a: None, origins=org)
    TR.train_phase(make, inp, v, "departures", cfg, (0, 1600), 1, 0, 4, tmp_path / "b", "refit", log=lambda *a: None, origins=org)
    m2, h2, _ = TR.train_phase(make, inp, v, "departures", cfg, (0, 1600), 2, 0, 4, tmp_path / "b", "refit", log=lambda *a: None, origins=org)
    assert len(h2) == 2 and all(torch.allclose(a, b, atol=1e-6) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))

    def stop():
        raise TR.BudgetStop("cap")
    with pytest.raises(TR.BudgetStop):
        TR.train_phase(make, inp, v, "departures", cfg, (0, 1600), 3, 0, 4, tmp_path / "c", "inner", log=lambda *a: None,
                       holdout=(1600, 1650), patience=2, check=stop, origins=org)
    assert (tmp_path / "c" / "inner_last.pt").exists()


def test_microbatch_invariance_of_a_training_step(d, env, tmp_path):
    _, v, _ = env
    cfg = C.arch_config("A1")
    inp = _closure(env, "status")
    a, _, _ = TR.train_phase(lambda: M.build(cfg, "status", 6), inp, v, "status", cfg, (0, 1700), 1, 0, 2, tmp_path / "a", "refit",
                             log=lambda *a: None, origins=np.arange(1600, 1632))
    b, _, _ = TR.train_phase(lambda: M.build(cfg, "status", 6), inp, v, "status", cfg, (0, 1700), 1, 0, 8, tmp_path / "b", "refit",
                             log=lambda *a: None, origins=np.arange(1600, 1632))
    assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


# ------------------------------------------------------------------ production runner path (synthetic, test folds)
def _disk_cache(tmp_path, N, days, seed=0):
    r = np.random.default_rng(seed)
    (tmp_path / "retro").mkdir(parents=True, exist_ok=True); (tmp_path / "static").mkdir(parents=True, exist_ok=True)
    np.save(tmp_path / "retro/service_oos_day.npy", r.random((N, days)) < 0.03)
    pd.DataFrame(dict(station_id=["a"], start="", reopening="", tier=["confirmed"], validation_result="", duration_min=1.0,
                      node_index=[0], start_idx=[100.5], end_idx=[180.0])).to_csv(tmp_path / "retro/outage_intervals.csv", index=False)
    xy = r.random((N, 2)) * 3
    np.save(tmp_path / "static/distance_km.npy", np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)).astype(np.float32))
    return tmp_path


def _synthetic_env(tmp_path, N=5):
    from src.contract.populations import Populations
    full = A.synthetic_data(T=2304, N=N)
    cache = _disk_cache(tmp_path / "cache", N, 24)
    end = 2112
    tr = D.truncate(full, end)
    folds = {f"F{i + 1}": dict(train=(0, e), validation=(e, e + 48 if i < 3 else end)) for i, e in enumerate((1632, 1728, 1824, 2016))}
    return dict(device="cpu", cd=tr, pops=Populations(cache, tr), folds=folds, dist_km=np.load(cache / "static/distance_km.npy"),
                adj=np.eye(N, dtype=np.float32), data_hash="synthetic", test=True)


def _c3_reference(tmp_path, kw, tasks, folds):
    """Genuine C3 outputs (targets, OOF, manifest, done.json) from the frozen C3 runner: B02, B05 and (1 epoch) B09."""
    from src.baselines.runner import Runner
    c3 = tmp_path / "c3"
    r = Runner(c3, log=lambda *a: None, settings=dict(models=["B02", "B05", "B09"], max_epochs=1, patience=1), **kw)
    for task in tasks:
        for f in folds:
            for mid in (("B02", "B05", "B09") if task != "status" else ("B02",)):
                assert r.run_job(mid, task, f, 0, gate=False) == "done"
    return c3


def test_runner_profile_gates_full_resume_report(tmp_path):
    from src.architectures.runner import C5Runner
    kw = _synthetic_env(tmp_path)
    tasks, folds = ("departures", "status"), ("F1", "F4")
    c3 = _c3_reference(tmp_path, kw, tasks, folds)
    AP = dict(models=("A1", "A2", "A3"), capacity="standard", tasks=tasks, folds=folds, seeds=(0,), max_epochs=1, patience=1,
              budget_gpu_hours=10.0, n_stations=5, profile_code_hash=None)
    S = dict(models=AP["models"], tasks=tasks, folds=folds, max_epochs=1, patience=1, profile_steps=2, profile_holdout_batches=1,
             budget_gpu_hours=10.0, approved_config=AP, c3_dir=str(c3), prior_unledgered_hours=0.0, storage_extra_gb=0.0)
    mk = lambda **x: C5Runner(tmp_path / "out", log=lambda *a: None, settings=dict(S, **x), **kw)
    r = mk()
    r.boundary_checks()
    prof = r.profile()
    assert prof["capacities"]["standard"]["complete"]
    st = r.run_full()                                                        # not approved: the gate refuses before any job
    assert st["budget_stop"] and "not approved" in st["budget_stop"] and st["counts"]["done"] == 0
    with pytest.raises(SystemExit, match="differ from the approved"):        # exact approved configuration enforced
        mk(approved_full=True, max_epochs=2).prepare_full()
    r2 = mk(approved_full=True)
    g = r2.prepare_full()
    assert g["fits"] and g["c3_key_identity"] == dict(verified=4, total=4)
    assert pd.read_csv(tmp_path / "out/preflight/c3_key_identity.csv").verified.all()
    assert r2.baseline_blend() == "done"
    bd = json.loads((tmp_path / "out/jobs/BLEND/departures/F4_s0/done.json").read_text(encoding="utf-8"))
    assert set(bd["source_validation"]) >= {"B05", "B09"} and bd["key_identity"]["verified"]
    st = r2.run_full()
    assert st["counts"]["done"] == 12 and not st["pending"], st
    for mid in C.PRINCIPAL:
        dj = json.loads((tmp_path / f"out/jobs/{mid}/status/F4_s0/done.json").read_text(encoding="utf-8"))
        assert dj["c5_code_hash"] == r2.code5 and dj["key_identity"]["verified"] and dj["epoch_cap"] == 1
        assert dj["stop_reason"] in ("epoch_cap_still_improving", "epoch_cap", "patience_exhausted_at_cap", "early_stop_patience")
        z = np.load(tmp_path / f"out/predictions/{mid}/F4_status_s0.npz")
        assert z["values"].dtype == np.float32 and np.allclose(z["values"].sum(-1), 1, atol=1e-4)
        assert (tmp_path / f"out/jobs/{mid}/status/F4_s0/final_model.pt").exists()
    led = json.loads((tmp_path / "out/ledger.json").read_text(encoding="utf-8"))
    assert any(e["what"] == "session_overhead" for e in led["entries"])
    r3 = mk(approved_full=True)
    assert r3.run_full()["counts"]["skipped"] == 12                          # resume: completed keys are skipped
    rep = r3.report()
    assert rep["jobs_done"] == 12 and Path(rep["review_zip"]).exists()
    assert (tmp_path / "out/report/convergence.csv").exists()
    cmp_ = pd.read_csv(tmp_path / "out/report/comparisons.csv")
    assert cmp_.verdict.str.startswith("incomplete").all()                   # 2 of 4 folds: never compared
    md = (tmp_path / "out/report/UM-C5_REPORT.md").read_text(encoding="utf-8")
    assert "Limitations" in md and "4-epoch cap" in md
    # tampered blend source: manifest hash no longer matches -> STOP
    man = pd.read_csv(c3 / "predictions/MANIFEST.csv"); man.loc[man.path.str.contains("B09/F1_departures"), "sha256"] = "0" * 64
    man.to_csv(c3 / "predictions/MANIFEST.csv", index=False)
    import shutil
    shutil.rmtree(tmp_path / "out/jobs/BLEND/departures/F1_s0")
    with pytest.raises(SystemExit, match="manifest sha256"):
        mk(approved_full=True).baseline_blend()


def test_job_target_identity_fails_closed(tmp_path):
    from src.architectures.runner import C5Runner
    kw = _synthetic_env(tmp_path)
    r = C5Runner(tmp_path / "out", log=lambda *a: None, settings=dict(require_c3_targets=True), **kw)
    m = np.zeros((10, 4, 5), bool); m[:5] = True
    y = np.arange(200).reshape(10, 4, 5).astype(np.float32)
    r._c3t[("F1", "departures")] = dict(sha256="x", origins=np.arange(10), y=y.astype(np.int16), shape=m.shape, masks={"full": m.copy()})
    assert r.verify_job_targets("F1", "departures", y, m)["verified"]
    m2 = m.copy(); m2[7, 0, 0] = True
    with pytest.raises(RuntimeError, match="eligible cells differ"):
        r.verify_job_targets("F1", "departures", y, m2)
    y2 = y.copy(); y2[0, 0, 0] += 1
    with pytest.raises(RuntimeError, match="targets differ"):
        r.verify_job_targets("F1", "departures", y2, m)
    r._c3t[("F2", "departures")] = None
    with pytest.raises(RuntimeError, match="not found"):
        r.verify_job_targets("F2", "departures", y, m)


def _fake_units(code, data="synthetic", device="cpu", n=5, cap="reduced", step=0.01, drop=()):
    rows = []
    for mid in C.PRINCIPAL:
        for task in C.TASKS:
            if (mid, task) in drop:
                continue
            rows.append(dict(model=mid, task=task, capacity=cap, n_params=1, micro_batch=4, step_seconds=step, steps_measured=12,
                             holdout_seconds_per_origin=1e-4, predict_seconds_per_origin=1e-4, finite_train_loss=True,
                             finite_holdout_loss=True, finite_predictions=True, status="ok", attempt=0, code_hash=code,
                             data_hash=data, device=device, n_stations=n))
    return pd.DataFrame(rows)


def test_full_gates_profile_compatibility_budget_storage(tmp_path, monkeypatch):
    from src.architectures import runner as RN
    kw = _synthetic_env(tmp_path)
    AP = dict(C.APPROVED_FULL_CONFIG, n_stations=5, profile_code_hash="oldprof")
    S = dict(capacity="reduced", max_epochs=4, patience=2, approved_full=True, approved_config=AP, require_c3_targets=False,
             prior_unledgered_hours=0.0, storage_extra_gb=0.0)
    mk = lambda **x: RN.C5Runner(tmp_path / "out", log=lambda *a: None, settings=dict(S, **x), **kw)
    pu = tmp_path / "out/profile/profile_units.csv"
    r = mk(); pu.parent.mkdir(parents=True, exist_ok=True)
    assert r.check_config()["max_epochs"] == 4
    _fake_units("oldprof").to_csv(pu, index=False)
    monkeypatch.setattr(C, "PROFILE_COMPAT", {"oldprof": "different-perf-hash"})
    with pytest.raises(SystemExit, match="not compatible"):                  # cost-affecting code changed -> reprofile
        r.compatible_profile()
    monkeypatch.setattr(C, "PROFILE_COMPAT", {"oldprof": C.perf_hash()})
    prof, _ = r.compatible_profile(); assert len(prof) == 9
    _fake_units("oldprof", drop=[("A2", "status")]).to_csv(pu, index=False)
    with pytest.raises(SystemExit, match="A2/status"):
        r.compatible_profile()
    _fake_units("oldprof", device="cuda").to_csv(pu, index=False)
    with pytest.raises(SystemExit, match="not compatible"):                  # measured on another device type
        r.compatible_profile()
    _fake_units("otherprof").to_csv(pu, index=False)
    monkeypatch.setattr(C, "PROFILE_COMPAT", {"oldprof": C.perf_hash(), "otherprof": C.perf_hash()})
    with pytest.raises(SystemExit, match="not compatible"):                  # not the approved profile
        r.compatible_profile()
    _fake_units("oldprof").to_csv(pu, index=False)
    g = mk().prepare_full()
    assert g["fits"] and g["pending_jobs"] == 36 and (tmp_path / "out/profile/full_schedule.csv").exists()
    sched = pd.read_csv(tmp_path / "out/profile/full_schedule.csv")
    assert len(sched) == 36 and (sched.typical_hours <= sched.upper_margin_hours).all()
    _fake_units("oldprof", step=50.0).to_csv(pu, index=False)                # schedule exceeds the cap -> no job starts
    with pytest.raises(SystemExit, match="does not fit the cap"):
        mk().prepare_full()
    _fake_units("oldprof").to_csv(pu, index=False)
    monkeypatch.setattr(RN.shutil, "disk_usage", lambda p: type("U", (), dict(free=10 * 2 ** 20))())
    with pytest.raises(SystemExit, match="free space"):
        mk(storage_extra_gb=1.0).prepare_full()


def test_spent_hours_counts_setup_prior_and_sessions(tmp_path):
    from src.architectures.runner import C5Runner
    import time as _t
    kw = _synthetic_env(tmp_path)
    r = C5Runner(tmp_path / "out", log=lambda *a: None, settings=dict(prior_unledgered_hours=0.25), **kw)
    r.ledger["entries"].append(dict(what="old", seconds=3600.0, session="earlier"))
    r.t_session0 = _t.time() - 1800                                         # notebook started 30 min ago (setup included)
    assert r.spent_hours() == pytest.approx(1.0 + 0.5 + 0.25, abs=0.01)
    r.charge("job", 7200.0)                                                  # charged more than the elapsed wall clock
    assert r.spent_hours() == pytest.approx(1.0 + 2.0 + 0.25, abs=0.01)
    r.sync_overhead()
    assert [e for e in r.ledger["entries"] if e["what"] == "session_overhead"][0]["seconds"] == 0.0


def test_real_l4_profile_is_accepted_by_current_code():
    """The 2026-12-26 L4 profile (package v2) must satisfy the full-mode profile gate for the approved configuration."""
    import types
    from src.architectures.runner import C5Runner
    pdir = ROOT / "results/UM-C5"
    if not (pdir / "profile/profile_units.csv").exists():
        pytest.skip("L4 profile results not available locally")
    P = pd.read_csv(pdir / "profile/profile_units.csv")
    o = types.SimpleNamespace(code5=C.code_hash(), S={**C.SETTINGS, "capacity": "reduced", "max_epochs": 4, "patience": 2},
                              out=pdir, data=str(P.data_hash.iloc[0]), dd=types.SimpleNamespace(device=types.SimpleNamespace(type="cuda")),
                              cd=types.SimpleNamespace(N=1200))
    o.models = lambda: list(C.PRINCIPAL)
    o.approved_config = lambda: dict(C.APPROVED_FULL_CONFIG)
    o.PROF_FINITE = C5Runner.PROF_FINITE
    o._profile_ok = lambda row: C5Runner._profile_ok(o, row)
    prof, ph = C5Runner.compatible_profile(o)
    assert len(prof) == 9 and set(prof.capacity) == {"reduced"} and C.PROFILE_COMPAT["f47828f491391f3e"] == ph


def test_report_uncertainty_and_unverified_keys():
    from src.architectures import report as RP
    rng = np.random.default_rng(0)
    stats = {}
    for f in C.FOLDS:
        base = np.zeros((31, 5)); base[:, 0] = 1000
        for mid, err in (("A1", 0.9), ("B09", 1.0)):
            s_ = base.copy(); s_[:, 1] = 1000 * err * (1 + 0.05 * rng.standard_normal(31)); s_[:, 2] = s_[:, 1] * 1.5
            s_[:, 3] = 5000; s_[:, 4] = s_[:, 1]
            for h in C.H:
                stats[("A1" if mid == "A1" else "B09", "departures", f, h)] = s_
    ver = {(m, "departures", f): True for m in ("A1", "B09") for f in C.FOLDS}
    U = []
    cmp_ = RP.comparisons(stats, B=200, verified=ver, uncertainty=U)
    row = cmp_[(cmp_.candidate == "A1") & (cmp_.comparator == "B09") & (cmp_.task == "departures")]
    assert len(row) == 4 and not row.verdict.str.contains("not verified").any()
    U = pd.DataFrame(U)
    assert {"fold F1", "fold F4", "pooled L=7", "pooled L=3", "pooled L=14"} <= set(U.scope)
    assert (U.rel_ci_lo <= U.rel_gain + 1e-9).all() and (U.rel_gain <= U.rel_ci_hi + 1e-9).all()
    ver[("A1", "departures", "F3")] = False
    cmp2 = RP.comparisons(stats, B=200, verified=ver)
    r2 = cmp2[(cmp2.candidate == "A1") & (cmp2.comparator == "B09") & (cmp2.task == "departures")]
    assert r2.verdict.eq("keys not verified (no claim)").all() and not r2.accepted.any()


# ------------------------------------------------------------------ real cache (16-station subset)
SUB = Path(os.environ.get("C4_SUBSET_CACHE", r"private/cache_sub16"))


@pytest.mark.skipif(not SUB.exists(), reason="16-station subset cache not available")
def test_real_cache_checks_on_f1_and_final_f4_boundary(tmp_path):
    from src.architectures.runner import C5Runner
    r = C5Runner(tmp_path / "out", SUB, device="cpu", log=lambda *a: None, settings=dict(evidence_dir=str(ROOT)))
    assert r.dd.T == C.DEV_END == r.folds["F4"]["validation"][1]
    res = r.boundary_checks()
    assert res["all_passed"]
    res = r.c5_checks(n_stations=16)
    assert res["all_passed"] and {x["fold"] for x in res["checks"]} == {"F1", "F4"}
    b, y, m = r.inp("departures")(r.dd.view(r.fold_state(26208)), torch.arange(29184 - 13, 29184), (26208, 29184), 26208)
    t = torch.arange(29184 - 13, 29184)
    for hi, h in enumerate(C.H):                                             # exact boundary: target bin t+h-1 >= 29184 is never eligible
        assert not m[(t + h - 1) >= 29184, hi].any()
    assert m[(t + 11) < 29184, -1].any() and torch.isfinite(b["hb"]).all()


def test_report_gain_requires_identical_evaluation_cells():
    from src.architectures import report as RP
    s = np.ones((31, 5)); s[:, 0] = 100; s[:, 1] = 50
    t = s.copy(); t[:, 1] = 60
    u = t.copy(); u[0, 0] = 101                                              # one day with different coverage
    stats = {("A1", "departures", "F1", 1): s, ("B09", "departures", "F1", 1): t, ("A2", "departures", "F1", 1): u}
    g = RP.per_fold_gain(stats, "A1", "B09", "departures", "mae")
    assert g[0, 0] == pytest.approx(1 / 6) and np.isnan(RP.per_fold_gain(stats, "A2", "A1", "departures", "mae")[0, 0])


def test_accumulation_audit_runs_in_fp32_and_training_keeps_amp(d, monkeypatch):
    """Check 6 must disable autocast (strict FP32 audit, also on CUDA); normal training calls accumulate with AMP enabled."""
    import inspect
    calls = []
    orig = TR._amp
    monkeypatch.setattr(TR, "_amp", lambda dev, enabled=True: (calls.append(enabled), orig(dev, enabled))[1])
    res = CK.run(d, E, VAL, log=lambda *a: None)
    r6 = next(r for r in res if r["check"].startswith("micro-batch accumulation"))
    assert r6["passed"] and "FP32" in r6["check"] and calls and not any(calls)   # every accumulate call in the checks: AMP off
    assert inspect.signature(TR.accumulate).parameters["amp"].default is True
    assert "amp=" not in inspect.getsource(TR.train_phase).split("accumulate(", 1)[1].split(")", 1)[0]   # training: default AMP


def _fake_runner(tmp_path, **S):
    from src.architectures.runner import C5Runner
    from src.contract.populations import Populations
    full = A.synthetic_data(T=2304, N=5)
    cache = _disk_cache(tmp_path / "cache", 5, 24)
    tr = D.truncate(full, 2112)
    folds = {f"F{i + 1}": dict(train=(0, e), validation=(e, e + 48 if i < 3 else 2112)) for i, e in enumerate((1632, 1728, 1824, 2016))}
    kw = dict(device="cpu", cd=tr, pops=Populations(cache, tr), folds=folds, dist_km=np.load(cache / "static/distance_km.npy"),
              adj=np.eye(5, dtype=np.float32), data_hash="synthetic", test=True)
    base = dict(models=("A1", "A2", "A3"), tasks=("departures", "arrivals", "status"), budget_gpu_hours=10.0)
    return lambda **x: C5Runner(tmp_path / "out", log=lambda *a: None, settings=dict(base, **S, **x), **kw)


def test_profile_isolates_failures_never_recommends_incomplete_and_resumes(tmp_path, monkeypatch):
    from src.architectures import runner as RN
    from src.baselines.train import BudgetStop
    calls = []

    def fake(s, mid, task, cfg, ie, E, val, scale=2):
        calls.append((mid, task, cfg["capacity"], scale))
        if (mid, task) == ("A2", "status") and fail["on"]:
            raise RuntimeError("boom")
        if (mid, task) == ("A3", "arrivals") and fail["on"] and scale == 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate")      # OOM -> retried with a smaller inference batch
        if (mid, task) == ("A1", "departures") and fail["on"]:
            raise RuntimeError("CUDA out of memory. Tried to allocate")      # OOM at both batch sizes
        return dict(model=mid, task=task, capacity=cfg["capacity"], n_params=1, micro_batch=4, step_seconds=0.01, steps_measured=2,
                    holdout_seconds_per_origin=1e-4, predict_seconds_per_origin=1e-4, finite_train_loss=True, finite_holdout_loss=True,
                    finite_predictions=True, amp_skipped=0, unit_seconds=0.1, peak_alloc_gb=None, peak_reserved_gb=None)
    fail = dict(on=True)
    monkeypatch.setattr(RN.C5Runner, "_profile_unit", fake)
    mk = _fake_runner(tmp_path)
    s1 = mk().profile()
    st = s1["capacities"]["standard"]
    assert s1["recommended_capacity"] is None and not st["complete"] and not st["fits"]
    assert st["units_ok"] == 7 and set(st["missing"]) == {"A1/departures", "A2/status"}
    assert ("A3", "arrivals", "standard", 1) in calls                        # OOM retry at the smaller inference batch succeeded
    assert not s1["capacities"]["reduced"]["complete"]                       # incomplete standard -> reduced profiled too (same failures)
    units = pd.read_csv(tmp_path / "out/profile/profile_units.csv")
    assert set(units.status) >= {"ok", "oom", "failed"}
    assert "NONE" in (tmp_path / "out/profile/PROFILE_REPORT.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="not compatible/complete"):         # hard stop: incomplete profile never feeds a schedule
        mk(capacity="standard").compatible_profile()
    with pytest.raises(BudgetStop, match="gates"):
        mk(approved_full=True).gate("A1", "arrivals", "F1")                  # no job without the full-mode gates
    fail["on"] = False; calls.clear()
    s2 = mk().profile()                                                      # rerun: only the missing units are profiled
    assert {(m, t) for m, t, c, _ in calls if c == "standard"} == {("A1", "departures"), ("A2", "status")}
    st = s2["capacities"]["standard"]
    assert st["complete"] and st["job_estimates"] == 36 and st["fits"] and s2["recommended_capacity"] == "standard"
    assert len(mk(capacity="standard").compatible_profile()[0]) == 9         # complete: accepted by the full-mode profile gate


def test_profile_budget_counts_spent_time_and_reserve(tmp_path, monkeypatch):
    from src.architectures import runner as RN
    monkeypatch.setattr(RN.C5Runner, "_profile_unit", lambda s, mid, task, cfg, ie, E, val, scale=2: dict(
        model=mid, task=task, capacity=cfg["capacity"], n_params=1, micro_batch=4, step_seconds=1.0, steps_measured=2,
        holdout_seconds_per_origin=1e-3, predict_seconds_per_origin=1e-3, finite_train_loss=True, finite_holdout_loss=True,
        finite_predictions=True, amp_skipped=0, unit_seconds=0.1))
    mk = _fake_runner(tmp_path)
    r = mk(); r.charge("earlier_session", 3600 * 9.0)                       # 9 h already spent
    sm = r.profile()
    st = sm["capacities"]["standard"]
    assert st["complete"] and st["spent_hours"] >= 9.0 and st["remaining_hours"] <= 10.0 - 9.0 - 0.25 + 1e-6
    assert st["fits"] == (st["upper_margin_hours"] <= st["remaining_hours"])
