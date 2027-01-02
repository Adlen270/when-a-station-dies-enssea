"""UM-C3 baseline-portfolio tests (synthetic data, CPU): contract checks on the actual training path incl. a planted leak,
loss conventions and micro-batch invariance, naive indexing/fallbacks, GLM convergence, node independence vs graph messages,
coverage gate, OOF storage round trip, checkpoint resume equivalence, budget gating, comparison rules (Holm, bootstrap)."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.baselines import checks, glm, naive, nets, report, store  # noqa: E402
from src.baselines import config as C  # noqa: E402
from src.baselines import data as D  # noqa: E402
from src.baselines.train import BudgetStop, masked_loss, train_phase  # noqa: E402
from src.contract import metrics as M  # noqa: E402
from src.validation import audit as A  # noqa: E402
from src.validation.preprocess import fit_fold_state  # noqa: E402

E, VAL = 1800, (1800, 1900)


@pytest.fixture(scope="module")
def d():
    torch.set_num_threads(2)
    return A.synthetic_data(T=2100, N=6)


@pytest.fixture(scope="module")
def v(d):
    dd = D.DevData(d, "cpu")
    return dd, dd.view(fit_fold_state(d, E))


def test_contract_checks_pass_on_training_path(d):
    res = checks.run(d, E, VAL, "cpu", lookback=16, log=lambda *a: None)
    assert all(r["passed"] for r in res), [r for r in res if not r["passed"]]
    assert len(res) >= 11


def test_planted_leak_in_feature_path_is_caught(d, monkeypatch):
    real = D.tab_features

    def leaky(vv, t, h, task):
        out = real(vv, t, h, task).clone()
        out[..., 0] = vv.t["flows"][t + h - 1 + D.P0][..., 0].float()          # target bin leaks into feature 0
        return out
    monkeypatch.setattr(checks, "tab_features", leaky)
    res = {r["check"]: r["passed"] for r in checks.run(d, E, VAL, "cpu", lookback=16, log=lambda *a: None)}
    assert res["inputs/features/naive predictions invariant to future rows"] is False


def test_negative_anchor_indices_never_wrap(d, v):
    _, vv = v
    t = torch.arange(0, 40)
    for h in C.H:
        f = D.tab_features(vv, t, h, "departures")
        i = D.TAB_NAMES.index("week4_valid_frac")
        assert torch.all(f[:, :, i] == 0)                                      # no week -1..-4 history exists at t < 672


def test_masked_loss_microbatch_invariance():
    torch.manual_seed(0)
    out = torch.randn(8, 5, C.NH, 1, requires_grad=True)
    y = torch.poisson(torch.full((8, C.NH, 5), 2.0)); m = torch.rand(8, C.NH, 5) > 0.3
    full = masked_loss(out, y, m, "departures")
    cnt = m.sum((0, 2)).float()
    parts = sum(masked_loss(out[i:i + 2], y[i:i + 2], m[i:i + 2], "departures", cnt) for i in range(0, 8, 2))
    assert torch.allclose(full, parts, atol=1e-6)
    g1 = torch.autograd.grad(full, out)[0]; g2 = torch.autograd.grad(parts, out)[0]
    assert torch.allclose(g1, g2, atol=1e-7)
    m0 = torch.zeros_like(m)
    assert float(masked_loss(out, y, m0, "departures")) == 0.0                 # zero-valid case explicit, no NaN


def test_naive_indexing_and_fallbacks(d, v):
    dd, vv = v
    prof = naive.fit_profile(vv, dd.key, E)
    t = torch.arange(VAL[0], VAL[0] + 10)
    p3, fb3 = naive.predict("B03", vv, dd.key, prof, t, "departures")
    for hi, h in enumerate(C.H):
        k = t + h - 1 - 96
        ok = torch.as_tensor(d.flow_time_valid[k.numpy()])
        want = torch.as_tensor(np.asarray(d.flows)[k.numpy(), :, 0]).float()
        assert torch.equal(p3[ok, hi], want[ok]) and bool(fb3[~ok, hi].all())
    p2, fb2 = naive.predict("B02", vv, dd.key, prof, t, "status")
    c = np.asarray(d.status_class)[t.numpy()]; rel = np.asarray(d.reliability)[t.numpy()]
    ok = (c >= 0) & ((rel & 1) == 0)
    assert np.array_equal(p2[:, 0].argmax(-1).numpy()[ok], c[ok]) and np.array_equal(fb2[:, 0].numpy(), ~ok)
    assert torch.allclose(p2.sum(-1), torch.ones(()))
    assert float(p2.min()) >= C.EPS_P / 2                                      # clipped deterministic probabilities
    p1, _ = naive.predict("B01", vv, dd.key, prof, t, "status")
    assert int(p1.argmax(-1).unique().item()) == prof["majority"]


def test_profile_uses_only_training_rows_and_falls_back(d, v):
    dd, vv = v
    prof = naive.fit_profile(vv, dd.key, 200)                                  # ~2 days: many day-type keys unseen
    assert prof["stats"]["flow_keys_without_data"] > 0
    assert torch.isfinite(prof["flow"]).all() and torch.allclose(prof["status"].sum(-1), torch.ones(()), atol=1e-5)


def test_glm_objective_decreases_and_predicts_valid(d, v):
    _, vv = v
    m = glm.fit(vv, "departures", E, C.model_config("B06"), log=lambda *a: None, chunk=128)
    for md in m["models"]:
        o = np.asarray(md["objective"])
        assert np.all(np.diff(o) <= 1e-6 * np.abs(o[:-1])) or len(o) < 3
    p = glm.predict(m, vv, torch.arange(*VAL), "departures")
    assert p.shape == (100, C.NH, 6) and bool((p > 0).all())
    ms = glm.fit(vv, "status", E, dict(C.model_config("B06"), max_iter=6), log=lambda *a: None, chunk=128, horizons=(1,))
    ps = glm.predict(dict(ms, models=[ms["models"][0]] * 4), vv, torch.arange(*VAL), "status")
    assert torch.allclose(ps.sum(-1), torch.ones(()), atol=1e-5)


def test_node_independence_and_graph_messages(d):
    N, L = 6, 96
    torch.manual_seed(0)
    x = torch.randn(1, N, L, D.N_X); ctx = torch.randn(1, N, D.N_CTX)
    x2 = x.clone(); x2[0, 0] += 1.0                                            # change station 0's history only
    adj = np.ones((N, N)) - np.eye(N); adj /= adj.sum(1, keepdims=True)
    graph = nets.sparse_neighbours(adj)
    for mid in ("B08", "B09", "B10", "B11", "B12N", "B12"):
        cfg = dict(C.model_config(mid))
        if mid == "B11":
            x_, x2_ = torch.randn(1, N, 672, D.N_X), None
            x2_ = x_.clone(); x2_[0, 0] += 1.0
        else:
            x_, x2_ = x, x2
        net = nets.build(cfg, "departures", graph=graph).eval()
        with torch.no_grad():
            o1, o2 = net(x_, ctx), net(x2_, ctx)
        others_same = torch.allclose(o1[0, 1:], o2[0, 1:])
        assert others_same == (mid != "B12"), mid                              # only B12 exchanges information across stations
    assert nets.n_params(nets.build(C.model_config("B12"), "status", graph=graph)) == nets.n_params(nets.build(C.model_config("B12N"), "status"))


def test_coverage_gate_rejects_mismatch():
    from src.baselines.evaluate import check_coverage

    class Ctx:
        origins = np.arange(3)
        masks = {"full": np.ones((3, 4, 2), bool)}
    m = np.ones((3, 4, 2), bool)
    check_coverage(Ctx, m, 3)
    m[0, 0, 0] = False
    with pytest.raises(ValueError):
        check_coverage(Ctx, m, 3)


def test_exact_ap_matches_reference_with_ties():
    from src.baselines.evaluate import ap_exact
    r = np.random.default_rng(0)
    y = r.random(300) < 0.2; s = np.round(r.random(300), 1)                   # heavy ties
    assert abs(ap_exact(y, s) - M.average_precision(y, s)) < 1e-12


def test_oof_store_roundtrip(tmp_path):
    o = np.arange(100, 110); y = np.random.default_rng(0).integers(-1, 3, (10, C.NH, 4))
    masks = {"full": y >= 0, "operational": (y >= 0) & (np.arange(4) > 0)}
    store.save_targets(tmp_path, "F1", "status", o, y, masks)
    p = np.random.default_rng(1).dirichlet(np.ones(3), (10, C.NH, 4)).astype(np.float32)
    pp = store.save_oof(tmp_path, "B09", "F1", "status", 0, o, p, dict(model="B09", task="status", fold="F1", seed=0))
    row = store.append_manifest(tmp_path, pp, dict(model="B09"))
    z = store.load_oof(tmp_path, "B09", "F1", "status")
    assert np.array_equal(z["y"], y) and np.array_equal(z["masks"]["operational"], masks["operational"])
    assert np.abs(z["values"] - p).max() < 1e-3 and len(row["sha256"]) == 64


def test_training_resume_equals_uninterrupted(d, v, tmp_path):
    _, vv = v
    cfg = dict(C.model_config("B09"), lookback=16)
    make = lambda: nets.build(cfg, "departures")
    org = np.arange(300, 364)
    m1, h1, _ = train_phase(make, vv, "departures", cfg, (0, 400), 2, 0, 4, tmp_path / "a", "refit", log=lambda *a: None, origins=org)
    train_phase(make, vv, "departures", cfg, (0, 400), 1, 0, 4, tmp_path / "b", "refit", log=lambda *a: None, origins=org)
    m2, h2, _ = train_phase(make, vv, "departures", cfg, (0, 400), 2, 0, 4, tmp_path / "b", "refit", log=lambda *a: None, origins=org)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))
    assert len(h2) == 2


def test_microbatch_size_does_not_change_training(d, v, tmp_path):
    _, vv = v
    cfg = dict(C.model_config("B09"), lookback=16)
    make = lambda: nets.build(cfg, "status")
    org = np.arange(500, 532)
    a, _, _ = train_phase(make, vv, "status", cfg, (0, 600), 1, 0, 2, tmp_path / "a", "refit", log=lambda *a: None, origins=org)
    b, _, _ = train_phase(make, vv, "status", cfg, (0, 600), 1, 0, 8, tmp_path / "b", "refit", log=lambda *a: None, origins=org)
    assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_budget_stop_inside_training(d, v, tmp_path):
    _, vv = v
    cfg = dict(C.model_config("B09"), lookback=16)

    def check():
        raise BudgetStop("cap")
    with pytest.raises(BudgetStop):
        train_phase(lambda: nets.build(cfg, "departures"), vv, "departures", cfg, (0, 400), 3, 0, 4, tmp_path, "inner",
                    log=lambda *a: None, holdout=(400, 450), patience=2, check=check, origins=np.arange(300, 332))
    assert (tmp_path / "inner_last.pt").exists()                               # progress persisted before stopping


def test_holm_and_bootstrap_decisions():
    assert np.allclose(report.holm([0.01, 0.04, 0.03, 0.2]), [0.04, 0.09, 0.09, 0.2])
    r = np.random.default_rng(0)
    n = 60
    base = np.column_stack([np.full(n, 100.0), r.uniform(90, 110, n), r.uniform(200, 260, n), np.full(n, 120.0), r.uniform(80, 100, n)])
    same = report.boot_compare(base, base, "reg", 7)
    assert same["mae"][0] == 0 and same["mae"][3] == 1.0
    better = base.copy(); better[:, 1] *= 0.8; better[:, 2] *= 0.7
    res = report.boot_compare(better, base, "reg", 7)
    assert res["mae"][2] < 0 and res["rmse"][2] < 0
    with pytest.raises(ValueError):
        report.boot_compare(base[:, :], np.column_stack([base[:, 0] + 1, base[:, 1:]]), "reg", 7)


def test_registry_is_complete_and_keys_change_with_inputs():
    assert [m for m in C.MODELS if m != "B12N"] == [f"B{k:02d}" for k in range(1, 13)]
    assert set(C.ORDER) == set(C.MODELS)
    cfg = C.model_config("B09")
    k = C.job_key(cfg, "status", "F1", 0, "c", "d", "s")
    assert k != C.job_key(cfg, "status", "F1", 1, "c", "d", "s") and k != C.job_key(cfg, "status", "F1", 0, "c2", "d", "s")
    assert C.TRAIN["effective_batch"] == 16 and C.INNER_STEPS == 1344


# ---------------------------------------------------------------- review items (UM-C3 conditional approval)
def test_accumulate_equals_single_pass_gradient(d, v):
    from src.baselines.train import accumulate
    _, vv = v
    cfg = dict(C.model_config("B09"), lookback=16)
    ob = torch.tensor([300, 1201, 77, 1500, 900, 1650, 410, 1333])
    g = {}
    for mb in (1, 3, 8):
        torch.manual_seed(0); mdl = nets.build(cfg, "departures")
        accumulate(mdl, vv, "departures", 16, (0, E), ob, mb)
        g[mb] = torch.cat([p.grad.flatten() for p in mdl.parameters()])
    torch.manual_seed(0); mdl = nets.build(cfg, "departures")
    x, ctx, y, m = D.neural_inputs(vv, ob, 16, (0, E), "departures")
    masked_loss(mdl(x, ctx), y, m, "departures").backward()                    # one pass, counts from the batch itself
    ref = torch.cat([p.grad.flatten() for p in mdl.parameters()])
    for k in g:
        assert float((g[k] - ref).norm() / ref.norm()) < 1e-5


def test_tab_anchor_guard_and_offsets():
    assert D.assert_tab_causal()
    for h in C.H:
        flow, status = D.tab_source_offsets(h)
        assert max(max(x) for x in flow.values()) <= -1 and max(max(x) for x in status.values()) <= 0
    with pytest.raises(AssertionError):
        D.assert_tab_causal((97,))


def test_availability_ignores_future_target_validity(d, v):
    dd, vv = v
    st = fit_fold_state(d, E)
    t0 = VAL[0] + 9
    e = A.perturb_after(d, flow_from=t0, inst_from=d.T, arrays=("flow_time_valid",))
    ve = D.DevData(e, "cpu").view(st)
    o = torch.tensor([t0])
    a, b = D.neural_inputs(vv, o, 16, VAL, "departures"), D.neural_inputs(ve, o, 16, VAL, "departures")
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert not torch.equal(a[3], b[3])                                         # the perturbation does reach the target mask


def test_numerical_guards_fail_closed():
    from src.baselines import monitor
    m = np.ones((2, 4, 3), bool); m[0, 0, 0] = False
    p = np.full((2, 4, 3), 0.5, np.float32)
    assert monitor.check_predictions(p, m, "departures")["invalid_in_mask"] == 0
    q = p.copy(); q[0, 0, 0] = np.nan
    assert monitor.check_predictions(q, m, "departures")["invalid_outside_mask"] == 1
    q[1, 1, 1] = 0.0
    with pytest.raises(monitor.NumericalError):
        monitor.check_predictions(q, m, "departures")
    s = np.full((2, 4, 3, 3), 1 / 3, np.float32)
    assert monitor.check_predictions(s, m, "status")["invalid_in_mask"] == 0
    s[1, 0, 0] = [0.7, 0.7, -0.4]
    with pytest.raises(monitor.NumericalError):
        monitor.check_predictions(s, m, "status")


def test_masked_loss_float32_under_half_inputs():
    o = torch.randn(2, 3, C.NH, 1).half()
    y = torch.randint(0, 4, (2, C.NH, 3)).float(); m = torch.ones(2, C.NH, 3, dtype=torch.bool)
    l16 = masked_loss(o, y, m, "departures"); l32 = masked_loss(o.float(), y, m, "departures")
    assert l16.dtype == torch.float32 and torch.allclose(l16, l32)


def test_quant_audit_detects_effects_and_storage():
    from src.baselines import quant
    rng = np.random.default_rng(0)
    n, N = 4 * 96, 5
    y = rng.poisson(1.0, (n, C.NH, N)).astype(np.float32); m = np.ones_like(y, bool)
    p = (rng.gamma(2, 0.5, y.shape) + 1e-6).astype(np.float32)
    rows, summ = quant.job_audit(p, y, m, "departures")
    assert summ["max_metric_reldiff"] < 1e-3 and len(rows) == C.NH
    ys = rng.integers(0, 3, (n, C.NH, N)); ps = rng.dirichlet([1, 1, 1], (n, C.NH, N)).astype(np.float32)
    ps[0, 0, 0] = [1 - 2e-7, 1e-7, 1e-7]
    rows, summ = quant.job_audit(ps, ys, m, "status")
    assert "argmax_changed" in summ
    unit = np.arange(n) // 96
    r1, r2, r3 = quant.cross_audit({"A": p, "B": p * 1.1}, y, m, unit, 4, "departures")
    assert all(r["identical"] for r in r1) and all(r["same_decision"] for r in r3) and len(r2) == C.NH
    assert quant.storage_bytes(p, "float16") < quant.storage_bytes(p, "float32")


def test_bootstrap_block_counts():
    from src.validation import folds as FF
    bb = report.bootstrap_blocks(FF.FOLDS, ("F1", "F2", "F3", "F4"))
    pooled = bb[bb.scope.str.startswith("pooled")].set_index("task")
    assert pooled.loc["departures", "n_blocks"] == int(np.ceil(pooled.loc["departures", "days"] / 7))
    assert pooled.loc["status", "n_blocks"] == int(np.ceil(pooled.loc["status", "days"] / 3))


# ---------------------------------------------------------------- UM-C3-package-3: real-data IndexError regression
def _disk_pops_cache(tmp_path, N, days, seed=0):
    """Minimal on-disk retro/static files so Populations is built by its PRODUCTION constructor (cache length = days*96)."""
    r = np.random.default_rng(seed)
    (tmp_path / "retro").mkdir(parents=True, exist_ok=True); (tmp_path / "static").mkdir(parents=True, exist_ok=True)
    np.save(tmp_path / "retro/service_oos_day.npy", r.random((N, days)) < 0.03)
    pd.DataFrame(dict(station_id=["a", "b"], start="", reopening="", tier=["confirmed", "candidate_only"], validation_result="",
                      duration_min=1.0, node_index=[0, 1], start_idx=[100.5, days * 96 - 40.2], end_idx=[180.0, np.nan])
                 ).to_csv(tmp_path / "retro/outage_intervals.csv", index=False)
    xy = r.random((N, 2)) * 3
    np.save(tmp_path / "static/distance_km.npy", np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)).astype(np.float32))
    return tmp_path


def test_populations_on_truncated_data_reproduces_and_fixes_index_error(tmp_path):
    """Exact real-data failure: Populations(cache, data) with data truncated below the cache length and an evaluation window
    ending at the truncation boundary indexed row T (IndexError 'index 29184 ... size 29184' at full scale)."""
    from src.contract.populations import Populations
    full = A.synthetic_data(T=2304, N=6)                                         # cache length 24 days = 2304 steps
    cache = _disk_pops_cache(tmp_path, 6, 24)
    end = 2112                                                                   # truncation boundary (plays DEV_END)
    tr = D.truncate(full, end)
    pops_tr = Populations(cache, tr)
    a = end - 192
    for task in C.TASKS:
        m_tr = pops_tr.masks("validation", task, origins=np.arange(a, end), splits={"train": (0, a), "validation": (a, end)})
        m_full = Populations(cache, full).masks("validation", task, origins=np.arange(a, end), splits={"train": (0, a), "validation": (a, end)})
        for k in m_full:                                                         # truncation changes no eligible cell
            assert np.array_equal(m_tr[k], m_full[k]), (task, k)
        H = np.asarray(C.H)
        last = np.arange(a, end)[:, None] + (H if task == "status" else H - 1)
        assert not m_tr["full"][last >= end].any()                              # targets past the window are never eligible
    assert pops_tr.T == tr.T == end


def test_runner_boundary_checks_on_window_ending_at_array_end(tmp_path):
    """Runner built like production (Populations from the on-disk cache, data truncated below the cache length) with a fold
    whose evaluation window ends exactly at the array end: boundary checks, eval contexts and a naive job must all pass."""
    from src.baselines.runner import Runner
    from src.contract.populations import Populations
    full = A.synthetic_data(T=2304, N=6)
    cache = _disk_pops_cache(tmp_path / "cache", 6, 24)
    end = 2112
    tr = D.truncate(full, end)
    folds = {f"F{i + 1}": dict(train=(0, e), validation=(e, e + 96 if i < 3 else end)) for i, e in enumerate((1632, 1728, 1824, 2016))}
    r = Runner(tmp_path / "out", device="cpu", cd=tr, pops=Populations(cache, tr), folds=folds, dist_km=np.load(cache / "static/distance_km.npy"),
               adj=np.eye(6, dtype=np.float32), data_hash="synthetic", test=True, settings=dict(models=["B01", "B02"]))
    res = r.boundary_checks()
    assert res["all_passed"] and res["rows"] == 4 * 3 * 4 * 4
    bc = pd.read_csv(tmp_path / "out/preflight/boundary_checks.csv")
    ev = bc[(bc.fold == "F4") & (bc.window == "eval")]
    assert (ev.end == end).all() and (ev.last_eligible_origin.dropna() <= ev.bound[ev.last_eligible_origin.notna()]).all()
    for task in C.TASKS:
        assert r.run_job("B02", task, "F4", 0, gate=False) == "done"


def test_runner_rejects_population_axis_mismatch(tmp_path):
    from src.baselines.runner import Runner
    from src.contract.populations import Populations
    full = A.synthetic_data(T=2304, N=6)
    cache = _disk_pops_cache(tmp_path / "cache", 6, 24)
    p = Populations(cache, full)                                                 # built on the untruncated data
    with pytest.raises(SystemExit):
        Runner(tmp_path / "out", device="cpu", cd=D.truncate(full, 2112), pops=p, folds={"F1": dict(train=(0, 1900), validation=(1900, 2000))},
               dist_km=np.load(cache / "static/distance_km.npy"), adj=np.eye(6, dtype=np.float32), data_hash="s", test=True)
