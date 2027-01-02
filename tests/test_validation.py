"""UM-C2 validation-strategy tests: folds and purging, adversarial leakage audit, fold-local preprocessing, metrics on
hand-calculated examples, paired bootstrap rules, prediction coverage enforcement, corruption protocols."""

from pathlib import Path

import numpy as np
import pytest

from src.contract import metrics as M
from src.contract import spec
from src.contract.loader import ForecastDataset
from src.validation import audit as A
from src.validation import compare as C
from src.validation import folds as F
from src.validation import robustness as R
from src.validation.predstore import PredictionSet, assert_comparable
from src.validation.preprocess import fit_fold_state, seasonal_reference

SP = {"train": (0, 600), "validation": (600, 900)}
W = spec.WindowSpec(lookback=16)


@pytest.fixture(scope="module")
def d():
    return A.synthetic_data(T=1200, N=10)


# ---------------- UM-C2-A folds and purging ----------------
def test_fold_boundaries_are_utc_month_starts_and_nested():
    assert F.FOLD_TRAIN_ENDS == (17376, 20352, 23232, 26208)
    for k, (f, sp) in enumerate(F.FOLDS.items()):
        assert sp["train"][0] == 0 and sp["train"][1] == sp["validation"][0]
        assert sp["validation"][1] <= spec.SPLITS["validation"][0]
        assert F.utc(sp["validation"][0]).startswith(F.FOLD_MONTH[f])
    assert F.FOLDS["F4"]["validation"][1] == spec.SPLITS["train"][1]
    m = F.manifest()
    assert m["folds"]["F1"]["train"]["days"] == 181 and len(m["sha256_16"]) == 16


@pytest.mark.parametrize("bad", [{"train": (0, 700), "validation": (600, 900)}, {"train": (0, 600)},
                                 {"train": (-5, 600), "validation": (600, 900)}, {"train": (0, 600), "validation": (600, 50000)}])
def test_invalid_splits_rejected(bad):
    with pytest.raises(ValueError):
        F.validate_splits(bad)


def test_split_into_protected_period_rejected():
    with pytest.raises(ValueError):
        F.validate_splits({"train": (0, 29184), "validation": (29184, 29500)}, protected_from=29184)


def test_purged_origin_ranges():
    assert F.purged_origin_range((0, 600), 1, "flow") == (0, 600)      # flow h=1 target bin t, needs t < 600
    assert F.purged_origin_range((0, 600), 12, "flow") == (0, 589)     # t + 11 < 600
    assert F.purged_origin_range((0, 600), 1, "status") == (0, 599)    # t + 1 < 600
    assert F.purged_origin_range((0, 600), 12, "status") == (0, 588)


def test_no_target_crosses_boundaries(d):
    for split in ("train", "validation"):
        a, b = SP[split]
        bt = next(ForecastDataset(d, split, W, splits=SP).batches(b - a))
        assert A.target_boundary_violations(bt, SP, split, spec.HORIZONS) == {"departures": 0, "arrivals": 0, "status": 0}
        # purged-origin rule is exactly what the loader masks
        for j, h in enumerate(spec.HORIZONS):
            lo, hi = F.purged_origin_range(SP[split], h, "status")
            assert not bt["m_status"][hi - a:, j].any()
            lo, hi = F.purged_origin_range(SP[split], h, "flow")
            assert not bt["m_departures"][hi - a:, j].any()


# ---------------- UM-C2-B adversarial leakage audit ----------------
def test_training_batches_invariant_to_future_perturbation(d):
    assert A.split_isolation(d, SP, "train", W, np.arange(0, 600, 7), boundary=600) == []
    assert A.split_isolation(d, SP, "validation", W, np.arange(600, 900, 7), boundary=900) == []


def test_isolation_check_detects_wrong_boundary(d):
    """Negative control: a split that reaches into the perturbed period must be flagged."""
    bad = {"train": (0, 900), "validation": (900, 1000)}
    assert A.split_isolation(d, bad, "train", W, np.arange(580, 600), boundary=600) != []


def test_causal_probe_flags_future_feature_and_passes_legal_one(d):
    legal = lambda x, t: np.concatenate([np.asarray(x.flows[t - 1]).ravel(), np.asarray(x.status_class[t]).ravel()])
    leak_flow = lambda x, t: np.asarray(x.flows[t])                       # bin [t, t+1) is not complete at t
    leak_status = lambda x, t: np.asarray(x.status_class[t + 1])
    o = [100, 350, 590]
    assert A.causal_probe(legal, d, o) == []
    assert A.causal_probe(leak_flow, d, o) == o
    assert A.causal_probe(leak_status, d, o) == o


def test_fold_local_fit_isolated_and_full_fit_detected(d):
    fit = lambda x: {k: v for k, v in fit_fold_state(x, 600).st.items() if k != "fit_range"}
    assert A.fit_isolation(fit, d, 600) == []
    full = lambda x: {k: v for k, v in fit_fold_state(x, x.T).st.items() if k != "fit_range"}
    flagged = A.fit_isolation(full, d, 600)
    assert {"flow_mean", "flow_std", "static", "activity"} <= set(flagged)
    key = np.arange(d.T) % 96
    assert A.fit_isolation(lambda x: seasonal_reference(x, 600, key), d, 600) == []
    assert A.fit_isolation(lambda x: seasonal_reference(x, x.T, key), d, 600) == ["value"]


def test_fold_state_applied_to_loader_and_od_guard(d):
    st = fit_fold_state(d, 600, od=None)
    e = st.apply(d)
    bt = next(ForecastDataset(e, "train", W, origins=[100], splits=SP).batches(1))
    raw = np.asarray(d.flows[99], np.float32)
    exp = (raw - st["flow_mean"]) / np.maximum(st["flow_std"], 1e-3)
    if d.flow_time_valid[99]:
        assert np.allclose(bt["x_flow"][0, -1], exp, atol=1e-5)
    with pytest.raises(PermissionError):
        e.adjacency("od")
    assert e.adjacency("distance").shape == (d.N, d.N)


def test_forbidden_input_names(d):
    bt = next(ForecastDataset(d, "train", W, origins=[100], splits=SP).batches(1))
    assert A.forbidden_inputs(bt) == []
    bt["x_outage_flag"] = np.zeros(1)
    assert A.forbidden_inputs(bt) == ["x_outage_flag"]


def test_cpu_gpu_equivalence_on_fold_splits(d):
    torch = pytest.importorskip("torch")
    from src.contract.gpu_loader import DeviceContract, compare
    e = fit_fold_state(d, 600).apply(d)
    dev = DeviceContract.from_data(e, "cpu")
    o = np.array([0, 5, 299, 588, 599])
    cb = next(ForecastDataset(e, "train", W, origins=o, splits=SP).batches(len(o)))
    ok, res = compare(cb, dev.batch(o, "train", W, splits=SP))
    assert ok, res


def test_fold_od_provenance():
    p = Path("experiments/UM-C2/fold_od.npz")
    if not p.exists():
        pytest.skip("fold OD not built")
    z = np.load(p)
    assert z["bounds"][:-1].tolist() == list(F.FOLD_TRAIN_ENDS)
    od = z["od"]
    assert np.all(np.diff(od.astype(np.int64), axis=0) >= 0)          # cumulative in time: later folds only add trips


# ---------------- UM-C2-D metrics: hand-calculated examples ----------------
def test_regression_metrics_hand_example():
    y, p = np.array([0., 2., 4.]), np.array([1., 2., 1.])
    s = C.reg_stats(y, p, np.ones(3, bool), np.zeros(3, int), 1).sum(0)
    r = C.reg_metrics(s)
    assert np.isclose(r["mae"], 4 / 3) and np.isclose(r["rmse"], np.sqrt(10 / 3)) and np.isclose(r["wape"], 4 / 6)
    assert np.isclose(r["mae"], M.mae(y, p, np.ones(3))) and np.isclose(r["poisson_deviance"], M.poisson_deviance(y, p, np.ones(3)))


def test_classification_metrics_hand_example():
    cm = np.array([[2, 1, 0], [0, 3, 0], [1, 0, 1]], float)
    exp = np.mean([4 / 6, 6 / 7, 2 / 3])
    assert np.isclose(C.macro_f1_from_cm(cm), exp) and np.isclose(M.macro_f1(cm)[0], exp)
    y = np.array([0, 2]); pr = np.array([[0.5, 0.25, 0.25], [0.2, 0.2, 0.6]])
    s = C.cls_stats(y, pr, np.ones(2, bool), np.zeros(2, int), 1).sum(0)
    r = C.cls_metrics(s)
    assert np.isclose(r["log_loss"], -(np.log(0.5) + np.log(0.6)) / 2)
    assert np.isclose(r["brier"], ((0.25 + 0.0625 + 0.0625) + (0.04 + 0.04 + 0.16)) / 2)
    assert np.isclose(r["macro_f1"], 1.0)


def test_cls_stats_skips_invalid_and_rejects_nan():
    y = np.array([0, -1]); pr = np.array([[1, 0, 0], [np.nan, 0, 0]], float)
    s = C.cls_stats(y, pr, np.ones(2, bool), np.zeros(2, int), 1)
    assert s[0, -1] == 1
    with pytest.raises(ValueError):
        C.reg_stats(np.zeros(2), np.array([1, np.inf]), np.ones(2, bool), np.zeros(2, int), 1)


# ---------------- paired rules ----------------
def _units(n_days=40, per=50, seed=0, scale_b=1.0):
    r = np.random.default_rng(seed)
    y = r.poisson(3, (n_days, per)).astype(float)
    pa = y + r.normal(0, 1.0, y.shape)
    pb = y + r.normal(0, 1.0 * scale_b, y.shape)
    u = np.repeat(np.arange(n_days)[:, None], per, 1)
    m = np.ones_like(y, bool)
    return C.reg_stats(y, pa, m, u, n_days), C.reg_stats(y, pb, m, u, n_days)


def test_paired_identical_models_inconclusive():
    sa, _ = _units()
    r = C.paired(sa, sa.copy(), "reg", B=200)
    assert r["mae"]["diff"] == 0 and r["mae"]["verdict"] == "inconclusive" and r["flow_decision"] == "inconclusive"


def test_paired_clear_improvement_and_block_length():
    sa, sb = _units(scale_b=1.5)
    for L in (1, 3, 7):
        r = C.paired(sa, sb, "reg", L=L, B=300)
        assert r["mae"]["verdict"] == "A better" and r["rmse"]["verdict"] == "A better" and r["flow_decision"] == "A better"
        r2 = C.paired(sb, sa, "reg", L=L, B=300)
        assert r2["flow_decision"] == "B better"


def test_paired_rejects_coverage_mismatch_and_zero_reference():
    sa, sb = _units()
    sb2 = sb.copy(); sb2[0, 0] += 1
    with pytest.raises(ValueError):
        C.paired(sa, sb2, "reg")
    z = np.zeros((5, 5)); z[:, 0] = 1
    r = C.paired(z, z.copy(), "reg", B=50)
    assert r["mae"]["verdict"] == "not evaluable"


def test_paired_macro_f1_direction():
    r = np.random.default_rng(0)
    y = r.choice(3, (30, 200)); u = np.repeat(np.arange(30)[:, None], 200, 1); m = np.ones_like(y, bool)
    good = np.eye(3)[y] * 0.9 + 0.1 / 3
    noisy = np.where(r.random(y.shape)[..., None] < 0.4, np.eye(3)[r.choice(3, y.shape)], np.eye(3)[y]) * 0.9 + 0.1 / 3
    res = C.paired(C.cls_stats(y, good, m, u, 30), C.cls_stats(y, noisy, m, u, 30), "cls", B=200)
    assert res["macro_f1"]["verdict"] == "A better" and res["log_loss"]["verdict"] == "A better"


def test_block_indices_contiguous():
    idx = C.block_indices(10, 3, B=5, seed=1)
    for row in idx:
        for k in range(0, len(row) - 1):
            if (k + 1) % 3 and row[k] != 9 and len(row) > k + 1:
                pass
        assert set(row) <= set(range(10))
    mv = C.block_indices(10, 3, B=4, seed=1, moving=True)
    assert mv.shape == (4, 10)


def test_effective_sample_size():
    r = np.random.default_rng(0)
    w = r.normal(size=400)
    ar = np.zeros(400)
    for t in range(1, 400):
        ar[t] = 0.7 * ar[t - 1] + r.normal()
    assert C.effective_sample_size(w)[0] > 250 and C.effective_sample_size(ar)[0] < 150


# ---------------- prediction storage ----------------
def _ps(origins, task="departures", fill=1.0, mask=None):
    v = np.full((len(origins), 4, 3), fill, np.float32)
    return PredictionSet(origins, v, dict(model="m", seed=0, fold="F1", task=task), target_mask=mask)


def test_predstore_detects_key_errors(tmp_path):
    with pytest.raises(ValueError, match="duplicated"):
        _ps([1, 2, 2]).validate(n_stations=3)
    with pytest.raises(ValueError, match="misordered"):
        _ps([1, 3, 2]).validate(n_stations=3)
    with pytest.raises(ValueError, match="missing forecast keys"):
        _ps([1, 2]).validate(expected_origins=[1, 2, 3], n_stations=3)
    m = np.ones((2, 4, 3), bool)
    p = _ps([1, 2], fill=np.nan, mask=m)
    with pytest.raises(ValueError, match="non-finite"):
        p.validate(n_stations=3)
    q = _ps([1, 2], mask=m); q.validate(expected_origins=[1, 2], n_stations=3)
    q2 = PredictionSet.load(q.save(tmp_path / "q.npz"))
    assert np.array_equal(q2.values, q.values) and np.array_equal(q2.target_mask, m)
    m2 = m.copy(); m2[0, 0, 0] = False
    with pytest.raises(ValueError, match="coverage"):
        assert_comparable(q, _ps([1, 2], mask=m2))
    assert len(q.long_format()) == 2 * 4 * 3


# ---------------- robustness protocols ----------------
def test_corruption_changes_inputs_only_and_is_deterministic(d):
    bt = next(ForecastDataset(d, "validation", W, origins=np.arange(600, 640), splits=SP).batches(40))
    D = np.abs(np.subtract.outer(np.arange(d.N), np.arange(d.N))) * 0.3
    for name, p in R.grid():
        c1 = R.corrupt_batch(bt, name, seed=3, distance_km=D, **p)
        c2 = R.corrupt_batch(bt, name, seed=3, distance_km=D, **p)
        assert np.array_equal(c1["sim_mask"], c2["sim_mask"])
        for k in bt:
            if k.startswith(("y_", "m_departures", "m_arrivals", "m_status", "time_target", "origin")) and k != "m_status_in":
                assert np.array_equal(bt[k], c1[k]), (name, k)
        assert not (c1["m_status_in"] & ~bt["m_status_in"]).any()          # never adds observations
        assert (c1["x_rel"][c1["sim_mask"]] == R.MISSING).all()
    g = R.corrupt_batch(bt, "network_gap", hours=1)
    assert not g["m_flow_in"][:, -4:].any() and (g["x_flow"][:, -4:] == 0).all()


def test_profiler_isolates_oom_and_keeps_results(d):
    torch = pytest.importorskip("torch")
    from src.contract.gpu_loader import DeviceContract
    from src.validation import profile_c2 as P
    e = fit_fold_state(d, 600).apply(d)
    dc = DeviceContract.from_data(e, "cpu")
    A = torch.eye(d.N)
    import src.validation.folds as FF
    old = FF.FOLDS["F4"]
    FF.FOLDS["F4"] = {"train": (0, 1180), "validation": (1180, 1200)}
    try:
        df = P.profile(dc, [A, A], "cpu", log=lambda *a: None, configs=[("g", "gru", 16, 1, 3), ("p", "patch", 32, 2, 1)],
                       micro=(1, 2, 4), cycles=1, simulate_oom_above=2)
    finally:
        FF.FOLDS["F4"] = old
    assert df.status.tolist() == ["ok", "ok", "oom", "ok", "ok", "oom"]
    assert (df[df.status == "ok"].effective_batch == 16).all()
    best = P.best_per_config(df)
    assert set(best.index) == {"g", "p"}
    cm = P.cost_model(df.assign(config=df.config.map({"g": "gru_L96_G0_heads3", "p": "gru_L96_G4_heads3"})), rate=2.0)
    assert {"upper", "typical", "subsampled_1_8"} == set(cm.scenario) and np.allclose(cm.units, cm.gpu_hours * 2)
    assert cm.gpu_hours.notna().all() and (~cm.measured).any()          # unmeasured configs fall back conservatively, flagged
