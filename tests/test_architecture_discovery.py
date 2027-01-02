"""UM-C4.6 architecture-discovery tests (targeted regression tests, not an end-to-end rehearsal).

Synthetic (always run): residual maturity (features at t use only residual bins <= t-1; future invariance), nested window
fallback, neighbour aggregation over neighbours with history only, exact convex blend, planted gate specialisation, identical
deterministic stratified fit cells, acceptance rule (MAE AND RMSE / macro-F1 + probability metrics, folds, support), Holm
families that can be passed at B=1000, secondary-finding rule, budget / profiling stop / failure handling, report and exact
matrix mapping, frozen C3 / C3B / C4 / C4.5 code hashes, temporal-source causality.
Real-cache (need $C4_SUBSET_CACHE; 16 real stations, 4-fold fixture with B02/B05/B09 OOF): real fold boundaries (preflight),
B maturity on real months against a brute-force recomputation, A uses earlier folds only and never evaluates F1, missing
artifacts are recorded, masks define the common population.
"""

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
os.environ.setdefault("C1_ALLOW_CPU", "1")

from src.architecture_discovery import common as CM, config as C, fusion as FU, report as RP, residual as RS  # noqa: E402
from src.architecture_discovery import runner as RN, temporal as TP  # noqa: E402
from src.conditional import stats as ST  # noqa: E402
from src.diagnostics import artifacts as AR, runner as DR  # noqa: E402

SUB = os.environ.get("C4_SUBSET_CACHE", "")
needs_cache = pytest.mark.skipif(not (SUB and Path(SUB, "manifest.json").exists()), reason="needs $C4_SUBSET_CACHE")


# ------------------------------------------------------------------ B: residual maturity
def _brute(R1, A1, t, i, windows=(1, 4, 12)):
    out, prev = {}, None
    for w in sorted(windows, reverse=True):
        rows = [b for b in range(t - w, t) if A1[b, i]]
        m = np.mean([R1[b, i] for b in rows]) if rows else np.nan
        if not rows and prev is not None:
            m = prev
        out[w] = m; prev = m
    return [out[w] for w in windows] + [A1[t - 12:t, i].mean()]


def test_matured_windows_use_only_earlier_bins_and_are_future_invariant():
    g = np.random.default_rng(0)
    T, N = 60, 5
    R1 = g.normal(size=(T, N)).astype(np.float32); A1 = g.random((T, N)) < 0.6
    X = RS.matured_windows(torch.as_tensor(R1), torch.as_tensor(A1)).numpy()
    assert np.isnan(X[:12]).all()                                                     # insufficient history -> excluded, not imputed
    for t in (12, 13, 30, 59):
        for i in range(N):
            np.testing.assert_allclose(np.nan_to_num(X[t, i], nan=-9), np.nan_to_num(_brute(R1, A1, t, i), nan=-9), rtol=1e-5, atol=1e-5)
    t = 30                                                                            # perturb the current bin and the future
    R2, A2 = R1.copy(), A1.copy()
    R2[t:] = 1e6; A2[t:] = True
    X2 = RS.matured_windows(torch.as_tensor(R2), torch.as_tensor(A2)).numpy()
    np.testing.assert_array_equal(np.nan_to_num(X[:t + 1], nan=-9), np.nan_to_num(X2[:t + 1], nan=-9))
    assert not np.allclose(np.nan_to_num(X[t + 1]), np.nan_to_num(X2[t + 1]))        # bin t matures at t + 1


def test_neighbour_block_uses_only_neighbours_with_history():
    T, N = 3, 3
    X = torch.zeros(T, N, 4)
    X[..., 0] = torch.tensor([1.0, 5.0, 100.0]); X[..., -1] = torch.tensor([1.0, 1.0, 0.0])    # station 2 has no history
    X[:, 2, 0] = float("nan")
    W = torch.tensor([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    nb = RS.neighbour_block(X, W)
    assert torch.allclose(nb[0, 0, 0], torch.tensor(5.0)) and torch.allclose(nb[0, 0, -1], torch.tensor(0.5))
    assert torch.allclose(nb[0, 2, 0], torch.tensor(3.0))


def test_ridge_recovers_planted_residual_signal():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(5000, 3, generator=g, dtype=torch.float64)
    t = 0.7 * X[:, 1] - 0.2 + 0.05 * torch.randn(5000, generator=g, dtype=torch.float64)
    F = RS.fit_ridge(X, t, 1e-6)
    assert torch.allclose(RS.predict_ridge(F, X), t, atol=0.2)


# ------------------------------------------------------------------ A: fusion
def test_exact_convex_blend_recovers_planted_weight():
    g = np.random.default_rng(1)
    y = g.poisson(3, 20000).astype(np.float32)
    P = np.stack([y + g.normal(0, 0.3, len(y)), y + g.normal(0, 3, len(y))], 1).astype(np.float32)
    G = FU.fit_convex(P, y, "departures", "cpu")
    assert G["weights"][0] > 0.85 and G["vars"] == ()
    pr, w = FU.apply_gate(G, np.zeros((len(y), 0), np.int64), P, "cpu")
    assert np.allclose(w.sum(1), 1) and np.allclose(w[:, 0], G["weights"][0], atol=1e-4)


def test_gate_recovers_planted_specialisation_and_nests_convex():
    g = np.random.default_rng(2)
    n = 30000
    tod = g.integers(0, 6, n)
    y = g.poisson(4, n).astype(np.float32)
    good0 = tod < 3                                                                   # model 0 good in the morning, model 1 later
    P = np.stack([y + np.where(good0, 0.1, 3.0) * g.normal(size=n), y + np.where(good0, 3.0, 0.1) * g.normal(size=n)], 1).astype(np.float32)
    Z = np.stack([tod, np.zeros(n, int)], 1)
    S = dict(C.SETTINGS, gate_steps=100)
    conv = FU.fit_convex(P, y, "arrivals", "cpu")
    G = FU.fit_gate(Z, P, y, "arrivals", ("tod_block", "daytype"), S, "cpu", init=conv["bias"])
    _, w = FU.apply_gate(G, Z, P, "cpu")
    assert w[good0, 0].mean() > 0.8 and w[~good0, 1].mean() > 0.8


def test_stratified_sample_is_deterministic_and_balanced():
    class Cl:
        def __init__(s, n, seed):
            r = np.random.default_rng(seed)
            s.m = r.random((n, 7)) < 0.8
            s.codes = {"tod_block": np.broadcast_to((np.arange(n) % 6)[:, None], (n, 7))}

        def valid(s, hi):
            return s.m
    cells = [Cl(300, 0), Cl(300, 1)]
    a = FU.stratified_sample(cells, 0, 600, seed=5)
    b = FU.stratified_sample(cells, 0, 600, seed=5)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert abs(len(a[0]) - len(a[1])) <= 6 and len(a[0]) <= 300
    r, c = np.nonzero(cells[0].m)
    tods = cells[0].codes["tod_block"][r[a[0]], c[a[0]]]
    assert np.ptp(np.bincount(tods, minlength=6)) <= 1


# ------------------------------------------------------------------ acceptance rule and Holm families
def _row(task="departures", **kw):
    r = dict(task=task, registered_pass=True, folds_pos=3, n_folds=3, informative_blocks=15, mae_verdict="A better", rmse_verdict="A better",
             mae_rel=0.02, rmse_rel=0.02, mae_rel_ci_lo=0.005, rmse_rel_ci_lo=0.004, macro_f1_verdict="A better", macro_f1_rel=0.02,
             macro_f1_rel_ci_lo=0.01, log_loss_rel=0.01, brier_rel=0.0)
    r.update(kw); return r


@pytest.mark.parametrize("change,ok", [({}, True), (dict(rmse_verdict="inconclusive"), False), (dict(rmse_rel=0.005), False),
                                       (dict(folds_pos=2), False), (dict(n_folds=2), False), (dict(informative_blocks=4), False),
                                       (dict(mae_rel_ci_lo=-0.001), False), (dict(registered_pass=False), False)])
def test_flow_acceptance_requires_every_criterion(change, ok):
    assert CM.passes(_row(**change), 3) is ok


def test_status_acceptance_requires_macro_f1_and_no_probability_deterioration():
    assert CM.passes(_row("status"), 3)
    assert not CM.passes(_row("status", log_loss_rel=-0.01), 3) and not CM.passes(_row("status", brier_rel=-0.001), 3)
    assert not CM.passes(_row("status", macro_f1_rel=0.005), 3)


def test_secondary_rule():
    assert CM.secondary_status([True, True, False, False], [False] * 4) == "requires_C5_confirmation"
    assert CM.secondary_status([True, False, False, False], [False] * 4) == "inconclusive"
    assert CM.secondary_status([True, True], [False, True]) == "inconclusive"
    assert CM.secondary_status([False, False], [True, False]) == "rejected"


def _planted(n_days=31, gain=0.2, seed=0):
    g = np.random.default_rng(seed)
    base = np.zeros((n_days, 5)); base[:, 0] = 1000
    base[:, 1] = 1000 * (1 + 0.05 * g.random(n_days)); base[:, 2] = 2000 * (1 + 0.05 * g.random(n_days)); base[:, 3] = 3000; base[:, 4] = 900
    better = base.copy(); better[:, 1] *= 1 - gain; better[:, 2] *= (1 - gain) ** 2
    return base, better


def test_holm_families_are_passable_at_registered_bootstrap_size():
    """A strong planted gain must pass every investigation's acceptance family with B = 1000 (no family too large for the p floor)."""
    base, better = _planted()
    folds = ("F2", "F3", "F4")
    st = {}
    for h in C.H:
        for sg in RS.SUBGROUPS:
            for m in RS.MODELS:
                st[("departures", h, sg, m)] = {f: (better if m in RS.GRAPH_MODELS else base) for f in folds}
    CT = RS.compare(st)
    g = CT[CT.model.isin(RS.GRAPH_MODELS)]
    assert len(g) and g.registered_pass.all() and all(CM.passes(r, 3) for r in g.to_dict("records"))
    assert CT.groupby("family").size().max() <= 0.05 * C.SETTINGS["boot"]
    stc = {}
    for h in C.H:
        for sg in C.PREREG["C"]["subgroups"]:
            for p in C.PREREG["C"]["predictors"]:
                stc[("arrivals", h, sg, p)] = {f: (better if "+D" in p else base) for f in ("F1",) + folds}
    CC = TP.compare(stc)
    x = CC[(CC.model == "R+D") & (CC.reference == "R")]
    assert len(x) and x.registered_pass.all()


# ------------------------------------------------------------------ C: temporal sources
def test_temporal_columns_and_causality():
    assert TP.cols("R") == list(range(0, 10)) and len(TP.cols("R+P+D+W+Wm")) == 18 and TP.cols("I") == [0, 1]
    for a, b in C.PREREG["C"]["comparisons"]:
        assert set(TP.cols(b)) < set(TP.cols(a))                                      # strictly nested matched controls

    class F:
        fl = torch.arange(5000, dtype=torch.float32)[:, None, None].expand(5000, 2, 2)
    o = torch.tensor([4000]); h = 12
    v = TP.source(F, "D", o, h)
    assert float(torch.expm1(v)[0, 0, 0]) == pytest.approx(4000 + h - 1 - 96)
    with pytest.raises(AssertionError):
        TP.source(F, "D", o, 97)                                                      # would read bin o + 96 - 96 = o (unobserved)


# ------------------------------------------------------------------ budget, failures, report
class _FakeCtx:
    def __init__(s, out, S):
        s.out, s.S, s.log = Path(out), {**DR.C.SETTINGS, **C.SETTINGS, **S}, (lambda *_: None)
        s.budget = DR.Budget(out, s.S, time.time())
        s.progress_p = s.out / "progress.json"; s.progress = {}
        s.art = type("A", (), {"failures": []})(); s.keep = {}
        (s.out / "preflight").mkdir(parents=True, exist_ok=True)

    mark = DR.Ctx.mark

    def free(s):
        pass


def test_budget_profiling_failure_resume_and_report(tmp_path, monkeypatch):
    calls = []

    def ok(ctx):
        calls.append(1)
        return [ST.finding("C46-A-departures", "A", "m", "e", "1", "s", ST.PROTO_C2, "r", "c", "gate", "ctl", "low", "d", "inconclusive",
                           "chronological_stacking_limited")], []

    def boom(ctx):
        raise ValueError("x")

    def slow(ctx):                                                                    # profiling projection does not fit -> partial
        assert not RN.project_or_stop(ctx, "C", 1e6, 10, "unit")
        return [ST.finding("C46-C-departures", "C", "m", "e", "1", "s", ST.PROTO_C2, "r", "c", "t", "ctl", "low", "d", "supported_candidate",
                           "chronological_probe")], []
    table = {"A": ok, "B": boom, "C": slow}
    monkeypatch.setattr(RN, "entry", lambda inv: table[inv])
    ctx = _FakeCtx(tmp_path, dict(run=("A", "B", "C")))
    st = RN.diagnostic(ctx)
    assert st == {"A": "done", "B": "failed", "C": "partial_budget_stop"} and "traceback" in ctx.progress["B"]
    assert ctx.progress["C"]["findings"][0]["note"].startswith("PARTIAL")
    assert RN.diagnostic(ctx)["A"] == "done (resumed)" and len(calls) == 1
    ctx2 = _FakeCtx(tmp_path / "b", dict(run=("A",), units_budget=0.01))           # no budget left beyond the reserve
    assert RN.diagnostic(ctx2) == {"A": "skipped_budget"}
    table["A"] = lambda ctx: (_ for _ in ()).throw(AR.Critical("leak"))
    with pytest.raises(AR.Critical):
        RN.diagnostic(_FakeCtx(tmp_path / "c", dict(run=("A",))))
    r = RP.build(tmp_path, log=lambda *_: None)
    assert r["register"] == 2 and Path(r["review_zip"]).exists()
    M = pd.read_csv(tmp_path / "report/evidence_to_architecture_matrix.csv")
    assert set(M.decision) <= set(C.DECISIONS) and len(M) == len(C.COMPONENTS)
    gate = M[M.component.str.startswith("Conditional expert gating")].iloc[0]
    assert gate.c46_findings == "C46-A-departures" and gate.decision == "defer"
    sp = M[M.component == "Spatial residual propagation"].iloc[0]
    assert sp.c46_state.startswith("not evaluated") and sp.decision == sp.prior_decision   # failed B never changes a decision
    tb = M[M.component.str.startswith("Temporal backbone")].iloc[0]
    assert tb.c46_findings == "C46-C-departures" and "PARTIAL" in tb.rationale
    assert (tmp_path / "report/UM-C46_REPORT.md").read_text(encoding="utf-8").count("Consolidated evidence-to-architecture") == 1


def test_decision_update_rule():
    assert RP.update_decision("defer", "requires_C5_confirmation", "evaluated")[0] == "optional challenger"
    assert RP.update_decision("prioritise", "rejected", "evaluated")[0] == "optional challenger"
    assert RP.update_decision("defer", "rejected", "evaluated")[0] == "reject for now"
    assert RP.update_decision("defer", "inconclusive", "evaluated")[0] == "defer"
    assert RP.update_decision("reject for now", "none", "not evaluated (A: failed)")[0] == "reject for now"


def test_frozen_code_hashes_unchanged():
    from src.baselines import config as BC
    from src.conditional import config as CC
    from src.diagnostics import config as DC
    from src.stgnn import config as SC
    got = dict(C3=BC.code_hash(), C3B=SC.code_hash(), C4=DC.code_hash(), C45=CC.code_hash())
    assert got == C.FROZEN


def test_prereg_complete():
    assert C.ORDER == ("A", "B", "C") and C.SETTINGS["units_budget"] == 3.0 and C.SETTINGS["reserve_minutes"] >= 6
    assert C.SETTINGS["gate_fit_cells"] == 100_000 and C.SETTINGS["gate_steps"] <= 100
    assert set(C.PREREG["B"]["controls"]) == {"uncorrected", "own", "own+network", "own+rand_deg", "own+rand_dist"}
    assert all(c["prior_decision"] in C.DECISIONS for c in C.COMPONENTS)
    need = ("Temporal backbone", "Station embeddings", "Horizon-specific fusion", "Conditional expert gating", "Spatial residual",
            "Multi-graph", "Dynamic regime", "Selective task sharing", "Flow prediction heads", "Status prediction head")
    assert all(any(c["component"].startswith(n) for c in C.COMPONENTS) for n in need)


# ------------------------------------------------------------------ real cache (16 stations, 4-fold OOF fixture)
@pytest.fixture(scope="module")
def real(tmp_path_factory):
    import c4_fixture as FX
    t = tmp_path_factory.mktemp("c46")
    root, _ = FX.fake_root(SUB, os.environ.get("URBAN_MOBILITY_DATA_ROOT", "C:/Users/USER/Downloads/UrbanMobility"), t / "root")
    FX.build(SUB, t / "fx", folds=C.FOLDS, c3_models=("B02", "B05", "B09"), c3b=False)
    D = FX.c1data(SUB, root)
    S = dict(c3_dir=str(t / "fx/c3"), c3b_dir=str(t / "fx/c3b"), gate_fit_cells=4000, gate_steps=5, resid_fit_cells=4000, boot=30,
             graph_k=4, fit_days=7, fit_stride=8, newton_iters=4, units_budget=100.0)
    def mk(name, **kw):
        c = RN.Ctx(t / name, SUB, root, "cpu", {**S, **kw}, log=lambda *_: None, data=D)
        c.art.audit()                                                                 # as execute() does before any load
        return c
    return D, mk


@needs_cache
def test_real_fold_boundaries_and_coverage(real):
    D, mk = real
    ctx = mk("pre")
    plan = RN.preflight(ctx)
    assert plan["checks_ok"] == plan["checks"] and plan["coverage_verified"] == plan["coverage_rows"] == 36 and not plan["missing"]
    for k, f in enumerate(C.FOLDS):
        (lo, E), (a, b) = ctx.R.folds[f]["train"], ctx.R.folds[f]["validation"]
        assert lo == 0 and E == a and b <= 29184
        if k:
            assert a == ctx.R.folds[C.FOLDS[k - 1]]["validation"][1]                  # months are consecutive and disjoint


@needs_cache
def test_real_residual_features_are_matured_and_population_common(real):
    D, mk = real
    ctx = mk("b")
    m = RS.Month(ctx, "F2", "departures")
    assert m.ok
    rel = m.origins - m.a
    g = np.random.default_rng(0)
    for _ in range(25):
        r = int(g.integers(0, len(rel))); i = int(g.integers(0, D.N))
        t = int(rel[r])
        got = m.blocks["own"][r, i].numpy()
        if t < 12:
            assert np.isnan(got).all(); continue
        np.testing.assert_allclose(np.nan_to_num(got, nan=-9), np.nan_to_num(_brute(m.R1, m.A1, t, i), nan=-9), rtol=1e-4, atol=1e-4)
    k = ctx.load("F2", "departures", ("B09",))
    full = np.asarray(k["masks"]["full"]).astype(bool)
    for hi in range(len(C.H)):
        pop, fun = m.population(hi)
        assert not (pop & ~full[:, hi]).any() and not pop[rel < 12].any()
        assert fun["used"] + fun["excluded_first_12_bins"] + fun["excluded_no_matured_residual"] == fun["eligible"]
    # residual of bin b equals the h=1 error of the forecast made at origin b (target flows[b])
    ok = m.A1[rel, :]
    np.testing.assert_allclose(m.R1[rel][ok], (np.asarray(k["y"])[:, 0] - np.asarray(k["preds"]["B09"])[:, 0])[ok], atol=1e-5)


@needs_cache
def test_real_fusion_uses_earlier_folds_only_and_records_missing(real, monkeypatch):
    D, mk = real
    ctx = mk("a", folds=C.FOLDS)
    orig = ctx.load
    monkeypatch.setattr(ctx, "load", lambda f, t, m=None: None if (f == "F3" and t == "arrivals") else orig(f, t, m))
    from collections import defaultdict
    rec = dict(info=[], weights=[], wcond=[], cond=[], cost=[], stats=defaultdict(dict), profiled=True)
    for task in ("departures", "arrivals"):
        assert FU.run_task(ctx, task, rec, "cpu", time.time())
    fits = [r for r in rec["info"] if r["kind"] == "fit"]
    for r in fits:
        fold = r["value"].split()[0]
        earlier = r["detail"].split("earlier ")[1].split(";")[0].split(",")
        assert all(C.FOLDS.index(e) < C.FOLDS.index(fold) for e in earlier)
    assert not any(k[0] == "F1" for d in rec["stats"].values() for k in d)            # F1 never evaluated
    assert any(r["kind"] == "missing_constituents" and r["value"] == "F3" for r in rec["info"])
    assert "F3" not in rec["stats"][("arrivals", 1, "state")] and "F4" in rec["stats"][("arrivals", 1, "state")]
    n = {f: int(v[:, 0].sum()) for f, v in rec["stats"][("departures", 1, "state")].items()}
    n2 = {f: int(v[:, 0].sum()) for f, v in rec["stats"][("departures", 1, "strongest")].items()}
    assert n == n2                                                                   # identical evaluated cells for every method
