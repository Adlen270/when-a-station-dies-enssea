"""UM-C4.5 conditional-intelligence tests.

Synthetic (always run): GLM recovery, Holm, C2-equivalent statistics, registered comparison on planted effects, zero-total and
(Q, p) / (Q, N) reconstruction, Q-weighted vs unweighted allocation, planted gate specialisation, planted neighbour signal vs a
random graph, availability-masked neighbour aggregation, transition-rate recovery, parameter matching, finding caps, budget /
resume / failure handling, report build, frozen C3 / C3B / C4 code hashes, fit-window boundaries for every fold and horizon.
Real-cache (need $C4_SUBSET_CACHE, 16 real stations, all rows): future-invariance of every origin feature used by B, C and D
(perturbing data at and after the origin / the training end leaves features, fitted parameters and condition codes unchanged).
"""

import copy
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
os.environ.setdefault("C1_ALLOW_CPU", "1")

from src.conditional import cells as CE, config as C, glm as G, pilot as PI, report as RP, runner as CR  # noqa: E402
from src.conditional import spatial as SP, specialization as SZ, stats as ST, targets as TG, transitions as TR  # noqa: E402
from src.diagnostics import artifacts as AR, runner as DR  # noqa: E402
from src.validation import compare as CP  # noqa: E402

SUB = os.environ.get("C4_SUBSET_CACHE", "")
needs_cache = pytest.mark.skipif(not (SUB and Path(SUB, "manifest.json").exists()), reason="needs $C4_SUBSET_CACHE")
GEN = lambda s: torch.Generator().manual_seed(s)                                    # noqa: E731


# ------------------------------------------------------------------ GLM and statistics
@pytest.mark.parametrize("family", ["poisson", "binomial", "multinomial", "gaussian"])
def test_glm_recovers_coefficients(family):
    g = GEN(0)
    n = 40000
    X = torch.randn(n, 3, generator=g)
    beta = torch.tensor([0.4, -0.3, 0.2])
    eta = 0.2 + X @ beta
    trials = None
    if family == "poisson":
        y = torch.poisson(eta.exp(), generator=g)
    elif family == "binomial":
        trials = torch.poisson(torch.full((n,), 6.0), generator=g)
        y = torch.binomial(trials, torch.sigmoid(eta), generator=g)
    elif family == "gaussian":
        y = eta + 0.5 * torch.randn(n, generator=g)
    else:
        logits = torch.stack([torch.zeros(n), eta, -eta], 1)
        y = torch.multinomial(torch.softmax(logits, 1), 1, generator=g)[:, 0]
    P = G.fit(X, y, torch.ones(n), family, trials=trials, ridge=1e-6, iters=15)
    mu = G.predict(P, X)
    if family == "multinomial":
        truth = torch.softmax(torch.stack([torch.zeros(n), eta, -eta], 1), 1)
        assert (mu - truth).abs().max() < 0.03
    else:
        truth = {"poisson": eta.exp(), "binomial": torch.sigmoid(eta), "gaussian": eta}[family]
        assert (mu - truth).abs().mean() < 0.02 * max(1.0, float(truth.abs().mean()))


def test_holm():
    adj, ok = ST.holm([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(adj[:3], [0.03, 0.06, 0.06]) and np.isnan(adj[3])
    assert list(ok) == [True, False, False, False]


def _flows(seed, n=200, N=6):
    g = np.random.default_rng(seed)
    y = g.poisson(2.0, (n, N)).astype(np.float64)
    p = y + g.normal(0, 1, (n, N))
    m = g.random((n, N)) > 0.2
    day = np.arange(n) // 20
    return y, p, m, day


def test_stats_equal_registered_compare_definitions():
    y, p, m, day = _flows(0)
    nd = int(day.max()) + 1
    ref = CP.reg_stats(y, p, m, np.broadcast_to(day[:, None], y.shape), nd)
    a = ST.reg_stats_t(y, p, m, day, nd)
    assert np.allclose(a, ref)
    multi = ST.reg_stats_multi(torch.as_tensor(y), torch.as_tensor(p), {"m": torch.as_tensor(m), "all": torch.ones_like(torch.as_tensor(m))},
                               torch.as_tensor(day), nd)
    assert np.allclose(multi["m"], ref)
    g = np.random.default_rng(1)
    yc = g.integers(-1, 3, y.shape)
    pr = g.dirichlet(np.ones(3), y.shape)
    refc = CP.cls_stats(yc, pr, m, np.broadcast_to(day[:, None], y.shape), nd)
    assert np.allclose(ST.cls_stats_t(yc, pr, m, day, nd), refc)


@pytest.mark.parametrize("kind,L,n", [("reg", 7, 117), ("reg", 7, 7), ("cls", 3, 61), ("cls", 3, 2)])
def test_fast_paired_equals_c2_compare_paired(kind, L, n):
    g = np.random.default_rng(n)
    if kind == "reg":
        sa = np.abs(g.normal(5, 1, (n, 5))) + 1; sb = sa.copy(); sb[:, 1:] *= g.normal(1.03, 0.05, (n, 4))
    else:
        sa = g.integers(0, 30, (n, 12)).astype(float); sb = sa.copy(); sb[:, :9] = g.permutation(sb[:, :9].T).T
        sb[:, 9:11] *= 1.05; sa[:, 11] = sb[:, 11] = sa[:, :9].sum(1)
    ref = CP.paired(sa, sb, kind, L=L, B=1000, seed=0)
    new = ST.paired(sa, sb, kind, L, 1000, 0)[0]
    for k, v in ref.items():
        if isinstance(v, dict):
            assert v["verdict"] == new[k]["verdict"]
            assert np.allclose(v["ci"], new[k]["ci"], rtol=1e-9, atol=1e-12, equal_nan=True) and np.isclose(v["rel_improvement"], new[k]["rel_improvement"], equal_nan=True)
        else:
            assert v == new[k]


def test_registered_detects_planted_gain_and_not_noise():
    g = np.random.default_rng(3)
    sa, sb, sn = {}, {}, {}
    for f in ("F2", "F3", "F4"):
        y = g.poisson(3.0, (960, 8)).astype(float)
        m = np.ones_like(y, bool); day = np.arange(960) // 96
        base = y + g.normal(0, 1.5, y.shape)
        good = y + 0.8 * (base - y)                                              # 20% smaller errors everywhere
        sa[f] = ST.reg_stats_t(y, good, m, day, 10); sb[f] = ST.reg_stats_t(y, base, m, day, 10)
        sn[f] = ST.reg_stats_t(y, base + g.normal(0, 1e-3, y.shape), m, day, 10)
    r = ST.registered(sa, sb, "reg", "departures", B=200)
    assert r["verdict"] == "A better" and r["mae_rel_ci_lo"] > 0.1 and r["folds_pos"] == 3 and r["p_boot"] <= 0.01
    r0 = ST.registered(sn, sb, "reg", "departures", B=200)
    assert r0["verdict"] != "A better" and r0["p_boot"] > 0.05
    rows = ST.decide([dict(r, family="x"), dict(r0, family="x")], 3)
    assert rows[0]["registered_pass"] and not rows[1]["registered_pass"]


def test_finding_caps_and_labels():
    f = ST.finding("X", "A", "m", "e", "1", "s", "p", "r", "c", "mod", "ctl", "low", "d", "supported_candidate", "chronological_stacking_limited")
    assert f["status"] == "requires_C5_confirmation" and f["confirmatory"] is False
    f = ST.finding("X", "B", "m", "e", "1", "s", "p", "r", "c", "mod", "ctl", "low", "d", "supported_candidate", "chronological_probe")
    assert f["status"] == "supported_candidate" and "C5/C6" in f["note"]


# ------------------------------------------------------------------ boundaries
@pytest.mark.parametrize("h", C.H)
def test_fit_windows_end_before_each_fold(h):
    from src.validation import folds as VF
    for E in VF.FOLD_TRAIN_ENDS:
        fo = CE.fit_origins(int(E), h, 56, 3)
        assert int(fo.max()) + h - 1 < E and int(fo.min()) >= E - 56 * 96          # flow targets flows[o + h - 1] < E
    with pytest.raises(AssertionError):
        CE.fit_origins(100, 1, 56, 3)                                             # would start before the data


# ------------------------------------------------------------------ C: target representation
def _qp_data(seed=0, n=60000):
    g = GEN(seed)
    X = torch.randn(n, 2, generator=g)
    hi = torch.rand(n, generator=g) < 0.5
    lam = torch.where(hi, torch.full((n,), 12.0), torch.full((n,), 0.6))
    Q = torch.poisson(lam, generator=g)
    p = torch.where(hi, torch.full((n,), 0.7), torch.full((n,), 0.3))              # share depends on volume, not on X
    A = torch.binomial(Q, p, generator=g)
    return X, Q - A, A


def test_reconstruction_nonnegative_and_consistent():
    X, D_, A_ = _qp_data()
    P, _ = TG.fit_reps(X, D_, A_, torch.ones(len(X)), 1e-3, 10)
    for rep in TG.REPS:
        d, a, q, n, clip = TG.reconstruct(rep, P[rep], X)
        assert bool((d >= 0).all()) and bool((a >= 0).all()) and torch.allclose(d + a, q, atol=1e-4)
        assert torch.allclose(a - d, n, atol=1e-4) and bool((n.abs() <= q + 1e-5).all())
    # zero-total cells contribute nothing to the share model: adding them leaves (Q, p) allocation unchanged
    z = torch.zeros(5000)
    Xz = torch.cat([X, torch.randn(5000, 2, generator=GEN(9))])
    Pz, _ = TG.fit_reps(Xz, torch.cat([D_, z]), torch.cat([A_, z]), torch.ones(len(Xz)), 1e-3, 10)
    p1 = G.predict(P["q_p"][1], X); p2 = G.predict(Pz["q_p"][1], X)
    assert (p1 - p2).abs().max() < 0.02


def test_q_weighted_share_preserves_allocation_unweighted_does_not():
    X, D_, A_ = _qp_data(1)
    P, _ = TG.fit_reps(X, D_, A_, torch.ones(len(X)), 1e-3, 10)
    tot = float(A_.sum())
    _, a_w, _, _, _ = TG.reconstruct("q_p", P["q_p"], X)
    _, a_u, _, _, _ = TG.reconstruct("q_p_unweighted", P["q_p_unweighted"], X)
    assert abs(float(a_w.sum()) / tot - 1) < 0.02
    assert abs(float(a_u.sum()) / tot - 1) > 0.05                                   # mean of shares != share of totals


def test_common_population_requires_identical_origins():
    k = dict(origins=np.arange(5), masks=dict(full=np.ones((5, 4, 3), bool)))
    k2 = dict(origins=np.arange(1, 6), masks=dict(full=np.ones((5, 4, 3), bool)))
    assert TG.common_population(k, k).all()
    with pytest.raises(AR.Critical):
        TG.common_population(k, k2)


# ------------------------------------------------------------------ A: conditional gate
def test_gate_recovers_planted_specialisation():
    g = np.random.default_rng(0)
    R = 6000
    Z = np.zeros((R, len(SZ.VARS)), np.int8)
    lv = g.integers(0, 2, R); Z[:, SZ.VARS.index("daytype")] = lv
    y = g.poisson(3.0, R).astype(np.float32)
    good, bad = y + g.normal(0, 0.1, R), y + g.normal(0, 3.0, R)
    P = np.stack([np.where(lv == 0, good, bad), np.where(lv == 0, bad, good)], 1).astype(np.float32)
    S = dict(gate_lr=0.05, gate_steps=300, gate_ridge=1e-4)
    gate = SZ.fit_gate(Z, P, y, "departures", ["daytype"], S, "cpu")
    _, w = SZ.apply_gate(gate, Z, P, "cpu")
    assert w[lv == 0, 0].mean() > 0.85 and w[lv == 1, 1].mean() > 0.85


# ------------------------------------------------------------------ B: spatial
def _knn(N, k, g):
    W = torch.zeros(N, N)
    for i in range(N):
        W[i, torch.randperm(N, generator=g)[:k]] = 1.0 / k
    W.fill_diagonal_(0)
    return W / W.sum(1, keepdim=True).clamp(min=1e-9)


def test_graph_probe_detects_planted_neighbour_signal_random_does_not():
    g = GEN(0)
    N, B = 40, 600
    Wt, Wr = _knn(N, 5, g), _knn(N, 5, g)
    dev = torch.randn(B, N, 8, generator=g)
    av = torch.ones(B, N, dtype=torch.bool)
    eta = 0.5 + 0.3 * dev[..., 0] + 0.7 * torch.einsum("ij,bj->bi", Wt, dev[..., 1])
    y = torch.poisson(eta.exp(), generator=g)
    own = dev[..., :1]
    tr, te = slice(0, 400), slice(400, None)

    def dvc(X):
        P = G.fit(X[tr].reshape(-1, X.shape[-1]), y[tr].reshape(-1), torch.ones(400 * N), "poisson", iters=12)
        mu = G.predict(P, X[te].reshape(-1, X.shape[-1])).clamp(min=1e-6); yy = y[te].reshape(-1)
        return float((2 * (torch.where(yy > 0, yy * torch.log(yy / mu), torch.zeros_like(yy)) - (yy - mu))).mean())
    d_own = dvc(own)
    d_true = dvc(torch.cat([own, SP.Feats.neighbour(dev, Wt, av)], -1))
    d_rand = dvc(torch.cat([own, SP.Feats.neighbour(dev, Wr, av)], -1))
    assert d_true < 0.9 * d_own and d_rand > 0.98 * d_own


def test_neighbour_aggregate_excludes_unavailable_neighbours():
    W = torch.tensor([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
    dev = torch.tensor([[[0.0] * 8, [2.0] * 8, [100.0] * 8]])
    av = torch.tensor([[True, True, False]])
    nb = SP.Feats.neighbour(dev, W, av)
    assert torch.allclose(nb[0, 0, :8], torch.full((8,), 2.0)) and abs(float(nb[0, 0, 8]) - 0.5) < 1e-6


def test_predictors_have_matched_capacity():
    Xo, dv, ur = torch.zeros(2, 3, 10), torch.zeros(2, 3, 8), torch.zeros(2, 3, dtype=torch.bool)
    W = {g: torch.eye(3) for g in C.PREREG["B"]["predictors"][1:]}
    bl = SP.predictor_blocks(Xo, dv, ur, ~ur, W, list(W))
    dims = {p: X.shape[-1] for p, X in bl.items()}
    assert len({d for p, d in dims.items() if p != "own" and not p.endswith("+gate")}) == 1
    assert len({d for p, d in dims.items() if p.endswith("+gate")}) == 1


def test_corruption_draw_identical_across_predictors_and_seeded():
    a = SP._draw((50, 7), 0.1, 11, "cpu"); b = SP._draw((50, 7), 0.1, 11, "cpu"); c = SP._draw((50, 7), 0.1, 12, "cpu")
    assert torch.equal(a, b) and not torch.equal(a, c) and 0.03 < float(a.float().mean()) < 0.2


# ------------------------------------------------------------------ D: transitions
def test_transition_rates_recover_known_markov_chain():
    g = np.random.default_rng(0)
    T, N, E = 9000, 3, 8000
    Pm = np.array([[0.7, 0.3, 0.0], [0.05, 0.9, 0.05], [0.0, 0.4, 0.6]])
    cls = np.zeros((T, N), np.int64); cls[0] = 1
    for t in range(1, T):
        for i in range(N):
            cls[t, i] = g.choice(3, p=Pm[cls[t - 1, i]])
    D = SimpleNamespace(N=N, cap=np.full(N, 20), flows=torch.zeros(T, N, 2), fv=torch.ones(T, dtype=torch.bool),
                        bikes=torch.zeros(T, N), docks=torch.zeros(T, N), cls=torch.as_tensor(cls), cv=torch.ones(T, N, dtype=torch.bool),
                        rel=torch.zeros(T, N, dtype=torch.int16), age=torch.zeros(T, N))
    ctx = SimpleNamespace(D=D, S=dict(fit_days=10), R=SimpleNamespace(folds={"F1": {"train": (0, E)}}), features=lambda f, t: None)
    dy = TR.Dyn(ctx, "F1")
    R = dy.rates(1)                                                              # (4 states incl. unknown, N, 3)
    assert np.abs(R[1:].mean(1).numpy() - Pm).max() < 0.04
    assert torch.allclose(R.sum(-1), torch.ones(4, N), atol=1e-5)                          # unseen 'unknown' origin state backs off to class frequencies
    assert float(R[0].min()) > 0


# ------------------------------------------------------------------ E / pilot capacity
@pytest.mark.parametrize("configs,ref", [(PI.FLOW_CONFIGS, "independent_flows"), (PI.TASK_CONFIGS, "independent")])
def test_pilot_parameter_matching(configs, ref):
    tot = PI.total_params(configs[ref], {e: 64 for e, _ in configs[ref]})
    for name, spec in configs.items():
        hid = PI.solve_hidden(spec, tot)
        assert abs(PI.total_params(spec, hid) / tot - 1) < C.SETTINGS["param_tol"], name


# ------------------------------------------------------------------ runner: budget, resume, failures, report, hashes
class _FakeCtx:
    def __init__(s, out, S):
        s.out, s.S, s.log = Path(out), dict(C.SETTINGS, **S), (lambda *_: None)
        s.budget = DR.Budget(out, s.S, __import__("time").time())
        s.progress_p = s.out / "progress.json"; s.progress = {}
        s.art = type("A", (), {"failures": []})(); s.keep = {}

    mark = DR.Ctx.mark

    def free(s):
        pass


def test_budget_resume_failure_and_report(tmp_path, monkeypatch):
    calls = []

    def ok(ctx):
        calls.append(1)
        return [ST.finding("C45-B1", "B", "m", "e", "1", "s", ST.PROTO_C2, "r", "c", "Reliability-gated spatial propagation", "ctl", "low", "d",
                           "inconclusive", "chronological_probe")], []

    def boom(ctx):
        raise ValueError("x")
    table = {"B": ok, "C": boom, "A": ok}
    monkeypatch.setattr(CR, "entry", lambda inv: table[inv])
    (tmp_path / "preflight").mkdir()
    (tmp_path / "preflight/preflight.json").write_text(json.dumps(dict(estimates_minutes={"B": 1.0, "C": 1.0, "A": 900.0})), encoding="utf-8")
    ctx = _FakeCtx(tmp_path, dict(run=("B", "C", "A")))
    st = CR.diagnostic(ctx)
    assert st == {"B": "done", "C": "failed", "A": "skipped_budget"} and "traceback" in ctx.progress["C"]
    st2 = CR.diagnostic(ctx)
    assert st2["B"] == "done (resumed)" and len(calls) == 1
    table["B"] = lambda ctx: (_ for _ in ()).throw(AR.Critical("leak"))
    with pytest.raises(AR.Critical):
        CR.diagnostic(_FakeCtx(tmp_path, dict(run=("B",), resume=False)))
    ctx.mark("B", status="done", findings=ok(None)[0], figures=[])
    r = RP.build(tmp_path, log=lambda *_: None)
    assert r["register"] >= 1 and Path(r["review_zip"]).exists()
    reg = pd.read_csv(tmp_path / "report/finding_register.csv")
    assert set(RP.FIELDS) <= set(reg.columns) and not reg.confirmatory.any()
    assert (tmp_path / "report/evidence_to_architecture_matrix.csv").exists()


def test_frozen_code_hashes_unchanged():
    from src.baselines import config as BC
    from src.diagnostics import config as DC
    from src.stgnn import config as SC
    assert BC.code_hash() == "28ed78a8cd35b7d2" and SC.code_hash() == "61b29299a4ca0988" and DC.code_hash() == "36ce623c685b2b22"


def test_prereg_and_papers_complete():
    assert set(C.PREREG) == set("ABCDE") and C.ORDER == ("B", "C", "A", "D", "E")
    assert all(p["ref"] and p["insight"] and p["experiments"] and p["limitation"] for p in C.PAPERS)
    assert C.PREREG["B"]["min_gain"] == 0.05 and C.SETTINGS["units_budget"] == 3.5


# ------------------------------------------------------------------ real cache: future invariance
_PERT = ("flows", "fv"), ("bikes", "docks", "cls", "cv", "rel", "age")


def _perturb(D, cut_flow, cut_state, seed=0):
    """Copy of D with every flow at index >= cut_flow and every status/reliability value at index >= cut_state replaced."""
    g = GEN(seed)
    D2 = copy.copy(D)
    for names, cut in zip(_PERT, (cut_flow, cut_state)):
        for n in names:
            x = getattr(D, n).clone()
            tail = x[cut:]
            if x.dtype == torch.bool:
                x[cut:] = torch.rand(tail.shape, generator=g) < 0.5
            elif x.dtype.is_floating_point:
                x[cut:] = torch.randint(0, 20, tail.shape, generator=g).to(x.dtype)
            else:
                x[cut:] = torch.randint(0, 3, tail.shape, generator=g).to(x.dtype)
            setattr(D2, n, x)
    return D2


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    import c4_fixture as FX
    t = tmp_path_factory.mktemp("c45")
    root, _ = FX.fake_root(SUB, os.environ.get("URBAN_MOBILITY_DATA_ROOT", "C:/Users/USER/Downloads/UrbanMobility"), t / "root")
    D = FX.c1data(SUB, root)
    S = dict(fit_days=7, fit_stride=8, newton_iters=4, folds=("F1",))
    mk = lambda D_, name: CR.Ctx(t / name, SUB, root, "cpu", S, log=lambda *_: None, data=D_)   # noqa: E731
    return D, mk


def _same(a, b):
    if isinstance(a, dict):
        return all(_same(a[k], b[k]) for k in a)
    if torch.is_tensor(a):
        return torch.equal(a, b)
    return np.array_equal(np.asarray(a), np.asarray(b))


@needs_cache
def test_training_fits_ignore_everything_from_the_evaluated_period(real):
    D, mk = real
    c1 = mk(D, "a")
    E = c1.R.folds["F1"]["train"][1]
    c2 = mk(_perturb(D, E, E), "b")
    for h in (1, 4):
        fo = CE.fit_origins(E, h, 7, 8)
        for ctx in (c1, c2):
            ctx._fx = SP.Feats(ctx.features("F1", "departures"), ctx.D, 12)
        o1, o2 = c1._fx.own(fo, h, SP._draw((len(fo), D.N), 0.1, 1, "cpu")), c2._fx.own(fo, h, SP._draw((len(fo), D.N), 0.1, 1, "cpu"))
        assert all(_same(x, y) for x, y in zip(o1, o2))
        assert torch.equal(c1.features("F1", "departures").build(TG.GROUPS, fo, h), c2.features("F1", "departures").build(TG.GROUPS, fo, h))
        assert torch.equal(c1.D.flows[fo + h - 1], c2.D.flows[fo + h - 1])
        d1, d2 = TR.Dyn(c1, "F1"), TR.Dyn(c2, "F1")
        P1, P2 = TR.fit_fold(d1, h, c1.S), TR.fit_fold(d2, h, c2.S)
        assert torch.equal(P1["direct"]["B"], P2["direct"]["B"]) and torch.equal(d1.rates(h), d2.rates(h))


@needs_cache
def test_origin_features_ignore_the_future(real):
    D, mk = real
    c1 = mk(D, "c")
    a = c1.R.folds["F1"]["validation"][0]
    o0 = a + 3 * 96 + 37
    c2 = mk(_perturb(D, o0, o0 + 1), "d")                                         # flows[o0] is the h=1 target; status at o0 is observed
    o = torch.tensor([o0 - 50, o0 - 1, o0])
    for h in (1, 12):
        f1, f2 = SP.Feats(c1.features("F1", "arrivals"), c1.D, 12), SP.Feats(c2.features("F1", "arrivals"), c2.D, 12)
        cor = torch.tensor([[True] * D.N, [False] * D.N, [True, False] * (D.N // 2)])
        assert all(_same(x, y) for x, y in zip(f1.own(o, h, cor), f2.own(o, h, cor)))
        assert _same(f1.O.flags(o), f2.O.flags(o))
        b1, s1 = TR.Dyn(c1, "F1").build(o, h); b2, s2 = TR.Dyn(c2, "F1").build(o, h)
        assert _same(b1, b2) and torch.equal(s1, s2)
    z1 = CE.condition_codes(c1, "F1", "departures", o.numpy(), c1.features("F1", "departures"))
    z2 = CE.condition_codes(c2, "F1", "departures", o.numpy(), c2.features("F1", "departures"))
    assert _same(z1[0], z2[0]) and z1[1] == z2[1]


# ------------------------------------------------------------------ review corrections (ChatGPT, package 1 -> 2)
def _reg(seed, scale, nd=30, N=40, zero_days=()):
    """Per-calendar-day stats of a predictor whose errors are `scale` x a common noise draw (identical cells for all)."""
    g = np.random.default_rng(seed)
    y = g.poisson(3.0, (nd * 4, N)).astype(float)
    m = np.ones_like(y, bool); day = np.arange(nd * 4) // 4
    for d in zero_days:
        m[day == d] = False
    noise = np.random.default_rng(99).normal(0, 1, y.shape)
    return ST.reg_stats_t(y, y + scale * noise, m, day, nd)


def _rec(scales, folds=("F1", "F2", "F3", "F4"), sg="stale"):
    return {("departures", 1, sg, p): {f: _reg(i, s) for i, f in enumerate(folds)} for p, s in scales.items()}


def _sup(sg="stale", folds=("F1", "F2", "F3", "F4")):
    return pd.DataFrame([dict(fold=f, task="departures", horizon=1, subgroup=sg, station_days=500, days=30) for f in folds])


def test_graph_beating_one_control_but_losing_to_another_is_not_accepted():
    sc = {"own": 1.0, "geo": 0.7, "rand_deg": 1.0, "rand_dist": 0.6, "network": 1.0,       # geo loses to rand_dist
          "geo+gate": 0.7, "rand_deg+gate": 1.0, "rand_dist+gate": 1.0, "network+gate": 1.0}
    rec = _rec(sc); rec.update(_rec({k: v for k, v in sc.items()}, sg="normal"))
    CT = SP.compare(rec, pd.concat([_sup(), _sup("normal")]))
    R = SP.decide_spatial(CT)
    r = R[(R.predictor == "geo") & (R.subgroup == "stale")].iloc[0]
    assert not r.accepted and "rand_dist" in r.failing and r.n_passed == 3 and r.min_gain_vs_controls < 0
    rg = R[(R.predictor == "geo+gate") & (R.subgroup == "stale")].iloc[0]
    assert rg.accepted and rg.n_passed == 4                                          # beats own and every gated control
    # gating evidence: gated vs the same graph ungated, with the feature-count difference
    gt = SP.decide_gating(CT)
    row = gt[(gt.predictor == "geo+gate") & (gt.subgroup == "stale")].iloc[0]
    assert row.reference == "geo" and row.extra_features == SP.NB_DIM and not row.gate_pass  # equal errors -> no gating claim
    f, _ = SP.decide(CT, None)
    assert {x["finding_id"] for x in f} >= {"C45-B1", "C45-B3"}
    assert next(x for x in f if x["finding_id"] == "C45-B3")["status"] != "supported_candidate"   # exploratory: capped


def test_missing_required_control_or_rmse_failure_blocks_acceptance():
    sc = {"own": 1.0, "geo": 0.7, "rand_deg": 1.0, "rand_dist": 1.0}                      # network control missing
    rec = _rec(sc); rec.update(_rec(sc, sg="normal"))
    R = SP.decide_spatial(SP.compare(rec, pd.concat([_sup(), _sup("normal")])))
    r = R[(R.predictor == "geo") & (R.subgroup == "stale")].iloc[0]
    assert not r.accepted and r.missing == "network"
    base = dict(registered_pass=True, mae_verdict="A better", rmse_verdict="inconclusive", mae_rel=0.2, rmse_rel=0.2, mae_rel_ci_lo=0.1,
                rmse_rel_ci_lo=0.1, folds_pos=4, support_folds=4, informative_blocks=20)
    assert not SP.row_pass(base, C.PREREG["B"], 0.05)
    assert SP.row_pass(dict(base, rmse_verdict="A better"), C.PREREG["B"], 0.05)
    assert not SP.row_pass(dict(base, rmse_verdict="A better", support_folds=2), C.PREREG["B"], 0.05)


def test_bootstrap_keeps_calendar_days_and_fold_boundaries():
    a = [_reg(1, 0.8, nd=31), _reg(2, 0.8, nd=30)]; b = [_reg(1, 1.0, nd=31), _reg(2, 1.0, nd=30)]
    # single fold, no empty days: identical to the C2 implementation
    ref = CP.paired(a[0], b[0], "reg", L=7, B=500, seed=0); new = ST.paired([a[0]], [b[0]], "reg", 7, 500, 0)[0]
    assert np.allclose(ref["mae"]["ci"], new["mae"]["ci"]) and ref["flow_decision"] == new["flow_decision"]
    # two folds: blocks resampled within each fold (never across the boundary), from one generator in fold order
    rng = np.random.default_rng(3)
    manual = ST.block_resample(a[0], 7, 200, 3, rng) + ST.block_resample(a[1], 7, 200, 3, rng)
    assert np.allclose(ST.resample_folds(a, 7, 200, 3), manual)
    # zero-support days are kept in place: compressing them away changes the blocks (and the interval)
    z = _reg(5, 0.8, nd=30, zero_days=range(3, 25)); zb = _reg(5, 1.0, nd=30, zero_days=range(3, 25))
    assert len(z) == 30 and ST.informative_blocks([z], 7, 0) == 3
    r = ST.registered({"F1": z}, {"F1": zb}, "reg", "departures", B=200)
    assert r["informative_blocks"] == 3 and r["verdict"] == "inconclusive (insufficient support)" and np.isnan(r["p_boot"])
    assert not ST.decide([dict(r, family="x")], 1)[0]["registered_pass"]
    rf = ST.registered({"F1": a[0], "F2": a[1]}, {"F1": b[0], "F2": b[1]}, "reg", "departures", B=200)
    assert rf["units"] == 61 and rf["informative_blocks"] == 10 and rf["verdict"] == "A better"


def test_masked_nonfinite_predictions_do_not_contaminate_statistics():
    y, p, m, day = _flows(4)
    nd = int(day.max()) + 1
    clean = ST.reg_stats_t(y, p, m, day, nd)
    pn = p.copy(); pn[~m] = np.nan; pn[np.flatnonzero(~m.reshape(-1))[:3] // m.shape[1], 0] = np.inf
    pn[m] = p[m]
    assert np.allclose(ST.reg_stats_t(y, pn, m, day, nd), clean)
    multi = ST.reg_stats_multi(torch.as_tensor(y), torch.as_tensor(pn), {"m": torch.as_tensor(m)}, torch.as_tensor(day), nd)
    assert np.allclose(multi["m"], clean)
    with pytest.raises(ValueError):
        ST.reg_stats_t(y, np.where(m, np.nan, p), m, day, nd)                         # non-finite INSIDE the mask still stops
    g = np.random.default_rng(1)
    yc = g.integers(0, 3, y.shape); pr = g.dirichlet(np.ones(3), y.shape); prn = pr.copy(); prn[~m] = np.nan
    assert np.allclose(ST.cls_stats_t(yc, prn, m, day, nd), ST.cls_stats_t(yc, pr, m, day, nd))
    x = torch.tensor([1.0, float("nan"), float("inf")]); mm = torch.tensor([True, False, False])
    assert float(ST.mz(x, mm).sum()) == 1.0


def test_partial_budget_stop_keeps_findings_and_is_labelled(tmp_path, monkeypatch):
    def part(ctx):
        ST.mark_partial(ctx, "B", "F3/departures/h12", "budget")
        return [ST.finding("C45-B1", "B", "m", "e", "1", "s", ST.PROTO_C2, "r", "c", "mod", "ctl", "low", "d", "inconclusive",
                           "chronological_probe")], []
    monkeypatch.setattr(CR, "entry", lambda inv: part)
    (tmp_path / "preflight").mkdir()
    ctx = _FakeCtx(tmp_path, dict(run=("B",)))
    assert CR.diagnostic(ctx) == {"B": "partial_budget_stop"}
    assert ctx.progress["B"]["findings"][0]["note"].startswith("PARTIAL")
    RP.build(tmp_path, log=lambda *_: None)
    M = pd.read_csv(tmp_path / "report/evidence_to_architecture_matrix.csv")
    assert M[M.component.str.startswith("Spatial propagation")].recommendation.iloc[0].startswith("PARTIAL")


def test_interrupted_pilot_runs_are_never_compared(tmp_path, monkeypatch):
    from src.conditional import sharing as SH
    res = [dict(config=c, seed=s, status="completed", nll_D=1.0, nll_A=1.0, ce_S=1.0, macro_f1_S=0.5, train_seconds=1.0)
           for c in ("independent", "full_shared") for s in (0, 1)]
    res.append(dict(config="flow_shared", seed=0, status="interrupted", steps_done=50, train_seconds=1.0))
    monkeypatch.setattr(PI, "train", lambda *a, **k: (res, [], [], [], []))
    monkeypatch.setattr(SH, "structured_supported", lambda ctx: False)
    ctx = SimpleNamespace(out=tmp_path, S=dict(C.SETTINGS), log=lambda *_: None, keep={})
    findings, _ = SH.run(ctx)
    TM = pd.read_csv(tmp_path / "investigations/E/transfer_matrix.csv")
    assert "flow_shared" not in set(TM.config) and set(TM.config) == {"independent", "full_shared"}
    assert (pd.read_csv(tmp_path / "investigations/E/pilot_results.csv").status == "interrupted").any()
