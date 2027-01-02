"""UM-C3B tests (synthetic data, CPU, seconds): forward/backward and shapes, positive rates, masked loss, graph orientation and
normalisation, sparse = dense propagation, adaptive-adjacency gradients, node-specific parameter generation, cross-station
information flow, future-information invariance at a fold boundary, checkpoint resume, micro-batch equivalence, prediction
alignment through the real job path (profile -> diagnostic job -> control -> report) and the unchanged C3 code hash."""

import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.baselines import config as BC  # noqa: E402
from src.baselines import data as D  # noqa: E402
from src.baselines import nets, store  # noqa: E402
from src.baselines.train import accumulate, masked_loss, to_output, train_phase  # noqa: E402
from src.stgnn import config as C  # noqa: E402
from src.stgnn import diagnostics as DG  # noqa: E402
from src.stgnn import graph as G  # noqa: E402
from src.stgnn import models as MD  # noqa: E402
from src.validation import audit as A  # noqa: E402
from src.validation.preprocess import fit_fold_state  # noqa: E402

N, L = 6, 96
QUIET = dict(log=lambda *a: None)


def _adj(n=N, seed=0):
    r = np.random.default_rng(seed)
    xy = r.random((n, 2))
    d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    a = np.exp(-(d / 0.3) ** 2) * (d < 0.9)
    np.fill_diagonal(a, 0)
    a[0, 1] = a[1, 0] = max(a[0, 1], 0.5)                               # connected
    for i in range(n - 1):
        a[i, i + 1] = a[i + 1, i] = max(a[i, i + 1], 0.2)
    return a.astype(np.float32)


@pytest.fixture(scope="module")
def sup():
    torch.set_num_threads(2)
    return G.supports(_adj())[0]


def _model(mid, task, sup, **kw):
    cfg = dict(C.model_config(mid), **kw)
    torch.manual_seed(0)
    return MD.build(cfg, task, sup, N), cfg


@pytest.mark.parametrize("mid", ["B13", "B14", "B15"])
def test_forward_backward_shapes_positive_rates(mid, sup):
    for task, k in (("arrivals", 1), ("status", 3)):
        m, _ = _model(mid, task, sup)
        x, ctx = torch.randn(2, N, L, D.N_X), torch.randn(2, N, D.N_CTX)
        out = m(x, ctx)
        assert out.shape == (2, N, BC.NH, k)
        out.float().pow(2).mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
        if task == "arrivals":
            assert (to_output(out.detach(), task) > 0).all()             # softplus + eps: strictly positive Poisson means


@pytest.mark.parametrize("mid", ["B13", "B14", "B15"])
def test_mixed_precision_forward_backward(mid, sup):
    """Autocast (bfloat16 on CPU; fp16 on the L4) exercises the mixed-dtype paths; loss stays float32 and gradients finite."""
    m, _ = _model(mid, "departures", sup)
    x, ctx = torch.randn(2, N, L, D.N_X), torch.randn(2, N, D.N_CTX)
    y = torch.poisson(torch.full((2, BC.NH, N), 2.0)); mk = torch.ones(2, BC.NH, N, dtype=torch.bool)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(x, ctx)
    loss = masked_loss(out, y, mk, "departures")
    loss.backward()
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_masked_cells_do_not_affect_loss_or_gradient(sup):
    m, _ = _model("B14", "departures", sup)
    x, ctx = torch.randn(2, N, L, D.N_X), torch.randn(2, N, D.N_CTX)
    y = torch.poisson(torch.full((2, BC.NH, N), 2.0)); mk = torch.rand(2, BC.NH, N) > 0.4
    y2 = torch.where(mk, y, torch.full_like(y, 1e4))
    g = []
    for yy in (y, y2):
        m.zero_grad(); loss = masked_loss(m(x, ctx), yy, mk, "departures"); loss.backward()
        g.append((float(loss), [p.grad.clone() for p in m.parameters()]))
    o = m(x, ctx).detach().float().permute(0, 2, 1, 3)[..., 0]
    mu = torch.nn.functional.softplus(o) + BC.EPS_MU
    ref = torch.stack([((mu - y * torch.log(mu))[:, h] * mk[:, h]).sum() / mk[:, h].sum() for h in range(BC.NH)]).mean()
    assert abs(g[0][0] - g[1][0]) < 1e-6 and abs(g[0][0] - float(ref)) < 1e-5
    assert all(torch.allclose(a, b) for a, b in zip(g[0][1], g[1][1]))


def test_graph_orientation_normalisation_and_sparse_equals_dense():
    a = _adj()
    sp, meta = G.supports(a)
    assert np.allclose(sp["trans"].sum(1), 1, atol=1e-6) and meta["symmetric"] and meta["transition_fwd_equals_bwd"]
    ev = np.linalg.eigvalsh(sp["cheb"].astype(np.float64))
    assert ev.min() >= -1 - 1e-5 and ev.max() <= 1 + 1e-5                # scaled Laplacian spectrum in [-1, 1]
    S = torch.zeros(3, 3); S[0, 1] = 1.0                                  # row 0 aggregates from station 1
    x = torch.arange(3.0).reshape(1, 1, 3, 1) + 1
    out = G.propagate(S, x)
    assert out[0, 0, 0, 0] == 2 and out[0, 0, 1, 0] == 0 and out[0, 0, 2, 0] == 0
    for Sm in (sp["cheb"], sp["trans"]):
        xx = torch.randn(2, 3, N, 5)
        assert torch.allclose(G.propagate(torch.as_tensor(Sm), xx),
                              G.propagate(None, xx, tuple(map(torch.as_tensor, G.sparse_lists(Sm)))), atol=1e-5)
    ad = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], np.float32)
    f, b, same = G.transitions(ad)
    assert not same and np.allclose(b, ad.T)


@pytest.mark.parametrize("mid", ["B13", "B14"])
def test_sparse_and_dense_models_identical(mid, sup):
    md, cfg = _model(mid, "arrivals", sup)
    ms, _ = _model(mid, "arrivals", sup, prop="sparse")
    ms.load_state_dict(md.state_dict())
    x, ctx = torch.randn(2, N, L, D.N_X), torch.randn(2, N, D.N_CTX)
    assert torch.allclose(md(x, ctx), ms(x, ctx), atol=1e-5)


def test_adaptive_adjacency_gradients_and_node_specific_parameters(sup):
    for mid, names in (("B14", ("E1", "E2")), ("B15", ("E",))):
        m, _ = _model(mid, "arrivals", sup)
        A_ = m.adaptive_adjacency()
        assert A_.shape == (N, N) and np.allclose(A_.sum(1), 1, atol=1e-5)
        m(torch.randn(2, N, L, D.N_X), torch.randn(2, N, D.N_CTX)).pow(2).mean().backward()
        for n_ in names:
            assert getattr(m, n_).grad is not None and getattr(m, n_).grad.abs().sum() > 0, (mid, n_)
    m, _ = _model("B15", "arrivals", sup)
    W, b = m.gate.generate(m.E)
    for n_ in (0, 3):
        ref = torch.einsum("d,dkio->kio", m.E[n_], m.gate.pool).reshape(-1, m.gate.c_out)
        assert torch.allclose(W[n_], ref, atol=1e-6) and torch.allclose(b[n_], m.E[n_] @ m.gate.bias)
    assert not torch.allclose(W[0], W[1])                                 # weights differ across stations


def test_graph_models_exchange_information_across_stations(sup):
    x, ctx = torch.randn(1, N, L, D.N_X), torch.randn(1, N, D.N_CTX)
    x2 = x.clone(); x2[0, 0] += 1.0                                       # change station 0's history only
    for mid in ("B13", "B14", "B15"):
        m, _ = _model(mid, "arrivals", sup)
        with torch.no_grad():
            o1, o2 = m(x, ctx), m(x2, ctx)
        assert not torch.allclose(o1[0, 1:], o2[0, 1:]), mid             # neighbours see station 0
        assert not torch.allclose(o1[0, 0], o2[0, 0]), mid


@pytest.fixture(scope="module")
def dv():
    d = A.synthetic_data(T=2100, N=N)
    dd = D.DevData(d, "cpu")
    return d, dd, dd.view(fit_fold_state(d, 1700))


def test_future_information_invariance_at_fold_boundary(sup, dv):
    """Predictions at origins up to the boundary depend only on rows before each origin: perturbing every row >= t changes
    nothing at t (inputs built by the shared C3 path; targets masked at the window end)."""
    d, dd, v = dv
    t0 = 1696
    for mid in ("B13", "B14", "B15"):
        m, cfg = _model(mid, "departures", sup)
        m.eval()
        o = torch.arange(t0 - 2, t0 + 1)
        x, ctx, y, mk = D.neural_inputs(v, o, L, (0, 1700), "departures")
        d2 = A.synthetic_data(T=2100, N=N)
        for k in D.STATUS_KEYS:
            arr = np.array(getattr(d, k)); arr2 = np.array(getattr(d2, k))
            arr[t0:] = arr2[t0:]
            setattr(d2, k, arr)
        for k in ("calendar", "weather"):
            setattr(d2, k, getattr(d, k))
        dd2 = D.DevData(d2, "cpu")
        v2 = dd2.view(fit_fold_state(d, 1700))
        x2, ctx2, _, _ = D.neural_inputs(v2, o, L, (0, 1700), "departures")
        with torch.no_grad():
            assert torch.allclose(m(x, ctx), m(x2, ctx2)), mid
        k = o[:, None] + torch.as_tensor(BC.H) - 1
        assert not mk[k >= 1700].any()                                     # no target at/after the window end is trained on


@pytest.mark.parametrize("mid", ["B13", "B14", "B15"])
def test_microbatch_accumulation_equivalence(mid, sup, dv):
    _, _, v = dv
    grads = []
    for mb in (1, 4):
        m, cfg = _model(mid, "arrivals", sup)
        accumulate(m, v, "arrivals", L, (0, 1700), torch.arange(1500, 1504), mb, amp=False)
        grads.append([p.grad.clone() for p in m.parameters()])
    assert all(torch.allclose(a, b, atol=1e-5, rtol=1e-4) for a, b in zip(*grads))


def test_checkpoint_resume_equals_uninterrupted(sup, dv, tmp_path):
    _, _, v = dv
    cfg = dict(C.model_config("B15"))
    make = lambda: MD.build(cfg, "departures", sup, N)
    org = np.arange(1500, 1532)
    m1, h1, _ = train_phase(make, v, "departures", cfg, (0, 1600), 2, 0, 8, tmp_path / "a", "inner", holdout=(1600, 1700), patience=2, origins=org, **QUIET)
    train_phase(make, v, "departures", cfg, (0, 1600), 1, 0, 8, tmp_path / "b", "inner", holdout=(1600, 1700), patience=2, origins=org, **QUIET)
    m2, h2, _ = train_phase(make, v, "departures", cfg, (0, 1600), 2, 0, 8, tmp_path / "b", "inner", holdout=(1600, 1700), patience=2, origins=org, **QUIET)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))
    assert len(h2) == 2 and (tmp_path / "b" / "inner_best.pt").exists()


def test_rep_metrics_detect_collapse():
    R = torch.randn(2, 50, 8)
    same = R[:, :1].expand(2, 50, 8).clone()
    a, b = DG.rep_metrics(R), DG.rep_metrics(same)
    assert b["mean_pairwise_cosine"] > 0.999 and a["mean_pairwise_cosine"] < 0.5 and b["across_station_variance"] < 1e-12


def test_c3_code_hash_unchanged():
    assert BC.code_hash() == C.C3_CODE_HASH, "C3B must not modify C3 code (completed C3 job keys would change)"


def _disk_cache(tmp_path, n, days, seed=0):
    r = np.random.default_rng(seed)
    (tmp_path / "retro").mkdir(parents=True, exist_ok=True); (tmp_path / "static").mkdir(parents=True, exist_ok=True)
    np.save(tmp_path / "retro/service_oos_day.npy", r.random((n, days)) < 0.03)
    pd.DataFrame(dict(station_id=["a"], start="", reopening="", tier=["confirmed"], validation_result="", duration_min=1.0,
                      node_index=[0], start_idx=[100.5], end_idx=[180.0])).to_csv(tmp_path / "retro/outage_intervals.csv", index=False)
    xy = r.random((n, 2)) * 3
    np.save(tmp_path / "static/distance_km.npy", np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)).astype(np.float32))
    return tmp_path


def test_end_to_end_profile_job_control_report(tmp_path):
    """Real job path on synthetic data: fold F1 ends exactly at the array end, inner window E-1344. Profile -> estimates ->
    diagnostic jobs for the three architectures -> B09 no-refit control from a fake C3 directory -> report and resume skip."""
    from src.baselines.runner import Runner
    from src.contract.populations import Populations
    from src.stgnn.runner import C3B
    full = A.synthetic_data(T=2304, N=N)
    cache = _disk_cache(tmp_path / "cache", N, 24)
    end = 2112
    tr = D.truncate(full, end)
    folds = {"F1": dict(train=(0, 1632), validation=(1632, 1728)), "F3": dict(train=(0, 2016), validation=(2016, end))}
    adj = _adj()
    base = Runner(tmp_path / "out", device="cpu", cd=tr, pops=Populations(cache, tr), folds=folds, dist_km=np.load(cache / "static/distance_km.npy"),
                  adj=adj, data_hash="synthetic", test=True, settings=dict(models=[], tasks=C.TASKS, folds=C.FOLDS), log=lambda *a: None)
    # fake C3 directory with a B09 inner checkpoint for (departures, F1)
    c3 = tmp_path / "c3"; src = c3 / "jobs/B09/departures/F1_s0"; (src / "ckpt").mkdir(parents=True)
    torch.manual_seed(1)
    torch.save(dict(model=nets.build(BC.model_config("B09"), "departures").state_dict(), epoch=2), src / "ckpt/inner_best.pt")
    cfg9 = dict(BC.model_config("B09")); cfg9["train"].update(max_epochs=8, patience=2)
    (src / "config.json").write_text(json.dumps(dict(cfg9, data_hash=base.data, split_hash=base.split, code_hash=C.C3_CODE_HASH)), encoding="utf-8")
    (src / "done.json").write_text(json.dumps(dict(best_epoch=2, epochs_inner=4, epoch_cap=8, seconds=1.0)), encoding="utf-8")
    pd.DataFrame(dict(phase="inner", epoch=[1, 2, 3, 4], holdout_loss=[0.5, 0.4, 0.45, 0.46])).to_csv(src / "curves.csv", index=False)
    (c3 / "jobs/B08/arrivals/F4_s0/ckpt").mkdir(parents=True); (c3 / "jobs/B08/arrivals/F4_s0/ckpt/inner_last.pt").write_bytes(b"x")
    S = dict(max_epochs=1, patience=1, units_per_hour=1.0, units_budget=1e6, c3_dir=str(c3), profile_steps=1, profile_warmup=0,
             diag_origins=4, tasks=("departures",))
    x = C3B(tmp_path / "out", device="cpu", settings=S, base=base, adj=adj, test=True, log=lambda *a: None)
    summ = x.profile()
    est = pd.read_csv(tmp_path / "out/profile/runtime_estimates.csv")
    assert len(est) == 3 * 2 and (tmp_path / "out/profile/PROFILING_REPORT.md").exists()
    for f in ("profiling_summary", "architecture_complexity", "gpu_memory", "throughput", "runtime_estimates"):
        assert (tmp_path / f"out/profile/{f}.csv").exists(), f
    au = json.loads((tmp_path / "out/reports/c3_ledger_audit.json").read_text(encoding="utf-8"))
    assert au["B09_done"] == 1 and au["B08"] == {"interrupted": 1}
    assert summ["units_budget"] == 1e6 and summ["recommended_schedule"] == "all 12 jobs, 5 epochs"
    assert x.control_job("departures", "F1") == "done"
    cd = json.loads((tmp_path / "out/jobs/B09NR/departures/F1_s0/done.json").read_text(encoding="utf-8"))
    assert cd["selection_matches_c3b_cap"] is False and cd["best_epoch_within_c3b_cap"] == 1   # cap 1 -> epoch 1, C3 selected 2
    assert x.control_job("departures", "F3") == "unavailable"
    for mid in ("B13", "B14", "B15"):
        assert x.run_job(mid, "departures", "F3") == "done", mid
    ctx = base.eval_ctx("F3", "departures")
    for mid in ("B13", "B14", "B15"):
        z = store.load_oof(tmp_path / "out", mid, "F3", "departures")
        assert np.array_equal(z["origins"], ctx.origins) and z["origins"][-1] == end - 1
        assert np.array_equal(z["masks"]["full"], ctx.masks["full"]) and np.isfinite(z["values"]).all() and (z["values"] > 0).all()
        jd = tmp_path / f"out/jobs/{mid}/departures/F3_s0"
        dn = json.loads((jd / "done.json").read_text(encoding="utf-8"))
        assert dn["best_epoch"] == 1 and (jd / "representations.npz").exists() and (jd / "ckpt/inner_best.pt").exists()
        assert (jd / "graph_learned.npz").exists() == (mid != "B13")
        assert x.run_job(mid, "departures", "F3") == "skipped"            # resume: completed jobs are never repeated
    z = x.report()
    assert z.exists() and (tmp_path / "out/UM-C3B_HANDOFF.md").exists()
    assert (tmp_path / "out/tables/learned_graph_stats.csv").exists()
