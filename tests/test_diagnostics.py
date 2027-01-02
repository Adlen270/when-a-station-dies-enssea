"""UM-C4 diagnostics tests: statistics, probes (cross-fitting leakage), artifact verification policy, budget/resume/failure
handling, report rebuild, and (with the real station-subset cache) hooked inputs, corruption semantics and an end-to-end run.
Real-cache tests use $C4_SUBSET_CACHE (16 real stations, all rows); the end-to-end test additionally needs C4_E2E=1."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
os.environ.setdefault("C1_ALLOW_CPU", "1")

from src.diagnostics import artifacts as AR, common as U, config as C, probes as PR, report as RP, runner as RN  # noqa: E402
from src.diagnostics.probabilistic import pit_hist  # noqa: E402
from src.diagnostics.temporal import pacf_from_acf  # noqa: E402

SUB = os.environ.get("C4_SUBSET_CACHE", "")
needs_cache = pytest.mark.skipif(not (SUB and Path(SUB, "manifest.json").exists()), reason="needs $C4_SUBSET_CACHE")


# ------------------------------------------------------------------ statistics
def test_pacf_ar1():
    phi = 0.6
    r = phi ** np.arange(9)
    p = pacf_from_acf(r, 8)
    assert abs(p[0] - phi) < 1e-9 and np.abs(p[1:]).max() < 1e-9


def test_pit_uniform_under_correct_poisson():
    rng = np.random.default_rng(0)
    mu = rng.gamma(2, 1, 40000); y = rng.poisson(mu)
    h = pit_hist(y, mu)
    assert abs(h.sum() - 1) < 1e-9 and np.abs(h - 0.1).max() < 0.01


def test_pit_detects_overdispersion():
    rng = np.random.default_rng(1)
    mu = np.full(40000, 3.0); y = rng.negative_binomial(1.0, 1 / (1 + 3.0), 40000)
    h = pit_hist(y, mu)
    assert h[0] > 0.13 and h[-1] > 0.13                                       # U-shape


def test_paired_gain_and_classify():
    rng = np.random.default_rng(0)
    sb = rng.uniform(90, 110, 31); cb = np.full(31, 100.0)
    est, lo, hi = U.paired_rel_gain(sb * 0.95, cb, sb, cb, 200)
    assert abs(est - 0.05) < 1e-9 and lo <= est <= hi
    assert C.classify({"F1": .03, "F2": .02, "F3": .04, "F4": .02}, {f: (0.01, 0.05) for f in "F1 F2 F3 F4".split()}) == "supported_candidate"
    assert C.classify({"F1": .03, "F2": .02}, {f: (0.01, 0.05) for f in ("F1", "F2")}) == "requires_C5_confirmation"
    assert C.classify({"F1": -.01, "F2": -.02, "F3": -.01, "F4": -.03}, {f: (-0.04, -0.001) for f in "F1 F2 F3 F4".split()}) == "rejected"
    assert C.classify({"F1": .03, "F2": -.02, "F3": .004, "F4": .0}, None) == "inconclusive"


def test_fit_glm_recovers_poisson_coefficients():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(20000, 2, generator=g)
    y = torch.poisson(torch.exp(0.3 + 0.5 * X[:, 0] - 0.2 * X[:, 1]), generator=g)
    P = PR.fit_glm(X, y, torch.ones(20000, dtype=torch.bool), "poisson", ridge=0.0, iters=100)
    b = (P["beta"][:, 0] / P["sd_x"]).numpy()
    assert np.allclose(b, [0.5, -0.2], atol=0.03)


class _Stub:
    """Minimal Features stand-in: one causal feature (a fixed random per-origin value)."""
    def __init__(s, N, origins):
        s.dev = torch.device("cpu"); s.D = type("D", (), {"N": N, "T": int(max(origins)) + 13})
        s.v = {int(o): np.random.default_rng(int(o)).normal(size=(N, 1)).astype(np.float32) for o in origins}

    def build(s, groups, o, h):
        return torch.as_tensor(np.stack([s.v[int(x)] for x in o.tolist()]))


def test_correction_probe_is_cross_fitted():
    """Predictions for a week never depend on that week's outcomes (alternating-week cross-fitting)."""
    a, n, N = 17376, 672 * 4, 5
    o = np.arange(a, a + n)
    rng = np.random.default_rng(0)
    y = rng.poisson(2.0, (n, 4, N)).astype(np.int16)
    k = dict(origins=o, y=y, masks={"full": np.ones((n, 4, N), bool)})
    base = np.full((n, 4, N), 2.0, np.float32)
    F = _Stub(N, o)
    p1 = PR.correction_probe(F, ["x"], 1, 0, k, base, a, iters=20)
    part = PR.week_split(o, a)
    y2 = y.copy(); y2[part == 1] = rng.poisson(9.0, y2[part == 1].shape)          # change outcomes of the odd weeks only
    p2 = PR.correction_probe(F, ["x"], 1, 0, dict(k, y=y2), base, a, iters=20)
    assert np.allclose(p1[part == 1], p2[part == 1])                              # their predictions come from even-week fits
    assert not np.allclose(p1[part == 0], p2[part == 0])


@pytest.mark.parametrize("task", ["departures", "arrivals", "status"])
def test_f4_masked_target_boundary(task):
    """Real F4 length and final origins, but tiny station dimension: no GPU OOB.
    Compare *all* eligible cells, and fail closed if any masked tail is marked valid.
    """
    from types import SimpleNamespace
    T, N = 29184, 3
    o = np.arange(T - 20, T, dtype=np.int64)
    raw = o[:, None] + np.array(C.H)[None] - (task != "status")
    mask = np.broadcast_to((raw < T)[..., None], (len(o), len(C.H), N)).copy()
    D = SimpleNamespace(T=T, N=N, flows=torch.arange(T * N * 2).reshape(T, N, 2).float(),
                        cls=(torch.arange(T * N).reshape(T, N) % 3).to(torch.int8))
    y = np.full(mask.shape, -1, dtype=np.float32)
    ix, safe = U.eligible_target_indices(o, C.H, task, mask, T, 26208)
    assert (safe < T).all() and np.array_equal(ix, raw)
    for hi in range(len(C.H)):
        rows = mask[:, hi].any(-1)
        ds = D.cls if task == "status" else D.flows[..., C.FLOW.index(task)]
        y[rows, hi] = ds[ix[rows, hi]].numpy()
        assert RN.compare_target_rows(D, task, dict(y=y, masks={"full": mask}), hi, ix)
    # A genuine alignment change remains detected, and eligible OOB stops on CPU.
    y[0, 0, 0] += 1
    assert not RN.compare_target_rows(D, task, dict(y=y, masks={"full": mask}), 0, ix)
    bad = mask.copy(); bad[-1, -1, 0] = True
    with pytest.raises(AR.Critical, match="eligible"):
        U.eligible_target_indices(o, C.H, task, bad, T, 26208)


def test_f4_residual_calendar_and_direct_probe():
    from types import SimpleNamespace
    from src.diagnostics import residuals as RES
    T, N = 29184, 2
    o = np.arange(T - 20, T, dtype=np.int64)
    raw = o[:, None] + np.array(C.H)[None] - 1
    m = np.broadcast_to((raw < T)[..., None], (len(o), len(C.H), N)).copy()
    D = SimpleNamespace(T=T, N=N, flows=torch.ones(T, N, 2), fv=torch.ones(T, dtype=torch.bool),
                        key=torch.arange(T) % 288, np_hour=np.arange(T) % 24,
                        np_daytype=np.arange(T) % 3)
    st = dict(mean=np.ones(N), zero=np.zeros(N), cap=np.ones(N), q95=np.ones(N))
    k = dict(origins=o, task="departures", y=np.ones(m.shape, np.float32), masks={"full": m})
    g = RES.groups(SimpleNamespace(D=D), k, st)
    assert g["hour_block"].shape == m.shape and g["daytype"].shape == m.shape

    class Stub:
        dev = torch.device("cpu")
        j, E = 0, 26208
        def __init__(s):
            s.D = D
        def build(s, groups, oo, h):
            # Same future-calendar lookup as the original direct probe.
            return (D.key[oo + h - 1].float() / 288)[:, None, None].expand(-1, N, 1)

    F = Stub()
    p, _ = PR.direct_probe(F, ["profile"], 12, (26000, 26208), o, stride=8, iters=2, eval_mask=m[:, -1])
    assert np.isfinite(p).all() and (p[m[:, -1]] > 0).all() and (p[~m[:, -1]] == 0).all()


def test_f4_residual_correction_skips_ineligible_tail():
    T, N, h = 29184, 2, 12
    o = np.arange(T - 2 * 672, T, dtype=np.int64)
    raw = o[:, None] + h - 1
    m = np.broadcast_to((raw < T)[..., None], (len(o), 1, N)).copy()
    rng = np.random.default_rng(1)
    k = dict(origins=o, y=rng.poisson(2, m.shape).astype(np.int16), masks={"full": m})
    base = np.full(m.shape, 2.0, np.float32)

    class Stub(_Stub):
        def build(s, groups, oo, h):
            assert (oo + h - 1 < T).all(), "masked target must never reach the feature lookup"
            return super().build(groups, oo, h)

    F = Stub(N, o)
    F.D.T = T
    p = PR.correction_probe(F, ["x"], h, 0, k, base, int(o[0]), stride=12, iters=2)
    assert np.isfinite(p).all() and (p[m[:, 0]] > 0).all() and (p[~m[:, 0]] == 0).all()


# ------------------------------------------------------------------ artifacts policy (synthetic store)
def _mk_store(root, models, fold="F1", task="departures", n=8, N=3, corrupt=None, y=None):
    from src.baselines import store
    root = Path(root)
    o = np.arange(17376, 17376 + n)
    rng = np.random.default_rng(0)
    y = rng.poisson(1.0, (n, 4, N)).astype(np.int16) if y is None else y
    m = np.ones((n, 4, N), bool)
    store.save_targets(root, fold, task, o, y, {"full": m, "operational": m})
    for mid in models:
        p = rng.gamma(1, 1, (n, 4, N)).astype(np.float32)
        if corrupt == mid:
            p[0, 0, 0] = np.nan
        pp = store.save_oof(root, mid, fold, task, 0, o, p, dict(model=mid), "float32")
        store.append_manifest(root, pp, dict(model=mid, fold=fold, task=task, seed=0, shape="x", dtype="float32", job_key="k"))
        jd = root / "jobs" / mid / task / f"{fold}_s0"; jd.mkdir(parents=True, exist_ok=True)
        (jd / "done.json").write_text(json.dumps(dict(prediction_file=pp.relative_to(root).as_posix())), encoding="utf-8")
        (jd / "config.json").write_text(json.dumps(dict(code_hash=C.C3_CODE_HASH)), encoding="utf-8")
        mae = np.abs(p - y)[m.astype(bool)].reshape(n, 4, N)
        pd.DataFrame([dict(horizon=h, population="full", metric="mae", value=float(np.nanmean(np.abs(p[:, i] - y[:, i]))))
                      for i, h in enumerate(C.H)]).to_csv(jd / "metrics.csv", index=False)
    return y


def test_artifacts_verify_and_exclude(tmp_path):
    _mk_store(tmp_path / "c3", ["B05", "B09"], corrupt="B09")
    a = AR.Artifacts(dict(c3_dir=str(tmp_path / "c3"), c3b_dir=str(tmp_path / "none"), verify_hashes=True), log=lambda *_: None)
    df, summ = a.audit()
    assert set(df.state) == {"done"} and summ["roots"]["C3B"] is None
    k = a.load("F1", "departures", ("B05", "B09"))
    assert "B05" in k["preds"] and "B09" not in k["preds"]                      # non-finite value -> excluded, recorded
    assert any("invalid" in f["reason"] for f in a.failures)


def test_artifacts_sha_and_metric_mismatch(tmp_path):
    _mk_store(tmp_path / "c3", ["B05", "B06"])
    mp = tmp_path / "c3/predictions/MANIFEST.csv"
    m = pd.read_csv(mp); m.loc[m.model == "B05", "sha256"] = "0" * 64; m.to_csv(mp, index=False)
    met = tmp_path / "c3/jobs/B06/departures/F1_s0/metrics.csv"
    d = pd.read_csv(met); d["value"] += 0.5; d.to_csv(met, index=False)
    a = AR.Artifacts(dict(c3_dir=str(tmp_path / "c3"), c3b_dir=None, verify_hashes=True), log=lambda *_: None)
    a.audit()
    k = a.load("F1", "departures", ("B05", "B06"))
    assert k["preds"] == {}
    rs = " ".join(f["reason"] for f in a.failures)
    assert "sha256" in rs and "not reproduced" in rs


def test_artifacts_critical_on_target_mismatch(tmp_path):
    y = _mk_store(tmp_path / "c3", ["B05"])
    y2 = y.copy(); y2[0, 0, 0] += 1
    _mk_store(tmp_path / "c3b", ["B13"], y=y2)
    a = AR.Artifacts(dict(c3_dir=str(tmp_path / "c3"), c3b_dir=str(tmp_path / "c3b")), log=lambda *_: None)
    a.audit()
    with pytest.raises(AR.Critical):
        a.load("F1", "departures", ("B05", "B13"))


def test_artifacts_missing_and_interrupted(tmp_path):
    _mk_store(tmp_path / "c3", ["B05"])
    (tmp_path / "c3/jobs/B08/departures/F1_s0/ckpt").mkdir(parents=True)
    torch.save({}, tmp_path / "c3/jobs/B08/departures/F1_s0/ckpt/inner_last.pt")
    a = AR.Artifacts(dict(c3_dir=str(tmp_path / "c3")), log=lambda *_: None)
    df, _ = a.audit()
    assert df.set_index("model").loc["B08", "state"] == "interrupted"
    assert a.load("F2", "departures", ("B05",)) is None                          # no target file for F2


# ------------------------------------------------------------------ orchestration (budget, failure, resume, report)
class _FakeCtx:
    def __init__(s, out, S):
        s.out, s.S, s.log = Path(out), dict(C.SETTINGS, **S), (lambda *_: None)
        s.budget = RN.Budget(out, s.S, __import__("time").time())
        s.progress_p = s.out / "progress.json"; s.progress = {}
        s.art = type("A", (), {"failures": []})(); s.keep = {}

    mark = RN.Ctx.mark

    def free(s):
        pass


def test_diagnostic_failure_budget_resume_and_report(tmp_path, monkeypatch):
    calls = []

    def ok(ctx):
        calls.append("A")
        return [U.finding("X1", "A", "m", "e", "mean 0.02", "s", "u", "r", "c", "mod", "ctl", "low", "d", "supported_candidate")], []

    def boom(ctx):
        raise ValueError("optional failure")

    def crit(ctx):
        raise AR.Critical("leak")
    table = {"A": ok, "G": boom}
    monkeypatch.setattr(RN, "entry", lambda inv: table[inv])
    (tmp_path / "preflight").mkdir()
    ctx = _FakeCtx(tmp_path, dict(run=("A", "G")))
    st = RN.diagnostic(ctx)
    assert st == {"A": "done", "G": "failed"} and "traceback" in ctx.progress["G"]
    st2 = RN.diagnostic(ctx)                                                     # resume: A skipped, G retried
    assert st2["A"] == "done (resumed)" and calls == ["A"]
    ctx2 = _FakeCtx(tmp_path, dict(run=("A",), units_budget=0.0001))            # budget exhausted
    ctx2.progress = {}
    assert RN.diagnostic(ctx2) == {"A": "budget_stop"}
    table["A"] = crit
    ctx3 = _FakeCtx(tmp_path, dict(run=("A",), resume=False))
    with pytest.raises(AR.Critical):
        RN.diagnostic(ctx3)
    ctx.mark("A", status="done", findings=ok(None)[0], figures=[])
    r = RP.build(tmp_path, log=lambda *_: None)
    assert r["register"] == 1 and Path(r["review_zip"]).exists()
    reg = pd.read_csv(tmp_path / "report/architecture_discovery_register.csv")
    assert set(RP.FIELDS) <= set(reg.columns)


def test_paper_map_complete():
    keys = {p["key"] for p in C.PAPERS}
    assert {"Shao2022_STID", "Shao2022_D2STGNN", "Cini2023_local", "Cini2022_SGP", "Cini2023_sparse", "Lin2018_bike", "Standley2020",
            "Fifty2021_TAG", "Yu2020_PCGrad", "Marisca2024", "Czado2009"} == keys
    assert all(p["insight"] and p["experiments"] and p["limitation"] for p in C.PAPERS)


def test_c3_code_hash_unchanged():
    from src.baselines import config as BC
    assert BC.code_hash() == C.C3_CODE_HASH


# ------------------------------------------------------------------ real station-subset cache
@needs_cache
def test_hooked_inputs_equal_c3_and_transforms():
    from src.baselines.data import neural_inputs
    from src.baselines.runner import Runner
    from src.diagnostics import engine as EN
    from src.validation import robustness as RB
    R = Runner(Path(SUB).parent / "_c4_rt", SUB, device="cpu", log=lambda *_: None, settings=dict(models=[]))
    for fold in C.FOLDS:
        E = R.folds[fold]["train"][1]; per = tuple(R.folds[fold]["validation"])
        v = R.dd.view(R.fold_state(E))
        o = torch.as_tensor([per[0], per[1] - 1], dtype=torch.long)                # first and last origins of the outer month
        for task in ("departures", "arrivals", "status"):
            a = neural_inputs(v, o, 96, per, task); b = EN.inputs_hooked(v, o, 96, per, task)
            assert all(torch.equal(x, y) for x, y in zip(a, b))
    x0, _, y0, m0 = EN.inputs_hooked(v, o, 96, per, "departures")
    x1, _, y1, m1 = EN.inputs_hooked(v, o, 96, per, "departures", EN.occlusion_hook(4, "both"))
    assert torch.equal(y0, y1) and torch.equal(m0, m1)                             # targets untouched
    assert (x1[:, :, -4:, 2] == 0).all() and torch.equal(x1[:, :, :-4], x0[:, :, :-4])
    dist = R.dist
    w = __import__("src.contract.spec", fromlist=["x"]).WindowSpec(lookback=96, tasks=("departures",))
    bt = v.batch(o, "p", w, splits={"p": per})
    hb = EN.scenario_hook("spatial_cluster", dict(radius_km=1.0, n_centres=3, hours=3), dist)(dict(bt), o)
    nb = {k_: (t.cpu().numpy() if torch.is_tensor(t) else t) for k_, t in bt.items()}
    nb["origin"] = o.numpy()
    ref = RB.corrupt_batch(nb, "spatial_cluster", 0, dist, radius_km=1.0, n_centres=3, hours=3)
    for key in ("m_status_in", "x_status", "x_rel", "x_status_class"):
        assert np.array_equal(hb[key].cpu().numpy(), ref[key]), key


@needs_cache
@pytest.mark.skipif(os.environ.get("C4_E2E") != "1", reason="set C4_E2E=1 (builds a fixture, several minutes on CPU)")
def test_end_to_end_subset(tmp_path):
    import c4_fixture as FX
    FX.build(SUB, tmp_path / "fx", folds=("F1",), c3_models=("B02", "B05", "B06", "B09"))
    full_root = os.environ.get("URBAN_MOBILITY_DATA_ROOT", "C:/Users/USER/Downloads/UrbanMobility")
    root, _ = FX.fake_root(SUB, full_root, tmp_path / "root")
    D = FX.c1data(SUB, root)
    S = dict(c3_dir=str(tmp_path / "fx/c3"), c3b_dir=str(tmp_path / "fx/c3b"), folds=("F1",), probe_iters=5, boot=20, pilot_steps=2,
             pilot_probe_every=1, pilot_batch=2, occlusion_folds=("F1",), infer_stride=48, fit_days=7, graph_k=4, probe_stride=8,
             run=("A", "G", "E", "H_obs", "B", "C", "F", "D", "B_occlusion", "C_replacement", "H_corruption"))
    ctx, res = RN.execute("default", SUB, root, "cpu", tmp_path / "drive", S, log=lambda *_: None, data=D)
    assert all(v == "done" for v in res["status"].values()), res["status"]
    ctx2, res2 = RN.execute("report", SUB, root, "cpu", tmp_path / "drive", S, log=lambda *_: None, data=D)
    assert res2["report"]["register"] == res["report"]["register"] > 0
    rep = pd.read_csv(tmp_path / "drive/preflight/checkpoint_reproduction.csv")
    assert rep.ok.all()


# ------------------------------------------------------------------ ChatGPT review corrections (2026-12-26)
def _f(fid, status="supported_candidate", unc="paired day-block bootstrap"):
    return U.finding(fid, "X", "m", "e", "mean 0.05", "s", unc, "4/4 folds positive", "c", "mod", "ctl", "low", "accept", status)


def test_retrospective_evidence_is_capped_and_labelled():
    for fid in ("C4-B5", "C4-B6", "C4-C-geo", "C4-E2", "C4-F1", "C4-F-gate-calendar"):
        f = _f(fid)
        assert f["evidence_class"] == "retrospective_exploratory" and f["status"] == "requires_C5_confirmation"
        assert f["status_before_cap"] == "supported_candidate" and f["confirmatory"] is False
        assert f["decision"].startswith("retrospective exploratory only")
    f = _f("C4-B3")                                                              # chronological direct probe: not capped
    assert f["evidence_class"] == "chronological_exploratory" and f["status"] == "supported_candidate" and f["confirmatory"] is False


def test_uncertainty_protocol_labelled_exploratory():
    assert _f("C4-B3")["uncertainty_protocol"].startswith("exploratory")
    assert _f("C4-A1", "descriptive", "descriptive")["uncertainty_protocol"].startswith("none")


def test_report_caps_results_saved_without_review_fields(tmp_path):
    legacy = {k: v for k, v in _f("C4-B5").items() if k not in ("evidence_class", "status_before_cap", "uncertainty_protocol", "confirmatory")}
    legacy["status"] = "supported_candidate"
    (tmp_path / "progress.json").write_text(json.dumps({"B": dict(status="done", findings=[legacy], figures=[])}), encoding="utf-8")
    RP.build(tmp_path, log=lambda *_: None)
    reg = pd.read_csv(tmp_path / "report/architecture_discovery_register.csv")
    r = reg.iloc[0]
    assert r.status == "requires_C5_confirmation" and r.evidence_class == "retrospective_exploratory" and not r.confirmatory
    assert "exploratory" in (tmp_path / "report/UM-C4_REPORT.md").read_text(encoding="utf-8").split("Budget")[0]


def test_budget_gate_uses_measured_estimates(tmp_path, monkeypatch):
    ran = []

    def ok(ctx):
        ran.append(ctx.cur)
        return [], []
    monkeypatch.setattr(RN, "entry", lambda inv: (lambda ctx: (setattr(ctx, "cur", inv), ok(ctx))[1]))
    (tmp_path / "preflight").mkdir()
    (tmp_path / "preflight/preflight.json").write_text(json.dumps(dict(estimates_minutes={"A": 1.0, "B": 500.0, "G": 2.0})), encoding="utf-8")
    ctx = _FakeCtx(tmp_path, dict(run=("A", "G", "B")))                         # ~154 min budget, 12 min reserve
    st = RN.diagnostic(ctx)
    assert st == {"A": "done", "G": "done", "B": "skipped_budget"} and ran == ["A", "G"]
    assert "estimated" in ctx.progress["B"]["message"]
    # calibration: completed investigations that ran 10x slower than estimated scale the remaining plans up (never down)
    ctx.progress = {"A": dict(status="done", seconds=600.0)}
    pm, calib = RN.planned_minutes(ctx, "G", {"A": 1.0, "G": 2.0})
    assert calib == 10.0 and abs(pm - 2.0 * 10 * ctx.S["estimate_margin"]) < 1e-9
    ctx.progress = {"A": dict(status="done", seconds=6.0)}
    assert RN.planned_minutes(ctx, "G", {"A": 1.0, "G": 2.0})[1] == 1.0
