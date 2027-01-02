"""UM-FINAL campaign tests (synthetic data on CPU; a real-cache boundary test runs if the 16-station development subset exists).

The synthetic environment builds genuine C3 (B02/B05/B09) and C5 (A1/A2/A3, 1 epoch) references with the frozen runners, then
drives the production campaign path: master.execute preflight -> campaign (C5G, C5R, C6, freeze, sealed validation, selection) ->
refused final test (no approval / wrong hash / tampered checkpoint) -> approved final test -> report; plus resume, budget skips,
input-corruption, stale-status and transition-anchor causality, cached-core identity and the comparison rules.
Official validation/test rows exist only in the synthetic data here.
"""

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.architectures import config as AC  # noqa: E402
from src.architectures import features as FT  # noqa: E402
from src.architectures import models as M  # noqa: E402
from src.baselines import data as D  # noqa: E402
from src.baselines.data import P0  # noqa: E402
from src.campaign import config as C  # noqa: E402
from src.campaign import core as CO  # noqa: E402
from src.campaign import ledger as LG  # noqa: E402
from src.campaign import stats as SS  # noqa: E402
from src.campaign.inputs import bank_features_st, scenario_mask, stale_view  # noqa: E402
from src.validation import audit as A  # noqa: E402
from src.validation.preprocess import fit_fold_state  # noqa: E402

N_ST, T_FULL, DEV, VAL_END = 8, 2304, 2112, 2208
PERIODS = dict(validation=(DEV, VAL_END), test=(VAL_END, T_FULL))
FOLDS = {f"F{i + 1}": dict(train=(0, e), validation=(e, e + 96 if i < 3 else DEV)) for i, e in enumerate((1632, 1728, 1824, 2016))}


def _disk_cache(p, N, days, seed=0):
    r = np.random.default_rng(seed)
    (p / "retro").mkdir(parents=True, exist_ok=True); (p / "static").mkdir(parents=True, exist_ok=True)
    np.save(p / "retro/service_oos_day.npy", r.random((N, days)) < 0.03)
    pd.DataFrame(dict(station_id=["a"], start="", reopening="", tier=["confirmed"], validation_result="", duration_min=1.0,
                      node_index=[0], start_idx=[100.5], end_idx=[180.0])).to_csv(p / "retro/outage_intervals.csv", index=False)
    xy = r.random((N, 2)) * 3
    dist = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)).astype(np.float32)
    np.save(p / "static/distance_km.npy", dist)
    return p, dist


def _knn(dist, k=2):
    a = np.zeros_like(dist)
    for i in range(len(dist)):
        j = np.argsort(dist[i])[1:k + 1]
        a[i, j] = 1.0 / k
    return a


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Synthetic full data (dev + 'validation' + 'test'), C3 and C5 references, campaign settings."""
    from src.architectures.runner import C5Runner
    from src.baselines.runner import Runner
    from src.contract.populations import Populations
    torch.set_num_threads(2)
    ref = os.environ.get("CAMPAIGN_TEST_REF")                               # optional persisted reference (same code => same outputs)
    tmp = Path(ref) if ref else tmp_path_factory.mktemp("campaign")
    tmp.mkdir(parents=True, exist_ok=True)
    full = A.synthetic_data(T=T_FULL, N=N_ST)
    cache, dist = _disk_cache(tmp / "cache", N_ST, T_FULL // 96)
    adj = _knn(dist)
    dev = D.truncate(full, DEV)
    base = dict(device="cpu", dist_km=dist, adj=adj, data_hash="synthetic", test=True, folds=FOLDS)
    kw = dict(base, cd=dev, pops=Populations(cache, dev))
    c3 = Runner(tmp / "c3", log=lambda *a: None, settings=dict(models=["B02", "B05", "B09"], max_epochs=1, patience=1), **kw)
    for task in C.TASKS:
        for f in FOLDS:
            for mid in ("B02", "B05", "B09"):
                assert c3.run_job(mid, task, f, 0, gate=False) in ("done", "skipped")
    c5 = C5Runner(tmp / "c5", log=lambda *a: None, settings=dict(models=("A1", "A2", "A3"), capacity="reduced", max_epochs=1, patience=1,
                                                                  budget_gpu_hours=None, c3_dir=str(tmp / "c3"), approved_full=True), **kw)
    for mid in ("A1", "A2", "A3"):
        for task in C.TASKS:
            for f in FOLDS:
                assert c5.run_job(mid, task, f, 0, gate=False) in ("done", "skipped")
    runs = tmp_path_factory.mktemp("runs")
    od = np.random.default_rng(1).poisson(2.0, (4, N_ST, N_ST)).astype(np.float32)
    np.savez(tmp / "fold_od.npz", od=od, bounds=np.array([1632, 1728, 1824, 2016, DEV]))
    S = dict(c3_dir=str(tmp / "c3"), c5_dir=str(tmp / "c5"), fold_od=str(tmp / "fold_od.npz"), stage_cu={k: 500.0 for k in C.STAGES},
             units_before=None, require_balance=False, profile_steps=2, approved_campaign=True, storage_extra_gb=0.0, check_artifact_sha=True, refit=True,
             extra_seed=True)
    sealed = dict(base, cd_full=full, periods=PERIODS, pops_factory=lambda cd: Populations(cache, cd))
    return dict(tmp=runs, ref=tmp, full=full, dev=dev, cache=cache, kw=kw, S=S, sealed=sealed, c5=c5)


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    """One epoch everywhere (the registered values are 2 / 4); everything else is the production configuration."""
    monkeypatch.setitem(C.BRANCH, "epochs", 1)
    monkeypatch.setitem(C.PROBE, "epochs", 1)
    monkeypatch.setitem(C.REP, "epochs", 1)
    monkeypatch.setitem(C.REP, "threshold_origins", 64)
    monkeypatch.setattr(C, "C5_EPOCHS", 1)
    monkeypatch.setattr(C, "C5_PATIENCE", 1)
    monkeypatch.setattr(C, "N_BOOT", 200)


# ------------------------------------------------------------------ inputs, core, causality
def test_station_bank_equals_c5_bank_and_corruption_is_local(world):
    dev = world["dev"]
    dd = D.DevData(dev, "cpu")
    v = dd.view(fit_fold_state(dev, 2016))
    banks = FT.make_banks(dd, C.TASKS)
    t = torch.tensor([2016, 2017, 2100])
    for task in C.TASKS:
        fm = torch.ones(3, 96, dtype=torch.bool); fm[:, -5:] = False
        a = FT.bank_features(v, dd, banks, t, task, 2016, fm)
        b = bank_features_st(v, dd, banks, t, task, 2016, fm[:, :, None].expand(3, 96, N_ST))
        assert all(torch.equal(a[k], b[k]) for k in a), task
    keep, _ = scenario_mask("station_missing20_3h", t, N_ST, 96, None, 0)
    b0 = bank_features_st(v, dd, banks, t, "departures", 2016)
    b1 = bank_features_st(v, dd, banks, t, "departures", 2016, keep)
    hit = (~keep[0, -1]).numpy()
    if hit.any():
        assert torch.equal(b0["loc"][:, ~hit], b1["loc"][:, ~hit])               # other stations untouched
        assert (b1["loc"][:, hit, -12:] == 0).all() and float(b1["q"][:, hit].max()) <= 4 / 16   # last 12 of 16 local bins removed


def test_scenarios_and_stale_view(world):
    t = torch.arange(3)
    k1, s1 = scenario_mask("network_gap_1h", t, N_ST, 96)
    assert s1 == 0 and not k1[:, -4:].any() and k1[:, :-4].all()
    k2, _ = scenario_mask("contiguous_gap_6h", t, N_ST, 96)
    assert not k2[:, -24:].any()
    comm = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    k3, _ = scenario_mask("clustered_missing_3h", t, N_ST, 96, comm, 0)
    hit = ~k3[0, -1].numpy()
    assert hit.any() and all(hit[comm == c].all() or not hit[comm == c].any() for c in range(4))
    _, k = scenario_mask("stale_status_2h", t, N_ST, 96)
    dd = D.DevData(world["dev"], "cpu")
    v = dd.view(fit_fold_state(world["dev"], 2016))
    sv = stale_view(v, k)
    assert torch.equal(sv.t["status_class"][P0 + 500], v.t["status_class"][P0 + 500 - k]) and sv.t["flows"] is v.t["flows"]
    with pytest.raises(ValueError):
        scenario_mask("unknown", t, N_ST, 96)


def test_core_forward_equals_model_and_reproduces_stored_oof(world):
    from src.campaign.runner import CampaignRunner
    r = CampaignRunner(world["tmp"] / "core_out", log=lambda *a: None, settings=world["S"], **world["kw"])
    for task in ("arrivals", "status"):
        ck = r.c5_ckpt("A3", "F4", task)
        model, _ = CO.load_core(r, "F4", task, ck)
        cache = CO.build_cache(r, "F4", task, model)
        rep = CO.reproduce_check(cache, r.c5_oof("A3", "F4", task), task, n=96)
        assert rep["ok"], rep
        o = torch.tensor([10, 900, 2050])
        b, _, _ = FT.c5_inputs(r.dd.view(r.fold_state(2016)), r.dd, r.banks(), o, (0, DEV), task, 2016)
        with torch.no_grad():
            ref = model(b).float()
        sc = cache.score[o]
        assert torch.allclose(ref, sc[..., None] if task != "status" else sc, atol=1e-5)


def test_transition_anchor_is_causal(world):
    from src.campaign.c6 import TransitionBank
    dev = world["dev"]
    dd = D.DevData(dev, "cpu")
    tb = TransitionBank(dd, dd.T)
    t = torch.tensor([1000, 1500])
    a0 = tb.anchor(t, 1632)
    assert torch.isfinite(a0).all() and torch.allclose(a0.exp().sum(-1), torch.ones_like(a0[..., 0]), atol=1e-3)
    cd2 = D.truncate(dev, DEV)
    cd2.status_class = np.array(dev.status_class).copy()
    cd2.status_class[1100:] = (cd2.status_class[1100:] + 1) % 3                     # change the future only
    tb2 = TransitionBank(D.DevData(cd2, "cpu"), cd2.T)
    assert torch.equal(a0[:1], tb2.anchor(t[:1], 1632))                              # origin 1000 unaffected by rows >= 1100


def test_branch_probe_rep_forward_shapes_and_nonfinite_guard(world):
    from src.campaign import probes as PR
    from src.campaign import reps as RP
    br = CO.Branch(16, 1, "geo", N_ST, *M.graph_controls(_knn(np.load(world["cache"] / "static/distance_km.npy")), None, "geo"))
    a, q = torch.randn(2, N_ST, 16), torch.rand(2, N_ST)
    assert br(a, q).shape == (2, N_ST, 4, 1)
    br.set_graph("network")
    assert torch.isfinite(br(a, q)).all()
    assert PR.Probe(1)(a, q, torch.randn(2, N_ST, PR.N_OWN), torch.randn(2, N_ST, PR.N_NB)).shape == (2, N_ST, 4, 1)
    dd = D.DevData(world["dev"], "cpu")
    v = dd.view(fit_fold_state(world["dev"], 2016))
    banks = FT.make_banks(dd, C.TASKS)
    th = RP.thresholds(v, 2016)
    for rid, rep in C.REPS.items():
        net = RP.RepNet([rep], "departures", N_ST, th)
        out = net(RP.batch(v, dd, banks, torch.tensor([700, 2050]), "departures", 2016, rep["L"]))
        assert out.shape == (2, N_ST, 4, 1) and torch.isfinite(out).all(), rid
    from src.baselines import monitor
    bad = np.ones((3, 4, N_ST), np.float32); bad[0, 0, 0] = np.nan
    with pytest.raises(Exception):
        monitor.check_predictions(bad, np.ones_like(bad, bool), "departures", rate_model=True)


# ------------------------------------------------------------------ ledger and statistics
def test_ledger_stage_caps_reserve_and_setup_attribution(tmp_path):
    clock = [0.0]
    S = dict(C.SETTINGS, stage_cu={"C5G": 2.73, "C5R": 2.73, "C6": 2.73, "C7": 2.73}, units_before=16.0, reserve_cu=15.0,
             balance_at_approval=None)
    L = LG.Ledger(tmp_path / "l.json", S, session="s1", t0=0.0, clock=lambda: clock[0])
    clock[0] = 60.0
    L.begin("C5G")                                                        # setup minute charged to the first stage
    assert abs(L.spent_h("C5G") - 60 / 3600) < 1e-9
    with pytest.raises(LG.BudgetSkip, match="stage cap"):
        L.gate("C5G", 3600)                                               # 1 h x 1.25 > remaining of a 1 h cap
    with pytest.raises(LG.BudgetSkip, match="protected reserve"):
        L.gate("C5G", 1500)                                               # fits the stage, but 16 - 0.54 h x 2.73 < 15 CU reserve
    assert L.gate("C5G", 300) > 0                                         # small unit fits both gates
    Lm = LG.Ledger(tmp_path / "m.json", dict(S, balance_at_approval=26.0, reserve_cu=0.0), session="m", t0=0.0, clock=lambda: clock[0])
    Lm.begin("C5G")                                                       # measured spend 26 - 16 = 10 CU of the 10.92 CU total
    with pytest.raises(LG.BudgetSkip, match="campaign budget"):
        Lm.gate("C5G", 1200)                                              # 10 + 1200 s x 1.25 x 2.73 CU/h = 11.14 > 10.92 CU
    assert Lm.reconcile(16.0)["measured_campaign_cu"] == 10.0
    L2 = LG.Ledger(tmp_path / "l.json", S, session="s2", t0=0.0, clock=lambda: clock[0])
    assert abs(L2.spent_h("C5G") - 60 / 3600) < 1e-9                       # cumulative across sessions
    L.unit("C5G", "u1", "skipped_budget"); L.unit("C5G", "u1", "done", 5.0); L.unit("C5G", "u1", "failed")
    assert [u["outcome"] for u in L.d["units"] if u["uid"] == "u1"] == ["done"]


def test_compare_classes_and_fold_rule():
    rng = np.random.default_rng(0)
    nd = 20

    def reg(scale):                                                           # (days, 5): n, sum|e|, sum e^2, sum|y|, deviance
        n = np.full(nd, 100.0)
        ae = n * scale * (1 + 0.02 * rng.standard_normal(nd))
        return np.stack([n, ae, ae * scale * 2, n * 5, ae], 1)
    base = {f: reg(1.0) for f in C.FOLDS}
    better = {f: base[f] * np.array([1, 0.9, 0.81, 1, 0.9]) for f in C.FOLDS}
    same = {f: base[f].copy() for f in C.FOLDS}
    assert SS.compare(better, base, "departures")["class"] == "meaningfully_beneficial"
    assert SS.compare(base, better, "departures")["class"] == "meaningfully_harmful"
    assert SS.compare(same, base, "departures")["class"] == "practically_equivalent"
    mixed = {f: (better[f] if f in ("F1", "F2") else base[f] * np.array([1, 1.1, 1.21, 1, 1.1])) for f in C.FOLDS}
    assert SS.compare(mixed, base, "departures")["class"] in ("inconclusive", "practically_equivalent")


# ------------------------------------------------------------------ the production path end to end
def _execute(world, mode, out, **S):
    from src.campaign import master
    settings = dict(world["S"], **S)
    return master.execute(mode, world["cache"], None, "cpu", "cpu-test", dict(ok=True), str(out), settings, str(ROOT),
                          log=lambda *a: None, contract_stations=4, runner_kw={k: v for k, v in world["kw"].items() if k != "device"},
                          sealed_kw={k: v for k, v in world["sealed"].items() if k != "device"})


def test_campaign_end_to_end_gates_resume_and_report(world):
    out = world["tmp"] / "UM-FINAL"
    r, res = _execute(world, "preflight", out)
    assert not res["problems"], res["problems"][:5]
    assert (out / "preflight/schedule.csv").exists() and (out / "preflight/PREFLIGHT_REPORT.md").exists()
    assert not (out / "units").exists() or not any((out / "units").rglob("done.json"))
    with pytest.raises(SystemExit, match="APPROVED_CAMPAIGN"):
        _execute(world, "campaign", out, approved_campaign=False)
    r, res = _execute(world, "campaign", out)
    led = json.loads((out / "budget_ledger.json").read_text(encoding="utf-8"))
    outs = pd.DataFrame(led["units"])
    assert not (outs.outcome == "failed").any(), outs[outs.outcome == "failed"].to_dict("records")[:3]
    for st in ("C5G", "C5R", "C6"):
        assert (outs.stage == st).any(), st
    assert (out / "decisions/c5g_decision.json").exists() and (out / "decisions/c5r_promotion.json").exists()
    g = pd.read_csv(out / "report/c5g_comparisons.csv")
    assert not g["class"].str.startswith("not_evaluated").all()
    rob = pd.read_csv(out / "report/c6_robustness.csv")
    assert set(rob.scenario) >= set(C.ROBUST)
    assert (out / "jobs/A3S/departures/F4_s0/done.json").exists() and (out / "jobs/A3S/shared/F4_s0/gradient_alignment.csv").exists()
    sel = out / "c7/selection_manifest.json"
    assert sel.exists() and (out / "c7/SELECTION_REPORT.md").exists() and (out / "c7/freeze_manifest.json").exists()
    assert not (out / "c7/test").exists()                                 # stopped at the test gate
    sha = res["selection_sha256"]
    man = json.loads(sel.read_text(encoding="utf-8"))
    assert man["selected"]["status"] in ("A1", "A2", "A3", "A3T") and len(json.loads((out / "c7/freeze_manifest.json").read_text())["contenders"]) <= 6
    # resume: nothing is retrained, nothing re-evaluated
    n_done = len(list((out / "units").rglob("done.json")))
    r, res2 = _execute(world, "campaign", out)
    assert res2["selection_sha256"] == sha and len(list((out / "units").rglob("done.json"))) == n_done
    led2 = json.loads((out / "budget_ledger.json").read_text(encoding="utf-8"))
    assert sum(e["seconds"] for e in led2["entries"]) >= sum(e["seconds"] for e in led["entries"])
    # final-test gates
    with pytest.raises(SystemExit, match="APPROVED_FINAL_TEST"):
        _execute(world, "final_test", out)
    with pytest.raises(SystemExit, match="does not equal"):
        _execute(world, "final_test", out, approved_final_test=True, frozen_manifest_sha256="0" * 64)
    ck = Path(man["final_entries"][0]["checkpoint"])
    keep = ck.read_bytes()
    ck.write_bytes(keep + b"x")
    with pytest.raises(SystemExit, match="hash mismatch"):
        _execute(world, "final_test", out, approved_final_test=True, frozen_manifest_sha256=sha)
    ck.write_bytes(keep)
    assert not (out / "c7/test").exists()
    r, res3 = _execute(world, "final_test", out, approved_final_test=True, frozen_manifest_sha256=sha)
    assert (out / "c7/test/TEST_DONE.json").exists() and res3["test"]["primary"] >= 6
    m = pd.read_csv(out / f"c7/test/primary/{man['selected']['departures']}/departures/metrics.csv")
    assert {"mae", "rmse", "wape"} <= set(m.metric)
    # report-only mode rebuilds from saved results
    _, rr = _execute(world, "report", out)
    assert Path(rr["report"]["review_zip"]).exists() and (out / "report/UM-FINAL_SYNTHESIS.md").exists()


def test_budget_skips_are_recorded_and_partial_report_builds(world):
    out = world["tmp"] / "UM-FINAL-tight"
    _execute(world, "preflight", out)
    caps = {"C5G": 1e-6, "C5R": 1e-6, "C6": 1e-6, "C7": 1e-6}
    _, res = _execute(world, "campaign", out, stage_cu=caps)
    assert res["selection_sha256"] is None and not (out / "c7/selection_manifest.json").exists()
    assert not (out / "c7/validation/VALIDATION_DONE.json").exists()      # official validation never touched
    led = json.loads((out / "budget_ledger.json").read_text(encoding="utf-8"))
    oc = {u["outcome"] for u in led["units"]}
    assert "skipped_budget" in oc and "done" not in oc and "failed" not in oc
    assert led["stage_status"]["C7"]["status"] == "partial_budget_stop"
    from src.campaign import report as RE
    rep = RE.build(out, dict(world["S"]), log=lambda *a: None)
    assert Path(rep["review_zip"]).exists()


# ------------------------------------------------------------------ real development rows (subset cache, F1 and the final F4 boundary)
SUB = Path(r"private/cache_sub16")


@pytest.mark.skipif(not (SUB / "manifest.json").exists(), reason="16-station real development subset not available")
def test_real_subset_inputs_at_fold_boundaries(tmp_path):
    from src.contract.loader import ContractData
    from src.validation import folds as VF
    cd = D.truncate(ContractData(SUB))
    dd = D.DevData(cd, "cpu")
    banks = FT.make_banks(dd, C.TASKS)
    for f in ("F1", "F4"):
        E = VF.FOLDS[f]["train"][1]; a, b = VF.FOLDS[f]["validation"]
        v = dd.view(fit_fold_state(cd, E))
        t = torch.tensor([a, b - 13, b - 1])
        keep, _ = scenario_mask("clustered_missing_3h", t, cd.N, 96, np.arange(cd.N) % 4, 0)
        for task in C.TASKS:
            x = bank_features_st(v, dd, banks, t, task, E, keep)
            assert all(torch.isfinite(z).all() for z in x.values()), (f, task)
            ref = FT.bank_features(v, dd, banks, t, task, E)
            x0 = bank_features_st(v, dd, banks, t, task, E)
            assert all(torch.equal(ref[k], x0[k]) for k in ref)
        assert b <= C.DEV_END


def test_c6a_joint_component_jobs_run_through_the_c3_protocol(world):
    """A3G-<graph> and A3R-<rep> (only trained when C5G/C5R support them) through the production run_job (key identity with the
    C3 targets, evaluation, OOF store, resume)."""
    from src.campaign.runner import CampaignRunner
    r = CampaignRunner(world["tmp"] / "c6a", log=lambda *a: None, settings=world["S"], **{k: v for k, v in world["kw"].items() if k != "device"},
                       device="cpu")
    for mid in ("A3G-od", "A3R-R2"):
        assert r.run_job(mid, "departures", "F4", 0, gate=False) == "done", mid
        dj = json.loads((world["tmp"] / f"c6a/jobs/{mid}/departures/F4_s0/done.json").read_text(encoding="utf-8"))
        assert dj["key_identity"]["verified"] and dj["family"] == "campaign"
        assert r.run_job(mid, "departures", "F4", 0, gate=False) == "skipped"
    m = torch.load(world["tmp"] / "c6a/jobs/A3G-od/departures/F4_s0/final_model.pt", weights_only=True)
    assert any(k.startswith("msg") for k in m)                                # the spatial route exists in the trained model
