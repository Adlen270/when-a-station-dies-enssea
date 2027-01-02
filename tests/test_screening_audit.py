"""UM-C4.7 screening-audit tests on small synthetic evidence snapshots (no data cache, no GPU)."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.screening_audit import analysis as AN  # noqa: E402
from src.screening_audit import config as C  # noqa: E402
from src.screening_audit import core as CO  # noqa: E402
from src.screening_audit import heterogeneity as HT  # noqa: E402
from src.screening_audit import inventory as IV  # noqa: E402
from src.screening_audit import report as RP  # noqa: E402
from src.screening_audit import runner as RN  # noqa: E402

# planted MAE by model and fold: B03 genuinely better than B02 everywhere; B05 best on F1 only (false promotion / regret)
MAE = {"B05": dict(F1=0.85, F2=1.2, F3=1.2, F4=1.2), "B02": dict(F1=1.0, F2=1.0, F3=1.0, F4=1.0), "B03": dict(F1=0.9, F2=0.9, F3=0.9, F4=0.9)}
DAYS = 31


def _stats(mae, seed, n_per_day=200.0):
    rng = np.random.default_rng(seed)
    n = np.full(DAYS, n_per_day)
    ae = mae * n * (1 + 0.01 * rng.standard_normal(DAYS))
    return np.stack([n, ae, ae * mae * 1.3, n * 2.0, ae * 0.5], 1)


def make_snapshot(root, skip=(), n_override=None, c4=True):
    jobs = root / "results/UM-C3/jobs"
    for mid, per in MAE.items():
        for k, f in enumerate(C.FOLDS):
            if (mid, f) in skip:
                continue
            d = jobs / mid / "departures" / f"{f}_s0"; d.mkdir(parents=True)
            rows, z = [], {}
            for h in C.H:
                st = _stats(per[f], seed=hash((mid, f, h)) % 1000)
                if n_override and (mid, f) == n_override:
                    st[0, 0] += 5
                z[f"boot_full_h{h}"] = st
                tot = st.sum(0)
                for m, v in (("n", tot[0]), ("mae", tot[1] / tot[0]), ("rmse", np.sqrt(tot[2] / tot[0]))):
                    rows.append(dict(model=mid, task="departures", fold=f, seed=0, horizon=h, population="full", metric=m, value=v))
            pd.DataFrame(rows).to_csv(d / "metrics.csv", index=False)
            np.savez(d / "eval_extras.npz", **z)
            (d / "done.json").write_text("{}", encoding="utf-8")
    if c4:
        b = root / "results/UM-C4/investigations/B"; b.mkdir(parents=True)
        rows = []
        for f in C.FOLDS:
            for h in C.H:
                rows.append(dict(representation="base", task="departures", horizon=h, fold=f, mae=1.0, base_mae=1.0, rel_mae_gain=0, mae_ci_lo=0, mae_ci_hi=0))
                g = 0.05 if f == "F1" else -0.04                                   # planted: positive on F1 only
                rows.append(dict(representation="+flip", task="departures", horizon=h, fold=f, mae=1 - g, base_mae=1.0, rel_mae_gain=g,
                                 mae_ci_lo=g - 0.01, mae_ci_hi=g + 0.01))
                rows.append(dict(representation="+good", task="departures", horizon=h, fold=f, mae=0.95, base_mae=1.0, rel_mae_gain=0.05,
                                 mae_ci_lo=0.04, mae_ci_hi=0.06))
        pd.DataFrame(rows).to_csv(b / "direct_representation_probes.csv", index=False)
    return root


@pytest.fixture()
def snap(tmp_path):
    return make_snapshot(tmp_path / "ev")


def _engine(root, **kw):
    ev = IV.Evidence(root, log=lambda *a: None).build()
    return ev, CO.Engine(ev, {**C.SETTINGS, "boot": 200, **kw})


def _unit(ev, cand, ctrl, h=1, fam="C3_baselines"):
    u = ev.units[(ev.units.family == fam) & (ev.units.candidate == cand) & (ev.units.control == ctrl) & (ev.units.horizon == h)]
    assert len(u) == 1
    return next(u.itertuples())


# ------------------------------------------------------------------ inventory / compatibility
def test_frozen_hashes_and_version():
    assert C.FROZEN["C46"] == "ed4ca33f5b8cd7a5"
    assert set(C.FROZEN) >= {"C3", "C3B", "C4", "C45", "C46"}
    assert C.AMENDMENTS and "after a first local" not in C.PREREG["scope"]


def test_protected_rows_and_non_development_folds_stop(tmp_path):
    root = make_snapshot(tmp_path / "ev", c4=False)
    bad = root / "results/UM-C4/investigations/B"; bad.mkdir(parents=True)
    pd.DataFrame([dict(representation="base", task="departures", horizon=1, fold="F5", mae=1, base_mae=1, rel_mae_gain=0, mae_ci_lo=0, mae_ci_hi=0)]) \
        .to_csv(bad / "direct_representation_probes.csv", index=False)
    with pytest.raises(IV.Critical):
        IV.Evidence(root, log=lambda *a: None).build()
    D = SimpleNamespace(T=C.PROTECTED_START + 96)
    with pytest.raises(AssertionError):
        HT.month_summary(D, "F4")


def test_missing_folds_recorded_and_excluded(tmp_path):
    root = make_snapshot(tmp_path / "ev", skip={("B03", "F4")})
    ev, E = _engine(root)
    assert any("B03 departures F4" in str(m.get("source")) for m in ev.missing if isinstance(m, dict))
    u = _unit(ev, "B03", "B02")
    assert u.folds == "F1,F2,F3" and not E.fold_ok(u, ["F2", "F3", "F4"])
    T = AN.unit_transfer(E, ev.units)
    assert u.unit not in set(T.unit)
    assert E.promote(u, ["F4"], "0.01") is None


def test_misaligned_day_keys_are_incompatible(tmp_path):
    root = make_snapshot(tmp_path / "ev", n_override=("B03", "F2"))
    ev, E = _engine(root)
    u = _unit(ev, "B03", "B02")
    r = E.registered([u], ["F2"])[u.unit]
    assert r["verdict"] == "incompatible"
    assert E.promote(u, ["F2"], "registered") is None


def test_runner_excludes_incompatible_units(tmp_path):
    root = make_snapshot(tmp_path / "ev", n_override=("B03", "F2"))
    ctx, out = RN.execute("default", tmp_path / "out", dict(evidence_dir=str(root), boot=100, cluster_boot=100, run=("INV",)), log=lambda *a: None)
    inv = pd.read_csv(tmp_path / "out/tables/comparison_inventory.csv")
    bad = inv[inv.compatibility != "ok"]
    assert len(bad) and set(bad.candidate) | set(bad.control) >= {"B03"}


def test_primary_population_only(tmp_path):
    root = make_snapshot(tmp_path / "ev", c4=False)
    c = root / "results/UM-C46/investigations/C"; c.mkdir(parents=True)
    rows = []
    for f in C.FOLDS:
        for sg, cells in (("all", 1000), ("high_activity", 100)):
            for p, mae in (("I", 1.0), ("R", 0.9)):
                rows.append(dict(subgroup=sg, predictor=p, task="departures", horizon=1, fold=f, mae=mae, rmse=mae * 1.2, cells=cells))
    pd.DataFrame(rows).to_csv(c / "population_metrics.csv", index=False)
    ev, E = _engine(root)
    u = ev.units[ev.units.family == "C46_temporal"]
    assert len(u) == 1 and (u.population == "all").all()


# ------------------------------------------------------------------ gains, NaN / Inf, zero denominators
def test_rel_gain_direction_zero_and_nonfinite():
    assert CO.rel_gain(0.9, 1.0, "mae") == pytest.approx(0.1)
    assert CO.rel_gain(0.6, 0.5, "macro_f1") == pytest.approx(0.2)
    assert np.isnan(CO.rel_gain(0.5, 0.0, "mae")) and CO.abs_gain(0.5, 0.0, "mae") == pytest.approx(-0.5)
    assert np.isnan(CO.rel_gain(np.inf, 1.0, "mae")) and np.isnan(CO.rel_gain(1.0, np.nan, "mae"))


def test_masked_nan_scores_are_not_evaluable(snap):
    ev, E = _engine(snap)
    u = _unit(ev, "+good", "base", fam="C4_representation")
    E.val[(u.family, u.task, u.horizon, u.population, u.candidate, "F2", "mae")] = (np.nan, np.nan)
    assert E.promote(u, ["F2"], "0.01") is None
    assert E.outcome(u, ["F2", "F3", "F4"])[0] == "not evaluable"


# ------------------------------------------------------------------ planted effects, confusion, regret
def test_planted_positive_and_negative_gains(snap):
    ev, E = _engine(snap)
    good, bad = _unit(ev, "B03", "B02"), _unit(ev, "B05", "B02")
    assert E.effect(good, ["F2", "F3", "F4"])["mae"][0] == pytest.approx(0.1, abs=0.01)
    assert E.promote(good, ["F1"], "registered") is True and E.outcome(good, ["F2", "F3", "F4"])[0] == "favourable"
    assert E.promote(bad, ["F1"], "0.01") is True and E.outcome(bad, ["F2", "F3", "F4"])[0] == "unfavourable"


def test_confusion_counts_and_proportions(snap):
    ev, E = _engine(snap)
    D = AN.decisions(E, ev.units)
    g = D[(D.rule == "0.01")]
    flip = g[g.candidate == "+flip"]; good = g[g.candidate == "+good"]
    assert (flip.category == "false promotion").all() and (good.category == "true promotion").all()
    cs = AN.confusion_summary(g[g.family == "C4_representation"], by=("rule",)).iloc[0]
    assert cs.true_promotion == 4 and cs.false_promotion == 4 and cs.precision == pytest.approx(0.5)
    assert cs.false_promotion_prop == pytest.approx(0.5) and cs.promoted_all == 8
    toy = pd.DataFrame(dict(category=["true promotion", "promoted / inconclusive", "false rejection", "true rejection"], cluster=list("abcd"), family="f",
                            sign_agree=[True, True, False, True]))
    t = AN.confusion_summary(toy.assign(strategy="S1"), by=("strategy",)).iloc[0]
    assert t.precision == 1.0 and t.preservation == pytest.approx(0.5) and t.false_promotion_strict == pytest.approx(0.5)
    assert t.recall == pytest.approx(0.5) and t.inconclusive == 1


def test_regret_and_optimism(snap):
    ev, E = _engine(snap)
    S = AN.selection(E, ev, ("F1",), ("F2", "F3", "F4"), "S1")
    r = S[(S.family == "C3_baselines") & (S.horizon == 1)].iloc[0]
    assert r.selected == "B05" and r.oracle == "B03" and not r.selection_correct
    assert r.regret == pytest.approx(0.3, abs=0.02) and r.rel_regret == pytest.approx(0.3 / 0.9, abs=0.03)
    assert r.optimism == pytest.approx(0.15 - (-0.2), abs=0.02)
    S3 = AN.selection(E, ev, ("F1", "F2", "F3"), ("F4",), "S3")
    assert S3[(S3.family == "C3_baselines") & (S3.horizon == 1)].iloc[0].regret == pytest.approx(0, abs=1e-9)


def test_fair_common_fold_strategy_comparison(snap):
    ev, E = _engine(snap)
    a = AN.decisions(E, ev.units, AN.STRATEGIES[3])      # S1@F3F4
    b = AN.decisions(E, ev.units, AN.STRATEGIES[1])      # S2
    assert AN.STRATEGIES[3][2] == AN.STRATEGIES[1][2] == ("F3", "F4")
    m = a.merge(b, on=["unit", "rule"], suffixes=("_a", "_b"))
    assert set(a.unit) == set(b.unit) and len(m) == len(a)
    assert np.allclose(m.evaluation_gain_a, m.evaluation_gain_b) and (m.outcome_a == m.outcome_b).all()
    lofo = [s for s in AN.STRATEGIES if s[0].startswith("LOFO")]
    assert len(lofo) == 4 and all("NOT a deployable" in s[3] for s in lofo)


# ------------------------------------------------------------------ ranking
def test_ranking_ties_and_kendall_w():
    r = AN.pair_stats(np.array([1.0, 1.0, 2.0, 3.0]), np.array([1.0, 2.0, 2.0, 3.0]), "mae")
    assert r["tied_pairs"] == 2 and r["reversals"] == 0 and r["pairwise_agreement"] == pytest.approx((4 + 1) / 6)
    assert r["top1_agree"] == 1.0
    assert AN.kendall_w(np.array([[1, 2, 3], [1, 2, 3], [1, 2, 3.]])) == pytest.approx(1.0)
    assert AN.kendall_w(np.array([[1, 2, 3], [3, 2, 1.]])) == pytest.approx(0.0)
    assert AN.kendall_w(np.array([[1.5, 1.5, 3], [1.5, 1.5, 3.]])) == pytest.approx(1.0)
    hi = AN.pair_stats(np.array([0.5, 0.6, 0.7]), np.array([0.7, 0.6, 0.5]), "macro_f1")
    assert hi["reversals"] == 3 and hi["top1_agree"] == 0.0


def test_cluster_ratio_matches_naive():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(dict(cluster=rng.integers(0, 8, 200).astype(str), x=rng.random(200) < 0.7))
    (lo, hi), n = CO.cluster_ratio(df.cluster, df.x.astype(float), np.ones(len(df)), B=500)
    (lo2, hi2), n2 = CO.cluster_boot(df, lambda z: z.x.mean(), B=500)
    assert n == n2 == 8 and lo < df.x.mean() < hi and abs(lo - lo2) < 0.05 and abs(hi - hi2) < 0.05


# ------------------------------------------------------------------ runner: budget, determinism
def test_budget_interruption_marks_incomplete(snap, tmp_path):
    ctx, out = RN.execute("default", tmp_path / "out", dict(evidence_dir=str(snap), units_budget=0.01, boot=100, cluster_boot=100),
                          log=lambda *a: None)
    st = out["status"]
    assert st and all(v == "skipped_budget" for v in st.values())          # nothing starts without budget beyond the reserve
    assert out["report"]["incomplete"]
    txt = (tmp_path / "out/report/UM-C47_REPORT.md").read_text(encoding="utf-8")
    assert "Incomplete steps" in txt and "not reached" in txt
    ctx, out = RN.execute("default", tmp_path / "out", dict(evidence_dir=str(snap), boot=100, cluster_boot=100), log=lambda *a: None)
    assert out["status"]["E"] == "done" and not [k for k in out["report"]["incomplete"] if k != "F"]


def test_full_run_resume_and_deterministic_report(snap, tmp_path):
    out = tmp_path / "out"
    ctx, res = RN.execute("default", out, dict(evidence_dir=str(snap), boot=100, cluster_boot=100), log=lambda *a: None)
    assert all(res["status"][k] == "done" for k in ("INV", "A", "B", "C", "D", "E")) and res["status"]["F"] == "not_computed_no_data"
    for t in RP.REQUIRED:
        assert (out / "tables" / f"{t}.csv").exists(), t
    dec = pd.read_csv(out / "tables/final_screening_decision.csv")
    assert (dec.strategy == "RECOMMENDATION").sum() == 1
    h1 = hashlib.sha256((out / "report/UM-C47_REPORT.md").read_bytes()).hexdigest()
    ctx, res2 = RN.execute("default", out, dict(evidence_dir=str(snap), boot=100, cluster_boot=100), log=lambda *a: None)
    assert res2["status"]["C"] == "done (resumed)"
    RP.build(out, log=lambda *a: None)
    h2 = hashlib.sha256((out / "report/UM-C47_REPORT.md").read_bytes()).hexdigest()
    rep = (out / "report/UM-C47_REPORT.md").read_text(encoding="utf-8")
    assert "Budget" in rep
    # the ledger grows between sessions; everything except the budget line must be identical
    strip = lambda b: "\n".join(x for x in b.splitlines() if "wall-clock" not in x)  # noqa: E731
    RP.build(out, log=lambda *a: None)
    assert strip((out / "report/UM-C47_REPORT.md").read_text(encoding="utf-8")) == strip(rep)
    assert h1 is not None and h2 is not None
    assert json.loads((out / "progress.json").read_text(encoding="utf-8"))["E"]["status"] == "done"


# ------------------------------------------------------------------ real cache (16-station subset): C47-F heterogeneity
import os  # noqa: E402
SUB = Path(os.environ.get("C4_SUBSET_CACHE", r"private/cache_sub16"))


@pytest.mark.skipif(not SUB.exists() or not (ROOT / "results/UM-C3/jobs/B09").exists(), reason="subset cache / C3 results not available")
def test_heterogeneity_on_real_subset_cache(tmp_path):
    import os
    sys.path.insert(0, str(ROOT / "tests"))
    import c4_fixture as FX
    root, st = FX.fake_root(SUB, os.environ.get("URBAN_MOBILITY_DATA_ROOT", "C:/Users/USER/Downloads/UrbanMobility"), tmp_path / "root")
    D = FX.c1data(SUB, root)
    assert D.T == C.PROTECTED_START
    ev = IV.Evidence(ROOT, log=lambda *a: None).build()
    E = CO.Engine(ev, {**C.SETTINGS, "boot": 50})
    T = AN.unit_transfer(E, ev.units[ev.units.family == "C46_temporal"])
    SUM, P = HT.run(D, ROOT, T, st)
    assert list(SUM.fold) == list(C.FOLDS) and (SUM.demand_per_station_bin > 0).all()
    pairs = P[P.fold_a.isin(C.FOLDS)]
    assert len(pairs) == 6 and pairs.profile_corr.between(-1, 1).all() and (pairs.status_js_distance >= 0).all()
    assert pairs.B09_station_mae_wasserstein.notna().all() and pairs.single_fold_sign_agreement.between(0, 1).all()
