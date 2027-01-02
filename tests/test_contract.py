"""UM-C0-003 automated tests. Synthetic toy data with known outputs (control) + checks on the real cache when present.

    python -m pytest tests -q
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.contract import metrics as M
from src.contract import spec
from src.contract.evaluate import Evaluator
from src.contract.loader import ContractData, ForecastDataset, node_rows
from src.contract.populations import POPULATIONS, Populations, interval_cells

T, N = 192, 3                                   # two toy days
SPL = {"train": (0, 96), "validation": (96, 144), "test": (144, 192)}
CACHE = Path(os.environ.get("UM_CONTRACT_CACHE", "work/UM-C0-003/cache"))


def toy(seed=0):
    k = np.arange(T)[:, None]; i = np.arange(N)[None, :]
    flows = np.stack([k + 1000 * i, k + 1000 * i + 500], -1).astype(np.int16)          # dep = k + 1000 i, arr = dep + 500
    status = np.zeros((T, N, 6), np.int16)
    status[..., 0] = (k + i) % 7; status[..., 1] = 6 - (k + i) % 7; status[..., 2] = 6
    status[..., 3] = 0; status[..., 4] = 1; status[..., 5] = 1
    sc = spec.status_class_from_counts(status[..., 0], status[..., 1], status[..., 4], status[..., 5], np.ones((T, N), bool))
    age = np.tile(np.arange(T)[:, None] % 30, (1, N)).astype(np.int32)
    rel = np.zeros((T, N), np.uint8)
    cv = sc >= 0
    cv[100, 1] = False                                                                  # missing label
    ftv = np.ones(T, bool); ftv[110] = False                                            # invalid flow bin
    cal = np.tile(np.arange(T, dtype=np.float32)[:, None], (1, 11))                     # calendar[k] = k
    d = ContractData.from_arrays(flows=flows, flow_time_valid=ftv, status=status, status_class=sc, age_min=age,
                                 trips_since=np.zeros((T, N), np.int16), reliability=rel, cls_valid=cv, calendar=cal,
                                 weather=np.zeros((T, 10), np.float32), static=np.zeros((N, 2), np.float32),
                                 capacity_ref=np.full(N, 6.0, np.float32), norm=dict(log_age_mean=0.0, log_age_std=1.0))
    return d


def toy_pops(d):
    oos = np.zeros((N, 2), bool); oos[2, 1] = True                                       # station 2 out of service on day 1 (val+test)
    iv = pd.DataFrame(dict(node_index=[0], start_idx=[120.5], end_idx=[124.0], tier=["confirmed"]))
    dist = np.array([[0, .3, .5], [.3, 0, .4], [.5, .4, 0]], float)
    return Populations.from_arrays(oos, iv, dist, d)


def ds(d, split="validation", **kw):
    return ForecastDataset(d, split, spec.WindowSpec(**kw), splits=SPL)


# ---------------- indexing ----------------
def test_horizon_indexing_bin_and_status():
    d = toy(); s = ds(d, lookback=4)[10]                                                # origin t = 106
    t = 106
    for hj, h in enumerate(spec.HORIZONS):
        assert np.array_equal(s["y_departures"][hj], d.flows[t + h - 1, :, 0])
        assert np.array_equal(s["y_arrivals"][hj], d.flows[t + h - 1, :, 1])
        assert np.array_equal(s["y_status"][hj], d.status_class[t + h])
        assert np.array_equal(s["time_target"][hj], d.calendar[t + h - 1])
    assert s["y_departures"][0, 2] == 106 + 2000                                        # hand value: bin 106 at station 2


def test_history_off_by_one():
    d = toy(); s = ds(d, lookback=4)[10]; t = 106
    raw = s["x_flow"] * d.flow_std + d.flow_mean
    assert np.allclose(raw[:, :, 0], d.flows[t - 4:t, :, 0])                            # bins t-4..t-1
    assert raw[-1, 0, 0] == t - 1
    assert np.array_equal(s["x_status_class"], d.status_class[t - 3:t + 1])             # instants t-3..t (as-of t last)
    assert np.allclose(s["x_time"][:, 0], np.arange(t - 4, t))


def test_cumulative_vs_bin():
    d = toy(); t = 106
    sb = ds(d, lookback=2, flow_target="bin")[10]; sc = ds(d, lookback=2, flow_target="cumulative")[10]
    for hj, h in enumerate(spec.HORIZONS):
        if sc["m_departures"][hj].all():
            assert np.array_equal(sc["y_departures"][hj], d.flows[t:t + h, :, 0].sum(0))
        else:
            assert (sc["y_departures"][hj] == 0).all()                                  # sanitised masked target
    assert np.array_equal(sb["y_arrivals"][0], sc["y_arrivals"][0])                    # h = 1 identical
    assert sc["y_departures"][1, 0] == 106 + 107                                        # hand value
    assert sc["m_departures"][2].all() and sb["m_departures"][2].all()                  # t=106,h=4: bins 106..109 valid
    assert not sc["m_departures"][3].any() and sb["m_departures"][3].all()              # h=12: cumulative crosses invalid bin 110


def test_split_boundaries():
    d = toy(); tr = ds(d, "train", lookback=4)
    s = tr[95]                                                                          # last train origin t=95
    assert s["m_departures"][0].all()                                                   # bin 95 in train
    assert not s["m_departures"][1:].any()                                              # bins >= 96 belong to validation
    assert not s["m_status"].any()                                                      # status instants >= 96
    v = ds(d, "validation", lookback=4)[0]                                              # t=96 reads train history (genuine past)
    assert v["m_flow_in"].all() and np.allclose((v["x_flow"] * d.flow_std + d.flow_mean)[-1, :, 0], d.flows[95, :, 0])
    te = ds(d, "test", lookback=4)
    assert not te[len(te) - 1]["m_status"].any()                                        # t+h beyond T
    with pytest.raises(AssertionError):
        ForecastDataset(d, "train", spec.WindowSpec(), origins=[96], splits=SPL)
    assert spec.target_in_split(29183, 1, "train", "departures") and not spec.target_in_split(29183, 1, "train", "status")
    assert spec.target_in_split(29184, 12, "validation", "status") and not spec.target_in_split(35030, 12, "validation", "departures")


def test_padding_before_start():
    d = toy(); s = ForecastDataset(d, "train", spec.WindowSpec(lookback=8), splits=SPL)[2]
    assert not s["m_flow_in"][:6].any() and s["m_flow_in"][6:].all()
    assert not s["m_status_in"][:5].any() and s["m_status_in"][5:].all()               # instants -5..0 -> 0 is observed


def test_missing_label_masking():
    d = toy(); s = ds(d, lookback=2)[100 - 96 - 1]                                      # t=99, h=1 -> status instant 100
    assert not s["m_status"][0, 1] and s["y_status"][0, 1] == -1
    s2 = ds(d, lookback=2)[110 - 96]                                                    # t=110, h=1 -> bin 110 invalid
    assert not s2["m_departures"][0].any()


def test_service_mask_and_no_retro_inputs():
    d = toy(); P = toy_pops(d)
    m = P.masks("validation", "departures", splits=SPL)
    assert m["full"][:, :, 2].any()
    assert not m["operational"][:, :, 2].any()                                         # station 2 out of service on day 1
    assert np.array_equal(m["operational"][:, :, :2], m["full"][:, :, :2])
    s = ds(d, lookback=2)[0]
    assert not any(("oos" in k) or ("outage" in k) or ("dis_" in k) or ("service" in k) for k in s)


def test_disruption_cells():
    iv = pd.DataFrame(dict(node_index=[0], start_idx=[2.5], end_idx=[4.0], tier=["confirmed"]))
    b = interval_cells(iv, 8, 1, "bin")[:, 0]; inst = interval_cells(iv, 8, 1, "instant")[:, 0]
    assert b.tolist() == [0, 0, 1, 1, 0, 0, 0, 0]                                        # bins [2,3) and [3,4) overlap [2.5, 4)
    assert inst.tolist() == [0, 0, 0, 1, 0, 0, 0, 0]                                     # instant 3 only
    d = toy(); P = toy_pops(d)
    m = P.masks("validation", "departures", splits=SPL)
    j = 120 - 96
    assert m["dis_confirmed_affected"][j, 0, 0] and not m["dis_confirmed_affected"][j, 0, 1]
    assert m["dis_confirmed_neighbor"][j, 0, 1] and m["dis_confirmed_neighbor"][j, 0, 2]   # within 1 km, K<=5
    assert not m["dis_confirmed_neighbor"][j, 0, 0]
    d.reliability[100, 1] |= 1 << spec.REL_BITS["reported_closed"]                     # station 1 reported closed at instant 100
    m2 = toy_pops(d).masks("validation", "departures", splits=SPL)
    assert m2["dis_reported_affected"][4, :, 1].all() and not m2["dis_reported_affected"][4][:, [0, 2]].any()
    assert m2["dis_reported_neighbor"][4, :, 0].all() and m2["dis_reported_neighbor"][4, :, 2].all()
    assert not m2["dis_reported_affected"][5].any()                                     # input-visible at origin only


def test_status_encoding():
    b = np.array([0, 3, 4, 0, 2, 5]); f = np.array([5, 0, 2, 0, 3, 1])
    r = np.array([1, 1, 1, 1, 0, 1]); q = np.array([1, 1, 1, 1, 1, 1]); k = np.array([1, 1, 1, 1, 1, 0], bool)
    assert spec.status_class_from_counts(b, f, r, q, k).tolist() == [0, 2, 1, -1, -1, -1]


def test_future_feature_leakage():
    d = toy(); t = 106; s0 = ds(d, lookback=6)[10]
    d2 = toy()
    d2.flows[t:] = 999; d2.status[t + 1:] = 99; d2.status_class[t + 1:] = 2; d2.age_min[t + 1:] = 7
    d2.reliability[t + 1:] = 255; d2.calendar[t:] = -5; d2.trips_since[t + 1:] = 9
    s1 = ds(d2, lookback=6)[10]
    for k in s0:
        if k.startswith("x_") or k.startswith("m_flow_in") or k.startswith("m_status_in"):
            assert np.array_equal(s0[k], s1[k]), k
    d3 = toy(); d3.flows[:t] = 0; d3.status_class[: t + 1] = 0
    s3 = ds(d3, lookback=6)[10]
    assert np.array_equal(s0["y_departures"], s3["y_departures"]) and np.array_equal(s0["y_status"], s3["y_status"])


def test_deterministic_and_shapes():
    d = toy(); D = ds(d, lookback=5)
    a = [b["origin"] for b in D.batches(7, shuffle=True, seed=3)]
    b = [b["origin"] for b in D.batches(7, shuffle=True, seed=3)]
    c = [b["origin"] for b in D.batches(7, shuffle=True, seed=4)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b)) and not all(np.array_equal(x, y) for x, y in zip(a, c))
    assert sorted(np.concatenate(a).tolist()) == list(range(96, 144))
    bt = next(D.batches(4))
    L, H = 5, len(spec.HORIZONS)
    expect = dict(x_flow=(4, L, N, 2), m_flow_in=(4, L), x_status=(4, L, N, 5), m_status_in=(4, L, N), x_age=(4, L, N),
                  x_rel=(4, L, N), x_trips_since=(4, L, N), x_status_class=(4, L, N), x_time=(4, L, 11),
                  y_departures=(4, H, N), m_departures=(4, H, N), y_status=(4, H, N), m_status=(4, H, N), time_target=(4, H, 11),
                  time_target_status=(4, H, 11), origin=(4,))
    for k, shp in expect.items():
        assert bt[k].shape == shp, (k, bt[k].shape)
    assert node_rows(bt).shape == (4 * N, L * (2 + 5 + 1 + 8))
    assert "x_weather" not in bt and "x_weather" in next(ds(d, lookback=5, use_weather=True).batches(2))


# ---------------- metrics (hand-computed) ----------------
def test_regression_metrics_hand():
    y = np.array([0., 2., 4., 1.]); p = np.array([1., 2., 1., 9.]); m = np.array([1, 1, 1, 0], bool)
    assert M.mae(y, p, m) == pytest.approx(4 / 3)
    assert M.rmse(y, p, m) == pytest.approx(np.sqrt(10 / 3))
    assert M.wape(y, p, m) == pytest.approx(4 / 6)
    assert np.isnan(M.wape(np.zeros(3), np.ones(3), np.ones(3, bool)))
    assert np.isnan(M.mae(y, p, np.zeros(4, bool)))
    v, n = M.station_macro_nmae(np.array([[1., 0.], [3., 0.]]), np.array([[2., 1.], [3., 1.]]), np.ones((2, 2), bool), [2.0, 0.001])
    assert n == 1 and v == pytest.approx(0.5 / 2.0)
    dev = M.poisson_deviance(np.array([2.]), np.array([1.]), np.array([True]))
    assert dev == pytest.approx(2 * (2 * np.log(2) - 1))
    acc = M.RegressionAccumulator(2); acc.add(y, p, m, np.array([0, 0, 1, 1])); r = acc.result()
    assert r["n"].tolist() == [2, 1] and r["mae"][0] == pytest.approx(0.5) and r["mae"][1] == pytest.approx(3)


def test_classification_metrics_hand():
    y = np.array([0, 0, 1, 1, 1, 2]); pred = np.array([0, 1, 1, 1, 2, 2])
    cm = M.confusion(y, pred, np.ones(6, bool))
    assert cm.tolist() == [[1, 1, 0], [0, 2, 1], [0, 0, 1]]
    prec, rec, f1, sup = M.per_class(cm)
    assert np.allclose(prec, [1, 2 / 3, 1 / 2]) and np.allclose(rec, [1 / 2, 2 / 3, 1])
    assert M.macro_f1(cm)[0] == pytest.approx(np.mean([2 / 3, 2 / 3, 2 / 3]))
    assert M.balanced_accuracy(cm) == pytest.approx(np.mean([.5, 2 / 3, 1]))
    cm2 = np.array([[2, 0, 0], [0, 3, 0], [0, 0, 0]])                                   # class 2 absent and never predicted
    assert M.macro_f1(cm2) == (1.0, 2)
    cm3 = np.array([[2, 0, 1], [0, 3, 0], [0, 0, 0]])                                   # class 2 absent but predicted once
    assert M.macro_f1(cm3)[1] == 2 and M.macro_f1(cm3)[0] == pytest.approx(np.mean([0.8, 1.0]))
    cm4 = np.array([[0, 2, 0], [0, 3, 0], [0, 0, 1]])                                   # class 0 present, never predicted -> F1 = 0
    assert M.macro_f1(cm4)[1] == 3 and M.macro_f1(cm4)[0] == pytest.approx(np.mean([0.0, 0.75, 1.0]))
    prob = np.array([[.7, .2, .1], [.1, .8, .1]]); yy = np.array([0, 2]); mm = np.ones(2, bool)
    assert M.log_loss(yy, prob, mm) == pytest.approx(-(np.log(.7) + np.log(.1)) / 2)
    assert M.brier(yy, prob, mm) == pytest.approx(((.3 ** 2 + .2 ** 2 + .1 ** 2) + (.1 ** 2 + .8 ** 2 + .9 ** 2)) / 2)
    assert M.average_precision([1, 0, 1, 0], [.9, .8, .7, .1]) == pytest.approx((1 + 2 / 3) / 2)
    acc = M.ClassificationAccumulator(1); acc.add(yy, prob, mm, np.zeros(2, int)); r = acc.result()[0]
    assert r["log_loss"] == pytest.approx(M.log_loss(yy, prob, mm)) and r["confusion"] == [[1, 0, 0], [0, 0, 0], [0, 1, 0]]
    assert r["ece_ovr"][0] == pytest.approx(M.ece_ovr(yy, prob, mm, 0))


# ---------------- evaluation population consistency ----------------
def test_evaluator_population_consistency(tmp_path):
    d = toy(); P = toy_pops(d)
    D = ds(d, lookback=3)
    ev = Evaluator(d, P, "validation", splits=SPL, activity=np.zeros(N, np.int8))
    for b in D.batches(16):
        pr = {"departures": b["y_departures"] + 1.0, "arrivals": b["y_arrivals"].astype(float),
              "status": np.eye(3)[np.maximum(b["y_status"], 0)] * 0.9 + 0.1 / 3}
        ev.add(b, pr)
    S = ev.summary(train_mean=np.ones((N, 2)))
    rows = {(r["population"], r["horizon"], r["family"], r["stratum"]): r for r in S["tasks"]["departures"]}
    for p in POPULATIONS:
        for hj, h in enumerate(spec.HORIZONS):
            assert rows[(p, h, "all", "all")]["n"] == ev.masks["departures"][p][:, hj].sum()
    assert rows[("full", 1, "all", "all")]["mae"] == pytest.approx(1.0)
    st = {(r["population"], r["horizon"], r["family"]): r for r in S["tasks"]["status"]}
    assert st[("full", 1, "all")]["macro_f1"] == pytest.approx(1.0)
    m = ev.masks["departures"]
    assert not (m["operational"] & ~m["full"]).any() and not (m["dis_any_affected"] & ~m["full"]).any()
    # identical populations regardless of lookback / model
    ev2 = Evaluator(d, P, "validation", splits=SPL, activity=np.zeros(N, np.int8))
    for p in POPULATIONS:
        assert np.array_equal(ev.masks["status"][p], ev2.masks["status"][p])
    ev.save(tmp_path, train_mean=np.ones((N, 2)))
    o = np.load(tmp_path / "origin_metrics.npz")
    assert o["reg_departures"][..., 0, 0].sum() == m["full"].sum()
    for pi, p in enumerate(POPULATIONS):                                                # per-origin stats for every population
        assert o["reg_departures"][..., pi, 0].sum() == m[p].sum()
    with pytest.raises(AssertionError):
        ev.add(next(D.batches(2)), pr)


# ---------------- real cache (skipped when absent) ----------------
real = pytest.mark.skipif(not (CACHE / "manifest.json").exists(), reason="real contract cache not built")


@real
def test_real_cache_training_only_and_leakage():
    man = json.loads((CACHE / "manifest.json").read_text(encoding="utf-8"))
    assert man["checks"]["future_observations"] == 0 and man["checks"]["p1_cells_differing_from_UM_C0_002"] == 0
    d = ContractData(CACHE)
    tr = spec.SPLITS["train"][1]
    ftv = d.flow_time_valid
    x = np.asarray(d.flows[:tr, :50], np.float64)[ftv[:tr]]
    assert np.allclose(x.mean(0), d.flow_mean[:50], atol=1e-4)                          # normalisation fitted on train only
    allx = np.asarray(d.flows[:, :50], np.float64)[ftv]
    assert not np.allclose(allx.mean(0), d.flow_mean[:50], atol=1e-3)
    a = np.asarray(d.age_min[::97]); assert (a >= -1).all()                             # no observation after its grid instant
    od = d.adjacency("od"); assert np.all(od.sum(1) <= 1 + 1e-5) and np.all(np.diag(od) == 0)
    A = d.adjacency("distance"); assert np.allclose(A, A.T) and (A > 0).sum(1).min() >= 10


@real
def test_real_status_encoding_sample():
    d = ContractData(CACHE)
    for a in (61, 20000, 36000):
        s = np.asarray(d.status[a:a + 200]); known = (np.asarray(d.reliability[a:a + 200]) & 1) == 0
        c = spec.status_class_from_counts(s[..., 0], s[..., 1], s[..., 4], s[..., 5], known)
        assert np.array_equal(c, np.asarray(d.status_class[a:a + 200]))


def test_uncertainty_rules():
    from src.contract.uncertainty import bootstrap_mae, paired_mae
    rng = np.random.default_rng(1)
    origins = np.arange(96 * 20)
    n = np.full(len(origins), 100.0)
    sae_b = rng.uniform(90, 110, len(origins))
    reg_b = np.stack([n, sae_b, sae_b * 2], 1)
    assert paired_mae(origins, reg_b, reg_b)["verdict"] == "inconclusive"
    reg_a = reg_b.copy(); reg_a[:, 1] *= 0.9
    assert paired_mae(origins, reg_a, reg_b)["verdict"] == "A better"
    reg_c = reg_b.copy(); reg_c[:, 1] *= 0.999                                          # < 1% improvement -> no claim
    assert paired_mae(origins, reg_c, reg_b)["verdict"] == "inconclusive"
    r = bootstrap_mae(origins, reg_b)
    assert r["days"] == 20 and r["mae_ci"][0] <= r["mae"] <= r["mae_ci"][1]
