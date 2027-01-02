"""UM-CLOSEOUT-01 application tests (CPU).

Mechanics of the historical-replay preparation: the replay path must reproduce the frozen C5 prediction function
(architectures.train.predict) and target function, refuse missing/mismatched checkpoints (no synthetic fallback), refuse origins
outside the F4 development month, and gate forecasts on the declared validation tolerance. The models below are randomly
initialised TEST FIXTURES used only to exercise the code path; they are never written to app/assets or shown in the application.
The real-data test needs the 16-station subset of the real cache (all 40,896 rows) and is skipped when it is absent.
"""

import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from app import prepare as PRP
from app import replay as RP

SUB = Path(os.environ.get("UM_SUBSET_CACHE", r"private/cache_sub16"))
needs_sub = pytest.mark.skipif(not (SUB / "manifest.json").exists(), reason="16-station real-cache subset not available")


def test_origin_guard_blocks_official_rows():
    with pytest.raises(SystemExit):
        RP.replay_origins(RP.PERIOD[1] - 50, 1)                     # targets would reach official validation rows
    with pytest.raises(SystemExit):
        RP.replay_origins(RP.FIT_END - 96, 1)                       # before the F4 development month
    o = RP.replay_origins()
    assert o[0] == 26208 and len(o) == 7 * 96 and o[-1] + max(RP.H) < RP.DEV_END


def test_checkpoint_config_mismatch_refused():
    cfg = dict(RP.registered_config("departures"), id="A3", fold="F4", task="departures")
    RP.check_checkpoint_config(cfg, "departures")
    for bad in (dict(cfg, graph="geo"), dict(cfg, fold="F3"), dict(cfg, task="arrivals"), dict(cfg, width=96)):
        with pytest.raises(SystemExit):
            RP.check_checkpoint_config(bad, "departures")


def test_missing_checkpoint_refused(tmp_path):
    with pytest.raises(SystemExit, match="synthetic substitutes are not allowed"):
        RP.load_model(tmp_path, "status", 16)


def test_compare_tolerance():
    ref = np.full((4, 4, 3), 1.0, np.float32)
    assert RP.compare(ref + 1e-3, ref, "departures")["passed"]
    assert not RP.compare(ref + 0.5, ref, "departures")["passed"]
    p = np.full((4, 4, 3, 3), 1 / 3, np.float32)
    assert RP.compare(p, p, "status")["passed"] and not RP.compare(p + 0.1, p, "status")["passed"]


# ------------------------------------------------------------------ real 16-station subset: frozen-path equivalence
def _fixture_source(tmp):
    """checkpoints/ (random perturbed A3 weights, TEST ONLY), reference/ from the frozen architectures.train.predict, stations."""
    from src.architectures import features as FT
    from src.architectures import models as M
    from src.architectures import train as TR
    from src.baselines import store
    from src.baselines.data import DevData, truncate
    from src.contract.loader import ContractData
    from src.validation.preprocess import fit_fold_state
    torch.manual_seed(0)
    full = ContractData(SUB)
    cd = truncate(full)                                              # the C5 runner's development contract (rows < 29184)
    dd = DevData(cd, "cpu", cal_full=np.asarray(full.calendar, np.float32))
    v = dd.view(fit_fold_state(cd, RP.FIT_END))
    banks = FT.make_banks(dd, RP.TASKS)
    period = (RP.FIT_END, RP.FIT_END + 96)
    for task in RP.TASKS:
        cfg = RP.registered_config(task)
        m = M.build(cfg, task, full.N)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        d = tmp / "checkpoints" / "A3" / task / "F4_s0"
        d.mkdir(parents=True)
        torch.save(m.state_dict(), d / "final_model.pt")
        (d / "config.json").write_text(json.dumps(dict(cfg, fold="F4", task=task, job=f"A3/{task}/F4/s0")), encoding="utf-8")
        inp = lambda v_, t, per, fr, fm=None, task=task: FT.c5_inputs(v_, dd, banks, t, per, task, fr, fm)
        P, _, _ = TR.predict(m, inp, v, task, period, RP.FIT_END, 8)
        store.save_oof(tmp / "reference", "A3", "F4", task, 0, np.arange(*period), P, dict(test_fixture=True))
    pd.DataFrame(dict(node_index=range(full.N), id=[f"s{i}" for i in range(full.N)], name=[f"Station {i}" for i in range(full.N)],
                      latitude=40.7 + np.arange(full.N) * 1e-3, longitude=-73.95 - np.arange(full.N) * 1e-3,
                      total_activity=1)).to_csv(tmp / "selected_stations_1200.csv", index=False)
    return tmp


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    if not (SUB / "manifest.json").exists():
        pytest.skip("16-station real-cache subset not available")
    torch.set_num_threads(2)
    return _fixture_source(tmp_path_factory.mktemp("src"))


def _prep(src, monkeypatch, tmp, **kw):
    monkeypatch.setattr(PRP, "ASSETS", tmp)
    monkeypatch.setattr(PRP, "find_cache", lambda s: SUB)
    return PRP.prepare(src, days=1, start=RP.FIT_END, **kw)


@needs_sub
def test_replay_matches_frozen_predict_and_targets(source, monkeypatch, tmp_path):
    info = _prep(source, monkeypatch, tmp_path)                    # raises if actuals differ from the frozen target function
    assert info["forecasts_available"] and info["validation"]["all_passed"], info["validation"]
    for r in info["validation"]["rows"]:
        assert r["max_abs_diff"] < 5e-3, r                             # CPU fp32 both sides; reference stored as float16
    z = np.load(tmp_path / "replay.npz")
    n = 96
    assert z["pred_departures"].shape == (n, 4, 16) and z["pred_status"].shape == (n, 4, 16, 3)
    assert np.allclose(z["pred_status"].astype(np.float32).sum(-1), 1, atol=5e-3)
    assert z["y_status"].min() >= -1 and z["origins"][0] == RP.FIT_END and z["origins"][-1] + 12 < RP.DEV_END
    assert set(info["models"][0]) >= {"sha256", "n_params", "checkpoint"}
    st = pd.read_csv(tmp_path / "stations.csv")
    assert list(st.node_index) == list(range(16))


@needs_sub
def test_failed_validation_withholds_forecasts(source, monkeypatch, tmp_path):
    p = source / "reference" / "predictions" / "A3" / "F4_arrivals_s0.npz"
    keep = p.read_bytes()
    try:
        z = dict(np.load(p, allow_pickle=False))
        z["values"] = (z["values"].astype(np.float32) * 1.5 + 0.3).astype(z["values"].dtype)
        np.savez_compressed(p, **z)
        info = _prep(source, monkeypatch, tmp_path)
        assert not info["forecasts_available"] and not info["validation"]["all_passed"]
        assert "pred_arrivals" not in np.load(tmp_path / "replay.npz").files
    finally:
        p.write_bytes(keep)


@needs_sub
def test_bundle_roundtrip_and_tamper(source, monkeypatch, tmp_path):
    a = tmp_path / "a"
    _prep(source, monkeypatch, a, bundle_out=tmp_path / "app_bundle.zip")
    b = tmp_path / "b"; b.mkdir()
    (b / "app_bundle.zip").write_bytes((tmp_path / "app_bundle.zip").read_bytes())
    monkeypatch.setattr(PRP, "ASSETS", tmp_path / "installed")
    info = PRP.prepare(b)
    assert info["forecasts_available"] and (tmp_path / "installed" / "replay.npz").exists()
    t = tmp_path / "t"; t.mkdir()                                    # tampered member -> refused
    with zipfile.ZipFile(tmp_path / "app_bundle.zip") as f, zipfile.ZipFile(t / "app_bundle.zip", "w") as g:
        for n in f.namelist():
            data = f.read(n)
            g.writestr(n, data + b" " if n == "stations.csv" else data)
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        PRP.prepare(t)


@needs_sub
def test_observations_only_without_checkpoints(monkeypatch, tmp_path):
    src = tmp_path / "src"; src.mkdir()
    pd.DataFrame(dict(node_index=range(16), id="x", name="n", latitude=40.7, longitude=-73.9, total_activity=1)).to_csv(
        src / "selected_stations_1200.csv", index=False)
    info = _prep(src, monkeypatch, tmp_path / "assets")
    z = np.load(tmp_path / "assets" / "replay.npz")
    assert not info["forecasts_available"] and not any(k.startswith("pred_") for k in z.files)
    assert {"y_departures", "y_arrivals", "y_status", "net_flow_avail_q", "st_observed"} <= set(z.files)
