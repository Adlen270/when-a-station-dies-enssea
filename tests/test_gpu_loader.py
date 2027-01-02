"""Device loader equivalence with the validated CPU loader (runs on CPU torch; on CUDA in the L4 pilot)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.contract import spec
from src.contract.gpu_loader import DeviceContract, compare
from src.contract.loader import ContractData, ForecastDataset
from tests.test_contract import CACHE, SPL, toy


def _check(d, dev, split, origins, splits=None, **kw):
    w = spec.WindowSpec(**kw)
    ds = ForecastDataset(d, split, w, origins=origins, splits=splits)
    cb = next(ds.batches(len(origins)))
    ok, res = compare(cb, dev.batch(origins, split, w, splits))
    assert ok, {k: v for k, v in res.items() if v["max_abs_diff"] > 1e-5 or v.get("sanitise_violation", 0)}
    assert set(cb) == set(dev.batch(origins, split, w, splits))


@pytest.mark.parametrize("ft", ["bin", "cumulative"])
@pytest.mark.parametrize("L", [1, 5, 40])
def test_toy_equivalence(ft, L):
    d = toy(); dev = DeviceContract.from_data(d)
    for split, o in (("train", [0, 1, 3, 39, 94, 95]), ("validation", [96, 97, 106, 110, 140, 143]), ("test", [144, 180, 191])):
        _check(d, dev, split, np.array(o), SPL, lookback=L, flow_target=ft)
    _check(d, dev, "validation", np.array([96, 120]), SPL, lookback=L, flow_target=ft, use_weather=True, tasks=("arrivals", "status"))


def test_sanitised_targets():
    d = toy(); dev = DeviceContract.from_data(d)
    b = dev.batch([95], "train", spec.WindowSpec(lookback=3), SPL)                     # h>=2 cross into validation
    assert (b["y_departures"][0, 1:] == 0).all() and not b["m_departures"][0, 1:].any()
    assert (b["y_status"][0] == -1).all()
    with pytest.raises(AssertionError):
        dev.batch([96], "train", spec.WindowSpec(), SPL)


real = pytest.mark.skipif(not (CACHE / "manifest.json").exists(), reason="real cache not built")


@real
def test_real_equivalence_cpu_device():
    d = ContractData(CACHE)
    dev = DeviceContract.from_data(d)
    o_tr = np.array([0, 1, 60, 61, 95, 29183 - 11, 29182, 29183])
    o_va = np.array([29184, 29185, 29200, 35039 - 12, 35039])
    for L in (1, 12):
        _check(d, dev, "train", o_tr, lookback=L)
        _check(d, dev, "validation", o_va, lookback=L, flow_target="cumulative")
