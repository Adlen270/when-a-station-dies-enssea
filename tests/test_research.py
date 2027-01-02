"""Tests for the C1 research engine (src/research): second moments, linear information, helpers, training-only data."""

import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scipy.linalg import toeplitz

from src.research.common import (TRAIN_END, acov, bh, ccov, cluster_boot, cluster_boot_samples, lin_info_multi,
                                 representation_bank)

CACHE = Path("work/UM-C0-003/cache")
ROOT = Path(os.environ.get("URBAN_MOBILITY_DATA_ROOT", ""))


def ar1(T=60000, phi=0.7, S=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    e = torch.randn(T, S, generator=g)
    z = torch.zeros(T, S)
    for t in range(1, T):
        z[t] = phi * z[t - 1] + e[t]
    return z


def test_acov_matches_direct_masked():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(500, 2)).astype(np.float32); m = rng.random((500, 2)) > 0.2
    g, c = acov(torch.tensor(z), torch.tensor(m), 5, center=False)
    for l in range(6):
        for s in range(2):
            v = m[l:, s] & m[:500 - l, s]
            assert abs(g[l, s].item() - (z[l:, s] * z[:500 - l, s])[v].mean()) < 1e-5
            assert c[l, s].item() == v.sum()


def test_ccov_sign_convention():
    z = ar1(5000, S=1)
    z2 = torch.roll(z[:, 0], 3)[:, None]                 # z2[t] = z[t-3]
    m = torch.ones_like(z, dtype=torch.bool)
    cc, _ = ccov(z, z2, m, m, 5)
    assert int(cc[:, 0].argmax()) - 5 == -3


def test_lin_info_ar1_theory_and_batched_matches_numpy():
    phi = 0.7
    z = ar1(phi=phi)
    m = torch.ones_like(z, dtype=torch.bool)
    g = acov(z, m, 700, center=False, biased=True)[0].T
    bank, _ = representation_bank()
    for h in (1, 2, 4):
        r = lin_info_multi(g, g, {"raw_1": bank["raw_1"]}, h)["raw_1"][0]
        assert np.allclose(r, phi ** (2 * h), atol=0.02)
    out = lin_info_multi(g, g, {f"raw_{L}": bank[f"raw_{L}"] for L in (8, 96, 192)}, 1, chunk=2)   # batched (chunk > 1)
    gn = g.double().numpy()
    for s in range(gn.shape[0]):
        G = toeplitz(gn[s, :192]) + 1e-4 * gn[s, 0] * np.eye(192)
        ref = gn[s, 1:193] @ np.linalg.solve(G, gn[s, 1:193]) / gn[s, 0]
        assert abs(out["raw_192"][0][s] - ref) < 1e-5
        assert out["raw_8"][0][s] <= out["raw_96"][0][s] + 1e-6 <= out["raw_192"][0][s] + 2e-6   # nested sets: monotone


def test_runs_drop_censored():
    from src.research.disruption import _runs
    m = torch.zeros(10, 2, dtype=torch.bool)
    m[0:3, 0] = True; m[5:7, 0] = True; m[8:10, 1] = True; m[2:4, 1] = True
    n, s, e = _runs(m)
    assert sorted(zip(n.tolist(), s.tolist(), e.tolist())) == [(0, 5, 7), (1, 2, 4)]


def test_bootstrap_and_bh():
    est, lo, hi = cluster_boot(np.array([[1.0], [2.0], [3.0]]), np.array([[1.0], [1.0], [1.0]]), B=200)
    assert abs(est[0] - 2.0) < 1e-12 and lo[0] <= 2.0 <= hi[0]
    e2, reps = cluster_boot_samples(np.array([[1.0, 2.0]] * 5), np.ones((5, 2)), B=50)
    assert np.allclose(reps[:, 0] - reps[:, 1], -1.0)
    assert bh([0.001, 0.02, 0.04, 0.5]).tolist() == [True, True, False, False]


def test_fill_bin_codes():
    from src.research.multitask import fill_bin
    class D:
        bikes = torch.tensor([[0.0, 1, 5, 10, -1]]); docks = torch.tensor([[5.0, 9, 5, 0, 3]])
    assert fill_bin(D).tolist() == [[0, 1, 3, 6, -1]]


@pytest.mark.skipif(not (CACHE / "manifest.json").exists() or not (ROOT / "selected_stations_1200.csv").exists(), reason="cache/data not available")
def test_c1data_training_rows_only():
    os.environ["C1_ALLOW_CPU"] = "1"
    from src.research.common import C1Data
    d = C1Data(CACHE, ROOT, "cpu", stations=[0, 7, 500])
    assert d.T == TRAIN_END and d.flows.shape == (TRAIN_END, 3, 2)
    fl = np.load(CACHE / "inputs/flows.npy", mmap_mode="r")
    assert np.array_equal(d.flows.numpy(), np.asarray(fl[:TRAIN_END])[:, [0, 7, 500]].astype(np.float32))
    mu = d.seasonal_ref(d.flows, (0, 19488))
    k = int(d.key[100]); sel = (d.key[:19488] == k) & d.fv[:19488]
    assert abs(mu[k, 1, 0].item() - d.flows[:19488][sel][:, 1, 0].mean().item()) < 1e-4
