"""Bounded RI rectangles: CPU algebra checks and optional real CUDA checks."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pyqed.qchem.ri_device import RIPairDevice


@pytest.fixture(params=["numpy", "cupy"])
def backend(request, monkeypatch):
    if request.param == "cupy":
        cp = pytest.importorskip("cupy")
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("No CUDA device")
    else:
        # Exercise the same panel algorithm locally; CUDA cases run on cluster.
        cp = SimpleNamespace(
            **{k: getattr(np, k) for k in ("asarray", "zeros", "float64")},
            asnumpy=np.asarray,
        )
        monkeypatch.setitem(sys.modules, "cupy", cp)


@pytest.mark.parametrize("resident", [False, True])
def test_pair_rectangles(backend, resident):
    rng = np.random.default_rng(51)
    factors = rng.normal(size=(11, 3, 7))
    fixed, row = 16 * 7 * 7 + 16 * 7, 16 * 7
    budget = 0.1 if resident else (fixed + 2 * row) / 2**20
    device = RIPairDevice(factors, max_memory_mb=budget)
    assert device.resident == resident
    assert device.workspace_bytes <= budget * 2**20
    if not resident:
        assert device.panel_size == 2
    for left, right, i, j in [
        ([6, 1, 3], [0, 5], 0, 2),
        ([4, 4], [1, 2, 1], 1, 1),
        ([], [2], 2, 0),
    ]:
        left, right = np.array(left, dtype=int), np.array(right, dtype=int)
        expected = factors[:, i][:, left].T @ factors[:, j][:, right]
        np.testing.assert_allclose(
            device.block(left, right, i, j), expected, atol=2e-14, rtol=2e-14
        )


def test_pair_budget_and_indices(backend):
    factors = np.ones((11, 3, 7))
    with pytest.raises(MemoryError):
        RIPairDevice(factors, max_memory_mb=1e-5)
    with pytest.raises(ValueError):
        RIPairDevice(factors, max_memory_mb=float("nan"))
    device = RIPairDevice(factors, max_memory_mb=0.1)
    with pytest.raises(ValueError):
        device.block([7], [0], 0, 0)
    with pytest.raises(ValueError):
        device.block([0], [0], -1, 0)
