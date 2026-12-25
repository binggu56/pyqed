"""Regression tests for scratch storage in the compiled AO integral kernels."""

import weakref

import numpy as np
import pytest

basis = pytest.importorskip("pyqed.qchem._basis_cy")


def test_repeated_kinetic_lowering_has_bounded_rss():
    process = pytest.importorskip("psutil").Process()
    # The kinetic recurrence lowers each s or p component below zero.
    shells = np.tile(np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int64), (8, 1))
    origins = np.zeros_like(shells, dtype=float)
    origins[:, 2] = np.arange(len(shells)) * 0.1
    exps = np.tile([0.4, 1.0, 2.0], (len(shells), 1))
    args = (shells, origins, exps, np.ones_like(exps),
            np.full(len(shells), 3, dtype=np.int64), np.empty((0, 3)), np.empty(0))
    for _ in range(5):
        basis.compute_one_electron(*args)
    start = process.memory_info().rss
    for _ in range(100):
        basis.compute_one_electron(*args)
    assert process.memory_info().rss - start < 8 * 1024**2


def test_ri_pair_workspace_matches_reference_and_rejects_bad_range():
    packed = (np.array([[0, 0, 0], [0, 1, 0]], dtype=np.int64),
              np.array([[0., 0., 0.], [0.2, -0.3, 0.4]]),
              np.array([[0.5, 1.2], [0.8, 0.]]), np.array([[0.6, 0.2], [1., 0.]]),
              np.array([2, 1], dtype=np.int64))
    bounds = np.ones((2, 2)), np.ones(2)
    pair_outer = basis.compute_ri_j3_packed_range_pair_outer
    with pytest.raises(ValueError, match="Invalid auxiliary range"):
        pair_outer(*packed, *packed, -1, 2, *bounds)
    args = (*packed, *packed, 0, 2, *bounds)
    reference, *_ = basis.compute_ri_j3_packed_range(*args)
    actual, *_ = pair_outer(*args)
    np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-12)


def test_shell_scratch_released_on_quartet_failure(monkeypatch):
    one = np.ones((1, 1))
    args = (np.zeros((1, 3), dtype=np.int64), np.zeros((1, 3)), one, one,
            np.ones(1, dtype=np.int64), one, np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int64))
    empty, zeros = np.empty, np.zeros
    buffers = []

    def track_empty(*args, **kwargs):
        array = empty(*args, **kwargs)
        buffers.append(weakref.ref(array))
        return array

    def fail_quartet(shape, **kwargs):
        if shape == (1, 1, 1, 1):
            raise MemoryError("quartet allocation")
        return zeros(shape, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(np, "empty", track_empty)
        patch.setattr(np, "zeros", fail_quartet)
        with pytest.raises(MemoryError, match="quartet allocation"):
            basis.compute_eri_s8_blocked(*args)
    assert buffers and all(ref() is None for ref in buffers)
    eri, *_ = basis.compute_eri_s8_blocked(*args)
    dense, *_ = basis.compute_dense_eri(*args[:6])
    np.testing.assert_allclose(eri, dense.ravel(), rtol=1e-12)


def test_pair_capacity_rejects_index_overflow_before_allocation():
    shells = np.zeros((1, 3), dtype=np.int64)
    exps = np.ones((1, 65536))
    with pytest.raises(OverflowError, match="Pair count"):
        basis.compute_dense_eri(shells, np.zeros((1, 3)), exps, exps,
                                np.ones(1, dtype=np.int64), np.ones((1, 1)))
