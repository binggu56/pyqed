"""Shared CPKS solves, blocked GGA response and bounded grid scratch."""

import numpy as np
import pytest


@pytest.mark.parametrize("max_space", [12, 60])
def test_batched_response_dependent_rhs_and_restart(max_space):
    from pyqed.qchem.dft.curvature import _solve_batched_response

    rng = np.random.default_rng(610)
    q, _ = np.linalg.qr(rng.normal(size=(60, 60)))
    matrix = (q * np.linspace(0.5, 2.0, 60)) @ q.T
    rhs = rng.normal(size=(3, 60))
    rhs = np.vstack((rhs, rhs[0] + rhs[1], np.zeros(60)))
    batch_sizes = []

    def action(v):
        batch_sizes.append(len(v))
        return v @ matrix.T

    actual = _solve_batched_response(action, rhs, np.diag(matrix), max_space=max_space)
    np.testing.assert_allclose(actual, np.linalg.solve(matrix, rhs.T).T, atol=1e-10, rtol=1e-10)
    assert max(batch_sizes) > 1
    np.testing.assert_allclose(actual[-1], 0, atol=1e-14)


def test_batched_response_indefinite_operator():
    from pyqed.qchem.dft.curvature import _solve_batched_response

    rng = np.random.default_rng(611)
    q, _ = np.linalg.qr(rng.normal(size=(30, 30)))
    matrix = (q * np.r_[np.linspace(-2.0, -0.5, 15), np.linspace(0.5, 2.0, 15)]) @ q.T
    rhs = rng.normal(size=(4, 30))
    actual = _solve_batched_response(lambda v: v @ matrix.T, rhs, np.ones(30))
    np.testing.assert_allclose(actual, np.linalg.solve(matrix, rhs.T).T, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("count", [1, 8, 11])
def test_occupied_xc_panels_match_density_and_numpy(count, monkeypatch):
    from types import SimpleNamespace
    from pyqed.qchem.dft import curvature, grid

    pytest.importorskip("pyqed.qchem._gaussian_grid")
    rng = np.random.default_rng(678)
    ng, nao, no = 37, 11, 5
    mol = SimpleNamespace(workers=4)
    g = SimpleNamespace(
        ao=rng.normal(size=(ng, nao)),
        weights=rng.normal(size=ng),
        ao_grad=rng.normal(size=(3, ng, nao)),
    )
    co = rng.normal(size=(nao, no)) / nao
    changes = rng.normal(size=(count, no, nao)).transpose(0, 2, 1)
    kernel = rng.normal(size=(4, 4, 2 * ng))[:, :, ::2]
    kernel = kernel + kernel.swapaxes(0, 1)
    d = 2 * changes @ co.T
    density = d + d.transpose(0, 2, 1)
    initial = rng.normal(size=changes.shape)

    def apply(b):
        out = initial.copy()
        curvature._add_occupied_xc(out, mol, co, g, kernel, 13, b, density)
        return out

    actual = apply(changes)
    np.testing.assert_allclose(actual, apply(None), rtol=1e-12, atol=1e-12)
    monkeypatch.setattr(grid, "_gaussian_grid", None)
    np.testing.assert_allclose(actual, apply(changes), rtol=1e-12, atol=1e-12)


def test_occupied_xc_rejects_inconsistent_orbital_dimensions():
    engine = pytest.importorskip("pyqed.qchem._gaussian_grid")
    with pytest.raises(ValueError, match="occupied XC"):
        engine.occupied_xc_response(
            np.ones((4, 7, 3)), np.ones((4, 7, 2, 4)), np.ones((4, 4, 7)), np.ones(7)
        )


def test_shared_xc_matrix_tiles(monkeypatch):
    from types import SimpleNamespace
    from pyqed.qchem.dft import curvature

    # A single response exceeds the grid worker budget. Include a partial
    # last tile and several panels with a signed, symmetric GGA kernel.
    rng = np.random.default_rng(68)
    no, nv, ng = 54, 55, 17
    n, size = no + nv, no * nv
    mol = SimpleNamespace(nao=n, workers=3)
    ao = rng.normal(size=(4, ng, n)) / np.sqrt(n)
    grid = SimpleNamespace(ao=ao[0], ao_grad=ao[1:], weights=rng.normal(size=ng))
    kernel = rng.normal(size=(4, 4, ng))
    kernel += kernel.swapaxes(0, 1)
    calls = []
    executor = curvature.ThreadPoolExecutor

    def pool(max_workers):
        calls.append(max_workers)
        return executor(max_workers)

    monkeypatch.setattr(curvature, "ThreadPoolExecutor", pool)
    co, cv = np.split(np.eye(n), [no], axis=1)
    matrix = np.zeros((size, size), order="F")
    curvature._add_orbital_xc(matrix, mol, co, cv, grid, kernel, 7)
    assert calls == [mol.workers]
    o, v = ao[:, :, None, :no], ao[:, :, no:, None]
    products = v * o[0]
    products[1:] += v[0] * o[1:]
    products = products.reshape(4, ng, size)
    vectors = rng.normal(size=(size, 3))
    expected = 4 * np.einsum(
        "agi,abg,bgj,g->ij", products, kernel, products @ vectors, grid.weights, optimize=True
    )
    np.testing.assert_allclose(matrix @ vectors, expected, atol=1.0e-12, rtol=0.0)


@pytest.mark.parametrize("workers,block_size", [(32, 1024), (4, 1024), (4, 17)])
def test_grid_scratch_reserves_useful_blocks(workers, block_size):
    from pyqed.qchem.dft.grid import _grid_partials

    # Benzene/def2-SVP curvature has 33 independent Cartesian directions.
    points, nao, n = 66000, 114, 33
    per_point = 8 * (84 * 120 + 4 * 36**2 + 24 * n)
    private = 8 * (n * (nao**2 + n) + 22 * nao**2)
    groups = list(
        _grid_partials(list, points, block_size, workers, per_point, private, target_points=48)
    )
    assert 2 <= len(groups) <= workers
    pos = 0
    for group in groups:
        for part in group:
            assert part.start == pos and 0 < part.stop - pos <= block_size
            if part is not group[-1]:
                assert part.stop - pos >= min(48, block_size)
            pos = part.stop
    assert pos == points
    peak = max(part.stop - part.start for group in groups for part in group)
    scratch = peak * per_point + private
    assert len(groups) * scratch <= 64 * 1024**2


@pytest.mark.parametrize(
    "batch_weights,batch_gradients", [(False, False), (True, False), (False, True), (True, True)]
)
def test_weighted_cartesian_contraction_strided(batch_weights, batch_gradients, monkeypatch):
    from pyqed.qchem.dft import curvature, grid

    rng = np.random.default_rng(510)
    w = rng.normal(size=(2, 3, 22))[:, :, ::2]
    a = rng.normal(size=(2, 3, 22, 8))[:, :, ::2, ::-2]
    if not batch_weights:
        w = w[0]
    if not batch_gradients:
        a = a[0]
    expected = np.sum(w[..., :, :, None] * a, axis=-3)
    np.testing.assert_allclose(curvature._weighted_gradient(w, a), expected, atol=2e-14)
    monkeypatch.setattr(grid, "_gaussian_grid", None)
    np.testing.assert_allclose(curvature._weighted_gradient(w, a), expected, atol=2e-14)
