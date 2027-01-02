import numpy as np
import pytest
from pyqed.qchem.dft.grid import (becke_weight_response, _forward_becke_weight_response,
                                _numpy_becke_weight_response)
from pyqed.qchem.dft.grid import becke_partition


@pytest.mark.parametrize('natom', [1, 2, 5, 10])
def test_reverse_becke_matches_forward(natom):
    rng = np.random.default_rng(70+natom)
    atoms = rng.normal(size=(natom, 3))*2
    coords = np.vstack((atoms, rng.normal(size=(1031, 3))*4, [[1e5, 0., 0.]]))
    owners = np.arange(len(coords)) % natom
    weights = rng.normal(size=len(coords))
    expected = _forward_becke_weight_response(coords, atoms, owners, weights)
    actual = becke_weight_response(coords, atoms, owners, weights)
    np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-11)
    np.testing.assert_allclose(actual,
        _numpy_becke_weight_response(coords, atoms, owners, weights), atol=2e-13, rtol=2e-11)
    np.testing.assert_allclose(actual.sum(axis=0), 0, atol=2e-13)
    values = rng.normal(size=len(coords))
    contracted = becke_weight_response(coords, atoms, owners, weights, values=values)
    np.testing.assert_allclose(contracted, np.einsum('agx,g->ax', expected, values),
                               atol=2e-12, rtol=2e-11)


def test_coincident_centers_and_empty_grid():
    atoms = np.zeros((2, 3))
    coords = np.array([[0., 0., 0.], [1., 0., 0.]])
    np.testing.assert_array_equal(becke_weight_response(coords, atoms, [0, 1], [1., 1.]), 0.)
    assert becke_weight_response(np.empty((0, 3)), atoms, [], []).shape == (2, 0, 3)
    np.testing.assert_array_equal(
        becke_weight_response(np.empty((0, 3)), atoms, [], [], values=[]), np.zeros((2, 3)))


def test_becke_separation_threshold():
    atoms = np.array([[0., 0., 0.], [1.e-14, 0., 0.]])
    coords = np.array([[.2e-14, .5e-14, 0.], [1.e-14, 1.4e-14, .4e-14]])
    args = coords, atoms, [0, 1], [1.e-14, 1.e-14]
    np.testing.assert_allclose(becke_weight_response(*args), _numpy_becke_weight_response(*args),
                               rtol=0., atol=1.e-14)


def test_response_input_shapes():
    atoms, coords = np.zeros((1, 3)), np.ones((2, 3))
    with pytest.raises(ValueError, match='values'):
        becke_weight_response(coords, atoms, [0, 0], [1, 1], values=[1])
    with pytest.raises(ValueError, match='owner'):
        becke_weight_response(coords, atoms, [0, 1], [1, 1])
    with pytest.raises(ValueError, match='coordinates'):
        becke_weight_response(coords.ravel(), atoms, [0, 0], [1, 1])


def test_response_without_optional_accelerator(monkeypatch):
    from pyqed.qchem.dft import grid
    atoms = np.array([[0., 0., 0.], [0., 0., 1.]])
    coords = np.array([[.1, .2, .3], [.4, .1, .5]])
    expected = _forward_becke_weight_response(coords, atoms, [0, 1], [1., 2.])
    monkeypatch.setattr(grid, '_gaussian_grid', None)
    np.testing.assert_allclose(becke_weight_response(coords, atoms, [0, 1], [1., 2.]), expected)
    np.testing.assert_allclose(
        becke_weight_response(coords, atoms, [0, 1], [1., 2.], values=[2., 3.]),
        np.einsum('agx,g->ax', expected, [2., 3.]))


def test_moving_grid_finite_difference():
    rng = np.random.default_rng(14)
    atoms, coords, direction = rng.normal(size=(3, 3)), rng.normal(size=(60, 3)), rng.normal(size=(3, 3))
    owners, weights = np.arange(60) % 3, rng.uniform(size=60)
    step = 1e-5
    plus = becke_partition(coords+step*direction[owners], atoms+step*direction)
    minus = becke_partition(coords-step*direction[owners], atoms-step*direction)
    expected = weights*(plus-minus)[owners, np.arange(60)]/(2*step)
    actual = np.einsum('agx,ax->g', becke_weight_response(coords, atoms, owners, weights), direction)
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-6)
