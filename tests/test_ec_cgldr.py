"""Aligned EC bath regression with a moving electronic basis and an intruder."""
import numpy as np
import pytest

from pyqed.dvr import DVR
from pyqed.ldr import CGLDR
from pyqed.mps.mps import _mpo_to_dense_operator
from pyqed.qchem import EC


def test_anharmonic_factors_and_batched_residuals():
    from pyqed.ldr.anharmonic import cut_factors, matrix_residuals, oscillator_factors

    knots = np.array([-2.4, -1.2, 1.2, 2.4])
    h = np.array([np.eye(2), 2*np.eye(2)])
    f = h[None] * .25
    g = h[None, None] * .5

    def matrix(q):
        x = q[0]
        return h + x*f[0] + .5*x*x*g[0, 0] + x**3*h

    table = matrix_residuals(matrix, h, f, g, (knots,), [(0,)])[0,]
    np.testing.assert_allclose(table, knots[:, None, None, None]**3*h)
    np.testing.assert_allclose(cut_factors(knots, knots)["single"], np.eye(4))
    np.testing.assert_allclose(cut_factors(knots, .7)["single"] @ knots**3, .7**3)
    projected = oscillator_factors(knots, 3)["single"]
    refined = oscillator_factors(knots, 3, order=96)["single"]
    np.testing.assert_allclose(projected, refined, atol=1e-12, rtol=0)
    parity = (-1.)**np.arange(3)
    np.testing.assert_allclose(projected[::-1], parity[:, None]*projected*parity, atol=1e-12)


class MovingFrame:
    def metric(self, labels):
        return np.eye(3)

    def frame(self, q):
        t = q[1] + 2*q[2]
        c, s = np.cos(t), np.sin(t)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) * np.exp(1j*t*np.arange(3))

    def overlap(self, labels, left, right):
        return self.frame(left).conj().T @ self.frame(right)

    def potential(self, q):
        r, x, y = q
        x -= .1
        y += .2
        v = x + 1j*y + (2+r)*x*y + .7j*x*x*y
        return np.array([[r*x + y*y + x**4, v, 0],
                         [v.conjugate(), 2 + x*x + r*y**3, 0],
                         [0, 0, 4-20*x]])

    def hamiltonian(self, labels, q):
        u = self.frame(q)
        return u.conj().T @ self.potential(q) @ u


def setup_solver(ec, path=None, **options):
    grid = DVR(domains=((-0.3, .5), (-.3, .3), (-.6, .2)), npts=(3, 3, 3),
               names=("x", "r", "y"), mass=1.)
    return CGLDR(grid, reaction_coords=("r",), center=(.1, -.2), state_ids=(0, 1),
                 solver=ec, to_geometry=options.pop("to_geometry", lambda q: (q["r"], q["x"], q["y"])),
                 electronic_cache=path, **options)


def test_aligned_matrix_and_joint_residual(tmp_path):
    method = MovingFrame()
    ec = EC(None, method).fit([0, 1, 2])
    path = tmp_path / "aligned.npz"
    options = dict(anharmonic=(("x", "y"),), alignment_step=.001)
    dyn = setup_solver(ec, path, **options).prepare_electronic_data()
    data = dyn.electronic_data
    assert data.metadata["derivative_frame"] == "aligned"
    assert all(d["changed_root_sets"] > 0 for d in data.metadata["alignment"])
    assert min(d["minimum_overlap_singular_value"] for d in data.metadata["alignment"]) > .99999
    field = data.separable_hamiltonian.evaluate()
    for i, r in enumerate(dyn.x[0]):
        q = (r, .1, -.2)
        u = method.frame(q) @ ec.basis @ ec.point(q).coefficients[:, :2]
        v = u[:2]
        f = np.array([[[r, 1], [1, 0]], [[0, 1j], [-1j, 0]]])
        g = np.zeros((2, 2, 2, 2))
        g[0, 0, 1, 1] = g[1, 1, 0, 0] = 2.
        g[0, 1] = g[1, 0] = [[0, 2+r], [2+r, 0]]
        np.testing.assert_allclose(data.hamiltonian_gradients[i], v.conj().T @ f @ v, atol=3e-7)
        np.testing.assert_allclose(data.hamiltonian_hessians[i], v.conj().T @ g @ v, atol=3e-6)
        for a, x in enumerate(dyn.x[1]):
            for b, y in enumerate(dyn.x[2]):
                expected = u.conj().T @ method.potential((r, x, y)) @ u
                np.testing.assert_allclose(field[i, a, b], expected, atol=2e-12, rtol=0)
    # Moving bases use the potential MPO, fixed split uses its exponential.
    dense = _mpo_to_dense_operator(dyn._build_potential_hamiltonian_mpo())
    expected = np.einsum("xyzij,xyzabc->ixyzjabc", field, np.eye(27).reshape((3,)*6))
    np.testing.assert_allclose(dense, expected.reshape(54, 54), atol=1e-11, rtol=0)
    loaded = setup_solver(ec, path, **options).prepare_electronic_data()
    np.testing.assert_allclose(loaded.electronic_data.separable_hamiltonian.evaluate(), field)
    with pytest.raises(ValueError, match="settings"):
        setup_solver(ec, path, anharmonic=True).prepare_electronic_data()
    with pytest.raises(ValueError, match="settings"):
        setup_solver(ec, path, anharmonic=(("x", "y"),)).prepare_electronic_data()
    refit = EC(None, method).fit([0, 1, 2])
    with pytest.raises(ValueError, match="settings"):
        setup_solver(refit, path, **options).prepare_electronic_data()
    data.metadata["harmonic_frequencies"] = dict(r=1., x=1., y=1.)
    dyn.run(dyn.initial_state(0), time_step=.001, integrator="split", steps=2, output_every=1, save_data=False)
    assert dyn.compute_populations().shape == (3, 2)
    np.testing.assert_allclose(dyn.states[-1].norm(), 1., atol=1e-10)


def test_quadratic_and_axial_only():
    ec = EC(None, MovingFrame()).fit([0, 1, 2])
    data = setup_solver(ec).prepare_electronic_data().electronic_data
    assert data.separable_hamiltonian is None
    assert all(d["evaluations"] == 9 for d in data.metadata["alignment"])
    dyn = setup_solver(ec, anharmonic=True).prepare_electronic_data()
    field = dyn.electronic_data.separable_hamiltonian.evaluate()
    for i, r in enumerate(dyn.x[0]):
        q = (r, .1, -.2)
        u = ec.method.frame(q) @ ec.basis @ ec.point(q).coefficients[:, :2]
        for a, x in enumerate(dyn.x[1]):
            expected = u.conj().T @ ec.method.potential((r, x, -.2)) @ u
            np.testing.assert_allclose(field[i, a, 1], expected, atol=1e-12)
    with pytest.raises(ValueError, match="expanded"):
        setup_solver(ec, anharmonic=("r",))


class TrainingDerivatives:
    """Four nonorthogonal snapshots span three moving complex basis vectors."""

    labels = np.array([[1., .3, 0., .2], [.2, 1., .1, 0.], [0., 0., 1., 1.]])
    generator = np.array([[1j, 1., .3j, .2], [-1., 0., 1., 0.],
                          [.3j, -1., 0., .1], [-.2, 0., -.1, 0.]])
    first = np.array([[[1., .1j, .4], [-.1j, -1., .2], [.4, .2, 0.]],
                      [[0., .5, -.2j], [.5, 0., .3], [.2j, .3, .1]]])
    mixed = np.diag([.2, .8, .3])

    def metric(self, labels):
        return self.labels.T @ self.labels

    def hamiltonian(self, labels, point):
        r, x, y = np.ravel(point)
        x, y = x-.1, y+.2
        h = np.diag([r, -r, 3.]) + x*self.first[0] + y*self.first[1] + x*y*self.mixed
        return self.labels.T @ h @ self.labels

    def overlap(self, labels, left, right):
        from scipy.linalg import expm
        def phase(t):
            t = np.ravel(t)
            return t[1] + 2*t[2] + (t[1]-.1)*(t[2]+.2)
        u = expm((phase(right)-phase(left))*self.generator)
        return self.labels.T @ u[:3, :3] @ self.labels

    def hamiltonian_derivatives(self, labels, q, modes):
        np.testing.assert_allclose(modes, np.eye(3)[1:])
        assert np.allclose(np.ravel(q)[1:], [.1, -.2])
        d2 = np.array([[0., 1.], [1., 0.]])[:, :, None, None] * self.mixed
        return self.labels.T @ self.first @ self.labels, self.labels.T @ d2 @ self.labels

    def overlap_derivatives(self, labels, q, modes):
        m = self.generator
        d1 = np.array([1., 2.])[:, None, None] * m
        d2 = d1[:, None] @ d1[None] + np.array([[0., 1.],[1., 0.]])[:, :, None, None]*m
        return (self.labels.T @ d1[:, :3, :3] @ self.labels,
                self.labels.T @ d2[:, :, :3, :3] @ self.labels)


@pytest.mark.parametrize("fixed", [False, True])
def test_projected_derivatives_at_crossing(fixed):
    from pyqed.ldr.overlap import _matrix_derivatives

    method = TrainingDerivatives()
    method.fixed_basis = fixed
    ec = EC(None, method).fit(range(4))
    assert ec.rank == 3
    q, modes = np.array([0., .1, -.2]), np.eye(3)[1:]
    with pytest.raises(ValueError, match="degenerate"):
        ec.aligned_derivatives(q, modes, [0])
    for states in ([1, 0], [2, 0, 1]):
        p, f, g = ec.aligned_derivatives(q, modes, states)
        def matrix(delta):
            return ec.aligned_hamiltonian(p, q + delta @ modes, states)[0]
        _, ff, gg = _matrix_derivatives(matrix, 2, 2.e-4)
        np.testing.assert_allclose(f, ff, atol=4e-7)
        np.testing.assert_allclose(g, gg, atol=4e-6)


def test_restrict_after_alignment():
    """An extra alignment root changes curvature even at constant EC rank."""
    from pyqed.ldr.overlap import _matrix_derivatives

    ec = EC(None, TrainingDerivatives()).fit(range(4))
    q, modes = np.array([0., .1, -.2]), np.eye(3)[1:]
    p, f, g = ec.aligned_derivatives(q, modes, [0, 1, 2])
    _, _, pair_g = ec.aligned_derivatives(q, modes, [0, 1])

    def projected(delta):
        other = ec.point(q + delta @ modes)
        u, _, vh = np.linalg.svd(ec.overlap(p, other)[:2], full_matrices=False)
        w = u @ vh
        return (w * other.energies) @ w.conj().T

    _, ff, gg = _matrix_derivatives(projected, 2, 2.e-4)
    np.testing.assert_allclose(f[:, :2, :2], ff, atol=4e-7)
    np.testing.assert_allclose(g[:, :, :2, :2], gg, atol=4e-6)
    assert np.max(abs(pair_g - gg)) > .1


def test_training_derivatives_cgldr():
    method = TrainingDerivatives()
    ec = EC(None, method).fit(range(4))
    analytic = setup_solver(ec, expansion_modes=np.eye(3)[1:],
                            to_geometry=lambda q: np.array([[q["r"], q["x"], q["y"]]])).prepare_electronic_data()
    data = analytic.electronic_data
    assert data.metadata["derivative_source"] == "analytic_ec_response"
    assert all(d["evaluations"] == 1 for d in data.metadata["alignment"])
    fd = setup_solver(ec, alignment_step=.0002).prepare_electronic_data().electronic_data
    np.testing.assert_allclose(data.hamiltonian_gradients, fd.hamiltonian_gradients, atol=2e-6)
    np.testing.assert_allclose(data.hamiltonian_hessians, fd.hamiltonian_hessians, atol=1e-5)


def test_cross_training_response_all_bath_pairs():
    """Individual diagonal snapshot derivatives vanish for every coupling."""
    class Pair:
        fixed_basis = True
        def metric(self, labels):
            return np.eye(2)

        def hamiltonian(self, labels, geometry):
            assert np.all(geometry == 0.)
            return np.diag([0., 3.])

        def hamiltonian_derivatives(self, labels, geometry, modes):
            v = modes @ np.arange(1., 23.)
            f = v[:, None, None]*np.array([[0., 1.], [1., 0.]])
            return f, np.zeros((22, 22, 2, 2))

    ec = EC(None, Pair()).fit(["left", "right"])
    _, f, g = ec.aligned_derivatives(np.zeros(22), np.eye(22), [0])
    np.testing.assert_allclose(f, 0.)
    v = np.arange(1., 23.)
    np.testing.assert_allclose(g[:, :, 0, 0], -2*np.outer(v, v)/3)


def test_incomplete_matrix_response():
    provider = TrainingDerivatives()
    provider.overlap_derivatives = None
    ec = EC(None, provider).fit(range(4))
    assert not ec.supports_aligned_derivatives
    with pytest.raises(NotImplementedError, match="overlap"):
        ec.aligned_derivatives(np.zeros(3), np.eye(3)[1:], [0, 1])
    provider.fixed_basis = True
    provider.hamiltonian_derivatives = lambda *args: (np.zeros((2, 2, 2)), np.zeros((2, 2, 2, 2)))
    with pytest.raises(ValueError, match="shape"):
        ec.aligned_derivatives(np.zeros(3), np.eye(3)[1:], [0, 1])
