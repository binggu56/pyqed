"""EC regression checks. LiH uses the existing tiny PyQED CASCI test system."""
from dataclasses import replace

import numpy as np
import pytest

from pyqed.qchem import CASCI, EC, Molecule


def solve(z):
    mol = Molecule(atom=[("Li", (0, 0, 0)), ("H", (0, 0, z))],
                   unit="bohr", basis="sto-3g").build(eri="s8")
    mf = mol.RHF().run(tol=1e-10, conv_tol_grad=1e-8)
    assert mf.converged
    return CASCI(mf, 2, 2, multiplicity=1).run(nstates=3, method="csf")


@pytest.fixture(scope="module")
def pair():
    return solve(3.), solve(3.15)


@pytest.mark.parametrize("representation", ["csf", "mps", "uncached"])
def test_ec_transition_dipole(pair, representation):
    from pyqed.qchem.dmrg import QCDMRG

    left, right = pair
    if representation == "csf":
        ec = EC(left.mol).fit(pair, states=range(3))
    else:
        dmrg = QCDMRG(left.mf, 2, 2, D=8)
        ec = EC(dmrg, cache_tdm=representation == "mps").fit([left.mol], states=range(3))
    point = ec.point((right.mf, right.mo_coeff))
    mu = ec.transition_dipole(point, 1)
    reference = right.transition_dipole(1, 0)
    assert np.linalg.norm(reference) > 1e-5
    np.testing.assert_allclose(abs(mu), abs(reference), atol=1e-8)
    selected = ec.overlap_frame(point, (1, 0))
    np.testing.assert_allclose(ec.transition_dipole(selected, 0, 1), mu, atol=1e-10)
    rotated = replace(point, coefficients=point.coefficients * np.array([1j, -1., 1.]))
    np.testing.assert_allclose(ec.transition_dipole(rotated, 1), -1j * mu, atol=1e-10)
    with pytest.raises(ValueError, match="distinct"):
        ec.transition_dipole(point, 0, 0)


def test_normal_modes_hessian_and_grid(pair, monkeypatch):
    from pyqed.dvr import DVR
    from pyqed.ldr import CGLDR, LDR, NormalModes
    from pyqed.qchem.hf.hessian import RHFHessian
    from pyqed.units import amu_to_au

    hess = RHFHessian(pair[0].mf)
    modes = np.zeros((2, 2, 3))
    modes[0, 1, 0] = modes[1, 1, 2] = 1.
    monkeypatch.setattr(hess, "harmonic_analysis", lambda: dict(
        freq_au=[.003, .005], modes=modes))
    coord = NormalModes.from_hessian(hess, targets=(.005, .003), target_unit="au",
                                     labels=("10a", "6a"))
    grid = coord.dvr([(-2, 2)]*2, (3, 3))
    assert grid.coord is coord
    assert grid.names == ("10a", "6a")
    np.testing.assert_allclose(grid.mass, [1/.005, 1/.003])
    xyz = hess.coords + modes[0] / np.sqrt(.003 * amu_to_au)
    np.testing.assert_allclose(coord({"6a": 1.}), xyz)
    ec = EC(hess.mol).fit([pair[0]])
    solver = LDR(ec, grid=grid, states=(0, 1))
    np.testing.assert_allclose(solver.coord.cartesian([0., 1.]), xyz)
    subset = DVR.from_axes(grid.axes[1:], names=("6a",), coord=coord)
    np.testing.assert_allclose(LDR(ec, grid=subset, states=(0, 1)).coord.cartesian([1.]), xyz)
    with pytest.raises(ValueError, match="already carries"):
        LDR(ec, grid=grid, coord=coord, states=(0, 1))
    with pytest.raises(ValueError, match="unique"):
        NormalModes(hess.mol, coord.frequencies, modes, labels=("x", "x"))
    with pytest.raises(ValueError, match="Unknown normal mode"):
        coord({"bad": 1.})
    with pytest.raises(ValueError, match="supplies both"):
        CGLDR(grid, reaction_coords=(0,), expansion_modes=modes[:1])


def test_normal_modes_ec_frozen_dynamics(pair, tmp_path):
    from pyqed.ldr import CGLDR, NormalModes

    mol = pair[0].mol
    ec = EC(mol).fit([pair[0]])
    modes = np.zeros((2, 2, 3))
    modes[0, 1, 0] = .04
    modes[1, 1, 2] = .08
    coord = NormalModes(mol, (.004, .006), modes, labels=("x", "R"))
    grid = coord.dvr([(-2, 2)]*2, (3, 3))
    options = dict(reaction_coords=(1,), state_ids=(0, 1), solver=ec, bond_dim=8,
                   anharmonic=True, electronic_cache=tmp_path / "modes.npz")
    dyn = CGLDR(grid, **options)
    assert dyn.coord is coord
    assert dyn.basis == "frozen" and dyn.sampled_names == ("R",)
    np.testing.assert_array_equal(dyn.expansion_modes, modes[:1])
    psi = dyn.initial_state(state=1)
    assert dyn.H_matrices is None
    dyn.run(psi, time_step=.001, integrator="split", steps=3, output_every=2, save_data=False)
    data = dyn.electronic_data
    assert data.metadata["harmonic_frequencies"] == {"R": .006, "x": .004}
    assert data.metadata["derivative_source"] == "analytic_ec_response"
    field = data.separable_hamiltonian.evaluate()
    expected = ec.point(coord([1., -1.])).energies[:2]
    np.testing.assert_allclose(np.linalg.eigvalsh(field[0, 2]), expected, atol=1e-10)
    np.testing.assert_allclose(dyn.sample_times(), [0., .002, .003])
    np.testing.assert_allclose(dyn.states[-1].norm(), 1., atol=1e-10)
    CGLDR(grid, **options).prepare_electronic_data()
    modes[1] *= -1
    changed = NormalModes(mol, coord.frequencies, modes, labels=coord.labels)
    with pytest.raises(ValueError, match="Cached normal modes"):
        CGLDR(changed.dvr(grid.domains, grid.npts), **options).prepare_electronic_data()


def test_full_spin_space_and_physical_overlap(pair):
    left, right = pair
    ec = EC(left.mol).fit([left])
    assert ec.rank == 3
    assert ec.tdm1.shape == (6, 2, 2)
    assert ec.tdm2.shape == (6, 2, 2, 2, 2)
    a, b = ec.point(left), ec.point((right.mf, right.mo_coeff))
    for p, mc in ((a, left), (b, right)):
        np.testing.assert_allclose(p.energies, mc.e_tot, atol=1e-10, rtol=0)
        np.testing.assert_allclose(ec.overlap(p, p), np.eye(3), atol=1e-11)
        np.testing.assert_allclose(ec.residual(mc), 0, atol=1e-10)
    actual = ec.overlap(a, b)
    np.testing.assert_allclose(abs(actual), abs(left.overlap(right)), atol=1e-10)
    assert np.linalg.norm(actual - a.coefficients.T @ b.coefficients) > 1.e-4
    np.testing.assert_allclose(ec.overlap(b, a), actual.conj().T, atol=1e-11)
    # Two active electrons make the second-order expansion exact, including the core.
    np.testing.assert_allclose(ec.overlap(a, b, method="second_order"), actual, atol=1e-11)
    np.testing.assert_allclose(ec.point(left.mol.atom_coords()).energies, left.e_tot,
                               atol=1e-9, rtol=0)


def test_truncated_action_add_and_reload(pair, tmp_path):
    left, right = pair
    ec = EC(left.mol).fit([{"frame": left.frame()}], states=[0, 1])
    assert ec.rank == 2
    old = ec.point(left)
    np.testing.assert_allclose(old.energies, left.e_tot[:2], atol=1e-10, rtol=0)
    assert max(ec.residual(right)) > 1e-5
    assert np.all(ec.point(right).energies >= right.e_tot[:2]-1e-11)
    ec.add(right.frame(), states=[0])
    assert ec.rank == 3
    with pytest.raises(ValueError, match="earlier fit"):
        ec.overlap(old, old)
    ec.save(tmp_path / "model.pkl")
    restored = EC.load(tmp_path / "model.pkl")
    assert restored.state_indices == (0, 1)
    np.testing.assert_allclose(restored.hamiltonian(right), ec.hamiltonian(right))
    np.testing.assert_allclose(restored.point(right).energies, right.e_tot, atol=1e-11)
    with pytest.raises(ValueError, match="root"):
        restored.add(left, states=[8])
    assert restored.rank == 3


@pytest.mark.parametrize("sign", [-1., 1.])
def test_rotation_invariance_and_duplicate_snapshots(pair, sign):
    left, _ = pair
    mo = left.mo_coeff.copy()
    mo[:, 1:3] = mo[:, 1:3] @ np.array([[.8, .6], [-.6*sign, .8*sign]])
    rotated = CASCI(left.mf, 2, 2, multiplicity=1).run(
        nstates=2, method="csf", mo_coeff=mo)
    ec = EC(left.mol).fit([left, rotated], states=[0])
    assert ec.rank == 1
    np.testing.assert_allclose(ec.point(rotated).energies, left.e_tot[:1], atol=1e-10)
    np.testing.assert_allclose(abs(ec.metric), 1., atol=1e-10)
    with pytest.raises(TypeError, match="spin-adapted"):
        ec.fit([replace(left.frame(), csf_paths=None)])
    with pytest.raises(ValueError, match="empty"):
        ec.fit([])


def test_configured_method():
    m = solve(3.)
    ec = EC(m).fit([m.mol.atom_coords()], states=[0, 1])
    assert ec.method is m and ec.mol is m.mol
    with pytest.raises(TypeError, match="driver once"):
        EC(m, method=m)
    np.testing.assert_allclose(ec.point(m.mol).energies, m.e_tot[:2], atol=1e-9, rtol=0)


class Matrices:
    # Opaque training records. No full-space training vectors are provided to EC.
    def metric(self, labels):
        return np.array([[1, 1j, 0], [-1j, 1, 0], [0, 0, 1]])[np.ix_(labels, labels)]

    def hamiltonian(self, labels, q):
        return np.array([[q, 1j*q, 1j], [-1j*q, q, 1], [-1j, 1, -q]])[np.ix_(labels, labels)]

    def overlap(self, labels, left, right):
        return self.metric(labels)*np.cos(left-right)

    def hamiltonian_squared(self, labels, q):
        return (1+q*q)*self.metric(labels)


def test_gram_only_complex():
    ec = EC(None, Matrices()).fit([0, 1])
    assert ec.rank == 1
    np.testing.assert_allclose(ec.residual(.3), 1.)
    ec.add(2)
    assert ec.rank == 2
    np.testing.assert_allclose(ec.basis.conj().T @ ec.metric @ ec.basis, np.eye(2), atol=1e-13)
    p = ec.point(.4)
    q = ec.point(.6)
    np.testing.assert_allclose(p.energies, np.array([-1, 1])*np.hypot(1., .4))
    a, b = (ec.point(x, diagonalize=False) for x in (.4, .6))
    s = np.cos(.2)*np.eye(2)
    np.testing.assert_allclose(ec.overlap(a, b), s, atol=1e-13)
    np.testing.assert_allclose(ec.overlap(p, b), p.coefficients.conj().T @ s, atol=1e-13)
    np.testing.assert_allclose(ec.overlap(a, q), s @ q.coefficients, atol=1e-13)
    assert ec.link_method == "exact"
    np.testing.assert_allclose(ec.link(p, q), ec.overlap(q, p).conj().T)
    np.testing.assert_allclose(ec.residual(.4), 0., atol=5e-8)


def test_no_assumed_identity_links():
    method = Matrices()
    method.overlap = None
    ec = EC(None, method)
    with pytest.raises(RuntimeError, match="fit"):
        ec.point(0.)
    ec.fit([0, 2])
    with pytest.raises(NotImplementedError):
        ec.overlap(ec.point(0.), ec.point(1.))
    method.fixed_basis = True
    a, b = (ec.point(x, diagonalize=False) for x in (0., 1.))
    np.testing.assert_allclose(ec.overlap(a, b), np.eye(2))
    method.metric = lambda samples: np.diag([1., -1.])
    with pytest.raises(ValueError, match="positive semidefinite"):
        ec.fit([0, 2])


def test_reduced_mps_training(pair, tmp_path):
    from pyqed.qchem.dmrg import QCDMRG
    left, right = pair
    dmrg = QCDMRG(left.mf, ncas=2, nelecas=2, D=8, verbose=0)
    dmrg.run(symmetry="su2", nsweeps=6, nstates=2)
    ec = EC(left.mol).fit([dmrg], states=[0, 1])
    ref = EC(left.mol).fit([left], states=[0, 1])
    assert ec.rank == 2
    a, b = ec.point(left), ec.point(right)
    assert ec.link_method == "second_order"
    np.testing.assert_allclose(ec.link(a, b), ec.overlap(a, b))
    np.testing.assert_allclose(a.energies, left.e_tot[:2], atol=1e-9, rtol=0)
    np.testing.assert_allclose(b.energies, ref.point(right).energies, atol=1e-9, rtol=0)
    np.testing.assert_allclose(abs(ec.overlap(a, b)), abs(ref.overlap(ref.point(left), ref.point(right))),
                               atol=1e-9, rtol=0)
    ec.add(dmrg, states=[0])
    assert ec.rank == 2
    ec.save(tmp_path / "dmrg.pkl")
    restored = EC.load(tmp_path / "dmrg.pkl")
    np.testing.assert_allclose(restored.point(right).energies, b.energies, atol=1e-9, rtol=0)


def test_direct_subspace_without_diagonalization(pair):
    left, right = pair
    ec = EC(left.mol).fit(pair, states=[0, 1])
    a, b = [ec.point(mc, diagonalize=False) for mc in pair]
    assert a.energies is None
    np.testing.assert_allclose(a.hamiltonian, ec.hamiltonian(left))
    p, q = ec.point(left), ec.point(right)
    for method in ("exact", "second_order"):
        s = ec.overlap(a, b, method=method)
        np.testing.assert_allclose(ec.overlap(p, q, method=method),
                                   p.coefficients.conj().T @ s @ q.coefficients, atol=1e-12)


@pytest.mark.parametrize("nstates", [1, 2])
@pytest.mark.parametrize("align", ["lowdin", "physical"])
def test_mps_displaced_training_and_spin_sector(pair, nstates, align):
    from pyqed import num_workers
    from pyqed.qchem.dmrg import QCDMRG
    if nstates == 2:
        # Separate the bond lengths to resolve the third Gram direction.
        pair = pair[0], solve(4.5)
    drivers = []
    for mc in pair:
        dmrg = QCDMRG(mc.mf, ncas=2, nelecas=2, D=8, verbose=0)
        dmrg.run(symmetry="su2", nsweeps=6, nstates=nstates,
                 weights=np.ones(nstates)/nstates, n_threads=num_workers())
        drivers.append(dmrg)
    left, right = pair
    ec = EC(left.mol, align=align).fit(drivers)
    ref = EC(left.mol, align=align).fit(pair, states=range(nstates))
    assert ec.rank == ref.rank == min(2*nstates, 3)
    # Gram whitening reports the null directions too, unlike the thin CSF SVD.
    np.testing.assert_allclose(ec.singular_values[:ec.rank], ref.singular_values[:ref.rank], atol=1e-9)
    for mc in pair:
        np.testing.assert_allclose(ec.point(mc).energies, ref.point(mc).energies, atol=1e-9, rtol=0)
    np.testing.assert_allclose(abs(ec.overlap(ec.point(left), ec.point(right))),
                               abs(ref.overlap(ref.point(left), ref.point(right))), atol=1e-9, rtol=0)


def test_physical_alignment(pair):
    left, right = pair
    assert EC(left.mol).align == "lowdin"
    with pytest.raises(ValueError, match="align"):
        EC(left.mol, align="unknown")
    ec = EC(left.mol, align="physical").fit([left], states=[0])
    ec.add(right, states=[0])
    p = ec.point(right)
    a = slice(right.ncore, right.ncore + right.ncas)
    from pyqed.qchem.basis import cross_overlap
    s = cross_overlap(right.mol, left.mol)
    cross = p.mo_coeff[:, a].T @ s @ left.mo_coeff[:, a]
    np.testing.assert_allclose(cross, cross.T, atol=1e-12)
    assert np.linalg.eigvalsh(cross).min() > 0
    lowdin = EC(left.mol).fit([left]).point(right)
    assert np.linalg.norm(lowdin.mo_coeff[:, a] - p.mo_coeff[:, a]) > 1e-5
    np.testing.assert_allclose(p.energies[0], right.e_tot[0], atol=1e-10, rtol=0)


def test_cgldr_driver_first(pair, tmp_path):
    from pyqed.ldr import CGLDR, NormalModes
    from pyqed.qchem.dmrg import QCDMRG

    dmrg = QCDMRG(pair[0].mf, 2, 2, D=8)
    samples = [mc.mol for mc in pair]
    modes = np.zeros((2, 2, 3))
    modes[0, 1, 0], modes[1, 1, 2] = .04, .08
    chart = NormalModes(samples[0], (.004, .006), modes, labels=("x", "R"))
    grid = chart.dvr([(-2, 2)] * 2, (3, 3))
    options = dict(grid=grid, reaction_coords=("R",), center=(.2,))
    ec = EC(dmrg).fit(samples, states=(1, 0))
    cache = tmp_path / "mps.npz"
    dyn = CGLDR(ec, **options, electronic_cache=cache).build()
    with pytest.raises(ValueError, match="state selection"):
        CGLDR(ec, **options, states=(0, 1), electronic_cache=cache).build()
    assert dyn.electronic is ec and dyn.ec_info is None
    assert dyn.state_ids == (1, 0)
    assert dyn.electronic_data.metadata["derivative_source"] == "analytic_ec_response"
    assert dyn.electronic_data.metadata["link_method"] == "exact"
    for i, r in enumerate(dyn.x[0]):
        point = ec.point(chart([.2, r]))
        np.testing.assert_allclose(dyn.mps_frames[i].energies, point.energies[[1, 0]])
    np.testing.assert_allclose(dyn.electronic_data.overlaps[0, :, 1, :],
                               dyn.mps_frames[0].overlap(dyn.mps_frames[1]))
    fixed = CGLDR(dmrg, **options, ec=True, states=(1, 0), training=iter(samples)).build()
    assert fixed.ec_info["n_training"] == 2
    np.testing.assert_allclose(fixed.electronic_data.energies, dyn.electronic_data.energies)
    auto = CGLDR(dmrg, **options, ec=True, states=(0,)).build()
    assert auto.ec_info["max_residual"] <= auto.ec_tol
    assert auto.mps_frames.shape == (3,)
    fitted = auto.electronic
    assert auto.build().electronic is fitted
    assert CGLDR(ec, **options, states=(0,)).state_ids == (0,)
    with pytest.raises(ValueError, match="training requires"):
        CGLDR(ec, **options, training=samples)
    with pytest.raises(ValueError, match="states"):
        CGLDR(dmrg, **options, ec=True)


def test_cgldr_sampling(pair):
    pytest.importorskip("torch")
    from pyqed.dvr import DVR
    from pyqed.ldr import CGLDR, ElectronicPartition
    ec = EC(pair[0].mol).fit(pair, states=[0, 1])
    grid = DVR(domains=((2.9, 3.3),), npts=(3,), mass=1., names=("R",))
    def geometry(coords):
        return np.array([[0., 0., 0.], [0., 0., coords["R"]]])
    solver = CGLDR(grid, ElectronicPartition(sampled=("R",)), state_ids=(1, 0),
                   solver=ec, to_geometry=geometry, reactive_kinetic="direct",
                   site_layout="separate")
    solver.prepare_electronic_data()
    points = [ec.point(geometry({"R":x})) for x in solver.x[0]]
    data = solver.electronic_data
    np.testing.assert_allclose(data.energies, [p.energies[[1, 0]] for p in points])
    expected = ec.overlap(points[0], points[1])[np.ix_([1, 0], [1, 0])]
    np.testing.assert_allclose(data.overlaps[0, :, 1, :], expected, atol=1e-10)


def _record_methods(ec, monkeypatch):
    calls = []
    original = ec._cas.overlap

    def record(left, right, method):
        calls.append(method)
        return original(left, right, method)

    monkeypatch.setattr(ec._cas, "overlap", record)
    return calls


@pytest.mark.parametrize("representation", ["csf", "mps"])
def test_ec_overlap_frames(pair, representation):
    from pyqed.qchem.dmrg import QCDMRG

    if representation == "mps":
        driver = QCDMRG(pair[0].mf, 2, 2, D=8)
        ec = EC(driver).fit([mc.mol for mc in pair], states=(1, 0))
    else:
        ec = EC(pair[0].mol).fit(pair, states=(1, 0))
    a, b = (ec.point(mc.mol) for mc in pair)
    left = ec.overlap_frame(a)
    right = ec.overlap_frame(b, (0,))
    exact = ec.overlap(a, b)[[1, 0], :1]
    approx = ec.overlap(a, b, method="second_order")[[1, 0], :1]
    np.testing.assert_allclose(ec.overlap(left, right), exact, atol=1e-10)
    np.testing.assert_allclose(ec.overlap(b, left)[:1], exact.conj().T, atol=1e-10)
    np.testing.assert_allclose(ec.overlap(left, right, method="second_order"), approx, atol=1e-10)
    np.testing.assert_allclose(ec.overlap(left, right, method="link"),
                               exact if ec.is_mps else approx, atol=1e-10)
    with pytest.raises(ValueError, match="earlier fit"):
        ec.overlap(left, replace(right, model_id="stale"))


def test_ec_shared_mps_roots(pair, tmp_path, monkeypatch):
    from pyqed.mps.nonabelian import overlap as reduced
    from pyqed.mps.nonabelian.spatial_symmetry import sum_reduced_mps
    from pyqed.qchem.dmrg import QCDMRG
    from pyqed.qchem.mcscf.casci import _active_link

    ec = EC(QCDMRG(pair[0].mf, 2, 2, D=8)).fit([mc.mol for mc in pair], states=(0, 1, 2))
    a, b = [ec.point(mc.mol) for mc in pair]
    a = replace(a, coefficients=a.coefficients * np.array([1j, -1, 1]))
    left = ec.overlap_frame(a, (2, 0))
    right = ec.overlap_frame(b, (1, 2, 0))
    assert left.batch.tensors[0] is right.batch.tensors[0]
    assert left.batch.tensors[-1] is not right.batch.tensors[-1]

    def separate(frame):
        return [sum_reduced_mps(ec._cas.snapshots, column)
                for column in (ec.basis @ frame.coefficients).T]

    core, active = _active_link(left, right)
    bras, kets = separate(left), separate(right)
    expected = core * np.array([[bra.overlap(ket, s=active, tol=None) for ket in kets]
                                for bra in bras])
    calls = []
    transform = reduced.transform_orbitals

    def count(state, *args, **kwargs):
        calls.append(len(state.root_ids))
        return transform(state, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(reduced, "transform_orbitals", count)
        np.testing.assert_allclose(ec.link(left, right), expected, atol=1.e-11)
    assert calls == [2, 3]
    assert "states" not in vars(left)
    for actual, reference in zip(left.states, bras):
        np.testing.assert_allclose(actual.overlap(reference), 1., atol=1.e-11)
    ec.save(tmp_path / "fit.pkl")
    restored = EC.load(tmp_path / "fit.pkl")
    assert "root_basis" not in vars(restored._cas)
    np.testing.assert_allclose(restored.mps(a, (2, 0)).overlap(right), expected, atol=1.e-11)


def test_link_defaults_and_overrides(pair, monkeypatch):
    ec = EC(pair[0].mol).fit(pair, states=[0, 1])
    calls = _record_methods(ec, monkeypatch)
    a, b = (ec.point(mc, diagonalize=False) for mc in pair)
    ec.link(a, b)
    ec.link(a, b, method="exact")
    ec.overlap(a, b)
    ec.overlap(a, b, method="second_order")
    assert calls == ["second_order", "exact", "exact", "second_order"]
    with pytest.raises(ValueError, match="transition densities"):
        EC(None, Matrices(), link_method="second_order").fit([0, 2])


@pytest.mark.parametrize("method", ["auto", "exact"])
@pytest.mark.parametrize("representation", ["csf", "mps"])
def test_ldr_tracks_exactly_and_selects_overlap_by_representation(pair, method, representation, monkeypatch):
    from pyqed.dvr import DVR
    from pyqed.ldr import Coord, LDR

    if representation == "mps":
        from pyqed.qchem.dmrg import QCDMRG
        driver = QCDMRG(pair[0].mf, 2, 2, D=8)
        ec = EC(pair[0].mol, method=driver, link_method=method).fit([pair[0].mol], states=[0, 1])
    else:
        ec = EC(pair[0].mol, link_method=method).fit(pair, states=[0, 1])
    calls = _record_methods(ec, monkeypatch)
    grid = DVR(domains=((2.9, 3.3),), npts=(3,), mass=1.)
    coord = Coord(bounds=((2.9, 3.3),), to_cartesian=lambda q: [[0., 0., 0.], [0., 0., q[0]]])
    solver = LDR(ec, grid=grid, coord=coord, states=(0, 1))
    solver.build(n_workers=1)
    expected = "second_order" if method == "auto" else "exact"
    if representation == "mps":
        assert calls == ["exact"] * 3
        for (_, (i,)), link in solver.links.items():
            np.testing.assert_allclose(link, solver.mps_frames[i].overlap(solver.mps_frames[i+1]))
    else:
        assert solver.mps_frames is None
        assert calls == ["exact"] * 3 + [expected] * 2
    assert len(solver.links) == 2


def test_ldr_full_and_none_keep_exact_tracking(pair, monkeypatch):
    from pyqed.dvr import DVR
    from pyqed.ldr import Coord, LDR

    ec = EC(pair[0].mol).fit(pair, states=[0, 1])
    calls = _record_methods(ec, monkeypatch)
    grid = DVR(domains=((2.9, 3.3),), npts=(3,), mass=1.)
    coord = Coord(bounds=((2.9, 3.3),), to_cartesian=lambda q: [[0., 0., 0.], [0., 0., q[0]]])
    solver = LDR(ec, grid=grid, coord=coord, states=(1,), overlap_mode="full")
    solver.build(n_workers=1)
    assert calls == ["exact"] * 6  # three assignments and three distinct pairs
    assert solver.links is None
    assert solver.overlaps.shape == (3, 1, 3, 1)
    i, j = solver.root_indices[[0, 2], 0]
    expected = ec.overlap(solver.frames[0], solver.frames[2])[i, j]
    np.testing.assert_allclose(solver.overlaps[0, 0, 2, 0], expected)
    np.testing.assert_allclose(solver.overlaps[2, 0, 0, 0], expected.conjugate())

    calls.clear()
    solver.overlap_mode = "none"
    solver.build(n_workers=1)
    assert calls == ["exact"] * 3
    assert solver.links is None and solver.overlaps is None
    solver.build_links()
    assert calls[-2:] == ["second_order"] * 2


def test_cgldr_uses_only_grid_neighbors(pair, monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from pyqed.dvr import DVR
    from pyqed.ldr import CGLDR, ElectronicPartition

    ec = EC(pair[0].mol).fit(pair, states=[0, 1])
    calls = _record_methods(ec, monkeypatch)
    grid = DVR(domains=((2.9, 3.3), (-.1, .1)), npts=(3, 3), mass=1., names=("R", "x"))

    def geometry(coords):
        return np.array([[0., 0., 0.], [coords["x"], 0., coords["R"]]])

    def prepare(kinetic, driver=ec):
        return CGLDR(grid, ElectronicPartition(sampled=("R", "x")), state_ids=(0, 1),
                     solver=driver, to_geometry=geometry, reactive_kinetic=kinetic,
                     site_layout="composite", electronic_cache=tmp_path / "grid.npz")

    solver = prepare("prefix-fft")
    solver.prepare_electronic_data()
    nodes = np.array(list(np.ndindex(3, 3)))
    expected = ["second_order" if abs(a-b).sum() == 1 else "exact"
                for i, a in enumerate(nodes) for b in nodes[i+1:]]
    assert calls == expected
    prepare("prefix-fft", None).prepare_electronic_data()
    for driver in (ec, None):
        with pytest.raises(ValueError, match="link method"):
            prepare("direct", driver).prepare_electronic_data()
    calls.clear()
    prepare("direct").prepare_electronic_data(force=True)
    assert calls == ["exact"] * len(expected)
    prepare("direct", None).prepare_electronic_data()


def _bond_grid():
    from pyqed.dvr import DVR
    from pyqed.ldr import Coord

    coord = Coord(bounds=((2.7, 3.3),),
                  to_cartesian=lambda q: [[0., 0., 0.], [0., 0., q[0]]])
    return DVR(coord.bounds, (5,), mass=1., coord=coord)


def test_ldr_auto_ec_five_states(pair, monkeypatch):
    from pyqed.ldr import LDR

    grid = _bond_grid()
    mc = CASCI(pair[0].mf, 3, 2, multiplicity=1)
    solves = []
    run = CASCI.run

    def counted(self, *args, **kwargs):
        solves.append((kwargs["method"], kwargs["nstates"]))
        return run(self, *args, **kwargs)

    monkeypatch.setattr(CASCI, "run", counted)
    dyn = LDR(mc, grid=grid, states=range(5), ec=True)
    assert not solves
    assert dyn.build() is dyn
    assert solves == [("csf", 5)] * 2
    assert dyn.ec_info["n_training"] == 2
    assert len(dyn.ec_info["training_indices"]) == 1
    assert dyn.ec_info["max_residual"] <= dyn.ec_tol
    assert dyn.electronic.rank == 6
    assert dyn.raw_energies.shape == (5, 5)
    assert len(dyn.links) == 4
    explicit = LDR(dyn.electronic, grid=grid, states=range(5)).build(nroots=5, n_workers=1)
    np.testing.assert_allclose(dyn.raw_energies, explicit.raw_energies, atol=1e-10)
    np.testing.assert_array_equal(dyn.root_indices, explicit.root_indices)
    for edge, value in dyn.links.items():
        assert value.shape == (5, 5)
        np.testing.assert_allclose(value, explicit.links[edge], atol=1e-10)
    dyn.build(n_workers=1)
    assert len(solves) == 2


def test_ldr_auto_ec_reuse_and_candidate_roots(pair):
    from pyqed.ldr import LDR

    grid = _bond_grid()
    dyn = LDR(pair[0], grid=grid, states=[1], ec=True, ec_tol=1., overlap_mode="none")
    with pytest.raises(ValueError, match="requested state"):
        dyn.scan(nroots=1)
    dyn.scan(n_workers=1)
    assert dyn.ec_info["reference_reused"]
    assert dyn.ec_info["n_training"] == 1
    assert dyn.electronic.rank == 2
    assert 0 < dyn.ec_info["max_residual"] < 1.
    assert set(dyn.ec_info["probe_residuals"]) == {(0,), (2,), (4,)}
    dyn.build(nroots=3, n_workers=1)
    assert dyn.electronic.rank == 3
    assert dyn.links is None
    assert dyn.raw_energies.shape == (5, 1)
    np.testing.assert_allclose(dyn.raw_energies[2, 0], pair[0].e_tot[1], atol=1e-9)


def test_ldr_auto_ec_reduced_probe_residuals(pair):
    from pyqed.dvr import DVR
    from pyqed.ldr import Coord, LDR

    coord = Coord(bounds=((2.7, 3.3), (-.2, .2)),
                  to_cartesian=lambda q: [[0., 0., 0.], [q[1], 0., q[0]]])
    grid = DVR(coord.bounds, (3, 3), mass=1., coord=coord)
    mc = CASCI(pair[0].mf, 4, 2, multiplicity=1)
    dyn = LDR(mc, grid=grid, states=[0], ec=True).scan(n_workers=1)
    info = dyn.ec_info
    assert not info["full_spin_space"]
    assert 1 < info["n_training"] < grid.size
    assert len(info["probe_residuals"]) == 7
    assert info["max_residual"] <= dyn.ec_tol
    for index, residual in info["probe_residuals"].items():
        xyz = coord([axis[i] for axis, i in zip(grid.x, index)])
        np.testing.assert_allclose(residual, dyn.electronic.residual(xyz)[0], atol=1e-10)


def test_ldr_auto_ec_validation(pair):
    from pyqed.ldr import LDR

    grid = _bond_grid()
    with pytest.raises(TypeError, match="CASCI"):
        LDR(grid, 2, ec=True)
    with pytest.raises(ValueError, match="multiplicity"):
        LDR(CASCI(pair[0].mf, 2, 2), grid=grid, states=[0], ec=True)
    with pytest.raises(ValueError, match="ec_tol"):
        LDR(pair[0], grid=grid, states=[0], ec=True, ec_tol=0.)


def test_parallel_ec_links_match_serial(pair):
    from pyqed.dvr import DVR
    from pyqed.ldr import Coord, LDR

    ec = EC(pair[0].mol).fit(pair, states=[0, 1])
    grid = DVR(domains=((2.9, 3.3),), npts=(3,), mass=1.)
    coord = Coord(bounds=((2.9, 3.3),), to_cartesian=lambda q: [[0., 0., 0.], [0., 0., q[0]]])
    serial = LDR(ec, grid=grid, coord=coord, states=(0, 1)).build(n_workers=1)
    parallel = LDR(ec, grid=grid, coord=coord, states=(0, 1)).build()
    np.testing.assert_allclose(parallel.energies, serial.energies, atol=1.e-10)
    for edge, value in serial.links.items():
        np.testing.assert_allclose(parallel.links[edge], value, atol=1.e-10)


@pytest.mark.parametrize("step, evaluations", [(None, 3), (.01, 5)])
def test_ec_cgldr_molecular_cut(pair, monkeypatch, step, evaluations):
    from pyqed.dvr import DVR
    from pyqed.ldr import CGLDR

    ec = EC(pair[0].mol).fit(pair, states=[0, 1])
    calls = _record_methods(ec, monkeypatch)
    grid = DVR(domains=((2.9, 3.3), (-.1, .1)), npts=(3, 3), mass=1., names=("R", "x"))
    modes = np.array([[[0., 0., 0.], [1., 0., 0.]]])
    dyn = CGLDR(grid, reaction_coords=("R",), state_ids=(0, 1), solver=ec,
                to_geometry=lambda q: [[0., 0., 0.], [0., 0., q["R"]]],
                site_layout="composite", reactive_kinetic="prefix-fft",
                expansion_modes=modes, alignment_step=step, anharmonic=("x",)).prepare_electronic_data()
    assert calls.count("second_order") == 2
    assert calls.count("exact") == 3*(evaluations - 1) + 1
    assert all(a["evaluations"] == evaluations for a in dyn.electronic_data.metadata["alignment"])
    field = dyn.electronic_data.separable_hamiltonian.evaluate()
    for i, r in enumerate(dyn.x[0]):
        for j, x in enumerate(dyn.x[1]):
            p = ec.point([[0., 0., 0.], [x, 0., r]])
            np.testing.assert_allclose(np.linalg.eigvalsh(field[i, j]), p.energies[:2], atol=1e-10)


@pytest.mark.parametrize("align", [True, False, "physical"])
def test_analytic_ec_external_response(pair, monkeypatch, align):
    from pyqed.ldr.overlap import _matrix_derivatives
    from pyqed.qchem.mcscf import csf

    mc = CASCI(pair[0].mf, 3, 2, multiplicity=1).run(nstates=4, method="csf")
    ec = EC(mc.mol, align=align).fit([mc])
    xyz = np.array([[0., 0., 0.], [.3, .1, 3.2]])
    modes = np.array([[[0., 0., 0.], [0., 0., 1.]], [[0., 0., 0.], [1., .4, 0.]]])
    ids = (1, 0)
    def forbidden(*args, **kwargs):
        pytest.fail("Analytic EC response entered a CI solve, rebuilt densities or sampled a displacement")
    with monkeypatch.context() as patch:
        patch.setattr(CASCI, "run", forbidden)
        patch.setattr(csf, "transition_rdms", forbidden)
        patch.setattr(ec, "aligned_hamiltonian", forbidden)
        point, f, g = ec.hamiltonian_derivatives(xyz, modes, ids)

    def matrix(delta):
        q = xyz + np.einsum("k,kij->ij", delta, modes)
        return ec.aligned_hamiltonian(point, q, ids)[0]

    _, ff, gg = _matrix_derivatives(matrix, 2, .002)
    np.testing.assert_allclose(f, ff, atol=2e-7, rtol=0)
    np.testing.assert_allclose(g, gg, atol=2e-7, rtol=0)
    assert abs(g[0, 1, 0, 1]) > 1e-4


def test_ec_cgldr_analytic_center_only(pair, tmp_path, monkeypatch):
    from pyqed.dvr import DVR
    from pyqed.ldr import CGLDR

    ec = EC(pair[0].mol).fit([pair[0]])
    grid = DVR(domains=((2.9, 3.3), (-.1, .1)), npts=(3, 3), mass=1., names=("R", "x"))
    options = dict(reaction_coords=("R",), state_ids=(0, 1, 2),
                   expansion_modes=[[[0., 0., 0.], [1., 0., 0.]]],
                   electronic_cache=tmp_path / "analytic.npz")
    evaluated = []
    rhf = ec._cas._rhf

    def count(geometry):
        evaluated.append(np.asarray(geometry)[1])
        return rhf(geometry)

    monkeypatch.setattr(ec._cas, "_rhf", count)
    dyn = CGLDR(grid, solver=ec, **options,
                to_geometry=lambda q: [[0., 0., 0.], [q["x"], 0., q["R"]]])
    data = dyn.prepare_electronic_data().electronic_data
    np.testing.assert_allclose(evaluated, np.column_stack((np.zeros((3, 2)), grid.x[0])))
    assert data.metadata["derivative_source"] == "analytic_ec_response"
    assert all(d["evaluations"] == 1 for d in data.metadata["alignment"])
    reread = CGLDR(grid, derivative_frame="aligned", **options).prepare_electronic_data()
    np.testing.assert_array_equal(reread.electronic_data.hamiltonian_hessians,
                                  data.hamiltonian_hessians)
    with pytest.raises(ValueError, match="settings"):
        CGLDR(grid, solver=ec, alignment_step=.01, **options).prepare_electronic_data()


def test_sao_against_full_spin_projection(pair):
    """Include the core in an independent full-space Hamiltonian action."""
    from pyqed import num_workers
    from pyqed.qchem._ec_sao import inverse_root, project_ri
    from pyqed.qchem.basis import mo_pair_factors
    from pyqed.qchem.mcscf.casci import CASCIFrame
    from pyqed.qchem.mcscf.csf import _FullSpinHamiltonian, _paths
    from pyqed.qchem.mcscf.csf_overlap import cas_overlap
    from pyqed.ldr.overlap import _matrix_derivatives

    def build(q):
        return Molecule(atom=[("Li", (0, 0, 0)), ("H", (0, 0, float(q[0])))],
                        unit="bohr", basis="sto-3g").build(
                            eri="ri", auxbasis="def2-universal-jkfit", options={"ri_cache": False})

    q = np.array([3.06])
    mol = build(q)
    ec = EC.from_sao(pair, build, step=.001)
    n = mol.nao
    paths = _paths(n, 4, 0)
    all_csf = CASCIFrame(None, None, tuple(np.eye(len(paths))), None, 0, n, paths, 1, (2, 2))
    vectors = np.column_stack([cas_overlap(all_csf, f, u, 1)
                               for f, u in zip(ec.method.frames, ec.method.labels)])
    x = inverse_root(mol.overlap)
    b = mo_pair_factors(mol.eri_factors, x)
    eri = np.einsum("Pij,Pkl->ijkl", b, b)
    op = _FullSpinHamiltonian(x.T @ mol.hcore @ x, eri, 4, 0, num_workers())
    exact = vectors.T @ (op.apply(vectors) + mol.energy_nuc()*vectors)
    np.testing.assert_allclose(ec.metric, vectors.T @ vectors, atol=1.e-12)
    np.testing.assert_allclose(ec.method.hamiltonian(None, q), exact, atol=2.e-11, rtol=0)
    factors = np.asarray(mol.eri_factors)
    rows, cols = np.tril_indices(n)
    for source in (factors, factors[:, rows, cols]):
        projected = project_ri(ec.method.pairs, mol.overlap, mol.hcore, source, mol.energy_nuc())
        np.testing.assert_allclose(projected, exact, atol=2.e-11, rtol=0)
    p, f, g = ec.hamiltonian_derivatives(q, np.eye(1), [0, 1])
    other = ec.point(q+.001)
    np.testing.assert_allclose(ec.overlap(p, other), ec.overlap(other, p).T, atol=1.e-9)
    np.testing.assert_allclose(ec.overlap(p, p), np.eye(ec.rank), atol=2.e-9)
    _, fd, gd = _matrix_derivatives(lambda t: ec.aligned_hamiltonian(p, q+t, [0, 1])[0], 1, .001)
    np.testing.assert_allclose(f, fd, atol=2.e-6)
    np.testing.assert_allclose(g, gd, atol=2.e-5)


@pytest.mark.parametrize("ncas,nelecas,spin", [(3, 2, 0), (4, 4, 0), (4, 4, 2)])
def test_mps_ritz_residuals(pair, ncas, nelecas, spin):
    from pyqed.qchem.dmrg import QCDMRG

    left, right = pair
    dmrg = QCDMRG(left.mf, ncas=ncas, nelecas=nelecas, spin=spin, D=16, tol=1.e-10)
    ec = EC(left.mol, method=dmrg).fit([left.mol], states=(0, 1))
    mc = CASCI(left.mf, ncas, nelecas, multiplicity=spin + 1)
    mc.direct_ci_residual_tol = 1.e-11
    mc.run(nstates=2, method="csf")
    ref = EC(left.mol).fit([mc])
    np.testing.assert_allclose(ec.residual(left.mol), 0., atol=1e-10)
    expected = ref.residual(right.mol)
    assert max(expected) > 1.e-5
    np.testing.assert_allclose(ec.residual(right.mol), expected, atol=1e-10)
    ec.add(right.mol, states=(0, 1))
    assert ec.rank > 2
    np.testing.assert_allclose(ec.residual(right.mol)[:2], 0., atol=1e-8)


def test_ldr_auto_dmrg_ec(pair, monkeypatch):
    from pyqed import num_workers
    from pyqed.ldr import LDR
    from pyqed.qchem.dmrg import QCDMRG

    grid = _bond_grid()
    dmrg = QCDMRG(pair[0].mf, ncas=2, nelecas=2, D=8)
    solves = []
    run = QCDMRG.run

    def counted(self, **kwargs):
        solves.append((kwargs["nstates"], kwargs["n_threads"], self.D))
        return run(self, **kwargs)

    monkeypatch.setattr(QCDMRG, "run", counted)
    dyn = LDR(dmrg, grid=grid, states=[1], ec=True).build()
    assert solves == [(2, num_workers(), 8)] * 2
    assert not dyn.ec_info["reference_reused"]
    assert dyn.ec_info["full_spin_space"]
    assert dyn.ec_info["n_training"] == 2
    assert dyn.electronic.rank == 3
    assert dyn.raw_energies.shape == (5, 1)
    np.testing.assert_allclose(dyn.raw_energies[2, 0], pair[0].e_tot[1], atol=1e-9)
    explicit = LDR(dyn.electronic, grid=grid, states=[1]).build(nroots=2, n_workers=1)
    np.testing.assert_allclose(dyn.raw_energies, explicit.raw_energies, atol=1e-10)
    for edge, value in dyn.links.items():
        np.testing.assert_allclose(value, explicit.links[edge], atol=1.e-10)
    dyn.build(n_workers=1)
    assert len(solves) == 2


def test_explicit_dmrg_ec_ldr(pair):
    from pyqed.ldr import LDR
    from pyqed.qchem.dmrg import QCDMRG

    dmrg = QCDMRG(pair[0].mf, 2, 2, D=8)
    dyn = LDR(dmrg, grid=_bond_grid(), states=(1, 0), ec=True).build(n_workers=1)
    ec = dyn.electronic
    for i, frame in enumerate(dyn.mps_frames):
        assert len(frame.states) == 2
        np.testing.assert_allclose(frame.energies, dyn.raw_energies[i])
        np.testing.assert_allclose(frame.overlap(frame), np.eye(2), atol=1e-10)
    for (_, (i,)), block in dyn.links.items():
        exact = ec.overlap(dyn.frames[i], dyn.frames[i+1])
        np.testing.assert_allclose(block, exact[np.ix_(*dyn.root_indices[i:i+2])], atol=1e-10)
    full = LDR(ec, grid=_bond_grid(), states=(1, 0), overlap_mode="full")
    full.build(nroots=2, n_workers=1)
    np.testing.assert_allclose(full.hamiltonian(), full.hamiltonian().conj().T, atol=1e-11)
    np.testing.assert_allclose(full.overlaps[0, :, -1, :],
                               ec.overlap(full.frames[0], full.frames[-1])[
                                   np.ix_(full.root_indices[0], full.root_indices[-1])], atol=1e-10)
    frame = ec.mps(ec.mol, states=(1, 0))
    np.testing.assert_allclose(frame.energies, ec.point(ec.mol).energies[[1, 0]])
    with pytest.raises(ValueError, match="diagonalized"):
        ec.mps(ec.point(ec.mol, diagonalize=False))
    with pytest.raises(ValueError, match="rank"):
        ec.mps(dyn.frames[0], [ec.rank])


def test_ldr_inherits_fit_selection(pair):
    from pyqed.ldr import LDR
    from pyqed.qchem.dmrg import QCDMRG

    mol = pair[0].mol
    dmrg = QCDMRG(pair[0].mf, 2, 2, D=8)
    ec = EC(dmrg).fit([mc.mol for mc in pair], states=(1, 0))
    assert ec.method is dmrg and ec.mol is dmrg.mol
    assert ec.rank == 3
    dyn = LDR(ec, grid=_bond_grid()).build(n_workers=1)
    assert dyn.state_indices == (1, 0)
    assert dyn.electronic is ec and dyn.ec_info is None
    for frame, energies in zip(dyn.mps_frames, dyn.raw_energies):
        np.testing.assert_allclose(frame.energies, energies, atol=1e-10)
    np.testing.assert_allclose(dyn.raw_energies[2], ec.mps(mol).energies, atol=1e-10)
    subset = LDR(ec, grid=_bond_grid(), states=(0,)).build(n_workers=1)
    np.testing.assert_allclose(subset.raw_energies[:, 0], dyn.raw_energies[:, 1])
    assert ec.state_indices == (1, 0)
    ec.fit([mol], states=(0, 1, 2))
    assert LDR(ec, grid=_bond_grid()).state_indices == (0, 1, 2)


def test_ldr_supplied_dmrg_training(pair, monkeypatch):
    from pyqed.ldr import LDR
    from pyqed.qchem.dmrg import QCDMRG

    dmrg = QCDMRG(pair[0].mf, 2, 2, D=8)
    geometries = [m.mol.atom_coords().copy() for m in pair]
    geometries[0][1, 2], geometries[1][1, 2] = 2.91, 3.08
    solved = []
    run = QCDMRG.run

    def record(driver, **kwargs):
        solved.append(driver.mol.atom_coords())
        return run(driver, **kwargs)

    monkeypatch.setattr(QCDMRG, "run", record)
    dyn = LDR(dmrg, grid=_bond_grid(), states=(0, 1), ec=True, training=iter(geometries))
    dyn.build()
    assert not dyn.ec_info["adaptive"] and dyn.ec_info["n_training"] == 2
    assert dyn.ec_info["max_residual"] is None
    assert len(dyn.mps_frames[0].states) == 2
    dyn.build(n_workers=1)
    np.testing.assert_allclose(solved, geometries)
    with pytest.raises(ValueError, match="training"):
        LDR(dmrg, grid=_bond_grid(), states=(0,), training=geometries)
    with pytest.raises(ValueError, match="training"):
        LDR(dmrg, grid=_bond_grid(), states=(0,), ec=True, training=[])


def test_ldr_dmrg_ec_reuse(pair):
    from pyqed import num_workers
    from pyqed.ldr import LDR
    from pyqed.qchem.dmrg import QCDMRG

    dmrg = QCDMRG(pair[0].mf, ncas=2, nelecas=2, D=8)
    dmrg.run(symmetry="su2", nstates=2, weights=[.6, .4], nsweeps=6,
             n_threads=num_workers())
    dyn = LDR(dmrg, grid=_bond_grid(), states=[0], ec=True, ec_tol=1.)
    dyn.scan(nroots=2, n_workers=1)
    assert dyn.ec_info["reference_reused"]
    assert not dyn.ec_info["full_spin_space"]
    assert 1. > dyn.ec_info["max_residual"] > 1.e-5
    with pytest.raises(ValueError, match="spin sector"):
        dyn.scan(nroots=4, n_workers=1)
    with pytest.raises(ValueError, match="positive D"):
        LDR(QCDMRG(pair[0].mf, 2, 2), grid=_bond_grid(), states=[0], ec=True)


def test_ldr_dmrg_excited_pair(pair):
    from pyqed.ldr import LDR
    from pyqed.qchem.dmrg import QCDMRG

    dmrg = QCDMRG(pair[0].mf, ncas=3, nelecas=2, D=16, spin=0)
    dyn = LDR(dmrg, grid=_bond_grid(), states=(1, 2), ec=True).build()
    assert dyn.ec_info["nroots"] == 3
    assert dyn.ec_info["max_residual"] <= dyn.ec_tol
    assert dyn.raw_energies.shape == (5, 2)
    assert all(link.shape == (2, 2) for link in dyn.links.values())


def _ritz_densities(ec, geom):
    c = ec.point(geom).coefficients
    for packed, reverse in [(ec.tdm1, (0, 2, 1)), (ec.tdm2, (0, 2, 1, 4, 3))]:
        full = np.empty((ec.rank, ec.rank, *packed.shape[1:]), dtype=packed.dtype)
        i, j = np.tril_indices(ec.rank)
        full[i, j] = packed
        full[j, i] = packed.conj().transpose(reverse)
        yield np.einsum('ia,ij...,jb->ab...', c.conj(), full, c)


@pytest.mark.parametrize("n,spin", [(4, 0), (5, 2)])
@pytest.mark.parametrize("complex_state", [False, True])
def test_split_generator_gram(n, spin, complex_state):
    from pyqed.mps.nonabelian import MPS, build_random_reduced_spatial_mps, spatial_target_sector
    from pyqed.qchem.dmrg.transition import generator_images

    target = spatial_target_sector(4, spin)
    states = [MPS.from_tensors(build_random_reduced_spatial_mps(
        n, target_sector=target, seed=seed, cap_multiplicity=True), target_sector=target)
        for seed in (7, 11)]
    if complex_state:
        for site in states[0].tensors:
            for key in site.data:
                site.data[key] = np.exp(0.2j*key[1].charge**2) * site.data[key]

    # A third root shares its left half with one state and its right half
    # with the other. Both maps must retain the original column ordering.
    shared = states[0].copy()
    shared.factors[n//2:] = states[1].factors[n//2:]
    states.append(shared)

    def gram(split):
        v, y = generator_images(states, split=split)
        xy = np.concatenate([v[:, :, None], y], axis=2)
        cols = xy.transpose(1, 0, 2).reshape(v.shape[1], -1)
        return cols.conj().T @ cols

    ref = gram(False)
    np.testing.assert_allclose(gram(True), ref, rtol=0, atol=1e-12*np.linalg.norm(ref))


@pytest.mark.parametrize("spin", [0, 2])
def test_mps_transition_densities(pair, spin):
    from pyqed import num_workers
    from pyqed.qchem.dmrg import QCDMRG

    left, _ = pair
    driver = QCDMRG(left.mf, 4, 4, D=16, spin=spin, tol=1e-10)
    driver.run(nstates=2, symmetry="su2", nsweeps=6, n_threads=num_workers(),
               local_solver_kwargs=dict(tol=1e-11, tol_residual=1e-11, itermax=100))
    ref = CASCI(left.mf, 4, 4, multiplicity=spin+1)
    ref.direct_ci_residual_tol = 1e-11
    ref.run(nstates=2, method="csf")
    ec, control = [EC(left.mol).fit([sample]) for sample in (driver, ref)]
    actual = list(_ritz_densities(ec, ref))
    expected = list(_ritz_densities(control, ref))
    # Match the arbitrary relative root phase only once for both ranks.
    sign = np.sign(np.vdot(expected[1][1, 0], actual[1][1, 0]).real)
    for a, b in zip(actual, expected):
        b[0, 1] *= sign
        b[1, 0] *= sign
        np.testing.assert_allclose(a, b, atol=2e-9, rtol=0)
    np.testing.assert_allclose(np.einsum('apqrr->apq', ec.tdm2), 3*ec.tdm1, atol=1e-12)
    a, b = (ec.point(x.mol) for x in pair)
    c, d = (control.point(x.mol) for x in pair)
    np.testing.assert_allclose(abs(ec.link(a, b)), abs(control.link(c, d)), atol=2e-9, rtol=0)
    np.testing.assert_allclose(ec.link(a, b, method="exact"), ec.overlap(a, b), atol=1e-11)


@pytest.mark.parametrize("spin", [0, 2])
@pytest.mark.parametrize("image_tol", [None, 1e-9])
def test_one_body_mps_ec(pair, spin, image_tol, monkeypatch, tmp_path):
    from pyqed.qchem.dmrg import QCDMRG, transition
    from pyqed.qchem.mcscf.casci import _second_order_overlap
    left, right = pair
    driver = QCDMRG(left.mf, 4, 4, D=16, spin=spin, tol=1e-10)
    driver.run(nstates=2, symmetry="su2", nsweeps=6)
    cached = EC(left.mol).fit([driver])
    with pytest.raises(ValueError, match="requires reduced"):
        EC(left.mol, cache_tdm=False).fit([left])

    def forbidden(*args, **kwargs):
        pytest.fail("One-body path attempted to build the TDM tables")

    monkeypatch.setattr(transition, "transition_rdms", forbidden)
    options = dict(cache_tdm=False) if image_tol is None else dict(image_tol=image_tol)
    direct = EC(left.mol, **options).fit([driver], states=[0])
    direct.add(driver, states=[1])
    direct.save(tmp_path / "one_body.pkl")
    direct = EC.load(tmp_path / "one_body.pkl")
    assert direct.tdm1 is direct.tdm2 is None
    assert (direct.image_rank is None) == (image_tol is None)
    if image_tol is not None:
        assert direct._cas.images.error <= image_tol
        monkeypatch.setattr(transition, "generator_images", forbidden)
    assert direct.link_method == "second_order"
    assert not direct.supports_hamiltonian_derivatives
    np.testing.assert_allclose(direct.metric, cached.metric, atol=1e-12)
    u = direct.basis.conj().T @ cached.metric @ cached.basis
    p, q = [direct.point(x.mol, diagonalize=False) for x in pair]
    a, b = [cached.point(x.mol, diagonalize=False) for x in pair]
    for source, target in [(p.hamiltonian, a.hamiltonian), (q.hamiltonian, b.hamiltonian),
                           (direct.link(p, q), cached.link(a, b)),
                           (direct.overlap(p, q), cached.overlap(a, b))]:
        np.testing.assert_allclose(u.conj().T @ source @ u, target, atol=1e-10, rtol=0)
    np.testing.assert_allclose(direct.link(q, p), direct.link(p, q).conj().T, atol=1e-12)
    ri = Molecule(atom=[("Li", (0, 0, 0)), ("H", (0, 0, 3.15))],
                  unit="bohr", basis="sto-3g").build(eri="ri", auxbasis="def2-universal-jkfit")
    mf = ri.RHF().run()
    target = (mf, mf.mo_coeff)
    h, factors, core, _ = direct._cas._integrals(target)
    assert factors.ndim == 3 and factors.shape[1:] == (4, 4)
    dense = np.einsum("Pij,Pkl->ijkl", factors, factors)
    expected = cached._cas._hamiltonian(h, dense, core)
    np.testing.assert_allclose(cached.hamiltonian(target), expected, atol=1e-10, rtol=0)
    with monkeypatch.context() as patch:
        patch.setattr("pyqed.qchem._ec_molecular.transform_active_space_spatial_integrals", forbidden)
        np.testing.assert_allclose(u.conj().T @ direct.hamiltonian(target) @ u,
                                   expected, atol=1e-10, rtol=0)
    # A general directed map distinguishes D@D from D†@D and tests both spinor routes.
    d = np.arange(16).reshape(4, 4)*.01 + .03j*np.eye(4)
    packed = cached.tdm1, cached.tdm2, cached._cas.triangle, cached.rank
    expected = _second_order_overlap(a.frame, b.frame, np.eye(4)+d, packed=packed)
    actual = (transition.one_body_link(direct._cas.snapshots, direct.basis, d)
              if image_tol is None else direct._cas.images.link(d))
    np.testing.assert_allclose(u.conj().T @ actual @ u, expected, atol=1e-11, rtol=0)


def test_compressed_mps_images(pair):
    from pyqed.qchem.dmrg import QCDMRG
    left, right = pair
    with pytest.raises(ValueError, match="image_tol"):
        EC(left.mol, image_tol=1.)
    with pytest.raises(ValueError, match="either"):
        EC(left.mol, cache_tdm=True, image_tol=.05)
    driver = QCDMRG(left.mf, 4, 4, D=16)
    driver.run(nstates=2, symmetry="su2", nsweeps=6)
    full = EC(left.mol).fit([driver])
    small = EC(left.mol, image_tol=.4).fit([driver])
    cache = small._cas.images
    assert 0 < cache.error <= .4 and cache.outside.dtype == np.float32
    assert np.linalg.norm(cache.correction) > 1e-8
    target = (driver.mf, driver.mo_coeff)
    np.testing.assert_allclose(small.hamiltonian(target), full.hamiltonian(target), atol=1e-10, rtol=0)
    a, b = (small.point(x.mol) for x in pair)
    np.testing.assert_allclose(small.link(a, a), np.eye(small.rank), atol=1e-10)
    np.testing.assert_allclose(small.link(a, b), small.link(b, a).conj().T, atol=1e-10)


def test_mps_density_reuse(pair, monkeypatch, tmp_path):
    from pyqed.qchem.dmrg import QCDMRG, transition
    from pyqed.qchem._ec_molecular import CSFModel, MPSModel
    from pyqed.qchem.mcscf import csf
    from pyqed.ldr.overlap import _matrix_derivatives

    left, right = pair
    driver = QCDMRG(left.mf, 3, 2, D=12)
    def no_expansion(*args, **kwargs):
        pytest.fail("MPS EC attempted a full CSF or determinant expansion")

    monkeypatch.setattr(CSFModel, "compress", no_expansion)
    monkeypatch.setattr(csf, "_paths", no_expansion)
    monkeypatch.setattr(csf, "_determinant_reference", no_expansion)
    ec = EC(left.mol, method=driver).fit([left.mol], states=(0, 1))
    assert ec.align == "lowdin" and isinstance(ec._cas, MPSModel)
    assert ec.tdm2.shape == (3, 3, 3, 3, 3)
    first = ec.tdm2
    ec.add(right.mol, states=(0, 1))
    assert ec.tdm2 is not first and ec.rank > 2
    assert len(ec.tdm2) == ec.rank*(ec.rank+1)//2
    ec.save(tmp_path/'cache.pkl')

    def forbidden(*args, **kwargs):
        pytest.fail("Cached EC evaluation rebuilt densities or contracted an MPO")

    monkeypatch.setattr(MPSModel, '_mpo', forbidden)
    monkeypatch.setattr(transition, 'generator_images', forbidden)
    restored = EC.load(tmp_path/'cache.pkl')
    assert restored.link_method == "second_order"
    np.testing.assert_array_equal(restored.tdm2, ec.tdm2)
    a, b = (restored.point(x.mol) for x in pair)
    # Two active electrons make the second-order overlap exact.
    np.testing.assert_allclose(restored.link(a, b), restored.overlap(a, b), atol=1e-8)
    np.testing.assert_allclose(restored.link(b, a), restored.link(a, b).T.conj(), atol=1e-10)
    assert restored.supports_hamiltonian_derivatives
    xyz = right.mol.atom_coords()
    modes = np.array([[[0., 0., 0.], [0., 0., 1.]]])
    point, f, g = restored.hamiltonian_derivatives(xyz, modes, [0, 1])
    def displaced(q):
        return restored.aligned_hamiltonian(point, xyz+q[0]*modes[0], [0, 1])[0]
    _, fd, gd = _matrix_derivatives(displaced, 1, .002)
    np.testing.assert_allclose(f, fd, atol=2.e-6, rtol=0)
    np.testing.assert_allclose(g, gd, atol=2.e-6, rtol=0)


def test_qc_dmrg_orbital_order_and_ec_projection(pair, monkeypatch):
    from pyqed.qchem.dmrg import QCDMRG, ordering

    left, right = pair
    original = left.mf.mo_coeff.copy()
    ref = QCDMRG(left.mf, 3, 2, D=16).build()
    ids = [2, 0, 1]  # Interleave the occupied orbital and the two virtuals.
    driver = QCDMRG(left.mf, 3, 2, D=16, ordering=ids, orbsym=(1, 2, 3))
    for _ in range(2):
        driver.build()
        assert driver.orbital_order == tuple(ids)
        assert driver.orbsym == (3, 1, 2)
        np.testing.assert_allclose(driver.mo_cas, ref.mo_cas[:, ids])
        np.testing.assert_allclose(driver.h1e[0], ref.h1e[0][np.ix_(ids,ids)])
        np.testing.assert_allclose(driver.h2e[0,0], ref.h2e[0,0][np.ix_(ids,ids,ids,ids)])
        np.testing.assert_array_equal(left.mf.mo_coeff, original)
    with pytest.raises(ValueError, match="permutation"):
        QCDMRG(left.mf, 3, 2, D=16, ordering=[0,1,1])

    calls = []
    def fixed_order(*args, **kwargs):
        calls.append(1)
        return np.array(ids)

    monkeypatch.setattr(ordering, "fiedler_order", fixed_order)
    models = []
    for method in ("input", "fiedler"):
        driver = QCDMRG(left.mf, 3, 2, D=16, ordering=method)
        ec = EC(left.mol, method=driver).fit([left.mol], states=(0,1))
        ec.add(right.mol, states=(0,1))
        a, b = [ec.point(mc.mol) for mc in pair]
        modes = np.zeros((1, 2, 3))
        modes[0, 1, 2] = 1.
        _, f, g = ec.hamiltonian_derivatives(left.mol, modes, [0, 1])
        models.append([a.energies, b.energies, abs(ec.link(a,b)), abs(f), abs(g)])
    assert len(calls) == 1
    for actual, expected in zip(*models):
        np.testing.assert_allclose(actual, expected, atol=2.e-7, rtol=1.e-6)


@pytest.mark.parametrize("irrep", [0, 1])
def test_spatial_generator_images(irrep):
    from dataclasses import replace
    from pyqed.mps.nonabelian import MPS, build_random_reduced_spatial_mps, spatial_target_sector
    from pyqed.qchem.dmrg.transition import generator_images

    target = replace(spatial_target_sector(5, 1), point_group=irrep)
    labels = np.array([0, 1, 0, 1, 0])
    states = [MPS.from_tensors(build_random_reduced_spatial_mps(
        5, target_sector=target, orbsym=labels, seed=seed, cap_multiplicity=True
    ), target_sector=target) for seed in (7, 11)]
    grams = []
    for split in (False, True):
        v, y = generator_images(states, split=split)
        cols = np.concatenate((v[:, :, None], y), axis=-1)
        cols = cols.transpose(1, 0, 2).reshape(len(v[0]), -1)
        grams.append(cols.conj().T @ cols)
        scale = np.linalg.norm(grams[0])
        density = (v.conj() @ y[0]).reshape(2, 5, 5)
        np.testing.assert_allclose(density[:, labels[:, None] != labels], 0, atol=scale*1e-12)
        np.testing.assert_allclose(density.trace(axis1=1, axis2=2), 5*(v.conj() @ v[0]), atol=scale*1e-12)
    np.testing.assert_allclose(*grams, atol=scale*1e-12, rtol=0)
