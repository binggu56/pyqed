"""Three-dimensional EC scans with explicit CSF references."""
import numpy as np
import pytest

from pyqed.dvr import SineDVR
from pyqed.namd import Triatom
from pyqed.qchem import CASCI, EC, Molecule


@pytest.mark.parametrize("options", [
    {}, {"body_frame": "bisector"}, {"coordinates": "qs-qa-theta"},
    {"coordinates": "jacobi", "jacobi_atoms": (1, (2, 0))},
])
def test_triatom_coordinate_chart(options):
    atoms = [("H", (.8, 1.2, .5)), ("O", (.1, -.1, .3)), ("F", (-1., .2, -.4))]
    mol = Triatom(atoms, unit="bohr", **options)
    q = mol.xyz_to_internal()
    xyz = mol.internal_to_xyz(*q)
    np.testing.assert_allclose(mol.xyz_to_internal(xyz), q, atol=1.e-13)
    ref = mol.atom_coords()
    np.testing.assert_allclose(np.linalg.norm(xyz[:, None] - xyz, axis=-1),
                               np.linalg.norm(ref[:, None] - ref, axis=-1), atol=1.e-13)
    np.testing.assert_allclose(xyz[:, 2], 0., atol=1.e-14)
    if mol.coordinates == "jacobi":
        np.testing.assert_allclose(mol.mass[[2, 0]] @ xyz[[2, 0]], 0., atol=1.e-11)
        assert xyz[2, 0] < 0 < xyz[0, 0] and xyz[1, 1] > 0
    elif mol.body_frame == "bisector":
        assert xyz[0, 1] < 0 < xyz[2, 1]
    else:
        assert xyz[0, 0] > 0 and xyz[0, 1] == 0 and xyz[2, 1] > 0


@pytest.mark.parametrize("options", [
    {}, {"body_frame": "bisector"}, {"coordinates": "qs-qa-theta"},
    {"coordinates": "jacobi", "jacobi_atoms": (1, (2, 0))},
])
def test_triatom_plot(options):
    pytest.importorskip("ultraplot")
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import findfont

    try:
        findfont("Arial", fallback_to_default=False)
    except ValueError:
        pytest.skip("Plot requires Arial")
    mol = Triatom([("O", (1., -1.7, 0.)), ("N", (0., 0., 0.)), ("O", (1., 1.7, 0.))],
                  spin=1, unit="bohr", **options)
    fig = mol.plot_coordinates()
    try:
        fig.canvas.draw()
        labels = {t.get_text(): t.get_position() for t in fig.axes[0].texts}
        assert {"A", "B", "C", "+x", "+y", "+z"} <= labels.keys()
        assert labels["+x"][0] > labels["+y"][0]
        assert labels["+y"][1] > labels["+x"][1]
        assert ("COM" in labels) == (mol.coordinates == "jacobi")
        xy = np.asarray([labels[key] for key in "ABC"])
        expected = mol.internal_to_xyz(*mol.xyz_to_internal())[:, :2]
        for positions in (xy, expected):
            positions -= positions.mean(axis=0)
            positions /= np.linalg.norm(positions)
        np.testing.assert_allclose(xy, expected, atol=1.e-12)
        values = [label for label in labels if label.endswith((" bohr", " rad"))]
        assert len(values) == 3
        for label, value in zip(values, mol.xyz_to_internal()):
            assert f"{value:.3f}" in label
        assert mol.dvrs is None
    finally:
        plt.close(fig)


def hydrogen(spin, **options):
    mol = Triatom([("H", (1.5, 0., 0.)), ("H", (0., 0., 0.)), ("H", (-.7, 1.4, 0.))],
                  basis="sto-3g", nstates=2, charge=1-spin, spin=spin, unit="bohr", **options)
    mol.build(eri="s8")
    mf = (mol.ROHF() if spin else mol.RHF()).run(tol=1.e-10)
    mc = mol.casci(3, 2+spin, mf=mf, multiplicity=1+spin, method="csf")
    axes = (SineDVR(1.49, 1.51, 2), SineDVR(1.55, 1.57, 2), SineDVR(2., 2.02, 2))
    return mol, mc, axes


@pytest.mark.parametrize("spin", [0, 1])
def test_triatom_ec_scan(spin, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mol, mc, axes = hydrogen(spin)
    mol.set_dvr(axes)
    dyn = mol.ldr(mc, ec=True)
    assert dyn.ec_info is None
    dyn.build(n_workers=1)
    assert dyn.ec_info["max_residual"] <= dyn.ec_tol
    assert dyn.electronic_data["ec_info"] == dyn.ec_info
    trained = dyn.electronic
    dyn.build(n_workers=1)
    assert dyn.electronic is trained
    assert dyn.ec_info["n_training"] < 8
    assert dyn.electronic.supports_hamiltonian_derivatives == (spin == 0)
    assert dyn.energies.shape == (2, 2, 2, 2)
    assert len(dyn.links) == 12
    assert mol.electronic_data["ncas"] == 3
    assert mol.electronic_data["nelecas"] == 2 + spin
    assert dyn.electronic.link_method == "second_order"
    frames = mol.grid_mc_objects
    for (axis, idx), block in dyn.links.items():
        other = list(idx)
        other[axis] += 1
        left, right = frames[idx], frames[tuple(other)]
        np.testing.assert_allclose(block, dyn.electronic.link(right, left)[:2, :2].T, atol=1e-10)
    h = dyn.hamiltonian()
    np.testing.assert_allclose(h, h.conj().T, atol=1e-11)
    # All orbitals are active, so the direct energies are independent of MO gauge.
    xyz = mol.cartesian_grid()[0, 0, 1]
    test = Molecule(atom=list(zip(mol.atom_symbols(), xyz.tolist())), spin=spin,
                    charge=mol.charge, basis=mol.basis, unit="bohr").build(eri="s8")
    mf = (test.ROHF() if spin else test.RHF()).run(tol=1.e-10)
    ref = CASCI(mf, 3, 2+spin, multiplicity=1+spin).run(nstates=2, method="csf")
    np.testing.assert_allclose(dyn.energies[0, 0, 1], ref.e_tot, atol=1e-7, rtol=0)
    dyn.electronic.save("ec.pkl")
    ec = EC.load("ec.pkl")
    e, full, data = mol.scan_pes(driver=ec, overlap_method="full", n_workers=1)
    np.testing.assert_allclose(e, dyn.energies, atol=1e-10)
    assert data["ec"] is ec
    assert mol.overlap_links is None
    np.testing.assert_allclose(full[0, 0, 0, :, 1, 0, 0, :],
                               ec.overlap(frames[0, 0, 0], frames[1, 0, 0])[:2, :2], atol=1e-10)


def test_triatom_vertical_preparation(tmp_path, monkeypatch):
    from pyqed import gwp

    monkeypatch.chdir(tmp_path)
    mol, mc, axes = hydrogen(0)
    mol.set_dvr(axes)
    dyn = mol.ldr(mc, ec=True).build(n_workers=1)
    chi = dyn.ground_state(state=0)
    kinetic = mol.buildK(sparse=False).reshape(dyn.ngrid, dyn.ngrid)
    reference = np.linalg.eigh(kinetic + np.diag(dyn.energies[..., 0].ravel()))[1][:, 0]
    np.testing.assert_allclose(abs(np.vdot(reference, chi)), 1., atol=1e-10)
    packet = dyn.vertical(state=1)
    np.testing.assert_allclose(abs(packet[..., 1]), abs(chi), atol=1e-12)
    np.testing.assert_allclose(packet[..., 0], 0.)
    values = np.array([gwp(q, x0=[1.5, 1.56, 2.01], a=np.eye(3), ndim=3)
                       for q in dyn.points]).reshape(dyn.shape)
    gaussian = dyn.wavepacket(mol.to_quadrature_normalized(values), state=1)
    np.testing.assert_allclose(np.linalg.norm(gaussian), 1.)
    np.testing.assert_allclose(dyn.gaussian([1.5, 1.56, 2.01], 1 / np.sqrt(2), state=1),
                               gaussian, atol=1.e-12)


def test_triatom_mass_metric_and_harmonic_packet():
    mol, mc, _ = hydrogen(0)
    axes = tuple(SineDVR(a, b, 5) for a, b in [(1., 2.), (1.5, 2.5), (.5, 2.5)])
    r, s, theta = 1.5, 2., 1.5
    a, b, c = mol.mass
    g11, g22, g12 = 1/a + 1/b, 1/b + 1/c, np.cos(theta)/b
    g1t, g2t = -np.sin(theta)/(s*b), -np.sin(theta)/(r*b)
    gtt = g11/r**2 + g22/s**2 - 2*g12/(r*s)
    np.testing.assert_allclose(mol.inverse_mass_metric([r, s, theta]),
                               [[g11, g12, g1t], [g12, g22, g2t], [g1t, g2t, gtt]], atol=1e-12)
    mol = Triatom(atom=list(zip(mol.atom_symbols(), mol.atom_coords())), unit="bohr", charge=1, coordinates="jacobi",
                  jacobi_atoms=(0, (1, 2)))
    mol.set_dvr(axes)
    dyn = mol.ldr(mc)
    center = [1.5, 2., 1.5]
    gr, gR = 1/b + 1/c, 1/a + 1/(b+c)
    g = np.diag([gr, gR, gr/1.5**2 + gR/2**2])
    np.testing.assert_allclose(mol.inverse_mass_metric(center), g, atol=1e-12)
    q = dyn.points - center
    v = (.5 * np.sum(q**2, axis=1)).reshape(dyn.shape)
    dyn.energies = np.stack([v, v + 1.], axis=-1)
    expected = np.exp(-.5 * (q**2 @ (1 / np.sqrt(g.diagonal()))))
    np.testing.assert_allclose(dyn.vertical(harmonic=True)[..., 1].ravel(),
                               expected / np.linalg.norm(expected), atol=1e-12)


def test_triatom_reuses_grid_and_fitted_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mol, mc, axes = hydrogen(0)
    mol.set_dvr(axes)
    ec = EC(mc).fit([mol.atom_coords()], states=(2, 0, 1))
    dyn = mol.ldr(ec).build(n_workers=1)
    assert dyn.nstates == 3 and dyn.state_indices == (2, 0, 1)
    xyz = mol.cartesian_grid()
    a, b = ec.point(xyz[0, 0, 0]), ec.point(xyz[1, 0, 0])
    np.testing.assert_allclose(dyn.energies[0, 0, 0], a.energies[[2, 0, 1]])
    ids = dyn.state_indices
    np.testing.assert_allclose(dyn.links[0, (0, 0, 0)],
                               ec.overlap(a, b, method="link")[np.ix_(ids, ids)])
    subset = mol.ldr(ec, states=(2,), overlap="full").build(n_workers=1)
    assert subset.nstates == 1 and ec.state_indices == ids
    np.testing.assert_allclose(subset.energies[..., 0], dyn.energies[..., 0])
    auto = mol.ldr(mc, ec=True, states=(2, 0)).build(n_workers=1)
    assert auto.ec_info["nroots"] == 3
    trained = auto.electronic
    auto.build(n_workers=1)
    assert auto.electronic is trained
    assert trained.state_indices == (2, 0)
    np.testing.assert_allclose(auto.energies[0, 0, 0], trained.point(xyz[0, 0, 0]).energies[[2, 0]])
    reused = mol.ldr(trained).build(n_workers=1)
    np.testing.assert_allclose(reused.energies, auto.energies, atol=1e-10)
    with pytest.raises(ValueError, match="cover"):
        auto.scan(nroots=2)
    with pytest.raises(ValueError, match="duplicates"):
        mol.ldr(ec, states=(1, 1))


def test_triatom_direct_state_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mol, mc, axes = hydrogen(0)
    mol.set_dvr(axes)
    dyn = mol.ldr(mc, states=(1, 0)).build(n_workers=1)
    left, right = mol.grid_mc_objects[0, 0, 0], mol.grid_mc_objects[1, 0, 0]
    np.testing.assert_allclose(dyn.links[0, (0, 0, 0)], left.overlap(right)[::-1, ::-1])
    np.testing.assert_allclose(dyn.energies[0, 0, 0], left.e_tot[::-1])


def test_triatom_supplied_training(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mol, mc, axes = hydrogen(0)
    mol.set_dvr(axes)
    dyn = mol.ldr(mc, ec=True, training=[mol.atom_coords()]).build(n_workers=1)
    assert not dyn.ec_info["adaptive"] and dyn.ec_info["n_training"] == 1
    assert dyn.ec_info["probe_residuals"] == {}
    assert dyn.electronic.rank == 2 and len(dyn.links) == 12
    fitted = dyn.electronic
    dyn.build(n_workers=1)
    assert dyn.electronic is fitted


def test_triatom_scan_pes_auto_ec(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mol, mc, axes = hydrogen(0)
    mol.set_dvr(axes)
    with pytest.raises(ValueError, match="ec_tol"):
        mol.scan_pes(driver=mc, ec=True, ec_tol=0.)
    e, links, data = mol.scan_pes(driver=mc, ec=True, scan_roots=3,
                                  overlap_method="none", n_workers=1)
    assert links is None and e.shape[-1] == 2
    assert data["ec_info"]["nroots"] == 3
    assert data["ec"].rank >= 3


def test_open_shell_dmrg_ec_scanner(tmp_path, monkeypatch):
    from pyqed.qchem.dmrg import QCDMRG

    monkeypatch.chdir(tmp_path)
    mol, mc, axes = hydrogen(1)
    dmrg = QCDMRG(mc.mf, 3, 3, spin=1, D=12, tol=1e-10, ordering="fiedler")
    mol.set_dvr(axes)
    direct = mol.ldr(mc, ec=True).build(n_workers=1)
    # EC training and all target evaluations must stay in the MPS path.
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected CASCI solve")

    monkeypatch.setattr(CASCI, "run", forbidden)
    dyn = mol.ldr(dmrg, ec=True).build(n_workers=1)
    assert dyn.ec_info["max_residual"] <= dyn.ec_tol
    assert dyn.electronic.link_method == "second_order"
    assert dyn.electronic.tdm2 is not None
    np.testing.assert_allclose(dyn.energies, direct.energies, atol=1e-8, rtol=0)
    for edge, block in dyn.links.items():
        np.testing.assert_allclose(abs(block), abs(direct.links[edge]), atol=2e-7)
    np.testing.assert_allclose(np.linalg.eigvalsh(dyn.hamiltonian()),
                               np.linalg.eigvalsh(direct.hamiltonian()), atol=1e-7, rtol=0)
    fitted = dyn.electronic
    serial = dyn.hamiltonian().copy()
    dyn.build(n_workers=2)
    assert dyn.electronic is fitted
    assert dyn.electronic_data["ec_info"] == dyn.ec_info
    np.testing.assert_allclose(dyn.hamiltonian(), serial, atol=1e-10, rtol=0)
    with pytest.raises(ValueError, match="spin projection"):
        mol.ldr(QCDMRG(mc.mf, 3, 3, spin=0, D=12), ec=True)


def test_explicit_doublet_mps_links(tmp_path, monkeypatch):
    from pyqed.qchem.dmrg import QCDMRG

    monkeypatch.chdir(tmp_path)
    mol, mc, axes = hydrogen(1)
    dmrg = QCDMRG(mc.mf, 3, 3, spin=1, D=12, ordering="fiedler")
    mol.set_dvr(axes)
    dyn = mol.ldr(dmrg, ec=True)
    dyn.build(n_workers=1)
    ec = dyn.electronic
    mu = dyn.transition_dipole()
    assert mu.shape == (*dyn.shape, 3)
    chi = dyn.ground_state(state=0)
    auto = dyn.vertical(condon=False, envelope=chi)
    manual = dyn.vertical(condon=False, envelope=chi, dipole=mu @ dyn.polarization)
    np.testing.assert_allclose(auto, manual, atol=1e-10)
    dyn.run(auto, 0.01, 2)
    np.testing.assert_allclose(np.linalg.norm(dyn.state), 1., atol=1e-10)
    assert len(dyn.mps_frames[0, 0, 0].states) == 2
    xyz = mol.cartesian_grid()
    a, b = ec.point(xyz[0, 0, 0]), ec.point(xyz[1, 0, 0])
    np.testing.assert_allclose(dyn.links[0, (0, 0, 0)], ec.overlap(a, b)[:2, :2], atol=1e-10)
    dyn.build(n_workers=1)
    assert dyn.electronic is ec
    assert dyn.ec_info["nroots"] == 2
    reused = mol.ldr(ec).build(n_workers=1)
    assert reused.electronic is ec and reused.ec_info is None
    assert len(reused.mps_frames[0, 0, 0].states) == 2
    for edge, link in dyn.links.items():
        np.testing.assert_allclose(reused.links[edge], link, atol=1e-10)


def test_doublet_dmrg_ec_with_inactive_core():
    from pyqed.qchem.dmrg import QCDMRG

    mol = Molecule(atom="O 2.26 0 0; N 0 0 0; O -1.13 1.9572 0", basis="sto-3g",
                   spin=1, unit="bohr").build(eri="s8")
    mf = mol.ROHF().run(tol=1e-10, conv_tol_dm=1e-7, max_cycle=200, damping=.25)
    dmrg = QCDMRG(mf, 5, 5, spin=1, D=32, ordering="fiedler", tol=1e-9)
    ec = EC(mol, method=dmrg).fit([mol], states=range(3))
    ref = CASCI(mf, 5, 5, multiplicity=2).run(nstates=3, method="csf")
    expected = EC(mol).fit([ref])
    xyz = mol.atom_coords()
    xyz[0, 0] += .004
    a, b = ec.point(mol), ec.point(xyz)
    np.testing.assert_allclose(a.energies, ref.e_tot, atol=1e-9, rtol=0)
    np.testing.assert_allclose(ec.residual(xyz), expected.residual(xyz), atol=1e-7, rtol=0)
    np.testing.assert_allclose(ec.link(a, b), ec.overlap(a, b), atol=1e-8, rtol=0)


def test_rohf_ec_retry_preserves_tolerances(monkeypatch):
    from pyqed.qchem.hf import ROHF

    mol, mc, _ = hydrogen(1)
    ec = EC(mol).fit([mc.run(nstates=2, method="csf")])
    calls = []
    run = ROHF.run

    def fail_first(self, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            self.converged = False
            return self
        return run(self, **kwargs)

    monkeypatch.setattr(ROHF, "run", fail_first)
    assert np.isfinite(ec.point(mol).energies).all()
    assert len(calls) > 1
    assert calls[0]["damping"] != calls[1]["damping"]
    for key in ("tol", "conv_tol_dm"):
        assert len({options[key] for options in calls}) == 1


def test_dmrg_sao_bend_exchange(tmp_path, monkeypatch):
    from pyqed.qchem.dmrg import QCDMRG
    from pyqed.qchem.hf import ROHF

    monkeypatch.chdir(tmp_path)
    mol = Triatom([("H", (.75, -1.3, 0.)), ("H", (0., 0., 0.)), ("H", (.75, 1.3, 0.))],
                  basis="sto-3g", spin=1, unit="bohr", nstates=2, body_frame="bisector")
    samples = []
    for theta in [2.15, 2.0]:
        xyz = mol.internal_to_xyz(1.5, 1.5, theta)
        m = Molecule(atom=list(zip("HHH", xyz.tolist())), basis=mol.basis, spin=1,
                     unit="bohr").build(eri="s8")
        mf = m.ROHF().run(tol=1.e-10)
        assert mf.converged
        mc = QCDMRG(mf, 3, 3, spin=1, D=12, tol=1e-10, ordering="fiedler")
        mc.run(nstates=2, symmetry="su2")
        samples.append(mc)
    base = EC(mol).fit(samples)
    fixed = base.with_sao()
    fitted = base.with_sao(bend_samples=samples)
    fitted.save("bend.pkl")
    fitted = EC.load("bend.pkl")
    monkeypatch.setattr(ROHF, "run", lambda *a, **kw: pytest.fail("Unexpected ROHF"))
    for model in [fixed, fitted]:
        a = model.point(samples[0].mol)
        np.testing.assert_allclose(a.energies[:2], samples[0].e_tot, atol=1.e-9, rtol=0)
    with pytest.raises(ValueError, match="distinct"):
        base.with_sao(bend_samples=[samples[0], samples[0]])
    with pytest.raises(ValueError, match="outside"):
        fitted.point(mol.internal_to_xyz(1.5, 1.5, 2.16))
    axes = (SineDVR(1.45, 1.55, 2), SineDVR(1.45, 1.55, 2), SineDVR(2., 2.15, 2))
    mol.set_dvr(axes)
    dyn = mol.ldr(fitted).build(n_workers=1)
    xyz = mol.cartesian_grid()
    np.testing.assert_allclose(xyz.swapaxes(0, 1), xyz[..., ::-1, :]*[1., -1., 1.])
    np.testing.assert_allclose(dyn.energies, dyn.energies.swapaxes(0, 1), atol=1e-9, rtol=0)
    for (axis, (i, j, k)), link in dyn.links.items():
        mirror = dyn.links[((1, 0, 2)[axis], (j, i, k))]
        np.testing.assert_allclose(abs(link), abs(mirror), atol=1e-8, rtol=0)

    # Explicit orbital samples need no SCF at the knots or targets.
    from pyqed.qchem._ec_sao import inverse_root

    knots = []
    for r, s in ((1.45, 1.45), (1.45, 1.55), (1.55, 1.55)):
        for t in (2., 2.15):
            coords = mol.internal_to_xyz(r, s, t)
            geom = Molecule(atom=list(zip("HHH", coords.tolist())), basis=mol.basis,
                            spin=1, unit="bohr").build(eri="s8")
            knots.append((geom, inverse_root(geom.overlap)))
    valence = base.with_sao(valence_samples=knots, exchange=True)
    valence.save("valence.pkl")
    valence = EC.load("valence.pkl")
    a = valence.point(xyz[0, 1, 1])
    b = valence.point(xyz[1, 0, 1])
    np.testing.assert_allclose(a.energies, b.energies, atol=1e-9, rtol=0)
    np.testing.assert_allclose(valence.link(a, b), valence.link(b, a).conj().T, atol=1e-10)
    with pytest.raises(ValueError, match="outside"):
        valence.point(mol.internal_to_xyz(1.6, 1.5, 2.1))
    with pytest.raises(ValueError, match="bisector"):
        valence.point(xyz[1, 0, 1][::-1])
    with pytest.raises(ValueError, match="Duplicate"):
        base.with_sao(valence_samples=knots + knots[:1])
    with pytest.raises(ValueError, match="Choose"):
        base.with_sao(bend_samples=samples, valence_samples=knots)


def test_shared_sao_inactive_core(monkeypatch):
    from pyqed.qchem.hf import RHF
    from pyqed.qchem.hf.rhf import _lowdin_sqrt_overlap

    mol = Molecule(atom="Li 0 0 0; H 0 0 3", unit="bohr", basis="sto-3g").build(eri="s8")
    mf = mol.RHF().run(tol=1e-10)
    mc = CASCI(mf, 3, 2, multiplicity=1).run(nstates=2, method="csf")
    base = EC(mol).fit([mc])
    model = base.with_sao()
    assert base.supports_hamiltonian_derivatives and not model.supports_hamiltonian_derivatives
    monkeypatch.setattr(RHF, "run", lambda *a, **kw: pytest.fail("Unexpected RHF"))
    a = model.point(mol)
    np.testing.assert_allclose(a.energies, mc.e_tot, atol=1e-9, rtol=0)
    other = Molecule(atom="Li 0 0 0; H 0 0 3.01", unit="bohr", basis="sto-3g").build(eri="s8")
    b = model.point(other)
    np.testing.assert_allclose(_lowdin_sqrt_overlap(mol.overlap) @ a.mo_coeff,
                               _lowdin_sqrt_overlap(other.overlap) @ b.mo_coeff, atol=1e-10)
    np.testing.assert_allclose(model.link(a, b), model.overlap(a, b), atol=1e-9)


def test_sao_valence_tensor_spline():
    from pyqed.qchem._ec_molecular import _ValenceSAO

    # Coupled stretch/bend dependence with known even and odd components.
    def columns(r, s, t):
        return np.array([[r*s*t, (r-s)*t], [r*r-s*s, (r+s)*t]])

    def mol(r, s, t):
        c, b = np.cos(t/2), np.sin(t/2)
        return Molecule(atom=[("H", (r*c, -r*b, 0)), ("H", (0, 0, 0)), ("H", (s*c, s*b, 0))],
                        basis="sto-3g", spin=1, unit="bohr")

    knots = (1.4, 1.5, 1.6)
    frames = {(r, s, t): columns(r, s, t) for r in knots for s in knots for t in (2., 2.2)}
    parity = np.diag([1., -1.])
    half = {q: w for q, w in frames.items() if q[0] <= q[1]}
    reduced = _ValenceSAO(half.copy(), (parity, parity))
    full = _ValenceSAO(frames, None)
    for q in [(1.48, 1.52, 2.09), (1.52, 1.48, 2.09), (1.55, 1.55, 2.19)]:
        for model in (reduced, full):
            np.testing.assert_allclose(model(mol(*q)), columns(*q), atol=1e-12)
    with pytest.raises(ValueError, match="complete valence"):
        _ValenceSAO(half, None)
    with pytest.raises(ValueError, match="one representative"):
        _ValenceSAO(frames, (parity, parity))
    with pytest.raises(ValueError, match="outside"):
        reduced(mol(1.39, 1.48, 2.1))


@pytest.mark.parametrize("n", [3, 4])
def test_valence_sine_spectrum_and_metric(n, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mol, _, _ = hydrogen(0)
    mol.set_dvr(tuple(SineDVR(lo, hi, n) for lo, hi in ((1., 2.), (1., 3.), (1., 2.2))))
    terms = {name: axes for name, _, *axes in mol.buildK_product_terms()}
    for i, name in enumerate(("p1_G11_p1", "p2_G22_p2", "pth_Gthth_r1_pth")):
        axis = mol.dvrs[i]
        expected = (np.arange(1, axis.npts + 1) * np.pi / axis.L) ** 2
        np.testing.assert_allclose(np.linalg.eigvalsh(terms[name][i]), expected, rtol=1e-12)

    # Independent analytic integral of cos(theta) between cosine derivatives.
    bend = mol.dvrs[2]
    k = np.arange(1, bend.npts + 1) * np.pi / bend.L

    def integral(w):
        return (np.sin(bend.xmax + w * bend.L) - np.sin(bend.xmin)) / (1 + w)

    diff, total = np.subtract.outer(k, k), np.add.outer(k, k)
    expected = sum(integral(w) for w in (diff, -diff, total, -total))
    expected *= np.outer(k, k) / (2 * bend.L)
    u = np.sqrt(2 / (bend.npts + 1)) * np.sin(np.outer(k, bend.x - bend.xmin))
    block = terms["pth_Gthth_r12_pth"][2]
    np.testing.assert_allclose(u @ block @ u.T, expected, atol=1e-11)


@pytest.mark.parametrize("n", [5, 6])
def test_automatic_valence_dvr(n, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mol, _, _ = hydrogen(0)
    center = np.array([1.5, np.hypot(.7, 1.4), np.arctan2(1.4, -.7)])
    g = mol.inverse_mass_metric(center)
    # For H = omega^2 G^-1 the ground-state covariance is G/(2 omega).
    omega = .02
    h = omega**2 * np.linalg.inv(g)
    width = 3 * np.sqrt(g.diagonal() / (2 * omega))
    mol.set_dvr(npts=(3, 4, n), hessian=h, nsigma=3)
    limits = np.column_stack((center-width, center+width))
    np.testing.assert_allclose(mol.domain[:2], limits[:2])
    angle = mol.dvrs[2]
    np.testing.assert_allclose(mol.domain[2], (0., np.pi))
    assert np.all((angle.x > 0) & (angle.x < np.pi))
    np.testing.assert_allclose(sum(angle.w), 2., atol=1.e-12)
    ell = np.arange(n-2)
    np.testing.assert_allclose(np.linalg.eigvalsh(angle.t())[:n-2],
                               ell*(ell+1)/2, atol=1.e-11)
    keo = mol.buildK(sparse=True).toarray()
    np.testing.assert_allclose(keo, keo.conj().T, atol=1.e-12)
    assert np.linalg.eigvalsh(keo)[0] > 0
    action = mol.build_factorized_rovibrational_keo(verbose=False)
    np.testing.assert_allclose(action @ np.eye(len(keo)), keo, atol=1.e-12)
    mol.set_dvr(npts=(3, 4, n), hessian=h, nsigma=3, full_angle=False)
    np.testing.assert_allclose(mol.domain, limits)


def test_automatic_rhf_grid(tmp_path, monkeypatch):
    from pyqed.qchem.dmrg import QCDMRG

    monkeypatch.chdir(tmp_path)
    # Near-equilateral test geometry with an isolated ground root.
    mol = Triatom([("H", (1.63, 0., 0.)), ("H", (0., 0., 0.)), ("H", (.82, 1.42, 0.))],
                  basis="sto-3g", charge=1, unit="bohr")
    mol.build(eri="s8")
    mf = mol.RHF().run()
    mol.set_dvr(npts=(3, 3, 5))
    domains = mol.domain
    mol.set_dvr(npts=(3, 3, 5), hessian=mf.Hessian().run())
    np.testing.assert_allclose(mol.domain, domains, rtol=1.e-5)
    ec = EC(QCDMRG(mf, 3, 2, D=16)).fit([mol.atom_coords()], states=(0, 1))
    mol.set_dvr(npts=(3, 3, 5), electronic=ec)
    expected = mol.domain
    other = Triatom(list(zip(mol.atom_symbols(), mol.atom_coords())), charge=1,
                    unit="bohr", driver=ec)
    other.set_dvr(npts=(3, 3, 5))
    np.testing.assert_allclose(other.domain, expected)
    assert other.ldr().electronic is ec
    from pyqed.ldr.keo import SOP

    def forbid_assembly(*args, **kwargs):
        raise AssertionError("Assembled the global kinetic operator")

    monkeypatch.setattr(mol, "buildK", forbid_assembly)
    monkeypatch.setattr(SOP, "to_sparse", forbid_assembly)
    monkeypatch.setattr(SOP, "to_dense", forbid_assembly)
    dyn = mol.ldr().build(n_workers=1)
    assert dyn.electronic is ec
    np.testing.assert_allclose(mol.domain, expected)
    assert mol.cartesian_grid().shape == (3, 3, 5, 3, 3)
    assert dyn.shape == (3, 3, 5)
    packet = dyn.vertical()
    dyn.run(packet, .01, 2)
    assert dyn.kinetic_info["backend"] == "factorized"
    np.testing.assert_allclose(np.linalg.norm(dyn.state), 1., atol=1.e-10)


def test_automatic_jacobi_dvr():
    from pyqed.dvr import SinCotDVR

    atom = [("H", (1.5, 0., 0.)), ("H", (0., 0., 0.)), ("H", (-.7, 1.4, 0.))]
    mol = Triatom(atom, charge=1, unit="bohr", coordinates="jacobi", jacobi_atoms=(1, 2, 0))
    mol.set_dvr(npts=(3, 4, 7), hessian=np.eye(3))
    r, R, angle = mol.dvrs
    assert isinstance(angle, SinCotDVR)
    np.testing.assert_allclose(np.mean(mol.domain[:2], axis=1), [np.hypot(2.2, 1.4), np.hypot(.4, .7)])
    # The constant angular mode has zero energy in the sine-weighted measure.
    m = mol.mass[0]
    radial = np.kron(r.t()/(m/2), np.eye(4)) + np.kron(np.eye(3), R.t()/(2*m/3))
    embed = np.kron(np.eye(12), np.sqrt(angle.w[:, None]/2))
    reference = embed @ radial
    np.testing.assert_allclose(mol.buildK() @ embed, reference, atol=1.e-12)
    action = mol.build_factorized_rovibrational_keo(verbose=False)
    np.testing.assert_allclose(action @ embed, reference, atol=1.e-12)


def test_automatic_grid_rejects_invalid_curvature():
    mol, _, _ = hydrogen(0)
    for h in (np.diag([1., 1., -1.]), np.ones((2, 2)), np.zeros((3, 3))):
        with pytest.raises(ValueError, match="positive|Hessian"):
            mol.set_dvr(npts=(3, 3, 5), hessian=h)
    with pytest.raises(ValueError, match="nonpositive"):
        mol.set_dvr(npts=(3, 3, 5), hessian=np.eye(3)*1.e-9)


@pytest.mark.parametrize("coordinates", ["valence", "jacobi", "qs-qa-theta"])
def test_triatom_factorized_propagation(coordinates, tmp_path, monkeypatch):
    from scipy.linalg import expm
    from pyqed.ldr import kinetic, overlap

    monkeypatch.chdir(tmp_path)
    mol, mc, _ = hydrogen(0, coordinates=coordinates)
    mol.set_dvr(npts=(3, 2, 4), hessian=np.diag([.4, .6, .3]))
    dyn = mol.ldr(mc)
    rng = np.random.default_rng(42)

    def link(i, j):
        return .7*np.eye(2) + .1*(rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2)))

    links = overlap.nearest(dyn.shape, link)
    dyn.set_overlaps(links=links)
    dyn.energies = rng.normal(size=(*dyn.shape, 2))
    bare = mol.buildK()
    reference = kinetic.linked(bare, dyn.shape, links, nstates=2).toarray()
    reference += np.diag(dyn.energies.ravel())
    np.testing.assert_allclose(dyn._trace(), np.trace(reference), atol=1.e-12)
    x = rng.normal(size=dyn.size) + 1j*rng.normal(size=dyn.size)
    x /= np.linalg.norm(x)
    np.testing.assert_allclose(dyn.hamiltonian(matrix_free=True) @ x, reference @ x, atol=1.e-12)
    dyn.run(x.reshape(*dyn.shape, 2), .02, 2)
    np.testing.assert_allclose(dyn.state.ravel(), expm(-.04j*reference) @ x, atol=1.e-11)
