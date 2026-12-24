"""Three-dimensional EC scans with explicit CSF references."""
import numpy as np
import pytest

from pyqed.dvr import SineDVR
from pyqed.namd import Triatom
from pyqed.qchem import CASCI, EC, Molecule


def hydrogen(spin):
    mol = Triatom([("H", (1.5, 0., 0.)), ("H", (0., 0., 0.)), ("H", (-.7, 1.4, 0.))],
                  basis="sto-3g", nstates=2, charge=1-spin, spin=spin, unit="bohr")
    mol.build(eri="s8")
    mf = (mol.ROHF() if spin else mol.RHF()).run(tol=1.e-10)
    mc = mol.casci(3, 2+spin, mf=mf, multiplicity=1+spin, method="csf")
    axes = (SineDVR(1.49, 1.51, 2), SineDVR(1.55, 1.57, 2), SineDVR(2., 2.02, 2))
    return mol, mc, axes


@pytest.mark.parametrize("spin", [0, 1])
def test_triatom_ec_scan(spin, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mol, mc, axes = hydrogen(spin)
    dyn = mol.ldr(coordinates="valence", dvrs=axes, electronic=mc, ec=True)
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


def test_triatom_supplied_training(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mol, mc, axes = hydrogen(0)
    dyn = mol.ldr(coordinates="valence", dvrs=axes, electronic=mc, ec=True,
                  training=[mol.atom_coords()]).build(n_workers=1)
    assert not dyn.ec_info["adaptive"] and dyn.ec_info["n_training"] == 1
    assert dyn.ec_info["probe_residuals"] == {}
    assert dyn.electronic.rank == 2 and len(dyn.links) == 12
    fitted = dyn.electronic
    dyn.build(n_workers=1)
    assert dyn.electronic is fitted


def test_triatom_scan_pes_auto_ec(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mol, mc, axes = hydrogen(0)
    mol.ldr(coordinates="valence", dvrs=axes, electronic=mc)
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
    direct = mol.ldr(coordinates="valence", dvrs=axes, electronic=mc, ec=True).build(n_workers=1)
    # EC training and all target evaluations must stay in the MPS path.
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected CASCI solve")

    monkeypatch.setattr(CASCI, "run", forbidden)
    dyn = mol.ldr(coordinates="valence", dvrs=axes, electronic=dmrg, ec=True).build(n_workers=1)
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
        mol.ldr(coordinates="valence", dvrs=axes,
                electronic=QCDMRG(mc.mf, 3, 3, spin=0, D=12), ec=True)


def test_explicit_doublet_mps_links(tmp_path, monkeypatch):
    from pyqed.qchem.dmrg import QCDMRG

    monkeypatch.chdir(tmp_path)
    mol, mc, axes = hydrogen(1)
    dmrg = QCDMRG(mc.mf, 3, 3, spin=1, D=12, ordering="fiedler")
    dyn = mol.ldr(coordinates="valence", dvrs=axes, electronic=dmrg, ec=True)
    dyn.build(n_workers=1)
    ec = dyn.electronic
    assert len(dyn.mps_frames[0, 0, 0].states) == 2
    xyz = mol.cartesian_grid()
    a, b = ec.point(xyz[0, 0, 0]), ec.point(xyz[1, 0, 0])
    np.testing.assert_allclose(dyn.links[0, (0, 0, 0)], ec.overlap(a, b)[:2, :2], atol=1e-10)
    dyn.build(n_workers=1)
    assert dyn.electronic is ec
    assert dyn.ec_info["nroots"] == 2
    reused = mol.ldr(coordinates="valence", dvrs=axes, electronic=ec).build(n_workers=1)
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
    dyn = mol.ldr(coordinates="valence", dvrs=axes, electronic=fitted).build(n_workers=1)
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
