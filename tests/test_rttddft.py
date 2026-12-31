import numpy as np
import pytest

from pyqed.qchem import Molecule, RTTDDFT
from pyqed.qchem.dft import AOGrid, RKS
from pyqed.qchem.dft.xc import has_libxc_backend, hybrid_coeff


def test_rttddft_ground_state_is_stationary_without_field():
    mol = Molecule(atom='H 0 0 0; H 0 0 1.4', unit='bohr', basis='sto-3g')
    mol.build()

    mf = RKS(mol, xc='lda').run()
    rt = RTTDDFT(mf).run(dt=0.05, nsteps=5, store_dm=True)

    np.testing.assert_allclose(rt.dms[-1], rt.dms[0], atol=1e-8)
    np.testing.assert_allclose(rt.energies[-1], rt.energies[0], atol=1e-8)
    np.testing.assert_allclose(rt.electron_count(), mol.nelec, atol=1e-8)


@pytest.fixture(scope='module')
def reference():
    mol = Molecule(atom='Li 0 0 0; H .2 .1 3', unit='bohr', basis='sto-3g').build(eri='cd')
    grid = AOGrid.atom_centered(mol, n_radial=12, n_angular=50, with_grad=False)
    return RKS(mol, xc='lda', grid=grid).run()


def test_adiabatic_lda_and_invalid_xc(reference):
    mf = reference
    assert RTTDDFT(mf).xc == 'lda'
    rt = mf.RTTDDFT(xc='ALDA')
    svwn = RKS(mf.mol, xc='svwn', grid=mf.grid)
    np.testing.assert_allclose(rt.get_fock(mf.dm), svwn.get_fock(mf.dm))
    assert abs(rt.energy() - mf.e_tot) > 1e-3
    with pytest.raises(NotImplementedError, match='unknown'):
        RTTDDFT(mf, xc='unknown')
    with pytest.raises(ValueError, match='functional name'):
        RTTDDFT(mf, xc='')


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
@pytest.mark.parametrize('xc, fraction', [
    ('pz', 0.), ('pbe', 0.), ('blyp', 0.), ('bp86', 0.), ('pw91', 0.),
    ('b3lyp', .20), ('pbe0', .25), ('b3pw91', .20),
    ('cam-b3lyp', .65), ('wb97x', 1.), ('lc-wpbe', 1.),
    ('tpss', 0.), ('scan', 0.), ('r2scan', 0.), ('m06', .27), ('m06-2x', .54),
])
def test_propagation_functional(reference, xc, fraction):
    mf = reference
    initial = mf.dm.copy()
    grid = AOGrid.atom_centered(mf.mol, n_radial=12, n_angular=50, with_grad=True)
    target = RKS(mf.mol, grid=grid, xc=xc)
    rt = mf.RTTDDFT(xc=xc.upper())
    assert rt.xc == xc and hybrid_coeff(xc) == fraction
    dm = rt.kick(strength=.04, axis='z')
    fock, energy = target.get_fock_energy(dm)
    np.testing.assert_allclose(rt.get_fock(dm), fock, atol=2e-11, rtol=0)
    np.testing.assert_allclose(rt.energy(dm), energy + mf.energy_nuc(), atol=2e-11, rtol=0)
    # Differentiate along a complex projector path, including the exchange term.
    h = 1e-5
    plus, minus = (rt.kick(strength=.04 + delta, axis='z') for delta in (h, -h))
    derivative = (rt.energy(plus) - rt.energy(minus)) / (2*h)
    np.testing.assert_allclose(derivative, np.vdot(fock, (plus-minus)/(2*h)).real,
                               atol=2e-8, rtol=0)

    options = dict(dt=.04, nsteps=3, dm0=dm, field=[.01, 0., -.02])
    density = RTTDDFT(mf, xc=xc).run(**options, representation='density')
    rt.run(**options)
    assert (rt.ri_exchange is not None) == bool(fraction)
    np.testing.assert_allclose(rt.dms, density.dms, atol=2e-11, rtol=0)
    np.testing.assert_allclose(rt.energies, density.energies, atol=2e-11, rtol=0)
    np.testing.assert_allclose(rt.electron_counts, mf.mol.nelec, atol=2e-12, rtol=0)
    assert mf.xc == 'lda' and mf.hyb == 0 and mf.grid.ao_grad is None
    np.testing.assert_array_equal(mf.dm, initial)


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
@pytest.mark.parametrize('xc, omega, short, long', [
    ('CAM-B3LYP', .33, .19, .65), ('ωB97X', .30, .157706, 1.), ('LC-ωPBE', .40, 0., 1.),
])
def test_range_separated_complex_exchange(reference, xc, omega, short, long):
    from pyqed.qchem.dft.range_separation import short_range_exchange
    rt = reference.RTTDDFT(xc=xc)
    dm = rt.kick(strength=.04, axis='z')
    # For real AOs only exact exchange contributes an imaginary Fock component.
    sr = short_range_exchange(reference.mol, omega).contract(dm)
    lr = reference.get_k(dm) - sr
    expected = -.5 * (short * sr + long * lr)
    np.testing.assert_allclose(rt.get_fock(dm).imag, expected.imag, atol=2e-12, rtol=0)


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_adaptive_override_from_hybrid(reference):
    grid = AOGrid.atom_centered(reference.mol, n_radial=12, n_angular=50, with_grad=True)
    mf = RKS(reference.mol, xc='wb97x', grid=grid).run()
    default = mf.RTTDDFT().run(.02, 1)
    np.testing.assert_allclose(default.energies, mf.e_tot, atol=2e-10, rtol=0)
    rt = mf.RTTDDFT(xc='svwn').run_adaptive(.02, .02)
    expected = mf.RTTDDFT(xc='svwn').run(.01, 2, representation='density')
    assert rt.success and rt.ri_exchange is None and mf.xc == 'wb97x'
    np.testing.assert_allclose(rt.dm, expected.dm, atol=2e-11, rtol=0)
    np.testing.assert_allclose(rt.energy(), expected.energies[-1], atol=2e-11, rtol=0)


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_direct_hybrid_keeps_imaginary_exchange():
    def propagate(eri):
        mol = Molecule(atom='H 0 0 0; H 0 0 1.4', unit='bohr', basis='sto-3g').build(eri=eri)
        grid = AOGrid.atom_centered(mol, n_radial=12, n_angular=50, with_grad=True)
        mf = RKS(mol, xc='lc-wpbe', grid=grid).run()
        return mf.RTTDDFT().run(.04, 2, kick=dict(axis='z', strength=.04))

    direct, packed = propagate('direct'), propagate('s8')
    np.testing.assert_allclose(direct.dms, packed.dms, atol=2e-11, rtol=0)
    np.testing.assert_allclose(direct.energies, packed.energies, atol=2e-11, rtol=0)


def test_cam_short_range_shell_integrals_match_scalar_quartets(reference):
    from pyqed.qchem.dft.range_separation import short_range_exchange
    from pyqed.qchem.pbc.ewald import short_range_eri
    from pyqed.qchem.basis import _ao_unique_pairs

    basis, _ = reference.mol._cart_basis()
    sr = short_range_exchange(reference.mol, .33)
    pairs = _ao_unique_pairs(len(basis))
    # Sample s and p functions on both centers, including off-diagonal pairs.
    for pq, rs in [(0, 0), (5, 2), (14, 10), (17, 11), (19, 19), (20, 4)]:
        a, b = pairs[pq]
        c, d = pairs[rs]
        expected = short_range_eri(basis[a], basis[b], basis[c], basis[d], .33)
        np.testing.assert_allclose(sr.integrals[pq*(pq+1)//2+rs], expected, atol=2e-12, rtol=0)
