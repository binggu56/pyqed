"""Regression checks for restricted hybrid mean-field subtraction in GW."""
import numpy as np
import pytest
from pyqed.qchem import Molecule, RKS
from pyqed.qchem.hf.rhf import RHF, get_jk
from pyqed.gw import GW, BSE


@pytest.mark.parametrize('functional', [None, 'pbe0'])
def test_restricted_potential_and_gw_bse(functional):
    mol = Molecule(atom='H 0 0 0; H 0 0 1.4', unit='bohr', basis='631g')
    mol.build(eri='ri', auxbasis='cc-pvdz-jkfit', options={'ri_cache': False})
    mf = RKS(mol, xc=functional) if functional else RHF(mol)
    mf.run(tol=1e-11, max_cycle=100)
    j, k = get_jk(mol, mf.make_rdm1())
    potential = mf.get_fock()-mf.get_hcore()-j if functional else -.5*k
    gw = GW(mf)
    gw.chkfile = None
    np.testing.assert_allclose(gw.v_mf[::2, ::2], mf.mo_coeff.T @ potential @ mf.mo_coeff,
                               atol=1e-11)
    if functional:
        np.testing.assert_allclose(mf.get_k(), k, atol=1e-12)
    gw.run(tol=1e-9, on_unstable='contour')
    assert gw.converged and np.isfinite(gw.e_qp).all()
    assert np.max(gw.qp_residuals) < 1e-7
    iterative = BSE(gw).run(nroots=2, tol=1e-9, return_vectors=True)
    dense = BSE(gw).run(nroots=2, low_rank=False)
    assert iterative.info['converged']
    np.testing.assert_allclose(iterative.e, dense.e[:2], atol=1e-8, rtol=0)


@pytest.mark.parametrize("tda", [False, True])
def test_pbe0_projected_vibronic_matrices(tda):
    from pyqed.gw import TDA
    from scipy.linalg import polar
    from pyqed.gw.bse import bse_AB_matrices

    coords = np.array([[0., 0., 0.], [0., 0., 1.5], [1.8, 0., .3]])
    modes = np.zeros((2, 3, 3))
    modes[0, 1, 2] = modes[1, 2, 0] = 1

    def point(q):
        positions = coords + np.einsum('i,iaj->aj', q, modes)
        mol = Molecule(atom=list(zip(['H']*3, positions)), unit='bohr',
                       basis='sto-3g', charge=1).build(eri='cd', options={'low_rank_tol': 1e-12, 'eri_screen_tol': 0.})
        mf = RKS(mol, xc='pbe0').run(conv_tol=1e-13, conv_tol_grad=1e-11)
        gw = GW(mf, freq_int='exact', eta=0., vhf_df=True).run()
        cls = TDA if tda else BSE
        return cls(gw, screening_energies='mf').block_quasiparticles(tolerance=2.).run(
            nroots=2, low_rank=False)

    origin = point([0., 0.])
    f, g = origin.vibronic_couplings(modes=modes)
    np.testing.assert_allclose(origin.vibronic_couplings(modes=modes, order=1), f, atol=1e-9)

    streamed = origin.vibronic_couplings(modes=modes, max_memory=.03, hessian_method="mixed")
    for actual, expected in zip(streamed, (f, g)):
        np.testing.assert_allclose(actual, expected, atol=1e-9)

    def sqrt(a):
        e, u = np.linalg.eigh(a)
        return (u*np.sqrt(e)) @ u.T

    a, b = bse_AB_matrices(origin)
    vectors = origin.x if tda else np.linalg.solve(sqrt(a-b), origin.x+origin.y)*np.sqrt(origin.e)
    def aligned(q):
        other = point(q)
        a, b = bse_AB_matrices(other)
        root = sqrt(a-b)
        h = a if tda else sqrt(root @ (a+b) @ root)
        overlap = origin.mo_coeff.T @ other.mol.overlap @ other.mo_coeff
        transport = np.kron(polar(overlap[:1,:1])[0], polar(overlap[1:,1:])[0])
        basis = transport.T @ vectors
        return basis.T @ h @ basis + np.eye(2)*other._scf.e_tot

    step = 0.001
    for direction in np.array([[1., 0.], [0., 1.], [1., 1.]]):
        plus, minus = aligned(step*direction), aligned(-step*direction)
        np.testing.assert_allclose(f @ direction, (plus-minus)/(2*step), atol=2e-6)
        curvature = np.einsum('ijab,a,b->ij', g, direction, direction)
        np.testing.assert_allclose(curvature, (plus+minus-2*np.diag(origin.e_tot))/step**2, atol=1e-5)

    dense_roots = origin.e.copy()
    origin.run(nroots=2, low_rank=True, return_vectors=True, tol=1e-10)
    np.testing.assert_allclose(origin.e, dense_roots, rtol=0, atol=1e-9)
