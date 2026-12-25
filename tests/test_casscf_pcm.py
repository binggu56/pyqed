import numpy as np
import pytest

from pyqed.qchem import CASSCF, Molecule, solvent
from pyqed.qchem.mcscf.casci import CASCI


@pytest.fixture
def lih_mf():
    mol = Molecule(atom='Li 0 0 0; H 0 0 1.6', unit='angstrom', basis='sto-3g')
    mol.build(eri='dense', aosym='s1')
    return mol.RHF().run()


def test_native_sa_casscf_pcm_attachment(lih_mf):
    mf = lih_mf
    mol = mf.mol
    bare = mf.get_hcore().copy()
    energies = []
    for explicit in (False, True):
        mc = CASSCF(mf, 2, 2, ci_method='direct_spin0_symm', multiplicity=1).state_average([0.5, 0.5])
        pcm = solvent.PCM(mol) if explicit else None
        mc = solvent.PCM(mc, pcm)
        assert mc.run(nstates=2, mo_coeff=mf.mo_coeff) is mc
        assert mc.converged
        if explicit:
            assert mc.with_solvent is pcm
        field, shift = mc.pcm_reference_field
        assert np.linalg.norm(field) > 1e-6
        np.testing.assert_allclose(mc.with_solvent.v, field, atol=mc.with_solvent.conv_tol)
        np.testing.assert_array_equal(mf.get_hcore(), bare)
        energies.append(mc.e_tot)
    np.testing.assert_allclose(*energies, atol=1e-10, rtol=0)
    mc = CASSCF(solvent.PCM(mf, pcm), 2, 2)
    assert solvent.PCM(mc).with_solvent is pcm


@pytest.mark.parametrize("solver", [CASSCF, CASCI])
def test_frozen_pcm_uses_field_generating_density(lih_mf, solver):
    mf = lih_mf
    dm = mf.make_rdm1()
    energies = []
    for weights in ([1., 0.], [0., 1.]):
        if solver is CASSCF:
            mc = CASSCF(mf, 2, 2, ci_method='direct_spin0_symm', multiplicity=1).state_average([0.5, 0.5])
        else:
            mc = CASCI(mf, 2, 2, multiplicity=1)
        mc = solvent.PCM(mc, dm=dm)
        pcm = mc.with_solvent
        pcm.state_weights = weights
        expected_field = pcm.v.copy()
        expected_shift = pcm.e - np.trace(expected_field @ dm)
        options = {"method": "direct_spin0_symm"} if solver is CASCI else {}
        mc.run(nstates=2, mo_coeff=mf.mo_coeff, **options)
        assert mc.converged
        field, shift = mc.pcm_reference_field
        np.testing.assert_array_equal(field, expected_field)
        np.testing.assert_allclose(shift, expected_shift, atol=1e-12, rtol=0)
        energies.append(mc.e_tot.copy())
        if solver is CASSCF:
            np.testing.assert_array_equal(mc.casci.e_tot, mc.e_tot)
    np.testing.assert_allclose(*energies, atol=1e-10, rtol=0)


def test_pcm_macro_updates_match_outer_iteration(lih_mf):
    weights = [0.65, 0.35]
    results = []
    for outer in (False, True):
        pcm = solvent.PCM(lih_mf.mol)
        pcm.conv_tol = 1e-9
        if outer:
            pcm.state_weights = weights
        mc = CASSCF(lih_mf, 2, 2, ci_method='direct_spin0_symm', multiplicity=1, conv_tol=1e-10,
                    conv_tol_grad=1e-6).state_average(weights)
        mc = solvent.PCM(mc, pcm).run(nstates=2)
        assert mc.converged
        if not outer:
            assert len(mc.history) > 1
            assert mc.history[0]['pcm_residual'] > pcm.conv_tol
            assert mc.history[-1]['pcm_residual'] < pcm.conv_tol
            assert mc.history[-1]['gradient_norm'] < mc.conv_tol_grad
        field, shift = mc.pcm_reference_field
        np.testing.assert_allclose(field, pcm.v, atol=pcm.conv_tol, rtol=0)
        results.append((mc.e_tot, field, shift))
    for coupled, outer in zip(*results):
        np.testing.assert_allclose(coupled, outer, atol=1e-7, rtol=0)


def test_pcm_macro_limit_requires_field_convergence(lih_mf):
    pcm = solvent.PCM(lih_mf.mol)
    pcm.max_cycle = 2
    pcm.conv_tol = 1e-12
    mc = CASSCF(lih_mf, 2, 2, ci_method='direct_spin0_symm', multiplicity=1).state_average([0.5, 0.5])
    mc = solvent.PCM(mc, pcm).run(nstates=2)
    assert not mc.converged
    assert mc.mf is lih_mf
    assert np.max(np.abs(pcm.v - mc.pcm_reference_field[0])) > pcm.conv_tol


def test_pcm_macro_strict_gradient(lih_mf):
    pcm = solvent.PCM(lih_mf.mol)
    pcm.conv_tol = 1e-9
    mc = CASSCF(lih_mf, 2, 2, ci_method='direct_spin0_symm', multiplicity=1,
                conv_tol=1e-10, conv_tol_grad=1e-7).state_average([0.65, 0.35])
    mc = solvent.PCM(mc, pcm).run(nstates=2)
    assert mc.converged
    assert mc.history[-1]['gradient_norm'] < mc.conv_tol_grad
    np.testing.assert_allclose(mc.pcm_reference_field[0], pcm.v, atol=pcm.conv_tol, rtol=0)
