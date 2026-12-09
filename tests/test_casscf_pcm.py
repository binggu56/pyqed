import numpy as np

from pyqed.qchem import CASSCF, Molecule, solvent


def test_native_sa_casscf_pcm_attachment():
    mol = Molecule(atom='Li 0 0 0; H 0 0 1.6', unit='angstrom', basis='sto-3g')
    mol.build(eri='dense', aosym='s1')
    mf = mol.RHF().run()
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
