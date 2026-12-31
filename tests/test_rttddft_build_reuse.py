"""Complex packed-integral and shared KS-build regression checks."""
import numpy as np
import pytest
from pyqed.qchem import Molecule, RKS, RTTDDFT, basis
from pyqed.qchem.dft import AOGrid
from pyqed.qchem.rttdhf import gaussian_pulse


@pytest.mark.parametrize('hermitian', [False, True])
@pytest.mark.parametrize('workers', [1, 2])
def test_complex_packed_compiled_matches_dense(hermitian, workers, monkeypatch):
    if basis._integrals_cpp is None:
        pytest.skip('Compiled integrals unavailable')
    monkeypatch.setenv('PYQED_QCHEM_CPP_JK', '1')
    rng = np.random.default_rng(42)
    n = 5
    factors = rng.normal(size=(9, n, n))
    factors += factors.transpose(0, 2, 1)
    eri = np.einsum('pij,pkl->ijkl', factors, factors)
    pair = np.tril_indices(n)
    pair_eri = eri[pair[0][:, None], pair[1][:, None], pair[0], pair[1]]
    packed = pair_eri[np.tril_indices(len(pair[0]))]
    dm = rng.normal(size=(n,n)) + 1j*rng.normal(size=(n,n))
    if hermitian:
        dm += dm.conj().T
    # Forbid silent use of the Python packed contraction.
    monkeypatch.setattr(basis, '_ao_pair_index_matrix', lambda *a: pytest.fail('Python fallback used'))
    j, k = basis.contract_jk_s8(packed, dm, n, workers=workers)
    np.testing.assert_allclose(j, np.einsum('ijkl,lk->ij', eri, dm), atol=2e-12)
    np.testing.assert_allclose(k, np.einsum('ilkj,lk->ij', eri, dm), atol=2e-12)


@pytest.mark.parametrize('representation', ['dense', 'cd', 'ri'])
@pytest.mark.parametrize('xc', ['svwn', 'b3lyp'])
def test_rt_shared_build_matches_separate_calls(representation, xc, monkeypatch):
    from pyqed.qchem.dft import rks
    from pyqed.qchem.hf import rhf
    mol = Molecule(atom='H 0 0 0; H .1 .2 1.5', unit='bohr', basis='sto-3g').build(
        eri=representation, auxbasis='def2-universal-jkfit', options={'ri_cache': False})
    mf = RKS(mol, xc=xc, grid=AOGrid.atom_centered(mol, n_radial=12, n_angular=50, with_grad=True)).run()
    field = gaussian_pulse(.02, .1, .08, omega=.4, polarization=(0,0,1))
    rt = RTTDDFT(mf, field=field)
    dm = rt.kick(strength=.02, axis='z')
    # Separate calls deliberately bypass the combined propagation hook.
    expected = [dm]
    energies = [rt.energy(dm)]
    for t in np.arange(4)*.05:
        expected.append(rt.step(expected[-1], t, .05))
        energies.append(rt.energy(expected[-1]))
    counts = dict(xc=0, jk=0)
    build_xc, get_jk = rks.build_xc, rhf.get_jk
    def counted_xc(*args, **kwargs):
        counts['xc'] += 1
        return build_xc(*args, **kwargs)
    def counted_jk(*args, **kwargs):
        counts['jk'] += 1
        return get_jk(*args, **kwargs)
    monkeypatch.setattr(rks, 'build_xc', counted_xc)
    monkeypatch.setattr(rhf, 'get_jk', counted_jk)
    rt.run(dt=.05, nsteps=4, representation="density", dm0=dm)
    assert counts['xc'] == 9  # Two builds per step plus the final energy.
    if xc == 'b3lyp':
        assert counts['jk'] == 9
    np.testing.assert_allclose(rt.dms, expected, atol=1e-12)
    np.testing.assert_allclose(rt.energies, energies, atol=1e-12)
    # A second run must not reuse stale density/field work.
    rt.run(dt=.05, nsteps=4, representation="density", dm0=dm, field=lambda t: -field(t))
    assert np.linalg.norm(rt.dm-expected[-1]) > 1e-6
