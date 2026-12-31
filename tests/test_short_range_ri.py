"""Fixed-geometry short-range exchange checks using PyQED integrals."""
import numpy as np
import pytest

from pyqed.qchem import Molecule, RKS, RTTDDFT, basis
from pyqed.qchem.dft import AOGrid
from pyqed.qchem.dft.xc import has_libxc_backend
from pyqed.qchem.dft.range_separation import ShortRangeExchange, short_range_exchange


def test_erfc_metric_and_triplets_against_scalar_integrals():
    from pyqed.qchem.pbc.ewald import short_range_three_center_eri, short_range_two_center_coulomb

    def shells(origin, angular):
        return [basis.ContractedGaussian(origin=origin, shell=(i,j,l-i-j),
                                         exps=[1.2, .4], coefs=[.3, .8])
                for l in angular for i in range(l, -1, -1) for j in range(l-i, -1, -1)]

    primary = shells([0.,0.,0.], [0,1]) + shells([.6,-.2,.4], [0])
    aux = shells([.1,.4,-.3], [0,1,2])
    omega = .33
    metric, triplets, *_ = basis._compute_native_ri_pair_tensors_cpp(
        tuple(map(basis._basis_signature, primary)), tuple(map(basis._basis_signature, aux)),
        np.zeros((len(primary), len(primary))), 0., workers=2, omega=omega)
    pairs = list(zip(*np.tril_indices(len(primary))))
    expected = [[short_range_two_center_coulomb(a,b,omega) for b in aux] for a in aux]
    np.testing.assert_allclose(metric, expected, atol=2e-12, rtol=2e-12)
    expected = [[short_range_three_center_eri(primary[i],primary[j],a,omega)
                 for i,j in pairs] for a in aux]
    np.testing.assert_allclose(triplets, expected, atol=2e-12, rtol=2e-12)


def molecule(**options):
    return Molecule(atom='Li 0 0 0; H .2 .1 3', unit='bohr', basis='sto-3g').build(
        eri='ri', auxbasis='def2-universal-jkfit',
        options={'short_range_exchange':'ri', 'ri_cache':False, **options})


def test_fit_cache_separates_kernels_and_preserves_complex_exchange(tmp_path):
    mol = molecule(ri_cache=True, ri_cache_dir=str(tmp_path), ri_block_size=3)
    sr = short_range_exchange(mol, .33)
    assert short_range_exchange(mol, .33) is sr
    assert sr.info['kernel_info']['block_count'] > 1
    assert isinstance(sr.factors, basis.PackedRIFactors)
    other = short_range_exchange(mol, .4)
    assert len({sr.info['cache_key'], other.info['cache_key'],
                mol._builtin_build_info['ri']['cache_key']}) == 3
    cached = short_range_exchange(mol, .33)
    assert cached.info['cache_hit']
    np.testing.assert_array_equal(cached.factors.pair_factors, sr.factors.pair_factors)
    rng = np.random.default_rng(52)
    c = rng.normal(size=(mol.nao,2)) + 1j*rng.normal(size=(mol.nao,2))
    dm = c @ c.conj().T / mol.nao
    k = sr.contract(dm)
    np.testing.assert_allclose(k, ShortRangeExchange(mol,.33).contract(dm), atol=1e-3)
    assert np.max(abs(k.imag)) > 1e-3
    assert np.max(abs(k-other.contract(dm))) > 1e-3
    with pytest.raises(NotImplementedError, match='exact'):
        sr.exchange_gradient(dm)


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
@pytest.mark.parametrize('xc,budget', [('cam-b3lyp',0), ('wb97x',1<<20), ('lc-wpbe',1<<20)])
def test_ri_propagation_uses_shared_factors_without_quartets(xc, budget, monkeypatch):
    def no_quartets(*args, **kwargs):
        pytest.fail('Fitted exchange must not build packed four-center integrals')

    monkeypatch.setattr(ShortRangeExchange, '__init__', no_quartets)
    storage = 'packed' if xc == 'lc-wpbe' else 'full'
    mol = molecule(ri_storage=storage)
    grid = AOGrid.atom_centered(mol, n_radial=12, n_angular=50, with_grad=True)
    mf = RKS(mol, xc=xc, grid=grid).run(conv_tol=1e-12)
    assert mf.converged
    factors = mol._short_range_exchange[1].factors
    kick = dict(axis='z', strength=.01)
    rt = RTTDDFT(mf).run(.05, 4, kick=kick, ri_cache_bytes=budget)
    assert rt.short_ri.factors is factors
    assert rt.short_ri.cache_limit == (budget if storage == 'full' else budget//2)
    assert rt.ri_exchange.cache_limit + rt.short_ri.cache_limit == budget
    assert rt.short_ri.cache_bytes + rt.ri_exchange.cache_bytes <= budget
    ref = RTTDDFT(mf).run(.05, 4, kick=kick, representation='density')
    np.testing.assert_allclose(rt.dms, ref.dms, atol=2e-12, rtol=0)
    np.testing.assert_allclose(rt.energies, ref.energies, atol=2e-12, rtol=0)
    if xc == 'cam-b3lyp':
        adaptive = RTTDDFT(mf).run_adaptive(.1, .1, tol=1e-4, kick=kick)
        np.testing.assert_allclose(adaptive.dm, rt.dms[2], atol=2e-12, rtol=0)
        assert adaptive.short_ri.factors is factors
