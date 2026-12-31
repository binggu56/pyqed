"""Check packed exchange against a small explicit AO contraction."""
import numpy as np
import pytest

from pyqed.qchem import basis


@pytest.mark.parametrize('n, workers', [(1, 1), (7, 1), (19, 3)])
@pytest.mark.parametrize('kind', ['real', 'complex', 'imaginary'])
def test_hermitian_exchange(n, workers, kind, monkeypatch):
    pytest.importorskip('pyqed.qchem._integrals_cpp')
    monkeypatch.setenv('PYQED_QCHEM_CPP_JK', '1')
    monkeypatch.setattr(basis, 'contract_jk_s8', lambda *a, **kw: pytest.fail('unexpected J/K'))
    rng = np.random.default_rng(931)
    pairs = n*(n+1)//2
    packed = rng.normal(size=pairs*(pairs+1)//2)[::-1]
    dm = rng.normal(size=(n,n))
    if kind == 'imaginary':
        dm = 1j*dm
    elif kind == 'complex':
        dm = dm + 1j*rng.normal(size=dm.shape)
    dm = (dm + dm.conj().T)[::-1, ::-1]
    expected = np.einsum('ijkl,jl->ik', basis.unpack_eri_s8(packed, n), dm)
    actual = basis.contract_k_s8(packed, dm, n, workers=workers)
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-13)
    np.testing.assert_array_equal(actual, actual.conj().T)


def test_transition_exchange_preserves_nonhermitian_part(monkeypatch):
    rng = np.random.default_rng(55)
    packed = rng.normal(size=55)
    dm = rng.normal(size=(4,4)) + 1j*rng.normal(size=(4,4))
    monkeypatch.setenv('PYQED_QCHEM_CPP_JK', '1')
    expected = np.einsum('ijkl,jl->ik', basis.unpack_eri_s8(packed, 4), dm)
    np.testing.assert_allclose(basis.contract_k_s8(packed, dm, 4), expected, atol=1e-13)


def test_full_range_complex_jk_uses_hermitian_kernel(monkeypatch):
    kernel = pytest.importorskip('pyqed.qchem._integrals_cpp')
    monkeypatch.setenv('PYQED_QCHEM_CPP_JK', '1')
    monkeypatch.setattr(kernel, 'contract_jk_s8', lambda *a: pytest.fail('split real J/K'))
    n = 18
    rng = np.random.default_rng(43)
    pairs = n*(n+1)//2
    packed = rng.normal(size=pairs*(pairs+1)//2)
    dm = rng.normal(size=(n,n)) + 1j*rng.normal(size=(n,n))
    dm = dm + dm.conj().T
    eri = basis.unpack_eri_s8(packed, n)
    j, k = basis.contract_jk_s8(packed, dm, n, workers=3)
    np.testing.assert_allclose(j, np.einsum('ijkl,lk->ij', eri, dm), atol=2e-12)
    np.testing.assert_allclose(k, np.einsum('ijkl,jl->ik', eri, dm), atol=2e-12)
