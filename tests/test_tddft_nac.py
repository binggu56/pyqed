import numpy as np
import pytest

from pyqed.qchem import tddft_nac
from pyqed.qchem.tddft_nac import (
    _TDDFTDerivativeData,
    _TDDFTNAC,
    gpu4pyscf_tda_nac,
    quadratic_response_rhs,
    response_derivative_coupling,
    solve_quadratic_response,
)


def test_tddft_objects_default_to_analytic_nac():
    from pyqed.qchem.tddft import TDA

    mf = type("MF", (), {
        "mol": object(),
        "mo_energy": np.array([-0.5, 0.2]),
        "mo_coeff": np.eye(2),
        "mo_occ": np.array([2.0, 0.0]),
    })()
    td = TDA(mf)
    assert td.nac_method == "pwa"
    with pytest.raises(ValueError, match="Run TDA/TDDFT"):
        td.nac()
    with pytest.raises(ValueError, match="Run TDA/TDDFT"):
        td.grad()
    with pytest.raises(NotImplementedError, match="quadratic"):
        td.nac_method = "quadratic"
    with pytest.raises(ValueError, match="nac_method"):
        td.nac_method = "unknown"
    assert td.nac_method == "pwa"
    with pytest.raises(TypeError):
        td.nac(derivatives=object())


class _TD:
    nocc = nvir = 1
    e = np.array([0.2, 0.5])
    # Deliberately use PySCF's norm-1/2 convention; the evaluator normalises it.
    xy = [(np.array([[2**-0.5]]), None),
          (np.array([[-2**-0.5]]), np.zeros((1, 1)))]
    a = np.array([[[[0.7]]]])
    b = np.array([[[[0.1]]]])


def _data(kernels=False):
    connection = np.zeros((2, 2, 2))
    connection[:, 0, 1] = [0.2, -0.1]
    connection[:, 1, 0] = -connection[:, 0, 1]
    args = {}
    if kernels:
        args = {"fock_kernel": np.zeros((2,) * 4),
                "fock_kernel2": np.zeros((2,) * 6)}
    return _TDDFTDerivativeData(connection, np.array([[[0.3]], [[-0.2]]]),
                               np.array([[[0.1]], [[0.4]]]), **args)


def test_native_evaluator_builds_ground_and_excited_pwa_blocks():
    nac = _TDDFTNAC(_TD(), _data()).matrix()
    assert nac.shape == (3, 3, 2)
    np.testing.assert_allclose(nac + nac.swapaxes(0, 1), 0)
    np.testing.assert_allclose(nac[0, 1], np.sqrt(2) * np.array([0.2, -0.1]))
    # X1=1, X2=-1 after RPA normalisation; Eq. (33)'s dA/gap term.
    np.testing.assert_allclose(nac[1, 2], np.array([-1.0, 2/3]))


def test_public_analytic_entrypoint_builds_derivatives_internally():
    class _MF:
        def _build_tddft_nac_derivative_data(self, *, td, approximation):
            assert approximation == "quadratic"
            return _data(kernels=True)

    nac = tddft_nac.nac(_TD(), mf=_MF(), approximation="quadratic")
    np.testing.assert_allclose(nac[1, 2], np.array([-1.0, 2/3]))


def test_full_xy_contraction_includes_a_and_b_derivatives():
    x1, y1 = np.array([[0.8]]), np.array([[0.2]])
    x2, y2 = np.array([[0.5]]), np.array([[-0.1]])
    da, db = np.array([[[3.0]]]), np.array([[[7.0]]])
    value = response_derivative_coupling(
        x1, y1, x2, y2, 0.2, 0.6, da, db, np.zeros((1, 2, 2)))
    expected = (0.8*3*0.5 + 0.2*3*(-0.1)
                + 0.8*7*(-0.1) + 0.2*7*0.5) / 0.4
    np.testing.assert_allclose(value, expected)


def test_quadratic_response_solver_satisfies_a9():
    a, b = np.array([[2.0]]), np.array([[0.25]])
    rhs = (np.array([[0.3]]), np.array([[-0.2]]))
    x, y = solve_quadratic_response(a, b, 0.4, 0.9, rhs)
    matrix = np.array([[1.5, 0.25], [0.25, 2.5]])
    np.testing.assert_allclose(matrix @ np.r_[x, y], -np.array([0.3, -0.2]))


def test_qra_zero_kernel_reduces_to_pwa():
    pwa = _TDDFTNAC(_TD(), _data(), "pwa").kernel((1, 2))
    qra = _TDDFTNAC(_TD(), _data(kernels=True), "quadratic").kernel((1, 2))
    np.testing.assert_allclose(qra, pwa)
    r, s = quadratic_response_rhs(
        np.ones((1, 1)), np.zeros((1, 1)), -np.ones((1, 1)),
        np.zeros((1, 1)), np.zeros((2,) * 4), np.zeros((2,) * 6))
    np.testing.assert_allclose(r, 0)
    np.testing.assert_allclose(s, 0)


class _Molecule:
    natm = 2


class _BackendSolver:
    def kernel(self, states):
        value = 10 * states[0] + states[1]
        return tuple(np.full((2, 3), value + x) for x in (0.1, 0.2, 0.3, 0.4))


class _GpuTD:
    mol = _Molecule()
    e = np.array([0.2, 0.3])
    xy = [(np.ones((1, 1)), None)] * 2

    def nac_method(self):
        return _BackendSolver()


def test_gpu_backend_is_an_explicit_optional_validator():
    nac = gpu4pyscf_tda_nac(_GpuTD())
    np.testing.assert_allclose(nac[0, 1], 1.4)
    np.testing.assert_allclose(nac[1, 2], 12.4)
    np.testing.assert_allclose(nac + nac.swapaxes(0, 1), 0)


def test_qra_requires_second_order_kernel_data():
    with pytest.raises(ValueError, match="requires"):
        _TDDFTNAC(_TD(), _data(), "quadratic").kernel((1, 2))


def test_response_tracking_uses_y_and_is_invariant_to_orbital_rotations():
    from pyqed.qchem.tddft_nac import _response_overlap, _assign_roots

    mf = type('MF', (), {'mo_occ': np.array([2., 0., 0.])})()
    # Equal X profiles but different Y profiles: ignoring Y loses orthogonality.
    x = np.array([[np.sqrt(2.), 0.]])
    left = type('TD', (), {'_scf': mf, 'xy': [(x, np.array([[1., 0.]])),
                                             (x, np.array([[0., 1.]]))]})()
    right = type('TD', (), {'_scf': mf, 'xy': [(x, np.array([[0., 1.]])),
                                              (-x, np.array([[-1., 0.]]))]})()
    overlap = _response_overlap(left, right, np.eye(3))
    np.testing.assert_allclose(overlap[1:, 1:], [[2., -1.], [1., -2.]])
    # Physical RPA-orthonormal roots with a virtual orbital sign change.
    left.xy = [(np.array([[1., 0.]]), 0), (np.array([[0., 1.]]), 0)]
    right.xy = [(np.array([[0., -1.]]), 0), (np.array([[1., 0.]]), 0)]
    overlap = _response_overlap(left, right, np.diag([1., -1., 1.]))
    order, phase = _assign_roots(overlap)
    np.testing.assert_array_equal(order, [0, 2, 1])
    np.testing.assert_array_equal(phase, [1., -1., -1.])


def test_root_tracking_fails_when_retained_root_is_lost():
    from pyqed.qchem.tddft_nac import _assign_roots
    with pytest.raises(RuntimeError, match='Lost electronic root'):
        _assign_roots(np.diag([1., 0.01, 1.]))


def test_pyscf_owned_response_uses_explicit_reference_path(monkeypatch):
    original = _TD()
    raw = np.array([[0., 1., 2.], [-1., 0., 3.], [-2., -3., 0.]])[..., None]
    mf = type('MF', (), {'mol': type('Mol', (), {'intor': None})()})()
    monkeypatch.setattr(tddft_nac, '_pyscf_pwa_nac', lambda td, nstates: raw[:nstates, :nstates])
    np.testing.assert_array_equal(tddft_nac.nac(original, mf=mf, nstates=2), raw[:2, :2])


@pytest.mark.parametrize('kind', ['gga', 'hybrid', 'solvent', 'embedding', 'rhf'])
def test_pwa_rejects_unsupported_native_cases_without_fallback(kind):
    from types import SimpleNamespace
    mol = SimpleNamespace(topyscf=None, eri_factors=None)
    mf = SimpleNamespace(mol=mol, xc='lda,vwn')
    td = SimpleNamespace(_scf=mf, mol=mol, e=[.2], xy=[(None, None)], nac_method='pwa')
    if kind == 'gga':
        mf.xc = 'pbe'
    elif kind == 'hybrid':
        mf.xc = 'pbe0'
    elif kind == 'solvent':
        td.with_solvent = object()
    elif kind == 'embedding':
        mf._embedding_coords = np.zeros((1, 3))
    elif kind == 'rhf':
        del mf.xc
    with pytest.raises(NotImplementedError):
        tddft_nac.nac(td)


@pytest.mark.parametrize('xc', ['cam-b3lyp', 'lda,vwn'])
def test_scf_and_td_derivatives_share_ground_response(xc, monkeypatch):
    from itertools import permutations
    from pyqed.qchem import Molecule, AOGrid
    from pyqed.qchem._libxc import has_libxc_backend
    from pyqed.qchem.dft import grad

    if xc == 'cam-b3lyp' and not has_libxc_backend():
        pytest.skip('Standalone Libxc required')
    mol = Molecule(atom='O 0 0 0; H .2 1.4 1.1; H -.1 -1.4 1.2',
                   unit='bohr', basis='sto-3g').build(eri='s8')
    mf = mol.RKS(xc, grid=AOGrid.atom_centered(mol, n_radial=24, n_angular=50, with_grad=True))
    mf.max_cycle, mf.damping = 300, .8
    mf.run(conv_tol=1e-11)
    td = mf.TDDFT().run(nstates=2)
    expected = mf._gradient_driver().run(), td.grad(), td.nac()

    def forbidden(*args, **kwargs):
        pytest.fail('Repeated ground-state contraction or AO integral derivative')

    for order in permutations(range(3)):
        mf.run(conv_tol=1e-11)
        td.run(nstates=2)
        calls = mf.grad, td.grad, td.nac
        actual = [None] * 3
        actual[order[0]] = calls[order[0]]()
        with monkeypatch.context() as guard:
            guard.setattr(grad, 'one_electron_derivatives', forbidden)
            guard.setattr(grad, 'one_index_one_electron_derivatives', forbidden)
            guard.setattr(grad._Gradients, 'grad_elec', forbidden)
            guard.setattr(grad._Gradients, 'nuclear', forbidden)
            for i in order[1:]:
                actual[i] = calls[i]()
            for result, reference in zip(actual, expected):
                np.testing.assert_allclose(result, reference, atol=1e-9, rtol=0)
            actual[0].fill(np.nan)
            np.testing.assert_allclose(td.grad(state=0), expected[0], atol=1e-10)
            td.xy[0] = tuple(-a for a in td.xy[0])
            np.testing.assert_allclose(td.nac()[0, 1], -expected[2][0, 1], atol=1e-10)
            np.testing.assert_allclose(mf.grad(atmlst=[2, 0]), expected[0][[2, 0]], atol=1e-10)


@pytest.mark.parametrize('xc,method', [('cam-b3lyp', 'TDDFT'), ('lda,vwn', 'TDA')])
def test_grad_nac_share_one_response_per_solution(xc, method, monkeypatch):
    from pyqed.qchem import Molecule, AOGrid
    from pyqed.qchem._libxc import has_libxc_backend
    from pyqed.qchem.dft import hybrid_response
    from pyqed.qchem.tddft_response import TDDFTResponse

    hybrid = xc == 'cam-b3lyp'
    if hybrid and not has_libxc_backend():
        pytest.skip('Standalone Libxc required')
    mol = Molecule(atom='O 0 0 0; H .2 1.4 1.1; H -.1 -1.4 1.2',
                   unit='bohr', basis='sto-3g').build(eri='s8')
    grid = AOGrid.atom_centered(mol, n_radial=24, n_angular=50, with_grad=True)
    mf = mol.RKS(xc, grid=grid)
    mf.max_cycle, mf.damping = 300, .8
    td = getattr(mf.run(conv_tol=1e-11), method)().run(nstates=2)
    owner, name = (hybrid_response, 'hybrid_response') if hybrid else (TDDFTResponse, 'run')
    solve = getattr(owner, name)
    calls = []

    def tracked(*args, **kwargs):
        calls.append(kwargs.get('with_nac', False))
        return solve(*args, **kwargs)

    monkeypatch.setattr(owner, name, tracked)
    g = td.grad()
    d = td.nac()
    expected = g.copy(), d.copy()
    g.fill(0)
    d.fill(0)
    np.testing.assert_array_equal(td.grad(atmlst=[2, 0, 2]), expected[0][[2, 0, 2]])
    np.testing.assert_array_equal(td.nac(nstates=2), expected[1][:2, :2])
    with pytest.raises(ValueError, match='atmlst'):
        td.grad(atmlst=[-1])
    with pytest.raises(ValueError, match='state'):
        td.grad(state=True)
    assert calls == [True]

    td.run(nstates=2)
    d = td.nac()
    np.testing.assert_allclose(td.grad(), expected[0], atol=1e-9)
    td.grad(state=2)
    td.grad(state=0)
    assert calls == [True, True]
    for amplitude in td.xy[0]:
        if isinstance(amplitude, np.ndarray):
            amplitude *= -1
    np.testing.assert_allclose(td.nac()[0, 1], -d[0, 1], atol=1e-11)
    assert calls == [True, True, True]
    with monkeypatch.context() as guard:
        guard.setattr(td, 'with_solvent', object(), raising=False)
        with pytest.raises(NotImplementedError):
            td.nac()
    td.nac_method = None
    np.testing.assert_array_equal(td.nac(), 0.)
    np.testing.assert_allclose(td.grad(), expected[0], atol=1e-9)
    assert calls[-1] is False
    td.nac_method = 'pwa'
    if hybrid:
        td.nac(nstates=2)
        previous = len(calls)
        np.testing.assert_allclose(td.grad(), expected[0], atol=1e-9)
        assert len(calls) == previous
        td._next_energy = td.e[-1]
        np.testing.assert_allclose(td.grad(), expected[0], atol=1e-9)
        with pytest.raises(RuntimeError, match='Degenerate'):
            td.nac()


@pytest.mark.parametrize('method', ['TDA', 'TDDFT'])
@pytest.mark.parametrize('eri', ['dense', 'cd', 'ri'])
def test_lda_pwa_matches_displaced_orbital_response_without_mirror(method, eri, monkeypatch):
    pytest.importorskip('pyscf')
    from pyqed.qchem import Molecule, RKS
    from pyqed.qchem.tddft import _Gradients

    def no_mirror(*args, **kwargs):
        raise AssertionError('Native PWA must not construct a mirrored response')

    monkeypatch.setattr(_Gradients, '_build_mirror', no_mirror)
    mol = Molecule(atom='O 0 0 0; H .2 1.4 1.1; H -.1 -1.4 1.2',
                   unit='bohr', basis='sto-3g')
    mol.build(eri=eri, auxbasis='cc-pvdz-jkfit', options={'low_rank_tol': 1e-10})
    mf = RKS(mol, xc='lda,vwn')
    mf.max_cycle, mf.damping, mf.conv_tol = 500, .8, 1e-11
    td = getattr(mf.run(), method)().run(nstates=2)
    scanner = td._get_geometry_scanner()
    coords = mol.atom_coords()
    from pyscf.gto import moleintor
    from pyscf.scf import _vhf
    from pyqed.qchem._libcint import CBasis1e
    # Block integral engines as well as mirrored SCF/TDDFT. Root-tracking
    # overlaps used by the finite-difference reference below are separate.
    with monkeypatch.context() as guard:
        guard.setattr(moleintor, 'getints', no_mirror)
        guard.setattr(moleintor, 'getints2c', no_mirror)
        guard.setattr(moleintor, 'getints4c', no_mirror)
        guard.setattr(_vhf, 'direct_mapdm', no_mirror)
        guard.setattr(CBasis1e, '__init__', no_mirror)
        _, gradients, nac = td.evaluate(coords)
        central = scanner.frame['td']
        assert (central.mol.eri_factors is not None) == (eri != 'dense')
        np.testing.assert_allclose(central.nac(), nac, atol=1e-12, rtol=0)
        np.testing.assert_allclose(central._scf._gradient_driver().run().ravel(),
                                   gradients[0], atol=1e-12, rtol=0)
    _check_displaced_pwa(scanner, gradients, nac)


@pytest.mark.parametrize('xc, method, eri', [
    ('B3LYP', 'TDDFT', 's8'), ('B3-LYP', 'TDA', 's8'),
    ('B3LYP5', 'TDDFT', 'cd'), ('HYB_GGA_XC_B3LYP', 'TDDFT', 'ri'),
    ('CAM-B3LYP', 'TDDFT', 's8'), ('camb3lyp', 'TDA', 's8'),
    ('HYB_GGA_XC_CAM_B3LYP', 'TDDFT', 'cd'), ('cam-b3lyp', 'TDDFT', 'ri'),
])
def test_hybrid_pwa(xc, method, eri, monkeypatch):
    _check_hybrid_pwa(xc, method, eri, monkeypatch)


@pytest.mark.parametrize('method', ['TDDFT', 'TDA'])
def test_cam_b3lyp_short_range_ri_pwa(method, monkeypatch):
    from pyqed.qchem.dft.range_separation import ShortRangeExchange

    def no_quartets(*args, **kwargs):
        pytest.fail('Short-range RI must stay fitted at every geometry')

    monkeypatch.setattr(ShortRangeExchange, '__init__', no_quartets)
    _check_hybrid_pwa('cam-b3lyp', method, 'ri', monkeypatch, short_range_exchange='ri')


def _check_hybrid_pwa(xc, method, eri, monkeypatch, **options):
    from pyqed.qchem import Molecule, AOGrid, basis, excited_derivatives
    from pyqed.qchem._libxc import has_libxc_backend
    if not has_libxc_backend():
        pytest.skip('Standalone Libxc required')
    mol = Molecule(atom='O 0 0 0; H .2 1.4 1.1; H -.1 -1.4 1.2',
                   unit='bohr', basis='sto-3g').build(
                       eri=eri, auxbasis='cc-pvdz-jkfit',
                       options={'low_rank_tol': 1e-10, 'ri_cache': False, **options})
    grid = AOGrid.atom_centered(mol, n_radial=24, n_angular=50, with_grad=True)
    mf = mol.RKS(xc, grid=grid)
    mf.max_cycle, mf.conv_tol = 200, 1e-11
    td = getattr(mf.run(), method)().run(nstates=2)
    scanner = td._get_geometry_scanner()
    assert scanner.ks is mf and scanner.td is td

    def forbidden(*args, **kwargs):
        pytest.fail('PWA attempted a displaced, mirrored or dense calculation')

    with monkeypatch.context() as guard:
        guard.setattr(Molecule, 'topyscf', forbidden)
        guard.setattr(basis, 'unpack_eri_s8', forbidden)
        guard.setattr(excited_derivatives, 'displaced_reference', forbidden)
        guard.setattr(scanner, '_overlap_nac', forbidden)
        _, gradients, nac = td.evaluate(mol.atom_coords())
        central = scanner.frame['td']
        assert central.a is None and central.b is None
        assert len(central.xy) == len(central.e) == len(central.solver_info['response_residuals']) == 2
        assert central._next_energy > central.e[-1]
        assert (central.mol.eri_factors is not None) == (eri != 's8')
        guard.setattr(central, '_get_geometry_scanner', forbidden)
        np.testing.assert_allclose(central.nac(), nac, atol=1e-11, rtol=0)
        np.testing.assert_allclose(central._scf._gradient_driver().run().ravel(), gradients[0],
                                   atol=1e-10, rtol=0)
        np.testing.assert_allclose(central.grad(state=2).ravel(), gradients[2],
                                   atol=1e-10, rtol=0)
    _check_displaced_pwa(scanner, gradients, nac)
    if xc in ('B3LYP', 'CAM-B3LYP'):
        # The original solve and the scanner may choose independent root phases.
        order, phase = tddft_nac._assign_roots(tddft_nac._response_overlap(td, central))
        aligned = nac[order][:, order] * phase[:, None, None] * phase[None, :, None]
        with monkeypatch.context() as guard:
            guard.setattr(td, '_get_geometry_scanner', forbidden)
            guard.setattr(mf, 'run', forbidden)
            np.testing.assert_allclose(td.nac(), aligned, atol=1e-7, rtol=0)
        for count in (0, 4, True, 1.5):
            with pytest.raises(ValueError, match='nstates'):
                td.nac(nstates=count)
        np.testing.assert_array_equal(td.nac(nstates=1), np.zeros((1, 1, 9)))
        # Check the omitted oxygen directly and the shared gradient-only path.
        central.nac_method = None
        oxygen = central.grad(state=1, atmlst=[0])
        central.nac_method = 'pwa'
        np.testing.assert_allclose(oxygen.ravel(), gradients[1, :3], atol=1e-11, rtol=0)
        td.nac_method = None
        np.testing.assert_array_equal(td.nac(), np.zeros_like(nac))
        _, forces, zero = td.evaluate(mol.atom_coords())
        np.testing.assert_allclose(forces, gradients, atol=1e-11, rtol=0)
        np.testing.assert_array_equal(zero, 0.)
        with monkeypatch.context() as guard:
            guard.setattr(central, '_next_energy', central.e[-1])
            with pytest.raises(RuntimeError, match='Degenerate'):
                central.nac()
        central.xy[0] = tuple(-2*v for v in central.xy[0])
        signs = np.array([1., -1., 1.])
        np.testing.assert_allclose(central.nac(),
                                   nac*signs[:, None, None]*signs[None, :, None], atol=1e-11)
        np.testing.assert_allclose(central.nac(nstates=2),
                                   -nac[:2, :2], atol=1e-11)
        central.e[1] = central.e[0]
        with pytest.raises(RuntimeError, match='Degenerate'):
            central.nac()


def _check_displaced_pwa(scanner, gradients, nac):
    from pyqed.qchem.tddft_nac import _response_overlap, _assign_roots, _mo_overlap, _xy
    central = scanner.frame['td']
    coords = central.mol.atom_coords()
    method = central.response_method.upper()
    direction = np.array([[.2, -.3, .1], [-.3, .1, .2], [.1, .2, -.3]])
    direction /= np.linalg.norm(direction)
    np.testing.assert_allclose(nac + nac.swapaxes(0, 1), 0, atol=1e-14)
    np.testing.assert_allclose(nac.reshape(3, 3, 3, 3).sum(axis=2), 0, atol=1e-12)
    assert np.max(abs(nac[1, 2])) > 1e-3
    step = 1e-4
    overlaps, mo_overlaps, state_overlaps = [], [], []
    energies = []
    for sign in (1, -1):
        _, ks, displaced = scanner._build_state_point(coords + sign*step*direction)
        mo = _mo_overlap(central._scf, ks)
        score = _response_overlap(central, displaced, mo)
        order, phase = _assign_roots(score)
        overlaps.append(score[:, order]*phase)
        mo_overlaps.append(mo)
        energies.append(scanner._state_energies(ks, displaced)[order])
        if method == 'TDA':
            overlap = scanner._state_overlap_matrix(central._scf, central, ks, displaced, align=False).real
            state_overlaps.append(overlap[:, order]*phase)
    fd = (overlaps[0]-overlaps[1])/(2*step)
    actual = nac @ direction.ravel()
    np.testing.assert_allclose(actual[1, 2], fd[1, 2], atol=3e-6, rtol=0)
    # Independent canonical MO finite difference; only the OV connection
    # enters ground/excited couplings, so intra-subspace gauge is irrelevant.
    no = central.nocc
    for mo in mo_overlaps:
        mo *= np.where(np.diag(mo) < 0, -1., 1.)
    connection = (mo_overlaps[0]-mo_overlaps[1])/(2*step)
    for state in (1, 2):
        x, y = _xy(*central.xy[state-1], no, central.nvir)
        expected = np.sqrt(2)*np.einsum('ai,ia', x-y, connection[:no, no:])
        np.testing.assert_allclose(actual[0, state], expected, atol=3e-6, rtol=0)
    if method == 'TDA':
        determinant_fd = (state_overlaps[0]-state_overlaps[1])/(2*step)
        np.testing.assert_allclose(actual, determinant_fd, atol=3e-6, rtol=0)
    np.testing.assert_allclose(gradients @ direction.ravel(),
                               (energies[0]-energies[1])/(2*step), atol=3e-6, rtol=0)
