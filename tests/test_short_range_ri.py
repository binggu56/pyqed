"""Short-range RI exchange and nuclear response using PyQED integrals."""
import numpy as np
import pytest

from pyqed.qchem import Molecule, RKS, RTTDDFT, basis
from pyqed.qchem.dft import AOGrid
from pyqed.qchem.dft.xc import has_libxc_backend
from pyqed.qchem.dft.range_separation import ShortRangeExchange, short_range_exchange


def test_ri_metric_response_rejects_antisymmetric_roundoff():
    from pyqed.qchem.eri_response import _cholesky_factor_response

    rng = np.random.default_rng(38)
    root = np.diag([1., .3, 1e-4, 1e-4])
    factors = rng.normal(size=(4, 6))
    k = rng.normal(size=(4, 4))
    k = k + k.T
    metric = root @ k @ root.T
    metric[2, 3] += 1e-15
    metric[3, 2] -= 1e-15
    phi, db = _cholesky_factor_response(root, factors, np.zeros_like(factors), metric)
    np.testing.assert_allclose(phi + phi.T, k, atol=1e-12, rtol=0)
    np.testing.assert_allclose(db.T @ factors + factors.T @ db,
                               -factors.T @ k @ factors, atol=1e-12, rtol=0)


@pytest.mark.parametrize('width,workers', [(1, 1), (2, 2), (4, 2), (20, 1)])
def test_tiled_fitted_response_both_ranges(monkeypatch, width, workers):
    from pyqed.qchem.hf import hessian
    from pyqed.qchem.basis import PackedRIFactors

    rng = np.random.default_rng(712)
    no, nv = 4, 9
    n = no + nv
    c = np.linalg.qr(rng.normal(size=(n, n)))[0]
    co, cv = c[:, :no], c[:, no:]
    rows = rng.normal(size=(83, n*(n+1)//2))
    factors = PackedRIFactors(rows, n)
    initial = rng.normal(size=(no*nv, no*nv))
    for coulomb, hybrid in ((True, .65), (False, -.46)):
        def build():
            minus = initial.copy()
            plus = hessian._fitted_orbital_matrix(factors, co, cv, hybrid,
                                                   coulomb=coulomb, minus=minus, workers=workers)
            return plus, minus

        with monkeypatch.context() as guard:
            guard.setattr(hessian, '_ORBITAL_TILE_BYTES',
                          8*(no**2*nv + len(rows)*nv)*width*workers)
            tiled = build()
        with monkeypatch.context() as guard:
            guard.setattr(hessian, '_MO_FACTOR_BYTES', 0)
            streamed = build()
        np.testing.assert_allclose(tiled, streamed, atol=1e-11, rtol=0)


def test_projected_casida_finds_antisymmetric_root():
    """A low antisymmetric combination is invisible to reciprocal gaps alone."""
    from types import SimpleNamespace
    from pyqed.qchem.excited_orbital_response import _GridResponse

    n = 18
    mf = SimpleNamespace(grid=SimpleNamespace(weights=np.ones(2)))
    gap = np.ones((n, 1))
    jk = np.diag(np.r_[1., 2., np.full(n-2, 4.)])
    response = _GridResponse(mf, np.ones((n+1, 1)), np.eye(n+1, n), None, gap, jk)
    v = np.zeros(n)
    v[-2:] = [1., -1.]
    response._xc = lambda x: -1.875 * np.outer(v, v @ x)
    e, x, y, info = response.casida(np.eye(n), 2, 1.e-10, 100)
    np.testing.assert_allclose(e, [.5, 1.], atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(response @ (x+y), (x-y)*e, atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(x-y, (x+y)*e, atol=1.e-10, rtol=0.)
    assert response.casida(-np.eye(n), 2, 1.e-10, 100) is None


def test_orbital_response_condition_guard():
    from pyqed.qchem.excited_orbital_response import _check_orbital_response
    cp = np.eye(128)
    for value in (1., -1., 1e-11):
        cp[0, 0] = value
        _check_orbital_response(cp)
        assert cp[0, 0] == value
    for value in (1e-13, 0.):
        cp[0, 0] = value
        with pytest.raises(ValueError, match='Singular orbital response'):
            _check_orbital_response(cp)
        with pytest.raises(ValueError, match='Singular orbital response'):
            _check_orbital_response([cp[:1, :1], cp[1:, 1:]])


def _ethylene_cam(**options):
    atoms = [(s, (sign*x, y, 0.)) for sign in (-1, 1)
             for s, x, y in [('C', .6675, 0.), ('H', 1.232, .929), ('H', 1.232, -.929)]]
    mol = Molecule(atom=atoms, unit='angstrom', basis='sto-3g', symmetry=True).build(
        eri='ri', auxbasis='def2-universal-jkfit',
        options={'short_range_exchange': 'ri', 'ri_cache': False, **options})
    grid = AOGrid.atom_centered(mol, n_radial=16, n_angular=50, with_grad=True)
    return mol.RKS('cam-b3lyp', grid=grid).run(conv_tol=1e-11)


@pytest.fixture
def symmetric_cam():
    return _ethylene_cam()


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_cam_derivatives_reload_both_fits(tmp_path):
    from pyqed.qchem.tddft_nac import _assign_roots, _response_overlap

    def solve(hit):
        mf = _ethylene_cam(ri_cache=True, ri_cache_dir=str(tmp_path))
        for fit in (mf.mol._builtin_build_info['ri'], short_range_exchange(mf.mol, .33).info):
            assert fit['cache_hit'] == hit
        return mf.TDDFT().run(2, tolerance=1.e-10)

    cold = solve(False)
    reference = cold.nac()
    loaded = solve(True)
    order, phase = _assign_roots(_response_overlap(cold, loaded), min_overlap=.99999)
    np.testing.assert_array_equal(order, [0, 1, 2])
    np.testing.assert_allclose(loaded.nac() * (phase[:, None]*phase)[..., None],
                               reference, atol=2.e-9, rtol=0.)
    for state in range(3):
        np.testing.assert_allclose(loaded.grad(state), cold.grad(state), atol=2.e-11, rtol=0.)


def test_coupled_block_condition_and_refinement():
    from pyqed.qchem.excited_orbital_response import _OrbitalBlocks
    indices = [np.array([i]) for i in range(3)]
    cross = np.zeros((3, 3))
    cross[0, 1] = cross[1, 0] = 1.e-11
    parts = [np.array([[v]]) for v in (1.e-11, 1.e-11, 1.)]
    blocks = _OrbitalBlocks(parts, indices, np.eye(1), np.eye(3), np.zeros((1, 1)), cross)
    # The coupled system is singular even though the three blocks pass separately.
    assert not blocks.factor()
    for part in parts[:2]:
        part.fill(5.e-8)
    assert blocks.factor()
    b = np.array([1., -2., 3.])
    np.testing.assert_allclose(blocks @ blocks.solve(b), b, rtol=0, atol=1.e-13)


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_cam_fitted_parity_solve_and_actions(symmetric_cam, monkeypatch):
    from pyqed.qchem import excited_orbital_response as response
    from pyqed.qchem.dft import curvature
    from pyqed.qchem.hf import hessian

    mf = symmetric_cam
    with monkeypatch.context() as guard:
        guard.setattr(hessian, '_ORBITAL_TILE_BYTES', 1)
        tangents = response.OrbitalTangents(mf, range(6), with_probe=True)
    gap, plus, minus = tangents.probe_blocks
    assert isinstance(plus, response._OrbitalBlocks) and len(plus.parts) > 1
    assert len(minus.parts) == len(plus.parts)
    eo, ev = mf.mo_energy[mf.mo_occ > 0], mf.mo_energy[mf.mo_occ == 0]
    args = (mf, tangents.co, tangents.cv, eo, ev, tangents.hyb, tangents.f,
            tangents.sr, tangents.beta)
    fits = tangents.coulomb, tangents.sr_response
    with monkeypatch.context() as guard:
        guard.setattr(curvature, '_xc_reflection_blocks', lambda *args: None)
        ref, diff = response._orbital_response_pair(*args, fits, True)
    rng = np.random.default_rng(972)
    rhs = rng.normal(size=(gap.size, 4))
    trial = rhs + 1j * rng.normal(size=rhs.shape)
    np.testing.assert_allclose(plus @ trial, ref @ trial, atol=2e-10, rtol=0)
    np.testing.assert_allclose(minus @ trial, diff @ trial, atol=2e-10, rtol=0)
    np.testing.assert_allclose(ref @ plus.solve(rhs), rhs, atol=2e-10, rtol=0)
    np.testing.assert_allclose(ref @ plus.solve(rhs[:, 0]), rhs[:, 0], atol=2e-10, rtol=0)
    u = rng.normal(size=(len(eo), len(eo)))
    u += u.T.copy()
    j, k = tangents.jk(4 * tangents.co @ u @ tangents.co.T)
    np.testing.assert_allclose(plus.metric_response(u), tangents.cv.T @ (j - .5*k) @ tangents.co,
                               atol=2e-10, rtol=0)
    with monkeypatch.context() as guard:
        guard.setattr(response, '_PROBE_BYTES', 0)
        reduced, missing = response._orbital_response_pair(*args, fits, True)
        assert missing is None and reduced.metric is None
        np.testing.assert_allclose(reduced @ trial, ref @ trial, atol=2e-10, rtol=0)
    monkeypatch.setattr(tangents.sr_response, '_ri_mask_invariant', lambda perm: False)
    dense, _ = response._orbital_response_pair(*args, fits, False)
    np.testing.assert_allclose(dense, ref, atol=2e-10, rtol=0)


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
@pytest.mark.parametrize('tda', [False, True])
@pytest.mark.parametrize('metric', [False, True])
def test_cam_projected_induced_response(symmetric_cam, tda, metric, monkeypatch):
    from pyqed.qchem.dft import hybrid_response
    from pyqed.qchem.excited_orbital_response import OrbitalTangents

    mf = symmetric_cam
    c = mf._density_orbitals
    np.testing.assert_array_equal((2*c) @ c.T, mf.dm)
    resp = OrbitalTangents(mf, range(6))
    resp._prepare_ri_directions()
    assert resp._metric_jk is not None
    if not metric:
        resp._metric_jk = None
    rng = np.random.default_rng(445)
    no = resp.co.shape[1]
    x, y = rng.normal(size=(2, 3, no, resp.cv.shape[1])) / no
    if tda:
        y.fill(0.)
    vx, vy = (resp.cv @ v.swapaxes(-1, -2) for v in (x, y))
    density = resp.co @ vx.swapaxes(-1, -2) + vy @ resp.co.T
    args = resp, density, x, y, vx, vy, 18
    fields, differences = hybrid_response._fitted_fields(*args)
    assert differences is not None
    project = hybrid_response._fock_projection(resp, differences, len(x))
    ref = np.stack([2*j - k for j, k in map(resp.jk, density)])
    np.testing.assert_allclose(fields, ref, atol=1e-11, rtol=0)
    monkeypatch.setattr(hybrid_response, '_TRANSITION_BYTES', 0)
    fields, skipped = hybrid_response._fitted_fields(*args)
    assert skipped is None
    np.testing.assert_allclose(fields, ref, atol=1e-11, rtol=0)
    symmetric = .5 * (density + density.swapaxes(1, 2))
    weights = rng.normal(size=(3, 4, len(mf.grid.weights)))
    motion = hybrid_response._transition_motion(resp, symmetric, weights, 18)
    assert resp._grid_motion is not None
    assert resp._hessians is None and mf.grid.ao_hess is None
    reference = hybrid_response._transition_motion(resp, symmetric, weights, 3)
    np.testing.assert_allclose(motion, reference, atol=2e-11, rtol=0)
    for atom, axis in ((0, 0), (1, 1)):
        dc, projected, _, _, _, grid, _ = resp.direction(atom, axis, project=project)
        with monkeypatch.context() as guard:
            guard.setattr(resp, '_grid_motion', None)
            guard.setattr(resp, '_occupied_exchange', False)
            dc_ref, f1, _, _, _, grid_ref, _ = resp.direction(atom, axis)
        np.testing.assert_allclose(grid[1], grid_ref[1], atol=2e-11, rtol=0)
        expected = sum(hybrid_response._pairs(v, v @ f1[no:, no:] - f1[:no, :no] @ v)
                       for v in (x, y))
        np.testing.assert_allclose(dc, dc_ref, atol=2e-11, rtol=0)
        np.testing.assert_allclose(projected, expected, atol=2e-11, rtol=0)


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_cam_xc_reflections_in_rotated_mo_spaces(symmetric_cam, monkeypatch):
    from pyqed.qchem.dft import curvature
    from pyqed.qchem.transition_response import TransitionResponse

    mf = symmetric_cam
    grid = mf.grid
    response = TransitionResponse(mf.TDDFT())
    kernel = response.xc_hessian
    rng = np.random.default_rng(926)
    # Mix different parities in both subspaces, including degenerate partners.
    co, cv = (c @ np.linalg.qr(rng.normal(size=(c.shape[1], c.shape[1])))[0]
              for c in (response.co, response.cv))
    plan = curvature._xc_reflection_blocks(mf.mol, co, cv, grid, kernel)
    assert plan is not None and len(plan[0]) < len(grid.weights) and len(plan[-1]) > 1

    def build():
        matrix = np.zeros((response.gap.size, response.gap.size), order='F')
        curvature._add_orbital_xc(matrix, mf.mol, co, cv, grid, kernel, 113)
        return matrix

    reduced = build()
    with monkeypatch.context() as guard:
        guard.setattr(curvature, '_xc_reflection_blocks', lambda *args: None)
        np.testing.assert_allclose(reduced, build(), atol=1e-10, rtol=0)
    broken = kernel.copy()
    broken[0, 0] *= rng.uniform(.9, 1.1, size=len(grid.weights))
    assert curvature._xc_reflection_blocks(mf.mol, co, cv, grid, broken) is None
    monkeypatch.setattr(grid, 'local_weights', grid.local_weights * rng.random(len(grid.weights)))
    assert curvature._xc_reflection_blocks(mf.mol, co, cv, grid, kernel) is None


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
@pytest.mark.parametrize('tda', [False, True])
def test_cam_initial_ri_blocks(symmetric_cam, tda, monkeypatch):
    from pyqed.qchem import excited_orbital_response as response
    from pyqed.qchem.transition_response import TransitionResponse, _orbital_block_action

    mf = symmetric_cam
    controls = dict(nstates=2, tolerance=1.e-10, using_tda=tda)
    td = mf.TDDFT().run(**controls)
    assert td.a is td.b is None and td._response_blocks is not None
    cached = td._response_blocks
    plus, minus, guess = cached.plus, cached.minus, cached.guess
    assert guess.shape == ((1 if tda else 2)*td.nocc*td.nvir, 3)
    sizes = td.solver_info['response_block_sizes']
    assert len(sizes) > 1 and sum(sizes) == td.nocc*td.nvir
    op = TransitionResponse(td)
    gap = op.gap.reshape(td.nocc, td.nvir).T
    action = _orbital_block_action(gap, plus, minus, tda=tda)
    direct = op.tda if tda else op.rpa
    vectors = np.asarray(td.xy)[:, :1 if tda else 2].reshape(2, -1).T
    norms = np.linalg.norm(direct(vectors) - vectors*td.e, axis=0)
    assert np.all(norms < controls['tolerance'])
    np.testing.assert_allclose(td.solver_info['response_residuals'], norms, atol=1.e-14)
    rng = np.random.default_rng(407)
    trial = rng.normal(size=(len(vectors), 3)) + 1j*rng.normal(size=(len(vectors), 3))
    np.testing.assert_allclose(action(trial), direct(trial), atol=1.e-10, rtol=0)
    dense = mf.TDDFT().run(nstates=2, using_tda=tda, solver='dense')
    np.testing.assert_allclose(td.e, dense.e, atol=1.e-10, rtol=0)
    # The same TD object must revert to streamed actions under a small budget.
    monkeypatch.setattr(response, '_PROBE_BYTES', 0)
    td.run(**controls)
    assert td._response_blocks is None and 'response_block_sizes' not in td.solver_info
    np.testing.assert_allclose(td.e, dense.e, atol=1.e-10, rtol=0)


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
@pytest.mark.parametrize('reuse', [True, False])
def test_cam_full_check_releases_panels(symmetric_cam, monkeypatch, reuse):
    from pyqed.qchem import transition_response as response

    mf = symmetric_cam
    op = response.TransitionResponse(mf.TDDFT())
    if not reuse:
        op._exchange_budget = 0
    budget = op._exchange_budget
    blocks = op._davidson_blocks(mf, 3)
    assert blocks is not None and (op._validation is not None) == reuse
    v = np.random.default_rng(812).normal(size=(2*op.gap.size, 3))
    with monkeypatch.context() as guard:
        if reuse:
            guard.setattr(response, 'mo_pair_factors',
                          lambda *a, **k: pytest.fail('repeated the AO to MO transform'))
        checked = op._check_roots(op.rpa, v)
    assert op._validation is None and not op._exchange_blocks and op._exchange_budget == budget
    np.testing.assert_allclose(checked, op.rpa(v), atol=1.e-12, rtol=0)


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_cam_reject_inaccurate_sectors(symmetric_cam, monkeypatch):
    from pyqed.qchem import excited_orbital_response as response
    from pyqed.qchem.transition_response import TransitionResponse

    mf = symmetric_cam
    original = TransitionResponse._davidson_blocks
    symmetry = mf.mol.symmetry_info

    def shifted(*args):
        plus, minus = original(*args)
        for block in plus.parts:
            block.flat[::len(block)+1] += 1.e-5
        return plus, minus

    monkeypatch.setattr(TransitionResponse, '_davidson_blocks', shifted)
    td = mf.TDDFT().run(nstates=2, tolerance=1.e-10)
    assert td.solver_info['response_blocks_rejected'] and td._response_blocks is None
    assert np.max(td.solver_info['response_residuals']) < 1.e-10
    np.testing.assert_allclose(td.e, mf.TDDFT().run(2, solver='dense').e, atol=1.e-10, rtol=0)
    monkeypatch.setattr(response, '_parity_response',
                        lambda *a, **k: pytest.fail('retried a rejected reduction'))
    assert np.all(np.isfinite(td.nac()))
    assert mf.mol.symmetry_info is symmetry


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_cam_invalid_jk_uses_independent_cpks_check(symmetric_cam, monkeypatch):
    from pyqed.qchem.dft import curvature

    mf = symmetric_cam
    monkeypatch.setattr(mf.mol, 'symmetry_info', None)
    expected = mf.TDDFT().run(2, solver='dense').e
    build = curvature._orbital_jk_matrix

    def shifted(*args):
        block = build(*args)
        block.flat[::len(block)+1] += 1.e-5
        return block

    with monkeypatch.context() as guard:
        guard.setattr(curvature, '_orbital_jk_matrix', shifted)
        td = mf.TDDFT().run(2)
        assert td.solver_info['ri_response_rejected']
        np.testing.assert_allclose(td.e, expected, atol=1.e-9, rtol=0.)
        # No upper probe for this prefix. Checking against the same faulty
        # J/K matrix would let the corrupted CPKS solution through.
        with pytest.raises(RuntimeError, match='CPKS response failed'):
            td.nac(nstates=2)
        assert td._derivative_cache is mf._gradient_cache is None
    assert np.all(np.isfinite(td.nac()))


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_cam_initial_blocks_invalidate(symmetric_cam, monkeypatch):
    from pyqed.qchem import excited_orbital_response as response

    mf = symmetric_cam
    td = mf.TDDFT().run(2, tolerance=1.e-10)
    cached = td._response_blocks
    assert cached is not None
    with monkeypatch.context() as guard:
        guard.setattr(mf, 'mo_energy', mf.mo_energy + np.where(mf.mo_occ == 0, .01, 0.))
        updated = response.OrbitalTangents(mf, range(6), with_probe=True, cached=cached)
        assert updated.probe_guess is None
        assert updated.probe_blocks[1].parts is not cached.plus.parts
    td.run(2, solver='dense')
    assert td._response_blocks is None and 'response_block_sizes' not in td.solver_info


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_cam_rejects_stale_geometry_or_solution(symmetric_cam):
    mf = symmetric_cam
    td = mf.TDDFT().run(2)
    td.grad()
    assert td._derivative_cache is not None
    mf.mo_energy[0] += 1.e-5
    for call in (td.nac, td.grad):
        with pytest.raises(ValueError, match='SCF solution changed'):
            call()
    mf.mo_energy[0] -= 1.e-5
    for obj, key, value in ((mf.grid.weights, 0, 0.123), (mf.mol.hcore, (0, 0), 1.),
                            (mf.mol.builtin_options, 'short_range_exchange', 'exact')):
        before = obj[key]
        obj[key] = value
        for call in (mf.grad, td.nac, td.grad, lambda: mf.TDDFT().run(2)):
            with pytest.raises(ValueError, match='Run RKS again'):
                call()
        obj[key] = before
    mf.run(conv_tol=1.e-11)
    with pytest.raises(ValueError, match='SCF solution changed'):
        td.nac()
    td.run(2)
    coords = mf.mol.atom_coords().copy()
    coords[1, 2] += .012
    mf.mol.set_geom(coords)
    for call in (mf.grad, td.grad, td.nac, td.run):
        with pytest.raises(ValueError, match='Run RKS again'):
            call()


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_cam_failed_runs_clear_old_results(symmetric_cam):
    mf = symmetric_cam
    td = mf.TDDFT()
    for tda in (True, False):
        td.run(2, using_tda=tda)
        with pytest.raises(ValueError, match='nstates'):
            td.run(0, using_tda=tda)
        assert td.e is td.xy is td.nstates is td._response_blocks is None
        for call in (td.nac, td.grad):
            with pytest.raises(ValueError, match='Run TDA/TDDFT'):
                call()
    td.run(2)
    with pytest.raises(ValueError):
        mf.run(conv_tol=-1.)
    assert not mf.converged
    for call in (mf.grad, td.grad, td.nac, td.run):
        with pytest.raises(ValueError, match='Run the RKS'):
            call()


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_cam_ri_derivatives_require_isolated_physical_roots(symmetric_cam, monkeypatch):
    from pyqed.qchem import excited_derivatives, excited_orbital_response

    mf = symmetric_cam
    td = mf.TDDFT().run(2)
    with monkeypatch.context() as guard:
        guard.setattr(td, '_next_energy', td.e[1] - .01)
        with pytest.raises(ValueError, match='ordered'):
            td.nac()
    with monkeypatch.context() as guard:
        guard.setattr(td, 'e', np.array([1.e-8, td.e[1]]))
        with pytest.raises(RuntimeError, match='ground state'):
            td.grad(1, atmlst=[0])
        with pytest.raises(RuntimeError, match='ground state'):
            td.nac()
    with monkeypatch.context() as guard:
        guard.setattr(mf, 'mo_occ', mf.mo_occ[::-1])
        with pytest.raises(ValueError, match='occupied orbitals first'):
            excited_orbital_response.OrbitalTangents(mf, [0])
    # A missing interior root can leave both old excitation energies intact.
    td.e = np.array([.1, .3])

    def expanded(probe, nstates, **kwargs):
        probe.e = np.array([.1, .2, .3])
        return probe

    monkeypatch.setattr(type(td), 'run', expanded)
    with pytest.raises(RuntimeError, match='did not recover'):
        excited_derivatives._check_isolated_roots(td, [0, 1])
    td.xy[0][0][0, 0] = np.nan
    with pytest.raises(ValueError, match='RPA norm'):
        td.nac()


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_cam_gradient_cannot_retry_a_missed_degeneracy(symmetric_cam, monkeypatch):
    td = symmetric_cam.TDDFT().run(2)
    td.e = np.array([.1, .2])
    spectrum = np.array([.1, .1, .2])

    def expanded(probe, *args, **kwargs):
        probe.e = spectrum
        return probe

    monkeypatch.setattr(type(td), '_solve_davidson', expanded)
    with pytest.raises(RuntimeError, match='did not recover'):
        td.grad(1)
    td.e = np.array([.1, .10000011])
    spectrum[1] = .10000006
    with pytest.raises(RuntimeError, match='Degenerate roots'):
        td.grad(1)
    assert td._derivative_cache is None


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_cam_grid_images_match_all_directions(symmetric_cam, monkeypatch):
    from copy import copy
    from pyqed.qchem.dft import curvature, hybrid_response
    from pyqed.qchem import excited_orbital_response as response
    from pyqed.qchem.eri_response import CoulombIntegrals

    mf = symmetric_cam
    grid = mf.grid
    td = mf.TDDFT().run(nstates=2, tolerance=1e-10)
    with monkeypatch.context() as guard:
        guard.setattr(curvature, '_xc_reflection_blocks', lambda *args: None)
        guard.setattr(CoulombIntegrals, '_ri_center_images', lambda self: (None, []))
        guard.setattr(hybrid_response, '_GRID_MOTION_BYTES', 0)
        uncached = copy(td)
        uncached._response_blocks = None
        reference = hybrid_response.hybrid_response(uncached, list(reversed(range(6))), [0, 1], with_nac=True)
    original = hybrid_response._response_images
    seen = []

    def checked(orbitals, density):
        images = original(orbitals, density)
        assert images is not None and len(images[0]) == 2
        seen.append(True)
        with monkeypatch.context() as guard:
            weights = grid.local_weights.copy()
            weights[::17] *= 1.2
            guard.setattr(grid, 'local_weights', weights)
            assert original(orbitals, density) is None
        return images

    monkeypatch.setattr(hybrid_response, '_response_images', checked)
    monkeypatch.setattr(response, '_orbital_response_pair',
                        lambda *args: pytest.fail('rebuilt the initial response blocks'))
    assert td._response_blocks is not None
    nac = td.nac()
    assert td._response_blocks is None
    assert len(seen) == 1
    np.testing.assert_allclose(nac.reshape(3, 3, 6, 3),
                               reference[1].reshape(3, 3, 6, 3)[:, :, ::-1], atol=1e-9, rtol=0)
    for state in (0, 1, 2):
        np.testing.assert_allclose(td.grad(state), reference[0][state, ::-1], atol=1e-9, rtol=0)


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_ri_center_images_match_all_cartesian_slots(symmetric_cam, monkeypatch):
    from pyqed.qchem.eri_response import CoulombIntegrals

    mf = symmetric_cam
    mol = mf.mol
    co = mf.mo_coeff[:, mf.mo_occ > 0]
    for fit in (CoulombIntegrals(mol), short_range_exchange(mol, .33).response()):
        fit._prepare_ri_directions(mol.natom, co, mf.dm)
        mask, images = fit._ri_center_images()
        assert mask.sum() == 2 and images
        args = (*fit._ri_shell_inputs, mol.natom, 0, 3, None, None, None, None, fit._omega)
        reference, metric = basis._integrals_cpp.ri_derivative_columns(*args, True)
        primary, auxiliary, owners, aux = fit._ri_shell_inputs
        np.testing.assert_array_equal(fit._ri_components[0], reference[:, mask[aux]])
        np.testing.assert_array_equal(fit._ri_components[1], metric)
        with pytest.raises(ValueError, match='center selection'):
            basis._integrals_cpp.ri_derivative_columns(*args, True, mask[:-1])
        with pytest.raises(ValueError, match='axis selection'):
            basis._integrals_cpp.ri_derivative_columns(*args, True, mask, 0)
        # Check both slots, including reversals, on *every* reflected atom.
        i, j = basis._ao_pair_indices(len(owners))
        asym = np.random.default_rng(89).random(reference[0].shape) > .3
        for atom in range(mol.natom):
            for axis in range(3):
                rows, da, cols, dp, _ = fit._ri_center_panels(atom, axis)
                a, b = reference[axis], reference[3+axis]
                np.testing.assert_allclose(da, -(a[rows]+b[rows]), atol=1e-11, rtol=0)
                expected = a[:, cols]*(owners[i[cols]] == atom) + b[:, cols]*(owners[j[cols]] == atom)
                np.testing.assert_allclose(dp, expected, atol=1e-11, rtol=0)
                _, screened_a, _, screened_p, _ = fit._ri_center_panels(atom, axis, asym)
                np.testing.assert_array_equal(screened_a, da*asym[rows])
                np.testing.assert_array_equal(screened_p, dp*asym[:, cols])
        # Include the streamed fallback for an axis omitted from the plan.
        active = np.tile([True, False, True], (mol.natom, 1))
        fit._prepare_ri_directions(mol.natom, co, mf.dm, active=active)
        assert fit._ri_components.axes == (0, 2)
        # Include each atom and both in-plane and normal displacements.
        atoms = np.arange(mol.natom)
        for direction in np.eye(3*mol.natom)[3*atoms + atoms % 3].reshape(-1, mol.natom, 3):
            w = fit._ri_derivative(direction)[1]
            with monkeypatch.context() as guard:
                guard.setattr(fit, '_ri_components', None)
                dv, dm = fit._ri_primitive_derivative(direction)
            expected = dv - .5 * dm @ fit._ri_coefficients[0]
            np.testing.assert_allclose(w, expected, atol=1e-11, rtol=0)
        # A different contraction on each center invalidates the atom images.
        altered = list(auxiliary)
        altered[3] = auxiliary[3] * (1 + aux[:, None])
        with monkeypatch.context() as guard:
            guard.setattr(fit, '_ri_shell_inputs', (primary, altered, owners, aux))
            assert fit._ri_center_images() == (None, [])


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_paired_spherical_derivatives_match_independent_cartesian_fits(symmetric_cam, monkeypatch):
    from pyqed.qchem.eri_response import CoulombIntegrals

    mf = symmetric_cam
    mol = mf.mol
    args = mol.natom, mf.mo_coeff[:, mf.mo_occ > 0], mf.dm
    full, sr = CoulombIntegrals(mol), short_range_exchange(mol, .33).response()
    active = np.zeros((mol.natom, 3), bool)
    active[[0, 3, 5], [0, 2, 0]] = True
    full._prepare_ri_directions(*args, active=active, short_range=sr)
    trial = np.random.default_rng(978).normal(size=mf.dm.shape)
    for fit, ref in ((full, CoulombIntegrals(mol)), (sr, short_range_exchange(mol, .33).response())):
        ref._prepare_ri_directions(*args)
        assert fit._ri_components.spherical and not ref._ri_components.spherical
        assert set(fit._ri_metric_products) == set(np.flatnonzero(active))
        for coord in (0, 11, 15, 7):
            direction = np.eye(active.size)[coord].reshape(active.shape)
            actual, expected = fit.derivative(direction), ref.derivative(direction)
            for d in (mf.dm, trial):
                np.testing.assert_allclose(actual.j(d), expected.j(d), atol=1e-10, rtol=0)
                np.testing.assert_allclose(actual.k(d), expected.k(d), atol=1e-10, rtol=0)
    # One asymmetric destination mask prevents projection for the pair.
    monkeypatch.setattr(sr, '_ri_mask_invariant', lambda perm: False)
    full._prepare_ri_directions(*args, active=active, short_range=sr)
    for fit in (full, sr):
        assert not fit._ri_components.spherical and not fit._ri_metric_products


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


def molecule(z=3., **options):
    return Molecule(atom=f'Li 0 0 0; H .2 .1 {z}', unit='bohr', basis='sto-3g').build(
        eri='ri', auxbasis='def2-universal-jkfit',
        options={'short_range_exchange':'ri', 'ri_cache':False, **options})


def test_grid_motion_hessian_matches_general_derivatives():
    from pyqed.qchem.dft.grid import _HESS_ORDERS

    grid = pytest.importorskip('pyqed.qchem._gaussian_grid')
    rng = np.random.default_rng(830)
    coords = np.vstack((np.zeros(3), np.eye(3), rng.normal(size=(251, 3))))
    powers = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [1, 1, 0], [1, 1, 1], [2, 0, 1]])
    weights = rng.normal(size=(len(powers), 4))
    args = coords, np.zeros(3), np.array([.08, .4, 1.5, 35.]), weights, powers
    orders = [v for _, v in _HESS_ORDERS]
    expected = grid.derivatives(*args, [(0, 0, 0), *orders], 1)[1:]
    np.testing.assert_allclose(grid.derivatives(*args, orders, 2), expected, atol=2.e-13, rtol=2.e-13)


def test_grid_motion_occupied_columns_match_dense_densities():
    from types import SimpleNamespace
    from pyqed.qchem.basis_derivatives import _ao_atom_indices
    from pyqed.qchem.dft.hybrid_response import _transition_motion

    mol = Molecule(atom='H .1 0 .2; H .3 -.1 1.5', unit='bohr', basis='def2-svp').build(eri='none')
    grid = AOGrid.atom_centered(mol, n_radial=12, n_angular=26, with_grad=True)
    rng = np.random.default_rng(117)
    co, saved, a, b = rng.normal(size=(4, mol.nao, 1)) / mol.nao
    dm = (2*saved) @ saved.T
    mf = SimpleNamespace(mol=mol, dm=dm, grid=grid)
    fields = rng.normal(size=(2, 4, grid.ngrids))
    orb = SimpleNamespace(mf=mf, co=co, owners=_ao_atom_indices(mol), ao_dm=grid.ao @ dm,
                          _hessians=None, wv=fields[0], coulomb=SimpleNamespace())
    columns = np.stack((a, b))
    density = .5*(co @ columns.swapaxes(1, 2) + columns @ co.T)
    kwargs = dict(adjoints=(fields, rng.normal(size=(2, grid.ngrids))))
    expected = _transition_motion(orb, density, fields, 6, **kwargs)
    orb.coulomb._ri_density_orbitals = saved
    result = _transition_motion(orb, density, fields, 6, columns=columns, **kwargs)
    for actual, ref in zip(result, expected):
        np.testing.assert_allclose(actual, ref, atol=1.e-12, rtol=0.)


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
@pytest.mark.parametrize('moving', [False, True])
def test_occupied_grid_motion_matches_directional_grid(moving):
    from pyqed.qchem.dft.hybrid_response import _transition_motion
    from pyqed.qchem.excited_orbital_response import OrbitalTangents

    mol = molecule()
    grid = AOGrid.atom_centered(mol, n_radial=16, n_angular=50, with_grad=True)
    p = np.random.default_rng(58).permutation(grid.ngrids)
    shuffled = AOGrid(grid.ao[p], grid.weights[p], grid.coords[p], grid.ao_grad[:, p],
                      owners=grid.owners[p] if moving else None, moves_with_atoms=moving,
                      local_weights=grid.local_weights[p] if moving else None)
    mf = mol.RKS('cam-b3lyp', grid=shuffled).run(conv_tol=1e-11)
    resp = OrbitalTangents(mf, range(2))
    resp._prepare_ri_directions()
    ref = resp.direction(0, 1)
    _transition_motion(resp, mf.dm[None], resp.v[None], 6)
    actual = resp.direction(0, 1)
    assert resp._occupied_grid is not None
    for a, b in [(actual[0], ref[0]), (actual[1], ref[1]), (actual[5][1], ref[5][1])]:
        np.testing.assert_allclose(a, b, atol=1e-11, rtol=0)


@pytest.mark.parametrize('solver,tol,screen', [('cholesky', 1e-10, 0.), ('eigh', .01, 0.),
                                               ('cholesky', 1e-10, .1)])
def test_short_range_ri_exchange_gradient(solver, tol, screen):
    """Differentiate the fitted exchange energy at fixed AO density."""
    options = dict(ri_metric_solver=solver, ri_metric_tol=tol, ri_screen_tol=screen)
    mol = molecule(**options)
    c = np.random.default_rng(31).normal(size=(mol.nao, 2))
    dm = c @ c.T / mol.nao
    sr = short_range_exchange(mol, .33)
    gradient = sr.exchange_gradient(dm)
    if screen:
        assert sr.info['three_center_screened'] > 0
    if solver == 'eigh':
        assert sr.info['metric_rank'] < sr.info['auxiliary_nao']

    step = 1e-4
    plus, minus = (short_range_exchange(molecule(3. + sign*step, **options), .33)
                   for sign in (1, -1))
    expected = np.trace(dm @ (plus.contract(dm) - minus.contract(dm))) / (2*step)
    np.testing.assert_allclose(gradient[1, 2], expected, atol=2e-8, rtol=0)
    np.testing.assert_allclose(gradient.sum(axis=0), 0., atol=2e-10)

    # Off-diagonal PWA contractions require both factor orders for a nonsymmetric D.
    transition = np.outer(c[:, 0], c[:, 1]) / mol.nao
    derivative = sr.response().derivative([[0, 0, 0], [0, 0, 1]])
    reference = (plus.contract(transition) - minus.contract(transition)) / (2*step)
    np.testing.assert_allclose(derivative.k(transition), reference, atol=2e-8, rtol=0)


@pytest.mark.parametrize('solver,tol', [('cholesky', 1e-10), ('eigh', .01)])
def test_ri_axes_share_one_shell_pass_per_fit(monkeypatch, solver, tol):
    from pyqed.qchem import eri_response

    mol = molecule(ri_metric_solver=solver, ri_metric_tol=tol, ri_screen_tol=.1)
    sr = short_range_exchange(mol, .33)
    rng = np.random.default_rng(10)
    dm = rng.normal(size=(mol.nao, mol.nao)) + 1j * rng.normal(size=(mol.nao, mol.nao))
    axes = np.eye(6)[3:].reshape(3, 2, 3)
    calls = []
    columns = basis._integrals_cpp.ri_derivative_columns

    def record(*args):
        calls.append((args[-1], args[5], args[6]))
        return columns(*args)

    monkeypatch.setattr(basis._integrals_cpp, 'ri_derivative_columns', record)

    def actions():
        return np.array([[fit.derivative(axis).k(dm) for axis in axes]
                         for fit in (eri_response.CoulombIntegrals(mol), sr.response())])

    batched = actions()
    assert calls == [(0., 3, 3), (.33, 3, 3)]
    calls.clear()
    monkeypatch.setattr(eri_response, '_RI_COLUMN_BYTES', 0)
    np.testing.assert_allclose(actions(), batched, atol=1e-12, rtol=0)
    assert calls == [(omega, coord, 1) for omega in (0., .33) for coord in range(3, 6)]


@pytest.mark.parametrize('solver,tol', [('cholesky', 1e-10), ('eigh', .01)])
def test_multicenter_response_matches_streamed_fits(monkeypatch, solver, tol):
    from pyqed.qchem import eri_response

    mol = Molecule(atom='O .1 .2 0; H .2 1.4 1.1; H -.1 -1.4 1.2',
                   unit='bohr', basis='def2-svp').build(
        eri='ri', auxbasis='def2-universal-jfit',
        options={'short_range_exchange': 'ri', 'ri_metric_solver': solver,
                 'ri_metric_tol': tol, 'ri_screen_tol': .1, 'ri_cache': False})
    rng = np.random.default_rng(75)
    co, change = rng.normal(size=(2, mol.nao, 3)) / mol.nao
    # The final canonical orbitals need not reproduce the stored density.
    dm = change @ change.T
    ddm = 2 * (change @ co.T + co @ change.T)
    transitions = rng.normal(size=(2, mol.nao, mol.nao)) / mol.nao
    direction = rng.normal(size=(mol.natom, 3))
    for sr in (None, short_range_exchange(mol, .33)):
        fit = eri_response.CoulombIntegrals(mol, ri_fit=sr)
        fit._prepare_ri_directions(mol.natom, co, dm)
        assert fit._ri_components is not None
        assert (fit._ri_coefficients is not None) == (solver == 'cholesky')
        with monkeypatch.context() as guard:
            guard.setattr(eri_response, '_RI_COLUMN_BYTES', 0)
            ref = eri_response.CoulombIntegrals(mol, ri_fit=sr)
            ref._prepare_ri_directions(mol.natom, co, dm)
            assert ref._ri_components is None and ref._ri_coefficients is None
            expected = ref.derivative(direction)
        derivative = fit.derivative(direction)
        np.testing.assert_allclose(derivative.j(dm), expected.j(dm), atol=2e-11, rtol=0)
        if solver == 'cholesky':
            np.testing.assert_allclose(fit._exchange_response(derivative=derivative),
                                       expected.k(dm), atol=2e-11, rtol=0)
            np.testing.assert_allclose(fit._exchange_response(change), ref.k(ddm), atol=2e-11, rtol=0)
        weights = fit._ri_transition_weights(transitions, 0., 1.)
        fields = [expected.k(d) for d in transitions]
        pairs = np.einsum('ipq,jpq->ij', transitions, fields)
        np.testing.assert_allclose(derivative._project_ri_derivative(weights),
                                   pairs[np.tril_indices(2)], atol=2e-11, rtol=0)
        # Single-center displacements exercise the compact derivative on
        # both large and small centers, including pairs local to that atom.
        for coord in (0, 4):
            unit = np.eye(3*mol.natom)[coord]
            derivative = fit.derivative(unit)
            expected = ref.derivative(unit)
            np.testing.assert_allclose(derivative.j(transitions[0]), expected.j(transitions[0]),
                                       atol=2e-11, rtol=0)
            if solver == 'cholesky':
                np.testing.assert_allclose(fit._exchange_response(derivative=derivative),
                                           expected.k(dm), atol=2e-11, rtol=0)
            fields = np.array([expected.k(d) for d in transitions])
            pairs = np.einsum('ipq,jpq->ij', transitions, fields)
            np.testing.assert_allclose(derivative._project_ri_derivative(weights),
                                       pairs[np.tril_indices(2)], atol=2e-11, rtol=0)
            if solver == 'cholesky':
                assert not derivative._terms
            # Without cached transition weights the general K path must
            # materialize both orientations, including nonsymmetric input.
            np.testing.assert_allclose(derivative.k(transitions[0]), fields[0], atol=2e-11, rtol=0)


def test_ri_mask_equivalence_requires_the_same_bits():
    from pyqed.qchem.eri_response import CoulombIntegrals
    perm = np.array([1, 0])
    # Two rows per center and three packed AO pairs. All rows have equal counts.
    for last, invariant in (([0, 0, 1], True), ([0, 1, 0], False)):
        fit = CoulombIntegrals()
        fit._ri_shell_inputs = (None, None, np.arange(2), np.repeat(np.arange(2), 2))
        fit._ri_pair_mask = np.asarray([[1, 0, 0], [1, 0, 0], [0, 0, 1], last], dtype=bool)
        assert fit._ri_mask_invariant(perm) == invariant


@pytest.mark.parametrize('moving', [[0], [1, 2, 3], [4, 5], [0, 2, 5]])
def test_moving_exchange_strip_reconstructs_both_orientations(moving):
    from pyqed.qchem.eri_response import _ri_primary_strip

    n = 6
    i, j = np.tril_indices(n)
    cols = np.flatnonzero(np.isin(i, moving) | np.isin(j, moving))
    dp = np.random.default_rng(57).normal(size=(7, len(cols)))
    expected = np.zeros((7, n, n))
    expected[:, i[cols], j[cols]] = expected[:, j[cols], i[cols]] = dp
    actual = np.zeros_like(expected)
    actual[:, moving, :] = _ri_primary_strip(dp, cols, np.array(moving), n)
    np.testing.assert_array_equal(actual + actual.swapaxes(1, 2), expected)


def test_explicit_exchange_uses_saved_scf_density():
    from pyqed.qchem.eri_response import CoulombIntegrals
    mol = Molecule(atom='O 0 0 0; H 0 1.4 1.1; H 0 -1.4 1.2',
                   unit='bohr', basis='def2-svp').build(
        eri='ri', auxbasis='def2-universal-jfit',
        options={'short_range_exchange': 'ri', 'ri_cache': False})
    rng = np.random.default_rng(201)
    occupied, saved = rng.normal(size=(2, mol.nao, 5)) / mol.nao
    dm = (2*saved) @ saved.T
    for sr in (None, short_range_exchange(mol, .33)):
        for c in (saved, occupied):
            fit = CoulombIntegrals(mol, ri_fit=sr)
            fit._prepare_ri_directions(3, occupied, dm, c)
            assert (fit._ri_density_orbitals is not None) == (c is saved)
            for direction in (np.eye(9)[1], np.eye(9)[5], rng.normal(size=9)):
                derivative = fit.derivative(direction)
                value = fit._exchange_response(derivative=derivative)
                np.testing.assert_allclose(value, derivative.k(dm), atol=2e-11, rtol=0)


@pytest.mark.parametrize('solver,tol', [('cholesky', 1e-10), ('eigh', .01)])
def test_projected_derivative_matches_nonsymmetric_transition_fields(monkeypatch, solver, tol):
    from types import SimpleNamespace
    from pyqed.qchem.dft import hybrid_response
    from pyqed.qchem.eri_response import CoulombIntegrals

    mol = molecule(ri_metric_solver=solver, ri_metric_tol=tol, ri_screen_tol=.1)
    full = CoulombIntegrals(mol)
    short = short_range_exchange(mol, .33).response()
    orbital = SimpleNamespace(coulomb=full, sr_response=short, hyb=.65, beta=.46, atoms=[0, 1])
    rng = np.random.default_rng(32)
    densities = rng.normal(size=(3, mol.nao, mol.nao)) / mol.nao
    weights = hybrid_response._transition_weights(orbital, densities)
    for fit, w, j, k in ((full, weights[0], 2., -.65), (short, weights[1], 0., .46)):
        for axis in np.eye(6)[:3]:
            derivative = fit.derivative(axis)
            fields = [j * derivative.j(d) + k * derivative.k(d) for d in densities]
            ref = np.einsum('ipq,jpq->ij', densities, fields)
            np.testing.assert_allclose(derivative._project_ri_derivative(w),
                                       ref[np.tril_indices(3)], atol=2e-12, rtol=0)
    monkeypatch.setattr(hybrid_response, '_TRANSITION_BYTES', 0)
    assert hybrid_response._transition_weights(orbital, densities) is None


@pytest.mark.parametrize('tda', [False, True])
def test_factored_transition_weights_and_fallback(tda, monkeypatch):
    from importlib import import_module
    from types import SimpleNamespace
    from pyqed.qchem.eri_response import CoulombIntegrals
    from pyqed.qchem.dft.hybrid_response import _transition_weights

    ao2mo = import_module('pyqed.qchem.ao2mo')
    rng = np.random.default_rng(83)
    nao, no, n = 17, 4, 3
    co = rng.normal(size=(nao, no))
    vx, vy = rng.normal(size=(2, n, nao, no))
    if tda:
        vy.fill(0.)
    dm = co @ vx.swapaxes(1, 2) + vy @ co.T
    full, short = CoulombIntegrals(), CoulombIntegrals()
    for fit, rank in ((full, 23), (short, 16)):
        q = rng.normal(size=(rank, nao, nao)) / nao
        fit._ri_coefficients = None, q + q.swapaxes(1, 2)
        fit._ri_info = {'auxiliary_nao': rank}
    resp = SimpleNamespace(co=co, coulomb=full, sr_response=short, hyb=.65, beta=.46,
                           atoms=[0, 1, 2])
    ref = _transition_weights(resp, dm)
    columns = np.concatenate((np.broadcast_to(co, vx.shape), vx, vy), axis=2)
    for engine in (ao2mo._ao2mo, None):
        monkeypatch.setattr(ao2mo, '_ao2mo', engine)
        for actual, expected in zip(_transition_weights(resp, dm, vx, vy), ref):
            np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=1e-12)
        for fit, j, k, expected in ((full, 2., -.65, ref[0]), (short, 0., .46, ref[1])):
            sl = slice(3, 11)
            partial = fit._ri_transition_weights(dm, j, k, columns, auxiliary=sl)
            tiled = expected.reshape(len(expected), -1, nao*(nao+1)//2)[:, sl]
            np.testing.assert_allclose(partial, tiled.reshape(partial.shape), atol=2e-12, rtol=1e-12)
        if engine is not None:
            actual = engine.transition_pair_weights(short._ri_coefficients[1], columns, .46)
            np.testing.assert_allclose(actual.reshape(ref[1].shape), ref[1], atol=2e-12, rtol=1e-12)
    assert _transition_weights(resp, dm, vx, vy, directions=n) is None
    resp.atoms = [0]
    assert _transition_weights(resp, dm, vx, vy) is None


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
@pytest.mark.parametrize('symmetry', [True, False])
def test_cam_ri_transition_batches(symmetric_cam, symmetry, monkeypatch):
    from pyqed.qchem.dft import hybrid_response as response
    from pyqed.qchem.eri_response import CoulombIntegrals

    mf = symmetric_cam
    if not symmetry:
        monkeypatch.setattr(mf.mol, 'symmetry_info', None)
    td = mf.TDDFT().run(3, tolerance=1.e-10)
    n = mf.mol.nao
    rank = mf.mol._builtin_build_info['ri']['auxiliary_nao']
    row = 8 * 6 * (n*(n+1)//2)
    # Use the full nonsymmetric transition fields as the reference.
    monkeypatch.setattr(response, '_TRANSITION_BYTES', 0)
    expected = td.nac()
    gradients = np.stack([td.grad(k) for k in range(4)])
    original = CoulombIntegrals._ri_transition_weights
    sizes = []

    def measure(*args, **kwargs):
        weights = original(*args, **kwargs)
        sizes.append(weights.nbytes)
        return weights

    monkeypatch.setattr(CoulombIntegrals, '_ri_transition_weights', measure)
    # Both fits at once, one fit at a time, then uneven panels for both.
    for rows, batches in ((2*rank, 2), (rank, 2), (rank//2+3, 4)):
        sizes.clear()
        monkeypatch.setattr(response, '_TRANSITION_BYTES', rows*row)
        td._derivative_cache = None
        np.testing.assert_allclose(td.nac(), expected, atol=2.e-9, rtol=0.)
        np.testing.assert_allclose([td.grad(k) for k in range(4)], gradients, atol=2.e-11, rtol=0.)
        assert len(sizes) == batches and max(sizes) <= rows*row
        assert sum(sizes) == 2*rank*row


def test_transition_weight_dimensions():
    engine = pytest.importorskip('pyqed.qchem._ao2mo')
    factors = np.ones((3, 4, 4))
    columns = np.ones((2, 4, 3))
    for bad in (factors[0], factors[:, :2], factors[:, :, ::-1]):
        with pytest.raises(ValueError):
            engine.transition_pair_weights(bad, columns, .5)
    with pytest.raises(ValueError):
        engine.transition_pair_weights(factors, np.ones((2, 4, 5)), .5)
    with pytest.raises(ValueError):
        engine.transition_pair_weights(factors, columns, .5, np.ones((2, 10)), np.ones((2, 2)))


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_cam_trial_blocks_match_ao_exchange(monkeypatch):
    from types import SimpleNamespace
    from pyqed.qchem.dft.curvature import _orbital_response_matrix
    from pyqed.qchem.transition_response import _orbital_block_action
    from pyqed.qchem.transition_response import TransitionResponse

    mol = molecule()
    grid = AOGrid.atom_centered(mol, n_radial=12, n_angular=50, with_grad=True)
    mf = RKS(mol, xc='cam-b3lyp', grid=grid).run(conv_tol=1e-12)
    response = TransitionResponse(mf.TDDFT())
    rng = np.random.default_rng(42)
    shape = (2 * response.gap.size, 3)
    trial = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    fit = response.short_range
    # Exercise the scalar AO contraction with the same erfc factors.
    response.short_range = SimpleNamespace(factors=None, contract=fit.contract)
    a, b = response.kernels(np.eye(response.gap.size))
    a += np.diag(response.gap)
    expected = np.block([[a, b], [-b, -a]]) @ trial
    response.short_range = fit
    monkeypatch.setattr(fit, 'contract', lambda dm: pytest.fail('per-vector AO exchange'))
    np.testing.assert_allclose(response.rpa(trial), expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(response.rpa(trial.real.astype(complex)), expected.real,
                               atol=1e-12, rtol=0)
    # A narrow Davidson block on a grid too large for pair storage.
    response.gga_blocks = None
    with monkeypatch.context() as guard:
        guard.setattr(response, '_gga_pairs', lambda s: pytest.fail('rebuilt GGA pairs'))
        np.testing.assert_allclose(response.rpa(trial[:, :1]), expected[:, :1], atol=1e-12, rtol=0)
    # CPKS uses the same A+B action with the occupied index varying fastest.
    order = np.arange(response.gap.size).reshape(response.no, response.nv).T.ravel()
    gap = response.gap[order].reshape(response.nv, response.no)
    minus = np.empty_like(a)
    matrix = _orbital_response_matrix(mol, response.co, response.cv, gap, response.exchange,
                                      grid, response.xc_hessian, 512, sr=fit, beta=response.beta,
                                      minus=minus)
    np.testing.assert_allclose(matrix, (a + b)[np.ix_(order, order)], atol=1e-12, rtol=0)
    np.testing.assert_allclose(minus, (a - b)[np.ix_(order, order)], atol=1e-12, rtol=0)
    rpa = _orbital_block_action(gap, matrix, minus, tda=False)
    tda = _orbital_block_action(gap, matrix, minus, tda=True)
    np.testing.assert_allclose(rpa(trial), expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(tda(trial[:len(a)]), a @ trial[:len(a)], atol=1e-12, rtol=0)
    blocks = response._davidson_jk(mf)
    for tda, v, target in ((False, trial, expected), (True, trial[:len(a)], a @ trial[:len(a)])):
        action = _orbital_block_action(gap, *blocks, tda=tda, grid=response._grid_action)
        np.testing.assert_allclose(action(v), target, atol=1e-12, rtol=0)
    response._exchange_budget = sum(block.nbytes for block in blocks) - 1
    assert response._davidson_jk(mf) is None


@pytest.fixture
def asymmetric_cam():
    mol = Molecule(atom='O 0 0 0; H .2 1.4 1.1; H -.1 -1.4 1.2',
                   unit='bohr', basis='sto-3g').build(
        eri='ri', auxbasis='cc-pvdz-jkfit',
        options={'short_range_exchange': 'ri', 'ri_cache': False})
    grid = AOGrid.atom_centered(mol, n_radial=24, n_angular=50, with_grad=True)
    return RKS(mol, xc='cam-b3lyp', grid=grid)


@pytest.fixture
def cam_c1(monkeypatch):
    from pyqed.qchem import excited_orbital_response as response

    if not has_libxc_backend():
        pytest.skip('Standalone Libxc required')
    # Twelve independent directions make a two-root adjoint solve worthwhile.
    mol = Molecule(atom='C 0 0 0; H 1.4 1.1 1.2; H -1.2 -1.2 1.3; '
                        'H 1.2 -1.3 -1.4; H -1.15 1.15 -1.26',
                   unit='bohr', basis='sto-3g', symmetry=True).build(
        eri='ri', auxbasis='cc-pvdz-jkfit',
        options={'short_range_exchange': 'ri', 'ri_cache': False})
    assert mol.groupname == 'C1'
    grid = AOGrid.atom_centered(mol, n_radial=24, n_angular=50, with_grad=True)
    monkeypatch.setattr(response, '_ITERATIVE_MIN_VO', 0)
    return RKS(mol, xc='cam-b3lyp', grid=grid).run(conv_tol=1.e-11, conv_tol_grad=2.e-12)


@pytest.mark.parametrize('roots,first', [(1, 'grad'), (2, 'nac')])
def test_cam_c1_adjoint_matches_forward(cam_c1, monkeypatch, roots, first):
    from copy import copy
    from pyqed.qchem import excited_orbital_response as response
    from pyqed.qchem.dft import curvature

    mf = cam_c1
    td = mf.TDDFT().run(roots, tolerance=1.e-11)
    dense = mf.TDDFT().run(roots+1, solver='dense')
    np.testing.assert_allclose(np.r_[td.e, td._next_energy], dense.e, rtol=0., atol=1.e-10)
    assert len(td.xy) == roots and td.nstates == roots + 1
    info = td.solver_info
    assert info['casida'] and info['locked_roots'] == roots
    assert info['neighbor_residual'] <= 1.e-11
    assert len(info['response_residuals']) == roots
    assert max(info['response_residuals']) <= 1.e-11
    assert td._response_blocks.factor is not None
    ref = copy(td)
    ref.solver_info = info.copy()

    def gradients(model):
        return np.stack([mf.grad()] + [model.grad(state=i+1) for i in range(roots)])

    def repeated(*args, **kwargs):
        pytest.fail('repeated Davidson, J/K or dense CPKS build')

    with monkeypatch.context() as guard:
        guard.setattr(curvature, '_orbital_jk_matrix', repeated)
        guard.setattr(response, '_orbital_response_matrix', repeated)
        guard.setattr(response, 'cho_factor', repeated)
        guard.setattr(type(td), '_solve_davidson', repeated)
        guard.setattr(response._GridResponse, 'casida', repeated)
        getattr(td, first)()
        result = info['derivatives']
        assert result['cpks'] == 'adjoint' and result['directions'] == 12
        assert result['max_cpks_residual'] <= 1.e-9
        assert td._response_blocks is None and mf._gradient_cache is not None
        guard.setattr(response._GridResponse, 'solve', repeated)
        g, d = gradients(td), td.nac()

    # Use identical orbitals, phases and amplitudes in both differentiations.
    mf._gradient_cache = None
    monkeypatch.setattr(response, '_ITERATIVE_MIN_VO', 1000)
    np.testing.assert_allclose(d, ref.nac(), atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(g, gradients(ref), atol=1.e-10, rtol=0.)
    assert ref.solver_info['derivatives']['cpks'] == 'forward'


def test_cam_c1_ground_adjoint_refinement(cam_c1, monkeypatch):
    from pyqed.qchem import excited_orbital_response as response
    from pyqed.qchem.dft import hybrid_response as hybrid

    solve = response._GridResponse.solve
    adjoints = hybrid._pair_adjoints
    widths = []

    def record(op, rhs, initial):
        widths.append((len(rhs), initial is not None))
        return solve(op, rhs, initial)

    def perturb_guess(pairs, differences):
        energy = pairs.energies
        pairs.energies = 1.01*energy
        try:
            return adjoints(pairs, differences)
        finally:
            pairs.energies = energy

    monkeypatch.setattr(response._GridResponse, 'solve', record)
    ref = cam_c1.TDDFT().run(2, tolerance=1.e-11).nac()
    cam_c1._gradient_cache = None
    monkeypatch.setattr(hybrid, '_pair_adjoints', perturb_guess)
    actual = cam_c1.TDDFT().run(2, tolerance=1.e-11).nac()
    assert widths == [(3, False), (5, True)]
    np.testing.assert_allclose(actual, ref, rtol=0., atol=1.e-9)


def test_cam_c1_coarse_preconditioner_solves_full_grid(cam_c1, monkeypatch):
    from copy import copy
    from pyqed.qchem import excited_orbital_response as response

    pytest.importorskip('pyqed.qchem._gaussian_grid')
    mf = copy(cam_c1)
    mf.grid = AOGrid.atom_centered(mf.mol, n_radial=64, n_angular=194, with_grad=True)
    z = response.density_variables(mf.dm, mf.grid.ao, mf.grid.ao_grad)
    f = response.xc_kernel(z[0], z[1:], mf.xc)[2]
    no = np.count_nonzero(mf.mo_occ)
    co, cv = mf.mo_coeff[:, :no], mf.mo_coeff[:, no:]
    gap = mf.mo_energy[no:, None] - mf.mo_energy[:no]
    op = response._GridResponse(mf, co, cv, f, gap, np.diag(gap.ravel()+1.))
    coarse = op._coarse_xc()
    assert coarse is not None
    with monkeypatch.context() as guard:
        guard.setattr(response, '_PROJECTED_GRID_BYTES', mf.grid.ao.nbytes*4)
        assert op._coarse_xc() is None
        guard.setattr(op, 'projections', None)
        assert op._coarse_xc() is not None
    calls = []

    def apply(v):
        calls.append(v.shape[1])
        return coarse(v)

    monkeypatch.setattr(op, '_coarse_xc', lambda: apply)
    rhs = np.random.default_rng(492).normal(size=(3, *gap.shape))
    rhs[2] = rhs[1] - rhs[0]
    solution = op.solve(rhs, None)
    assert calls and max(calls) == 3
    applied = (op @ solution.reshape(3, -1).T).T.reshape(rhs.shape)
    np.testing.assert_allclose(applied, rhs, rtol=0., atol=1.e-10)
    np.testing.assert_allclose(op @ solution[0].ravel(), rhs[0].ravel(), rtol=0., atol=1.e-10)


def test_cam_c1_larger_request_reuses_lr_operators(cam_c1, monkeypatch):
    from pyqed.qchem import excited_orbital_response as response

    td = cam_c1.TDDFT().run(2, tolerance=1.e-11)
    blocks = td._response_blocks
    prefix = td.nac(nstates=2)
    assert td._response_blocks is blocks and blocks.factor is not None

    def repeated(*args, **kwargs):
        pytest.fail('larger request discarded the fitted operators')

    monkeypatch.setattr(response, '_orbital_response_pair', repeated)
    monkeypatch.setattr(response, 'cho_factor', repeated)
    assert np.isfinite(td.grad(state=2)).all()
    np.testing.assert_allclose(td.nac()[:2, :2], prefix, atol=1.e-10, rtol=0.)
    assert td._response_blocks is None


def test_cam_c1_gradient_only_uses_one_adjoint(cam_c1, monkeypatch):
    from pyqed.qchem import excited_orbital_response as response

    mf = cam_c1
    expected = mf.TDDFT().run(2, tolerance=1.e-11).grad(state=2)
    td = mf.TDDFT().run(2, tolerance=1.e-11)
    td.nac_method = None
    solve = response._GridResponse.solve
    counts = []

    def record(op, rhs, initial):
        counts.append(len(rhs))
        return solve(op, rhs, initial)

    monkeypatch.setattr(response._GridResponse, 'solve', record)
    np.testing.assert_allclose(td.grad(state=2), expected, rtol=0., atol=1.e-10)
    assert counts == [1] and td.solver_info['derivatives']['cpks'] == 'adjoint'


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
@pytest.mark.parametrize('atom', ['H 0 0 0; H .1 .2 1.4', 'O 0 0 0; H .2 1.4 1.1; H -.1 -1.4 1.2'])
def test_deferred_planes_skip_short_direction_lists(atom, monkeypatch):
    from pyqed.qchem import excited_orbital_response as response
    from pyqed.qchem.eri_response import CoulombIntegrals

    mol = Molecule(atom=atom, unit='bohr', basis='sto-3g').build(
        eri='ri', auxbasis='cc-pvdz-jkfit',
        options={'short_range_exchange': 'ri', 'ri_cache': False})
    grid = AOGrid.atom_centered(mol, n_radial=24, n_angular=50, with_grad=True)
    mf = mol.RKS('cam-b3lyp', grid=grid).run(conv_tol=1.e-11)

    def gradient():
        td = mf.TDDFT().run(1, tolerance=1.e-11)
        td.nac_method = None
        return td.grad()

    expected = gradient()
    monkeypatch.setattr(response, '_ITERATIVE_MIN_VO', 0)
    monkeypatch.setattr(CoulombIntegrals, '_prepare_ri_components',
                        lambda *args: pytest.fail('one or two centers need no derivative planes'))
    np.testing.assert_allclose(gradient(), expected, rtol=0., atol=1.e-10)


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_cam_fixed_grid_requires_coordinates_or_hessians(asymmetric_cam, monkeypatch):
    from copy import copy
    from pyqed.qchem import excited_orbital_response as response

    mol, grid = asymmetric_cam.mol, asymmetric_cam.grid
    fixed = AOGrid(grid.ao, grid.weights, ao_grad=grid.ao_grad)
    mf = mol.RKS('cam-b3lyp', grid=fixed).run(conv_tol=1.e-11)
    monkeypatch.setattr(response, '_ITERATIVE_MIN_VO', 0)
    td = mf.TDDFT().run(1, tolerance=1.e-11)
    blocks = td._response_blocks
    with pytest.raises(ValueError, match='coordinates.*Hessians'):
        td.nac()
    assert td._response_blocks is blocks and blocks is not None
    assert td._derivative_cache is mf._gradient_cache is None
    fixed.ao_hess = grid.attach_hessians(mol).ao_hess
    ref = copy(td)
    ref.solver_info = td.solver_info.copy()
    actual = td.grad(), td.nac()
    assert td.solver_info['derivatives']['cpks'] == 'adjoint'
    monkeypatch.setattr(response, '_ITERATIVE_MIN_VO', 1000)
    mf._gradient_cache = None
    np.testing.assert_allclose(actual[0], ref.grad(), atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(actual[1], ref.nac(), atol=1.e-9, rtol=0.)


def test_cam_c1_fallback_and_residual_guard(cam_c1, monkeypatch):
    from pyqed.qchem import excited_orbital_response as response
    from pyqed.qchem.dft import curvature

    mf = cam_c1
    with monkeypatch.context() as guard:
        guard.setattr(response, '_PROJECTED_GRID_BYTES', 0)
        td = mf.TDDFT().run(2, tolerance=1.e-11)
        expected = td.nac()
        assert td.solver_info['derivatives']['cpks'] == 'adjoint'
    mf._gradient_cache = None
    td.run(2, tolerance=1.e-11)
    with monkeypatch.context() as guard:
        guard.setattr(response._GridResponse, 'solve', lambda self, rhs, initial: np.zeros_like(rhs))
        with pytest.raises(RuntimeError, match='CPKS response failed'):
            td.nac()
        assert td._derivative_cache is mf._gradient_cache is None

    def stagnate(*args):
        raise curvature._CPKSConvergenceError('stagnated')

    monkeypatch.setattr(response._GridResponse, 'solve', stagnate)
    td.run(2, tolerance=1.e-11)
    np.testing.assert_allclose(td.nac(), expected, rtol=0., atol=1.e-9)
    assert td.solver_info['derivatives']['cpks'] == 'adjoint_lu'


def test_cam_c1_solver_controls(cam_c1, monkeypatch):
    from pyqed.qchem import excited_orbital_response as response

    td = cam_c1.TDDFT()
    for invalid in (np.nan, np.inf, 0., -1.):
        with pytest.raises(ValueError, match='tolerance'):
            td.run(2, tolerance=invalid)
    for invalid in (True, 0, 1.5):
        with pytest.raises(ValueError, match='iterations'):
            td.run(2, iterations=invalid)
    td._run_for_derivatives(2)
    assert len(td.xy) == 2 and td._next_energy is not None
    expected = td.e.copy()
    monkeypatch.setattr(response._GridResponse, 'casida', lambda *args: None)
    td.run(2)
    assert td._next_energy is None and td._response_blocks.minus is not None
    np.testing.assert_allclose(td.e, expected, atol=1.e-9, rtol=0.)


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_cam_ri_requires_orbitals(asymmetric_cam):
    for method in (asymmetric_cam.TDA, asymmetric_cam.TDDFT):
        with pytest.raises(ValueError, match='Run SCF'):
            method()


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_fitted_cam_scf_tolerance(asymmetric_cam):
    mf = asymmetric_cam
    assert mf.conv_tol == 1.e-10 and mf.conv_tol_grad is None
    assert RKS(mf.mol, grid=mf.grid, xc='CAMB3LYP').conv_tol == mf.conv_tol
    assert RKS(mf.mol, grid=mf.grid, xc='b3lyp').conv_tol == 1.e-8
    mf.run()
    assert mf.residual < 1.e-10
    mf.run(conv_tol=1.e-9, conv_tol_grad=1.e-11)
    assert mf.residual < 1.e-11


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_cam_ri_displacement_validation(tmp_path, monkeypatch):
    import pstats
    import sys
    from benchmarks import validate_cam_ri as validation

    # Reuse the C1 H4 geometry from test_analytic_excited_gradients.
    symbols = ['H'] * 4
    r = np.array([[.1, 0., 0.], [0., -.1, 1.41], [2.8, .2, .3], [3., .4, 1.9]])
    monkeypatch.setattr(validation, 'distorted', lambda: (symbols, r))
    monkeypatch.setattr(validation, 'molecule', lambda coords: Molecule(
        atom=list(zip(symbols, coords.tolist())), unit='bohr', basis='sto-3g', symmetry=True))
    monkeypatch.setattr(sys, 'argv', ['validate_cam_ri', str(tmp_path), 'center',
                                      '--grid', '24', '50', '--nac-first', '--profile'])
    validation.main()
    assert pstats.Stats(str(tmp_path / 'center.prof')).total_calls > 0
    with np.load(tmp_path / 'center.npz') as center:
        assert center['nac_first'] and np.all(center['derivative_times'] >= 0.)
        assert center['directions'].shape == (9, 12)
        indices = np.arange(9)
        validation.displace(tmp_path, center, indices)
        validation.check(tmp_path, center, indices)
    with np.load(tmp_path / 'validation.npz') as result:
        np.testing.assert_allclose(result['cartesian'], result['exact'], atol=2.e-6, rtol=0.)
    # Rechecking a distributed run must also verify the stored root assignment.
    path = tmp_path / 'd00_0.npz'
    with np.load(path) as point:
        invalid = dict(point)
    invalid['scores'][0] = 0.
    np.savez(path, **invalid)
    with np.load(tmp_path / 'center.npz') as center, pytest.raises(RuntimeError, match='Lost a target'):
        validation.check(tmp_path, center, [0])


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_displaced_pwa_check_is_invariant_to_orbital_gauge(asymmetric_cam):
    from copy import copy
    from benchmarks.validate_cam_ri import sample

    mf = asymmetric_cam.run(conv_tol=1.e-11)
    right = mf.TDDFT().run(3)
    left = copy(right)
    left.xy = left.xy[:2]
    right._scf = copy(mf)
    no = right.nocc
    # Mix one occupied/virtual pair to give a nonzero projector difference.
    c = mf.mo_coeff.copy()
    a = .004
    c[:, [0, no]] = c[:, [0, no]] @ [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    right._scf.mo_coeff = c
    ref = sample(left, right, dict(scf=mf.e_tot))
    assert np.linalg.norm(ref['values'][3:5]) > 1.e-9
    rng = np.random.default_rng(17)
    o, v = (np.linalg.qr(rng.normal(size=(n, n)))[0] for n in (no, right.nvir))
    right._scf.mo_coeff = np.column_stack((c[:, :no] @ o, c[:, no:] @ v))
    right.xy = [tuple(sign*o.T @ t @ v for t in right.xy[j])
                for j, sign in [(1, -1), (2, 1), (0, 1)]]
    right.e = right.e[[1, 2, 0]]
    actual = sample(left, right, dict(scf=mf.e_tot))
    np.testing.assert_array_equal(actual['order'], [2, 0])
    np.testing.assert_allclose(actual['values'], ref['values'], atol=1.e-13, rtol=0.)


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_cam_ri_ground_gradient_order_independent(asymmetric_cam):
    # At modest convergence the physical canonical orbitals and the
    # orbitals used to evaluate the last SCF energy differ measurably.
    mf = asymmetric_cam.run(conv_tol=1.e-6)
    td = mf.TDDFT().run(nstates=2)
    nac = td.nac()
    joint = mf.grad(), td.grad(1)
    mf._gradient_cache = td._derivative_cache = None
    np.testing.assert_allclose(mf.grad(), joint[0], atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(td.grad(1), joint[1], atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(td.nac(), nac, atol=1.e-11, rtol=0.)


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_cam_partial_gradient_streams_large_hessian(asymmetric_cam, monkeypatch, tmp_path):
    from pyqed.qchem.dft import hybrid_response

    mf = asymmetric_cam.run(conv_tol=1.e-11)
    td = mf.TDDFT().run(2)
    expected = td.grad(1, atmlst=[1])
    monkeypatch.setattr(hybrid_response, '_GRID_MOTION_BYTES', 1)
    attach = AOGrid.attach_hessians

    def checked(grid, *args, **kwargs):
        assert len(grid.weights) < len(mf.grid.weights)
        return attach(grid, *args, **kwargs)

    monkeypatch.setattr(AOGrid, 'attach_hessians', checked)
    allocated = []

    def scratch(shape):
        allocated.append(shape)
        return np.memmap(tmp_path / str(len(allocated)), mode='w+', shape=shape, dtype=float)

    monkeypatch.setattr(hybrid_response, '_ri_storage', scratch)
    np.testing.assert_allclose(td.grad(1, atmlst=[1]), expected, atol=1.e-11, rtol=0.)
    assert (9, 4, len(mf.grid.weights)) in allocated
    assert (4, 3, mf.mol.nao, mf.mol.nao) in allocated


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
@pytest.mark.parametrize('method', ['TDDFT', 'TDA'])
def test_cam_ri_upper_neighbor_reuses_cpks(asymmetric_cam, method, monkeypatch):
    from pyqed.qchem import excited_orbital_response, transition_response
    from pyqed.qchem.dft import curvature
    from pyqed.qchem.excited_derivatives import _DegenerateRoots

    mf = asymmetric_cam.run(conv_tol=1e-11)
    td = getattr(mf, method)().run(nstates=2, tolerance=1e-10)
    dense = getattr(mf, method)().run(nstates=2, solver='dense')
    np.testing.assert_allclose(td.e, dense.e, atol=1.e-10, rtol=0.)
    cached = td._response_blocks.plus
    original_plus = cached.copy()
    assert td.solver_info['ri_response_bytes'] == 2 * cached.nbytes
    expected = getattr(mf, method)().run(nstates=3, tolerance=1e-10).e
    original = type(td)._solve_davidson
    probes = []

    def record(probe, *args, **kwargs):
        original(probe, *args, **kwargs)
        probes.append(probe.e)
        return probe

    monkeypatch.setattr(type(td), '_solve_davidson', record)
    with monkeypatch.context() as guard:
        guard.setattr(transition_response, 'TransitionResponse',
                      lambda *args: pytest.fail('repeated grid and exchange probe'))
        guard.setattr(curvature, '_orbital_jk_matrix',
                      lambda *args: pytest.fail('repeated fitted J/K build'))
        nac = td.nac()
        gradient = td.grad(state=2)
    np.testing.assert_array_equal(cached, original_plus)
    assert td._response_blocks is None
    np.testing.assert_allclose(probes, expected[None], atol=1e-10, rtol=0)
    diagnostics = td.solver_info['derivatives']
    assert diagnostics['directions'] == 6
    assert diagnostics['max_cpks_residual'] < 1.e-11
    np.testing.assert_allclose(diagnostics['minimum_gap'], np.min(np.diff(np.r_[0., expected])),
                               atol=1.e-10, rtol=0)
    assert len(td.e) == len(td.xy) == 2 and td.a is td.b is None
    # A small workspace budget must still check the upper neighbour.
    monkeypatch.setattr(excited_orbital_response, '_PROBE_BYTES', 0)
    td._derivative_cache = None
    np.testing.assert_allclose(td.grad(state=2), gradient, atol=1e-11, rtol=0)
    np.testing.assert_allclose(td.nac(), nac, atol=1e-11, rtol=0)
    assert len(probes) == 2
    td._next_energy = td.e[-1]
    with pytest.raises(_DegenerateRoots):
        td.nac()


@pytest.mark.skipif(not has_libxc_backend(), reason='Standalone Libxc required')
def test_inaccurate_cpks_is_never_cached(symmetric_cam, monkeypatch):
    from pyqed.qchem.excited_orbital_response import _OrbitalBlocks

    td = symmetric_cam.TDDFT().run(2, tolerance=1.e-10)
    solve = _OrbitalBlocks.solve
    with monkeypatch.context() as guard:
        guard.setattr(_OrbitalBlocks, 'solve', lambda op, rhs: solve(op, rhs) + 1.e-4)
        with pytest.raises(RuntimeError, match='CPKS response failed'):
            td.nac()
        assert td._derivative_cache is symmetric_cam._gradient_cache is None
    assert np.all(np.isfinite(td.grad()))
    assert td.solver_info['derivatives']['max_cpks_residual'] < 1.e-11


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
