"""Validate CAM-B3LYP/RI singlet derivatives on distorted naphthalene.

Run with OUTPUT center [--grid 50 110], then OUTPUT displace [--indices 0 1 ...]
and OUTPUT check. Use a separate directory per center. Each of 51 orthonormal
translation-free directions needs four fresh electronic solves. No approximate
point symmetry or rotational invariance of the discrete quadrature is assumed.
OUTPUT spectrum checks the root selection with a full Casida diagonalization
in the 4,964-dimensional transition space, without a four-index AO tensor.
Use OUTPUT center --grid 75 302 --screened --profile for a fresh profile.
Add --nac-first to time the opposite call order in a separate directory.
Both orders save derivative_times in (gradient, coupling) order.

Start from the idealized naphthalene in profile_cam_ri (see its references
and doi:10.1021/acs.jpca.0c09669). The C1 distortion below is a numerical
stress test. Use unaugmented spherical def2-SVP on C and H, both Coulomb
and erfc RI with def2-universal-JKFIT, and a moving atom-centered grid.
The displaced PWA check differentiates transported X/Y and orbital
projectors, independently of CPKS, integral derivatives and the
Zhang--Herbert numerator (doi:10.1063/1.4907376). It checks this
approximation only, with no quadratic response or full translation factors.
"""
import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.linalg import helmert
from scipy.optimize import linear_sum_assignment

import pyqed
from benchmarks.profile_cam_ri import naphthalene
from pyqed.qchem import AOGrid, Molecule
from pyqed.qchem.dft.range_separation import short_range_exchange
from pyqed.qchem.dft.scf import project_density
from pyqed.qchem.tddft_nac import _mo_overlap, _response_overlap, _xy
from pyqed.units import au2angstrom


def distorted():
    symbols, positions = zip(*naphthalene())
    r = np.array(positions)
    r[:, 2] = .045*r[:, 0]*r[:, 1] + .014*r[:, 0]**2
    r[[0, 3, 5, 14, 16]] += [[.008, -.010, .024], [.028, -.019, .041],
                             [.012, -.034, .077], [-.017, .021, -.035], [-.024, .038, -.068]]
    return symbols, r/au2angstrom


def molecule(coords):
    symbols, _ = distorted()
    return Molecule(atom=list(zip(symbols, coords.tolist())), unit='bohr',
                    basis='def2-svp', symmetry=True)


def _check_solution(energies, residuals):
    scf, lr = residuals
    if not (0. <= scf <= 2.e-12 and 0. <= lr <= 1.e-10 and np.isfinite(energies).all()
            and np.all(np.diff(np.r_[0., energies]) > 1.e-7)):
        raise RuntimeError('Unconverged reference, LR residual or unresolved roots.')


def solve(coords, grid, screened, left=None):
    start = perf_counter()
    options = dict(short_range_exchange='ri', ri_cache=False)
    if not screened:
        options['ri_screen_tol'] = 0.
    mol = molecule(coords).build(eri='ri', auxbasis='def2-universal-jkfit',
                                 options=options, workers=pyqed.num_workers())
    if mol.groupname != 'C1':
        raise RuntimeError(f'Unexpected symmetry {mol.groupname}')
    quadrature = AOGrid.atom_centered(mol, n_radial=int(grid[0]), n_angular=int(grid[1]),
                                      with_grad=True, screen_basis=bool(screened))
    mf = mol.RKS('cam-b3lyp', grid=quadrature)
    dm = None if left is None else project_density(left._scf, mol)
    scf = perf_counter()
    mf.run(dm0=dm, conv_tol=1.e-11, conv_tol_grad=2.e-12, max_cycle=200)
    lr = perf_counter()
    td = mf.TDDFT().run(nstates=2 if left is None else 3, tolerance=1.e-11)
    times = np.diff([start, scf, lr, perf_counter()])
    fits = mol._builtin_build_info['ri'], short_range_exchange(mol, .33).info
    ranks = [fit['metric_rank'] for fit in fits]
    skipped = [fit['three_center_screened'] for fit in fits]
    if any(fit['metric_solver'] != 'cholesky' for fit in fits) or (not screened and any(skipped)):
        raise RuntimeError('Expected two full-rank Cholesky fits with the requested screening.')
    lr_info = td.solver_info
    residual = max(np.max(lr_info['response_residuals']), lr_info.get('neighbor_residual', 0.))
    _check_solution(td.e, [mf.residual, residual])
    print('setup/SCF/LR (s)', times, 'residuals', mf.residual, residual,
          'roots', td.e, 'ranks', ranks, 'screened', skipped, flush=True)
    return td, dict(times=times, scf=mf.e_tot, e=td.e, residuals=[mf.residual, residual],
                    ranks=ranks, skipped=skipped, matvecs=lr_info.get('matvecs', 0),
                    workers=pyqed.num_workers(), casida=bool(lr_info.get('casida')))


def center(out, grid, screened, step, *, nac_first=False):
    symbols, coords = distorted()
    td, info = solve(coords, grid, screened)
    mf = td._scf
    start = perf_counter()
    if nac_first:
        d = td.nac()
        done = perf_counter()
        g1 = td.grad(state=1)
    else:
        g1 = td.grad(state=1)
        done = perf_counter()
        d = td.nac()
    times = np.diff([start, done, perf_counter()])
    if nac_first:
        times = times[::-1]
    g = np.stack((mf.grad(), g1, td.grad(state=2)))
    diagnostics = td.solver_info['derivatives'].copy()
    if diagnostics.pop('directions') != coords.size - 3:
        raise RuntimeError('C1 moving grid should omit exactly three translations.')
    print('derivatives', td.solver_info['derivatives'])
    np.testing.assert_allclose(g[0], td.grad(state=0), atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(g.sum(axis=1), 0., atol=1.e-10)
    np.testing.assert_allclose(d.reshape(3, 3, -1, 3).sum(axis=2), 0., atol=1.e-10)
    np.testing.assert_allclose(d + d.swapaxes(0, 1), 0., atol=1.e-12)
    directions = np.kron(helmert(len(coords)), np.eye(3))
    print('grad/NAC (s)', times, 'NAC first', nac_first, 'norms', np.linalg.norm(d, axis=2))
    np.savez(out/'center.npz', **info, **diagnostics, coords=coords, symbols=symbols, grid=grid,
             screened=screened, step=step, directions=directions, grad=g, nac=d,
             derivative_times=times, nac_first=nac_first, mo_coeff=mf.mo_coeff,
             mo_occ=mf.mo_occ, xy=td.xy, dm=mf.dm, mo_energy=mf.mo_energy)


def reference(data):
    # Cross-geometry transport requires only the central basis and orbitals.
    mol = molecule(data['coords']).build(eri='none', workers=pyqed.num_workers())
    mf = SimpleNamespace(mol=mol, mo_coeff=data['mo_coeff'], mo_occ=data['mo_occ'])
    return SimpleNamespace(_scf=mf, xy=data['xy'])


def spectrum(out, data):
    """Check the entire positive spectrum independently of Davidson selection."""
    from pyqed.gw.rpa import _casida_eigh
    from pyqed.qchem.dft.curvature import _orbital_response_matrix
    from pyqed.qchem.transition_response import TransitionResponse, _orbital_block_action

    td, info = solve(data['coords'], data['grid'], data['screened'], reference(data))
    op = TransitionResponse(td)
    gap = op.gap.reshape(td.nocc, td.nvir).T
    minus = np.empty((gap.size, gap.size))
    plus = _orbital_response_matrix(td.mol, op.co, op.cv, gap, op.exchange, op.grid,
                                    op.xc_hessian, 512, op.short_range, op.beta, minus=minus)
    # Exercise all blocks, beyond the small subspace spanned by the roots.
    trial = np.random.default_rng(412).normal(size=(2*gap.size, 3))
    trial /= np.linalg.norm(trial, axis=0)
    projected = _orbital_block_action(gap, plus, minus, tda=False)(trial)
    errors = np.linalg.norm(projected - op.rpa(trial), axis=0)
    np.testing.assert_allclose(errors, 0., atol=1.e-10)
    omega, _ = _casida_eigh(.5*(plus + minus), .5*(plus - minus))
    print('full Casida spectrum', len(omega), 'lowest', omega[:5], 'action errors', errors)
    np.testing.assert_allclose(omega[:3], td.e, rtol=0., atol=1.e-9)
    np.testing.assert_allclose(omega[:2], data['e'], rtol=0., atol=1.e-9)
    np.savez(out/'spectrum.npz', **info, spectrum=omega, action_errors=errors)


def _targets(scores):
    if scores.shape != (2, 3) or not np.isfinite(scores).all():
        raise ValueError('Expected two target states and three finite candidate overlaps each.')
    rows, cols = linear_sum_assignment(-abs(scores))
    signed = scores[rows, cols]
    if np.min(abs(signed)) < .99:
        raise RuntimeError(f'Lost a target root, matching scores {scores}')
    return cols, signed


def sample(left, right, info):
    """Differentiate three energies and four signed, transported overlaps."""
    s = _mo_overlap(left._scf, right._scf)
    scores = _response_overlap(left, right, mo_overlap=s)[1:, 1:]
    cols, signed = _targets(scores)
    no, nv = right.nocc, right.nvir
    oo, vv = s[:no, :no], s[no:, no:]
    x, y = np.stack([_xy(*pair, no, nv) for pair in left.xy], axis=1)
    xy = np.stack([_xy(*right.xy[j], no, nv) for j in cols], axis=1)
    xt, yt = vv @ (xy * np.sign(signed)[None, :, None, None]) @ oo.T
    # An occupied projector cancels all displaced occupied signs and rotations.
    ov = -oo @ s[no:, :no].T
    ground = np.sqrt(2.) * np.einsum('sai,ia->s', x-y, ov)
    # Evaluate both ordered derivatives before testing antisymmetry.
    exc = np.sum(x * xt[::-1] - y * yt[::-1], axis=(1, 2))
    energies = info['scf'] + np.r_[0., right.e[cols]]
    return dict(**info, values=np.r_[energies, ground, exc], scores=scores,
                order=cols, overlap=abs(signed))


def displace(out, data, indices):
    left = reference(data)
    for i in indices:
        direction = data['directions'][i].reshape(-1, 3)
        for k, scale in enumerate((1., -1., .5, -.5)):
            coords = data['coords'] + data['step']*scale*direction
            td, info = solve(coords, data['grid'], data['screened'], left)
            np.testing.assert_array_equal(data['ranks'], info['ranks'])
            result = sample(left, td, info)
            print('direction', i, 'step factor', scale, 'overlaps', result['overlap'])
            np.savez(out/f'd{i:02d}_{k}.npz', **result, coords=coords, grid=data['grid'],
                     screened=data['screened'])
            del td


def _check_derivatives(observed, expected):
    np.testing.assert_allclose(observed[:5], expected[:5], atol=2.e-6, rtol=0.)
    np.testing.assert_allclose(observed[5:], expected[5:], atol=2.e-5, rtol=2.e-6)


def check(out, data, indices):
    _check_solution(data['e'], data['residuals'])
    grad = data['grad'].reshape(3, -1)
    d = data['nac']
    exact = np.vstack([grad, d[0, 1], d[0, 2], d[1, 2], d[2, 1]])
    directions = data['directions'][indices]
    np.testing.assert_allclose(directions @ directions.T, np.eye(len(indices)), atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(directions.reshape(len(indices), -1, 3).sum(axis=1), 0., atol=1.e-13)
    h = float(data['step'])
    coarse, fine, matches = [], [], []
    counts, residuals = [], []
    for i, direction in zip(indices, directions):
        values = []
        for k, scale in enumerate((1., -1., .5, -.5)):
            with np.load(out/f'd{i:02d}_{k}.npz') as point:
                for key in ('grid', 'screened', 'ranks'):
                    np.testing.assert_array_equal(point[key], data[key])
                np.testing.assert_allclose(point['coords'], data['coords'] +
                                           h*scale*direction.reshape(-1, 3), atol=1.e-13, rtol=0.)
                _check_solution(point['e'], point['residuals'])
                order, signed = _targets(point['scores'])
                np.testing.assert_array_equal(point['order'], order)
                np.testing.assert_array_equal(point['overlap'], abs(signed))
                matches.extend(abs(signed))
                counts.append(point['skipped'] - data['skipped'])
                residuals.append(point['residuals'])
                # Differentiate the small gap without subtracting two total energies.
                gap = np.diff(point['e'][order])
                values.append(np.r_[point['values'], gap])
        coarse.append((values[0] - values[1]) / (2*h))
        fine.append((values[2] - values[3]) / h)
    coarse, fine = np.array(coarse).T, np.array(fine).T
    gap_fd = (4*fine[-1] - coarse[-1])/3
    coarse, fine = coarse[:-1], fine[:-1]
    extrapolated = (4*fine - coarse)/3
    analytic = exact @ directions.T
    gap_grad = analytic[2] - analytic[1]
    if not np.isfinite([analytic, coarse, fine, extrapolated]).all() or not np.isfinite(gap_fd).all():
        raise FloatingPointError('Nonfinite analytic or finite-difference derivative.')
    print('minimum assigned overlap', min(matches), 'directions', len(indices))
    print('largest SCF/LR residuals', np.max(residuals, axis=0))
    print('maximum change in screened triplet counts', np.max(np.abs(counts), axis=0))
    print('rows S0 S1 S2 01 02 12 21')
    for name, fd in [('h', coarse), ('h/2', fine), ('extrapolated', extrapolated)]:
        print(name, 'maximum error', np.max(abs(analytic-fd), axis=1))
    print('gap gradient max error', np.max(abs(gap_fd-gap_grad)))
    _check_derivatives(extrapolated, analytic)
    np.testing.assert_allclose(gap_fd, gap_grad, atol=2.e-6, rtol=0.)
    result = dict(analytic=analytic, coarse=coarse, fine=fine, extrapolated=extrapolated,
                  exact=exact, gap_fd=gap_fd, gap_grad=gap_grad, overlaps=np.asarray(matches),
                  indices=indices, residuals=np.asarray(residuals), count_changes=np.asarray(counts))
    if len(indices) == len(data['directions']):
        if not np.array_equal(np.sort(indices), np.arange(len(indices))):
            raise ValueError('A complete check needs every direction once.')
        np.testing.assert_allclose(analytic @ directions, exact, atol=1.e-10, rtol=0.)
        cartesian = extrapolated @ directions
        print('Cartesian max error', np.max(abs(cartesian-exact), axis=1))
        print('relative L2 error', np.linalg.norm(cartesian-exact, axis=1)/np.linalg.norm(exact, axis=1))
        print('Cartesian FD antisymmetry error', np.max(abs(cartesian[5]+cartesian[6])))
        _check_derivatives(cartesian, exact)
        np.testing.assert_allclose(gap_fd @ directions, grad[2] - grad[1], atol=2.e-6, rtol=0.)
        result['cartesian'] = cartesian
        np.savez(out/'validation.npz', **result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('task', choices=('center', 'displace', 'check', 'spectrum'))
    parser.add_argument('--grid', type=int, nargs=2, default=(50, 110))
    parser.add_argument('--screened', action='store_true', help='Use default RI and grid basis screening')
    parser.add_argument('--step', type=float, default=4.e-4, help='Larger step in bohr')
    parser.add_argument('--indices', nargs='+', type=int)
    parser.add_argument('--profile', action='store_true', help='Save center.prof for pstats')
    parser.add_argument('--nac-first', action='store_true', help='Compute couplings before gradients')
    args = parser.parse_args()
    if args.task == 'center':
        if args.step <= 0 or not np.isfinite(args.step):
            parser.error('--step must be finite and positive')
        args.out.mkdir(parents=True, exist_ok=True)
        params = args.out, args.grid, args.screened, args.step
        if args.profile:
            import cProfile
            profiler = cProfile.Profile()
            profiler.runcall(center, *params, nac_first=args.nac_first)
            profiler.dump_stats(str(args.out/'center.prof'))
        else:
            center(*params, nac_first=args.nac_first)
    else:
        if args.profile or args.nac_first:
            parser.error('--nac-first and --profile apply to the center task')
        with np.load(args.out/'center.npz') as data:
            if args.task == 'spectrum':
                return spectrum(args.out, data)
            n = len(data['directions'])
            indices = np.arange(n) if args.indices is None else np.asarray(args.indices)
            if len(np.unique(indices)) != len(indices) or np.any((indices < 0) | (indices >= n)):
                parser.error(f'Direction indices must be unique and between 0 and {n-1}.')
            (check if args.task == 'check' else displace)(args.out, data, indices)


if __name__ == '__main__':
    main()
