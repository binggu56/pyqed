"""Profile fresh CAM-B3LYP LR solves and gradient/PWA responses with two RI fits.

Run with OUTPUT before and then OUTPUT after in the two source trees.
Use a separate output directory per system. For the larger benchmark pass
--system methanol --basis def2-svp --repeats 4. Each repetition uses a
fresh solution. Derivative timings exclude SCF and the initial two-root solve.
Water and methanol are C1. Translation removes one center from the
moving-grid response. cProfile records the first LR solve and gradient
call separately. A CPKS build reused from LR costs zero in the derivative.
The RI timers separate preparation (including paired shell passes) and
directional factor builds. The derivative J/K timers include explicit exchange and the
transition-pair weights and projections. The saved breakdown also covers
static exchange, orbital motion, and the CPKS condition check and LU.
The XC matrix timer is part of the CPKS timer.
Use --compare-only to plot saved timings. Use --reference TAG to check
the derivatives against a separate validated run, for example a tighter
LR solve, while reporting changes from both runs.

For benzene use --system benzene --basis def2-svp --repeats 2.
Use the D6h equilibrium distances from doi:10.1021/jacs.3c03109,
1.3913 and 1.0809 angstrom (C-C and C-H). The Cartesian Lebedev grid
retains the D2h sign flips. Target the two lowest singlets, as in the
benzene S1/S2 example at https://subotnikgroup.chem.upenn.edu/publications/dercouple_benzene.pdf
That study used CIS/6-31G** at the S1 minimum (doi:10.1021/jz3006173)
and examined electron translation factors.
Here we use RKS/CAM-B3LYP LR-TDDFT and PyQED PWA.
Use spherical def2-SVP on C and H, no diffuse additions or geometry
optimization. The fixed 24 x 50 moving quadrature is a timing fixture.

For naphthalene use --system naphthalene --basis def2-svp --repeats 2.
The idealized D2h geometry matches benchmark_b3lyp_large.py (all C-C
1.40 and C-H 1.08 angstrom). Use the benzene grid, basis, fits and two
lowest singlet LR roots. For context, the study of the two low singlets
in https://backend.orbit.dtu.dk/ws/portalfiles/portal/237765874/JPCA_MCD_CC_MICHL_REVISION.pdf
used CC2/aug-cc-pVDZ optimized geometries and compared RI-CC2 and
TDDFT/aug-cc-pVDZ. This timing case omits geometry relaxation and
diffuse functions on both C and H. It does not assign state characters.

Methanol uses the C1 geometry from benchmark_casci_scanner.py and the same
RKS and two singlet LR roots as the water benchmark. This is a timing case.
The photodissociation study https://www.sciencedirect.com/science/article/pii/S0009261418309084
used an optimized CAM-B3LYP/aug-cc-pVTZ geometry. Here the def2-SVP case
uses the unoptimized fixture and no added diffuse functions on any atom.
"""
import argparse
import cProfile
from contextlib import ExitStack
from pathlib import Path
import pstats
import resource
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pyqed
from pyqed.qchem import AOGrid, Molecule
from pyqed.qchem.eri_response import CoulombIntegrals
from pyqed.qchem import excited_orbital_response
from pyqed.qchem.dft import curvature, hybrid_response
from pyqed.qchem.dft.range_separation import ShortRangeRI


def naphthalene():
    """Idealized D2h rings from benchmark_b3lyp_large.geometry in angstrom."""
    b, h = 1.40, 1.08
    r = np.sqrt(3) / 2
    atoms = [('C', (0., y*b/2, 0.)) for y in (-1, 1)]
    for x in (-1, 1):
        for y in (-1, 1):
            atoms.extend([('C', (x*r*b, y*b, 0.)), ('C', (2*x*r*b, y*b/2, 0.)),
                          ('H', (x*r*b, y*(b+h), 0.)), ('H', (x*r*(2*b+h), y*(b+h)/2, 0.))])
    return atoms


AROMATICS = {'benzene', 'naphthalene'}
SYSTEMS = {
    'naphthalene': (naphthalene(), 'angstrom'),
    'benzene': ([(s, (r*np.cos(a), r*np.sin(a), 0.))
                 for s, r in [('C', 1.3913), ('H', 2.4722)]
                 for a in np.arange(6)*np.pi/3], 'angstrom'),
    'water': ('O 0 0 0; H .2 1.4 1.1; H -.1 -1.4 1.2', 'bohr'),
    'methanol': ('C 0 0 0; O 1.419 .018 -.007; H -.367 1.022 .086; '
                 'H -.353 -.548 .866; H -.386 -.454 -.922; H 1.785 .741 .511', 'angstrom'),
}


def profile(out, label, basis, repeats, system):
    start = perf_counter()
    atom, unit = SYSTEMS[system]
    mol = Molecule(atom=atom, unit=unit, basis=basis, symmetry=system in AROMATICS).build(
        eri='ri', auxbasis='def2-universal-jkfit' if system in AROMATICS else 'cc-pvdz-jkfit',
        options={'short_range_exchange': 'ri', 'ri_cache': False})
    grid = AOGrid.atom_centered(mol, n_radial=24, n_angular=50, with_grad=True)
    setup = perf_counter() - start
    print(system, basis, 'workers', pyqed.num_workers(), 'AO', mol.nao, 'grid', grid.ngrids,
          'setup (s)', round(setup, 3), 'group', mol.groupname, flush=True)

    def solve():
        mf = mol.RKS('cam-b3lyp', grid=grid)
        mf.max_cycle = 200
        start = perf_counter()
        mf.run(conv_tol=1e-11)
        mid = perf_counter()
        print('SCF', mf.converged, mid-start, mf.e_tot, flush=True)
        with patch.object(curvature, '_xc_reflection_blocks', record_xc):
            start_lr = perf_counter()
            if repeat == 0:
                lr.enable()
            td = mf.TDDFT().run(nstates=2, tolerance=1e-10)
            lr.disable()
            end = perf_counter()
        assert mf.converged and td.solver_info['converged']
        info = td.solver_info
        assert max(info['response_residuals']) <= 1.e-10
        print('roots', end-start_lr, td.e, 'residuals', info['response_residuals'],
              'rank', len(mol.eri_factors), len(mol._short_range_exchange[1].factors), flush=True)
        print('LR iterations, matvecs, restarts, sectors', info['iterations'], info['matvecs'],
              info['restarts'], info.get('response_block_sizes', ()), flush=True)
        print('RI screened triplets', [f['three_center_screened'] for f in
              (mol._builtin_build_info['ri'], mol._short_range_exchange[1].info)], flush=True)
        return td, mid - start, end - start_lr

    pr = cProfile.Profile()
    lr = cProfile.Profile()
    stem = out / f'{basis}_{label}'

    derivative = CoulombIntegrals.derivative

    def timed_derivative(self, direction):
        if not self._omega:
            directions.append(np.flatnonzero(direction).item())
        t = perf_counter()
        result = derivative(self, direction)
        slot = int(bool(self._omega))
        stages[1] += perf_counter() - t
        result._fit_slot = slot
        return result

    def timed_contraction(method):
        name = method.__name__

        def timed(self, *args, **kwargs):
            if name in ('_transition_exchange', 'contract'):
                category = 'static'
            elif name == 'k' and not hasattr(self, '_fit_slot'):
                if self._factor_source is None:
                    return method(self, *args, **kwargs)
                category = 'static'
            elif name == '_exchange_response' and args[1] is None:
                category = 'motion'
            elif name in ('k', '_exchange_response'):
                category = 'explicit'
            else:
                category = 'weights'
            t = perf_counter()
            result = method(self, *args, **kwargs)
            elapsed = perf_counter() - t
            costs[category] += elapsed
            if category in ('explicit', 'weights'):
                slot = getattr(self, '_fit_slot', int(bool(self._omega)))
                stages[2 + slot] += elapsed
            return result
        return timed

    def timed_factor(method):
        def timed(*args, **kwargs):
            start = perf_counter()
            result = method(*args, **kwargs)
            costs['factor'] += perf_counter() - start
            return result
        return timed

    def timed_stage(method, index):
        def timed(*args, **kwargs):
            start = perf_counter()
            result = method(*args, **kwargs)
            stages[index] += perf_counter() - start
            print(method.__name__, stages[index], flush=True)
            return result
        return timed

    xc_plan = curvature._xc_reflection_blocks

    def record_xc(*args):
        plan = xc_plan(*args)
        if plan is not None:
            print('XC representatives', len(plan[0]), 'block sizes', list(map(len, plan[-1])),
                  'rotate occupied, virtual', plan[2] is not None, plan[3] is not None, flush=True)
        return plan

    rows, breakdown, lr_counts, reused = [], [], [], []
    for repeat in range(repeats):
        directions = []
        costs = dict.fromkeys(('static', 'motion', 'explicit', 'weights', 'factor'), 0.)
        td, scf, roots = solve()
        lr_counts.append([td.solver_info[k] for k in ('iterations', 'matvecs', 'restarts')])
        reused.append(bool(td.solver_info.get('response_block_sizes')))
        calls = (td.grad, td.nac) if repeat % 2 == 0 else (td.nac, td.grad)
        stages = np.zeros(8)
        with ExitStack() as timers:
            timers.enter_context(patch.object(curvature, '_xc_reflection_blocks', record_xc))
            def timed_preparation(method):
                def timed(fit, *args, **kwargs):
                    previous = stages[0]
                    start = perf_counter()
                    method(fit, *args, **kwargs)
                    # The metric may be prepared inside the directional cache.
                    stages[0] = previous + (perf_counter() - start)
                    if method.__name__ == '_prepare_ri_directions':
                        for item in (fit, kwargs.get('short_range')):
                            if item is None:
                                continue
                            cache = item._ri_components
                            print('omega', item._omega, 'cached planes', None if cache is None else cache[0].shape,
                                  'coefficients', item._ri_coefficients is not None, 'SCF occupied factor',
                                  item._ri_density_orbitals is not None, flush=True)
                return timed

            for name in ('_prepare_ri', '_prepare_ri_directions'):
                method = getattr(CoulombIntegrals, name, None)
                if method is not None:
                    timers.enter_context(patch.object(CoulombIntegrals, name, timed_preparation(method)))
            builder = ('_orbital_response_pair' if hasattr(excited_orbital_response, '_orbital_response_pair')
                       else '_orbital_response_matrix')
            for module, name, index in ((hybrid_response, '_check_isolated_roots', 4),
                                        (excited_orbital_response, builder, 5),
                                        (hybrid_response, '_transition_motion', 6),
                                        (curvature, '_add_orbital_xc', 7)):
                timers.enter_context(patch.object(module, name, timed_stage(getattr(module, name), index)))
            timers.enter_context(patch.object(CoulombIntegrals, 'derivative', timed_derivative))
            timers.enter_context(patch.object(ShortRangeRI, 'contract', timed_contraction(ShortRangeRI.contract)))
            for name in ('_check_orbital_response', 'lu_factor'):
                method = getattr(excited_orbital_response, name)
                timers.enter_context(patch.object(excited_orbital_response, name, timed_factor(method)))
            # Include compact derivative overrides without timing inherited calls twice.
            for cls in (CoulombIntegrals, *CoulombIntegrals.__subclasses__()):
                for name in ('k', '_ri_transition_weights', '_project_ri_derivative',
                             '_exchange_response', '_transition_exchange'):
                    if name in vars(cls):
                        timers.enter_context(patch.object(cls, name, timed_contraction(getattr(cls, name))))
            start = perf_counter()
            first = calls[0]() if repeat else pr.runcall(calls[0])
            mid = perf_counter()
            second = calls[1]()
            end = perf_counter()
        g, d = (first, second) if repeat % 2 == 0 else (second, first)
        print('first, cached (s)', mid-start, end-mid, 'stages', stages, 'directions', directions, flush=True)
        print('contractions and CPKS factorization (s)', costs, flush=True)
        breakdown.append(list(costs.values()))
        if not repeat:
            grad, nac = g, d
            with stem.with_name(stem.name + '_lr.txt').open('w') as log:
                pstats.Stats(lr, stream=log).strip_dirs().sort_stats('cumtime').print_stats(100)
            with stem.with_suffix('.txt').open('w') as log:
                pstats.Stats(pr, stream=log).strip_dirs().sort_stats('cumtime').print_stats(100)
        np.testing.assert_allclose(g, grad, rtol=0, atol=1e-9)
        np.testing.assert_allclose(d, nac, rtol=0, atol=1e-9)
        rows.append([scf, roots, mid - start, end - mid, *stages])
    times = np.asarray(rows) * 1000
    assert np.all(times[:, [4, 5, 6, 7, 8, 10]] > 0)
    assert np.all((times[:, [9, 11]] == 0) == np.asarray(reused)[:, None])
    print('median ms (SCF, roots, first, cached, RI preparation, RI directions, full K, erfc K, isolation, CPKS, XC motion, CPKS XC)',
          np.round(np.median(times, axis=0), 3), flush=True)
    np.savez(stem.with_suffix('.npz'), times=times, grad=grad, nac=nac,
             lr_counts=lr_counts, lr_sectors=td.solver_info.get('response_block_sizes', ()),
             xy=np.asarray(td.xy), scf_energy=td._scf.e_tot,
             breakdown_ms=1000*np.asarray(breakdown), breakdown_names=list(costs),
             ri_stages=['preparation', 'directions'],
             energies=td.e, setup=setup, coords=mol.atom_coords(), workers=pyqed.num_workers(),
             residuals=td.solver_info['response_residuals'], system=system, directions=directions)


def compare(out, bases, label, system, reference='before'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(bases), figsize=(6.5*len(bases), 5.6),
                             squeeze=False, layout='constrained')
    for ax, basis in zip(axes[0], bases):
        old, new = [np.load(out / f'{basis}_{tag}.npz') for tag in ('before', label)]
        if reference == label:
            raise ValueError('Use a separate reference run.')
        checks = {'before': old}
        if reference != 'before':
            checks[reference] = np.load(out / f'{basis}_{reference}.npz')
        for tag, check in checks.items():
            if check['system'] != system or new['system'] != system:
                raise ValueError('All profiles must use the same molecule.')
            for key in ('coords', 'workers', 'energies', 'grad', 'nac'):
                if key in ('energies', 'grad', 'nac'):
                    print(basis, key, 'max change from', tag, np.max(abs(check[key] - new[key])))
                if tag == reference or key not in ('grad', 'nac'):
                    np.testing.assert_allclose(check[key], new[key], atol=1e-9, rtol=0)
        for j, (data, name, color) in enumerate([(old, 'Before', '#486584'), (new, 'Optimized', '#088471')]):
            t = data['times'] / 1000
            # Match call order for each stage, including a single profiled pilot.
            stages = t[::2] if min(len(old['times']), len(new['times'])) == 1 else t
            values = [np.median(t[::2, 2]), np.median(t[1::2, 2]) if len(t) > 1 else np.nan,
                      np.median(stages[:, 4:6].sum(axis=1)), np.median(stages[:, 6:8].sum(axis=1)),
                      np.median(stages[:, 8]), np.median(stages[:, 9]), np.median(stages[:, 11])]
            print(basis, name, 'median LR (s)', np.median(stages[:, 1]),
                  's (grad, NAC, both RI fits, derivative K, isolation, CPKS, CPKS XC)', np.round(values, 4),
                  'median SCF through both calls', np.median(stages[:, :4].sum(axis=1)))
            bars = ax.barh(np.arange(len(values))+.36*(j-.5), values, .34, label=name, color=color)
            if len(t) == 1:
                ax.text(0, 1+.36*(j-.5), '  Not measured', va='center', fontsize=9, color=color)
            fmt = '%.2f' if system in AROMATICS else '%.3f'
            labels = ['Reused from LR' if i >= 5 and v == 0 else fmt % v
                      for i, v in enumerate(values)]
            ax.bar_label(bars, labels=labels, padding=3, fontsize=9)
        ax.set(yticks=range(7), yticklabels=['td.grad() first', 'td.nac() first',
               'RI derivatives (both fits)',
               'Derivative J/K contractions', 'Root isolation', 'CPKS matrix build',
               'XC within CPKS'],
               xlabel='Wall time (s)', title=basis.upper())
        ax.invert_yaxis()
        ax.set_xlim(0, ax.get_xlim()[1]*1.24)
        ax.spines[['top','right']].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=2, frameon=False)
    aux = 'def2-universal-JKFIT' if system in AROMATICS else 'cc-pVDZ-JKFIT'
    fig.suptitle(f'CAM-B3LYP · two roots · {system} · {aux}')
    fig.savefig(out / f'{system}_cam_ri_response.png', dpi=160)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('label')
    parser.add_argument('--system', choices=SYSTEMS, default='water')
    parser.add_argument('--basis', nargs='+', default=['sto-3g', 'def2-svp'])
    parser.add_argument('--repeats', type=int, default=4)
    parser.add_argument('--compare-only', action='store_true')
    parser.add_argument('--reference', default='before')
    args = parser.parse_args()
    if args.compare_only:
        compare(args.out, args.basis, args.label, args.system, args.reference)
        sys.exit()
    if args.repeats != 1 and (args.repeats < 2 or args.repeats % 2):
        parser.error('Use 1 for a profile or a positive even repeat count to time both call orders equally.')
    args.out.mkdir(parents=True, exist_ok=True)
    for basis in args.basis:
        profile(args.out, args.label, basis, args.repeats, args.system)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print('peak RSS (MiB)', rss / (1024**2 if sys.platform == 'darwin' else 1024))
    if args.label != 'before' and args.repeats > 1:
        compare(args.out, args.basis, args.label, args.system, args.reference)
