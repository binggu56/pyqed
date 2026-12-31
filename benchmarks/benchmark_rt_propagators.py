"""Compare fixed-step RT-TDDFT integrators using PyQED alone.

Run from the repository root with PYTHONPATH=. and one BLAS/OpenMP thread:
    python benchmarks/benchmark_rt_propagators.py /tmp/rt --systems water benzene

Repeat the restricted CAM-B3LYP/def2-SVP development cases from compare_cam_rt.
All centers use def2-universal-jkfit, with separate full and erfc fits. No
symmetry reconstruction of x-kicked states. This checks time integration at
fixed basis and grid, without claiming chemical or spectral convergence.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from pyqed import num_workers
from pyqed.qchem import Molecule, RKS, RTTDDFT
from pyqed.qchem.dft import AOGrid


def compare(name, out, steps, repeats, dt):
    if name == 'water':
        atom = 'O .17 -.13 .04; H .45 -1.48 1.05; H -.23 1.38 1.19'
        unit = 'bohr'
    else:
        atom = [(s, (r*np.cos(a), r*np.sin(a), 0.))
                for s, r in [('C', 1.397), ('H', 2.481)] for a in np.arange(6)*np.pi/3]
        unit = 'angstrom'
    start = perf_counter()
    mol = Molecule(atom=atom, unit=unit, basis='def2-svp').build(
        eri='ri', auxbasis='def2-universal-jkfit',
        options={'ri_cache': False, 'short_range_exchange': 'ri'})
    grid = AOGrid.atom_centered(mol, n_radial=30, n_angular=110, with_grad=True)
    mf = RKS(mol, xc='cam-b3lyp', grid=grid).run(conv_tol=1e-9, max_cycle=100)
    assert mf.converged
    dipole = mf.dipole(basis='ao')
    initial = RTTDDFT(mf, interaction_ao=dipole).kick(axis='x', strength=.01)
    setup = perf_counter() - start
    print(name, 'SCF and preparation', setup, flush=True)

    def propagate(method, subdivision, count):
        rt = RTTDDFT(mf, interaction_ao=dipole)
        start = perf_counter()
        rt.run(dt/subdivision, count*subdivision, dm0=initial, propagator=method)
        return rt, perf_counter()-start

    cases = {'midpoint': ('midpoint', 1), 'extrapolated': ('extrapolated', 1),
             'half_step': ('extrapolated', 2)}
    # Count actual builds separately to keep instrumentation out of timings.
    for method in ('midpoint', 'extrapolated'):
        with patch.object(mf, 'get_fock_energy', wraps=mf.get_fock_energy) as builds:
            propagate(method, 1, 2)
            assert builds.call_count == (5 if method == 'midpoint' else 3)
    runs = {}
    elapsed = {key: [] for key in cases}
    order = list(cases)
    for i in range(repeats):
        for key in order[i%3:] + order[:i%3]:
            runs[key], seconds = propagate(*cases[key], steps)
            elapsed[key].append(seconds)
            print(name, key, seconds, flush=True)

    reference, ref_seconds = propagate('midpoint', 8, steps)
    record = dict(system=name, nao=mol.nao, workers=num_workers(), points=len(grid.weights),
                  dt=dt, steps=steps, setup_seconds=setup, reference_seconds=ref_seconds,
                  reference_dt=dt/8, times=reference.times[::8].tolist(), cases={})
    for key, (method, subdivision) in cases.items():
        rt = runs[key]
        np.testing.assert_allclose(rt.times[::subdivision], reference.times[::8], atol=1e-12)
        delta = rt.dms[::subdivision] - reference.dms[::8]
        density = np.linalg.norm(rt.ao_to_orth(delta), axis=(1,2))/np.sqrt(2*mol.nelec)
        error = np.max(abs(rt.dipoles[::subdivision]-reference.dipoles[::8]), axis=1)
        drift = abs(rt.energies-rt.energies[0])
        charge = max(abs(rt.electron_counts-mol.nelec))
        assert charge < 1e-9 and max(rt.orthogonality_errors) < 1e-9
        builds = 1 + steps*subdivision*(2 if method == 'midpoint' else 1)
        median = np.median(elapsed[key])
        record['cases'][key] = dict(
            steps=steps*subdivision, builds=builds, seconds=elapsed[key],
            ms_per_step=1000*median/(steps*subdivision), median_seconds=median,
            speedup=np.median(elapsed['midpoint'])/median, dipole_error=error.tolist(),
            max_dipole_error=max(error), max_relative_dm_error=max(density),
            max_energy_drift=max(drift), max_charge_error=charge,
            max_orthogonality_error=max(rt.orthogonality_errors))
        print(name, key, 'ms/step, dipole error, density error, energy drift',
              record['cases'][key]['ms_per_step'], max(error), max(density), max(drift), flush=True)
    (out / f'{name}.json').write_text(json.dumps(record, indent=2, default=float))


def plot(out, systems):
    import matplotlib.pyplot as plt
    colors = ['#405978', '#008577', '#c6702c']
    names = ['Midpoint', 'One build', 'One build, dt/2']
    fig, axes = plt.subplots(len(systems), 2, figsize=(10, 2.85*len(systems)+.75), squeeze=False)
    for (bars, err), system in zip(axes, systems):
        data = json.loads((out / f'{system}.json').read_text())
        values = [v['median_seconds'] for v in data['cases'].values()]
        bars.bar_label(bars.barh(names, values, color=colors, height=.57), fmt='%.3f', padding=4)
        bars.invert_yaxis()
        bars.set(xlim=(0, 1.3*max(values)), xlabel='Median time for the same interval (s)')
        bars.set_title(f"{system.title()}  /  {data['nao']} AOs  /  {data['steps']} base steps",
                       loc='left', weight='bold')
        for case, color in zip(data['cases'].values(), colors):
            err.semilogy(data['times'][1:], case['dipole_error'][1:], color=color, lw=2,
                         marker='.' if data['steps'] <= 16 else None)
        err.set(xlabel='Time (a.u.)', ylabel='Max. |Δμ| (a.u.)')
        err.set_title('Dipole error vs. midpoint at dt/8', loc='left')
        err.grid(axis='y', alpha=.25)
        for ax in (bars, err):
            ax.spines[['top','right']].set_visible(False)
    fig.suptitle(f"CAM-B3LYP / def2-SVP   ·   Short-range RI   ·   Base dt = {data['dt']} a.u.",
                 fontsize=14, weight='bold')
    fig.tight_layout(pad=1.5)
    fig.savefig(out / 'cam_rt_propagators.png', dpi=165)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--systems', nargs='+', choices=['water', 'benzene'], default=['water'])
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--dt', type=float, default=.05)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        for system in args.systems:
            n = args.steps or (8 if system == 'benzene' else 80)
            compare(system, args.out, n, args.repeat, args.dt)
    plot(args.out, args.systems)
