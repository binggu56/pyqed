"""Benchmark analytic GW/TDA FSSH on small molecules with two singlet excitations.

Run from the repository root with PYTHONPATH=. and BLAS/OpenMP threads at one.
Writes the trajectories, paired timings, accuracy checks and a diagnostic figure.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from pyqed.gw import GW, TDA
from pyqed.namd import FSSH
from pyqed.qchem import Molecule
from pyqed.units import au2fs


GEOMETRIES = {
    'h4': 'H 0 0 0; H .15 .2 1.55; H 2.8 .1 .4; H 3.1 -.2 1.85',
    'formaldehyde': 'C .04 .02 0; O -.03 .01 2.28; H 1.74 .07 -1.12; H -1.71 -.04 -1.15',
    'pyrazine': """N  0  0.000005  2.975168
C  0  2.021361  1.344752
C  0  2.021359 -1.344764
N  0 -0.000005 -2.975170
C  0 -2.021369 -1.344757
C  0 -2.021363  1.344765
H  0  3.897935  2.197044
H  0  3.897928 -2.197066
H  0 -3.897943 -2.197051
H  0 -3.897929  2.197070""",
}


def reference(molecule='h4'):
    atoms = GEOMETRIES[molecule]
    if molecule == 'pyrazine':
        # Move off symmetry to keep the same two singlets in the tracked window.
        displaced = []
        for i, row in enumerate(atoms.splitlines()):
            symbol, *coords = row.split()
            displaced.append((symbol, np.array(coords, dtype=float) + .02*np.sin(i + np.arange(3))))
        atoms = displaced
    mol = Molecule(atom=atoms, unit='bohr', basis='sto-3g').build(
                       eri='cd', options={'eri_screen_tol': 0., 'low_rank_tol': 1e-12})
    mf = mol.RHF().run(tol=1e-12)
    tda = TDA(GW(mf, freq_int='exact', eta=0.).run(), screening_energies='hf').run(
        nroots=2, tol=1e-9, return_vectors=True)
    if molecule == 'pyrazine':
        tda.max_memory = 400  # MB for the analytic response
    return tda


def benchmark(tda):
    directions = np.eye(tda.mol.natom*3)
    def separate():
        blocks = [tda._surface_response(modes=row[None]) for row in directions]
        return tuple(np.concatenate(parts, axis=-1) for parts in zip(*blocks))
    methods = dict(directional=separate, batched=tda._surface_response)
    times = {key: [] for key in methods}
    outputs = {}
    for repeat in range(5):
        for key in (list(methods) if repeat % 2 == 0 else list(methods)[::-1]):
            start = perf_counter()
            outputs[key] = methods[key]()
            if repeat:
                times[key].append(perf_counter()-start)
    differences = []
    for a, b in zip(outputs['directional'], outputs['batched']):
        b = b.reshape(a.shape)
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
        differences.append(float(np.max(abs(a-b))))
    return times, differences


def propagate(tda, dt_fs, steps, *, decoherence="edc"):
    pos = tda.mol.atom_coords().ravel()
    momentum = np.array([2., -3., 5., -2., 1., -5., 3., -1., 2., -3., 3., -2.])
    if pos.size != momentum.size:
        momentum = np.random.default_rng(7).normal(size=pos.size)
    dynamics = FSSH.from_method(tda, seed=7, decoherence=decoherence).sample(1, position=pos, momentum=momentum,
                                                    initial_state=1)
    times = []
    record = dynamics._record
    def timed_record(*args):
        record(*args)
        times.append(perf_counter())
    dynamics._record = timed_record
    dynamics.run(dt=dt_fs/au2fs, nt=steps)
    return dynamics, np.diff(times).tolist()


def check_derivatives(tda):
    """Compare analytic projections with displaced energies and signed overlaps."""
    from pyqed.qchem.tddft_nac import _assign_roots

    coords = tda.mol.atom_coords()
    direction = np.random.default_rng(27).normal(size=coords.shape)
    direction /= np.linalg.norm(direction)
    gradient, nac = tda._surface_response(modes=direction[None])
    scanner = tda.as_scanner()
    # Differencing divides the displaced-state errors by the step length.
    scanner.mf_kwargs.update(tol=1e-13, conv_tol_dm=1e-11, conv_tol_grad=1e-11)
    scanner.run_kwargs['tol'] = 1e-11
    checks = []
    for step in (1e-3, 2.5e-4, 6.25e-5):
        energies, overlaps = [], []
        for sign in (1, -1):
            other = scanner.point(coords + sign*step*direction)
            overlap = scanner.tracking_overlap({'tda': tda}, {'tda': other})
            order, phases = _assign_roots(overlap)
            energies.append(other._scf.e_tot + np.r_[0., other.e][order])
            overlaps.append(overlap[:, order] * phases)
        fd_gradient = (energies[0] - energies[1]) / (2*step)
        fd_nac = (overlaps[0] - overlaps[1]) / (2*step)
        checks.append(dict(step_bohr=step,
                           gradient_max_error=float(np.max(abs(fd_gradient-gradient[:, 0]))),
                           nac_max_error=float(np.max(abs(fd_nac-nac[:, :, 0])))))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--molecule', choices=GEOMETRIES, default='h4')
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--dt-fs', type=float, default=.01)
    parser.add_argument('--decoherence', choices=('edc', 'none'), default='edc')
    parser.add_argument('--check-derivatives', action='store_true',
                        help='Compare one direction against displaced energies and overlaps.')
    args = parser.parse_args()
    if args.steps < 1 or args.dt_fs <= 0:
        parser.error('steps and dt-fs must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    tda = reference(args.molecule)
    times, errors = benchmark(tda)
    report = dict(molecule=args.molecule, response_seconds=times, gradient_and_nac_max_difference=errors,
                  decoherence=args.decoherence, dt_fs=args.dt_fs, steps=args.steps, integral_workers=tda.mol.workers)
    if args.check_derivatives:
        report['displaced_reference'] = check_derivatives(tda)
    trajectories = []
    for label, refinement in [('coarse', 1), ('fine', 2)]:
        dyn, elapsed = propagate(tda, args.dt_fs/refinement, args.steps*refinement, decoherence=args.decoherence)
        trajectories.append(dyn)
        drift = (dyn.energy_history-dyn.energy_history[0])[:, 0]
        report[label] = dict(step_seconds=elapsed, max_energy_drift_ha=float(max(abs(drift))),
                             norm_error=float(np.max(abs(dyn.population_history.sum(axis=1)-1))),
                             hops=dyn.hop_count, frustrated=dyn.frustrated_hop_count)
        np.savez(args.output/f'{label}.npz', time_fs=dyn.times*au2fs, energy=dyn.energy_history,
                 positions=dyn.position_history, momenta=dyn.momentum_history,
                 states=dyn.active_state_history, amplitudes=dyn.amplitude_history)
    coarse, fine = trajectories
    report['max_population_difference'] = float(np.max(abs(coarse.population_history-fine.population_history[::2])))
    (args.output/'benchmark.json').write_text(json.dumps(report, indent=2))
    import ultraplot as uplt
    from matplotlib.font_manager import findfont
    findfont('Arial', fallback_to_default=False)
    with uplt.rc.context({'font.family': 'sans-serif', 'font.sans-serif': ['Arial']}):
        fig, axes = uplt.subplots(ncols=3, refwidth=3.0, refheight=2.45, sharey=False, sharex=False)
        axes[0].bar([0, 1], [1000*np.median(v) for v in times.values()], color='#286799')
        axes[0].format(xticks=[0, 1], xticklabels=['One direction\nat a time','Batched'], ylabel='Response time (ms)')
        for dyn, label in zip(trajectories, ('Full step', 'Half step')):
            axes[1].plot(dyn.times*au2fs, dyn.population_history[:, 2], label=label)
            axes[2].plot(dyn.times*au2fs, (dyn.energy_history-dyn.energy_history[0])[:, 0], label=label)
        axes[1].format(xlabel='Time (fs)', ylabel='S2 population')
        axes[2].format(xlabel='Time (fs)', ylabel='Energy drift (Hartree)')
        axes[1].legend(loc='upper left', ncols=1)
        fig.format(suptitle=f'{args.molecule.capitalize()} · GW/TDA surface hopping · initial S1 · {args.decoherence}')
        fig.savefig(args.output/f'{args.molecule}_gw_tda_fssh.png', dpi=180)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
