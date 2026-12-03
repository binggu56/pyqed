"""Matched PWA FSSH passage through a small S1–S2 gap in pyrazine (atomic units)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import numpy as np
from pyqed import num_workers
from pyqed.units import au2fs
from pyqed.namd import FSSH
from pyqed.gw import GW, TDA
from pyqed.qchem import Molecule


def reference(basis, max_memory):
    geometry = np.array([
        [0, .000005, 2.975168], [0, 2.021361, 1.344752], [0, 2.021359, -1.344764],
        [0, -.000005, -2.975170], [0, -2.021369, -1.344757], [0, -2.021363, 1.344765],
        [0, 3.897935, 2.197044], [0, 3.897928, -2.197066],
        [0, -3.897943, -2.197051], [0, -3.897929, 2.197070]])
    geometry += .02*np.sin(np.arange(10)[:, None] + np.arange(3))
    mol = Molecule(atom=list(zip('NCCNCCHHHH', geometry)), unit='bohr',
                   basis=basis).build(eri='cd', options={'eri_screen_tol': 0., 'low_rank_tol': 1e-12})
    mf = mol.RHF().run(tol=1e-12)
    tda = TDA(GW(mf, freq_int='exact', eta=0.).run(), screening_energies='hf').run(
        nroots=2, tol=1e-9, return_vectors=True)
    tda.max_memory = max_memory
    return tda


def run(path, seed, dt, duration, basis, max_memory, response_method):
    prefix = path / f'seed-{seed}_dt-{dt:g}'
    with Path(f'{prefix}.log').open('w') as log, redirect_stdout(log):
        start = perf_counter()
        tda = reference(basis, max_memory)
        tda.nac_method = 'pwa'
        dyn = FSSH.from_method(tda, seed=seed, response_method=response_method)
        energy, grads, _ = dyn.electronic_driver(tda.mol.atom_coords())
        g = grads[2] - grads[1]
        gap = energy[2] - energy[1]
        direction = -g / np.linalg.norm(g)
        position = dyn.default_position + .25 * gap / np.linalg.norm(g) * direction
        momentum = dyn.mass * .0012 * direction
        dyn.sample(1, position=position, momentum=momentum, initial_state=2)
        probabilities, energies = [], []
        hop = dyn.hop_probabilities
        record = dyn._record

        def save_probability(*args):
            p = hop(*args)
            probabilities.append(p.copy())
            return p

        def save_frame(time, positions, momenta, amplitudes, active_states, state_energies):
            energies.append(state_energies[0].copy())
            record(time, positions, momenta, amplitudes, active_states, state_energies)

        dyn.hop_probabilities = save_probability
        dyn._record = save_frame
        step_start = perf_counter()
        dyn.run(dt/au2fs, round(duration/dt))
        elapsed = perf_counter()-start
        np.savez(f'{prefix}.npz', basis=basis, max_memory_mb=max_memory, response_method=response_method,
                 times=dyn.times*au2fs, states=dyn.active_state_history[:, 0],
                 energy=dyn.energy_history[:, 0], populations=dyn.population_history,
                 probabilities=probabilities, positions=dyn.position_history[:, 0],
                 momenta=dyn.momentum_history[:, 0], energies=energies,
                 frustrated=dyn.frustrated_hop_count, hops=dyn.hop_count,
                 wall_s=elapsed, propagation_s=perf_counter()-step_start)


def compare(path, seeds, steps):
    import ultraplot as uplt
    from matplotlib.font_manager import findfont
    findfont('Arial', fallback_to_default=False)
    report = []
    with uplt.rc.context({'font.family':'sans-serif', 'font.sans-serif':['Arial']}):
        fig, axes = uplt.subplots(nrows=len(seeds), ncols=3, refwidth=2.65,
                                  refheight=1.7, sharex=True, sharey=False)
        for row, seed in enumerate(seeds):
            cases = {}
            for dt, style in zip(steps, ('-', '--')):
                with np.load(path/f'seed-{seed}_dt-{dt:g}.npz') as archive:
                    data = {key: archive[key] for key in archive}
                cases[dt] = data
                t, s = data['times'], data['states']
                changes = np.flatnonzero(np.diff(s))+1
                axes[row, 0].plot(t, data['populations'][:, 1], ls=style, label=f'{dt:g} fs')
                axes[row, 1].plot(t, s, drawstyle='steps-post', ls=style)
                axes[row, 2].plot(t, (data['energy']-data['energy'][0])*1e6, ls=style)
                report.append(dict(seed=seed, dt_fs=dt, hops=[
                    dict(time_fs=float(t[k]), initial=int(s[k-1]), final=int(s[k])) for k in changes],
                    frustrated=int(data['frustrated']), wall_s=float(data['wall_s']),
                    min_gap_ha=float(np.min(abs(np.diff(data['energies'][:, 1:], axis=1)))),
                    max_energy_deviation_ha=float(max(abs(data['energy']-data['energy'][0])))))
            fine, coarse = (cases[dt] for dt in steps)
            np.testing.assert_allclose(coarse['times'], fine['times'][::2], atol=1e-12)
            for key in ('positions', 'momenta', 'energies', 'populations', 'states'):
                np.testing.assert_allclose(coarse[key][0], fine[key][0], atol=1e-10, rtol=0)
            # Compare conditional leaving probabilities over the same physical interval,
            # up to the first accepted hop in either run, including its decision.
            fine_states, coarse_states = fine['states'], coarse['states']
            survival_errors = []
            for k, p in enumerate(coarse['probabilities']):
                if fine_states[2*k] != 2 or fine_states[2*k+1] != 2 or coarse_states[k] != 2:
                    break
                fine_survival = np.prod(1-fine['probabilities'][2*k:2*k+2].sum(axis=1))
                survival_errors.append(abs((1-p.sum()) - fine_survival))
                if fine_states[2*k+2] != 2 or coarse_states[k+1] != 2:
                    break
            report[-1]['pre_hop_intervals'] = len(survival_errors)
            report[-1]['max_interval_probability_difference'] = max(survival_errors, default=None)
            report[-1]['max_population_difference'] = float(abs(coarse['populations']-fine['populations'][::2]).max())
            report[-1]['final_population_difference'] = float(abs(coarse['populations'][-1]-fine['populations'][-1]).max())
            axes[row, 0].format(ylabel=f'Seed {seed}\nS1 population')
            axes[row, 1].format(ylabel='Active state', yticks=[1,2], ylim=(.85,2.15))
            axes[row, 2].format(ylabel='Energy change (μHa)')
        axes[0, 0].legend(loc='upper right', ncols=1)
        for ax in axes[-1, :]:
            ax.format(xlabel='Time (fs)')
        for ext in ('png','pdf'):
            fig.savefig(path/f'pyrazine_midpoint_hops.{ext}', dpi=180)
    (path/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))


def ensemble_comparison(path, seeds, steps):
    """Resample complete matched seed pairs, keeping time correlations intact."""
    import ultraplot as uplt
    from matplotlib.font_manager import findfont

    groups = []
    for dt in steps:
        runs = []
        for seed in seeds:
            with np.load(path/f'seed-{seed}_dt-{dt:g}.npz') as archive:
                run = {k: archive[k] for k in archive}
            assert all(np.isfinite(v).all() for v in run.values())
            np.testing.assert_allclose(run['populations'].sum(axis=1), 1, atol=1e-10)
            assert np.count_nonzero(np.diff(run['states'])) == run['hops']
            runs.append(run)
        groups.append(runs)
    fine, coarse = groups
    for a, b in zip(fine, coarse):
        np.testing.assert_allclose(a['times'][::2], b['times'], atol=1e-12)
        for key in ('positions', 'momenta', 'energies', 'populations', 'states'):
            np.testing.assert_allclose(a[key][0], b[key][0], atol=1e-10, rtol=0)
    times = coarse[0]['times']
    s1 = [np.stack([r['populations'][::stride, 1] for r in group])
          for stride, group in zip((2, 1), groups)]
    diff = s1[1] - s1[0]
    mean = diff.mean(axis=0)
    indices = np.random.default_rng(8715).integers(len(seeds), size=(12000, len(seeds)))
    boot = diff[indices].mean(axis=1)
    radius = np.quantile(abs(boot-mean).max(axis=1), .95)
    peak = int(abs(mean).argmax())
    tolerance = .02
    report = dict(seeds=seeds, dt_fs=steps, duration_fs=float(times[-1]),
                  tolerance=tolerance, pairs=len(seeds), bootstrap_replicates=len(boot),
                  peak_abs_mean_S1_difference=float(abs(mean[peak])), peak_time_fs=float(times[peak]),
                  signed_difference_at_peak=float(mean[peak]), simultaneous_band_radius=float(radius),
                  final_S1_difference=float(mean[-1]),
                  final_difference_percentile_ci=np.quantile(boot[:, -1], [.025, .975]).tolist(),
                  inside_tolerance_band=bool(abs(mean).max()+radius < tolerance),
                  steps=[], pre_hop=[])
    for key, values in (
        ('hops_per_trajectory', [int(b['hops'])-int(a['hops']) for a,b in zip(fine,coarse)]),
        ('final_active_S1_fraction', [int(b['states'][-1]==1)-int(a['states'][-1]==1)
                                     for a,b in zip(fine,coarse)])):
        delta = np.asarray(values)
        report[key] = dict(coarse_minus_fine=float(delta.mean()),
            paired_percentile_ci=np.quantile(delta[indices].mean(axis=1), [.025,.975]).tolist())
    findfont('Arial', fallback_to_default=False)
    with uplt.rc.context({'font.family':'sans-serif', 'font.sans-serif':['Arial']}):
        fig, axes = uplt.subplots(nrows=2, ncols=2, refwidth=3.3, refheight=2.0,
                                  sharex=True, sharey=False)
        for group, dt, color in zip(groups, steps, ('#296287', '#c46026')):
            pop = np.stack([r['populations'][:, 1] for r in group])
            active = np.stack([r['states']==1 for r in group])
            delta_e = np.stack([abs(r['energy']-r['energy'][0]) for r in group])
            peak_e = delta_e.max(axis=1)
            hops = [int(r['hops']) for r in group]
            t = group[0]['times']
            axes[0,0].plot(t, pop.mean(axis=0), color=color, label=f'{dt:g} fs')
            axes[1,0].plot(t, active.mean(axis=0), color=color, drawstyle='steps-post')
            axes[1,1].plot(t, delta_e.mean(axis=0)*1e6, color=color)
            report['steps'].append(dict(dt_fs=dt, mean_final_S1=float(pop[:, -1].mean()),
                peak_mean_S1=float(pop.mean(axis=0).max()), final_active_S1=int(active[:, -1].sum()),
                hops_by_seed=hops, total_hops=sum(hops), trajectories_with_hops=sum(v>0 for v in hops),
                frustrated=sum(int(r['frustrated']) for r in group),
                mean_peak_energy_deviation_uHa=float(peak_e.mean()*1e6),
                max_energy_deviation_uHa=float(peak_e.max()*1e6),
                mean_propagation_s=float(np.mean([r['propagation_s'] for r in group]))))
        # Prior to a hop all seeds follow one deterministic path for each dt.
        # Save one comparison per physical interval, with its seed coverage.
        for k in range(len(times)-1):
            departures = []
            for a, b in zip(fine, coarse):
                if np.all(a['states'][:2*k+2]==2) and np.all(b['states'][:k+1]==2):
                    pf = 1-np.prod(1-a['probabilities'][2*k:2*k+2].sum(axis=1))
                    pc = b['probabilities'][k].sum()
                    departures.append((pf, pc))
            if not departures:
                break
            pf, pc = np.mean(departures, axis=0)
            report['pre_hop'].append(dict(end_fs=float(times[k+1]), pairs=len(departures),
                                          fine=float(pf), coarse=float(pc), difference=float(pc-pf)))
        intervals = report['pre_hop']
        if intervals:
            for key in ('fine', 'coarse'):
                cumulative = 1-np.cumprod([1-v[key] for v in intervals])
                for v, prob in zip(intervals, cumulative):
                    v[key+'_first_hop_cdf'] = float(prob)
        ax = axes[0,1]
        ax.fill_between(times, mean-radius, mean+radius, color='#7397ac', alpha=.25)
        ax.plot(times, mean, color='#24465b')
        for limit in (-tolerance, tolerance):
            ax.axhline(limit, color='gray', ls=':', lw=1)
        axes[0,0].format(ylabel='Mean S1 population')
        axes[0,0].legend(loc='upper right', ncols=1)
        ax.format(ylabel='S1 difference (coarse − fine)')
        axes[1,0].format(ylabel='Fraction active on S1', xlabel='Time (fs)')
        axes[1,1].format(ylabel='Mean |energy change| (μHa)', xlabel='Time (fs)')
        for ext in ('png','pdf'):
            fig.savefig(path/f'pyrazine_midpoint_refinement.{ext}', dpi=180)
    (path/'ensemble.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 718])
    parser.add_argument('--dt', nargs=2, type=float, default=[.01, .02], metavar=('FINE','COARSE'))
    parser.add_argument('--duration', type=float, default=.4)
    parser.add_argument('--basis', default='def2-svp')
    parser.add_argument('--response-method', choices=('adjoint', 'forward'), default='adjoint')
    parser.add_argument('--max-memory', type=float, default=16000, help='response memory budget per trajectory (MB)')
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    if not (0 < args.dt[0] and np.isclose(args.dt[1], 2*args.dt[0])):
        parser.error('coarse step must be twice the positive fine step')
    if args.duration <= 0 or not np.isclose(args.duration/args.dt[1], round(args.duration/args.dt[1])):
        parser.error('duration must be a positive multiple of the coarse step')
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('seeds must be unique')
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        with ProcessPoolExecutor(max_workers=min(num_workers(), 2*len(args.seeds)),
                mp_context=multiprocessing.get_context('spawn'), initializer=num_workers, initargs=(1,)) as pool:
            jobs = [pool.submit(run, args.output, seed, dt, args.duration, args.basis, args.max_memory, args.response_method)
                    for seed in args.seeds for dt in args.dt]
            for job in jobs:
                job.result()
    if len(args.seeds) > 2:
        ensemble_comparison(args.output, args.seeds, args.dt)
    else:
        compare(args.output, args.seeds, args.dt)
