"""Time independent pyrazine GW/TDA trajectories with CPU or CUDA surface response."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import json
import multiprocessing
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from pyqed import num_workers
from pyqed.units import au2fs


def trajectory(index, steps, output, device="cpu", dt_fs=.01):
    from pyqed.namd import FSSH
    from examples.namd.gw_tda_fssh import reference
    start = perf_counter()
    seed = np.random.SeedSequence([718, index])
    momenta, hopping = seed.spawn(2)
    with (output/f'trajectory-{index}.log').open('w') as log, redirect_stdout(log):
        tda = reference('pyrazine')
        dyn = FSSH.from_method(tda, device=device, seed=int(hopping.generate_state(1)[0]))
        dyn.sample(1, momentum=np.random.default_rng(momenta).normal(size=dyn.ndim), initial_state=1)
        times, forces, couplings = [], [], []
        record = dyn._record
        def timed_record(*args):
            record(*args)
            frame, transform = dyn._scanners[0].frame, dyn._state_transforms[0]
            forces.append(-(transform**2).T @ frame['grads'])
            couplings.append(np.einsum('ia,ijx,jb->abx', transform, frame['nac'], transform))
            times.append(perf_counter())
        dyn._record = timed_record
        dyn.run(dt_fs/au2fs, steps)
    np.savez(output/f'trajectory-{index}.npz', energy=dyn.energy_history, forces=forces,
             nac=couplings, populations=dyn.population_history, states=dyn.active_state_history,
             positions=dyn.position_history, momenta=dyn.momentum_history)
    return dict(index=index, device=device, pid=os.getpid(), integral_workers=tda.mol.workers, start=start, frames=times,
                hops=dyn.hop_count, frustrated_hops=dyn.frustrated_hop_count,
                max_drift_ha=float(np.max(abs(dyn.energy_history-dyn.energy_history[0]))))


def trajectory_group(indices, *, steps, output, device, visible_device, dt_fs):
    # Select the GPU before any optional chemistry backend initializes CUDA.
    os.environ['CUDA_VISIBLE_DEVICES'] = visible_device
    return [trajectory(i, steps, output, device, dt_fs) for i in indices]


def compare(output, previous, report):
    import ultraplot as uplt
    from matplotlib.font_manager import findfont

    old = json.loads((previous/'throughput.json').read_text())
    if any(report[key] != old[key] for key in ('workers', 'steps', 'dt_fs')):
        raise ValueError('Match worker counts, trajectory lengths and time steps')
    labels = ['Before', 'After']
    if old.get('device', 'cpu') != report.get('device', 'cpu'):
        labels = [old.get('device', 'cpu').upper(), report.get('device', 'cpu').upper()]
    errors = {}
    for i in range(report['workers']):
        with np.load(previous/f'trajectory-{i}.npz') as ref, np.load(output/f'trajectory-{i}.npz') as new:
            # Identical geometry histories imply identical inputs to the warm-started solver.
            equal_frames = np.all(new['positions'] == ref['positions'], axis=(1, 2))
            same_input = np.logical_and.accumulate(equal_frames)
            np.testing.assert_array_equal(new['states'], ref['states'])
            for name in ('positions', 'populations'):
                np.testing.assert_allclose(new[name], ref[name], atol=1e-9, rtol=1e-10)
            for name in new.files:
                if not np.isfinite(new[name]).all() or not np.isfinite(ref[name]).all():
                    raise ValueError(f'Nonfinite {name} in trajectory {i}')
                np.testing.assert_allclose(new[name][same_input], ref[name][same_input], atol=1e-9, rtol=1e-10)
                errors[name] = max(errors.get(name, 0.), float(np.max(np.abs(new[name]-ref[name]))))
    (output/'max_differences.json').write_text(json.dumps(errors, indent=2))
    findfont('Arial', fallback_to_default=False)
    with uplt.rc.context({'font.family':'sans-serif', 'font.sans-serif':['Arial']}):
        fig, axes = uplt.subplots(ncols=2, refwidth=3.1, refheight=2.3, sharey=False)
        for ax, key, label in zip(axes, ('propagation_steps_per_s', 'completed_per_hour'),
                                  ('Aggregate nuclear steps per second',
                                   f"Completed {report['steps']*report['dt_fs']:.2f} fs trajectories per hour")):
            ax.bar([0,1], [old[key],report[key]], color=['#808080','#226e95'])
            ax.format(xticks=[0,1], xticklabels=labels, ylabel=label, ylim=(0,None))
        fig.savefig(output/'pyrazine_gw_tda_throughput.png', dpi=170)
        fig.savefig(output/'pyrazine_gw_tda_throughput.pdf')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'mixed'), default='cpu',
                        help='mixed assigns trajectory 0 to the first GPU and the rest to CPU workers')
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--dt-fs', type=float, default=.01, help='Nuclear timestep in fs')
    parser.add_argument('--compare', type=Path, help='Matched baseline output directory')
    args = parser.parse_args()
    if args.steps < 1: parser.error('steps must be positive')
    if not np.isfinite(args.dt_fs) or args.dt_fs <= 0: parser.error('dt-fs must be finite and positive')
    args.output.mkdir(parents=True, exist_ok=True)
    workers = num_workers()
    started = perf_counter()
    devices = [''] * workers
    if args.device != 'cpu':
        import cupy as cp
        count = cp.cuda.runtime.getDeviceCount()
        if count == 0:
            raise RuntimeError('CUDA requested but no devices are visible.')
        mask = os.environ.get('CUDA_VISIBLE_DEVICES')
        visible = mask.split(',') if mask else [str(i) for i in range(count)]
        if args.device == 'mixed':
            if workers < 2:
                parser.error('mixed execution requires at least two workers')
            devices[0] = visible[0]
        else:
            devices = visible[:min(count, workers)]
    with ProcessPoolExecutor(len(devices), mp_context=multiprocessing.get_context('spawn'),
                             initializer=num_workers, initargs=(1,)) as pool:
        futures = [pool.submit(trajectory_group, range(lane, workers, len(devices)),
                               steps=args.steps, output=args.output, device='cuda' if visible else 'cpu',
                               visible_device=visible, dt_fs=args.dt_fs)
                   for lane, visible in enumerate(devices)]
        rows = [row for future in futures for row in future.result()]
    elapsed = perf_counter()-started
    # Elapsed ensemble window from the first initial frame to the last final frame.
    # Sequential trajectories on one device include intervening reference setups.
    stage_wall = max(r['frames'][-1] for r in rows)-min(r['frames'][0] for r in rows)
    report = dict(device=args.device, concurrent_trajectories=len(devices), workers=workers, steps=args.steps, dt_fs=args.dt_fs, rows=rows, elapsed_s=elapsed,
                  completed_per_hour=workers*3600/elapsed, propagation_steps_per_s=workers*args.steps/stage_wall)
    (args.output/'throughput.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    if args.compare:
        compare(args.output, args.compare, report)


if __name__ == '__main__':
    main()
