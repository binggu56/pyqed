"""Compare equal-duration runs from pyrazine_gw_tda_throughput.py.

Example: python benchmarks/pyrazine_gw_tda_timestep.py OUTPUT RUN1 RUN2 RUN3
The finest run is the reference. All timesteps must be multiples of it.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(output, runs):
    import ultraplot as uplt
    from matplotlib.font_manager import findfont

    reports = {p: json.loads((p / 'throughput.json').read_text()) for p in runs}
    runs = sorted(runs, key=lambda p: reports[p]['dt_fs'])
    refdir = runs[0]
    ref = reports[refdir]
    duration = ref['dt_fs'] * ref['steps']
    summary = []
    findfont('Arial', fallback_to_default=False)
    with uplt.rc.context({'font.family': 'sans-serif', 'font.sans-serif': ['Arial']}):
        fig, axes = uplt.subplots(ncols=2, refwidth=3.4, refheight=2.35, sharey=False)
        for path in runs:
            run = reports[path]
            dt = run['dt_fs']
            t = np.arange(run['steps'] + 1) * dt
            stride = round(dt / ref['dt_fs'])
            if (run['workers'] != ref['workers'] or run['device'] != ref['device']
                    or not np.isclose(t[-1], duration)
                    or not np.isclose(stride * ref['dt_fs'], dt)):
                raise ValueError(f'Incompatible reference time grid or ensemble in {path}')
            drift, pop_error, position_error, state_mismatch = [], [], [], []
            max_transfer = 0.0
            final_transfer = []
            for i in range(run['workers']):
                with (np.load(refdir / f'trajectory-{i}.npz') as fine,
                      np.load(path / f'trajectory-{i}.npz') as data):
                    for key in ('positions', 'momenta', 'populations', 'states'):
                        np.testing.assert_array_equal(data[key][0], fine[key][0])
                    initial_state = int(data['states'][0].item())
                    transfer = 1 - data['populations'][:, initial_state]
                    max_transfer = max(max_transfer, float(transfer.max()))
                    final_transfer.append(transfer[-1])
                    drift.append(abs(data['energy'] - data['energy'][0]).reshape(len(t), -1).max(axis=1))
                    pop_error.append(abs(data['populations'] - fine['populations'][::stride]).max(axis=-1))
                    position_error.append(abs(data['positions'] - fine['positions'][::stride]).max())
                    state_mismatch.append(np.any(data['states'] != fine['states'][::stride]))
            max_drift = np.max(drift, axis=0)
            max_pop = np.max(pop_error, axis=0)
            label = f'{dt:g} fs'
            line, = axes[0].plot(t, max_drift * 1e6, label=label)
            if path != refdir:
                axes[1].plot(t, max_pop, label=label, color=line.get_color())
            summary.append(dict(dt_fs=dt, duration_fs=duration, workers=run['workers'],
                                elapsed_s=run['elapsed_s'], max_drift_ha=float(max_drift.max()),
                                max_population_error=float(max_pop.max()), max_transfer=max_transfer,
                                max_position_error_bohr=float(np.max(position_error)),
                                mean_final_transfer=float(np.mean(final_transfer)),
                                mismatched_state_histories=int(np.sum(state_mismatch)),
                                hops=sum(r['hops'] for r in run['rows']),
                                frustrated_hops=sum(r['frustrated_hops'] for r in run['rows'])))
        for ax, ylabel in zip(axes, ['Max. absolute energy drift (μHa)', 'Max. absolute population difference']):
            ax.format(xlabel='Time (fs)', ylabel=ylabel)
        axes[0].legend(loc='upper right', ncols=1)
        axes[1].legend(loc='upper left', ncols=1)
        output.mkdir(parents=True, exist_ok=True)
        for ext in ('png', 'pdf'):
            fig.savefig(output / f'pyrazine_gw_tda_timestep.{ext}', dpi=180)
    (output / 'timestep.json').write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('runs', nargs='+', type=Path)
    args = parser.parse_args()
    compare(args.output, args.runs)
