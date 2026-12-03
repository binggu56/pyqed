"""Replay recorded SHARC hopping draws in PyQED on the same initial conditions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
from pyqed import num_workers
from pyqed.namd import FSSH, TullyDualAvoidedCrossing
from benchmarks.sharc_tully.run import EDC_CONSTANT, run_one
from benchmarks.tully_dual_scattering import MASS, MOMENTA, duration, initial


def trace(path):
    steps = path.read_text().split('! 0 Step')[1:]
    rows = []
    for index, block in enumerate(steps):
        if int(block.splitlines()[1]) != index:
            raise ValueError('Nonconsecutive SHARC steps')
        def fields(label, n):
            return block.split(label, 1)[1].split(None, n)[:n]
        state = int(fields('! 8 states (diag, MCH)', 1)[0])-1
        draw = float(fields('! 9 Random number', 1)[0])
        probs = fields('! 6 Hopping Probabilities (diag)', 2)
        x = float(fields('! 11 Geometry in a.u.', 1)[0])
        rows.append((state, draw, sum(map(float, probs)), x))
    return np.array(rows)


class RecordedDraws:
    def __init__(self, draws):
        self.draws = iter(draws)

    def random(self):
        return next(self.draws)


def replay(job, executable):
    p, index, scheme = job
    sharc = run_one(job, executable, read_trace=trace)
    nt = duration(p)
    if len(sharc) != nt+1:
        raise ValueError('Incomplete SHARC history')
    x, k, seed = initial(p, index)
    d = FSSH(TullyDualAvoidedCrossing(), 2, 1, mass=MASS, seed=seed, decoherence=scheme, edc_constant=EDC_CONSTANT)
    d.sample(1, position=x, momentum=k)
    d._rngs = [RecordedDraws(sharc[1:, 1])]
    probs = [0.]
    coherent_active = [1.]
    def record(previous, amplitudes, state, column):
        coherent_active.append(float(abs(amplitudes[state])**2))
        values = FSSH.hop_probabilities(previous, amplitudes, state, column)
        probs.append(float(values.sum()))
        return values
    d.hop_probabilities = record
    d.run(1., nt)
    states = d.active_state_history[:, 0]
    different = np.flatnonzero(states != sharc[:, 0])
    row = dict(momentum=p, index=index, scheme=scheme,
               sharc_channel=int(sharc[-1, 0])+2*int(sharc[-1, 3]>=0),
               replay_channel=int(states[-1])+2*int(d.positions.item()>=0),
               first_difference=None)
    if different.size:
        j = int(different[0])
        old_pop = abs(d.amplitude_history[j-1, 0, states[j-1]])**2
        # SHARC's two-state finite-step probability, evaluated on PyQED's coefficients before EDC.
        finite_step = max(0., 1.-coherent_active[j]/old_pop) if old_pop else 0.
        row['first_difference'] = dict(step=j, x=float(sharc[j, 3]), draw=float(sharc[j, 1]),
                                       sharc_probability=float(sharc[j, 2]), pyqed_probability=probs[j],
                                       pyqed_population_loss=float(finite_step))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('reference', type=Path, help='Directory of original PyQED trajectories.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    py = json.loads((args.reference/'trajectories.json').read_text())
    native = {tuple(r[:3]): r[3] for r in py}
    if len(native) != len(py):
        raise ValueError('Duplicate PyQED trajectory identifiers')
    ref_path = args.reference/'sharc.json'
    reference = {}
    if ref_path.exists():
        sh = json.loads(ref_path.read_text())
        if sh.get('sampling') != 'ordinary FSSH' or sh.get('edc_scheme') != 'edc_legacy':
            raise ValueError('Use a reference with ordinary FSSH and amplitude-decay EDC.')
        # Older archives never verified the loaded EDC parameter. Only their bare runs qualify.
        reference = {tuple(r[:3]): r[3] for r in sh['rows']
                     if r[2]=='none' or sh.get('edc_constant')==EDC_CONSTANT}
    exe = args.executable.resolve()
    for scheme in ('none', 'edc'):
        run_one((36., 0, scheme), exe, check_algorithm=True)
    jobs = sorted(native, key=lambda job: (job[0]!=36., job[2]!='edc', job[0], job[1]))
    rows = []
    with ProcessPoolExecutor(max_workers=num_workers()) as pool:
        for job, row in zip(jobs, pool.map(partial(replay, executable=exe), jobs), strict=True):
            if job in reference and row['sharc_channel'] != reference[job]:
                raise ValueError(f'SHARC failed to reproduce its original channel for {job}')
            row['native_channel'] = native[job]
            rows.append(row)
            if len(rows)%64==0:
                print(f'{len(rows)}/{len(jobs)}, last group {job[0]} {job[2]}', flush=True)
                (args.output/'replay.json').write_text(json.dumps(rows, indent=2))
    (args.output/'replay.json').write_text(json.dumps(rows, indent=2))
    plot(rows, args.output)


def plot(rows, output):
    import ultraplot as uplt
    from matplotlib.font_manager import findfont
    findfont('Arial', fallback_to_default=False)
    with uplt.rc.context({'font.family':'sans-serif','font.sans-serif':['Arial']}):
        fig, axes = uplt.subplots(ncols=2, refwidth=3.4, refheight=2.6)
        for ax, scheme in zip(axes, ('none', 'edc')):
            for key, label, marker, offset in [
                ('native_channel', 'PyQED · original draws', 'o', -.35),
                ('replay_channel', 'PyQED · SHARC draws', 's', 0),
                ('sharc_channel', 'SHARC', 'x', .35),
            ]:
                fractions = [np.mean([r[key]==3 for r in rows if r['momentum']==p and r['scheme']==scheme])
                             for p in MOMENTA]
                ax.plot(np.array(MOMENTA)+offset, fractions, marker=marker, ls='none', label=label)
            ax.format(title='Bare FSSH' if scheme=='none' else 'FSSH with EDC',
                      xlabel='Incident momentum (a.u.)', xticks=MOMENTA, xlim=(17., 37.),
                      ylabel='Upper-state transmission', ylim=(-.03,1))
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='b', ncols=3)
        fig.savefig(output/'tully_shared_draws.png', dpi=180)


if __name__ == '__main__':
    main()
