"""Tully dual-crossing scattering on both adiabatic surfaces.

Compare PyQED FSSH and Granucci–Persico EDC with a two-channel wavepacket.
References: Tully, JCP 93, 1061 (1990), doi:10.1063/1.459170;
Granucci and Persico, JCP 126, 134114 (2007), doi:10.1063/1.2715585.
Gaussian packets and finite-time channel integration adapt Tully's model.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyqed import num_workers
from pyqed.namd import FSSH, TullyDualAvoidedCrossing

MASS, CENTER, SIGMA = 2000., -12., 1.
MOMENTA = (18., 22., 28., 36.)
CHANNELS = ('R0', 'R1', 'T0', 'T1')


def duration(p):
    return int(np.ceil(1.45*(12*MASS/p + 16*MASS/np.sqrt(p*p-200))))


def wavepacket(p, refined):
    n, halfbox, dt = (4096, 80., .5) if refined else (3072, 72., 1.)
    x = np.linspace(-halfbox, halfbox, n, endpoint=False)
    dx = x[1]-x[0]
    model = TullyDualAvoidedCrossing()
    h = np.array([model.diabatic([r])[0] for r in x])
    e, u = np.linalg.eigh(h)
    # Choose the lower eigenvector with positive first diabatic component on the incident side.
    u[:, :, 0] *= np.where(u[:, 0, 0] < 0, -1., 1.)[:, None]
    psi = np.exp(-(x-CENTER)**2/(4*SIGMA**2)+1j*p*x)[:, None]*u[:, :, 0]
    psi /= np.sqrt((abs(psi)**2).sum()*dx)
    v = (u*np.exp(-.5j*dt*e)[:, None, :])@u.transpose(0, 2, 1)
    k = 2*np.pi*np.fft.fftfreq(n, dx)
    kinetic = np.exp(-.5j*dt*k**2/MASS)[:, None]
    for _ in range(round(duration(p)/dt)):
        psi = np.einsum('xab,xb->xa', v, psi)
        psi = np.fft.ifft(np.fft.fft(psi, axis=0)*kinetic, axis=0)
        psi = np.einsum('xab,xb->xa', v, psi)
    density = abs(np.einsum('xai,xa->xi', u, psi))**2*dx
    return dict(channels=np.r_[density[x<0].sum(axis=0), density[x>=0].sum(axis=0)].tolist(),
                central=float(density[abs(x)<6].sum()), edge=float(density[abs(x)>halfbox-6].sum()))


def initial(p, i):
    rng = np.random.default_rng(np.random.SeedSequence([941, int(p), i]))
    return rng.normal(CENTER, SIGMA), rng.normal(p, .5/SIGMA), int(rng.integers(1, 2**30))


def trajectory(args):
    p, i, scheme = args
    x, k, seed = initial(p, i)
    dyn = FSSH(TullyDualAvoidedCrossing(), 2, 1, mass=MASS, seed=seed, decoherence=scheme)
    dyn.sample(1, position=x, momentum=k).run(1., duration(p), nout=duration(p))
    q = dyn.positions.item()
    return p, i, scheme, 2*int(q>=0)+int(dyn.active_states[0]), q, dyn.hop_count, dyn.frustrated_hop_count


def interval(counts, n):
    # Marginal 95% Wilson intervals, including zero successes.
    z = 1.95996398454
    f = np.asarray(counts)/n
    mid = (f+z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(f*(1-f)/n+z*z/(4*n*n))/(1+z*z/n)
    return np.array([mid-half, mid+half])


def plot(data, output, sharc=None):
    import ultraplot as uplt
    from matplotlib.font_manager import findfont
    findfont('Arial', fallback_to_default=False)
    with uplt.rc.context({'font.family':'sans-serif','font.sans-serif':['Arial']}):
        fig, axes = uplt.subplots(nrows=2, ncols=2, refwidth=3.5, refheight=2.1, sharey=False)
        for j, ax in enumerate(axes):
            ax.plot(MOMENTA, [data['quantum'][str(p)]['fine']['channels'][j] for p in MOMENTA],
                    color='black', marker='o', label='Wavepacket')
            series = [(data, 'none', 'PyQED bare', -.6, '#2675a4', 'o'),
                      (data, 'edc', 'PyQED EDC', -.2, '#ca5827', 'o')]
            if sharc:
                series += [(sharc, 'none', 'SHARC bare', .2, '#2675a4', 's'),
                           (sharc, 'edc', 'SHARC EDC', .6, '#ca5827', 's')]
            for result, scheme, label, offset, color, marker in series:
                n = result['ntraj']
                c = np.array([result['counts'][str(p)][scheme][j] for p in MOMENTA])
                bounds = interval(c, n)
                ax.errorbar(np.array(MOMENTA)+offset, c/n, yerr=abs(bounds-c/n),
                            marker=marker, markerfacecolor='white' if result is sharc else color,
                            linestyle='none', capsize=2, color=color, label=label)
            ax.format(title=['Reflected · lower','Reflected · upper','Transmitted · lower','Transmitted · upper'][j],
                      xlabel='Incident momentum (a.u.)', ylabel='Probability', xticks=MOMENTA)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='b', ncols=5 if sharc else 3)
        for ext in ('png','pdf'):
            fig.savefig(output/f'tully_dual_scattering.{ext}', dpi=170)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--ntraj',type=int,default=64)
    args = parser.parse_args()
    if args.ntraj < 1: parser.error('ntraj must be positive')
    args.output.mkdir(parents=True,exist_ok=True)
    jobs = [(p,i,s) for p in MOMENTA for i in range(args.ntraj) for s in ('none','edc')]
    rows = []
    with ProcessPoolExecutor(max_workers=num_workers()) as pool:
        qjobs = {(p,b):pool.submit(wavepacket,p,b) for p in MOMENTA for b in (False,True)}
        quantum = {str(p):{s:qjobs[p,b].result() for s,b in [('coarse',False),('fine',True)]} for p in MOMENTA}
        (args.output/'quantum.json').write_text(json.dumps(quantum,indent=2))
        started = perf_counter()
        for row in pool.map(trajectory,jobs,chunksize=2):
            rows.append(row)
            if len(rows)%32==0: print(f'{len(rows)}/{len(jobs)} trajectories',flush=True)
    counts = {str(p):{s:np.bincount([r[3] for r in rows if r[0]==p and r[2]==s],minlength=4).tolist()
                      for s in ('none','edc')} for p in MOMENTA}
    data = dict(ntraj=args.ntraj, workers=num_workers(), quantum=quantum, counts=counts, channels=CHANNELS,
                trajectory_wall_seconds=perf_counter()-started)
    (args.output/'trajectories.json').write_text(json.dumps(rows))
    (args.output/'summary.json').write_text(json.dumps(data,indent=2))
    plot(data,args.output)


if __name__=='__main__':
    main()
