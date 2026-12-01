"""Five adiabatic singlet surfaces along the dimensionless pyrazine 6a coordinate.

Run from the repository root with PYTHONPATH=. and BLAS threads limited to one.
Positive Q increases the N--N distance. Point files allow independent runs.
"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from pyqed import num_workers
from pyqed.gw import GW, BSE
from pyqed.qchem import Molecule, RKS
from pyqed.units import au2ev
# PBE0/6-31G* equilibrium coordinates (bohr), in the scan orientation.
SYMBOLS = np.array(['N', 'C', 'C', 'N', 'C', 'C', 'H', 'H', 'H', 'H'])
EQUILIBRIUM = np.array([
    [ 0.000000000000,  2.655491014305,  0.000000000000],
    [ 2.132837460992,  1.316822430893,  0.000000000000],
    [ 2.132837460992, -1.316822430893,  0.000000000000],
    [ 0.000000000000, -2.655491014305,  0.000000000000],
    [-2.132837460992, -1.316822430893,  0.000000000000],
    [-2.132837460992,  1.316822430893,  0.000000000000],
    [ 3.898085988954,  2.372623841630,  0.000000000000],
    [ 3.898085988954, -2.372623841630,  0.000000000000],
    [-3.898085988954, -2.372623841630,  0.000000000000],
    [-3.898085988954,  2.372623841630,  0.000000000000],
])
# dR/dQ for dimensionless mode 6a (605.1944 cm^-1), in the same atom order.
MODE_6A = np.array([
    [-0.000000059008,  0.067847468808,  0.000000186057],
    [-0.035404021119,  0.005325129397, -0.000000227636],
    [-0.035405089480, -0.005324313071, -0.000000004931],
    [-0.000000602183, -0.067847812804,  0.000000136513],
    [ 0.035404858485, -0.005324271512, -0.000000219637],
    [ 0.035404975496,  0.005323834110,  0.000000039653],
    [-0.005628435005, -0.045812588704, -0.000000235687],
    [-0.005629158079,  0.045813780913,  0.000000625631],
    [ 0.005629149011,  0.045813663388,  0.000000101667],
    [ 0.005629020182, -0.045814586732, -0.000000056976],
])



def prepare(out):
    from pyrazine_bath_derivatives import normal_modes
    coords, symbols, modes, frequencies, explicit, parities = normal_modes(
        '6-31g*', True, out, xc='pbe0')
    i = explicit[0]
    mode = modes[i].copy()
    if (mode[0]-mode[3]) @ (coords[0]-coords[3]) < 0:
        mode *= -1
    np.savez(out/'mode.npz', coords=coords, symbols=symbols, mode=mode,
             frequency=frequencies[i], parity=parities[i])


def point(out, q, derivatives):
    start = perf_counter()
    mode = dict(symbols=SYMBOLS, coords=EQUILIBRIUM, mode=MODE_6A)
    if (out/'mode.npz').exists():
        with np.load(out/'mode.npz') as saved:
            mode = {key: saved[key] for key in mode}
    coords = mode['coords'] + q*mode['mode']
    mol = Molecule(atom=list(zip(mode['symbols'].tolist(), coords)), basis='6-31g*', unit='bohr')
    mol.build(eri='cd', workers=num_workers(), options={'low_rank_tol': 1e-10, 'eri_screen_tol': 0.})
    mf = RKS(mol, xc='pbe0').run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=150)
    gw = GW(mf, screening='TDH', eta=0., freq_int='exact',
            threads=num_workers()).run()
    bse = BSE(gw, screening_energies='mf', threads=num_workers())
    bse.block_quasiparticles(tolerance=1e-4).run(nroots=5, low_rank=True,
                                                   return_vectors=True, tol=1e-8)
    if not bse.info['converged'] or len(bse.e) != 5 or not np.isfinite(bse.e).all():
        raise RuntimeError(f'Incomplete BSE solution at Q={q:g}')
    np.savez(out/f'point_{q:+g}.npz', q=q, ground=mf.e_tot, excitation=bse.e,
             total=bse.e_tot, coords_bohr=coords, seconds=perf_counter()-start)
    if derivatives:
        f, g = bse.vibronic_couplings(modes=mode['mode'][None], frame='projected')
        if not all(np.isfinite(a).all() and np.allclose(a, a.swapaxes(0, 1), atol=1e-8)
                   for a in (f, g)):
            raise RuntimeError('Invalid or asymmetric coupling matrices')
        np.savez(out/f'FG_{q:+g}.npz', q=q, F=f, G=g, energies=bse.e_tot)


def plot(out):
    import ultraplot as uplt
    from matplotlib.font_manager import findfont
    findfont('Arial', fallback_to_default=False)
    points = sorted((np.load(path) for path in out.glob('point_*.npz')), key=lambda p: float(p['q']))
    q = np.array([p['q'] for p in points])
    ground = np.array([p['ground'] for p in points])
    excitation = np.stack([p['excitation'] for p in points])
    relative = (np.stack([p['total'] for p in points])-ground[q == 0].item())*au2ev
    with uplt.rc.context({'font.family': 'Arial', 'font.sans-serif': ['Arial']}):
        fig, ax = uplt.subplots(refwidth=5)
        for i in range(5):
            ax.plot(q, relative[:, i], marker='o', label=f'S{i+1}')
        ax.format(xlabel='Dimensionless 6a displacement', ylabel='Energy above equilibrium S0 (eV)',
                  title='Pyrazine · PBE0/G0W0/BSE · 6-31G*')
        ax.legend(loc='best', ncols=1)
        for ext in ('png', 'pdf'):
            fig.savefig(out/f'pyrazine_6a_five_roots.{ext}', dpi=180)
        if (out/'FG_+0.npz').exists():
            fg = np.load(out/'FG_+0.npz')
            fig, axes = uplt.subplots(ncols=2, share=False, refwidth=2.8)
            for ax, name in zip(axes, ('F', 'G')):
                matrix = fg[name].reshape(5, 5)*au2ev
                limit = np.max(np.abs(matrix))
                im = ax.imshow(matrix, cmap='RdBu_r', vmin=-limit, vmax=limit)
                labels = [f'S{i}' for i in range(1, 6)]
                ax.format(title=f'{name} along 6a', xticks=range(5), yticks=range(5),
                          xticklabels=labels, yticklabels=labels)
                ax.colorbar(im, loc='b', label='eV')
            for ext in ('png', 'pdf'):
                fig.savefig(out/f'pyrazine_6a_equilibrium_FG.{ext}', dpi=180)
    np.savetxt(out/'scan_eV.csv', np.column_stack((q, relative)), delimiter=',',
               header='Q6a,S1_eV,S2_eV,S3_eV,S4_eV,S5_eV', comments='')
    np.savez(out/'scan.npz', q=q, ground_hartree=ground, excitation_hartree=excitation,
             relative_eV=relative, state_order='ascending excitation energy at each geometry',
             basis='6-31G* (spherical d)', xc='PBE0', gw='spectral G0W0, eta=0',
             bse='full singlet, mean-field TDH screening', block_tolerance_hartree=1e-4,
             cd_tolerance=1e-10, bse_tolerance_hartree=1e-8)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--point', type=float)
    parser.add_argument('--derivatives', action=argparse.BooleanOptionalAction, default=None,
                        help='Compute aligned F and G (default: at equilibrium only).')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.plot:
        plot(args.out)
    elif args.point is None:
        prepare(args.out)
    else:
        point(args.out, args.point, args.point == 0 if args.derivatives is None else args.derivatives)
