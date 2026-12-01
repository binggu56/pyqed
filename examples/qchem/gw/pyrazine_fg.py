"""Pyrazine two-state PBE0/G0W0/BSE coupling matrices in dimensionless modes.

PYTHONPATH=. python examples/qchem/gw/pyrazine_fg.py
The default cc-pVDZ calculation covers all 22 bath modes excluding 6a and 10a.
For a smaller example use --basis sto-3g --bath-count 1.
"""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import argparse
from pathlib import Path
from tempfile import mkdtemp
import numpy as np
from pyqed import num_workers
from pyqed.qchem import Molecule, RKS
from pyqed.gw import GW, BSE
from pyrazine_bath_derivatives import normal_modes


def plot(out, f, g, bath):
    import ultraplot as uplt
    from matplotlib.font_manager import findfont
    findfont('Arial', fallback_to_default=False)
    with uplt.rc.context({'font.family': 'Arial', 'font.sans-serif': ['Arial']}):
        fig, axes = uplt.subplots(ncols=2, share=False, refwidth=3.2)
        if len(bath) == 1:
            for ax, matrix, label in zip(axes, (f[:, :, 0], g[:, :, 0, 0]), ('F', 'G')):
                ax.bar([0, 1, 2], matrix[(0, 0, 1), (0, 1, 1)])
                ax.format(xticks=[0, 1, 2], xticklabels=['1,1', '1,2', '2,2'],
                          xlabel='Excited-state pair', ylabel=f'{label} (Hartree)',
                          title=f'Normal mode {bath[0]+1}')
        else:
            x = np.arange(len(bath))
            for i, j in ((0, 0), (1, 1), (0, 1)):
                axes[0].plot(x, f[i, j], marker='o', label=f'{i+1},{j+1}')
            axes[0].legend(loc='best')
            axes[0].format(xlabel='Bath mode', ylabel='F (Hartree)')
            vmax = max(np.max(np.abs(g[0, 1])), 1e-15)
            image = axes[1].imshow(g[0, 1], cmap='RdBu_r', vmin=-vmax, vmax=vmax)
            axes[1].format(xlabel='Bath mode', ylabel='Bath mode')
            ticks = x[::max(1, len(x)//6)]
            for ax in axes:
                ax.format(xticks=ticks, xticklabels=[str(i+1) for i in bath[ticks]])
            axes[1].format(yticks=ticks, yticklabels=[str(i+1) for i in bath[ticks]])
            fig.colorbar(image, loc='r', label='G[1,2] (Hartree)')
        for ext in ('png', 'pdf'):
            fig.savefig(out/f'pyrazine_pbe0_bse_couplings.{ext}', dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--basis', default='cc-pvdz')
    parser.add_argument('--bath-count', type=int, choices=range(1, 23), default=22)
    args = parser.parse_args()
    out = Path(mkdtemp(prefix='pyrazine_pbe0_fg_'))
    print('Output directory:', out, flush=True)
    threads = num_workers()
    coords, symbols, modes, frequencies, explicit, _ = normal_modes(
        args.basis, optimize=True, output=out, xc='pbe0')
    bath = np.setdiff1d(np.arange(len(modes)), explicit)[:args.bath_count]
    mol = Molecule(atom=list(zip(symbols, coords)), basis=args.basis, unit='bohr')
    mol.build(eri='cd', workers=threads,
              options={'low_rank_tol': 1e-10, 'eri_screen_tol': 0.0})
    mf = RKS(mol, xc='pbe0').run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=150)
    gw = GW(mf, screening='TDH', eta=0., freq_int='exact',
            threads=threads).run()
    bse = BSE(gw, screening_energies='mf', threads=threads)
    bse.block_quasiparticles(tolerance=1e-4).run(nroots=2, low_rank=True,
                                                   return_vectors=True, tol=1e-8)
    f, g = bse.vibronic_couplings(state_ids=[0, 1], modes=modes[bath],
                                   frame='projected', hessian_method='mixed')
    np.savez(out/'FG.npz', F=f, G=g, energies_hartree=bse.e_tot, bath_indices=bath,
             explicit_indices=explicit, modes=modes, frequencies_cm1=frequencies,
             coords_bohr=coords, symbols=symbols, xc='pbe0', basis=args.basis,
             frame='projected')
    plot(out, f, g, bath)


if __name__ == '__main__':
    main()
