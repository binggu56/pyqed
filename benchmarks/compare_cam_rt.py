"""Time CAM-B3LYP potentials with the same PyQED occupied midpoint steps.

Example from the repository root with one BLAS/OpenMP thread:
    PYTHONPATH=. python benchmarks/compare_cam_rt.py /tmp/cam --systems water benzene

Warm timings include the orbital preparation and final energy. Dipole integrals
and grid setup are shared and excluded. PyQED caches AO values and fits erfc
exchange. PySCF uses its standard full- and long-range fitted potential.
Water and benzene reuse the
PyQED benchmark_cam_tddft and check_rttddft_benzene geometries. The grid
and short trajectories are for numerical and runtime checks only. No symmetry
reconstruction is used for the kicked states. PySCF is a validation dependency.
"""
import argparse
import cProfile
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyscf
from pyscf import dft, lib

from pyqed import num_workers
from pyqed.qchem import Molecule, RKS, RTTDDFT
from pyqed.qchem.dft import AOGrid
from pyqed.qchem.dft.range_separation import short_range_exchange


class PySCFPotential(RTTDDFT):
    """Swap only the field-free potential in the PyQED orbital integrator."""

    def __init__(self, mf, dipole, ref, perm):
        super().__init__(mf, interaction_ao=dipole)
        self.ref = ref
        self.to_ref = np.ix_(np.argsort(perm), np.argsort(perm))
        self.from_ref = np.ix_(perm, perm)
        self.core = ref.get_hcore()

    def _orbital_fock_energy(self, coefficients, time, field):
        dm = (2 * coefficients @ coefficients.conj().T)[self.to_ref]
        v = self.ref.get_veff(self.ref.mol, dm, hermi=1)
        energy = self.ref.energy_elec(dm, h1e=self.core, vhf=v)[0] + self.e_nuc
        f = (self.core + v)[self.from_ref]
        return energy, .5 * (f + f.conj().T)


def maximum(array):
    return float(np.max(np.abs(array)))


def compare(name, out, steps, repeat, profile):
    if name == 'water':
        atom = 'O .17 -.13 .04; H .45 -1.48 1.05; H -.23 1.38 1.19'
        unit = 'bohr'
    else:
        atom = [(s, (r*np.cos(a), r*np.sin(a), 0.))
                for s, r in [('C', 1.397), ('H', 2.481)] for a in np.arange(6)*np.pi/3]
        unit = 'angstrom'
    aux = 'def2-universal-jkfit'
    mol = Molecule(atom=atom, unit=unit, basis='def2-svp').build(
        eri='ri', auxbasis=aux, options={'ri_cache': False, 'short_range_exchange': 'ri'})
    grid = AOGrid.atom_centered(mol, n_radial=30, n_angular=110, with_grad=True)
    mf = RKS(mol, xc='cam-b3lyp', grid=grid).run(conv_tol=1e-9, max_cycle=100)
    assert mf.converged
    ref = dft.RKS(mol.topyscf(), xc=mf.xc).density_fit(auxbasis=aux)
    ref.grids.coords, ref.grids.weights = grid.coords.copy(), grid.weights.copy()
    ref.small_rho_cutoff = 0
    perm = mol.pyscf_ao_permutation(ref.mol)
    dipole = mf.dipole(basis='ao')
    drivers = {'PyQED': RTTDDFT(mf, interaction_ao=dipole),
               'PySCF': PySCFPotential(mf, dipole, ref, perm)}
    ref_rt = drivers['PySCF']
    np.testing.assert_allclose(mf.get_ovlp(), ref.get_ovlp()[ref_rt.from_ref], atol=1e-9, rtol=0)
    np.testing.assert_allclose(mf.get_hcore(), ref_rt.core[ref_rt.from_ref], atol=1e-8, rtol=0)
    dm = drivers['PyQED'].kick(axis='x', strength=.01)
    # The default PySCF CAM fit is full + long range. Also compare the
    # identical erfc-metric contraction independently at the kicked density.
    sr = short_range_exchange(mol, .33)
    ref_k = ref.get_k(ref.mol, dm[ref_rt.to_ref], hermi=1, omega=-.33)[ref_rt.from_ref]
    k_error = maximum(sr.contract(dm) - ref_k)
    print(name, 'max short-range K error', k_error, flush=True)
    assert k_error < 1e-7
    times = {key: [] for key in drivers}
    for rt in drivers.values():
        rt.run(.05, 1, dm0=dm)
    for i in range(repeat):
        for key in list(drivers)[::1 if i % 2 == 0 else -1]:
            start = perf_counter()
            drivers[key].run(.05, steps, dm0=dm)
            times[key].append((perf_counter()-start)*1000/steps)
            print(name, key, times[key][-1], 'ms/step', flush=True)
    rt = drivers['PyQED']
    record = dict(name=name, nao=mol.nao, grid=len(grid.weights), steps=steps,
                  pyqed_workers=num_workers(), pyscf_threads=lib.num_threads(), pyscf=pyscf.__version__,
                  times_ms=times, max_sr_k_error=k_error, max_dm_error=maximum(rt.dms-ref_rt.dms),
                  max_energy_error=maximum(rt.energies-ref_rt.energies),
                  x_change=(rt.dipoles[:, 0] - rt.dipoles[0, 0]).tolist(),
                  dipole_error=np.max(abs(rt.dipoles-ref_rt.dipoles), axis=1).tolist())
    (out / f'{name}.json').write_text(json.dumps(record, indent=2, default=float))
    print(record, flush=True)
    if profile:
        prof = cProfile.Profile()
        prof.runcall(rt.run, .05, steps, dm0=dm)
        prof.dump_stats(str(out / f'{name}.prof'))
        prof.print_stats(sort='tottime')


def plot(out, names):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(names), 2, figsize=(9, 2.7*len(names)+.7), squeeze=False)
    for (bars, err), name in zip(axes, names):
        data = json.loads((out / f'{name}.json').read_text())
        times = data['times_ms']
        values = [np.median(v) for v in times.values()]
        bars.bar_label(bars.barh(list(times), values, color=['#0c8076', '#365e91']),
                       fmt='%.1f', padding=4)
        bars.invert_yaxis()
        bars.set(xlim=(0, 1.25*max(values)), xlabel='Median time (ms/step)')
        bars.set_title(f"{name.title()}   /   {data['nao']} AOs", loc='left', weight='bold')
        err.plot(np.arange(data['steps']+1)*.05, data['dipole_error'], 'o-', color='#0c8076')
        err.set(xlabel='Time (a.u.)', ylabel='Max. |Δμ| (a.u.)', ylim=(0, None))
        err.set_title('Short- vs. long-range fitting', loc='left')
        for ax in (bars, err):
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('CAM-B3LYP / def2-SVP     ·     Same PyQED propagator, different KS potentials',
                 fontsize=13, weight='bold')
    fig.tight_layout(pad=1.6)
    fig.savefig(out / 'cam_rt_pyscf.png', dpi=160)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--systems', nargs='+', choices=['water', 'benzene'], default=['water'])
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for system in args.systems:
        compare(system, args.out, 4 if system == 'benzene' else 12, args.repeat, args.profile)
    plot(args.out, args.systems)
