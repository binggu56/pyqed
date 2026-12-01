"""Five singlet roots along pyrazine 6a; aligned F and G at equilibrium."""
import numpy as np
from pyqed import num_workers
from pyqed.gw import GW, BSE
from pyqed.qchem import Molecule, RKS

# Planar PBE0 geometry (x, y in bohr), followed by dR/dQ for dimensionless 6a.
symbols = list("NCCNCCHHHH")
data = np.array([
    [0, 2.655491014305, -0.000000059008, 0.067847468808, 0.000000186057],
    [2.132837460992, 1.316822430893, -0.035404021119, 0.005325129397, -0.000000227636],
    [2.132837460992, -1.316822430893, -0.03540508948, -0.005324313071, -0.000000004931],
    [0, -2.655491014305, -0.000000602183, -0.067847812804, 0.000000136513],
    [-2.132837460992, -1.316822430893, 0.035404858485, -0.005324271512, -0.000000219637],
    [-2.132837460992, 1.316822430893, 0.035404975496, 0.00532383411, 0.000000039653],
    [3.898085988954, 2.37262384163, -0.005628435005, -0.045812588704, -0.000000235687],
    [3.898085988954, -2.37262384163, -0.005629158079, 0.045813780913, 0.000000625631],
    [-3.898085988954, -2.37262384163, 0.005629149011, 0.045813663388, 0.000000101667],
    [-3.898085988954, 2.37262384163, 0.005629020182, -0.045814586732, -0.000000056976],
])
equilibrium = np.column_stack((data[:, :2], np.zeros(len(data))))
mode_6a = data[:, 2:]

workers = num_workers()

for q in (-2, -1, 0, 1, 2):
    coords = equilibrium + q * mode_6a
    mol = Molecule(atom=list(zip(symbols, coords)), basis='6-31g*', unit='bohr')
    mol.build(eri='cd', workers=workers, options={'low_rank_tol': 1e-10, 'eri_screen_tol': 0.0})
    mf = RKS(mol, xc='pbe0').run(conv_tol=1e-10)
    gw = GW(mf, freq_int='exact', eta=0.0, threads=workers).run()
    bse = BSE(gw, screening_energies='mf', threads=workers)
    bse.block_quasiparticles().run(nroots=5, return_vectors=True, tol=1e-8)
    print(q, bse.e_tot)  # Excited-state total energies in Hartree

    if q == 0:
        F, G = bse.vibronic_couplings(modes=mode_6a[None])
        print(F[:, :, 0], G[:, :, 0, 0])
