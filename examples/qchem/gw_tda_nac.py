"""BSE/TDA derivative coupling and a short surface-hopping trajectory for H3+."""
from pyqed.gw import GW, TDA
from pyqed.namd import FSSH
from pyqed.qchem import Molecule
from pyqed.units import fs

mol = Molecule(atom="H 0 0 0; H 0 0 1.5; H 1.8 0 0.3",
               unit="bohr", basis="sto-3g", charge=1).build(eri="dense")
mf = mol.RHF().run(tol=1e-12)
gw = GW(mf, freq_int="exact", eta=0.0).run()
tda = TDA(gw, screening_energies="hf").run(nroots=2, return_vectors=True)
nac = tda.nac()  # tda.nac_method defaults to "pwa"
print(nac[1, 2])  # <S1|grad_R S2>, one (x, y, z) row per atom, in bohr^-1

dyn = FSSH.from_method(tda, seed=7)
dyn.sample(1, initial_state=2, momentum=[0, 0, -2, 0, 0, 2, 0, 0, 0])
dyn.run(dt=0.01 * fs, nt=10)
print("Final active state:", dyn.active_state_history[-1, 0], "hops:", dyn.hop_count)
