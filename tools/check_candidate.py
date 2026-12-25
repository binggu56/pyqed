"""Verify an installed wheel from outside the checkout, with only runtime dependencies."""

from importlib.metadata import distribution
from pathlib import Path

import numpy as np

import pyqed
from pyqed import qchem
from pyqed.mps.nonabelian import _su2_kernel
from pyqed.qchem.basis import _basis_path

dist = distribution("pyqed")
assert Path(pyqed.__file__).resolve() == Path(dist.locate_file("pyqed/__init__.py")).resolve()
assert pyqed.__version__ == dist.version
for name in ("RHF", "CASCI", "CASSCF", "CASPT2", "XMSCASPT2", "DMRG", "DMRGSCF"):
    assert callable(getattr(qchem, name)), name
assert _su2_kernel is not None
assert Path(_basis_path("sto-3g")).is_file()
for file in dist.files:
    if file.suffix == ".py":
        compile(file.locate().read_bytes(), str(file), "exec")
# Exercise both solver paths without any optional reference packages.
mol = qchem.Molecule(atom="H 0 0 0; H 0 0 0.74", unit="angstrom", basis="sto-3g")
mol.build(eri="s8")
mf = mol.RHF().run()
assert mf.converged
ci = qchem.CASCI(mf, ncas=2, nelecas=2, multiplicity=1).run(method="csf", nstates=1)
dmrg = qchem.DMRG(mf, ncas=2, nelecas=2, D=8, spin=0, symmetry="su2", init_guess="hf")
dmrg.run(nsweeps=4)
np.testing.assert_allclose(dmrg.e_tot, ci.e_tot[0], rtol=0, atol=1e-9)
print(f"Verified PyQED {dist.version} at {pyqed.__file__}")
