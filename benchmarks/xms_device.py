"""Compare all XMS device phases to the CPU with the same H6 singlet reference."""

import numpy as np
from pyqed.qchem import Molecule, RHF, XMSCASPT2


def singlet_reference():
    """Solve the three singlet CSFs of CAS(2,2) on the H6 RI orbitals."""
    from types import SimpleNamespace
    from pyqed.qchem.mcscf.caspt2 import (
        _embed_active_determinants,
        _hamiltonian_matrix_in_determinant_space,
    )

    atom = "H 0 0 0; H 0 0 .7; H 1.1 0 .1; H 1.4 .2 .8; H 2 -.3 .2; H 2.5 .4 .7"
    mol = Molecule(atom=atom, basis="sto-3g", unit="angstrom").build(
        eri="ri", auxbasis="def2-universal-jkfit"
    )
    mf = RHF(mol).run()
    occ = np.eye(2, dtype=np.int8)
    binary = np.stack((np.repeat(occ, 2, axis=0), np.tile(occ, (2, 1))), axis=1)
    bits = _embed_active_determinants(binary, 2, 2, 6)
    h = _hamiltonian_matrix_in_determinant_space(
        bits, mf.get_hcore_mo(), mf.get_eri_mo(), 6
    )
    csf = np.array([[1, 0, 0, 0], [0, 2**-0.5, 2**-0.5, 0], [0, 0, 0, 1]])
    e, v = np.linalg.eigh(csf @ h @ csf.T)
    return SimpleNamespace(
        mf=mf,
        mo_coeff=mf.mo_coeff,
        binary=binary,
        ncore=2,
        ncas=2,
        e_tot=e[:2] + mf.energy_nuc(),
        ci=v[:, :2].T @ csf,
    )


if __name__ == "__main__":
    import cupy
    import time

    mc = singlet_reference()
    print(cupy.cuda.runtime.getDeviceProperties(0)["name"])
    for backend in ("cpu", "gpu"):
        t = time.perf_counter()
        pt = XMSCASPT2(
            mc,
            use_cholesky=True,
            ic_basis_backend="direct",
            direct_build_backend="shared",
            ic_convention="molcas",
            fock_contraction="rdm",
            eliminate_external_doubles=True,
            imaginary_shift=0.25,
            schur_backend=backend,
            fock_backend=backend,
            doubles_backend=backend,
            integral_backend=backend,
            rhs_backend=backend,
        )
        pt.run()
        assert pt.success
        print(backend, pt.e_tot, time.perf_counter() - t)
        if backend == "cpu":
            ref = pt.effective_hamiltonian_original.copy()
        else:
            print("max error", abs(pt.effective_hamiltonian_original - ref).max())
            np.testing.assert_allclose(
                pt.effective_hamiltonian_original, ref, atol=1e-10, rtol=0
            )
