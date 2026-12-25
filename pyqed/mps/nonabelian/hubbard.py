"""Reduced SU(2) normal/complementary operators for Hubbard lattices."""
import numpy as np
from pyqed import num_workers
from pyqed.narg.hubbard import square_lattice_bonds
from .environment import contract_chain_expectation
from .sweep import _identity_mpo_factors_for_sites_and_mpo


def lattice_site_order(lx, ly, *, ordering="row-major"):
    """Return row-major lattice labels in the chosen MPS order."""
    key = ordering.lower().replace("_", "-")
    if key in {"row", "row-major", "rowmajor"}:
        return list(range(lx * ly))
    if key == "snake":
        return [x + lx*y for y in range(ly)
                for x in (range(lx) if y % 2 == 0 else range(lx-1, -1, -1))]
    raise ValueError("ordering must be 'row-major' or 'snake'.")


def build_2d_hubbard_mpo(sites, lx, ly, *, hopping_t, onsite_u,
                         chemical_potential=0., ordering="snake",
                         periodic_x=False, periodic_y=False, n_threads=None,
                         active_sites=None):
    """Build reduced normal/complementary Hubbard operators on an open MPS.

    Uses the existing SU(2) chemistry operator builder with only on-site
    interactions stored as one coefficient per site. Only the single-fermion
    and Hamiltonian channels are needed for this interaction.
    """
    from pyqed.mps.nonabelian._su2_kernel import SU2MovingEnvironment
    from pyqed.qchem.dmrg.backends.reduced import build_su2_normal_complementary_mpo

    order = (lattice_site_order(lx, ly, ordering=ordering) if active_sites is None
             else list(active_sites))
    n = len(order)
    if len(set(order)) != n or any(i < 0 or i >= lx*ly for i in order):
        raise ValueError("active_sites must contain distinct lattice site labels.")
    if len(sites) != n or not all(
        s.metadata.get("physical_basis") == "fully_reduced_su2" for s in sites
    ):
        raise ValueError("Supply one fully reduced SU(2) tensor per lattice site.")
    index = {site: i for i, site in enumerate(order)}
    h1 = -float(chemical_potential) * np.eye(n)
    for a, b in square_lattice_bonds(lx, ly, periodic_x=periodic_x, periodic_y=periodic_y):
        if a in index and b in index:
            h1[index[a], index[b]] = h1[index[b], index[a]] = -float(hopping_t)
    eri = np.full(n, float(onsite_u))
    target = sites[-1].qns[2][0]
    owner = SU2MovingEnvironment(h1, eri, target.charge,
                                 two_s=target.irrep.two_j, cutoff=1e-12,
                                 include_half=True)
    owner.set_num_threads(num_workers() if n_threads is None else n_threads)
    mpo = build_su2_normal_complementary_mpo(owner, fully_reduced=True)
    for factor in mpo:
        object.__setattr__(factor, "normal_complementary_right_dual", True)
    return mpo


def normalized_energy(sites, mpo, *, moving_environment=None):
    """Rebuild reduced boundaries for a fresh expectation, optionally on the compiled owner."""
    identity = _identity_mpo_factors_for_sites_and_mpo(sites, mpo)
    numerator = contract_chain_expectation(sites, mpo, moving_environment=moving_environment)
    norm = contract_chain_expectation(sites, identity)
    if norm.real <= 0 or abs(norm.imag) > 1e-10 * norm.real:
        raise ValueError(f"Invalid state norm: {norm}")
    energy = numerator / norm
    if abs(energy.imag) > 1e-9:
        raise ValueError(f"Nonreal energy: {energy}")
    return float(energy.real), float(norm.real)
