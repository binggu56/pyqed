"""Short-range exchange for restricted molecular DFT and real-time TDDFT."""
from copy import copy

import numpy as np

from pyqed.parallel import resolve_workers
from .._libxc import RANGE_PARAMETERS
from ..basis import (_ao_unique_pairs, _basis_signature, _integrals_cpp,
                     _pack_signatures_for_numba, _signatures_max_l, contract_k_s8)


def parameters(xc):
    """Return omega, short-range HF fraction and additional long-range fraction.

    CAM-B3LYP (Yanai, Tew and Handy, doi:10.1016/j.cplett.2004.06.011),
    LC-ωPBE (Vydrov and Scuseria, doi:10.1063/1.2409292) and ωB97X
    (Chai and Head-Gordon, doi:10.1063/1.2834918) use fixed Libxc
    parameters without tuning or dispersion corrections.
    """
    return RANGE_PARAMETERS.get(xc.lower(), (0., 0., 0.))


class ShortRangeExchange:
    """Exact erfc(omega*r)/r exchange in packed Cartesian AO storage.

    The shell kernel adapts Obara–Saika recurrence (doi:10.1063/1.450106)
    to incomplete Boys moments. Unsupported shells use the scalar Gaussian
    kernel in pbc.ewald (McMurchie–Davidson, doi:10.1016/0021-9991(78)90092-X).
    Only the isolated quartet integral is used. Spherical transforms act
    on densities and exchange matrices. No nuclear derivatives are provided.
    """

    factors = None

    def __init__(self, mol, omega):
        if not np.isfinite(omega) or omega <= 0:
            raise ValueError('omega must be finite and positive.')
        self.mol, self.omega = mol, float(omega)
        basis, self.transform = mol._cart_basis()
        self.n = len(basis)
        self.shell_blocked = False
        if _integrals_cpp is not None:
            signatures = tuple(_basis_signature(fn) for fn in basis)
            arrays = _pack_signatures_for_numba(signatures)
            try:
                self.integrals, _, _ = _integrals_cpp.compute_eri_s8_cartesian(
                    *arrays, np.zeros((self.n, self.n)), 0., _signatures_max_l(signatures),
                    resolve_workers(getattr(mol, 'workers', None)), self.omega)
            except NotImplementedError:
                pass  # Incomplete Cartesian shells require individual quartets.
            else:
                self.shell_blocked = True
                return

        from ..pbc.ewald import short_range_eri_s
        pairs = _ao_unique_pairs(self.n)
        self.integrals = np.empty(len(pairs)*(len(pairs)+1)//2)
        for pq, (p, q) in enumerate(pairs):
            for rs in range(pq+1):
                r, s = pairs[rs]
                self.integrals[pq*(pq+1)//2+rs] = short_range_eri_s(
                    basis[p], basis[q], basis[r], basis[s], self.omega)

    def contract(self, dm):
        """Contract unscaled short-range K with a real or complex AO density."""
        if self.transform is not None:
            dm = self.transform @ dm @ self.transform.T
        k = contract_k_s8(self.integrals, dm, self.n, workers=getattr(self.mol, 'workers', None))
        if self.transform is not None:
            k = self.transform.T @ k @ self.transform
        return k


class ShortRangeRI:
    """Fit erfc(omega*r)/r in its own metric for fixed-geometry exchange.

    Adaptation of Weigend RI-K (doi:10.1039/B204199P) using incomplete
    Boys moments in the OS recurrence (doi:10.1063/1.450106). The auxiliary
    basis, screening and metric cutoff control the fitting approximation.
    """

    def __init__(self, mol, omega):
        from ..basis import _build_native_ri_factors
        if not np.isfinite(omega) or omega <= 0:
            raise ValueError('omega must be finite and positive.')
        if not (mol._builtin_build_info or {}).get('ri'):
            raise ValueError("short_range_exchange='ri' requires a molecule built with eri='ri'.")
        self.mol, self.omega = mol, float(omega)
        self.factors, self.info = _build_native_ri_factors(
            mol, mol.atom_symbols(), mol.atom_coords(), mol._cart_basis()[0], omega=self.omega)

    def contract(self, dm):
        from ..basis import _pair_factor_blocks_to_vk
        return _pair_factor_blocks_to_vk(self.factors.pair_factors, dm, self.mol.nao)

    def derivative_integrals(self, *args, **kwargs):
        raise NotImplementedError("Short-range RI nuclear derivatives require short_range_exchange='exact'.")

    exchange_gradient = exchange_curvature = derivative_integrals


def short_range_exchange(mol, omega):
    """Cache only at the identical basis, geometry and range parameter."""
    basis, transform = mol._cart_basis()
    fitted = mol.builtin_options['short_range_exchange'] == 'ri'
    builder = ShortRangeRI if fitted else ShortRangeExchange
    key = (builder, float(omega), tuple(_basis_signature(fn) for fn in basis),
           None if transform is None else (transform.shape, transform.tobytes()))
    if fitted:
        key += (repr(mol.builtin_auxbasis), mol.builtin_ri_metric_solver,
                mol.builtin_ri_metric_tol, mol.builtin_ri_screen_tol, mol.builtin_eri_screen_tol)
    cached = getattr(mol, '_short_range_exchange', None)
    if cached is None or cached[0] != key:
        cached = (key, builder(mol, omega))
        mol._short_range_exchange = cached
    elif cached[1].mol is not mol:
        # A calculation-local molecule can share integrals while selecting its own worker count.
        exchange = copy(cached[1])
        exchange.mol = mol
        mol._short_range_exchange = cached = (key, exchange)
    return cached[1]
