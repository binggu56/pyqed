"""Short-range exchange for restricted molecular DFT and real-time TDDFT."""
from copy import copy

import numpy as np

from pyqed.parallel import resolve_workers
from .._libxc import RANGE_PARAMETERS
from ..basis import (_ao_unique_pairs, _basis_signature, _integrals_cpp,
                     _pack_signatures_for_numba, _signatures_max_l, contract_jk_s8)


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
        _, k = contract_jk_s8(self.integrals, dm, self.n, workers=getattr(self.mol, 'workers', None))
        if self.transform is not None:
            k = self.transform.T @ k @ self.transform
        return k


def short_range_exchange(mol, omega):
    """Cache only at the identical basis, geometry and range parameter."""
    basis, transform = mol._cart_basis()
    key = (float(omega), tuple(_basis_signature(fn) for fn in basis),
           None if transform is None else (transform.shape, transform.tobytes()))
    cached = getattr(mol, '_short_range_exchange', None)
    if cached is None or cached[0] != key:
        cached = (key, ShortRangeExchange(mol, omega))
        mol._short_range_exchange = cached
    elif cached[1].mol is not mol:
        # A molecule copy may share fixed integrals while selecting its own worker count.
        exchange = copy(cached[1])
        exchange.mol = mol
        mol._short_range_exchange = cached = (key, exchange)
    return cached[1]
