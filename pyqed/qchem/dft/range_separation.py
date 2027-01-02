"""Molecular range-separated exchange using the shared Gaussian SR kernel."""
from copy import copy
from types import SimpleNamespace
import numpy as np

from ..basis import _integrals_cpp, _pack_signatures_for_numba
from .._libxc import RANGE_PARAMETERS
from pyqed.parallel import resolve_workers
from ..basis_derivatives import iter_eri_first_derivative_columns
from ..basis_derivatives import (_basis_signature, _derivative_signatures_from_signature,
                                 _atom_ids_for_basis)


def parameters(xc):
    """Return (omega, short-range HF fraction, additional long-range fraction).

    CAM-B3LYP: Yanai, Tew and Handy, Chem. Phys. Lett. 393, 51 (2004),
    doi:10.1016/j.cplett.2004.06.011. LC-ωPBE: Vydrov and Scuseria,
    doi:10.1063/1.2409292. ωB97X: Chai and Head-Gordon, doi:10.1063/1.2834918.
    Fixed parameters of the Libxc functionals, without tuning or dispersion.
    """
    return RANGE_PARAMETERS.get(xc.lower(), (0., 0., 0.))


class ShortRangeExchange:
    """Exact erfc(omega*r)/r exchange in packed Cartesian AO storage.

    The molecular shell kernel uses incomplete Boys moments and Obara–Saika
    vertical recurrence (JCP 84, 3963, doi:10.1063/1.450106). Unsupported
    shells use the scalar McMurchie–Davidson implementation in pbc.ewald
    (doi:10.1016/0021-9991(78)90092-X). Both evaluate the same erfc operator.
    Nuclear derivatives use Gaussian raising/lowering. Spherical transforms
    act on densities and exchange matrices.
    """

    factors = None

    def __init__(self, mol, omega):
        if not np.isfinite(omega) or omega <= 0:
            raise ValueError('omega must be finite and positive.')
        self.mol, self.omega = mol, float(omega)
        self.basis, self.transform = mol._cart_basis()
        self.n = len(self.basis)
        self.rows, self.cols = np.tril_indices(self.n)
        npair = len(self.rows)
        self.shell_blocked = False
        if _integrals_cpp is not None:
            arrays = _pack_signatures_for_numba(tuple(_basis_signature(fn) for fn in self.basis))
            try:
                self.integrals, _, _ = _integrals_cpp.compute_eri_s8_cartesian(
                    *arrays, np.zeros((self.n, self.n)), 0., int(np.max(arrays[0].sum(axis=1))),
                    resolve_workers(getattr(mol, 'workers', None)), self.omega)
            except NotImplementedError:
                pass  # Incomplete Cartesian shells use individual Gaussian quartets.
            else:
                self.shell_blocked = True
                return
        from ..pbc.ewald import short_range_eri
        self.integrals = np.empty(npair*(npair+1)//2)
        for pq, (p, q) in enumerate(zip(self.rows, self.cols)):
            for rs in range(pq+1):
                r, s = self.rows[rs], self.cols[rs]
                self.integrals[pq*(pq+1)//2+rs] = short_range_eri(
                    self.basis[p], self.basis[q], self.basis[r], self.basis[s], omega)

    def density(self, dm):
        if self.transform is not None:
            return self.transform @ dm @ self.transform.T
        return dm

    def contract(self, dm):
        from ..basis import contract_k_s8
        result = contract_k_s8(self.integrals, self.density(dm), self.n,
                               workers=getattr(self.mol, 'workers', None))
        if self.transform is not None:
            result = self.transform.T @ result @ self.transform
        return result

    def _quartet_derivatives(self, atoms):
        """Yield each quartet and its nonzero Gaussian-center contributions."""
        from ..pbc.ewald import short_range_eri
        owners = _atom_ids_for_basis(self.basis, self.mol.atom_coords())
        selected = set(atoms)
        raised = {}
        for p, fn in enumerate(self.basis):
            for axis in range(3):
                order = tuple(int(k == axis) for k in range(3))
                raised[p, axis] = [SimpleNamespace(shell=sh, origin=origin,
                    exps=exps, prim_weights=weights) for sh, origin, exps, weights
                    in _derivative_signatures_from_signature(_basis_signature(fn), order)]
        for pq, (p, q) in enumerate(zip(self.rows, self.cols)):
            for rs in range(pq+1):
                r, s = self.rows[rs], self.cols[rs]
                indices = (p,q,r,s)
                if len(set(owners[list(indices)])) == 1:
                    continue
                column = pq*(pq+1)//2+rs
                terms = {}
                for slot, idx in enumerate(indices):
                    owner = owners[idx]
                    if owner not in selected:
                        continue
                    change = terms.setdefault(owner, np.zeros(3))
                    for axis in range(3):
                        functions = [self.basis[i] for i in indices]
                        for fn in raised[idx, axis]:
                            functions[slot] = fn
                            change[axis] += short_range_eri(
                                *functions, self.omega)
                if terms:
                    yield column, indices, terms

    def derivative_integrals(self, atoms):
        """Packed Cartesian derivatives for the requested nuclear centers."""
        rows = {atom: k for k, atom in enumerate(dict.fromkeys(atoms))}
        derivative = np.zeros((len(rows), 3, len(self.integrals)))
        if self.shell_blocked:
            try:
                for lo, hi, block in self._derivative_columns(rows):
                    block = block.reshape(len(rows), 3, hi-lo, -1)
                    for pair in range(lo, hi):
                        start = pair*(pair+1)//2
                        derivative[:, :, start:start+pair+1] = block[:, :, pair-lo, :pair+1]
                return derivative
            except NotImplementedError:
                pass
        for column, _, terms in self._quartet_derivatives(rows):
            for atom, change in terms.items():
                derivative[rows[atom], :, column] = change
        return derivative

    def _derivative_columns(self, atoms):
        return iter_eri_first_derivative_columns(
            self.mol, cartesian=True, atoms=atoms, omega=self.omega, block_size=256)

    def _exchange_weights(self, density, start, stop):
        r, s = self.rows, self.cols
        p, q = r[start:stop, None], s[start:stop, None]
        # Both pair orders are visited. Restore the two within-pair permutations.
        weights = density[p, r] * density[q, s] + density[p, s] * density[q, r]
        return weights * (2. / ((1 + (p == q)) * (1 + (r == s))))

    def exchange_gradient(self, dm):
        """Stream the derivative of Tr[D K_SR(D)] at fixed AO density."""
        density = self.density(dm)
        result = np.zeros((self.mol.natom, 3))
        if self.shell_blocked:
            try:
                for lo, hi, block in self._derivative_columns(range(self.mol.natom)):
                    weight = self._exchange_weights(density, lo, hi)
                    result += np.einsum('xij,ij->x', block, weight).reshape(-1, 3)
                return result
            except NotImplementedError:
                result.fill(0.)
        for _, (p,q,r,s), terms in self._quartet_derivatives(range(self.mol.natom)):
            permutations = {(p,q,r,s), (q,p,r,s), (p,q,s,r), (q,p,s,r),
                            (r,s,p,q), (s,r,p,q), (r,s,q,p), (s,r,q,p)}
            weight = sum(density[a, c] * density[b, d] for a, b, c, d in permutations)
            for atom, change in terms.items():
                result[atom] += weight*change
        return result


class ShortRangeRI:
    """Fit erfc(omega*r)/r in its own metric for exchange and first derivatives.

    Adaptation of Weigend RI-K (doi:10.1039/B204199P) using incomplete
    Boys moments in the OS recurrence (doi:10.1063/1.450106). The moving
    auxiliary basis and erfc metric are differentiated at fixed omega,
    metric rank and screening mask (Dunlap, doi:10.1039/B000027M).
    The fit introduces auxiliary-basis error. No second derivatives.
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

    def response(self):
        """Use this fit's factors and metric for a single derivative calculation."""
        from ..eri_response import CoulombIntegrals
        return CoulombIntegrals(self.mol, ri_fit=self)

    def exchange_gradient(self, dm):
        """Derivative of Tr[D K_SR(D)] for a fixed real symmetric AO density."""
        response = self.response()
        factors = response.ri_response_factors
        sensitivity = 2 * (dm @ factors @ dm)
        return response.contract_ri_factor_derivatives(sensitivity[None])[0]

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
