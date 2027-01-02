"""Factorized Coulomb contractions and analytic CD/RI nuclear response.

CD uses a fixed AO-product auxiliary basis (the selected pivots), following
the CD/DF equivalence of Aquilante, Lindh and Pedersen, JCP 129, 034106
(2008), https://doi.org/10.1063/1.2955755. RI differentiates the Coulomb fit
including its moving auxiliary basis and metric; see Dunlap, PCCP 2,
2113–2116 (2000), https://doi.org/10.1039/B000027M.

This is an adaptation: both directional factor response and contracted factor
adjoints are available. No four-index ERI is reconstructed on the factorized path.
CD columns use selected shell-quartet batching and sparse AO-pair projection,
followed by a block triangular-solve derivative. This is an exact
reorganization of the fixed-pivot recurrence, not a new approximation.
Contracted CD response reverses that recurrence and accumulates all nuclear
directions directly in the shell kernel. Its factor adjoints are formed in
rank blocks and stored as packed AO pairs, without expanding the whole factor
tensor. Coulomb-only adjoints use packed rank-two outer products and solve
their charge vectors before expansion; exchange retains the rank-block path.
This changes contraction order only. Cartesian-source densities are transformed before contraction.
RI reverses the metric/factor map and contracts shell-blocked three-center
derivatives directly into all atomic gradients. Two-center metric derivatives
are contracted independently; auxiliary-center motion is retained exactly.
For a short-range RI-K fit (adapted from Weigend, doi:10.1039/B204199P),
both use erfc(omega*r)/r at fixed omega with the fit's own rank and mask.
Triplet HRR expansions are reused across primitive products, radial shells
and Cartesian components of the auxiliary shell. Only the HRR coefficients
require exact AO-center displacements. The vertical recurrence reuses
angular dependencies, including reflection parity for cached components.
Cholesky response reuses screened factors and the matching metric root
when available. Otherwise it rebuilds the auxiliary metric. Multiple
directions and matching full-range and erfc bases share one shell pass.
Verified Cartesian reflections allow equivalent auxiliary centers to
share two derivative slots per triplet. Each fit applies its own mask.
In the Cholesky case, bilinear
derivatives can reuse the fitted coefficients Q=M^-1 V with W=V'-R Q,
where R+R.T=M', giving W.T Q + Q.T W. A single center needs only the
moving rows of R. Raw factor sensitivities still use the Cholesky gauge.
Spectral response retains full three-center tensors for
discarded-eigenspace derivatives.
Derivatives are local to fixed CD pivots/rank and RI metric rank. Changes of
these discrete choices are not differentiable. RI eigenvalue truncation
includes retained/discarded eigenspace response. Integral screening switches
are not differentiated; converge screening along with CD/metric thresholds.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import cached_property, partial
from typing import NamedTuple

import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.blas import get_blas_funcs

from pyqed.linalg import matmul
from pyqed.parallel import resolve_workers
from . import basis as gaussian
from .basis_derivatives import (
    _basis_and_transform, _basis_signature, _atom_ids_for_basis,
    _basis_image, _cartesian_reflection, _center_reflections,
    _derivative_signatures_from_signature,
    directional_eri_derivatives,
)


_RI_COLUMN_BYTES = 1 << 30


def _ri_center_tasks(contract, indices, fits, budget):
    """Process independent centers from read-only derivative planes."""
    # Reserve room for both raw and transformed panels plus exchange strips.
    # The single-axis cache is mutable, so callers pass no fits for that path.
    workers = 1
    if fits:
        scratch = 3 * sum(fit._center_workspace() for fit in fits)
        workers = min(fits[0].mol.workers, len(indices), budget // max(1, scratch))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(contract, indices))
    else:
        for index in indices:
            contract(index)


class _RIComponents(NamedTuple):
    """Two primary slots on representative auxiliary rows of one fit."""
    three: np.ndarray
    metric: np.ndarray
    axes: tuple
    maps: tuple
    spherical: bool = False


def _pair_runs(cols):
    """Match contiguous packed pairs to their positions in a compact panel."""
    if not len(cols):
        return
    edges = np.r_[0, np.flatnonzero(np.diff(cols) != 1) + 1, len(cols)]
    for lo, hi in zip(edges[:-1], edges[1:]):
        yield slice(cols[lo], cols[hi-1]+1), slice(lo, hi)


def _cartesian_pair_map(transform):
    """Map spherical pair weights to packed Cartesian pairs without a cutoff."""
    from scipy.sparse import csr_matrix, kron

    ncart = transform.shape[0]
    t = csr_matrix(transform)
    pairs = kron(t, t, format='coo')
    i, j = divmod(pairs.row.astype(np.int64), ncart)
    high, low = np.maximum(i, j), np.minimum(i, j)
    size = ncart*(ncart+1)//2
    return csr_matrix((pairs.data, (high*(high+1)//2 + low, pairs.col)),
                      shape=(size, pairs.shape[1]))


def _packed_ri_adjoint(weights, transform, aux_transform, retained):
    """Accumulate both orientations of off-diagonal Cartesian pairs."""
    from scipy.sparse import csr_matrix

    pairs = _cartesian_pair_map(transform)
    size = pairs.shape[0]
    aux = csr_matrix(aux_transform)
    out = np.empty((len(weights), aux.shape[0], size), dtype=weights.dtype)
    for result, bar in zip(out, weights):
        # Transform short blocks of auxiliary functions to bound transpose scratch.
        packed = np.empty((len(bar), size), dtype=bar.dtype)
        for start in range(0, len(bar), 32):
            block = bar[start:start+32]
            packed[start:start+32] = (pairs @ block.reshape(len(block), -1).T).T
        result[:] = aux @ packed
    if retained is not None:
        out *= retained
    return out


def _ri_primary_strip(dp, cols, ao, n):
    """Unpack the moving rows so the strip plus its transpose gives dV."""
    k = len(ao)
    if not k or ao[-1] - ao[0] + 1 != k:
        idx = gaussian._ao_pair_index_matrix(n)[ao]
        strip = np.take(dp, np.searchsorted(cols, idx), axis=1)
        strip[:, :, ao] *= .5
        return strip
    # For consecutive AOs the packed entries are a lower trapezoid
    # followed by a rectangle. Copy whole rows across all auxiliaries.
    strip = np.empty((len(dp), k, n), dtype=dp.dtype)
    offset = 0
    for row, i in enumerate(ao):
        strip[:, row, :i+1] = dp[:, offset:offset+i+1]
        offset += i + 1
    end = ao[-1] + 1
    strip[:, :, end:] = dp[:, offset:].reshape(len(dp), n-end, k).swapaxes(1, 2)
    local = strip[:, :, ao[0]:end]
    i, j = np.triu_indices(k, 1)
    local[:, i, j] = local[:, j, i]
    local *= .5  # Both orientations contain the on-center block.
    return strip


def _ri_dual_coefficients(root, factors):
    """Solve Q.T L = B.T, updating blocks of contiguous packed pairs."""
    trsm = get_blas_funcs('trsm', (root,))
    # A single TRSM is preferable for small fits. On wide panels, leave
    # the off-diagonal updates to the same GEMM used for metric response.
    if len(root) <= 192 or factors.shape[1] < 1024:
        return trsm(1., root, factors.T, side=1, lower=True).T
    q = factors.copy(order='C')
    for end in range(len(root), 0, -128):
        start = max(0, end-128)
        block = q[start:end]
        if end < len(root):
            block -= matmul(root[end:, start:end].T, q[end:])
        block[:] = trsm(1., root[start:end, start:end], block.T, side=1,
                        lower=True, overwrite_b=True).T
    return q


def _cholesky_factor_response(root, factors, columns, metric=None, *, pivots=None):
    """Exact differentiated triangular solve, sharing its lower connection.

    For B=L^-1 V, form Phi=lower(L^-1 M' L^-T), with half diagonal,
    then B'=L^-1 V'-Phi B. This is the fixed-auxiliary formulation cited
    above; triangular BLAS skips only structural zeros, without screening.
    For RI, restore symmetry after both metric solves before taking lower.
    Returns Phi and B'; callers needing L' can form L Phi.
    """
    if not len(root):
        return root.copy(), columns.copy()
    derivative = solve_triangular(root, columns, lower=True)
    # First-order metric columns are a subset of the already solved RHS.
    # Mixed derivatives have a separate, curvature-corrected metric.
    connection = (derivative[:, pivots] if pivots is not None else
                  solve_triangular(root, metric, lower=True))
    connection = solve_triangular(root, connection.T, lower=True).T
    if pivots is None:
        # The two solves can amplify antisymmetric roundoff in the RI
        # metric derivative. Taking one triangle would turn it into a
        # symmetric error in B'.T @ B + B.T @ B'.
        connection = .5 * (connection + connection.T)
    connection = np.tril(connection)
    connection.flat[::len(connection)+1] *= .5
    trmm = get_blas_funcs('trmm', (connection, factors))
    derivative -= trmm(1., connection, factors, lower=True)
    return connection, derivative


def _cholesky_column_pullback(root, factors, pivots, bar, connection=None):
    """Apply the transpose of the packed first-order Cholesky factor solve."""
    if connection is None:
        connection = -bar @ factors.T
        bar = solve_triangular(root.T, bar, lower=False)
    connection = np.tril(connection, -1) + .5*np.diag(np.diag(connection))
    metric = solve_triangular(root.T, connection, lower=False)
    metric = solve_triangular(root.T, metric.T, lower=False).T
    bar[:, pivots] += metric
    return bar


def _cholesky_data(factors, nao, transform=None):
    """Recover pivot columns from ordered, unrotated Cholesky vectors.

    The largest absolute element of each residual Cholesky row is its pivot
    (Cauchy–Schwarz). Check the resulting triangular block before using it.
    This also handles builders that do not return their pivot indices.
    """
    pair = gaussian._as_ri_pair_factors(factors, nao)
    pivots = np.argmax(abs(pair), axis=1) if len(pair) else np.empty(0, dtype=int)
    triangle = pair[:, pivots]
    if (len(np.unique(pivots)) != len(pivots)
            or not np.allclose(np.tril(triangle, -1), 0., atol=1e-8, rtol=0)):
        raise ValueError('CD response requires ordered, unrotated Cholesky vectors.')
    return dict(factors=factors, nao=nao, pivots=pivots, transform=transform)


def _directional_signatures(signatures, owners, direction):
    result = []
    for sig, owner in zip(signatures, owners):
        terms = []
        for axis, scale in enumerate(direction[owner]):
            if scale == 0:
                continue
            order = tuple(int(i == axis) for i in range(3))
            for shell, origin, exps, weights in _derivative_signatures_from_signature(sig, order):
                terms.append((shell, origin, exps, tuple(scale*w for w in weights)))
        result.append(terms)
    return result


def _augment(signatures, derivatives):
    expanded = list(signatures)
    mapping = []
    for terms in derivatives:
        mapping.append(list(range(len(expanded), len(expanded)+len(terms))))
        expanded.extend(terms)
    return tuple(expanded), mapping


def _ri_tensors(primary, auxiliary, pair_support=None, *, omega=0.):
    tensors = gaussian._compute_native_ri_pair_tensors_cpp(
        primary, auxiliary, np.ones((len(primary), len(primary))), 0.,
        pair_support=pair_support, omega=omega)
    if tensors is None:
        raise RuntimeError('RI response requires the compiled Gaussian RI tensor kernel.')
    metric, packed = tensors[:2]
    return metric, gaussian._pair_factors_to_full(packed, len(primary))


class CoulombIntegrals:
    """Contract the ERI representation actually used by a molecular calculation.

    ``derivative(direction)`` returns analytic directional Coulomb response.
    CD/RI use forward factor differentiation, adapting Aquilante et al.,
    JCP 129, 034106 (2008), doi:10.1063/1.2955755, and Coulomb-metric fitting
    (Dunlap, PCCP 2, 2113 (2000), doi:10.1039/B000027M). See module-level
    fidelity/threshold restrictions. Real AO bases only; no dense fallback
    for unsupported factor provenance. For cached RI derivatives, sign
    reflections act on Cartesian functions and on each derivative index.
    Invariant masks permit projection before reconstruction. Each fit
    retains its own screening decisions and metric derivative.
    The three-center Obara–Saika recurrence (JCP 84, 3963, 1986,
    doi:10.1063/1.450106) shares horizontal transfers across an auxiliary
    shell. Cached first derivatives omit odd integrands only for exact
    coordinate-plane reflections of all three centers.
    """

    def __init__(self, mol=None, *, tensor=None, terms=(), ri_fit=None):
        self.mol, self.tensor, self._terms = mol, tensor, terms
        self._ri = None
        self._ri_pair_mask = None
        self._ri_columns = None
        self._clear_ri_directions()
        self._ri_mask_checks = {}
        self._cd_arrays = None
        if ri_fit is None:
            self._factor_source = getattr(mol, 'eri_factors', None)
            self._ri_info = (getattr(mol, '_builtin_build_info', None) or {}).get('ri')
            self._omega = 0.
        else:
            self._factor_source = ri_fit.factors
            self._ri_info = ri_fit.info
            self._omega = ri_fit.omega
        self._expanded_factors = None

    @property
    def factors(self):
        if self._factor_source is None:
            return None
        if self._expanded_factors is None:
            self._expanded_factors = np.asarray(self._factor_source)
        return self._expanded_factors

    @property
    def terms(self):
        if self._factor_source is not None:
            factors = self.factors
            return ((factors, factors),)
        return self._terms

    def _dense(self):
        if self.tensor is None:
            from .tddft import _dense_eri
            self.tensor = _dense_eri(self.mol)
        return self.tensor

    def j(self, density):
        if not self.terms:
            return np.einsum('pqrs,rs->pq', self._dense(), density, optimize=True)
        return sum(np.einsum('Ppq,P->pq', left,
                            np.einsum('Prs,rs->P', right, density, optimize=True),
                            optimize=True) for left, right in self.terms)

    def k(self, density):
        """Exchange for a general transition density, retaining both factor orders."""
        if not self.terms:
            return np.einsum('prsq,rs->pq', self._dense(), density, optimize=True)
        if len(self._terms) == 2 and np.array_equal(density, density.T):
            (a, b), (c, d) = self._terms
            if a is d and b is c:
                half = gaussian._factor_exchange(a, density, right_factors=b)
                return half + half.T
        return sum(gaussian._factor_exchange(a, density, right_factors=b)
                   for a, b in self.terms)

    def transform(self, left, right, left2, right2):
        if not self.terms:
            return np.einsum('pqrs,pi,qa,rj,sb->iajb', self._dense(),
                             left, right, left2, right2, optimize=True)
        return sum(np.einsum('Pia,Pjb->iajb',
                            gaussian.mo_pair_factors(a, left, right),
                            gaussian.mo_pair_factors(b, left2, right2), optimize=True)
                   for a, b in self.terms)

    def derivative(self, direction):
        direction = np.asarray(direction, dtype=float).reshape(self.mol.natom, 3)
        if self._factor_source is None and not self._terms:
            return CoulombIntegrals(tensor=directional_eri_derivatives(
                self.mol, direction[None], backend='native')[0])
        if self._ri_info is not None:
            if self._ri_coefficients is not None and self._ri_components is not None:
                coord = self._ri_center_coordinate(direction)
                if coord is not None:
                    return _RICenterDerivative(self, coord)
            factors, packed = self._ri_derivative(direction)
            derivative = gaussian._pair_factors_to_full(packed, self.mol.nao)
        else:
            factors, derivative = self._cd_derivative(direction)
        result = CoulombIntegrals(terms=((derivative, factors), (factors, derivative)))
        if self._ri_info is not None:
            result._ri_packed = packed
        return result

    def contract_derivatives(self, observables, *, exchange_fraction=0.,
                             workers=None, screen_tol=None, kernel=None):
        """Contract ``scale * <left,(J-exchange_fraction*K)(right)>`` derivatives.

        Densities are real and symmetrized for exchange contractions. Restricted
        global hybrids use scale=1/2 and exchange_fraction=hybrid_coeff/2.
        Exchange differentiates the same exact/CD/RI ERIs as Coulomb, using
        a factor adjoint rather than constructing four-index derivative tensors.

        For exact ERIs the Obara–Saika shell traversal (JCP 84, 3963,
        doi:10.1063/1.450106) contracts density pairs before projecting
        center derivatives onto nuclear directions.

        CD reverses the fixed-pivot factor recurrence (Aquilante et al.,
        JCP 129, 034106, doi:10.1063/1.2955755). Coordinate columns are streamed;
        discrete pivot/rank and screening switches are not differentiated.
        RI reverses its metric solve, including spectral subspace response.
        RI three-center derivatives are contracted in complete shell blocks;
        moving auxiliary-center and metric terms are included (Dunlap, PCCP 2,
        2113, doi:10.1039/B000027M). This is an exact reorganization at fixed
        screening/rank, not a new fit. RI distributes the three-center gradient
        across the molecular worker budget, with a private gradient and HRR
        cache per worker. It supports primary shell pairs with total angular momentum <= 6 and
        auxiliary shells through l=6; unsupported shells raise explicitly.
        Directional factor derivatives retain the independent reference path.
        HRR geometry recipes are reused across shell triplets with matching
        angular orders and exact AO-center displacements, using a per-call
        16 MiB vector/key payload budget (map overhead is additional). Cache
        eviction recomputes recipes; no density, exponent, or final derivative
        is cached. Cholesky RI response reuses existing
        factors rather than rebuilding three-center tensors; truncated spectral
        fits retain those tensors to preserve discarded-space response.
        The ERI recurrence shares the derivative angular-order budget between
        both shell pairs; removing unreachable higher orders is exact and
        introduces no additional screening or approximation. For contracted
        first derivatives with equal component radial weights, a quartet-local
        recurrence plan evaluates only dependencies of the contracted HRR terms;
        its indices are reused across primitive quartets. Contractions with at
        least 32 primitive quartets traverse that plan in batches of 32 along
        a contiguous primitive axis, using worker-local scratch; final partial
        batches are included. Workers reuse index-only plans keyed by angular
        bounds and requested VRR nodes, within this derivative call (at most
        256 plans and an 8 MiB payload budget per worker). Geometry and density
        values are never cached by those index plans; ``derivative_info``
        reports their hits/misses. A separate worker-local HRR cache reuses
        geometric expansion coefficients across radial shells, keyed by exact
        center displacements and angular/derivative structure (16 MiB payload
        budget). It is discarded after the derivative call; exponents,
        densities and final derivative values are not cached. Serial tasks
        group equal centers to improve reuse; parallel cost ordering is retained.
        Proportional component weights (including Cartesian d-shell
        normalizations) also use this contraction for batches of at least 32
        primitive quartets. Ratios are checked once per shell within 16 machine
        epsilons; nonproportional weights retain the general path. Workers also
        reuse HRR polynomials (4096 entries/8 MiB payload) and complete first-
        derivative recipe sets (256 entries/16 MiB payload). Their keys include
        angular dimensions, complete shell classes, active derivative slots and
        exact-zero displacement patterns. Geometry-dependent coefficients are
        recomputed for every quartet; no small nonzero displacement is dropped.
        This only reorders arithmetic. Other cases retain
        the full recurrence, with identical integral and screening conventions.
        For CD, ``workers`` controls quartet threads. ``screen_tol`` is an
        opt-in absolute error budget per contracted gradient component, using
        derivative-pair Coulomb norms and primitive triangle bounds. It does
        not bound CD truncation or floating-point error. ``derivative_info``
        reports skipped quartets and the allocated bound. ``kernel='rys'``
        uses raised/lowered s/p Rys moments (higher shells retain recurrence).
        This adapts Dupuis, Rys and King, JCP 65, 111 (1976),
        doi:10.1063/1.432807, using analytic Gaussian center derivatives,
        not finite differences; it is not a reproduction of HONDO.
        ``auto`` currently selects the measured faster recurrence path.
        """
        exchange_fraction = float(exchange_fraction)
        if not np.isfinite(exchange_fraction):
            raise ValueError('exchange_fraction must be finite.')
        screen_tol = self.mol.derivative_screen_tol if screen_tol is None else screen_tol
        kernel = self.mol.derivative_kernel if kernel is None else kernel
        output = np.zeros((len(observables), self.mol.natom, 3))
        has_factors = self._factor_source is not None or bool(self._terms)
        is_ri = has_factors and self._ri_info is not None
        is_cd = has_factors and not is_ri
        if is_cd:
            return self._contract_cd_derivatives(observables, exchange_fraction,
                workers=workers, screen_tol=screen_tol, kernel=kernel)
        if (not is_ri and workers is not None) or screen_tol != 0. or kernel != 'auto':
            raise NotImplementedError('These derivative controls currently apply only to CD.')
        if not self.terms:
            from .basis_derivatives import _directional_eri_derivative_scalar_cpp
            directions = np.eye(self.mol.natom*3).reshape(-1, self.mol.natom, 3)
            lefts, rights, indices = [], [], []
            for index, terms in enumerate(observables):
                for scale, left, right in terms:
                    if scale:
                        lefts.append(scale*(left+left.T)*.5)
                        rights.append((right+right.T)*.5)
                        indices.append(index)
            if indices:
                values = _directional_eri_derivative_scalar_cpp(self.mol, directions,
                    np.asarray(lefts), np.asarray(rights), order=1,
                    exchange_fraction=exchange_fraction)
                for term, index in enumerate(indices):
                    output[index] += values[:, term].reshape(self.mol.natom, 3)
            return output
        if is_ri:
            factors = self.ri_response_factors
        if self.terms:
            sensitivity = np.zeros((len(observables),)+factors.shape)
            for index, terms in enumerate(observables):
                for scale, left, right in terms:
                    sensitivity[index] += scale*(
                        np.einsum('Ppq,pq->P', factors, right)[:, None, None]*left
                        + np.einsum('Ppq,pq->P', factors, left)[:, None, None]*right)
                    if exchange_fraction and scale:
                        left_sym = .5*(left+left.T)
                        right_sym = .5*(right+right.T)
                        exchange = left_sym @ factors @ right_sym
                        sensitivity[index] -= scale*exchange_fraction*(exchange+exchange.transpose(0, 2, 1))
        if is_ri:
            return self.contract_ri_factor_derivatives(sensitivity, workers=workers)
        return output

    @property
    def ri_response_factors(self):
        """AO factors in the gauge used to differentiate the molecular RI metric."""
        if self._ri is None:
            self._prepare_ri()
        return self.factors if self._ri[7] is None else self._ri[6]

    def _ri_transition_weights(self, densities, coulomb, exchange, columns=None, *,
                               auxiliary=slice(None)):
        """Adjoints of <D_i, (coulomb J + exchange K) D_j> for real transitions.

        Unlike the energy adjoint, D_i and D_j need not be symmetric. Each
        of the two exchange factors can carry the nuclear derivative.
        """
        factors = (self.ri_response_factors if self._ri_coefficients is None
                   else self._ri_coefficients[1])
        factors = factors[auxiliary]
        n, nao, _ = densities.shape
        p, q = gaussian._ao_pair_indices(nao)
        if coulomb:
            charges = densities.reshape(n, -1) @ factors.reshape(len(factors), -1).T
            folded = densities[:, p, q] + densities[:, q, p]
        if columns is not None and factors.flags.c_contiguous:
            from .ao2mo import _compiled_blas_kernel
            kernel = _compiled_blas_kernel('transition_pair_weights', warn=False)
            if kernel is not None:
                j = (np.ascontiguousarray(folded), coulomb * charges) if coulomb else ()
                weights = kernel(factors, columns, exchange, *j)
                return weights.reshape(len(weights), -1)
        weights = np.empty((n*(n+1)//2, len(factors), len(p)))
        # Stack both orientations so one panel B [R.T, R] serves every L.
        # The next product gives (L B R.T + L.T B R).T for each symmetric B.
        left = [np.vstack((d.T, d)) for d in densities]
        for j, right in enumerate(densities):
            both = np.hstack((right.T, right))
            for start in range(0, len(factors), 32):
                sl = slice(start, start + 32)
                block = factors[sl]
                panel = matmul(block.reshape(-1, nao), both)
                panel = panel.reshape(len(block), nao, 2, nao).transpose(0, 3, 2, 1).reshape(-1, 2*nao)
                for i in range(j, n):
                    bar = matmul(panel, left[i]).reshape(block.shape)
                    target = weights[i*(i+1)//2 + j, sl]
                    target[:] = bar[:, p, q] + bar[:, q, p]
                    target *= exchange
                    if coulomb:
                        target += (coulomb * charges[i, sl])[:, None] * folded[j]
                        target += (coulomb * charges[j, sl])[:, None] * folded[i]
        weights[:, :, p == q] *= .5
        return weights.reshape(len(weights), -1)

    def _accumulate_ri_transitions(self, out, coordinates, densities, coulomb, exchange,
                                   columns, block, budget):
        """Project one fit in bounded auxiliary panels, using cached center derivatives."""
        rank = len(self._ri_coefficients[0])

        def project(weights, start, coord):
            derivative = _RICenterDerivative(self, coord)
            out[coord] += derivative._project_ri_derivative(weights, start)

        for start in range(0, rank, block):
            weights = self._ri_transition_weights(densities, coulomb, exchange, columns,
                                                  auxiliary=slice(start, start + block))
            _ri_center_tasks(partial(project, weights, start), coordinates, (self,), budget)
            del weights

    def _project_ri_derivative(self, weights):
        """Contract the same differentiated term used for the orbital response."""
        return weights @ self._ri_packed.ravel()

    def contract_ri_factor_derivatives(self, sensitivity, *, workers=None):
        """Contract dE/dB in the ri_response_factors gauge for all atoms at once.

        The leading axis enumerates observables. Both the three-center integrals
        and the moving auxiliary metric contribute, with the forward RI rank
        and screening mask held fixed.
        """
        factors = self.ri_response_factors
        sensitivity = np.asarray(sensitivity)
        if sensitivity.ndim != 4 or sensitivity.shape[1:] != factors.shape:
            raise ValueError("Expected RI sensitivities of shape (nobs, naux, nao, nao).")
        three, root, _, spectral = self._ri[4:8]
        flat = factors.reshape(len(factors), -1)
        three_weights, metric_weights = [], []
        for bar in sensitivity.reshape(len(sensitivity), len(factors), -1):
            if spectral is None:
                three_weights.append(solve_triangular(root.T, bar, lower=False))
                connection = -bar@flat.T
                connection = np.tril(connection, -1)+.5*np.diag(np.diag(connection))
                metric = solve_triangular(root.T, connection, lower=False)
                metric_weights.append(solve_triangular(root.T, metric.T, lower=False).T)
            else:
                _, vectors, _, _ = spectral
                rootbar = bar@three.reshape(len(root), -1).T
                metric_weights.append(vectors@(_metric_divided_difference(spectral)
                    *(vectors.T@rootbar@vectors))@vectors.T)
                three_weights.append(root.T@bar)
        three_weights = np.asarray(three_weights).reshape(sensitivity.shape)
        metric_weights = np.asarray(metric_weights)
        return self._contract_ri_integral_derivatives(three_weights, metric_weights, workers)

    def _contract_ri_integral_derivatives(self, three_weights, metric_weights, workers):
        primary, auxiliary, transform, aux_transform = self._ri[:4]
        if transform is not None:
            from scipy.sparse import csr_matrix
            packed = _packed_ri_adjoint(three_weights, transform, aux_transform, self._ri_pair_mask)
            aux = csr_matrix(aux_transform)
            metric_weights = np.asarray([aux @ m @ aux.T for m in metric_weights])
        else:
            p, q = np.tril_indices(len(primary))
            packed = three_weights[:, :, p, q] + three_weights[:, :, q, p]
            packed[:, :, p == q] *= .5
            if self._ri_pair_mask is not None:
                packed *= self._ri_pair_mask
        return gaussian._integrals_cpp.contract_ri_derivatives(
            *self._ri_shell_inputs, packed, metric_weights, self.mol.natom,
            1, self.mol.workers if workers is None else resolve_workers(workers), self._omega)

    @cached_property
    def _ri_shell_inputs(self):
        primary, auxiliary = self._ri[:2]
        coords = self.mol.atom_coords()
        def owners(signatures):
            delta = np.linalg.norm(np.asarray([s[1] for s in signatures])[:, None]
                                   - coords[None], axis=2)
            if np.any(delta.min(axis=1) > 1e-10):
                raise ValueError('RI basis center does not belong to an atom.')
            return np.asarray(delta.argmin(axis=1), dtype=np.int64)
        return (
            tuple(gaussian._pack_signatures_for_numba(primary)),
            tuple(gaussian._pack_signatures_for_numba(auxiliary)),
            owners(primary), owners(auxiliary))

    def _contract_cd_derivatives(self, observables, exchange_fraction, **controls):
        """Build packed factor adjoints in rank blocks, in the source AO basis."""
        data = self.mol._cd_factor_data
        pair = gaussian._as_ri_pair_factors(data['factors'], data['nao'])
        p, q = np.tril_indices(data['nao'])
        diagonal = p == q
        _, transform = _basis_and_transform(self.mol)
        transform = transform if data['transform'] is None else None
        root = pair[:, data['pivots']].T
        weights = np.empty((len(observables), *pair.shape))
        for index, terms in enumerate(observables):
            densities = []
            for scale, left, right in terms:
                if transform is not None:
                    left, right = transform@left@transform.T, transform@right@transform.T
                densities.append((scale, .5*(left+left.T), .5*(right+right.T)))
            bar = weights[index]
            if not exchange_fraction:
                # Coulomb factor adjoints are sums of rank-two outer products.
                # Apply the triangular solve before expanding into pair space.
                bar.fill(0.)
                connection = np.zeros((len(pair), len(pair)))
                for scale, left, right in densities:
                    left_pair = left[p, q]+left[q, p]
                    right_pair = right[p, q]+right[q, p]
                    left_pair[diagonal] *= .5
                    right_pair[diagonal] *= .5
                    charges = pair @ np.column_stack((left_pair, right_pair))
                    solved = solve_triangular(root.T, charges, lower=False)
                    bar += scale*(solved[:, 1, None]*left_pair
                                  + solved[:, 0, None]*right_pair)
                    connection -= scale*(charges[:, 1, None]*charges[:, 0]
                                         + charges[:, 0, None]*charges[:, 1])
            for start in range(0, len(pair) if exchange_fraction else 0, 32):
                stop = min(start+32, len(pair))
                factors = gaussian._pair_factors_to_full(pair[start:stop], data['nao'])
                sensitivity = np.zeros_like(factors)
                for scale, left, right in densities:
                    sensitivity += scale*(
                        np.einsum('Ppq,pq->P', factors, right)[:, None, None]*left
                        +np.einsum('Ppq,pq->P', factors, left)[:, None, None]*right)
                    if exchange_fraction and scale:
                        exchange = left@factors@right
                        sensitivity -= scale*exchange_fraction*(exchange+exchange.transpose(0, 2, 1))
                bar[start:stop] = sensitivity[:, p, q]+sensitivity[:, q, p]
                bar[start:stop, diagonal] *= .5
            if exchange_fraction:
                connection = -bar@pair.T
                weights[index] = solve_triangular(root.T, bar, lower=False)
            connection = np.tril(connection, -1)+.5*np.diag(np.diag(connection))
            metric = solve_triangular(root.T, connection, lower=False)
            metric = solve_triangular(root.T, metric.T, lower=False).T
            weights[index][:, data['pivots']] += metric
        directions = np.eye(self.mol.natom*3).reshape(-1, self.mol.natom, 3)
        return self._cd_columns(directions, sensitivities=weights, **controls).T.reshape(
            len(observables), self.mol.natom, 3)

    def _cd_columns(self, directions, workers=None, sensitivities=None, *,
                    early_contraction=True, screen_tol=0., kernel='auto', order=1, pair=-1, pairs=None):
        """Selected analytic first/second columns; order two is unscreened.

        ``pair=i*nmodes+j`` emits only that mixed block, with leading shape
        (1,1); -1 emits all pairs. No summed-direction polarization is used.
        ``pairs`` selects an integer (n,2) array of direction pairs in one
        shell pass and returns shape (n,1,ncolumn,npair). It excludes ``pair``.
        With sensitivities, second derivatives contract directly to
        (n,1,nobservable), or (nmodes,nmodes,nobservable) without selection;
        the exact unscreened shell recurrence is unchanged.
        Early second contractions accumulate observable-weighted 9x9
        center derivatives before projecting into the requested directions;
        this avoids shell-target storage and repeated mode-pair projection.
        ``early_contraction=False`` retains the late contraction reference.
        First columns reuse the second-derivative dependency planner to
        evaluate only ancestors of requested shifted HRR terms. Shared HRR
        expansions are evaluated once per primitive quartet. First columns
        also batch primitive quartets using the curvature recurrence kernel.
        First columns use the existing compact dependency layout rather
        than rectangular angular/moment workspaces. This is an
        exact contraction/recurrence scheduling change, with the same
        fixed-pivot formulation and restrictions cited in this module.
        The Gaussian recurrence adapts Obara and Saika, JCP 84, 3963 (1986),
        doi:10.1063/1.450106; dependency pruning drops no requested terms.
        Uncontracted first columns share one output across workers, with
        striped column locks protecting overlapping AO transformations.
        Scalar contractions retain small private reductions. The diagnostic
        private_output_bytes reports the aggregate private output allocation;
        recurrence workspaces remain worker-local. Parallel addition order
        may change roundoff, but no screening or derivative terms are changed.
        Curvature retains a fixed scalar recurrence table and reuses one HRR
        buffer for the mutually exclusive scalar/batched paths. Batched column
        buffers share the existing 32 MiB per-worker allowance. Curvature tasks
        group equal centers and angular classes; numerical HRR plans are
        discarded after their group, while symbolic plans remain reusable.
        ``recurrence_workspace_bytes`` sums worker peak allocations for scalar
        and batched recurrence tables, index scratch, and batched HRR outputs; it excludes
        recipe caches, Python arrays, and allocator overhead.
        """
        if kernel not in ('auto', 'recurrence', 'rys'):
            raise ValueError('Derivative kernel must be auto, recurrence, or rys.')
        if not np.isfinite(screen_tol) or screen_tol < 0:
            raise ValueError('screen_tol must be finite and nonnegative.')
        data = getattr(self.mol, '_cd_factor_data', None)
        if data is None:
            raise NotImplementedError('CD derivatives require build-time factor provenance.')
        if not hasattr(gaussian._integrals_cpp, 'compute_eri_derivative_columns'):
            raise RuntimeError('Rebuild the Gaussian integral extension for CD derivative columns.')
        if self._cd_arrays is None:
            basis, _ = _basis_and_transform(self.mol)
            packed = gaussian._pack_signatures_for_numba(tuple(_basis_signature(fn) for fn in basis))
            arrays = tuple(np.ascontiguousarray(a, dtype=dtype) for a, dtype in
                           zip(packed, (np.int64, float, float, float, np.int64)))
            owners = _atom_ids_for_basis(basis, self.mol.atom_coords())
            source = data['transform']
            source = np.eye(len(basis)) if source is None else source
            self._cd_arrays = arrays + (np.ascontiguousarray(owners, dtype=np.int64),
                                        np.ascontiguousarray(source, dtype=float),
                                        np.ascontiguousarray(data['pivots'], dtype=np.int64))
        shells, origins, exps, weights, nprim, owners, source, pivots = self._cd_arrays
        if workers is None:
            workers = gaussian._builtin_worker_count(self.mol, len(shells))
        directions = np.ascontiguousarray(directions, dtype=float).reshape(-1, self.mol.natom, 3)
        result, self.derivative_info = gaussian._integrals_cpp.compute_eri_derivative_columns(
            shells, origins, exps, weights, nprim, owners, directions, source, pivots, workers, sensitivities,
            early_contraction, int(kernel == 'rys'), screen_tol, True, order, pair, pairs)
        return result

    def _cd_derivative(self, direction):
        columns = self._cd_columns(direction[None])[0]
        data = self.mol._cd_factor_data
        _, ao_transform = _basis_and_transform(self.mol)
        source_transform = data['transform']
        pair = gaussian._as_ri_pair_factors(data['factors'], data['nao'])
        # The pivot submatrix is a Cholesky root. Differentiate its triangular
        # solve in blocks rather than updating every rank in a Python loop.
        root = pair[:, data['pivots']].T
        _, dpair = _cholesky_factor_response(root, pair, columns, pivots=data['pivots'])
        factors = gaussian._pair_factors_to_full(pair, data['nao'])
        derivative = gaussian._pair_factors_to_full(dpair, data['nao'])
        if source_transform is None and ao_transform is not None:
            factors = gaussian.mo_pair_factors(factors, ao_transform, ao_transform)
            derivative = gaussian.mo_pair_factors(derivative, ao_transform, ao_transform)
        return factors, derivative

    def _prepare_ri(self):
        mol = self.mol
        info = self._ri_info
        basis, transform = _basis_and_transform(mol)
        primary = tuple(_basis_signature(fn) for fn in basis)
        auxiliary = gaussian._make_contraction_signatures(
            gaussian.load_basis_dict(info['auxbasis'], mol.atom_symbols()),
            mol.atom_symbols(), mol.atom_coords(), coord_types='c')
        aux_transform = None
        if transform is not None:
            aux_transform, _ = gaussian._global_cartesian_to_spherical_transform(auxiliary)
        solver = info['metric_solver']
        # Reuse the actual whitening root and Cartesian screening norms
        # when the fit was streamed in memory. Disk hits and large metrics
        # rebuild only the metric. Spectral response also needs discarded V.
        saved = getattr(mol, '_ri_metric_data', {}).get(bool(self._omega))
        if (solver == 'cholesky' and saved and saved['key'] == info.get('cache_key')
                and saved['primary'] == primary and saved['auxiliary'] == tuple(auxiliary)):
            root, norms, bounds = saved['root'], saved['norms'], saved['bounds']
            three = None
        else:
            metric, three = _ri_tensors(() if solver == 'cholesky' else primary, auxiliary,
                                        omega=self._omega)
            norms, bounds = np.sqrt(abs(np.diag(metric))), None
            metric = gaussian._project_ri_metric(metric, aux_transform)
            if solver == 'cholesky':
                root, three = np.linalg.cholesky(metric), None
        self._ri_pair_mask = None
        if info['screen_tol'] > 0 and info.get('three_center_screened') != 0:
            if bounds is None:
                bounds = gaussian._compute_pair_bounds(primary)
            p, q = gaussian._ao_pair_indices(len(primary))
            # Repeated norms give identical masks. Work in packed pairs and
            # bound the temporary products even when every norm is distinct.
            unique, inverse = np.unique(norms, return_inverse=True)
            retained = np.empty((len(unique), len(p)), dtype=bool)
            packed = bounds[p, q]
            step = max(1, (8 << 20)//packed.nbytes)
            for k in range(0, len(unique), step):
                retained[k:k+step] = unique[k:k+step, None]*packed >= info['screen_tol']
            self._ri_pair_mask = retained[inverse]
            if three is not None:
                three *= self._ri_pair_mask[:, gaussian._ao_pair_index_matrix(len(primary))]
        if solver == 'cholesky':
            # Symmetry checks and MO transforms only need the packed source.
            factors = self._factor_source
            spectral = None
        else:
            if transform is not None:
                three = np.einsum('AP,Amn,mi,nj->Pij', aux_transform, three,
                                  transform, transform, optimize=True)
            vals, vectors = np.linalg.eigh(metric)
            tol = float(getattr(mol, 'builtin_ri_metric_tol', 1e-10))
            keep = vals > tol
            if np.any(abs(vals-tol) < 1e-8 * max(tol, np.max(abs(vals)))):
                raise ValueError('RI metric eigenvalue is too close to the rank threshold.')
            f = np.zeros_like(vals)
            f[keep] = 1 / np.sqrt(vals[keep])
            root = (vectors * f) @ vectors.T
            factors = (root @ three.reshape(len(root), -1)).reshape(-1, mol.nao, mol.nao)
            spectral = (vals, vectors, f, keep)
        self._ri = (primary, auxiliary, transform, aux_transform, three,
                    root, factors, spectral)

    @staticmethod
    def _occupied_panel(factors, coeff):
        """AO rows with the auxiliary and occupied indices contiguous."""
        nao, no = coeff.shape
        panel = matmul(factors.reshape(-1, nao), coeff)
        return panel.reshape(len(factors), nao, no).transpose(1, 0, 2).reshape(nao, -1)

    def _occupied_rotation(self, rotation):
        """K[O U O.T] using the same B O panel on both sides."""
        bo = self._ri_occupied
        left = matmul(bo.reshape(-1, len(rotation)), rotation)
        return matmul(left.reshape(bo.shape), bo.T)

    def _transition_exchange(self, x, y, occ_pairs=None):
        """Exchange for O X.T + Y O.T and optional state-pair differences.

        X and Y are virtual-space amplitudes expressed as AO columns. Reuse
        the same B X and B Y for the virtual blocks of the differences.
        """
        bo = self._ri_occupied
        fields = np.empty((len(x), len(bo), len(bo)))
        panels = []
        for field, xi, yi in zip(fields, x, y):
            bx = self._occupied_panel(self.factors, xi)
            by = self._occupied_panel(self.factors, yi) if np.any(yi) else None
            matmul(bo, bx.T, out=field)
            if by is not None:
                field += matmul(by, bo.T)
            if occ_pairs is not None:
                panels.append((bx, by))
        if occ_pairs is None:
            return fields, None
        differences = np.empty((len(occ_pairs), len(bo), len(bo)))
        for out, oo, i, j in zip(differences, occ_pairs, *np.tril_indices(len(x))):
            xi, yi = panels[i]
            xj, yj = panels[j]
            matmul(xi, xj.T, out=out)
            if yi is not None and yj is not None:
                out += matmul(yi, yj.T)
            out += self._occupied_rotation(oo)
            out[:] = .5 * (out + out.T)
        return fields, differences

    def _exchange_response(self, change=None, derivative=None, *, rotation=None):
        """Contract either orbital motion or the integral derivative at fixed density."""
        if rotation is not None:
            cross = 2 * self._occupied_rotation(rotation)
        elif derivative is None:
            cross = 2 * matmul(self._occupied_panel(self.factors, change), self._ri_occupied.T)
        elif isinstance(derivative, _RICenterDerivative):
            cross = derivative._exchange_cross(self._ri_density, self._ri_density_orbitals)
        else:
            w = derivative.terms[0][0]
            left = (w.reshape(-1, self.mol.nao).T if self._ri_density_orbitals is None
                    else self._occupied_panel(w, self._ri_density_orbitals))
            cross = matmul(left, self._ri_density)
        return cross + cross.T

    def _ri_reflection(self, perm, signs):
        """Verify both Cartesian bases for a candidate sign operation."""
        primary, auxiliary, owners, aux = self._ri_shell_inputs
        origin = self.mol.symmetry_info.origin
        p = _cartesian_reflection(primary, owners, origin, perm, signs)
        a = _cartesian_reflection(auxiliary, aux, origin, perm, signs)
        return None if p is None or a is None else (p, a)

    def _ri_center_images(self):
        """Map equivalent auxiliary centers before screening the Cartesian triples."""
        atoms = np.arange(self.mol.natom)
        source = atoms.copy()
        operation = np.full(len(atoms), -1)
        operations = []
        for perm, signs in _center_reflections(self.mol):
            if not np.any(perm < source):
                continue
            image = self._ri_reflection(perm, signs)
            if image is None:
                continue
            operation[perm < source] = len(operations)
            source = np.minimum(source, perm)
            operations.append((perm, signs, *image))
        if not operations or not np.array_equal(source[source], source):
            return None, []
        images = [(operation == k, *op) for k, op in enumerate(operations)]
        return source == atoms, images

    @staticmethod
    def _ri_center_maps(representatives, images, primary, auxiliary, owners, aux):
        """Index reflected rows and pairs without expanding the planes."""
        i, j = gaussian._ao_pair_indices(len(owners))
        pairs = gaussian._ao_pair_index_matrix(len(owners))
        selected = np.ones(len(aux), bool) if representatives is None else representatives[aux]
        index = np.cumsum(selected) - 1
        rows = np.empty((3, len(aux), 3), dtype=np.intp)
        rows[:, :, 0] = index
        rows[:, :, 1:] = (0, 1)
        maps = np.empty((1 + len(images), len(i), 3), dtype=np.intp)
        maps[0, :, 0] = np.arange(len(i))
        maps[0, :, 1:] = (0, 1)
        for k, (targets, _, signs, p, a) in enumerate(images, 1):
            parity = np.prod(signs ** primary, axis=1)
            maps[k, :, 0] = pairs[p[i], p[j]]
            maps[k, :, 1] = p[i] < p[j]  # Reversing the pair exchanges the two slots.
            maps[k, :, 2] = parity[i] * parity[j]
            target = targets[aux]
            rows[:, target, 0] = index[a[target]]
            rows[:, target, 1] = k
            rows[:, target, 2] = signs[:, None] * np.prod(signs ** auxiliary[target], axis=1)
        return rows, maps, owners[i], owners[j], aux

    def _ri_spherical_centers(self, representatives, images):
        """Certify that projection commutes with every signed atom image."""
        bases = self._ri_shell_inputs
        mapped = [list(image) for image in images]
        powers, owners = [], []
        for side, transform in enumerate(self._ri[2:4]):
            cart = bases[side][0]
            ids = bases[2+side]
            i, j = np.nonzero(transform)
            first = np.argmax(abs(transform), axis=0)
            sph = ids[first]
            # Off-center packed pairs must retain their slot order. For
            # same-atom pairs only the sum of the two slots is ever used.
            if (np.any(np.diff(ids) < 0) or np.any(np.diff(sph) < 0)
                    or not np.array_equal(ids[i], sph[j])):
                return None
            for image in mapped:
                _, perm, xyz = image[:3]
                source = image[3+side]
                index = _basis_image(sph, perm)
                parity = np.prod(xyz ** cart, axis=1)
                if (not np.array_equal(parity[i], parity[first[j]])
                        or not np.array_equal(sph[index], perm[sph])
                        or not np.array_equal(transform[i, j], transform[source[i], index[j]])):
                    return None
                image[3+side] = index
            powers.append(cart[first])
            owners.append(sph)
        return self._ri_center_maps(representatives, mapped, *powers, *owners)

    def _clear_ri_directions(self):
        self._ri_components = self._ri_coefficients = self._ri_charge = None
        self._ri_occupied = self._ri_density = self._ri_density_orbitals = None
        self._ri_metric_products = {}

    def _prepare_ri_directions(self, natoms, occupied, density, density_orbitals=None,
                               *, active=None, short_range=None, defer_planes=False):
        """Share metric solves and shell recurrences across a sequence of atoms."""
        fits = (self,) if short_range is None else (self, short_range)
        for fit in fits:
            fit._clear_ri_directions()
        if natoms < 2:
            return
        for fit in fits:
            if fit._ri is None:
                fit._prepare_ri()
            fit._prepare_ri_coefficients(occupied, density, density_orbitals)
        if not defer_planes:
            self._prepare_ri_planes(natoms, active, short_range)

    def _prepare_ri_planes(self, natoms, active, short_range):
        """Allocate center derivatives only when the orbital solve releases its grid."""
        if natoms < 3:
            return
        # Only the raw shell pass is common. Each interaction retains its
        # own metric, Cartesian mask and projection onto the fitted space.
        if (short_range is not None and self.mol is short_range.mol and not self._omega
                and short_range._omega > 0 and self._ri[:2] == short_range._ri[:2]):
            self._prepare_ri_components(active, short_range)
        else:
            self._prepare_ri_components(active)
            if short_range is not None:
                short_range._prepare_ri_components(active)

    def _prepare_ri_coefficients(self, occupied, density, density_orbitals):
        root, factors, spectral = self._ri[5:8]
        # As in occupied metric curvature, Q = M^-1 V = L^-T B. Retain
        # both packed Q for the metric and AO Q for transition contractions.
        panel_bytes = len(factors) * occupied.nbytes
        full_bytes = len(factors) * self.mol.nao**2 * factors.dtype.itemsize
        if (spectral is None and 3 * full_bytes + panel_bytes <= _RI_COLUMN_BYTES
                and np.array_equal(density, density.T)):
            q = _ri_dual_coefficients(root, self._ri_pair_factors)
            dual = gaussian._pair_factors_to_full(q, self.mol.nao)
            self._ri_coefficients = q, dual
            self._ri_occupied = self._occupied_panel(self.ri_response_factors, occupied)
            # Only use the orbitals which actually generated the SCF density.
            # Otherwise retain D Q for arbitrary or externally supplied D.
            n = self.mol.nao
            if not self._omega:
                d = gaussian._density_to_pair_vector(density, n)
                self._ri_charge = d, q @ d
            c = density_orbitals
            if (c is not None and c.shape == occupied.shape and 2*c.shape[1] < n
                    and np.array_equal(density, (2*c) @ c.T)):
                self._ri_density_orbitals = c
                self._ri_density = self._occupied_panel(dual, 2*c).T
            else:
                self._ri_density_orbitals = None
                qd = matmul(dual.reshape(-1, n), density.T)
                self._ri_density = qd.reshape(dual.shape).swapaxes(1, 2).reshape(-1, n)

    def _prepare_ri_components(self, active, short_range=None):
        axes = (0, 1, 2) if active is None else tuple(np.flatnonzero(active.any(axis=0)))
        if not axes:
            return
        primary = self._ri[0]
        npair = len(primary)*(len(primary)+1)//2
        representatives, images = self._ri_center_images()
        aux = self._ri_shell_inputs[3]
        nrows = len(aux) if representatives is None else np.count_nonzero(representatives[aux])
        size = len(axes) * 8 * (2*nrows*npair + len(aux)**2)
        size += (3*(1+len(images))*npair + 9*len(aux) + 2*npair) * np.dtype(np.intp).itemsize
        if size > _RI_COLUMN_BYTES:
            return
        bits = sum(1 << int(k) for k in axes)
        try:
            omega = self._omega if short_range is None else short_range._omega
            arrays = gaussian._integrals_cpp.ri_derivative_columns(
                *self._ri_shell_inputs, self.mol.natom, 0, 3,
                None, None, None, None, omega, True, representatives, bits,
                short_range is not None, self.mol.workers)
        except NotImplementedError:
            return  # Use the regular directional fallback for incomplete shells.
        fits = (self,) if short_range is None else (self, short_range)
        maps = None
        # With enough repeated images it is cheaper to project the two
        # representative planes once than to transform overlapping panels.
        if (images and active is not None and 2*nrows <= len(aux)
                and 3*size <= _RI_COLUMN_BYTES
                and all(fit._ri_coefficients is not None and fit._ri[2] is not None
                        and fit._ri_spherical_maps is not None
                        and all(fit._ri_mask_invariant(image[1]) for image in images)
                        for fit in fits)):
            maps = self._ri_spherical_centers(representatives, images)
        spherical = maps is not None
        if not spherical:
            p, a, owners, aux = self._ri_shell_inputs
            maps = self._ri_center_maps(representatives, images, p[0], a[0], owners, aux)
        for fit, three, metric in zip(fits, arrays[::2], arrays[1::2]):
            if spherical:
                three, metric = fit._project_ri_planes(three, metric, representatives, maps[-1])
                fit._batch_ri_metric(active, axes, maps[-1], metric, _RI_COLUMN_BYTES - 3*size)
            fit._ri_components = _RIComponents(three, metric, axes, maps, spherical)

    def _project_ri_planes(self, three, metric, representatives, owners):
        """Project screened primary slots and the unscreened first metric index."""
        pairs, aux = self._ri_spherical_maps
        selected = representatives[self._ri_shell_inputs[3]]
        transform = aux[representatives[owners]][:, selected]
        mask = self._ri_pair_mask
        if mask is not None:
            three *= mask[selected]
        planes = np.empty((len(three), transform.shape[0], pairs.shape[0]))
        for plane, cart in zip(planes, three):
            plane[:] = (pairs @ (transform @ cart).T).T
        return planes, np.stack([aux @ (aux @ m.T).T for m in metric])

    def _batch_ri_metric(self, active, axes, owners, metric, budget):
        """Apply R Q once per axis to the requested auxiliary rows only."""
        q = self._ri_coefficients[0]
        if np.count_nonzero(active[owners]) * q.shape[1] * q.itemsize > budget:
            return
        for axis, r in zip(axes, metric):
            rows = np.flatnonzero(active[owners, axis])
            product = matmul(r[rows], q)
            for atom in np.flatnonzero(active[:, axis]):
                lo, hi = np.searchsorted(owners[rows], (atom, atom+1))
                self._ri_metric_products[3*atom + axis] = product[lo:hi]

    def _ri_center_panels(self, atom, axis, mask=None):
        """Apply symmetry and destination screening to only the moving entries."""
        cache = self._ri_components
        rows, pairs, p, q, owners = cache.maps
        three, axes = cache.three, cache.axes
        k = axes.index(axis)
        moved = np.flatnonzero(owners == atom)
        cols = np.flatnonzero((p == atom) | (q == atom))
        # Slot zero or one for an off-center pair, both for a local pair.
        slot = np.where(p[cols] != atom, 1, np.where(q[cols] != atom, 0, 2))
        da, dp = gaussian._integrals_cpp.ri_center_panels(
            three[k], three[len(axes)+k], rows[axis], pairs, moved,
            np.column_stack((cols, slot)), mask)
        return moved, da, cols, dp, cache.metric[k]

    def _ri_axis(self, coord):
        """Stream packed three-center and metric derivatives one atom at a time."""
        atom, axis = divmod(int(coord), 3)
        cache = self._ri_components
        if cache is not None and not cache.spherical and axis in cache.axes:
            rows, da, cols, dp, metric = self._ri_center_panels(atom, axis)
            packed = np.zeros((len(dp), da.shape[1]))
            packed[rows] = da
            packed[:, cols] += dp
            a = (self._ri_shell_inputs[3] == atom).astype(np.int8)
            return packed, metric * (a[:, None] - a)
        if self._ri_columns is not None and self._ri_columns[0] == atom:
            _, packed, metric = self._ri_columns
            return packed[axis], metric[axis]
        self._ri_columns = None
        primary, auxiliary = self._ri[:2]
        npair = len(primary)*(len(primary)+1)//2
        # Each range has its own metric and mask. Bound the XYZ buffer per fit.
        xyz_bytes = 3 * 8 * len(auxiliary) * (npair + len(auxiliary))
        count = 3 if axis == 0 and xyz_bytes <= min(_RI_COLUMN_BYTES, 256 << 20) else 1
        packed, metric = gaussian._integrals_cpp.ri_derivative_columns(
            *self._ri_shell_inputs, self.mol.natom, int(coord), count,
            None, None, None, None, self._omega)
        if count == 1:
            return packed, metric
        self._ri_columns = atom, packed, metric
        return packed[axis], metric[axis]

    @cached_property
    def _ri_mask_rows(self):
        """Represent identical screening decisions by one auxiliary row."""
        mask = self._ri_pair_mask
        packed = np.packbits(mask, axis=1)
        # Compare the complete bit strings, including trailing zero bytes.
        keys = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
        _, rows, inverse = np.unique(keys, return_index=True, return_inverse=True)
        return rows[inverse]

    def _ri_mask_invariant(self, perm):
        """Check the actual screened Cartesian triples for an axis sign flip."""
        mask = self._ri_pair_mask
        if mask is None or np.array_equal(perm, np.arange(len(perm))):
            return True
        # The mask is fixed for the lifetime of this response. The CPKS and
        # nuclear-direction reductions can use the same atom permutation.
        key = tuple(perm)
        if key in self._ri_mask_checks:
            return self._ri_mask_checks[key]
        primary, auxiliary = (_basis_image(ids, perm) for ids in self._ri_shell_inputs[2:])
        p, q = gaussian._ao_pair_indices(len(primary))
        pairs = gaussian._ao_pair_index_matrix(len(primary))[primary[p], primary[q]]
        rows = self._ri_mask_rows
        left, right = np.unique([rows, rows[auxiliary]], axis=1)
        invariant = np.array_equal(mask[left], mask[np.ix_(right, pairs)])
        self._ri_mask_checks[key] = invariant
        return invariant

    @cached_property
    def _ri_spherical_maps(self):
        """Transpose the shell-sparse adjoint for all directions of one fit."""
        from scipy.sparse import csr_matrix

        transform, aux_transform = self._ri[2:4]
        # Bound temporary COO indices and coefficients during construction.
        if 64 * np.count_nonzero(transform)**2 > min(_RI_COLUMN_BYTES, 32 << 20):
            return None
        pairs = _cartesian_pair_map(transform)
        i, j = np.tril_indices(self.mol.nao)
        return pairs[:, i*self.mol.nao + j].T.tocsr(), csr_matrix(aux_transform.T)

    @cached_property
    def _ri_pair_factors(self):
        # Cholesky uses the fitted B. Spectral response needs the unwhitened V.
        three = self._ri[4]
        source = self._factor_source if three is None else three
        return gaussian._as_ri_pair_factors(source, self.mol.nao)

    def _ri_shell_direction(self, direction):
        coords = np.flatnonzero(direction)
        if len(coords) == 1 and direction.flat[coords[0]] == 1.:
            return self._ri_axis(coords[0])
        primary, auxiliary = self._ri[:2]
        packed = np.zeros((len(auxiliary), len(primary)*(len(primary)+1)//2))
        metric = np.zeros((len(auxiliary), len(auxiliary)))
        for coord in coords:
            column, dm = self._ri_axis(coord)
            packed += direction.flat[coord] * column
            metric += direction.flat[coord] * dm
        return packed, metric

    def _ri_center_coordinate(self, direction):
        coords = np.flatnonzero(direction)
        if (len(coords) == 1 and direction.flat[coords[0]] == 1.
                and self._has_ri_centers(coords)):
            return coords[0]
        return None

    def _has_ri_centers(self, coordinates):
        return (self._ri_components is not None and self._ri[2] is not None
                and self._ri_spherical_maps is not None
                and all(i % 3 in self._ri_components.axes for i in coordinates))

    def _center_workspace(self):
        """Size the moving auxiliary rows and moving primary columns of one fit."""
        _, _, p, q, aux = self._ri_components.maps
        rows = np.bincount(aux).max()
        cols = sum(np.bincount(index, minlength=self.mol.natom) for index in (p, q)).max()
        return 8 * (rows * (len(p) + len(aux)) + cols * len(aux))

    def _ri_project_center(self, coord):
        """Project only the moving AO pairs and auxiliary rows for one coordinate."""
        atom, axis = divmod(int(coord), 3)
        if self._ri_components.spherical:
            rows, da, cols, dp, metric = self._ri_center_panels(atom, axis)
            return rows, da, cols, dp, metric[rows]
        pairs, aux = self._ri_spherical_maps
        rows, da, cols, dp, metric = self._ri_center_panels(atom, axis, self._ri_pair_mask)
        active = aux[:, rows]
        moved = np.flatnonzero(np.diff(active.indptr))
        active = active[moved]
        da = active @ (pairs @ da.T).T
        subset = pairs[:, cols]
        target = np.flatnonzero(np.diff(subset.indptr))
        dp = (subset[target] @ (aux @ dp).T).T
        dm = active @ (aux @ metric[rows].T).T
        return moved, da, target, dp, dm

    def _ri_primitive_derivative(self, direction):
        """Return the moving three-center derivative in packed pairs and the metric derivative."""
        if self._ri is None:
            self._prepare_ri()
        primary, auxiliary, transform, aux_transform = self._ri[:4]
        if self._ri_components is not None:
            coord = self._ri_center_coordinate(direction)
            if coord is not None:
                rows, da, cols, dp, dm = self._ri_project_center(coord)
                packed = np.zeros((len(dp), da.shape[1]))
                packed[rows] = da
                packed[:, cols] += dp
                metric = np.zeros((len(dp), len(dp)))
                metric[rows] = dm
                return packed, metric + metric.T
        try:
            packed, metric = self._ri_shell_direction(direction)
        except NotImplementedError:
            # Incomplete or high-angular-momentum shells need the full-range fallback.
            if self._omega:
                raise
            three, metric = self._ri_augmented_direction(primary, auxiliary, direction)
            packed = gaussian._as_ri_pair_factors(three, len(primary))
        if self._ri_pair_mask is not None:
            packed = packed * self._ri_pair_mask
        if transform is not None and self._ri_spherical_maps is not None:
            pairs, aux = self._ri_spherical_maps
            metric = (aux @ (aux @ metric).T).T
            packed = (pairs @ (aux @ packed).T).T
        elif transform is not None:
            metric, packed = gaussian._transform_ri_tensors_to_spherical(
                metric, packed, transform, aux_transform)
        return packed, metric

    def _ri_augmented_direction(self, primary, auxiliary, direction):
        coords = np.asarray(self.mol.atom_coords())
        def owners(signatures):
            return np.argmin(np.linalg.norm(
                np.array([sig[1] for sig in signatures])[:, None] - coords[None], axis=2), axis=1)
        p_exp, p_map = _augment(primary, _directional_signatures(primary, owners(primary), direction))
        a_exp, a_map = _augment(auxiliary, _directional_signatures(auxiliary, owners(auxiliary), direction))
        metric, j3 = _ri_tensors(p_exp, a_exp)
        np_, na = len(primary), len(auxiliary)
        dmetric = np.array([metric[indices, :na].sum(axis=0) for indices in a_map])
        dmetric += dmetric.T.copy()
        dj3 = np.array([j3[indices, :np_, :np_].sum(axis=0) for indices in a_map])
        primary_term = np.stack([j3[:na, indices, :np_].sum(axis=1) for indices in p_map], axis=1)
        dj3 += primary_term + primary_term.transpose(0, 2, 1)
        return dj3, dmetric

    def _ri_derivative(self, direction):
        packed, dmetric = self._ri_primitive_derivative(direction)
        root, factors, spectral = self._ri[5:8]
        if self._ri_coefficients is not None:
            # d(V.T M^-1 V) = W.T Q + Q.T W, W = dV - dM Q / 2.
            # Only the bilinear operator needs this gauge, never individual B'.
            q, factors = self._ri_coefficients
            # M' vanishes outside rows and columns on moving centers.
            moved = np.any(direction != 0., axis=1)[self._ri_shell_inputs[3]]
            aux_transform = self._ri[3]
            if aux_transform is not None:
                moved = np.any(aux_transform[moved] != 0., axis=0)
            rows = np.flatnonzero(moved)
            if 0 < 2*len(rows) < len(q):
                derivative = matmul(dmetric[:, rows], q[rows])
                derivative[rows] = matmul(dmetric[rows], q)
            else:
                derivative = matmul(dmetric, q)
            derivative *= -.5
            derivative += packed
        elif spectral is None:
            factors = self.ri_response_factors
            _, derivative = _cholesky_factor_response(root, self._ri_pair_factors, packed, metric=dmetric)
        else:
            _, vectors, _, _ = spectral
            divided = _metric_divided_difference(spectral)
            droot = vectors @ (divided * (vectors.T @ dmetric @ vectors)) @ vectors.T
            derivative = droot @ self._ri_pair_factors + root @ packed
        return factors, derivative


class _RICenterDerivative(CoulombIntegrals):
    """Bilinear RI derivative with only moving auxiliary rows and AO pairs.

    R is the derivative on the first metric index. Since M'=R+R.T,
    W=V'-R Q yields the same W.T Q + Q.T W as the symmetric split,
    while the metric correction touches only auxiliary rows on this atom.
    """

    def __init__(self, fit, coord):
        super().__init__()
        self.q, self.dual = fit._ri_coefficients
        self._ri_charge = fit._ri_charge
        self.rows, self.da, self.cols, self.dp, r = fit._ri_project_center(coord)
        correction = fit._ri_metric_products.get(coord)
        self.da -= matmul(r, self.q) if correction is None else correction
        atom = coord // 3
        moving = fit._ri_shell_inputs[2] == atom
        self.ao = np.flatnonzero(np.any(fit._ri[2][moving] != 0, axis=0))

    @cached_property
    def terms(self):
        # General transition fields still need AO factors when the packed
        # transition adjoints exceed their memory budget.
        packed = np.zeros_like(self.q, order='C')
        packed[self.rows] = self.da
        packed[:, self.cols] += self.dp
        w = gaussian._pair_factors_to_full(packed, self.dual.shape[1])
        self._terms = ((w, self.dual), (self.dual, w))
        return self._terms

    def j(self, density):
        n = self.dual.shape[1]
        d = gaussian._density_to_pair_vector(density, n)
        charge = (self._ri_charge[1] if self._ri_charge is not None
                  and np.array_equal(self._ri_charge[0], d) else self.q @ d)
        change = self.dp @ d[self.cols]
        change[self.rows] += self.da @ d
        result = change @ self.q + charge[self.rows] @ self.da
        result[self.cols] += charge @ self.dp
        return gaussian._pair_vector_to_symmetric_matrix(result, n)

    def _exchange_cross(self, density, occupied):
        """Contract W with the stored SCF density times Q in AO space."""
        rank, n, _ = self.dual.shape
        h = density.reshape(rank, -1, n)
        aux = gaussian._pair_factors_to_full(self.da, n)
        left = (aux.reshape(-1, n).T if occupied is None else self._occupied_panel(aux, occupied))
        rows = self.rows
        if len(rows) and rows[-1] - rows[0] + 1 == len(rows):
            rows = slice(rows[0], rows[-1]+1)
        cross = matmul(left, h[rows].reshape(-1, n))
        strip = _ri_primary_strip(self.dp, self.cols, self.ao, n)
        if occupied is None:
            right = h[:, self.ao].reshape(-1, n)
            left = strip
        else:
            # Only the moving rows of D Q are needed for the transposed strip.
            right = matmul(density.T.reshape(-1, h.shape[1]), occupied[self.ao].T).reshape(n, -1).T
            left = matmul(strip.reshape(-1, n), occupied).reshape(rank, len(self.ao), -1)
        cross += matmul(strip.reshape(-1, n).T, right)
        cross[self.ao] += matmul(left.transpose(1, 0, 2).reshape(len(self.ao), -1), density)
        return cross

    def _project_ri_derivative(self, weights, start=0):
        blocks = weights.reshape(len(weights), -1, self.q.shape[1])
        rows, da, dp = self.rows, self.da, self.dp
        if blocks.shape[1] != len(self.q):
            # Slice after forming R Q, whose inner index spans the full metric.
            stop = start + blocks.shape[1]
            lo, hi = np.searchsorted(rows, (start, stop))
            rows, da, dp = rows[lo:hi] - start, da[lo:hi], dp[start:stop]
        result = np.zeros(len(weights), dtype=np.result_type(weights, self.da))
        for src, dst in _pair_runs(rows):
            result += np.einsum('nri,ri->n', blocks[:, src], da[dst])
        for src, dst in _pair_runs(self.cols):
            result += np.einsum('nri,ri->n', blocks[:, :, src], dp[:, dst])
        return result


def _metric_divided_difference(spectral):
    vals, vectors, f, keep = spectral
    delta = vals[:, None]-vals[None, :]
    divided = np.zeros_like(delta)
    both = keep[:, None] & keep[None, :]
    roots = np.sqrt(np.maximum(vals, 0))
    denom = roots[:, None]*roots[None, :]*(roots[:, None]+roots[None, :])
    np.divide(-1., denom, out=divided, where=both)
    mixed = keep[:, None] != keep[None, :]
    np.divide(f[:, None]-f[None, :], delta, out=divided, where=mixed)
    return divided
