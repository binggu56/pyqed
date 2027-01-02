"""Relaxed canonical RHF/RKS orbital and integral tangents in atomic units."""

from copy import copy
from dataclasses import dataclass
from functools import cached_property, partial
import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, lu_factor, lu_solve, solve_triangular
from pyqed.linalg import matmul
from ._libxc import get_restricted_functional
from .basis import contract_jk_s8
from .basis_derivatives import (
    one_electron_derivatives,
    iter_eri_first_derivative_columns,
    _ao_atom_indices,
)
from .hf.rhf import get_jk
from .hf.hessian import _fitted_parity_blocks, _MO_FACTOR_BYTES
from .dft import curvature
from .dft.curvature import _orbital_response_matrix
from .dft.xc import hybrid_coeff, xc_kernel
from .orbital_response import OrbitalResponse
from .dft.grid import (
    AOGrid, _density_variables, _weighted_gradient, becke_weight_response, density_variables, potential,
)
from .dft.range_separation import parameters, short_range_exchange
from .eri_response import CoulombIntegrals


def packed_derivatives(mol, atoms):
    n = mol.nao * (mol.nao + 1) // 2
    data = np.empty((len(atoms) * 3, n * (n + 1) // 2))
    for lo, hi, block in iter_eri_first_derivative_columns(mol, atoms=atoms):
        for p in range(lo, hi):
            data[:, p * (p + 1) // 2 : (p + 1) * (p + 2) // 2] = block[:, p - lo, : p + 1]
    return data


def factor_jk(deri, d):
    return deri.j(d), deri.k(d)


_PROBE_BYTES = 256 << 20


def _check_orbital_response(matrix, *, coupling=0.):
    """Check conditioning globally. Return False if coupled blocks need a dense solve."""
    parts = matrix if isinstance(matrix, list) else [matrix]
    if coupling or sum(map(len, parts)) >= 128:
        # Also bound the norm of a block correction by 1/4096. Four
        # successive powers then leave less than 4e-15 of the initial RHS.
        shift = max(max(np.linalg.norm(m, np.inf) for m in parts) * 1e-9, 4096 * coupling)
        try:
            for part in parts:
                shifted = part.copy(order='F')
                shifted.flat[::len(part)+1] -= shift
                cholesky(shifted, overwrite_a=True)
            return True
        except np.linalg.LinAlgError:
            if coupling:
                return False
    singular = [np.linalg.svd(m, compute_uv=False) for m in parts]
    smallest = min(s[-1] for s in singular)
    if smallest == 0 or max(s[0] for s in singular) > 1e12 * smallest:
        raise ValueError("Singular orbital response.")
    return True


class _OrbitalBlocks:
    """A real VO operator in parity blocks, acting in the input MO basis."""

    def __init__(self, parts, sectors, uo, uv, eo_cross, ev_cross, metric=None):
        self.parts, self.sectors = parts, sectors
        self.uo, self.uv = uo, uv
        self.eo_cross, self.ev_cross = eo_cross, ev_cross
        self.metric = metric

    def metric_response(self, rotation):
        """Project the J/K response of 4 O U O.T into the VO space."""
        u = self.uo.T @ rotation @ self.uo
        out = np.empty(len(self.uv) * len(self.uo))
        for idx, (j, k, matrix) in zip(self.sectors, self.metric):
            out[idx] = matrix @ (u[j, k] * np.where(j == k, 1., 2.))
        return self.uv @ out.reshape(len(self.uv), -1) @ self.uo.T

    def _rotate(self, x, back=False):
        o, v = self.uo, self.uv
        panels = np.ascontiguousarray(x.T).reshape(-1, len(v), len(o))
        out = v @ panels @ o.T if back else v.T @ panels @ o
        return out.reshape(x.T.shape).T

    def _coupling(self, x):
        # Preserve the small inter-sector terms of the original gap operator.
        panels = x.T.reshape(-1, len(self.uv), len(self.uo))
        out = self.ev_cross @ panels - panels @ self.eo_cross
        return out.reshape(x.T.shape).T

    def __matmul__(self, vectors):
        x = self._rotate(vectors)
        result = self._coupling(x)
        for idx, part in zip(self.sectors, self.parts):
            result[idx] += matmul(part, x[idx])
        return self._rotate(result, back=True)

    def factor(self):
        bound = np.linalg.norm(self.eo_cross, np.inf) + np.linalg.norm(self.ev_cross, np.inf)
        if not _check_orbital_response(self.parts, coupling=bound):
            return False
        self.factors = [lu_factor(part) for part in self.parts]
        return True

    def solve(self, rhs):
        def diagonal(b):
            result = np.empty_like(b)
            for idx, factors in zip(self.sectors, self.factors):
                result[idx] = lu_solve(factors, b[idx])
            return result

        b = self._rotate(rhs)
        solution = diagonal(b)
        residual = self._coupling(solution)
        tol = 1e-12 * np.linalg.norm(b)
        for _ in range(3):
            if np.linalg.norm(residual) <= tol:
                break
            correction = diagonal(residual)
            solution -= correction
            residual = -self._coupling(correction)
        if np.linalg.norm(residual) > tol:
            raise ValueError("Inter-sector orbital response did not converge.")
        return self._rotate(solution, back=True)


def _parity_fits(mol, coulomb, short):
    """Prepare both screening masks without unpacking either RI tensor."""
    if (short is None or coulomb is None or getattr(mol, 'symmetry_info', None) is None
            or not isinstance(getattr(mol, 'builtin_auxbasis', None), str)):
        return None
    fits = coulomb, short
    if any(not fit._ri_info or fit._ri_info.get('metric_solver') != 'cholesky'
           or len(fit._factor_source)*mol.nao**2*8 > _MO_FACTOR_BYTES for fit in fits):
        return None
    for fit in fits:
        fit._prepare_ri()
    return fits


def _response_key(mf, sr):
    """The response is independent of the requested roots and their phases."""
    from .response import _derivative_key
    return _derivative_key(mf), id(mf.grid.ao_grad), id(mf.mol.symmetry_info), id(sr.factors)


def _parity_response(mf, co, cv, eo, ev, hyb, kernel, beta, fits, probe, *,
                     initial_roots=0, mo_cache=None):
    """Build both fitted response operators in the common discrete symmetry."""
    mol, grid = mf.mol, mf.grid
    plan = curvature._xc_reflection_blocks(mol, co, cv, grid, kernel, fits)
    if plan is None or len(plan[-1]) < 2:
        return None
    _, _, uo, uv, po, pv, sectors = plan
    if initial_roots:
        # Budget both operators, the largest sector solve, trial vectors and an
        # upper bound on the optional VO/OO metric before allocating blocks.
        n = len(eo)
        size = 2 * sum(len(idx)**2 for idx in sectors) + 4 * max(map(len, sectors))**2
        size += 8 * n * len(ev) * initial_roots
        if 8 * (size + n*(n+1)//2 * n*len(ev)) > _PROBE_BYTES:
            return None
    if uo is None:
        uo = np.eye(len(eo))
    if uv is None:
        uv = np.eye(len(ev))
    ho, hv = uo.T @ (eo[:, None]*uo), uv.T @ (ev[:, None]*uv)
    eo_cross = ho * (po[:, None] != po)
    ev_cross = hv * (pv[:, None] != pv)
    if max(np.max(abs(eo_cross)), np.max(abs(ev_cross))) > 1e-10:
        return None
    plus = curvature._add_orbital_xc(None, mol, co, cv, grid, kernel, 512, blocks=plan)
    do_minus = probe and sum(m.nbytes for m in plus) <= _PROBE_BYTES
    minus = [] if do_minus else None
    # A packed occupied motion needs only VO/OO pairs of matching parity.
    j, k = np.tril_indices(len(eo))
    metric = [] if len(j)*len(eo)*len(ev)*8 <= _PROBE_BYTES else None
    for idx, part in zip(sectors, plus):
        a, i = divmod(idx, len(eo))
        gap = (hv[a[:, None], a] * (i[:, None] == i)
               - ho[i[:, None], i] * (a[:, None] == a))
        part += gap
        if do_minus:
            minus.append(gap)
        if metric is not None:
            keep = (po[j] ^ po[k]) == (pv[a[0]] ^ po[i[0]])
            metric.append((j[keep], k[keep], np.zeros((len(idx), np.count_nonzero(keep)))))
    occ, vir = co @ uo, cv @ uv
    _fitted_parity_blocks(fits[0]._ri_pair_factors, fits[1]._ri_pair_factors, occ, vir,
                          po, pv, sectors, plus, minus, hyb, beta, metric=metric, mo_cache=mo_cache)

    def operator(parts, metric=None):
        for part in parts:
            part[:] = .5 * (part + part.T)
        return _OrbitalBlocks(parts, sectors, uo, uv, eo_cross, ev_cross, metric)
    return operator(plus, metric), operator(minus) if do_minus else None


def _orbital_response_pair(mf, co, cv, eo, ev, hyb, kernel, sr, beta, fits, probe):
    if fits is not None:
        blocks = _parity_response(mf, co, cv, eo, ev, hyb, kernel, beta, fits, probe)
        if blocks is not None:
            return blocks
    gap = ev[:, None] - eo
    minus = None
    if probe and sr is not None and sr.factors is not None and gap.size**2 * 8 <= _PROBE_BYTES:
        minus = np.empty((gap.size, gap.size))
    cp = _orbital_response_matrix(mf.mol, co, cv, gap, hyb, mf.grid, kernel,
                                  block_size=512, sr=sr, beta=beta, minus=minus)
    return cp, minus


_PROJECTED_GRID_BYTES = 2560 << 20
_ITERATIVE_MIN_VO = 1200


@dataclass
class _ResponseBlocks:
    """Keep at most two large operators between the LR and derivative calls."""
    key: tuple
    plus: object
    minus: object = None
    guess: np.ndarray | None = None
    factor: tuple | None = None


class _GridResponse:
    """Apply A+B in VO order, sharing Davidson's fitted J/K and gap matrix."""

    def __init__(self, mf, co, cv, kernel, gap, jk, factor=None):
        from .dft.grid import _gaussian_grid
        self.mf, self.f = mf, kernel
        self.co, self.cv = co, cv
        self.gap, self.jk = gap, jk
        self.factor = factor
        self._projection_bytes = 4 * mf.grid.weights.nbytes * len(co)
        self.projections = ((self.cv, {}) if _gaussian_grid is not None and
                            self._projection_bytes <= _PROJECTED_GRID_BYTES else None)

    def _projected_xc(self, vectors, grid, kernel, projections):
        rotations = vectors.T.reshape(-1, *self.gap.shape)
        out = np.zeros_like(rotations, order='C')
        curvature._add_occupied_xc(out, self.mf.mol, self.co, grid, kernel, 512,
                                    rotations, projections=projections)
        return out.reshape(vectors.T.shape).T

    def _xc(self, vectors):
        if self.projections is not None and vectors.size <= 8*self.gap.size:
            return self._projected_xc(vectors, self.mf.grid, self.f, self.projections)
        rotations = vectors.T.reshape(-1, *self.gap.shape)
        changes = self.cv @ rotations
        out = np.zeros_like(changes)
        curvature._add_occupied_xc(out, self.mf.mol, self.co, self.mf.grid,
                                    self.f, 512, changes)
        return (self.cv.T @ out).reshape(vectors.T.shape).T

    def __matmul__(self, vectors):
        return matmul(self.jk, vectors) + self._xc(vectors)

    def casida(self, minus, roots, tolerance, iterations):
        """Hermitian Casida reduction for positive A-B, including fitted exchange.

        With A-B = L L.T diagonalize L.T (A+B) L and recover X and Y.
        The inverse of the corresponding J/K-only product preconditions
        the corrections. The caller checks the full unsquared equations.
        """
        from pyqed.linalg import davidson
        try:
            lower = cholesky(minus, lower=True)
            self.factor = cho_factor(self.jk)
        except np.linalg.LinAlgError:
            return None
        matvecs = 0

        def apply(vectors):
            nonlocal matvecs
            matvecs += vectors.shape[1]
            return lower.T @ (self @ (lower @ vectors))

        def transform(v, transpose=False):
            return solve_triangular(lower, v, trans=int(transpose), lower=True, check_finite=False)

        def precondition(r, *_):
            return transform(cho_solve(self.factor, transform(r, True), check_finite=False))

        gap = self.gap
        diagonal = self.jk.diagonal() * minus.diagonal()
        # Leave room for one low diagonal seed. A full set of exact
        # coordinate eigenvectors could converge before Davidson explores
        # antisymmetric combinations in the rest of the transition space.
        guess = np.random.default_rng(0).standard_normal((gap.size, 2*roots - 1))
        guess[:, 0] = 1.
        guess = transform(guess / gap.reshape(-1, 1))
        # Block inverse iteration biases the broad seeds toward the low
        # spectrum without any extra grid passes or a second eigensolve.
        for _ in range(3):
            guess = np.linalg.qr(precondition(guess))[0]
        w, u, info = davidson(
            lambda v: apply(v[:, None])[:, 0], roots, matmat=apply, dtype=float,
            diag=diagonal, guess=guess, precond=precondition,
            iterations=iterations, space=min(80, gap.size), tolerance=.25*tolerance,
            lindep=min(1.e-12, .01*tolerance), return_partial=True)
        if not info['converged']:
            return None
        if np.any(w <= 0):
            raise ValueError('Nonpositive squared TDDFT frequency: unstable reference.')
        e = np.sqrt(w)
        s, d = lower @ u, transform(u * e, True)
        v = np.vstack([(p.reshape(*gap.shape, roots).swapaxes(0, 1)).reshape(-1, roots)
                       for p in (s+d, s-d)])
        signs = np.sign(v[np.argmax(abs(v), axis=0), np.arange(roots)])
        v *= signs / np.linalg.norm(v, axis=0)
        x, y = np.split(v, 2)
        info.update(matvecs=matvecs, casida=True)
        return e, x, y, info

    def _coarse_xc(self):
        """Small quadrature for the preconditioner only, within the panel budget."""
        from .dft.grid import _gaussian_grid

        mf = self.mf
        if _gaussian_grid is None or getattr(mf.grid, 'kind', None) != 'atom_centered':
            return None
        nr, na = 24, 50
        points = nr * na * mf.mol.natom
        # Reserve both the AO and MO panels, 16 kernel planes, coordinates,
        # weights, owners and local weights. Keep full-grid projection optional.
        full = self._projection_bytes if self.projections is not None else 0
        extra = 8 * points * (8 * len(self.co) + 16 + 6)
        if full + extra > _PROJECTED_GRID_BYTES or len(mf.grid.weights) < 10 * points:
            return None
        grid = AOGrid.atom_centered(mf.mol, n_radial=nr, n_angular=na, with_grad=True)
        z = density_variables(mf.dm, grid.ao, grid.ao_grad)
        kernel = xc_kernel(z[0], z[1:], mf.xc)[2]
        if not np.isfinite(kernel).all():
            return None
        return partial(self._projected_xc, grid=grid, kernel=kernel, projections=(self.cv, {}))

    def solve(self, rhs, initial):
        # Precondition the block solve with the cached gap plus J/K. The
        # final residual is tested with the full AO response in the caller.
        try:
            factor = self.factor if self.factor is not None else cho_factor(self.jk)
        except np.linalg.LinAlgError:
            return curvature._solve_batched_response(
                lambda v: (self @ v.T).T, rhs, self.gap, initial=initial, cycles=2)

        coarse = self._coarse_xc()
        solve_jk = partial(cho_solve, factor, check_finite=False)

        def correct(v):
            # Apply I - T + T^2 to both the operator and RHS, where
            # T = (gap + J/K)^-1 F_coarse. Only the preconditioner uses T.
            if coarse is None:
                return v
            u = v - solve_jk(coarse(v))
            return v - solve_jk(coarse(u))

        def apply(rows):
            return correct(rows.T + solve_jk(self._xc(rows.T))).T

        b = correct(solve_jk(rhs.reshape(len(rhs), -1).T)).T.reshape(rhs.shape)
        return curvature._solve_batched_response(apply, b, np.ones_like(self.gap),
                                                 initial=initial, cycles=2)


class OrbitalTangents:
    def __init__(self, mf, atoms, *, ground=None, with_probe=False, cached=None,
                 iterative=False):
        self.mf, self.atoms = mf, list(dict.fromkeys(atoms))
        mol = mf.mol
        if (
            not mf.converged
            or np.iscomplexobj(mf.mo_coeff)
            or not np.all(np.isin(mf.mo_occ, [0, 2]))
            or np.any(mf.mo_occ[1:] > mf.mo_occ[:-1])
        ):
            raise ValueError("Analytic response requires converged real closed-shell orbitals "
                             "with occupied orbitals first.")
        if any(
            getattr(mf, k, None) is not None
            for k in ("mm_mol", "with_solvent", "_embedding_coords")
        ) or getattr(mf, "x2c", False):
            raise NotImplementedError(
                "Analytic response requires an isolated nonrelativistic molecule."
            )
        if mf.mo_coeff.shape != (mol.nao, mol.nao):
            raise NotImplementedError("Orbital response requires a full-rank AO basis.")
        if getattr(mf, "_pyscf_mf", None) is not None or getattr(mf, "thc", None) is not None:
            raise NotImplementedError(
                "Orbital derivatives require a native exact or CD/RI reference."
            )
        self.factorized = getattr(mol, "eri_factors", None) is not None
        self.coulomb = CoulombIntegrals(mol) if self.factorized else None
        self.packed = None if self.factorized else packed_derivatives(mol, self.atoms)
        self.overlap_bra = None
        self._need_energy = ground is None or ground.cached is None
        if ground is None:
            self.s = one_electron_derivatives(mol, "overlap", backend="native")
            self.h = one_electron_derivatives(mol, "hcore", backend="native")
        else:
            self.overlap_bra = ground.get_ovlp()
            self.h = ground.hcore_derivatives()
        self.sr = None
        self.sr_response = None
        self._occupied_exchange = False
        self._metric_jk = None
        self.hyb = 1.0
        self.rks = hasattr(mf, "xc")
        if self.rks:
            omega, _, self.beta = parameters(mf.xc)
            self.hyb = hybrid_coeff(mf.xc)
            if omega:
                self.sr = short_range_exchange(mol, omega)
                if self.sr.factors is None:
                    self.sr_der = self.sr.derivative_integrals(self.atoms)
                else:
                    self.sr_response = self.sr.response()
            grid = mf.grid
            self._hessians = grid.ao_hess
            self.owners = _ao_atom_indices(mol)
            self.ao_dm = grid.ao @ mf.dm
            self.z = _density_variables(grid.ao, grid.ao_grad, self.ao_dm)
            self.xc = get_restricted_functional(mf.xc).eval_third(self.z[0], self.z[1:])
            _, self.v, self.f = xc_kernel(self.z[0], self.z[1:], mf.xc, derivatives=self.xc)
            self.wv = self.v * grid.weights
            self.wp = self._grid_motion = self._occupied_grid = None
        self.co, self.cv = mf.mo_coeff[:, mf.mo_occ > 0], mf.mo_coeff[:, mf.mo_occ == 0]
        eo, ev = mf.mo_energy[mf.mo_occ > 0], mf.mo_energy[mf.mo_occ == 0]
        gap = ev[:, None] - eo
        self.rhf = None
        self._cpks = None
        self.grid_response = None
        self.cpks_method = 'forward'
        if not self.rks:
            self.rhf = OrbitalResponse.rhf(mf)
            return
        args = mf, self.co, self.cv, eo, ev, self.hyb, self.f, self.sr, self.beta
        self.probe_guess = None
        fits = _parity_fits(mol, self.coulomb, self.sr_response) if len(self.atoms) >= 2 else None
        if (cached is not None and _PROBE_BYTES and self.sr_response is not None
                and cached.key == _response_key(mf, self.sr)):
            minus = cached.minus if with_probe else None
            if isinstance(cached.plus, _OrbitalBlocks):
                # LU factors belong to this derivative call, even on a copied TD object.
                cp = copy(cached.plus)
                if with_probe:
                    self.probe_guess = cached.guess
            elif iterative and np.all(gap > 0):
                cp = self.grid_response = _GridResponse(
                    mf, self.co, self.cv, self.f, gap, cached.plus, cached.factor)
            else:
                cp = _orbital_response_matrix(mol, self.co, self.cv, gap, self.hyb,
                                               mf.grid, self.f, 512, jk=cached.plus)
        else:
            cp, minus = _orbital_response_pair(*args, fits, with_probe)
        if isinstance(cp, _OrbitalBlocks) and not cp.factor():
            del cp, minus
            self.probe_guess = None
            cp, minus = _orbital_response_pair(*args, None, with_probe)
        self.probe_blocks = None if minus is None else (gap, cp, minus)
        self.max_cpks_residual = 0.
        if self.grid_response is None:
            self._factor(cp, minus)

    @cached_property
    def dw(self):
        """Only forward CPKS needs all grid-weight derivatives at once."""
        grid = self.mf.grid
        if grid.moves_with_atoms:
            return becke_weight_response(grid.coords, self.mf.mol.atom_coords(),
                                         grid.owners, grid.local_weights)

    def _factor(self, cp, minus=None):
        # Check the original operator, never its overwritten LU storage.
        parts = cp.parts if isinstance(cp, _OrbitalBlocks) else [cp]
        self._cpks = cp if sum(m.nbytes for m in parts) <= _PROBE_BYTES else None
        if isinstance(cp, _OrbitalBlocks):
            cp = copy(cp)
            cp.parts = None
            self._solve = cp.solve
            if cp.metric is not None:
                self._metric_jk = cp.metric_response
        else:
            _check_orbital_response(cp)
            overwrite = self._cpks is None and minus is None
            self._solve = partial(lu_solve, lu_factor(cp, overwrite_a=overwrite))

    def _dense_response(self):
        """Switch to forward CPKS when the state-pair workspace doesn't fit."""
        self.grid_response.projections = None
        cp = _orbital_response_matrix(self.mf.mol, self.co, self.cv, self.grid_response.gap,
                                      self.hyb, self.mf.grid, self.f, 512,
                                      jk=self.grid_response.jk)
        self.grid_response = None
        self._factor(cp)

    def solve_adjoints(self, rhs, initial):
        """Fall back to a checked factorization if block iteration stalls."""
        try:
            z = self.grid_response.solve(rhs, initial)
        except (curvature._CPKSConvergenceError, np.linalg.LinAlgError):
            self._dense_response()
            self.cpks_method = 'adjoint_lu'
            z = self._solve(rhs.reshape(len(rhs), -1).T).T.reshape(rhs.shape)
            # The independent AO check needs neither the matrix nor its LU.
            self._solve = self._cpks = None
            return z
        self.cpks_method = 'adjoint'
        self.grid_response = None
        return z

    def _prepare_ri_directions(self, active=None, *, defer_planes=False):
        """Allocate the RI planes after the root probe and direction reduction."""
        if self.sr_response is not None:
            density_orbitals = getattr(self.mf, '_density_orbitals', None)
            self.coulomb._prepare_ri_directions(len(self.atoms), self.co, self.mf.dm,
                                                density_orbitals, active=active,
                                                short_range=self.sr_response,
                                                defer_planes=defer_planes)
            self._occupied_exchange = (self.coulomb._ri_occupied is not None
                                       and self.sr_response._ri_occupied is not None)

    def jk(self, dm):
        j, k = factor_jk(self.coulomb, dm) if self.factorized else get_jk(self.mf.mol, dm)
        k = self.hyb * k
        if self.sr is not None:
            k -= self.beta * self.sr.contract(dm)
        return j, k

    def _weighted_ao(self, ao, grad):
        return 0.5 * self.wv[0, :, None] * ao + _weighted_gradient(self.wv[1:], grad)

    def _occupied_jk(self, dm, change=None, *, full=None, short=None, rotation=None):
        j = (self.coulomb if full is None else full).j(dm)
        k = self.hyb * self.coulomb._exchange_response(change, full, rotation=rotation)
        k -= self.beta * self.sr_response._exchange_response(change, short, rotation=rotation)
        return j, k

    def response(self, dm, dz=None, dw=None, *, change=None, rotation=None):
        j, k = (self._occupied_jk(dm, change, rotation=rotation)
                if self._occupied_exchange and change is not None
                else self.jk(dm))
        out = j - 0.5 * k
        if self.rks:
            grid = self.mf.grid
            if dz is None:
                dz = density_variables(dm, grid.ao, grid.ao_grad)
            out += self._xc_response(dz, dw)
        return out

    def _xc_response(self, dz, dw):
        grid = self.mf.grid
        dv = np.einsum("xyg,yg->xg", self.f, dz) * grid.weights
        if dw is not None:
            dv += dw * self.v
        return potential(dv, grid.ao, grid.ao_grad)

    def _grid_hessians(self):
        """Only standalone directional response needs a full Hessian grid."""
        if self._hessians is None:
            g = copy(self.mf.grid)
            g.attach_hessians(self.mf.mol, screen_basis=g.settings.get('screen_basis', True),
                               tol_screen=g.settings.get('tol_screen', 1.e-8))
            self._hessians = g.ao_hess
        return self._hessians

    def _integral_direction(self, atom, axis):
        """One set of differentiated integrals for the SCF and transition densities."""
        mf = self.mf
        if self.factorized:
            direction = np.zeros((mf.mol.natom, 3))
            direction[atom, axis] = 1
            deri = self.coulomb.derivative(direction)
            full_jk = partial(factor_jk, deri)
        else:
            deri = self.packed[3 * self.atoms.index(atom) + axis]
            full_jk = partial(contract_jk_s8, deri, nao=mf.mol.nao)
        short_k = short_derivative = None
        if self.sr is not None:
            if self.sr.factors is None:
                sr = copy(self.sr)
                sr.integrals = self.sr_der[self.atoms.index(atom), axis]
                short_k = sr.contract
            else:
                # One pair of factor derivatives serves the ground density
                # and every nonsymmetric transition density in this direction.
                short_derivative = self.sr_response.derivative(direction)
                short_k = short_derivative.k

        def djk(dm):
            j, k = full_jk(dm)
            return j, self.hyb * k if short_k is None else self.hyb * k - self.beta * short_k(dm)

        j, k = (self._occupied_jk(mf.dm, full=deri, short=short_derivative)
                if self._occupied_exchange else djk(mf.dm))
        jk = j - 0.5 * k
        explicit = self.h[atom, axis] + jk
        ejk = 0.5 * np.sum(mf.dm * jk) if self._need_energy else None
        return explicit, deri, djk, ejk, short_derivative

    def direction(self, atom, axis, *, project=None):
        """Return the MO tangent and either the full or state-projected Fock tangent."""
        mf = self.mf
        co, cv, c, eps = self.co, self.cv, mf.mo_coeff, mf.mo_energy
        no = co.shape[1]
        if self.overlap_bra is None:
            ds = self.s[atom, axis]
        else:
            bra = self.overlap_bra[atom, axis]
            ds = bra + bra.T
        sm = c.T @ ds @ c
        explicit, deri, djk, ejk, short_derivative = self._integral_direction(atom, axis)
        rotation = -.5 * sm[:no, :no]
        metric_change = co @ rotation
        metric = 4 * metric_change @ co.T
        project_metric = project is not None and self._metric_jk is not None
        grid_direction = None
        if self.rks:
            g = mf.grid
            p, ag, w = g.ao, g.ao_grad, g.weights
            dw = self.dw[atom, :, axis] if self.dw is not None else np.zeros_like(w)
            if self._grid_motion is not None:
                geometry, basis = self._grid_motion
                dz = geometry[3*atom + axis].copy()
                cross = basis[atom, axis]
            else:
                if self.wp is None:
                    self.wp = self._weighted_ao(p, ag)
                movement = (g.owners == atom)[:, None] if g.moves_with_atoms else 0.0
                mask = movement - (self.owners == atom)[None, :].astype(float)
                dp, dg = mask * ag[axis], mask * self._grid_hessians()[:, axis]
                dz = _density_variables(dp, dg, self.ao_dm)
                dz[0] *= 2
                dz[1:] += 2 * np.einsum("kgi,gi->kg", ag, matmul(dp, mf.dm))
                cross = matmul(dp.T, self.wp) + matmul(p.T, self._weighted_ao(dp, dg))
            # Include the occupied metric response in the same grid pass
            # as center motion. Only the VO rotation remains after CPKS.
            if (self._grid_motion is not None and 2*no < co.shape[0]
                    and 4*len(p)*no*8 <= 32 << 20):
                # D_metric = 4 O U O.T. Project the grid once and apply
                # each overlap rotation in the smaller occupied space.
                if self._occupied_grid is None:
                    grad = matmul(ag.reshape(-1, co.shape[0]), co).reshape(3, len(p), no)
                    self._occupied_grid = matmul(p, co), grad
                dz += 4 * density_variables(rotation, *self._occupied_grid)
            else:
                dz += density_variables(metric, p, ag)
            if project_metric:
                explicit += self._xc_response(dz, dw)
            else:
                explicit += self.response(metric, dz, dw, change=metric_change, rotation=rotation)
            explicit += cross + cross.T
        rhs_matrix = explicit if self.rks else explicit + self.response(metric)
        rhs = eps[:no] * sm[no:, :no] - cv.T @ rhs_matrix @ co
        if project_metric:
            rhs -= self._metric_jk(rotation)
        u = -0.5 * sm
        if self.rks:
            u[no:, :no] = self._solve(rhs.ravel()).reshape(cv.shape[1], no)
        else:
            # The RHF Hessian driver uses occupied-minus-virtual gaps.
            u[no:, :no] = self.rhf.solve(-rhs, transpose=False)
        u[:no, no:] = -sm[:no, no:] - u[no:, :no].T
        dco = cv @ u[no:, :no] if self.rks else c @ u[:, :no]
        ddm = 2 * (dco @ co.T + co @ dco.T)
        induced = None
        if self.rks:
            induced = density_variables(ddm, p, ag)
            grid_direction = (dw, dz + induced)
        if project is None or self._cpks is None:
            field = self.response(ddm, induced, change=dco)
            if project is None:
                explicit += field
        if self.rks:
            vo = u[no:, :no]
            if project is None or self._cpks is None:
                applied = (eps[no:, None] - eps[:no]) * vo + cv.T @ field @ co
            else:
                applied = (self._cpks @ vo.ravel()).reshape(rhs.shape)
            residual = curvature._check_cpks_residuals(applied[None], rhs[None])[0]
            self.max_cpks_residual = max(self.max_cpks_residual, float(residual))
        f1 = c.T @ explicit @ c + u.T * eps + eps[:, None] * u
        if project is not None:
            # The XC metric response is already in explicit. Include J/K
            # exactly once, through the same adjoint as the VO change.
            f1 = project(f1, ddm + metric if project_metric else ddm, induced)
        if not self.rks:
            for sl in (slice(None, no), slice(no, None)):
                diff = eps[sl][None, :] - eps[sl][:, None]
                mask = abs(diff) > 1e-9
                offdiag = ~mask & ~np.eye(len(diff), dtype=bool)
                if np.any(abs(f1[sl, sl][offdiag]) > 1e-7):
                    raise ValueError("Degenerate canonical orbitals require subspace response.")
                u[sl, sl] += np.divide(f1[sl, sl], diff, out=np.zeros_like(diff), where=mask)
        return c @ u, f1, deri, djk, ejk, grid_direction, short_derivative
