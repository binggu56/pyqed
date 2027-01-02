#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Native RHF analytic Hessian from builtin derivative integrals.
"""

from pyqed.parallel import resolve_workers

import numpy as np
from copy import deepcopy
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, gmres, gcrotmk
from time import perf_counter

from pyqed.qchem.basis_derivatives import (
    compact_eri_veff,
    compact_eri_veff_many,
    eri_derivative_veff_scalar,
    eri_derivatives,
    one_electron_derivatives,
    contracted_one_electron_curvature,
    position_derivatives,
)
from pyqed.units import amu_to_au


def _rhf_gradient(mf):
    """Stationary RHF gradient, retaining the reference ERI representation."""
    from pyqed.qchem.eri_response import CoulombIntegrals
    mol = mf.mol
    dm = mf.make_rdm1()
    weighted = (mf.mo_coeff * (mf.mo_occ * mf.mo_energy)) @ mf.mo_coeff.T
    gradient = np.einsum('axij,ij->ax',
        one_electron_derivatives(mol, 'hcore', order=1), dm)
    gradient -= np.einsum('axij,ij->ax',
        one_electron_derivatives(mol, 'overlap', order=1), weighted)
    gradient += CoulombIntegrals(mol).contract_derivatives(
        [[(0.5, dm, dm)]], exchange_fraction=0.5)[0]
    coords, charges = mol.atom_coords(), mol.atom_charges()
    for a in range(mol.natom):
        for b in range(mol.natom):
            if a != b:
                delta = coords[a] - coords[b]
                gradient[a] -= charges[a]*charges[b]*delta/np.linalg.norm(delta)**3
    return gradient


def _displaced_rhf_gradient(reference, coords):
    # Each displacement starts from the same density; never mutate the caller.
    scanner = deepcopy(reference).as_scanner()
    scanner(coords)
    if not scanner.mf.converged:
        raise RuntimeError('Displaced RHF did not converge; Hessian discarded.')
    original = getattr(reference.mol, 'eri_factors', None)
    displaced = getattr(scanner.mol, 'eri_factors', None)
    if original is not None and (displaced is None or len(original) != len(displaced)):
        raise RuntimeError('RI/CD rank changed across a Hessian displacement.')
    return _rhf_gradient(scanner.mf)


def _nuclear_hessian(mol):
    coords = np.asarray(mol.atom_coords(), dtype=float)
    charges = np.asarray(mol.atom_charges(), dtype=float)
    natm = coords.shape[0]
    hess = np.zeros((natm, 3, natm, 3), dtype=float)
    eye = np.eye(3)

    for ia in range(natm):
        for ja in range(natm):
            if ia == ja:
                continue
            rij = coords[ia] - coords[ja]
            r = np.linalg.norm(rij)
            block = charges[ia] * charges[ja] * (
                eye / r**3 - 3.0 * np.outer(rij, rij) / r**5
            )
            hess[ia, :, ja, :] = block
            hess[ia, :, ia, :] -= block
    return hess


def _jk_from_eri(eri, dm):
    vj = np.einsum("rs,pqrs->pq", dm, eri, optimize=True)
    vk = np.einsum("rs,prqs->pq", dm, eri, optimize=True)
    return vj, vk


def _veff_from_eri(eri, dm):
    vj, vk = _jk_from_eri(eri, dm)
    return vj - 0.5 * vk


def _eri_veff(eri, dm, *index):
    if hasattr(eri, "veff"):
        return compact_eri_veff(eri, dm, *index)
    block = eri if not index else eri[index]
    return _veff_from_eri(block, dm)


_MO_FACTOR_BYTES = 256 << 20
_ORBITAL_TILE_BYTES = 32 << 20


def _fitted_parity_blocks(factors, short, co, cv, po, pv, sectors, plus, minus,
                          hybrid, beta, *, metric=None, mo_cache=None):
    """Accumulate the fitted A±B terms in verified reflection sectors.

    A pair product vanishes unless the two pairs have the same parity.
    Take J from the full fit, then combine the two fitted products before
    gathering exchange. The crossed (aj|bi) can reside in a different
    block from (ai|bj).
    Optional VO/OO products map occupied overlap motion to the CPKS RHS.
    """
    from ..basis import (
        PackedRIFactors, _ao_pair_index_matrix, _ao_pair_indices, _ri_storage, mo_pair_factors,
    )
    from pyqed.linalg import matmul

    no, nv = len(po), len(pv)
    p, q = _ao_pair_indices(no + nv)
    parity = np.r_[po, pv]
    labels = parity[p] ^ parity[q]
    groups = []
    for label in np.unique(labels):
        pairs = np.flatnonzero(labels == label)
        vo = pairs[(p[pairs] >= no) & (q[pairs] < no)]
        vv = pairs[q[pairs] >= no]
        oo = pairs[p[pairs] < no]
        if len(vo):
            # OO starts at the same column in VO/OO and VV/OO.
            groups.append((vo, np.r_[oo, vo] if metric is not None else vo, True))
        if len(vv) and len(oo):
            groups.append((vv, oo, False))

    # Each product has its own width. Index by the packed MO pair on
    # either side to gather direct and permuted entries without padding.
    row = np.empty(len(p), dtype=np.intp)
    col = np.empty_like(row)
    count = sum(len(left)*len(right) for left, right, _ in groups)
    values = _ri_storage((count,)) if 8 * count > _MO_FACTOR_BYTES else np.empty(count)
    coeff = np.column_stack((co, cv))
    ranks = len(factors), len(short)
    workspace = np.empty((max(ranks) if mo_cache is None else sum(ranks), len(p)))
    for source, coulomb in ((factors, True), (short, False)):
        packed = PackedRIFactors(workspace[:len(source)], no+nv)
        mo = mo_pair_factors(source, coeff, packed=True, out=packed).pair_factors
        if mo_cache is not None:
            # Keep every MO pair for the final, unrestricted-sector check.
            mo_cache[coulomb] = mo
            workspace = workspace[len(source):]
        start = sector = 0
        for left, right, shared_vo in groups:
            stop = start + len(left)*len(right)
            block = values[start:stop].reshape(len(left), len(right))
            y = mo[:, right]
            x = y[:, -len(left):] if shared_vo else mo[:, left]
            if coulomb:
                row[left] = start + np.arange(len(left))*len(right)
                col[right] = np.arange(len(right))
                matmul(x.T, y, out=block)
            width = max(1, _ORBITAL_TILE_BYTES // (16 * len(right)))
            for first in range(0, len(left), width):
                sl = slice(first, first+width)
                if not coulomb:
                    block[sl] -= beta * matmul(x[:, sl].T, y)
                elif shared_vo:
                    # Sorted pair labels and lower triangles give the same
                    # VO and OO order as sectors and metric, respectively.
                    plus[sector][sl] += 4 * block[sl, -len(left):]
                    if metric is not None:
                        metric[sector][2][sl] += 4 * block[sl, :-len(left)]
            if coulomb:
                block *= hybrid
            if shared_vo:
                sector += 1
            start = stop
    del workspace, mo, packed, x, y

    pair = _ao_pair_index_matrix(no + nv)
    for k, indices in enumerate(sectors):
        a, i = divmod(indices, no)
        a += no
        longest = len(indices)
        if metric is not None:
            j, l, response = metric[k]
            longest = max(longest, len(j))
        # Bound both the gathers and their integer indices for uneven sectors.
        width = max(1, _ORBITAL_TILE_BYTES // (6 * 8 * longest))
        for start in range(0, len(indices), width):
            tile = slice(start, start + width)
            b, h = a[tile, None], i[tile, None]
            crossed = values[row[pair[b, i]] + col[pair[a, h]]]
            direct = values[row[pair[b, a]] + col[pair[h, i]]]
            plus[k][tile] -= direct + crossed
            if minus is not None:
                minus[k][tile] -= direct - crossed
            if metric is not None:
                for r, s in ((j, l), (l, j)):
                    response[tile] -= values[row[pair[b, r]] + col[pair[h, s]]]


def _fitted_orbital_matrix(factors, co, cv, hybrid, *, mo_factors=None, coulomb=True,
                           minus=None, workers=1):
    """Build the J/K part of A+B, optionally accumulating exchange into A-B."""
    from ..basis import PackedRIFactors, mo_pair_factors
    from pyqed.linalg import matmul

    no, nv = co.shape[1], cv.shape[1]
    size = no * nv

    matrix = np.zeros((size, size))
    blocks = matrix.reshape(nv, no, nv, no)
    difference = None if minus is None else minus.reshape(blocks.shape)

    def accumulate(target, term, start=0, *, subtract=False):
        # Complete the diagonal tile. Only the rectangular part below it
        # also contributes to its transpose, with (a,i) and (b,j) exchanged.
        stop = start + len(term)
        update = np.subtract if subtract else np.add
        lower = target[start:stop, :, :stop]
        update(lower, term, out=lower)
        if start:
            upper = target[:start, :, start:stop]
            update(upper, term[:, :, :start].transpose(2, 3, 0, 1), out=upper)

    def exchange(term, *, crossed=False, start=0):
        accumulate(blocks, term, start, subtract=True)
        if difference is not None:
            accumulate(difference, term, start, subtract=not crossed)

    # Transform once per fit, then tile virtual rows instead of revisiting
    # the entire response matrix for each small batch of auxiliary functions.
    if mo_factors is None and len(factors)*(no+nv)**2*8 <= _MO_FACTOR_BYTES:
        mo_factors = mo_pair_factors(factors, np.column_stack((co, cv)))
    if mo_factors is not None:
        rank = len(mo_factors)
        vo = np.ascontiguousarray(mo_factors[:, no:, :no]).reshape(rank, size)
        oo = np.ascontiguousarray(mo_factors[:, :no, :no]).reshape(rank, no*no)
        capacity = max(1, _ORBITAL_TILE_BYTES // max(1, 8 * (no*size + rank*nv)))
        workers = min(workers, capacity, max(1, nv//4))
        width = max(1, capacity // workers)

        def tile(start):
            stop = min(nv, start + width)
            pairs = matmul(vo[:, start*no:stop*no].T, vo[:, :stop*no])
            pairs = pairs.reshape(stop-start, no, stop, no)
            if coulomb:
                accumulate(blocks, 4. * pairs, start)
            if hybrid:
                pairs *= hybrid
                exchange(pairs.swapaxes(1, 3), crossed=True, start=start)
                del pairs
                vv = np.ascontiguousarray(mo_factors[:, no+start:no+stop, no:no+stop])
                term = matmul(vv.reshape(rank, -1).T, oo)
                term *= hybrid
                exchange(term.reshape(-1, stop, no, no).swapaxes(1, 2), start=start)

        # Each worker owns both halves of disjoint tiles. Start with the
        # largest products and keep the total temporary storage bounded.
        starts = reversed(range(0, nv, width))
        if workers > 1 and width < nv:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(tile, starts))
        else:
            for start in starts:
                tile(start)
        return matrix
    rows = factors.pair_factors if isinstance(factors, PackedRIFactors) else factors
    for start in range(0, len(rows), 32):
        block = rows[start:start + 32]
        vo = mo_pair_factors(block, cv, co)
        if coulomb:
            pairs = vo.reshape(len(block), size)
            matrix += 4 * (pairs.T @ pairs)
        if hybrid:
            vv = mo_pair_factors(block, cv, cv)
            oo = mo_pair_factors(block, co, co)
            exchange(hybrid * np.einsum('Pab,Pij->aibj', vv, oo, optimize=True))
            exchange(hybrid * np.einsum('Paj,Pbi->aibj', vo, vo, optimize=True), crossed=True)
    return matrix


class RHFHessian:
    """
    Cartesian Hessian for native ``pyqed.qchem.hf.RHF``.

    The implementation uses PyQED's builtin derivative integral layer for all
    explicit one- and two-electron nuclear derivatives. First-order CPHF equations are
    solved matrix-free by default; a dense solve is an explicit reference.
    Uses SciPy's gap-preconditioned GCROT(m,k), carrying response vectors and
    their images across RHSs in one call (Hicken and Zingg, SIAM J. Sci.
    Comput. 32, 1672--1694, 2010, doi:10.1137/090754674; Parks et al.,
    SIAM J. Sci. Comput. 28, 1651--1674, 2006, doi:10.1137/040607277).
    This adapts the solver to the existing RHF response operator. No response
    terms are omitted. True residuals are checked; restarts do not guarantee
    convergence and failure raises without a dense fallback.
    Second-order orbital response retains its dense reference solve.
    RI/CD references support analytic fixed-auxiliary curvature; see
    :mod:`.factor_curvature` for references and screening/rank restrictions.
    """

    def __init__(self, mf):
        self.base = mf
        self.mol = mf.mol
        self.coords = np.asarray(self.mol.atom_coords(), dtype=float)
        self.hess = None
        self.hess4 = None
        self.cphf_amplitudes = None
        self.first_order_density = None
        self.first_order_energy_weighted_density = None
        self.first_order_orbital_energy = None
        self.dipole_derivative = None

    def _require_scf(self):
        if self.base.mo_coeff is None or self.base.mo_occ is None or self.base.mo_energy is None:
            raise ValueError("Run RHF before requesting its analytic Hessian.")
        if getattr(self.base, "_pyscf_mf", None) is not None or getattr(self.base, "density_fit", False):
            raise NotImplementedError(
                "Native RHF Hessian requires a builtin RHF reference, not density_fit=True."
            )
        factor_jk = (getattr(self.base, 'low_rank_jk', False)
                     or getattr(self.base, 'cholesky_jk', False))
        if factor_jk and getattr(self.mol, 'eri_factors', None) is None:
            raise NotImplementedError(
                'Factorized RHF Hessians require molecule RI/CD factor provenance.'
            )

    @property
    def _npert(self):
        return self.mol.natom * 3

    def _pack_pert(self, arr):
        return np.asarray(arr, dtype=float).reshape(self._npert, *arr.shape[2:])

    def _estimate_compact_eri2_bytes(self):
        basis = getattr(self.mol, "_bas_cart", None)
        if basis is None:
            basis = getattr(self.mol, "_bas", None)
        if basis is None:
            return np.inf
        nao_cart = len(basis)
        npair = nao_cart * (nao_cart + 1) // 2
        npert = self._npert
        return int(npert * npert * npair * npair * np.dtype(float).itemsize)

    def _second_derivative_veff_scalar(
        self,
        dm0,
        max_compact_bytes,
        workers=None,
    ):
        estimated_bytes = self._estimate_compact_eri2_bytes()
        if estimated_bytes <= int(max_compact_bytes):
            g2 = eri_derivatives(self.mol, order=2, compact=True)
            g2_veff = compact_eri_veff_many(g2, dm0)
            return np.einsum("pq,xypq->xy", dm0, g2_veff, optimize=True)
        return eri_derivative_veff_scalar(
            self.mol,
            dm0,
            dm0,
            order=2,
            workers=workers,
        )

    def _explicit_fock_derivatives(self, h1, eri1, dm0):
        npert = self._npert
        h1f = h1.reshape(npert, *h1.shape[2:])
        if hasattr(eri1, "data"):
            f1 = h1f + compact_eri_veff_many(eri1, dm0).reshape(h1f.shape)
            return f1.reshape(h1.shape)

        f1 = np.empty_like(h1f)
        for x in range(npert):
            f1[x] = h1f[x] + _eri_veff(eri1, dm0, x)
        return f1.reshape(h1.shape)

    def _response_veff_mo(self, u_mo, mo_coeff, cocc):
        c1 = mo_coeff @ u_mo
        dm1 = 2.0 * (c1 @ cocc.T + cocc @ c1.T)
        v1 = self.base.get_veff(dm1)
        return mo_coeff.T @ v1 @ cocc, dm1, v1

    def _occupied_response(self, u, mo_coeff, cocc, factors, occidx):
        """Apply RHF response in MO space using reusable three-index factors."""
        if factors is None:
            v, dm, _ = self._response_veff_mo(u,mo_coeff,cocc)
            return v,dm
        v = np.zeros_like(u)
        for start in range(0,len(factors),32):
            b = factors[start:start+32]
            bo = b[:,:,occidx]
            bu = b@u
            rho = 4*np.einsum('Ppi,pi->P',bo,u)
            v += np.einsum('P,Ppi->pi',rho,bo)
            v -= np.einsum('Ppi,Pij->pj',bu,b[:,occidx][:,:,occidx],optimize=True)
            v -= np.einsum('Ppi,Pji->pj',bo,bu[:,occidx],optimize=True)
        c1 = mo_coeff@u
        return v,2*(c1@cocc.T+cocc@c1.T)

    def _occupied_responses(self, amplitudes, mo_coeff, cocc, factors, occidx):
        """Batch perturbations with a bounded 32 MiB contraction workspace."""
        if factors is None:
            pairs = [self._occupied_response(u,mo_coeff,cocc,factors,occidx)
                     for u in amplitudes]
            return tuple(np.asarray(a) for a in zip(*pairs))
        result = np.zeros_like(amplitudes)
        nmo,nocc = amplitudes.shape[1:]
        batch = max(1,min(8,32*1024**2//max(1,3*32*nmo*nocc*8)))
        for start in range(0,len(factors),32):
            b = factors[start:start+32]
            bo = b[:,:,occidx]
            boo = bo[:,occidx]
            for x in range(0,len(amplitudes),batch):
                u = amplitudes[x:x+batch]
                bu = b[None]@u[:,None]
                rho = 4*np.einsum('Ppi,xpi->xP',bo,u,optimize=True)
                v = np.einsum('xP,Ppi->xpi',rho,bo,optimize=True)
                v -= np.einsum('xPpi,Pij->xpj',bu,boo,optimize=True)
                v -= np.einsum('Ppi,xPji->xpj',bo,bu[:,:,occidx],optimize=True)
                result[x:x+batch] += v
        c1 = mo_coeff@amplitudes
        dm = 2*(c1@cocc.T+cocc@c1.transpose(0,2,1))
        return result,dm

    def _build_cphf_matrix(self, mo_coeff, cocc, occidx, viridx, e_occ, e_vir, *, mo_factors=None):
        nocc = occidx.size
        nvir = viridx.size
        nvar = nvir * nocc
        factors = getattr(self.base, 'eri_factors', None)
        if factors is None:
            factors = getattr(self.mol, 'eri_factors', None)
        if factors is not None:
            amat = -_fitted_orbital_matrix(factors, cocc, mo_coeff[:, viridx], 1.0,
                                           mo_factors=mo_factors)
            amat.flat[::nvar+1] += (e_occ[None,:]-e_vir[:,None]).ravel()
            return amat
        amat = np.zeros((nvar, nvar), dtype=float)
        for col, (bpos, j) in enumerate(np.ndindex(nvir, nocc)):
            trial = np.zeros((mo_coeff.shape[1], nocc), dtype=float)
            trial[viridx[bpos], j] = 1.0
            v_trial, _dm_trial, _ = self._response_veff_mo(trial, mo_coeff, cocc)
            amat[:, col] = -v_trial[viridx].reshape(-1)
            row = bpos * nocc + j
            amat[row, col] += e_occ[j] - e_vir[bpos]
        return amat

    def _solve_orbital_system(
        self,
        rhs,
        mo_coeff,
        cocc,
        occidx,
        viridx,
        e_occ,
        e_vir,
        factors,
        *,
        solver="matrix_free",
        tolerance=1e-11,
        maxiter=100,
        restart=40,
        recycle=20,
        orbital_solver=None,
    ):
        """Bounded recycled Krylov solve for the unchanged RHF equations.

        See class references for SciPy's flexible GCROT(m,k) adaptation.
        Retains at most ``recycle`` pairs plus the latest solution; oldest
        vectors are evicted. A*x from the true-residual check is reused.
        The cache lives only for this RHS batch: never across geometries or
        response operators. ``recycle=0`` uses independent SciPy GMRES
        (Saad and Schultz, SIAM J. Sci. Stat. Comput. 7, 856--869, 1986,
        doi:10.1137/0907058), as in molecular LDA/periodic response.
        This adapts the linear solver, not the
        response model: overlap driving and all RHF Coulomb/exchange terms are
        retained. Restarts have no general convergence guarantee; failure or
        a failed unpreconditioned residual check raises, without dense fallback.
        RHSs are serial; integral actions use the molecule's worker budget.
        """
        if orbital_solver is not None:
            # The caller fingerprints the reference before supplying this
            # shared factorization. Its solve checks the physical residual.
            value = orbital_solver.solve(rhs, transpose=False)
            self.cphf_info = dict(converged=True, algorithm='shared orbital factorization',
                                 max_residual=float(np.max(orbital_solver.residuals, initial=0.)))
            return value
        if solver not in ("matrix_free", "dense"):
            raise ValueError("CPHF solver must be matrix_free or dense.")
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("CPHF tolerance must be finite and positive.")
        if any(
            isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1
            for v in (maxiter, restart)
        ):
            raise ValueError("CPHF maxiter and restart must be positive integers.")
        if (
            isinstance(recycle, bool)
            or not isinstance(recycle, (int, np.integer))
            or recycle < 0
        ):
            raise ValueError("CPHF recycle must be a nonnegative integer.")
        started = perf_counter()
        gap = (e_occ[None, :] - e_vir[:, None]).ravel()
        size = gap.size
        flat = rhs.reshape(len(rhs), size)
        if not np.all(np.isfinite(flat)) or not np.all(np.isfinite(gap)):
            raise ValueError("CPHF driving terms and orbital gaps must be finite.")
        restart = min(restart, size)
        recycle = min(recycle, size)
        counts, residuals, actions_per_rhs = [], [], []
        recycled = []
        max_recycled = 0
        calls = 0

        def action(vector):
            nonlocal calls
            calls += 1
            trial = np.zeros((mo_coeff.shape[1], len(occidx)))
            trial[viridx] = vector.reshape(len(viridx), len(occidx))
            response, _ = self._occupied_response(
                trial, mo_coeff, cocc, factors, occidx
            )
            return gap * vector - response[viridx].ravel()

        self.cphf_info = dict(
            solver=solver,
            converged=False,
            dimension=size,
            nrhs=len(rhs),
            iterations=counts,
            residual_norms=residuals,
        )
        if size == 0:
            solution = np.zeros_like(flat)
            counts.extend([0] * len(rhs))
            residuals.extend([0.0] * len(rhs))
        elif solver == "dense":
            matrix = self._build_cphf_matrix(
                mo_coeff, cocc, occidx, viridx, e_occ, e_vir
            )
            solution = np.linalg.solve(matrix, flat.T).T
            counts.extend([0] * len(rhs))
        else:
            if np.min(abs(gap)) < 1e-12:
                raise ValueError("Singular CPHF orbital-gap preconditioner.")
            operator = LinearOperator((size, size), matvec=action, dtype=float)
            preconditioner = LinearOperator(
                (size, size), matvec=lambda v: v / gap, dtype=float
            )
            solution = np.empty_like(flat)
            for index, b in enumerate(flat):
                history = []
                before = calls
                if np.linalg.norm(b) <= 1e-13:
                    value, status = np.zeros_like(b), 0
                elif recycle:
                    value, status = gcrotmk(
                        operator,
                        b,
                        M=preconditioner,
                        rtol=tolerance,
                        atol=1e-13,
                        m=restart,
                        k=recycle,
                        maxiter=maxiter,
                        CU=recycled,
                        callback=lambda _: history.append(None),
                    )
                    max_recycled = max(max_recycled, len(recycled))
                else:
                    value, status = gmres(
                        operator,
                        b,
                        M=preconditioner,
                        rtol=tolerance,
                        atol=1e-13,
                        restart=restart,
                        maxiter=maxiter,
                        callback=history.append,
                        callback_type="pr_norm",
                    )
                counts.append(len(history))
                image = action(value)
                residual = float(np.linalg.norm(image - b))
                # The true-residual check already supplies A*x for the saved solution.
                for j, (cached_image, saved) in enumerate(recycled):
                    if cached_image is None and np.array_equal(saved, value):
                        recycled[j] = (image, saved)
                # Zero cached columns make QR rank detection ill-defined (0/0).
                recycled[:] = [
                    (c, u)
                    for c, u in recycled
                    if np.linalg.norm(u) > 0 and (c is None or np.linalg.norm(c) > 0)
                ]
                residuals.append(residual)
                actions_per_rhs.append(calls - before)
                if (
                    status
                    or not np.all(np.isfinite(value))
                    or not np.isfinite(residual)
                    or residual > max(1e-13, tolerance * np.linalg.norm(b)) * 2
                ):
                    raise RuntimeError(
                        f"CPHF iterative solve failed for RHS {index}: status={status}, residual={residual:g}."
                    )
                solution[index] = value
        if solver == "dense" and size:
            for value, b in zip(solution, flat):
                residual = float(np.linalg.norm(action(value) - b))
                residuals.append(residual)
                if (
                    not np.all(np.isfinite(value))
                    or not np.isfinite(residual)
                    or residual > max(1e-13, tolerance * np.linalg.norm(b)) * 2
                ):
                    raise RuntimeError(
                        "Dense CPHF reference failed its residual check."
                    )
        self.cphf_info.update(
            converged=True,
            algorithm=(
                "GCROT(m,k)"
                if solver == "matrix_free" and recycle
                else "GMRES" if solver == "matrix_free" else "dense"
            ),
            recycle=recycle if solver == "matrix_free" else 0,
            recycled_vectors=max_recycled,
            recycled_pair_bytes=2 * max_recycled * size * 8,
            actions_per_rhs=actions_per_rhs,
            iteration_kind=(
                "direct"
                if solver == "dense"
                else "outer callbacks" if recycle else "inner iterations"
            ),
            operator_calls=calls,
            seconds=perf_counter() - started,
            restart=restart,
            dense_matrix_bytes=size * size * 8,
            krylov_basis_bytes=(
                ((2 * (restart + recycle) + 1) if recycle else (restart + 1)) * size * 8
                if solver == "matrix_free"
                else 0
            ),
            max_residual=max(residuals, default=0.0),
        )
        return solution.reshape(rhs.shape)

    def _cphf_orbital_columns(self, f1, s1, **solver_options):
        """Solve occupied MO response columns for arbitrary perturbations."""
        mo_coeff = np.asarray(self.base.mo_coeff, dtype=float)
        mo_energy = np.asarray(self.base.mo_energy, dtype=float)
        mo_occ = np.asarray(self.base.mo_occ)
        occidx = np.flatnonzero(mo_occ > 0)
        viridx = np.flatnonzero(mo_occ == 0)
        cocc = mo_coeff[:, occidx]
        nmo = mo_coeff.shape[1]
        nocc = occidx.size
        nvir = viridx.size
        e_occ = mo_energy[occidx]
        e_vir = mo_energy[viridx]

        f1 = np.asarray(f1, dtype=float)
        s1 = np.asarray(s1, dtype=float)
        if f1.shape != s1.shape or f1.shape[-2:] != (self.mol.nao, self.mol.nao):
            raise ValueError(
                "fock and overlap derivatives must have matching shape "
                "(..., nao, nao)"
            )
        perturbation_shape = f1.shape[:-2]
        npert = int(np.prod(perturbation_shape))
        f1f = f1.reshape(npert, self.mol.nao, self.mol.nao)
        s1f = s1.reshape(npert, self.mol.nao, self.mol.nao)

        u_all = np.zeros((npert, nmo, nocc), dtype=float)
        h_vo_all = np.zeros_like(u_all)
        s1_mo_all = np.empty((npert, nmo, nmo), dtype=float)
        rhs_all = np.zeros((npert, nvir, nocc), dtype=float)
        u_fixed_all = np.zeros_like(u_all)
        from ..basis import mo_pair_factors
        factors = getattr(self.base,'eri_factors',None)
        if factors is None:
            factors = getattr(self.mol,'eri_factors',None)
        response_factors = None if factors is None else mo_pair_factors(factors,mo_coeff)

        for x in range(npert):
            f1_mo = mo_coeff.T @ f1f[x] @ mo_coeff
            s1_mo = mo_coeff.T @ s1f[x] @ mo_coeff
            h_vo = f1_mo[:, occidx] - s1_mo[:, occidx] * e_occ

            u_fixed = np.zeros((nmo, nocc), dtype=float)
            u_fixed[occidx, :] = -0.5 * s1_mo[np.ix_(occidx, occidx)]
            rhs_all[x] = h_vo[viridx]
            u_fixed_all[x] = u_fixed
            h_vo_all[x] = h_vo
            s1_mo_all[x] = s1_mo

        fixed_response, _ = self._occupied_responses(
            u_fixed_all,mo_coeff,cocc,response_factors,occidx)
        rhs_all += fixed_response[:,viridx]
        u_vo_all = self._solve_orbital_system(
            rhs_all, mo_coeff, cocc, occidx, viridx, e_occ, e_vir,
            response_factors, **solver_options)
        u_all[:] = u_fixed_all
        u_all[:, viridx, :] = u_vo_all
        return {
            "amplitudes": u_all,
            "h_vo": h_vo_all,
            "overlap_mo": s1_mo_all,
            "perturbation_shape": perturbation_shape,
            "mo_coeff": mo_coeff,
            "mo_energy": mo_energy,
            "cocc": cocc,
            "occidx": occidx,
            "viridx": viridx,
            "e_occ": e_occ,
            "response_factors": response_factors,
        }

    def solve_mo_response(self, fock_derivatives, overlap_derivatives, **solver_options):
        """Return full RHF MO coefficient derivatives in canonical MO gauge.

        CPHF first determines the occupied response and therefore the relaxed
        first-order Fock matrix. The response of every canonical MO then follows
        from the differentiated generalized Fock eigenproblem. This includes
        occupied-occupied and virtual-virtual rotations needed by truncated
        active spaces. ``solver='matrix_free'`` uses recycled GCROT(m,k);
        ``solver='dense'`` selects the small-system reference. Controls are
        ``tolerance=1e-11``, ``maxiter=100`` outer cycles, ``restart=40``
        inner steps, and ``recycle=20`` retained pairs. Set ``recycle=0``
        for independent GMRES. Reuse is restricted to this call's fixed operator.
        See :meth:`_solve_orbital_system` for reference and restrictions.
        ``cphf_info`` records iterations and true residuals.
        """
        response = self._first_order_mo_response_data(
            fock_derivatives,
            overlap_derivatives,
            **solver_options,
        )
        full = response["full_response"]
        return full.reshape(
            *response["perturbation_shape"],
            full.shape[-2],
            full.shape[-1],
        )

    def _first_order_mo_response_data(self, fock_derivatives, overlap_derivatives, **solver_options):
        self._require_scf()
        response = self._cphf_orbital_columns(
            fock_derivatives, overlap_derivatives, **solver_options
        )
        amplitudes = response["amplitudes"]
        overlap_mo = response["overlap_mo"]
        mo_coeff = response["mo_coeff"]
        mo_energy = response["mo_energy"]
        cocc = response["cocc"]
        occidx = response["occidx"]
        e_occ = response["e_occ"]
        f1 = np.asarray(fock_derivatives, dtype=float).reshape(
            len(amplitudes), self.mol.nao, self.mol.nao
        )
        full = -0.5 * overlap_mo
        dm1_all = np.empty(
            (len(amplitudes), self.mol.nao, self.mol.nao),
            dtype=float,
        )
        f1_total_ao = np.empty_like(dm1_all)
        f1_total_mo = np.empty_like(full)
        e1_occ = np.empty((len(amplitudes), len(e_occ), len(e_occ)))
        e1 = np.empty((len(amplitudes), len(mo_energy)))
        for perturbation in range(len(full)):
            v_occ, dm1, v1_ao = self._response_veff_mo(
                amplitudes[perturbation], mo_coeff, cocc
            )
            total_ao = f1[perturbation] + v1_ao
            relaxed_fock = mo_coeff.T @ total_ao @ mo_coeff
            h_vo = response["h_vo"][perturbation]
            e1_occ[perturbation] = (
                h_vo[occidx]
                + v_occ[occidx]
                + amplitudes[perturbation, occidx]
                * (e_occ[:, None] - e_occ[None, :])
            )
            e1[perturbation] = (
                np.diag(relaxed_fock)
                - np.diag(overlap_mo[perturbation]) * mo_energy
            )
            dm1_all[perturbation] = dm1
            f1_total_ao[perturbation] = total_ao
            f1_total_mo[perturbation] = relaxed_fock
            for column in range(len(mo_energy)):
                for row in range(len(mo_energy)):
                    if row == column:
                        continue
                    denominator = mo_energy[column] - mo_energy[row]
                    if abs(denominator) < 1.0e-10:
                        continue
                    full[perturbation, row, column] = (
                        relaxed_fock[row, column]
                        - overlap_mo[perturbation, row, column]
                        * mo_energy[column]
                    ) / denominator
        response.update({
            "full_response": full,
            "density_response": dm1_all,
            "fock_total_ao": f1_total_ao,
            "fock_total_mo": f1_total_mo,
            "orbital_energy_response": e1,
            "occupied_energy_response": e1_occ,
        })
        return response

    @staticmethod
    def _second_normalization(ux, uy, sx, sy, sxy, columns=None):
        if columns is None:
            left_x = ux.T
            left_y = uy.T
            sx_right = sx
            sy_right = sy
            sxy_block = sxy
        else:
            columns = np.asarray(columns, dtype=int)
            left_x = ux.T
            left_y = uy.T
            sx_right = sx[:, columns]
            sy_right = sy[:, columns]
            sxy_block = sxy[np.ix_(columns, columns)]
        return (
            sxy_block
            + left_x @ sy_right
            + left_x @ uy
            + left_y @ sx_right
            + left_y @ ux
            + sx_right.T @ uy
            + sy_right.T @ ux
        )

    def _second_order_mo_response_data(
        self,
        first,
        fock_second_explicit,
        overlap_second,
        pair=None,
        orbital_solver=None,
    ):
        mo_coeff = first["mo_coeff"]
        mo_energy = first["mo_energy"]
        occidx = first["occidx"]
        viridx = first["viridx"]
        cocc = first["cocc"]
        e_occ = first["e_occ"]
        u_occ = first["amplitudes"]
        u_full = first["full_response"]
        s1_mo = first["overlap_mo"]
        f1_mo = first["fock_total_mo"]
        e1_occ = first["occupied_energy_response"]
        e1 = first["orbital_energy_response"]
        ncoord, nmo, nocc = u_occ.shape
        shape = (ncoord,ncoord) if pair is None else (1,1)
        entries = ([(a,b,a,b) for a in range(ncoord) for b in range(ncoord)]
                   if pair is None else [(0,0,*pair)])
        if pair is not None and (len(pair) != 2 or any(x < 0 or x >= ncoord for x in pair)):
            raise ValueError('Second-response pair indices are outside the first-response batch.')
        nvir = len(viridx)
        f2_explicit = np.asarray(fock_second_explicit, dtype=float).reshape(
            *shape, self.mol.nao, self.mol.nao
        )
        s2 = np.asarray(overlap_second, dtype=float).reshape(
            *shape, self.mol.nao, self.mol.nao
        )
        s2_mo = np.einsum(
            "pi,xypq,qj->xyij",
            mo_coeff,
            s2,
            mo_coeff,
            optimize=True,
        )
        e0_occ = np.diag(e_occ)
        fixed = np.zeros((*shape, nmo, nocc), dtype=float)
        rhs = np.zeros((*shape, nvir, nocc), dtype=float)

        for a,b,x,y in entries:
            normalization = self._second_normalization(
                u_occ[x],
                u_occ[y],
                s1_mo[x],
                s1_mo[y],
                s2_mo[a, b],
                columns=occidx,
            )
            fixed[a, b, occidx] = -0.5 * normalization
            c1x = mo_coeff @ u_occ[x]
            c1y = mo_coeff @ u_occ[y]
            c2_fixed = mo_coeff @ fixed[a, b]
            dm2_fixed = 2.0 * (
                c2_fixed @ cocc.T
                + cocc @ c2_fixed.T
                + c1x @ c1y.T
                + c1y @ c1x.T
            )
            f2_known = f2_explicit[a, b] + self.base.get_veff(dm2_fixed)
            f2_known_mo = mo_coeff.T @ f2_known @ mo_coeff
            known = (
                f2_known_mo[:, occidx]
                + f1_mo[x] @ u_occ[y]
                + f1_mo[y] @ u_occ[x]
                - s2_mo[a, b][:, occidx] @ e0_occ
                - s1_mo[x] @ u_occ[y] @ e0_occ
                - s1_mo[x][:, occidx] @ e1_occ[y]
                - s1_mo[y] @ u_occ[x] @ e0_occ
                - u_occ[x] @ e1_occ[y]
                - s1_mo[y][:, occidx] @ e1_occ[x]
                - u_occ[y] @ e1_occ[x]
            )
            rhs[a, b] = known[viridx]

        if nvir:
            if orbital_solver is None:
                amat = self._build_cphf_matrix(mo_coeff,cocc,occidx,viridx,e_occ,mo_energy[viridx])
                orbital_solver = lambda rhs: np.linalg.solve(amat,rhs)
            solved = orbital_solver(rhs.reshape(int(np.prod(shape)),-1).T).T.reshape(*shape,nvir,nocc)
        else:
            solved = np.empty((*shape, 0, nocc), dtype=float)

        u2_occ = fixed
        u2_occ[:, :, viridx] = solved
        dm2 = np.empty(
            (*shape, self.mol.nao, self.mol.nao),
            dtype=float,
        )
        f2_total_mo = np.empty((*shape, nmo, nmo), dtype=float)
        for a,b,x,y in entries:
            c1x = mo_coeff @ u_occ[x]
            c1y = mo_coeff @ u_occ[y]
            c2 = mo_coeff @ u2_occ[a, b]
            dm2[a, b] = 2.0 * (
                c2 @ cocc.T
                + cocc @ c2.T
                + c1x @ c1y.T
                + c1y @ c1x.T
            )
            f2_total = f2_explicit[a, b] + self.base.get_veff(dm2[a, b])
            f2_total_mo[a, b] = mo_coeff.T @ f2_total @ mo_coeff

        e0 = np.diag(mo_energy)
        u2_full = np.empty((*shape, nmo, nmo), dtype=float)
        for a,b,x,y in entries:
            normalization = self._second_normalization(
                u_full[x],
                u_full[y],
                s1_mo[x],
                s1_mo[y],
                s2_mo[a, b],
            )
            response = -0.5 * normalization
            known = (
                f2_total_mo[a, b]
                + f1_mo[x] @ u_full[y]
                + f1_mo[y] @ u_full[x]
                - s2_mo[a, b] @ e0
                - s1_mo[x] @ u_full[y] @ e0
                - s1_mo[x] @ np.diag(e1[y])
                - s1_mo[y] @ u_full[x] @ e0
                - u_full[x] @ np.diag(e1[y])
                - s1_mo[y] @ np.diag(e1[x])
                - u_full[y] @ np.diag(e1[x])
            )
            for column in range(nmo):
                for row in range(nmo):
                    if row == column:
                        continue
                    denominator = mo_energy[column] - mo_energy[row]
                    if abs(denominator) < 1.0e-10:
                        continue
                    response[row, column] = known[row, column] / denominator
            u2_full[a, b] = response

        u2_full = 0.5 * (u2_full + u2_full.swapaxes(0, 1))
        return {
            "full_response": u2_full,
            "occupied_response": u2_occ,
            "density_response": dm2,
            "fock_total_mo": f2_total_mo,
            "overlap_mo": s2_mo,
        }

    def orbital_second_response(
        self,
        hcore_first,
        eri_first,
        overlap_first,
        hcore_second,
        eri_second,
        overlap_second,
    ):
        """Return first and second canonical RHF MO coefficient responses."""
        self._require_scf()
        h1 = np.asarray(hcore_first, dtype=float)
        eri1 = np.asarray(eri_first, dtype=float)
        s1 = np.asarray(overlap_first, dtype=float)
        h2 = np.asarray(hcore_second, dtype=float)
        eri2 = np.asarray(eri_second, dtype=float)
        s2 = np.asarray(overlap_second, dtype=float)
        ncoord = h1.shape[0]
        one_shape = (ncoord, self.mol.nao, self.mol.nao)
        two_shape = (ncoord, ncoord, self.mol.nao, self.mol.nao)
        if h1.shape != one_shape or s1.shape != one_shape:
            raise ValueError(f"first one-electron derivatives must have shape {one_shape}")
        if h2.shape != two_shape or s2.shape != two_shape:
            raise ValueError(f"second one-electron derivatives must have shape {two_shape}")
        if eri1.shape != (ncoord,) + (self.mol.nao,) * 4:
            raise ValueError("first ERI derivative shape is inconsistent")
        if eri2.shape != (ncoord, ncoord) + (self.mol.nao,) * 4:
            raise ValueError("second ERI derivative shape is inconsistent")

        dm0 = np.asarray(self.base.make_rdm1(), dtype=float)
        f1 = np.empty_like(h1)
        for x in range(ncoord):
            f1[x] = h1[x] + _veff_from_eri(eri1[x], dm0)
        first = self._first_order_mo_response_data(f1, s1)
        dm1 = first["density_response"]
        f2_explicit = np.empty_like(h2)
        for x in range(ncoord):
            for y in range(ncoord):
                f2_explicit[x, y] = (
                    h2[x, y]
                    + _veff_from_eri(eri2[x, y], dm0)
                    + _veff_from_eri(eri1[x], dm1[y])
                    + _veff_from_eri(eri1[y], dm1[x])
                )
        second = self._second_order_mo_response_data(first, f2_explicit, s2)
        return first["full_response"], second["full_response"]

    def orbital_response(self, hcore_derivatives, eri_derivatives, overlap_derivatives):
        """Solve RHF MO response from explicit AO integral derivatives."""
        self._require_scf()
        h1 = np.asarray(hcore_derivatives, dtype=float)
        eri1 = np.asarray(eri_derivatives, dtype=float)
        s1 = np.asarray(overlap_derivatives, dtype=float)
        if h1.shape != s1.shape or h1.shape[-2:] != (self.mol.nao, self.mol.nao):
            raise ValueError(
                "hcore and overlap derivatives must have matching shape "
                "(..., nao, nao)"
            )
        expected_eri = (*h1.shape[:-2],) + (self.mol.nao,) * 4
        if eri1.shape != expected_eri:
            raise ValueError(
                f"eri_derivatives shape {eri1.shape} != {expected_eri}"
            )
        dm0 = np.asarray(self.base.make_rdm1(), dtype=float)
        f1 = np.empty_like(h1)
        for index in np.ndindex(h1.shape[:-2]):
            f1[index] = h1[index] + _veff_from_eri(eri1[index], dm0)
        return self.solve_mo_response(f1, s1)

    def _solve_cphf(self, f1, s1):
        response = self._cphf_orbital_columns(f1, s1)
        mo_coeff = response["mo_coeff"]
        cocc = response["cocc"]
        occidx = response["occidx"]
        e_occ = response["e_occ"]
        u_all = response["amplitudes"]
        h_vo_all = response["h_vo"]
        npert, nmo, nocc = u_all.shape
        e1_all = np.zeros((npert, nocc, nocc), dtype=float)
        dm1_all = np.zeros((npert, self.mol.nao, self.mol.nao), dtype=float)
        w1_all = np.zeros_like(dm1_all)
        total_response,total_density = self._occupied_responses(
            u_all,mo_coeff,cocc,response['response_factors'],occidx)

        for x in range(npert):
            h_vo = h_vo_all[x]
            u = u_all[x]

            v_total, dm1 = total_response[x],total_density[x]
            hs = h_vo + v_total
            e1 = hs[occidx] + u[occidx] * (e_occ[:, None] - e_occ[None, :])

            c1 = mo_coeff @ u
            w1 = 2.0 * (
                c1 @ np.diag(e_occ) @ cocc.T
                + cocc @ np.diag(e_occ) @ c1.T
                + cocc @ e1 @ cocc.T
            )

            u_all[x] = u
            e1_all[x] = e1
            dm1_all[x] = dm1
            w1_all[x] = w1

        self.cphf_amplitudes = u_all.reshape(self.mol.natom, 3, nmo, nocc)
        self.first_order_density = dm1_all.reshape(self.mol.natom, 3, self.mol.nao, self.mol.nao)
        self.first_order_energy_weighted_density = w1_all.reshape(
            self.mol.natom, 3, self.mol.nao, self.mol.nao
        )
        self.first_order_orbital_energy = e1_all.reshape(self.mol.natom, 3, nocc, nocc)
        return dm1_all, w1_all

    def run(
        self,
        symmetrize=True,
        max_compact_eri2_bytes=512 * 1024**2,
        workers=None,
        *,
        method='analytic',
        step=1e-3,
    ):
        """Compute analytic curvature or explicit ``finite_difference``.

        Analytic RI/CD differentiates auxiliary metrics and integral columns
        twice, followed by CPHF relaxation. See :mod:`.factor_curvature` for
        fidelity and restrictions. RI uses direct metric response and
        contracted shell curvature;
        CD second integral derivatives still use scalar evaluation.

        The numerical route differences analytic stationary RHF gradients,
        including moving RI auxiliary/metric response and local CD response.
        It adapts the first-derivative formulations of Aquilante et al.,
        JCP 129, 034106 (2008), doi:10.1063/1.2955755, and Dunlap,
        PCCP 2, 2113 (2000), doi:10.1039/B000027M. This is not an analytic
        second derivative: it has O(step**2) error and requires stable
        CD pivot/rank and RI metric-rank choices across displacements.
        ``workers`` parallelizes displacements on this route.
        """
        if method not in ('analytic', 'finite_difference'):
            raise ValueError('Unknown Hessian method.')
        if method == 'finite_difference':
            self.hess = self.hess4 = None
            self.cphf_amplitudes = self.first_order_density = None
            self.first_order_energy_weighted_density = None
            self.first_order_orbital_energy = self.dipole_derivative = None
            if not getattr(self.base, 'converged', False):
                raise ValueError('A converged RHF reference is required.')
            if getattr(self.base, '_pyscf_mf', None) is not None or self.base.density_fit:
                raise NotImplementedError('Use native molecule RI/CD factors, not external density fitting.')
            if self.base.cholesky_jk and getattr(self.mol, 'eri_factors', None) is None:
                raise NotImplementedError('Build the molecule with eri="cd" for factor-consistent response.')
            count = resolve_workers(workers)
            if not np.isfinite(step) or step <= 0 or int(count) != count or count < 1:
                raise ValueError('step must be positive and workers a positive integer.')
            self.coords = np.asarray(self.mol.atom_coords(), dtype=float)
            points = []
            for x in range(self._npert):
                delta = np.zeros_like(self.coords)
                delta.flat[x] = step
                points.extend((self.coords + delta, self.coords - delta))
            if count == 1:
                gradients = [_displaced_rhf_gradient(self.base, q) for q in points]
            else:
                from joblib import Parallel, delayed, parallel_config
                with parallel_config(backend='loky', inner_max_num_threads=1):
                    gradients = Parallel(n_jobs=int(count))(
                        delayed(_displaced_rhf_gradient)(self.base, q) for q in points)
            raw = np.column_stack([(gradients[2*x]-gradients[2*x+1]).ravel()/(2*step)
                                   for x in range(self._npert)])
            self.asymmetry = float(np.max(abs(raw-raw.T)))
            self.hess = (raw+raw.T)/2 if symmetrize else raw
            self.hess4 = self.hess.reshape(self.mol.natom, 3, self.mol.natom, 3)
            self.method = method
            return self.hess
        self._require_scf()

        dm0 = np.asarray(self.base.make_rdm1(), dtype=float)
        mo_coeff = np.asarray(self.base.mo_coeff, dtype=float)
        mo_occ = np.asarray(self.base.mo_occ)
        occidx = mo_occ > 0
        cocc = mo_coeff[:, occidx]
        w0 = np.einsum(
            "pi,qi,i->pq",
            cocc,
            cocc,
            np.asarray(self.base.mo_energy)[occidx] * mo_occ[occidx],
            optimize=True,
        )

        s1 = one_electron_derivatives(self.mol, "overlap", order=1)
        h1 = one_electron_derivatives(self.mol, "hcore", order=1)
        factorized = getattr(self.mol, 'eri_factors', None) is not None
        if factorized:
            from .factor_curvature import FactorCurvature, RICurvature
            if self.mol._builtin_build_info.get('ri') is not None:
                g1_dm0,g2_scalar = RICurvature(self.mol).response(cocc*np.sqrt(mo_occ[occidx]))
            else:
                g1_dm0, g2_scalar = FactorCurvature(self.mol).response(dm0)
        else:
            g1 = eri_derivatives(self.mol, order=1, compact=True)
        s2 = contracted_one_electron_curvature(self.mol,w0,"overlap")
        h2 = contracted_one_electron_curvature(self.mol,dm0,"hcore")
        if not factorized:
            g2_scalar = self._second_derivative_veff_scalar(
                dm0, max_compact_eri2_bytes, workers=workers)
            g1_dm0 = compact_eri_veff_many(g1, dm0).reshape(self._npert,self.mol.nao,self.mol.nao)
        f1 = h1 + g1_dm0.reshape(h1.shape)
        dm1, w1 = self._solve_cphf(f1, s1)

        natm = self.mol.natom
        npert = self._npert
        s1f = s1.reshape(npert, self.mol.nao, self.mol.nao)
        h1f = h1.reshape(npert, self.mol.nao, self.mol.nao)
        hnuc = _nuclear_hessian(self.mol).reshape(npert, npert)

        hess = np.zeros((npert, npert), dtype=float)
        for x in range(npert):
            for y in range(npert):
                value = h2[x,y]
                value += np.einsum("pq,pq->", dm1[y], h1f[x], optimize=True)
                value += 0.5 * g2_scalar[x, y]
                value += np.einsum(
                    "pq,pq->", dm1[y], g1_dm0[x], optimize=True
                )
                value -= s2[x,y]
                value -= np.einsum("pq,pq->", w1[y], s1f[x], optimize=True)
                hess[x, y] = value + hnuc[x, y]

        if symmetrize:
            hess = 0.5 * (hess + hess.T)
        self.hess = hess
        self.hess4 = hess.reshape(natm, 3, natm, 3)
        return self.hess

    def kernel(self, **kwargs):
        return self.run(**kwargs)

    def cartesian_dipole_derivatives(self, center=None):
        """
        Analytic Cartesian derivatives of the total RHF dipole moment.

        Returns
        -------
        np.ndarray
            Tensor with shape ``(natm, 3, 3)`` indexed as
            ``(atom, nuclear_axis, dipole_axis)``.
        """
        if self.first_order_density is None:
            self.run()
        if center is None:
            center = np.zeros(3)
        center = np.asarray(center, dtype=float)
        if center.shape != (3,):
            raise ValueError("center must be a length-3 Cartesian vector.")

        dm0 = np.asarray(self.base.make_rdm1(), dtype=float)
        dm1 = np.asarray(self.first_order_density, dtype=float)
        r_ao = np.asarray(self.mol.position_integral(center=center), dtype=float)
        r1_ao = position_derivatives(self.mol, center=center)

        charges = np.asarray(self.mol.atom_charges(), dtype=float)
        coords = np.asarray(self.mol.atom_coords(), dtype=float)
        natm = coords.shape[0]

        deriv = np.zeros((natm, 3, 3), dtype=float)
        for atom in range(natm):
            deriv[atom] += charges[atom] * np.eye(3)
        deriv -= np.einsum("Axtpq,qp->Axt", r1_ao, dm0, optimize=True)
        deriv -= np.einsum("tpq,Axqp->Axt", r_ao, dm1, optimize=True)

        self.dipole_derivative = deriv
        return deriv

    def normal_mode_dipole_derivatives(self, modes, center=None):
        """
        Contract Cartesian dipole derivatives with normal modes.
        """
        modes = np.asarray(modes, dtype=float)
        return np.einsum(
            "kAx,Axt->kt",
            modes,
            self.cartesian_dipole_derivatives(center=center),
            optimize=True,
        )

    def harmonic_analysis(
        self,
        remove_translation_rotation=True,
        negative_imaginary=True,
        zero_tol=1e-7,
        exclude=None,
        verbose=0,
    ):
        """Analyze curvature; ``exclude`` removes mass-weighted reaction tangents.

        See :func:`pyqed.qchem.dft.hessian.analyze_hessian` for
        mode units, the transverse projection reference and its limitations.
        """
        if self.hess is None:
            raise ValueError("Run the Hessian calculation before requesting vibrational analysis.")
        try:
            from pyqed.qchem.dft.hessian import analyze_hessian
        except ModuleNotFoundError as error:
            if error.name != "pyqed.qchem.dft":
                raise
            from pyqed.qchem.DFT.hessian import analyze_hessian

        data = analyze_hessian(
            self.hess,
            self.coords,
            self.mol.atom_mass_list(),
            remove_translation_rotation=remove_translation_rotation,
            negative_imaginary=negative_imaginary,
            zero_tol=zero_tol,
            exclude=exclude,
        )
        if getattr(self.mol, "symmetry_info", None) is not None:
            from pyqed.qchem.symmetry import assign_mode_irreps, print_irrep_table
            if not self.mol.symmetry_info.group.linear:
                labels, weights = assign_mode_irreps(self.mol, data["modes"])
                data["mode_irreps"], data["mode_irrep_weights"] = labels, weights
                if verbose:
                    print_irrep_table("Mode", data["freq_cm1"], labels, unit="cm^-1")
        return data

    def frequencies(self, unit="cm^-1", **kwargs):
        data = self.harmonic_analysis(**kwargs)
        unit = unit.lower()
        if unit in ("cm^-1", "cm-1", "wavenumber", "wavenumbers"):
            return data["freq_cm1"]
        if unit in ("au", "a.u.", "hartree"):
            return data["freq_au"]
        raise ValueError("unit must be 'cm^-1' or 'au'.")

    def normal_modes(
        self,
        targets=None,
        *,
        target_unit="cm^-1",
        dimensionless=False,
        **kwargs,
    ):
        """Return positive-frequency modes, optionally matched to targets.

        Parameters
        ----------
        targets : array_like, optional
            Frequencies used to select distinct nearest modes. By default all
            positive-frequency vibrational modes are returned.
        target_unit : {'cm^-1', 'au'}, optional
            Unit of ``targets``.
        dimensionless : bool, optional
            Scale Cartesian modes for displacements by dimensionless normal
            coordinates.

        Returns
        -------
        omega, modes : ndarray
            Selected frequencies in atomic units and Cartesian mode vectors.
        """

        data = self.harmonic_analysis(**kwargs)
        omega = np.asarray(data["freq_au"], dtype=float)
        modes = np.asarray(data["modes"], dtype=float)
        valid = np.flatnonzero(np.isfinite(omega) & (omega > 0.0))

        if targets is not None:
            targets = np.atleast_1d(np.asarray(targets, dtype=float))
            if targets.ndim != 1 or not np.all(np.isfinite(targets)):
                raise ValueError("targets must be a finite one-dimensional array")
            if targets.size > valid.size:
                raise ValueError("more target frequencies than positive normal modes")
            unit = str(target_unit).lower()
            if unit in ("cm^-1", "cm-1", "wavenumber", "wavenumbers"):
                values = np.asarray(data["freq_cm1"], dtype=float)[valid]
            elif unit in ("au", "a.u.", "hartree"):
                values = omega[valid]
            else:
                raise ValueError("target_unit must be 'cm^-1' or 'au'")
            rows, columns = linear_sum_assignment(
                abs(values[:, None] - targets[None, :])
            )
            selected = np.empty(targets.size, dtype=int)
            selected[columns] = valid[rows]
        else:
            selected = valid

        omega = omega[selected]
        modes = np.array(modes[selected], copy=True)
        if dimensionless:
            modes /= np.sqrt(amu_to_au * omega)[:, None, None]
        return omega, modes
