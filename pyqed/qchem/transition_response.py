"""Singlet response actions in occupied-virtual order."""

from functools import cached_property

import numpy as np
from scipy.linalg import cholesky, eigh, solve_triangular
from pyqed.linalg import matmul

from .basis import (
    PackedRIFactors, _ao_pair_index_matrix, _as_ri_pair_factors, _contract_packed_jk,
    _pair_factors_to_full, mo_pair_factors,
)
from .dft.scf import ensure_grid_for_xc
from .dft.grid import density_variables
from .dft.xc import eval_fxc, xc_type, hybrid_coeff, xc_kernel


def _exchange_action(left, right, trial):
    """Sum left[P] @ trial[k] @ right[P] over P for every trial column."""
    rank, no, inner = left.shape
    nv, width = right.shape[2], trial.shape[2]
    tmp = matmul(left.reshape(-1, inner), trial.reshape(inner, -1))
    tmp = tmp.reshape(rank, no, right.shape[1], width).swapaxes(1, 2)
    out = matmul(right.reshape(-1, nv).T, tmp.reshape(-1, no*width))
    return out.reshape(nv, no, width).swapaxes(0, 1)


def _orbital_block_guess(gap, plus, minus, roots, *, tda):
    """Seed every low sector, even when its orbital gaps are high.

    For A-B = L L.T diagonalize L.T (A+B) L within each sector.
    These are trial vectors only. The global solve restores the small
    inter-sector terms and tests the coupled residuals.
    """
    candidates = []
    for idx, p, m in zip(plus.sectors, plus.parts, minus.parts):
        if tda:
            h = .5 * (p + m)
        else:
            try:
                lower = cholesky(m, lower=True)
            except np.linalg.LinAlgError:
                return None
            h = matmul(lower.T, matmul(p, lower))
        w, u = eigh(h, subset_by_index=(0, min(len(idx), roots)-1), overwrite_a=True)
        if not tda:
            if w[0] <= 0:
                return None
            w = np.sqrt(w)
            s = lower @ u
            d = solve_triangular(lower.T, u*w)
            u = .5 * np.vstack((s+d, s-d))
        candidates.extend((e, idx, col) for e, col in zip(w, u.T))
    candidates.sort(key=lambda item: item[0])
    columns = np.zeros((1 if tda else 2, gap.size, roots))
    for j, (_, idx, col) in enumerate(candidates[:roots]):
        columns[:, idx, j] = col.reshape(len(columns), -1)
    # Rotate VO -> canonical OV, including within degenerate subspaces.
    return np.vstack([plus._rotate(x, back=True).reshape(*gap.shape, roots)
                      .swapaxes(0, 1).reshape(gap.size, roots) for x in columns])


def _orbital_block_action(gap, plus, minus, *, tda, grid=None):
    """Use CPKS A+B and the simultaneous RI A-B contraction in TD order."""
    nv, no = gap.shape

    def apply(matrix, vectors):
        # CPKS flattens (virtual, occupied), Davidson (occupied, virtual).
        width = vectors.shape[1]
        vo = vectors.reshape(no, nv, width).swapaxes(0, 1).reshape(-1, width)
        result = matmul(matrix, vo) if isinstance(matrix, np.ndarray) else matrix @ vo
        return result.reshape(nv, no, width).swapaxes(0, 1).reshape(-1, width)

    def real_action(vectors):
        if tda:
            result = 0.5 * (apply(plus, vectors) + apply(minus, vectors))
            return result if grid is None else result + grid(vectors)
        x, y = np.split(vectors, 2)
        p = apply(plus, x+y)
        if grid is not None:
            p += 2 * grid(x+y)
        m = apply(minus, x-y)
        return 0.5 * np.vstack((p+m, m-p))

    def action(vectors):
        # Keep both matrices real even for complex nonsymmetric trials.
        if not np.iscomplexobj(vectors):
            return real_action(vectors)
        if not np.any(vectors.imag):
            return real_action(np.ascontiguousarray(vectors.real)).astype(complex)
        real, imag = np.hsplit(real_action(np.hstack((vectors.real, vectors.imag))), 2)
        return real + 1j * imag

    return action


class TransitionResponse:
    """Real closed-shell LDA/TDHF response in occupied-virtual order.

    Implements the adiabatic Casida equations (Casida, 1995,
    doi:10.1142/9789812830586_0005), with blocked quadrature and the
    reference's exact or CD/RI integrals. This is an algebraic reorganization,
    not a new XC approximation. LDA/GGA, global hybrids and CAM-B3LYP are supported.
    Pure-LDA A-B is the orbital-gap diagonal; TDHF retains exchange.
    MO pair factors are transformed in auxiliary blocks. For two fits,
    the solver can instead cache the projected J/K operators and apply
    the GGA kernel to trial vectors. This cache is limited to 384 MiB for
    two fitted ranges and 16 MiB otherwise.
    """

    def __init__(self, td, block_size=512):
        from .tddft import _ov_blocks

        mf = td._scf
        if np.iscomplexobj(mf.mo_coeff):
            raise NotImplementedError("Response requires real orbitals.")
        energies, _, occ, vir, self.co, self.cv = _ov_blocks(mf)
        self.gap = (energies[vir] - energies[occ, None]).ravel()
        self.no, self.nv = len(occ), len(vir)
        self.mol, self.solvent = mf.mol, getattr(td, "with_solvent", None)
        self.exchange = 0.0 if hasattr(mf, "xc") else 1.0
        self.block_size = self._grid_block_size = block_size
        self.grid = None
        self.short_range = None
        self.beta = 0.0
        self.xc_hessian = None
        self.gga_blocks = None
        if hasattr(mf, "xc"):
            from .dft.range_separation import parameters, short_range_exchange
            self.exchange = hybrid_coeff(mf.xc)
            omega, alpha, self.beta = parameters(mf.xc)
            if omega:
                self.short_range = short_range_exchange(mf.mol, omega)
            self.grid = ensure_grid_for_xc(mf.mol, mf.grid, mf.xc)
            self.weight = np.empty(len(self.grid.weights))
            gga = xc_type(mf.xc) == 'GGA'
            if gga:
                self.xc_hessian = np.empty((4, 4, len(self.weight)))
                # Two real arrays (pair variables and their weighted XC action).
                # Cap both the reusable cache and the uncached per-block workspace.
                pair_bytes = 2*4*self.gap.size*np.dtype(float).itemsize
                self.block_size = min(block_size, max(1, (16 << 20)//pair_bytes))
                if pair_bytes*len(self.weight) <= 32 << 20:
                    self.gga_blocks = []
            # The density Hessian has only 16 entries per point. The much
            # smaller pair tile is only needed when we actually store pairs.
            step = self.block_size if self.gga_blocks is not None else block_size
            for start in range(0, len(self.weight), step):
                s = slice(start, start + step)
                phi = self.grid.ao[s]
                if gga:
                    variables = density_variables(mf.dm, phi, self.grid.ao_grad[:, s])
                    self.xc_hessian[:, :, s] = xc_kernel(variables[0], variables[1:], mf.xc)[2]
                    if self.gga_blocks is not None:
                        pairs = self._gga_pairs(s)
                        weighted = np.einsum('xyg,ygi->xgi', self.xc_hessian[:, :, s], pairs)
                        weighted *= 2*self.grid.weights[s][None, :, None]
                        self.gga_blocks.append((pairs.reshape(-1, self.gap.size),
                                                weighted.reshape(-1, self.gap.size)))
                else:
                    rho = np.einsum("gp,pq,gq->g", phi, mf.dm, phi, optimize=True)
                    self.weight[s] = 2 * self.grid.weights[s] * eval_fxc(rho, mf.xc)
        self.factors = getattr(mf.mol, "eri_factors", None)
        self._exchange_blocks = {}
        self._validation = None
        two_fits = (self.factors is not None and self.short_range is not None
                    and self.short_range.factors is not None)
        self._exchange_budget = (384 if two_fits else 16) << 20
        if self.factors is None:
            self.pairs = _ao_pair_index_matrix(mf.mol.nao)

    def _davidson_blocks(self, mf, roots):
        """Try a bounded pair of A±B operators for a symmetric double RI fit."""
        sr = self.short_range
        if (self.solvent is not None or sr is None or sr.factors is None
                or self.factors is None or self.xc_hessian is None
                or self.grid is not mf.grid or getattr(self.mol, 'symmetry_info', None) is None
                or getattr(self.grid, 'kind', None) != 'atom_centered'
                or any(getattr(mf, name, None) is not None for name in
                       ('with_solvent', 'mm_mol', '_embedding_coords'))
                or not np.all(np.isin(mf.mo_occ, [0, 2]))):
            return None
        from .eri_response import CoulombIntegrals
        from .excited_orbital_response import _parity_fits, _parity_response
        fits = _parity_fits(self.mol, CoulombIntegrals(self.mol), sr.response())
        if fits is None:
            return None
        eo, ev = mf.mo_energy[mf.mo_occ > 0], mf.mo_energy[mf.mo_occ == 0]
        n = self.no + self.nv
        needed = 8 * (len(self.factors) + len(sr.factors)) * (n*(n+1)//2)
        cache = {} if needed <= self._exchange_budget else None
        blocks = _parity_response(mf, self.co, self.cv, eo, ev, self.exchange, self.xc_hessian,
                                  self.beta, fits, True, initial_roots=roots, mo_cache=cache)
        if cache:
            self._validation = blocks[0].uo, blocks[0].uv, cache
        return blocks

    def _davidson_jk(self, mf):
        """Reuse bounded RI response matrices when no reflection sectors apply."""
        from .dft.curvature import _orbital_jk_matrix
        from .excited_orbital_response import _PROBE_BYTES
        from .hf.hessian import _MO_FACTOR_BYTES
        sr = self.short_range
        size = self.gap.size
        if (sr is None or sr.factors is None or self.factors is None
                or self.solvent is not None or self.xc_hessian is None
                or self.grid is not mf.grid
                or 8 * size**2 > min(_PROBE_BYTES, self._exchange_budget // 2)
                or 8 * max(len(self.factors), len(sr.factors)) * (self.no+self.nv)**2
                    > _MO_FACTOR_BYTES):
            return None
        minus = np.empty((size, size))
        gap = self.gap.reshape(self.no, self.nv).T
        plus = _orbital_jk_matrix(self.mol, self.co, self.cv, gap, self.exchange,
                                  sr, self.beta, minus)
        return plus, minus

    def _check_roots(self, direct, vectors):
        """Stream one unreduced action and release all validation panels."""
        budget, self._exchange_budget = self._exchange_budget, 0
        try:
            return direct(vectors)
        finally:
            self._exchange_budget = budget
            self._validation = None

    def _exact(self, vectors, include_b=True):
        """AO-index blocks also accept nonsymmetric transition densities."""
        n, width = self.mol.nao, vectors.shape[-1]
        dm = self.co @ vectors.transpose(2, 0, 1) @ self.cv.T
        density = np.ascontiguousarray(dm.transpose(1, 2, 0))
        del dm
        dense = getattr(self.mol, 'eri', None)
        s4 = getattr(self.mol, 'eri_s4', None)
        s8 = getattr(self.mol, 'eri_s8', None)
        if dense is None and s4 is None:
            if s8 is None:
                raise NotImplementedError("Response requires stored exact or CD/RI integrals.")
            j, ka = _contract_packed_jk(s8, density, n, exchange=self.exchange)
            # Pair exchange takes K[D] to K[D.T], also for complex vectors.
            kb = ka.swapaxes(0, 1) if include_b else np.zeros_like(ka)
        else:
            j = np.empty_like(density)
            ka = np.zeros_like(density)
            kb = np.zeros_like(ka)
            for p in range(n):
                block = dense[p] if dense is not None else _pair_factors_to_full(s4[self.pairs[p]], n)
                j[p] = block.reshape(n, n*n) @ density.reshape(n*n, width)
                if self.exchange:
                    ka[p] = (block @ density).sum(axis=0)
                    if include_b:
                        kb[p] = (block @ density.swapaxes(0, 1)).sum(axis=0)

        def project(value):
            return (self.co.T @ value.transpose(2, 0, 1) @ self.cv).transpose(1, 2, 0)

        return 2 * project(j), project(ka), project(kb)

    @cached_property
    def go(self):
        return matmul(self.grid.ao, self.co)

    @cached_property
    def gv(self):
        return matmul(self.grid.ao, self.cv)

    def _gga_pairs(self, s):
        go, gv = self.go[s], self.gv[s]
        n = len(go)
        variables = np.empty((4, n, self.no, self.nv))
        variables[0] = go[:, :, None]*gv[:, None, :]
        ag = self.grid.ao_grad[:, s]
        variables[1:] = (ag@self.co)[:, :, :, None]*gv[None, :, None, :]
        variables[1:] += go[None, :, :, None]*(ag@self.cv)[:, :, None, :]
        return variables.reshape(4, n, -1)

    def _grid_action(self, vectors):
        if (self.xc_hessian is not None and self.gga_blocks is None
                and not np.iscomplexobj(vectors) and 0 < vectors.shape[1] < self.nv):
            # Apply the same GGA kernel as CPKS to trial orbital changes.
            # Its closed-shell density varies by 4*phi_i*dphi_i, versus
            # 2*phi_i*dphi_i for one singlet response block.
            from .dft.curvature import _add_occupied_xc
            changes = self.cv @ vectors.T.reshape(-1, self.no, self.nv).swapaxes(1, 2)
            out = np.zeros_like(changes)
            _add_occupied_xc(out, self.mol, self.co, self.grid, self.xc_hessian,
                             self._grid_block_size, changes)
            return 0.5 * (out.swapaxes(1, 2) @ self.cv).reshape(len(out), -1).T
        result = np.zeros_like(vectors, dtype=np.result_type(float, vectors))
        for i, start in enumerate(range(0, len(self.weight), self.block_size)):
            s = slice(start, start+self.block_size)
            if self.xc_hessian is None:
                pairs = (self.go[s, :, None]*self.gv[s, None, :]).reshape(len(self.go[s]), -1)
                result += pairs.T @ (self.weight[s, None]*(pairs@vectors))
            elif self.gga_blocks is not None:
                pairs, weighted = self.gga_blocks[i]
                result += pairs.T @ (weighted @ vectors)
            else:
                pairs = self._gga_pairs(s)
                flat = pairs.reshape(-1, self.gap.size)
                projection = (flat @ vectors).reshape(4, pairs.shape[1], -1)
                weighted = np.einsum('xyg,ygk->xgk', self.xc_hessian[:, :, s], projection)
                weighted *= 2*self.grid.weights[s][None, :, None]
                result += flat.T @ weighted.reshape(-1, vectors.shape[1])
        return result

    def _exchange_panels(self, rows, block, coulomb):
        """Transform each fit once if OO, OV and VV together fit the cache."""
        coeff = np.hstack((self.co, self.cv))
        no, nv = self.no, self.nv

        def transform(sl):
            if self._validation is not None:
                return _pair_factors_to_full(self._validation[2][coulomb][sl], no+nv)
            # Pack only the current symmetric AO panel for the half transform.
            return mo_pair_factors(_as_ri_pair_factors(rows[sl], len(coeff)), coeff)

        cache = self._exchange_blocks.get(coulomb)
        needed = len(rows) * (no*no + no*nv + nv*nv) * coeff.dtype.itemsize
        if cache is None and needed <= self._exchange_budget:
            cache = tuple(np.empty((len(rows), i, j), dtype=coeff.dtype)
                          for i, j in ((no, no), (no, nv), (nv, nv)))
            # Populate locally before publishing, even if the consumer stops early.
            for start in range(0, len(rows), block):
                sl = slice(start, start + block)
                panel = transform(sl)
                cache[0][sl] = panel[:, :no, :no]
                cache[1][sl] = panel[:, :no, no:]
                cache[2][sl] = panel[:, no:, no:]
            self._exchange_blocks[coulomb] = cache
            self._exchange_budget -= needed
        for start in range(0, len(rows), block):
            sl = slice(start, start + block)
            if cache is not None:
                yield tuple(part[sl] for part in cache)
            else:
                panel = transform(sl)
                yield (np.ascontiguousarray(panel[:, :no, :no]),
                       np.ascontiguousarray(panel[:, :no, no:]),
                       np.ascontiguousarray(panel[:, no:, no:]))

    def _fitted(self, source, vectors, *, include_b, coulomb):
        """Apply one RI/CD fit to the entire trial block in MO space."""
        exchange = self.exchange or not coulomb
        v = vectors.reshape(self.no, self.nv, -1)
        if self._validation is not None:
            # The stored pairs are in the rotated MO basis. Contract all
            # sector combinations, including the ones omitted by symmetry.
            uo, uv, _ = self._validation
            rotated = uo.T @ v.transpose(2, 0, 1) @ uv
            v = np.ascontiguousarray(rotated.transpose(1, 2, 0))
            vectors = v.reshape(vectors.shape)
        dtype = np.dtype(np.result_type(source.dtype, v))
        common = np.zeros(v.shape, dtype=dtype)
        ka, kb = np.zeros_like(common), np.zeros_like(common)
        itemsize = dtype.itemsize
        work = (
            2 * self.mol.nao**2
            + self.no**2
            + self.nv**2
            + 2 * self.no * self.nv
            + (3 * self.no * self.nv + 2 * self.no**2) * v.shape[-1]
        )
        block = max(1, min(64, (32 << 20) // (itemsize * work)))
        rows = source.pair_factors if isinstance(source, PackedRIFactors) else source
        if exchange:
            if include_b:
                transpose = np.ascontiguousarray(v.swapaxes(0, 1))
            panels = self._exchange_panels(rows, block, coulomb)
        else:
            panels = ((None, mo_pair_factors(rows[s:s+block], self.co, self.cv), None)
                      for s in range(0, len(rows), block))
        for oo, ov, vv in panels:
            if coulomb:
                pairs = ov.reshape(len(ov), -1)
                common += (pairs.T @ (2 * (pairs @ vectors))).reshape(v.shape)
                del pairs
            if exchange:
                ka += _exchange_action(oo, vv, v)
                if include_b:
                    kb += _exchange_action(ov, ov, transpose)
                del oo, vv
            del ov
        if self._validation is not None:
            return tuple((uo @ m.transpose(2, 0, 1) @ uv.T).transpose(1, 2, 0)
                         for m in (common, ka, kb))
        return common, ka, kb

    def kernels(self, vectors, *, include_b=True, include_grid=True):
        v = vectors.reshape(self.no, self.nv, -1)
        if self.factors is None:
            common, ka, kb = self._exact(v, include_b)
        else:
            common, ka, kb = self._fitted(self.factors, vectors, include_b=include_b, coulomb=True)
        common = common.reshape(vectors.shape)
        if include_grid and self.grid is not None:
            common += self._grid_action(vectors)
        if self.solvent is not None:
            for k in range(v.shape[-1]):
                density = self.co @ v[:, :, k] @ self.cv.T
                common[:, k] += (
                    2 * self.co.T @ self.solvent._B_dot_x(density) @ self.cv
                ).ravel()
        ka = self.exchange*ka.reshape(vectors.shape)
        kb = self.exchange*kb.reshape(vectors.shape)
        if self.short_range is not None and self.short_range.factors is not None:
            _, sa, sb = self._fitted(self.short_range.factors, vectors,
                                     include_b=include_b, coulomb=False)
            ka -= self.beta * sa.reshape(vectors.shape)
            if include_b:
                kb -= self.beta * sb.reshape(vectors.shape)
        elif self.short_range is not None:
            for k in range(v.shape[-1]):
                density = self.co @ v[:, :, k] @ self.cv.T
                exchange = self.short_range.contract(density)
                ka[:, k] -= self.beta*(self.co.T @ exchange @ self.cv).ravel()
                if include_b:
                    kb[:, k] -= self.beta*(self.co.T @ exchange.T @ self.cv).ravel()
        return common - ka, (common - kb if include_b else None)

    def tda(self, vectors):
        return self.gap[:, None] * vectors + self.kernels(vectors, include_b=False)[0]

    def casida(self, vectors):
        root = np.sqrt(self.gap)[:, None]
        return (
            self.gap[:, None] ** 2 * vectors
            + 2 * root * self.kernels(root * vectors, include_b=False)[0]
        )

    def rpa(self, vectors):
        # The Davidson trial space can be complex even with real orbitals.
        # Keep the large real GGA and RI blocks out of complex temporaries.
        if self.xc_hessian is not None and self.solvent is None and np.iscomplexobj(vectors):
            if not np.any(vectors.imag):
                return self.rpa(np.ascontiguousarray(vectors.real)).astype(complex)
            real, imag = np.hsplit(self.rpa(np.hstack((vectors.real, vectors.imag))), 2)
            return real + 1j * imag
        x, y = np.split(vectors, 2)
        if not self.exchange:
            common = self.kernels(x + y, include_b=False)[0]
            return np.vstack(
                (self.gap[:, None] * x + common, -self.gap[:, None] * y - common)
            )
        batch = np.concatenate((x, y), axis=1)
        a, b = self.kernels(batch, include_grid=False)
        ax, ay = np.hsplit(a, 2)
        bx, by = np.hsplit(b, 2)
        grid = self._grid_action(x+y) if self.grid is not None else 0.
        return np.vstack(
            (self.gap[:, None] * x + ax + by + grid, -self.gap[:, None] * y - ay - bx - grid)
        )
