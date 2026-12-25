"""Device-owned multiplicity tensors for the compiled spatial NC sweep controller.

The integral schedule and fusion rules come from the host SU(2) engine. Array
views, operator halves, boundary stacks and Ritz vectors share one CUDA device
for the lifetime of a run. Convergence scalars and truncation metadata may be read
while sweeping. The final packed sites are exported for ordinary PyQED states.
"""

import numpy as np

from . import _su2_kernel as kernels
from .multiplet_dmrg import MultipletDMRG
from .multiplet_operator import dimension, routes


def _lowest(
    xp,
    apply,
    diagonal,
    guess,
    tol,
    *,
    max_space=48,
    maxiter=None,
    workspace_budget_bytes=None,
    accept_unconverged=False,
):
    """Restarted diagonal Davidson with two-pass orthogonalization."""
    n = guess.size
    if n <= 2:
        unit = xp.eye(n, dtype=complex)
        matrix = xp.column_stack([apply(v) for v in unit])
        energies, vectors = xp.linalg.eigh((matrix + matrix.conj().T) * 0.5)
        energy, vector = energies[0], vectors[:, 0]
        iterations, calls = 1, n
    else:
        capacity = min(max(2, max_space), n)
        if workspace_budget_bytes is not None:
            capacity = min(capacity, int(workspace_budget_bytes) // (3 * n * 16))
            if capacity < 2:
                raise MemoryError("Insufficient NC Davidson workspace for two basis vectors.")
        basis = xp.empty((n, capacity), dtype=complex)
        images = xp.empty_like(basis)
        norm = xp.linalg.norm(guess)
        trial = guess / norm if norm.item() > 1e-14 else xp.ones_like(guess) / np.sqrt(n)
        count = 0
        for iterations in range(1, (maxiter or max(300, 10 * n)) + 1):
            basis[:, count] = trial
            images[:, count] = apply(trial)
            count += 1
            v, hv = basis[:, :count], images[:, :count]
            ritz = v.conj().T @ hv
            e, u = xp.linalg.eigh((ritz + ritz.conj().T) * 0.5)
            energy = e[0]
            vector, image = v @ u[:, 0], hv @ u[:, 0]
            residual = image - energy * vector
            if xp.linalg.norm(residual).item() <= tol:
                break
            delta = energy - diagonal.real
            trial = residual / xp.where(abs(delta) > 1e-12, delta, 1.0)
            if count == capacity:
                basis[:, 0], images[:, 0] = vector, image
                v, count = basis[:, :1], 1
            for candidate in (trial, residual):
                trial = candidate.copy()
                for _ in range(2):
                    trial -= v @ (v.conj().T @ trial)
                norm = xp.linalg.norm(trial)
                if norm.item() > 1e-14:
                    trial /= norm
                    break
            else:
                raise ArithmeticError("NC Davidson correction has zero norm.")
        calls = iterations
    residual = xp.linalg.norm(apply(vector) - energy * vector).item()
    if not np.isfinite(residual) or (residual > tol and not accept_unconverged):
        raise ArithmeticError(f"NC Davidson residual {residual:g} exceeds {tol:g}.")
    return (
        energy.item(),
        vector,
        dict(
            local_solver="davidson",
            residual_norm=residual,
            iterations=iterations,
            matvec_calls=calls + 1,
            converged=residual <= tol,
            accepted=True,
        ),
    )


def _operator_half(xp, shape, pieces, sparse):
    """Form a sparse channel directly from occupied boundary subblocks."""
    size = shape[0] * shape[1]
    if sparse and size >= 4096 and 2 * sum(v.size for _, _, _, v in pieces) < size:
        if xp is np:
            from scipy.sparse import coo_matrix
        else:
            from cupyx.scipy.sparse import coo_matrix
        rows, cols, values = [], [], []
        for rs, cs, weight, block in pieces:
            r = xp.arange(rs.start, rs.stop, rs.step or 1, dtype=xp.int32)
            c = xp.arange(cs.start, cs.stop, cs.step or 1, dtype=xp.int32)
            rows.append(xp.repeat(r, block.shape[1]))
            cols.append(xp.tile(c, block.shape[0]))
            values.append((weight * block).ravel())
        return coo_matrix(
            (xp.concatenate(values), (xp.concatenate(rows), xp.concatenate(cols))), shape=shape
        ).tocsr()
    result = xp.zeros(shape, complex)
    for rows, cols, weight, block in pieces:
        result[rows, cols] += weight * block
    return result


class ResidentSweep:
    """Own one run, committing the new host state only after its last sweep."""

    def __init__(self, solver, xp):
        self.xp = xp
        self.source = solver
        self.nc = solver.nc
        self.sym = self.nc.symmetry
        self.vectors = [xp.asarray(v, dtype=complex).copy() for v in solver.vectors]
        self.bond_legs = list(solver.bond_legs)
        self.fusion_maps = solver.fusion_maps
        self.energy = solver.energy
        self.history = []
        self.solve_options = {}
        self.diagnostics = dict(solver.diagnostics)
        self.edges = [
            tuple({k: xp.asarray(v) for k, v in env.items()} for env in solver._edge(right))
            for right in (False, True)
        ]
        self.pack_boundaries = False
        self.transfer_plans = {}
        self.pair_plans = {}
        self.metric_plans = {}
        self.previous = [
            [{k: xp.asarray(v) for k, v in site.data.items()} for site in previous]
            for previous in solver._previous
        ]

    def __getattr__(self, name):
        return getattr(self.source, name)

    _complete_cycle = MultipletDMRG._complete_cycle
    _boundaries = kernels.spatial_nc_boundaries

    def _edge(self, right=False):
        return self.edges[int(right)]

    def _finish_cycle(self, h, n):
        norm = next(iter(n.values())).item().real
        if norm <= 0:
            raise ArithmeticError("The reduced NC MPS has zero norm.")
        self.vectors[0] /= np.sqrt(norm)
        self.energy = (next(iter(h.values()))[0, 1, 0].item() / norm).real + self.ecore

    def blocks(self, i):
        return self.fusion_maps[i].unpack(self.vectors[i])

    def entries(self, site, bra, ket):
        keys, other = tuple(bra), tuple(ket)
        copies = self.nc.records[site][:, 5:]
        values = self.nc.coefficients[site]
        for a, b, lk, rk, weight, indices in self.nc._structural_routes(site, keys, other):
            for index in indices:
                lc, rc, p, q = copies[index]
                yield keys[a], other[b], lk, rk, lc, rc, p, q, weight * values[index]

    def norm_advance(self, site, env, bra, ket, direction):
        left = direction == "lr"
        out = {}
        for a, b, _, lk, rk, weight in routes(
            self.sym, tuple(bra), tuple(ket), tuple(self.identity[site])
        ):
            source, target = (lk, rk) if left else (rk, lk)
            if source not in env:
                continue
            x, y = bra[a], ket[b]
            # Batch physical multiplicities, with an identity on the physical leg.
            x, y = x.transpose(1, 0, 2), y.transpose(1, 0, 2)
            parent = env[source][:, 0, :]
            product = (
                x.conj().transpose(0, 2, 1) @ parent @ y
                if left
                else x.conj() @ parent @ y.transpose(0, 2, 1)
            )
            value = (weight / dimension(self.sym, target[0])) * product.sum(axis=0)[:, None, :]
            if target in out:
                out[target] += value
            else:
                out[target] = value
        return out

    def _advance(self, site, h, norm, direction):
        left = direction == "lr"
        if self.xp is not np:
            from .nc_transfers import advance

            return advance(self, site, h, direction), advance(self, site, norm, direction, identity=True)
        data = self.blocks(site)
        out = {}
        for a, b, lk, rk, left_copy, right_copy, p, q, weight in self.entries(site, data, data):
            source, target = (lk, rk) if left else (rk, lk)
            if source not in h:
                continue
            x, y = data[a][:, p, :], data[b][:, q, :]
            if left:
                product = x.conj().T @ h[source][:, left_copy, :] @ y
                channel, cut = right_copy, site + 1
            else:
                product = x.conj() @ h[source][:, right_copy, :] @ y.T
                channel, cut = left_copy, site
            if target not in out:
                out[target] = self.xp.zeros(
                    (product.shape[0], self.nc.legs[cut].dims[target[1]], product.shape[1]),
                    dtype=complex,
                )
            out[target][:, channel, :] += (weight / dimension(self.sym, target[0])) * product
        return out, self.norm_advance(site, norm, data, data, direction)

    def half_routes(self, bond, layouts, lm, rm, left_env, right_env):
        for side, (fusion, env) in enumerate(((lm, left_env), (rm, right_env))):
            for a, b, lk, rk, left_copy, right_copy, p, q, weight in self.entries(
                bond + side, fusion.blocks, fusion.blocks
            ):
                source, channel, copy = (
                    (lk, (rk[1], right_copy), left_copy)
                    if side == 0
                    else (rk, (lk[1], left_copy), right_copy)
                )
                if source not in env:
                    continue
                oq, iq = (a[2], b[2]) if side == 0 else (a[0], b[0])
                key = oq, iq, channel
                row, ashape = layouts[oq][side][a]
                col, bshape = layouts[iq][side][b]
                if side == 0:
                    rows = slice(row.start + p, row.stop, ashape[1])
                    cols = slice(col.start + q, col.stop, bshape[1])
                else:
                    rows = slice(row.start + p * ashape[2], row.start + (p + 1) * ashape[2])
                    cols = slice(col.start + q * bshape[2], col.start + (q + 1) * bshape[2])
                    weight /= dimension(self.sym, oq)
                yield side, key, source, copy, rows, cols, weight

    def halves(self, bond, matrices, layouts, lm, rm, left_env, right_env, sparse=False):
        halves = [{}, {}]
        for side, key, source, copy, rows, cols, weight in self.half_routes(
            bond, layouts, lm, rm, left_env, right_env
        ):
            parent = (left_env, right_env)[side][source][:, copy, :]
            halves[side].setdefault(key, []).append((rows, cols, weight, parent))
        result = {}
        for key, left in halves[0].items():
            if key in halves[1]:
                out, inp, _ = key
                result[key] = tuple(
                    _operator_half(
                        self.xp,
                        (matrices[out].shape[side], matrices[inp].shape[side]),
                        pieces,
                        sparse,
                    )
                    for side, pieces in enumerate((left, halves[1][key]))
                )
        return result

    def split(self, bond, direction, matrices, layouts, *, singular_values=None):
        xp = self.xp
        left, right = {}, {}
        factors = {}
        for sector, matrix in matrices.items():
            metric = xp.empty(matrix.shape[1])
            for key, (span, _) in layouts[sector][1].items():
                metric[span] = np.sqrt(dimension(self.sym, key[2]) / dimension(self.sym, sector))
            u, s, vh = xp.linalg.svd(matrix * metric, full_matrices=False)
            factors[sector] = u, s, vh, metric
        ranks = self.kept_ranks(factors)
        discarded = xp.zeros(())
        for sector, (u, s, vh, metric) in factors.items():
            keep = ranks.get(sector, 0)
            if singular_values is not None and keep:
                singular_values[sector] = s[:keep]
            discarded += dimension(self.sym, sector) * xp.sum(s[keep:] ** 2)
            u, vh = u[:, :keep], vh[:keep] / metric
            left[sector], right[sector] = (
                (u, s[:keep, None] * vh) if direction == "lr" else (u * s[:keep], vh)
            )
        kernels.install_multiplet_pair(self, bond, layouts, left, right, xp)
        return discarded.item()

    def kept_ranks(self, factors):
        xp = self.xp
        return {
            q: min(self.D, int(xp.count_nonzero(s > 1e-12 * xp.maximum(s.max(), 1e-30))))
            for q, (_, s, _, _) in factors.items()
        }

    def pair_problem(self, bond, left, right, nl, nr):
        xp = self.xp
        matrices, layouts, lm, rm = kernels.multiplet_pair(self, bond, xp)
        spans = {}
        offset = 0
        for q, m in matrices.items():
            spans[q] = slice(offset, offset + m.size)
            offset += m.size

        packed = xp is not np and all(max(m.shape) <= 48 for m in matrices.values())
        if packed:
            from .nc_transfers import pair_weights, packed_pair

            weights = pair_weights(self, bond, matrices, layouts, (nl, nr), spans)
            apply, diagonal = packed_pair(
                self, bond, matrices, layouts, lm, rm, left, right, spans, weights
            )
        else:
            weights = kernels.spatial_nc_pair_weights(self, matrices, layouts, nl, nr, xp)

        def unpack(x):
            return {q: x[spans[q]].reshape(m.shape) / weights[q] for q, m in matrices.items()}

        guess = xp.concatenate([(m * weights[q]).ravel() for q, m in matrices.items()])
        if packed:
            return apply, diagonal, guess, unpack, layouts

        halves = self.halves(bond, matrices, layouts, lm, rm, left, right, sparse=True)

        def apply(x):
            blocks = unpack(x)
            result = {q: xp.zeros_like(m) for q, m in matrices.items()}
            for (out, inp, _), (lhs, rhs) in halves.items():
                result[out] += (rhs @ (lhs @ blocks[inp]).T).T
            return xp.concatenate([(m / weights[q]).ravel() for q, m in result.items()])

        diag = {q: xp.zeros_like(m) for q, m in matrices.items()}
        for (out, inp, _), (lhs, rhs) in halves.items():
            if out == inp:
                diag[out] += lhs.diagonal()[:, None] * rhs.diagonal()
        diagonal = xp.concatenate([(m / weights[q] ** 2).ravel() for q, m in diag.items()])
        if xp is not np:
            from .nc_transfers import pair_action

            apply = pair_action(xp, matrices, spans, halves, weights)
        return apply, diagonal, guess, unpack, layouts

    def optimize_pair(self, bond, direction, left, right, nl, nr, tol):
        apply, diagonal, guess, unpack, layouts = self.pair_problem(bond, left, right, nl, nr)
        energy, vector, info = _lowest(self.xp, apply, diagonal, guess, tol, **self.solve_options)
        discarded = self.split(bond, direction, unpack(vector), layouts)
        return dict(
            info,
            site=bond,
            parameters=guess.size,
            energy=energy + self.ecore,
            discarded_weight=discarded,
        )

    def overlap_rows(self, site):
        xp = self.xp
        fusion = self.fusion_maps[site]
        rows = []
        for previous in self.previous:
            _, left = self._edge()
            _, right = self._edge(True)
            for i in range(site):
                left = self.norm_advance(i, left, previous[i], self.blocks(i), "lr")
            for i in range(self.nsites - 1, site, -1):
                right = self.norm_advance(i, right, previous[i], self.blocks(i), "rl")
            row = xp.zeros(fusion.parameter_count, complex)
            blocks = fusion.unpack(row)
            for a, b, _, lk, rk, weight in routes(
                self.sym, tuple(previous[site]), tuple(blocks), tuple(self.identity[site])
            ):
                if lk in left and rk in right:
                    prev = previous[site][a].transpose(1, 0, 2).conj()
                    product = left[lk][:, 0, :].T @ prev @ right[rk][:, 0, :]
                    blocks[b] += weight * product.transpose(1, 0, 2)
            rows.append(row)
        return rows

    def site_problem(self, site, left, right, nl, nr, rtol):
        xp = self.xp
        fusion = self.fusion_maps[site]
        count = fusion.parameter_count
        data = fusion.blocks

        def terms():
            for a, b, lk, rk, lc, rc, p, q, weight in self.entries(site, data, data):
                if lk in left and rk in right:
                    yield a, b, p, q, weight, left[lk][:, lc, :], right[rk][:, rc, :]

        # Rotate the two virtual axes into their norm eigenbases. The metric
        # then factors per block, including for a noncanonical starting state.
        spectra = []
        for env in (nl, nr):
            spectra.append(
                {
                    a: xp.linalg.eigh((m[:, 0, :] + m[:, 0, :].conj().T) * 0.5)
                    for (a, _, _), m in env.items()
                }
            )
        metric = xp.empty(count)
        rotations = {}
        for key, (span, shape) in data.items():
            a, _, c = key
            ld, lu = spectra[0][a]
            rd, ru = spectra[1][c]
            metric[span].reshape(shape)[:] = (
                dimension(self.sym, c) * ld[:, None, None] * rd[None, None, :]
            )
            rotations[key] = lu, ru

        def rotate(x, inverse):
            blocks = fusion.unpack(x)
            rotated = []
            for key, m in blocks.items():
                lhs, rhs = rotations[key]
                value = m.transpose(1, 0, 2)
                prod = lhs.conj().T @ value @ rhs.conj() if inverse else lhs @ value @ rhs.T
                rotated.append(prod.transpose(1, 0, 2).ravel())
            return xp.concatenate(rotated)

        keep = xp.flatnonzero(metric > rtol * xp.maximum(metric.max(), 1e-30))
        scale = 1 / xp.sqrt(metric[keep])
        guess = rotate(self.vectors[site], True)[keep] / scale
        complement = None
        if self.previous:
            rows = xp.stack(
                [rotate(row.conj(), True)[keep].conj() * scale for row in self.overlap_rows(site)]
            )
            _, s, vh = xp.linalg.svd(rows, full_matrices=True)
            rank = int(xp.count_nonzero(s > rtol * xp.maximum(s.max(), 1e-30)))
            complement = vh[rank:].conj().T
            guess = complement.conj().T @ guess
        def lift(x):
            values = xp.zeros(count, complex)
            values[keep] = scale * (x if complement is None else complement @ x)
            return rotate(values, False)

        def host_action(x):
            inp = fusion.unpack(x)
            result = xp.zeros(count, complex)
            out = fusion.unpack(result)
            for a, b, p, q, weight, lhs, rhs in action:
                out[a][:, p, :] += weight * (lhs @ inp[b][:, q, :] @ rhs.T)
            return result

        if xp is np:
            action = list(terms())
            h_action = host_action
        else:
            from .nc_transfers import site_action

            h_action = site_action(self, site, left, right)

        def apply(x):
            projected = rotate(h_action(lift(x)), True)[keep] * scale
            return projected if complement is None else complement.conj().T @ projected

        diag = xp.zeros(count, complex)
        blocks = fusion.unpack(diag)
        for a, b, p, q, weight, lhs, rhs in terms():
            if a == b and p == q:
                lu, ru = rotations[a]
                ldiag = (lu.conj() * (lhs @ lu)).sum(axis=0)
                rdiag = (ru.conj() * (rhs @ ru)).sum(axis=0)
                blocks[a][:, p, :] += weight * ldiag[:, None] * rdiag
        diag = diag[keep] * scale**2
        if complement is not None:
            diag = (abs(complement) ** 2).T @ diag
        return apply, diag, guess, lift

    def optimize_site(self, site, left, right, nl, nr, rtol, tol):
        apply, diag, guess, lift = self.site_problem(site, left, right, nl, nr, rtol)
        count = self.fusion_maps[site].parameter_count
        if not guess.size:
            return dict(site=site, parameters=count, metric_rank=0, accepted=False,
                        local_solver="davidson")
        xp = self.xp
        energy, vector, info = _lowest(xp, apply, diag, guess, tol, **self.solve_options)
        self.vectors[site] = lift(vector)
        return dict(
            info, site=site, parameters=count, metric_rank=guess.size, energy=energy + self.ecore
        )

    def run(self, algorithm, nsweeps, tol, metric_rtol, local_tol, verbose):
        if algorithm == "two_site" and self.nsites > 1:
            kernels.run_spatial_nc_two_site(
                self, nsweeps, tol, local_tol, verbose, ResidentSweep.optimize_pair
            )
        else:
            kernels.run_spatial_nc_sweeps(
                self,
                nsweeps,
                tol,
                metric_rtol,
                local_tol,
                verbose,
                ResidentSweep.optimize_site,
                ResidentSweep.move_center,
                ResidentSweep.expand_bond,
                ResidentSweep.truncate_bond,
            )

    def move_center(self, site, direction):
        kernels.move_spatial_nc_center(self, site, direction, self.xp)

    def expand_bond(self, *args):
        return kernels.expand_spatial_nc_bond(self, *args, xp=self.xp)

    def truncate_bond(self, bond, direction):
        matrices, layouts, _, _ = kernels.multiplet_pair(self, bond, self.xp)
        self.split(bond, direction, matrices, layouts)


def run_on_device(solver, execution, *args):
    import cupy
    import cupyx

    with cupy.cuda.Device(execution.device_id), cupyx.errstate(linalg="raise"):
        sweep = ResidentSweep(solver, cupy)
        sweep.run(*args)
        vectors = [cupy.asnumpy(v) for v in sweep.vectors]
    execution.stats["resident_mps_upload_bytes"] += sum(v.nbytes for v in solver.vectors)
    execution.stats["resident_mps_download_bytes"] += sum(v.nbytes for v in vectors)
    execution.operations["resident_nc_sweeps"] += len(sweep.history)
    solver.vectors = vectors
    for key in (
        "fusion_maps",
        "bond_legs",
        "energy",
        "history",
        "success",
        "converged",
        "diagnostics",
    ):
        setattr(solver, key, getattr(sweep, key))
    solver.diagnostics.update(
        sweep_device=f"cuda:{execution.device_id}", device_resident_sweeps=True
    )
