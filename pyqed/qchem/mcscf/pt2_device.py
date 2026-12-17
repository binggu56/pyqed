"""FP64 device execution of existing shared FIC equations.

These are exact data-layout adaptations of the shared-template Schur equations
in perturber_templates, not new contraction or screening approximations.
CPU CI, active densities, template construction and Krylov recurrences remain.
See Shiozaki et al., JCP 135, 081106 (2011), doi:10.1063/1.3633329.
"""

import copy
from types import SimpleNamespace
import numpy as np


class ActionWorkspace:
    """Two FP64 vectors borrowed by sequential GPU phases on the same stream.

    Results are valid only until the next phase loads this workspace. Each
    solver owns its workspace; concurrently solved states must not share it.
    """

    def __init__(self, size):
        import cupy as cp

        self.cp = cp
        self.size = int(size)
        self.workspace_bytes = 16 * self.size
        self.x = self.y = None

    def load(self, vector, copy_output=False):
        cp = self.cp
        if vector.shape != (self.size,):
            raise ValueError("GPU action vector size changed.")
        if self.x is None:
            self.x = cp.empty(self.size, dtype=cp.float64)
            self.y = cp.empty_like(self.x)
        if isinstance(vector, cp.ndarray):
            cp.copyto(self.x, vector)
        else:
            self.x.set(np.asarray(vector, dtype=np.float64))
        if copy_output:
            cp.copyto(self.y, self.x)
        return self.x, self.y


class FockDevice:
    """Resident sparse orbital graphs and active-rank matrix products."""

    def __init__(
        self,
        groups,
        templates,
        slices,
        terms,
        diagonal_blocks,
        size,
        budget,
        *,
        real_shift=0.0,
        imaginary_shift=0.0,
        screen_tol=1e-12,
        transpose_view=True,
        compact_diagonal=True,
    ):
        import cupy as cp
        from cupyx.scipy.sparse import csr_matrix as device_csr
        from scipy.sparse import coo_matrix

        self.cp, self.slices = cp, slices
        self.shapes = {p: (len(g), templates[p].rank) for p, g in groups.items()}
        self.workspace = ActionWorkspace(size)
        self.compact_diagonal = compact_diagonal
        self.shifts = (
            float(real_shift),
            float(imaginary_shift) ** 2,
            float(screen_tol),
        )
        # Resident diagonal(s), two shared action vectors, and at most two
        # rank-projected product temporaries, each bounded by the total rank.
        self.diagonal_bytes = (8 if compact_diagonal else 16) * size
        self.workspace_bytes = 32 * size + self.diagonal_bytes
        self.graph_bytes = 0
        self.terms = []
        if self.workspace_bytes > budget:
            raise MemoryError(
                "GPU retained Fock vectors exceed the shared device budget."
            )
        for s, t, rows, cols, labels, weights, matrix in terms:
            values = weights[labels[0], labels[1] if len(labels) == 2 else 0]
            values = np.where(abs(values) >= 1e-14, values, 0.0)
            graph = coo_matrix(
                (values, (rows, cols)), shape=(len(groups[t]), len(groups[s]))
            ).tocsr()
            graph.eliminate_zeros()
            transpose = None if transpose_view else graph.T.tocsr()
            graph_bytes = (
                sum(
                    g.data.nbytes + g.indices.nbytes + g.indptr.nbytes
                    for g in (graph, transpose)
                    if g is not None
                )
                + matrix.nbytes
            )
            self.graph_bytes += graph_bytes
            self.workspace_bytes += graph_bytes
            if self.workspace_bytes > budget:
                raise MemoryError(
                    "GPU retained Fock graphs exceed the shared device budget."
                )
            g = device_csr(graph)
            self.terms.append(
                (
                    s,
                    t,
                    g,
                    g.T if transpose_view else device_csr(transpose),
                    cp.asarray(matrix),
                )
            )
        self.diagonals = []
        for shifted in (False,) if compact_diagonal else (False, True):
            d = cp.empty(size)
            for rows, values in diagonal_blocks(shifted):
                d[rows] = cp.asarray(values)
            self.diagonals.append(d)
        self.diagonal_action = cp.ElementwiseKernel(
            "float64 x, float64 d, float64 level, float64 eta2, float64 tol, bool shifted",
            "float64 y",
            """
            double value=d;
            if (shifted) {
                value-=level;
                if (eta2!=0.) {
                    if (fabs(value)<tol) value=copysign(tol,value);
                    value+=eta2/value;
                }
            }
            y=x*value;""",
            "pt2_diagonal_action",
        )

    def unpack(self, vector):
        return {
            p: vector[self.slices[p]].reshape(shape) for p, shape in self.shapes.items()
        }

    def apply(self, vector, shifted=True, initial=None):
        cp = self.cp
        x, y = self.workspace.load(vector)
        if self.compact_diagonal:
            self.diagonal_action(x, self.diagonals[0], *self.shifts, bool(shifted), y)
        else:
            cp.multiply(x, self.diagonals[int(shifted)], out=y)
        if initial is not None:
            y += cp.asarray(initial)
        parts, out = self.unpack(x), self.unpack(y)
        for s, t, graph, transpose, matrix in self.terms:
            if matrix.shape[0] <= matrix.shape[1]:
                out[t] -= graph @ (parts[s] @ matrix.T)
                out[s] -= (transpose @ parts[t]) @ matrix
            else:
                out[t] -= (graph @ parts[s]) @ matrix.T
                out[s] -= transpose @ (parts[t] @ matrix)
        return x, y


class _Projection:
    def __init__(self, template, cp):
        self.ncore, self.ncas = template.ncore, template.ncas
        self.operators = template.operators
        self.values = cp.asarray(template.values)
        self.mask = cp.asarray(template.nonzero)
        self.projection = cp.asarray(template.rhs_projection())

    def project_rhs(self, raw):
        return raw[:, self.mask] @ self.projection


class RetainedRHSDevice:
    """GPU retained RHS and transition contractions using existing templates."""

    def __init__(self, coefficients, templates, size, budget):
        import cupy as cp

        self.cp = cp
        self.host_coefficients = coefficients
        c = copy.copy(coefficients)
        c.xp = cp
        c.rhs_batch_size = 1024
        width = c.rhs_batch_size
        operators = max((len(t.operators) for t in templates.values()), default=0)
        rank = max((t.rank for t in templates.values()), default=0)
        base = (
            32 * size
            + coefficients.single.nbytes
            + 32 * width * (operators + rank)
            + 56 * sum(len(t.operators) * t.rank for t in templates.values())
        )
        cache = coefficients.active_pair_integrals
        if base > budget:
            raise MemoryError(
                "GPU retained RHS workspace exceeds the shared device budget."
            )
        c.single = cp.asarray(coefficients.single)
        if cache is not None and base + cache.nbytes <= budget:
            c.active_pair_integrals = type(cache)(
                cp.asarray(cache.rows), cp.asarray(cache.values)
            )
            self.workspace_bytes = base + cache.nbytes
            c.device_rhs_batches = self.batches
            self.kernel = cp.RawKernel(
                r"""
extern "C" __global__ void retained_rhs(
    const long long* maps, const long long* ops, const long long* rows,
    const double* gram, const double* single, double* raw,
    long long count, long long nops, long long ncore, long long frozen,
    long long npart, long long nq, long long ntrans) {
    long long tid=(long long)blockDim.x*blockIdx.x+threadIdx.x;
    if (tid>=count*nops) return;
    long long row=tid/nops, o=tid%nops;
    const long long* op=ops+4*o;
    long long p=maps[op[0]*count+row], q=maps[op[1]*count+row];
    double value;
    if (op[2]<0) value=single[(p-ncore)*nq+q-frozen];
    else {
        long long r=maps[op[2]*count+row], s=maps[op[3]*count+row];
        long long l=(q-frozen)*npart+p-ncore, h=(s-frozen)*npart+r-ncore;
        value=rows[l]>=0 ? gram[rows[l]*ntrans+h] : gram[rows[h]*ntrans+l];
        if (op[0]==op[2] && op[1]==op[3]) value*=.5;
    }
    raw[tid]=value;
}""",
                "retained_rhs",
            )
        else:
            factors = coefficients.pair_device.factors
            if factors is None:
                raise MemoryError(
                    "GPU retained RHS requires a resident active-pair cache or resident RI factors."
                )
            c.active_pair_integrals = None
            c.rhs_batch_size = min(1024, max(1, c.nmo // 2))
            first = coefficients.eri.first_orbital
            c.retained_pair = lambda p, q, r, s: cp.einsum(
                "Pi,Pi->i", factors[:, q - first, p], factors[:, s - first, r]
            )
            self.workspace_bytes = base
        self.coefficients = c

    def batches(self, template, groups):
        cp, c = self.cp, self.coefficients
        operators = cp.asarray(template.packed_operators)
        cache = c.active_pair_integrals
        for rows, maps in template.orbital_batches(groups, c, c.rhs_batch_size):
            raw = cp.empty((maps.shape[1], len(operators)))
            self.kernel(
                ((raw.size + 127) // 128,),
                (128,),
                (
                    cp.asarray(maps),
                    operators,
                    cache.rows,
                    cache.values,
                    c.single,
                    raw,
                    np.int64(maps.shape[1]),
                    np.int64(len(operators)),
                    np.int64(c.ncore),
                    np.int64(c.frozen_core),
                    np.int64(c.nmo - c.ncore),
                    np.int64(c.nocc - c.frozen_core),
                    np.int64(cache.values.shape[1]),
                ),
            )
            yield rows, raw

    def rhs(self, templates, groups, slices, out):
        cp = self.cp
        result = cp.empty(out.size)
        for p, keys in groups.items():
            templates[p].tiled_rhs(
                keys,
                self.coefficients,
                out=result[slices[p]].reshape(len(keys), templates[p].rank),
            )
        result.get(out=out)

    def transition(self, templates, groups, slices, solution, bras):
        cp = self.cp
        state, values = cp.asarray(solution), cp.zeros(len(bras))
        for p, keys in groups.items():
            ket = state[slices[p]].reshape(len(keys), templates[p].rank)
            projections = [
                (cp.asarray(bra[p].nonzero), cp.asarray(bra[p].rhs_projection()))
                for bra in bras
            ]
            for rows, raw in templates[p].rhs_batches(keys, self.coefficients):
                for k, (mask, projection) in enumerate(projections):
                    values[k] += cp.sum((raw[:, mask] @ projection) * ket[rows])
        return cp.asnumpy(values)


class DoublesDevice:
    """Device tiles, feedback and reconstruction; only phase results return."""

    def __init__(
        self,
        doubles,
        coefficients,
        groups,
        templates,
        slices,
        size,
        budget,
        *,
        workspace=None,
        fused=False,
    ):
        import cupy as cp

        self.cp, self.slices = cp, slices
        self.shapes = {p: (len(g), templates[p].rank) for p, g in groups.items()}
        self.reference, self.host_coefficients = doubles, coefficients
        self.schur = None
        self.fused = fused
        if workspace is not None and workspace.size != size:
            raise ValueError("Shared GPU workspace size changed.")
        self.workspace = ActionWorkspace(size) if workspace is None else workspace
        shared_bytes = 0 if workspace is None else workspace.workspace_bytes
        rank = max((t.rank for t in templates.values()), default=0)
        dr = max((t.rank for t in doubles.templates.values()), default=0)
        nv = doubles.nvirt
        width = min(nv, max(1, (1 << 16) // max(nv, 1)))
        blocks = sum(
            b.nbytes for edges in doubles.edges.values() for _, _, _, b in edges
        )
        projections = sum(
            8 * len(t.operators) * t.rank + t.values.nbytes + t.nonzero.nbytes
            for t in doubles.templates.values()
        )
        self.workspace_bytes = (
            64 * size
            - shared_bytes
            + doubles.fock.nbytes
            + doubles.eps.nbytes
            + blocks
            + 8 * projections
            + width * nv * (512 + 64 * max(rank, 1) * (1 + dr))
            + 128 * nv * nv
            + 1024
        )
        if fused:
            # Shared action vectors plus the largest eight-bra diagnostic panel.
            # Couplings belong to SchurGPU; no generic tile clone is needed.
            self.workspace_bytes = 16 * size - shared_bytes + 160 * nv * nv + 4096
        if self.workspace_bytes > budget:
            raise MemoryError(
                "GPU external-double phase exceeds the shared device budget."
            )
        self.doubles = None
        if not fused:
            device = copy.copy(doubles)
            device.xp = cp
            device.fock, device.eps = cp.asarray(doubles.fock), cp.asarray(doubles.eps)
            device.templates = {
                p: _Projection(t, cp) for p, t in doubles.templates.items()
            }
            device.edges = {
                p: [(s, h, v, cp.asarray(b)) for s, h, v, b in edges]
                for p, edges in doubles.edges.items()
            }
            self.doubles = device
        first = coefficients.eri.first_orbital
        self.coefficients = SimpleNamespace(
            block=lambda a, b, i, j: coefficients.pair_device.block_device(
                a, b, i - first, j - first
            )
        )

    def unpack(self, vector):
        return {
            p: vector[self.slices[p]].reshape(shape) for p, shape in self.shapes.items()
        }

    def feedback(self, result):
        if self.schur is not None:
            value, _ = self._fused_phase(result, [], 1)
            result[:] = value
            return result
        if self.fused:
            raise RuntimeError("Fused doubles require the shared Schur plan.")
        cp, d = self.cp, self.doubles
        _, output = self.workspace.load(result, copy_output=True)
        parts = self.unpack(output)
        for p, holes, tile, _, shifted, raw in d.tiles(self.coefficients):
            d.apply(
                p, holes, tile, None, parts, d.templates[p].project_rhs(raw), shifted
            )
        output.get(out=result)
        return result

    def reconstruct(self, solution, bras):
        if self.schur is not None:
            return self._fused_phase(solution, bras, 2)
        if self.fused:
            raise RuntimeError("Fused doubles require the shared Schur plan.")
        cp, d = self.cp, self.doubles
        state, cross = self.workspace.load(solution)
        x = self.unpack(state)
        cross.fill(0)
        output = self.unpack(cross)
        # Transition templates are small; keep them on device across all tiles.
        if len(bras) > 8:
            raise ValueError(
                "GPU reconstruction currently supports up to eight transition bras."
            )
        bra_projections = [
            {p: _Projection(bra[p], cp) for p in d.templates} for bra in bras
        ]
        totals = cp.zeros(6 + len(bras))
        for p, holes, tile, diag, shifted, raw in d.tiles(self.coefficients):
            rhs = d.templates[p].project_rhs(raw)
            amp, coupling = d.apply(p, holes, tile, x, output, rhs, shifted)
            applied = diag * amp + coupling
            totals[0] += cp.sum(amp * (2 * rhs - applied))
            totals[1] += cp.sum(rhs * amp)
            totals[2] += cp.sum(amp**2)
            totals[3] += cp.sum(rhs**2)
            totals[4] += cp.sum((applied - d.real_shift * amp - rhs) ** 2)
            totals[5] += cp.sum((shifted * amp + coupling - rhs) ** 2)
            for k, bra in enumerate(bra_projections):
                totals[6 + k] += cp.sum(bra[p].project_rhs(raw) * amp)
        return cp.asnumpy(cross), cp.asnumpy(totals)

    def _launch_pair(
        self, pair, x, y, integrals, projections, diagnostics, nbra, phase
    ):
        p = self.schur
        nv = self.reference.nvirt
        data = (p.data[0][pair : pair + 1], *p.data[1:])
        p.kernel(
            ((nv * nv + 127) // 128,),
            (128,),
            (
                x,
                y,
                *data,
                np.int64(1),
                *p.scalars[1:],
                p.error,
                np.int32(phase),
                integrals,
                projections,
                diagnostics,
                np.int32(nbra),
                np.float64(self.reference.real_shift),
            ),
        )
        return diagnostics

    def _fused_phase(self, vector, bras, phase):
        cp, d = self.cp, self.reference
        if len(bras) > 8:
            raise ValueError(
                "GPU reconstruction currently supports up to eight transition bras."
            )
        # Collapse the raw generators into direct/exchange coefficients once.
        table = np.zeros((1 + len(bras), 4, 2, 2))
        for k, templates in enumerate([d.templates, *bras]):
            for pattern in d.templates:
                t = templates[pattern]
                slot = 2 * int(pattern[0] == (0, 1)) + int(pattern[1] == (0, 1))
                projection = t.rhs_projection()
                for row, op in zip(
                    projection, np.asarray(t.operators, dtype=object)[t.nonzero]
                ):
                    first, second = op
                    exchange = int(first[0] - t.ncore - t.ncas != first[1])
                    scale = 0.5 if tuple(first) == tuple(second) else 1.0
                    table[k, slot, exchange, : len(row)] += scale * row
        projections = cp.asarray(table)
        x, y = self.workspace.load(vector, copy_output=(phase == 1))
        if phase != 1:
            y.fill(0)
        diagnostics = cp.empty((10 + len(bras), d.nvirt * d.nvirt))
        totals = cp.zeros(6 + len(bras))
        p = self.schur
        p.error.fill(0)
        virtual = np.arange(d.nocc, len(d.eps))
        pairs = cp.asnumpy(p.data[0])
        for pair, (i, j) in enumerate(pairs):
            direct = self.coefficients.block(
                virtual, virtual, int(i) + d.frozen_core, int(j) + d.frozen_core
            )
            self._launch_pair(
                pair,
                x,
                y,
                cp.ascontiguousarray(direct),
                projections,
                diagnostics,
                len(bras),
                phase,
            )
            totals += cp.sum(diagnostics[: 6 + len(bras)], axis=1)
        if int(p.error.get()[0]):
            raise ZeroDivisionError(
                "Singular coupled external-doubles block; use an imaginary shift."
            )
        return cp.asnumpy(y), cp.asnumpy(totals)
