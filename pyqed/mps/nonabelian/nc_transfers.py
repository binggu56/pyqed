"""CUDA contractions of the compiled reduced normal/complementary routes."""

from collections.abc import Mapping

import numpy as np
from .multiplet_operator import dimension, routes

# Each route adds w*L*X*R to a strided destination. Splitting the two GEMMs
# preserves cubic contraction cost. Different channels may share destinations.
_SOURCE = r"""
typedef long long I;
__device__ double2 mul(double2 a,double2 b) {
    return make_double2(a.x*b.x-a.y*b.y,a.y*b.x+a.x*b.y);
}
extern "C" __global__ void assemble(const I* plan, const double2* weights,
        const double2* env, double2* halves) {
    const I* t = plan + blockIdx.x*8;
    for (I ij=threadIdx.x; ij<t[6]*t[7]; ij+=blockDim.x) {
        I i=ij/t[7], j=ij%t[7];
        double2 z=mul(weights[blockIdx.x],env[t[0]+i*t[1]+j*t[2]]);
        double2* dest=halves+t[3]+i*t[4]+j*t[5];
        atomicAdd(&dest->x,z.x);
        atomicAdd(&dest->y,z.y);
    }
}
extern "C" __global__ void pair_diagonal(const I* plan, const double2* l,
        const double2* r, double2* out) {
    const I* t=plan+blockIdx.x*5;
    I m=t[3], n=t[4];
    for (I ij=threadIdx.x; ij<m*n; ij+=blockDim.x) {
        double2 z=mul(l[t[0]+(ij/n)*(m+1)],r[t[1]+(ij%n)*(n+1)]);
        atomicAdd(&out[t[2]+ij].x,z.x);
        atomicAdd(&out[t[2]+ij].y,z.y);
    }
}
extern "C" __global__ void contract_left(const I* plan, const double2* left,
        const double2* x, double2* tmp, int conjugate) {
    const I* t = plan + blockIdx.x*17;
    I m=t[12], k=t[13], n=t[14];
    for (I ij=threadIdx.x+blockIdx.y*blockDim.x; ij<m*n; ij+=gridDim.y*blockDim.x) {
        I i=ij/n,j=ij%n;
        double2 sum={0.,0.};
        for (I a=0;a<k;++a) {
            double2 l=left[t[0]+i*t[1]+a*t[2]];
            if (conjugate) l.y=-l.y;
            double2 z=mul(l,x[t[3]+a*t[4]+j*t[5]]);
            sum.x+=z.x; sum.y+=z.y;
        }
        tmp[t[16]+ij]=sum;
    }
}
extern "C" __global__ void contract_right(const I* plan,const double2* weights,
        const double2* tmp,const double2* right,double2* out) {
    const I* t = plan + blockIdx.x*17;
    I m=t[12], n=t[14], p=t[15];
    for (I ij=threadIdx.x+blockIdx.y*blockDim.x; ij<m*p; ij+=gridDim.y*blockDim.x) {
        I i=ij/p,j=ij%p;
        double2 sum={0.,0.};
        for (I a=0;a<n;++a) {
            double2 z=mul(tmp[t[16]+i*n+a],right[t[6]+a*t[7]+j*t[8]]);
            sum.x+=z.x; sum.y+=z.y;
        }
        double2 z=mul(weights[blockIdx.x],sum);
        double2* dest=out+t[9]+i*t[10]+j*t[11];
        atomicAdd(&dest->x,z.x);
        atomicAdd(&dest->y,z.y);
    }
}
"""


class PackedBoundary(Mapping):
    """Block views of a single contiguous reduced environment."""
    def __init__(self, data, blocks):
        self.data = data
        self.blocks = blocks

    def __getitem__(self, key):
        span, shape = self.blocks[key]
        return self.data[span].reshape(shape)

    def __contains__(self, key):
        return key in self.blocks

    def __iter__(self):
        return iter(self.blocks)

    def __len__(self):
        return len(self.blocks)


def packed_values(cp, env):
    if isinstance(env, PackedBoundary):
        return env.data
    return cp.concatenate([v.ravel() for v in env.values()])


def boundary_shapes(env):
    if isinstance(env, PackedBoundary):
        return tuple((k, shape) for k, (_, shape) in env.blocks.items())
    return tuple((k, block.shape) for k, block in env.items())


def layout(blocks):
    if isinstance(blocks, PackedBoundary):
        return blocks.blocks
    offset = 0
    result = {}
    for key, block in blocks.items():
        result[key] = slice(offset, offset + block.size), block.shape
        offset += block.size
    return result


def view(block, copy, transpose=False):
    span, (rows, channels, cols) = block
    strides = (channels * cols, 1)
    return (span.start + copy * cols, *(strides[::-1] if transpose else strides))


class Contractions:
    def __init__(self, cp, records, conjugate=False):
        self.cp = cp
        self.left = cp.RawKernel(_SOURCE, "contract_left")
        self.right = cp.RawKernel(_SOURCE, "contract_right")
        self.conjugate = np.int32(conjugate)
        self.batches = []
        rows, weights, work = [], [], 0

        def flush():
            self.batches.append(
                (cp.asarray(rows, dtype=np.int64), cp.asarray(weights, dtype=complex), work)
            )

        for lhs, x, rhs, out, dims, weight in records:
            size = dims[0] * dims[2]
            if rows and (work + size > 2**20 or len(rows) >= 32768):
                flush()
                rows, weights, work = [], [], 0
            rows.append((*lhs, *x, *rhs, *out, *dims, work))
            weights.append(weight)
            work += size
        if rows:
            flush()
        self.work = max((b[2] for b in self.batches), default=0)

    def apply(self, left, x, right, out):
        scratch = self.cp.empty(self.work, complex)
        for plan, weights, size in self.batches:
            grid = len(plan), min(32, max(1, size // (128 * len(plan))))
            self.left(grid, (128,), (plan, left, x, scratch, self.conjugate))
            self.right(grid, (128,), (plan, weights, scratch, right, out))


def _norm_entries(sweep, site, blocks):
    for a, b, _, lk, rk, weight in routes(
        sweep.sym, tuple(blocks), tuple(blocks), tuple(sweep.identity[site])
    ):
        for p in range(blocks[a][1][1]):
            yield a, b, lk, rk, 0, 0, p, p, weight


def advance(sweep, site, parent, direction, *, identity=False):
    cp = sweep.xp
    left = direction == "lr"
    blocks = sweep.fusion_maps[site].blocks
    boundary = layout(parent)
    # Plans contain topology and static coefficients only. Tensor dimensions
    # can change after every truncation.
    key = (
        site,
        left,
        identity,
        tuple((k, s) for k, (_, s) in blocks.items()),
        tuple((k, s) for k, (_, s) in boundary.items()),
    )
    cached = sweep.transfer_plans.get(key)
    if cached is None:
        targets = {}
        records = []
        offset = 0
        entries = _norm_entries(sweep, site, blocks) if identity else sweep.entries(site, blocks, blocks)
        for a, b, lk, rk, left_copy, right_copy, p, q, w in entries:
            source, target = (lk, rk) if left else (rk, lk)
            if source not in boundary:
                continue
            A, _, C = blocks[a][1]
            B, _, D = blocks[b][1]
            dims = (C, A, B, D) if left else (A, C, D, B)
            if target not in targets:
                channels = 1 if identity else sweep.nc.legs[site + int(left)].dims[target[1]]
                shape = dims[0], channels, dims[3]
                size = dims[0] * channels * dims[3]
                targets[target] = slice(offset, offset + size), shape
                offset += size
            records.append(
                (
                    view(blocks[a], p, left),
                    view(boundary[source], left_copy if left else right_copy),
                    view(blocks[b], q, not left),
                    view(targets[target], right_copy if left else left_copy),
                    dims,
                    w / dimension(sweep.sym, target[0]),
                )
            )
        cached = targets, offset, Contractions(cp, records, conjugate=True)
        # Numerical workspaces can be large. Keep only the last plan per
        # site/direction, and allocate scratch only during a contraction.
        sweep.transfer_plans = {k: v for k, v in sweep.transfer_plans.items() if k[:3] != key[:3]}
        sweep.transfer_plans[key] = cached
    targets, size, op = cached
    vec = cp.ascontiguousarray(sweep.vectors[site])
    parent_values = packed_values(cp, parent).astype(complex, copy=False)
    result = cp.zeros(size, complex)
    op.apply(vec, parent_values, vec, result)
    if sweep.pack_boundaries:
        return PackedBoundary(result, targets)
    return {k: result[span].reshape(shape) for k, (span, shape) in targets.items()}


def site_action(sweep, site, left, right):
    cp = sweep.xp
    blocks = sweep.fusion_maps[site].blocks
    ll, rr = layout(left), layout(right)
    records = []
    for a, b, lk, rk, left_copy, right_copy, p, q, w in sweep.entries(site, blocks, blocks):
        if lk in ll and rk in rr:
            A, _, C = blocks[a][1]
            B, _, D = blocks[b][1]
            records.append(
                (
                    view(ll[lk], left_copy),
                    view(blocks[b], q),
                    view(rr[rk], right_copy, True),
                    view(blocks[a], p),
                    (A, B, D, C),
                    w,
                )
            )
    op = Contractions(cp, records)
    lv, rv = (packed_values(cp, env) for env in (left, right))

    def apply(x):
        out = cp.zeros_like(x)
        op.apply(lv, cp.ascontiguousarray(x), rv, out)
        return out

    return apply


def pair_action(cp, matrices, spans, halves, weights):
    """Batch small channel GEMMs and leave large or sparse halves to BLAS."""
    lhs_data, rhs_data, records, large = [], [], [], []
    lhs_offset = rhs_offset = 0
    for (out, inp, _), (lhs, rhs) in halves.items():
        m, k = lhs.shape
        p, n = rhs.shape
        if (
            not (isinstance(lhs, cp.ndarray) and isinstance(rhs, cp.ndarray))
            or max(m, k, n, p) > 32
        ):
            large.append((out, inp, lhs, rhs))
            continue
        records.append(
            (
                (lhs_offset, k, 1),
                (spans[inp].start, n, 1),
                (rhs_offset, 1, n),
                (spans[out].start, p, 1),
                (m, k, n, p),
                1.0,
            )
        )
        lhs_offset += lhs.size
        rhs_offset += rhs.size
        lhs_data.append(lhs.ravel())
        rhs_data.append(rhs.ravel())
    op = Contractions(cp, records)
    if records:
        left, right = cp.concatenate(lhs_data), cp.concatenate(rhs_data)
    inv_weight = 1 / cp.concatenate([w.ravel() for w in weights.values()])

    def apply(vector):
        x = vector * inv_weight
        output = cp.zeros_like(x)
        if records:
            op.apply(left, x, right, output)
        for out, inp, lhs, rhs in large:
            matrix = x[spans[inp]].reshape(matrices[inp].shape)
            output[spans[out]].reshape(matrices[out].shape)[:] += (rhs @ (lhs @ matrix).T).T
        return output * inv_weight

    return apply


def _pair_plan(sweep, bond, matrices, layouts, lm, rm, envs, spans):
    cp = sweep.xp
    bounds = [layout(env) for env in envs]
    halves = [{}, {}]
    for side, key, source, copy, rows, cols, weight in sweep.half_routes(
        bond, layouts, lm, rm, *envs
    ):
        parent = bounds[side][source]
        m, _, n = parent[1]
        halves[side].setdefault(key, []).append((view(parent, copy), rows, cols, m, n, weight))

    records, diagonal = [], []
    scatter = [[], []]
    coefficients = [[], []]
    sizes = [0, 0]
    for key, pieces in halves[0].items():
        if key not in halves[1]:
            continue
        out, inp, _ = key
        m, p = matrices[out].shape
        k, n = matrices[inp].shape
        lo, ro = sizes
        records.append(
            (
                (lo, k, 1),
                (spans[inp].start, n, 1),
                (ro, 1, n),
                (spans[out].start, p, 1),
                (m, k, n, p),
                1.0,
            )
        )
        if out == inp:
            diagonal.append((lo, ro, spans[out].start, m, p))
        for side, (items, stride) in enumerate(((pieces, k), (halves[1][key], n))):
            for src, rows, cols, a, b, w in items:
                start = sizes[side] + rows.start * stride + cols.start
                scatter[side].append((*src, start, (rows.step or 1) * stride, cols.step or 1, a, b))
                coefficients[side].append(w)
        sizes[0] += m * k
        sizes[1] += p * n
    assembly = [
        (cp.asarray(entries, dtype=np.int64), cp.asarray(ws, dtype=complex), size)
        for entries, ws, size in zip(scatter, coefficients, sizes)
    ]
    return assembly, cp.asarray(diagonal, dtype=np.int64), Contractions(cp, records)


def packed_pair(sweep, bond, matrices, layouts, lm, rm, left, right, spans, weights):
    """Assemble small reduced channel matrices directly into packed GPU buffers."""
    cp = sweep.xp
    envs = left, right
    key = tuple(
        tuple((k, shape) for k, (_, shape) in fusion.blocks.items()) for fusion in (lm, rm)
    ) + tuple(boundary_shapes(env) for env in envs)
    cached = sweep.pair_plans.get(bond)
    if cached is None or cached[0] != key:
        cached = key, _pair_plan(sweep, bond, matrices, layouts, lm, rm, envs, spans)
        sweep.pair_plans[bond] = cached
    assembly, diag_plan, op = cached[1]
    assemble = cp.RawKernel(_SOURCE, "assemble")
    values = []
    for (plan, ws, size), env in zip(assembly, envs):
        data = cp.zeros(size, complex)
        if len(plan):
            parent = packed_values(cp, env).astype(complex, copy=False)
            assemble((len(plan),), (128,), (plan, ws, parent, data))
        values.append(data)
    lhs, rhs = values
    inv = 1 / cp.concatenate([w.ravel() for w in weights.values()])
    diagonal = cp.zeros(inv.size, complex)
    if len(diag_plan):
        cp.RawKernel(_SOURCE, "pair_diagonal")(
            (len(diag_plan),), (128,), (diag_plan, lhs, rhs, diagonal)
        )

    def apply(vector):
        out = cp.zeros_like(vector)
        op.apply(lhs, vector * inv, rhs, out)
        return out * inv

    return apply, diagonal * inv**2


def _metric_plan(cp, sym, layouts, envs):
    offsets = []
    diagonal_masks = []
    for env in envs:
        sectors = {}
        masks = []
        offset = 0
        for (a, _, b), block in env.items():
            rows, channels, cols = block.shape
            if a != b or channels != 1 or rows != cols:
                raise ValueError("NC pair requires canonical multiplet boundaries.")
            sectors[a] = offset + np.arange(rows) * (cols + 1)
            masks.append(np.eye(rows, dtype=bool).ravel())
            offset += block.size
        offsets.append(sectors)
        diagonal_masks.append(cp.asarray(np.concatenate(masks)))

    left_indices, right_indices, dimensions = [], [], []
    for rows, cols in layouts.values():
        li = np.empty(max(span.stop for span, _ in rows.values()), dtype=np.int64)
        ri = np.empty(max(span.stop for span, _ in cols.values()), dtype=np.int64)
        dim = np.empty_like(ri)
        for (a, _, _), (span, shape) in rows.items():
            li[span] = np.repeat(offsets[0][a], shape[1])
        for (_, _, b), (span, shape) in cols.items():
            ri[span] = np.tile(offsets[1][b], shape[1])
            dim[span] = dimension(sym, b)
        left_indices.append(np.repeat(li, len(ri)))
        right_indices.append(np.tile(ri, len(li)))
        dimensions.append(np.tile(dim, len(li)))
    indices = tuple(
        cp.asarray(np.concatenate(parts)) for parts in (left_indices, right_indices, dimensions)
    )
    return diagonal_masks, indices


def pair_weights(sweep, bond, matrices, layouts, envs, spans):
    """Evaluate and validate the reduced norm metric for all sectors together."""
    cp = sweep.xp
    key = (
        tuple(boundary_shapes(env) for env in envs),
        tuple((q, tuple(rows.items()), tuple(cols.items())) for q, (rows, cols) in layouts.items()),
    )
    cached = sweep.metric_plans.get(bond)
    if cached is None or cached[0] != key:
        cached = key, _metric_plan(cp, sweep.sym, layouts, envs)
        sweep.metric_plans[bond] = cached
    masks, (li, ri, dim) = cached[1]
    boundaries = [packed_values(cp, env) for env in envs]
    valid = [
        cp.all(cp.where(mask, abs(v.imag), abs(v)) <= 1e-11) for mask, v in zip(masks, boundaries)
    ]
    metric = dim * boundaries[0].real[li] * boundaries[1].real[ri]
    if not (valid[0] & valid[1] & cp.all(metric > 0)):
        raise ValueError(
            "NC pair requires real diagonal canonical boundaries and a positive metric."
        )
    values = cp.sqrt(metric)
    return {q: values[spans[q]].reshape(m.shape) for q, m in matrices.items()}
