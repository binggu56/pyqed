"""CUDA contractions of the compiled reduced normal/complementary routes."""

import numpy as np
from .multiplet_operator import dimension, routes

# Each route adds w*L*X*R to a strided destination. Splitting the two GEMMs
# preserves cubic contraction cost. Different channels may share destinations.
_SOURCE = r"""
typedef long long I;
__device__ double2 mul(double2 a,double2 b) {
    return make_double2(a.x*b.x-a.y*b.y,a.y*b.x+a.x*b.y);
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


def layout(blocks):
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
    parent_values = cp.concatenate([v.ravel() for v in parent.values()]).astype(complex, copy=False)
    result = cp.zeros(size, complex)
    op.apply(vec, parent_values, vec, result)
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
    lv, rv = (cp.concatenate([v.ravel() for v in env.values()]) for env in (left, right))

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
