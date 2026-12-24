"""Spin-free transition densities from shared reduced SU(2) operator images."""

from collections import defaultdict
from functools import lru_cache

import numpy as np

from pyqed.mps.mps import SpinHalfFermionOperators
from pyqed.mps.nonabelian.bond_correlations import _factor
from pyqed.qchem.mcscf.csf import _normal_order_rdms


def _transfers():
    """Local routes for E(p,q), with either end of the hopping string first."""
    ops = SpinHalfFermionOperators()
    up, parity = (np.asarray(ops[x]).real for x in ("Cdu", "JW"))
    start = up @ parity
    # The spinor transfer tracks one magnetic component. The closing
    # scalar projection sums both components with the factor of two.
    operators = {
        (0, 0): np.eye(4),
        (0, 1): start,
        (0, -1): start.T,
        (1, 1): parity,
        (-1, -1): parity,
        (1, 0): 2 * up.T,
        (-1, 0): 2 * up,
    }
    charge, spin = (0, 1, 1, 2), (0, 1, -1, 0)
    entries = defaultdict(list)
    for (qi, qo), op in operators.items():
        for a, b in zip(*op.nonzero()):
            entries[charge[b]].append((qi, qo, charge[a], spin[b], spin[a], op[a, b]))

    @lru_cache(None)
    def routes(left, p, right):
        paths = defaultdict(float)
        for qi, qo, q, mp, mq, value in entries[p]:
            for j in range(abs(left[1] - abs(qi)), left[1] + abs(qi) + 1, 2):
                for k in range(abs(right[1] - abs(qo)), right[1] + abs(qo) + 1, 2):
                    if k not in range(abs(j - abs(mq)), j + abs(mq) + 1, 2):
                        continue
                    a, b = (left[0] + qi, j), (right[0] + qo, k)
                    paths[a, q, b, qi, qo] += value * _factor(
                        left[1], right[1], j, k, mp, mq, qi, qo
                    )
        return [(a, q, b, qi, qo, w) for (a, q, b, qi, qo), w in paths.items() if abs(w) > 1.0e-14]

    return routes


def generator_images(states, fields=None, *, split=False):
    """Coordinates of all states and E(p,q) states in one orthonormal frame.

    Keep Abelian point-group sectors on the input MPS bonds. A generator
    may change spatial symmetry, so only charge and spin label its output.
    Closed strings share one block (identity, then each completed pair).
    Each open spinor carries only its starting site. At each cut an exact
    fusion basis shares the output bond among snapshots and all operator
    strings, using QR only where it reduces the dimension.
    With fields[k,p,q], close strings directly into the supplied one-body
    MPO channels instead of retaining every E(p,q). Zero fields with shape
    (0,n,n) request just the identity for the training Gram matrix.
    For all-pair images, split=True joins two shorter sweeps at the
    central cut and factors their temporary Gram matrix. Identical half
    chains are reused and center sectors are streamed individually. The
    Gram factorization loses relative precision in near-null modes.
    """
    n = states[0].L
    if any(state.L != n for state in states):
        raise ValueError("All MPSs must have the same length")
    target = states[0].tensors[-1].qns[2][0]
    if any(state.tensors[-1].qns[2][0] != target for state in states):
        raise ValueError("All MPSs must have the same final sector")
    # Real orbital rotations may leave complex storage. Use one dtype for
    # the whole sweep, including paths where only some blocks have phases.
    complex_states = any(
        np.iscomplexobj(t) and t.imag.any()
        for s in states
        for site in s.tensors
        for t in site.data.values()
    )
    dtype = complex if complex_states else float
    if fields is not None:
        fields = np.asarray(fields)
        if fields.ndim != 3 or fields.shape[1:] != (n, n):
            raise ValueError("Expected one-body fields of shape (count, n, n)")
        dtype = np.result_type(dtype, fields)
    if split:
        if fields is not None or n < 2:
            raise ValueError("Split contractions require all pairs and at least two sites")
        return _split_images(states, dtype)
    env, pairs = _image_sweep(states, dtype, n, fields)
    end = target.charge, target.irrep.two_j
    images = np.stack([env[end][a, (*end, target.point_group)][..., 0] for a in range(len(states))], axis=0)
    if fields is None:
        return images[:, :, 0], images[:, :, 1:][:, :, np.argsort(pairs)]
    return images[:, :, 0], images[:, :, 1:]


def _image_sweep(states, dtype, length, fields=None, *, reverse=False, defer_last=False):
    routes = _transfers()
    real = not np.issubdtype(dtype, np.complexfloating)
    n = states[0].L
    target = states[0].tensors[-1].qns[2][0]
    boundary = (target.charge, target.irrep.two_j) if reverse else (0, 0)
    ket_boundary = (*boundary, target.point_group if reverse else 0)
    env = {boundary: {(a, ket_boundary): np.ones((1, 1, 1)) for a in range(len(states))}}
    pairs = []
    for i in range(length):
        at = n - 1 - i if reverse else i
        sites = [s.tensors[at] for s in states]
        paths = defaultdict(lambda: defaultdict(list))
        remaining = n - i - 1
        width_closed = 1 + (i + 1)**2 if fields is None else 1 + len(fields)
        for a, site in enumerate(sites):
            for (lqn, pqn, rqn), block in site.data.items():
                left = lqn.charge, lqn.irrep.two_j, lqn.point_group
                right = rqn.charge, rqn.irrep.two_j, rqn.point_group
                p = pqn.charge
                ket = np.asarray(block[:, 0, :])
                if real:
                    ket = ket.real
                transitions = routes(left[:2], p, right[:2])
                if reverse:
                    left, right, ket = right, left, ket.T
                for lb, q, rb, qi, qo, w in transitions:
                    if reverse:
                        lb, rb, qi, qo = rb, lb, qo, qi
                    if width_closed == 1 and qo:
                        continue
                    electrons = target.charge - rb[0]
                    spin = abs(target.irrep.two_j - rb[1])
                    if reverse:
                        electrons, spin = rb
                    if min(electrons, 2 * remaining - electrons) < spin:
                        continue
                    prefix = env.get(lb, {}).get((a, left))
                    if prefix is None:
                        continue
                    paths[rb][lb, q].append(((a, right), prefix, ket, p, qi, qo, w))
        if defer_last and i == length-1:
            env = paths
        else:
            env = {sector: _image_blocks(rows, dtype, i, fields) for sector, rows in paths.items()}
        if fields is None:
            pairs.extend(j * n + i for j in range(i))
            pairs.extend(i * n + j for j in range(i + 1))
    # Reversing propagation exchanges the start and finish of each hop.
    if reverse:
        pairs = [(n - 1 - k % n)*n + (n - 1 - k // n) for k in pairs]
    return env, pairs


def _image_blocks(paths, dtype, i, fields=None):
    """Fuse orthogonal paths directly when a QR cannot reduce the row count."""
    closed = 1 + i*i
    width = 1 + (i+1)**2 if fields is None else 1 + len(fields)
    height = sum(len(row[0][1]) for row in paths.values())
    shapes = {key: (i+1 if qo else width, ket.shape[1])
              for row in paths.values() for key, _, ket, _, _, qo, _ in row}
    compress = height > sum(w*d for w,d in shapes.values())
    blocks = {key: np.zeros((height, *shape), dtype=dtype) for key, shape in shapes.items()}
    start = 0
    for row in paths.values():
        stop = start + len(row[0][1])
        for key, prefix, ket, p, qi, qo, w in row:
            out = blocks[key][start:stop]
            if qi == qo:
                block = prefix @ ket
                out[:, : block.shape[1]] += w * block
                if not qi and fields is None:
                    out[:, -1] += p * block[:, 0]
                elif not qi and p:
                    out[:, 1:] += p * fields[:, i, i, None] * block[:, :1]
            elif qo:
                out[:, i] += w * (prefix[:, 0] @ ket)
            elif fields is not None:
                weights = fields[:, :i, i] if qi == 1 else fields[:, i, :i]
                out[:, 1:] += w * (weights @ (prefix @ ket))
            else:
                column = closed if qi == 1 else closed + i
                out[:, column : column + i] += w * (prefix @ ket)
        start = stop
    if not compress:
        return blocks
    # All strings ending in this sector must share the same left isometry.
    packed = np.concatenate([v.reshape(height, -1) for v in blocks.values()], axis=1)
    reduced = np.linalg.qr(packed, mode="r")
    start = 0
    for key, (width, dim) in shapes.items():
        stop = start + width * dim
        blocks[key] = reduced[:, start:stop].reshape(-1, width, dim)
        start = stop
    return blocks


def _half_images(states, dtype, length, reverse=False):
    # State-averaged roots often share every tensor in one half of the chain.
    unique, mapping = [], []
    section = slice(-length, None) if reverse else slice(length)

    def same(a, b):
        return a.data.keys() == b.data.keys() and all(
            np.array_equal(v, b.data[k]) for k, v in a.data.items())

    for state in states:
        for j, other in enumerate(unique):
            if all(same(a, b) for a, b in zip(state.tensors[section], other.tensors[section])):
                break
        else:
            j = len(unique)
            unique.append(state)
        mapping.append(j)
    paths, pairs = _image_sweep(unique, dtype, length, reverse=reverse, defer_last=True)

    def sector_blocks(sector):
        block = _image_blocks(paths[sector], dtype, length-1)
        return {(i, q): v for i, j in enumerate(mapping) for (k, q), v in block.items() if j == k}

    return paths.keys(), pairs, sector_blocks


def _split_images(states, dtype):
    """Join scalar and open spinor channels at the cut in bounded row tiles."""
    from concurrent.futures import ThreadPoolExecutor
    from pyqed import num_workers

    n = states[0].L
    m = n // 2
    ls, lp, left = _half_images(states, dtype, m)
    rs, rp, right = _half_images(states, dtype, n-m, reverse=True)
    width = n*n + 1
    count = len(states)*width
    lcols = np.r_[0, np.asarray(lp)+1]
    rcols = np.asarray(rp)+1
    cross = np.arange(m)[:, None]*n + np.arange(n-1, m-1, -1)
    forward, backward = cross.ravel()+1, ((cross % n)*n + cross//n).ravel()+1

    def contract(worker):
        gram = np.zeros((count, count), dtype=dtype)
        keys = a.keys() & b.keys()
        # One complete hop lies on either side or connects two open ends.
        for start in range(worker * step, height, workers * step):
            stop = min(start + step, height)
            rows = np.zeros((len(states), width, stop-start, length), dtype=dtype)
            for k in sorted(keys):
                state, charge_spin = k
                x, y = a[k][start:stop], b[k]
                if charge_spin[:2] == sector:
                    rows[state, lcols] += x.transpose(1,0,2) @ y[:,0].T
                    rows[state, rcols] += x[:,0] @ y[:,1:].transpose(1,2,0)
                else:
                    cols = forward if sector[0] > charge_spin[0] else backward
                    xy = x.reshape(-1,x.shape[-1]) @ y.reshape(-1,y.shape[-1]).T
                    rows[state, cols] += xy.reshape(len(x),m,length,n-m).transpose(
                        1,3,0,2).reshape(-1,len(x),length)
            # NumPy releases the GIL here so disjoint tiles run concurrently.
            block = rows.reshape(count, -1)
            gram += block.conj() @ block.T
        return gram

    gram = np.zeros((count, count), dtype=dtype)
    budget = num_workers()
    # Hold only one matching center sector at a time, sharing both sides
    # across workers. Each worker forms disjoint row tiles of the product.
    with ThreadPoolExecutor(max_workers=budget) as pool:
        for sector in sorted(ls & rs):
            a, b = left(sector), right(sector)
            height, length = len(next(iter(a.values()))), len(next(iter(b.values())))
            step = max(1, 4096 // length)
            workers = min(budget, (height + step - 1) // step)
            for part in pool.map(contract, range(workers)):
                gram += part
            del a, b
    values, u = np.linalg.eigh(gram, UPLO="U")
    images = (np.sqrt(values.clip(min=0))[:, None] * u.conj().T).reshape(
        count, len(states), width).transpose(1, 0, 2)
    return images[:, :, 0], images[:, :, 1:]


def one_body_link(states, basis, d):
    """Active overlap through second order in a directed orbital displacement.

    Use E(D)^2-E(D@D) for the normal-ordered square, with the bra image
    formed using D dagger. The intermediate states retain the full response
    outside the EC span. See Plasser et al., doi:10.1021/acs.jctc.5b01148
    for the determinant formula underlying this truncated expansion.
    """
    vectors, images = generator_images(states, [d - .5 * (d @ d), d.conj().T, d])
    linear = vectors.conj() @ images[:, :, 0].T
    quadratic = images[:, :, 1].conj() @ images[:, :, 2].T
    return np.eye(basis.shape[1]) + basis.conj().T @ (linear + .5 * quadratic) @ basis


def _one_body_fields(h, g):
    """Normal-ordered one-body term and signed factors for real spatial integrals."""
    n = len(h)
    if np.iscomplexobj(h) or np.iscomplexobj(g) or not np.allclose(h, h.T, rtol=0, atol=1e-10):
        raise ValueError("One-body MPOs require real pair-symmetric spatial integrals")
    p, q = np.tril_indices(n)
    if g.ndim == 3:
        if g.shape[1:] != (n, n) or not np.allclose(g, g.swapaxes(1, 2), rtol=0, atol=1e-10):
            raise ValueError("Expected symmetric RI factors in auxiliary-first order")
        # A thin QR removes redundant auxiliary channels without forming
        # four-index ERIs. R.T @ R preserves all orbital-pair products.
        if len(g) > len(p):
            r = np.linalg.qr(g[:, p, q], mode="r")
            g = np.empty((len(r), n, n), dtype=r.dtype)
            g[:, p, q] = g[:, q, p] = r
        return h - .5 * np.einsum("Ppq,Pqs->ps", g, g), np.ones(len(g)), g
    if (g.shape != (n,)*4 or not np.allclose(g, g.swapaxes(0, 1), rtol=0, atol=1e-10)
            or not np.allclose(g, g.transpose(2, 3, 0, 1), rtol=0, atol=1e-10)):
        raise ValueError("One-body MPOs require real pair-symmetric spatial integrals")
    weights, axes = np.linalg.eigh(g[p[:, None], q[:, None], p, q])
    fields = np.empty((len(weights), n, n))
    fields[:, p, q] = fields[:, q, p] = axes.T
    return h - .5 * np.einsum("pqqs->ps", g), weights, fields


def one_body_hamiltonian(states, basis, h, g, core, *, batch=6):
    """Project real spatial ERIs or RI factors in batches of one-body MPOs."""
    if batch < 1:
        raise ValueError("A one-body batch needs at least one field")
    one, weights, fields = _one_body_fields(h, g)
    for start in range(0, max(len(weights), 1), batch):
        w = weights[start:start+batch]
        ops = fields[start:start+batch]
        if start == 0:
            ops = np.concatenate((ops, one[None]))
        vectors, images = generator_images(states, ops)
        if start == 0:
            matrix = vectors.conj() @ images[:, :, -1].T
        for k, value in enumerate(w):
            y = images[:, :, k]
            matrix += .5 * value * (y.conj() @ y.T)
    projected = basis.conj().T @ matrix @ basis
    return .5 * (projected + projected.conj().T) + core * np.eye(basis.shape[1])


class OperatorImages:
    """SVD cache of spin-free one-body images outside the EC span.

    Adapt the generator products of Dobrautz et al., doi:10.1063/1.5108908.
    Only the orthogonal complement is truncated. The Frobenius tolerance
    on this block does not bound relative energy or link errors.
    """

    def __init__(self, vectors, images, basis, tol, anchor):
        r = basis.shape[1]
        v = vectors.T @ basis
        y = np.tensordot(basis.T, images, axes=1).transpose(1, 0, 2).reshape(len(v), -1)
        linear = v.conj().T @ y
        y -= v @ linear
        _, s, vh = np.linalg.svd(y, full_matrices=False)
        tail = np.r_[np.cumsum(s[::-1]**2)[::-1], 0.]
        self.rank = int(np.count_nonzero(tail > tol**2 * tail[0]))
        discarded = tail[self.rank]
        outside = s[:self.rank, None] * vh[:self.rank]
        # Rounding and the omitted SVD tail occupy orthogonal row spaces.
        small = outside.astype(np.complex64 if np.iscomplexobj(outside) else np.float32)
        rounded = discarded + np.linalg.norm(outside - small)**2
        if rounded <= tol**2 * tail[0]:
            outside, discarded = small, rounded
        self.error = float(np.sqrt(discarded / tail[0])) if tail[0] else 0.

        def coordinates(block):
            return block.reshape(-1, r, images.shape[-1]).transpose(1, 0, 2)

        self.projected = np.ascontiguousarray(coordinates(linear))
        self.outside = np.ascontiguousarray(coordinates(outside))
        # Anchor both the truncation and storage rounding errors. Only the
        # difference of these two r-by-r matrices survives training.
        self.correction = np.zeros((r, r), dtype=linear.dtype)
        if anchor is not None:
            weights, fields = anchor
            self._add_products(self.correction, coordinates(y), weights, fields)
            self._add_products(self.correction, self.outside, -weights, fields)

    def linear(self, a):
        return (self.projected @ a.ravel()).T

    def link(self, d):
        outside = self.outside.astype(self.projected.dtype, copy=False)
        left = outside @ d.conj().T.ravel()
        right = outside @ d.ravel()
        inside = self.linear(d)
        return (np.eye(len(inside)) + self.linear(d - .5 * (d @ d))
                + .5 * (inside @ inside + left.conj() @ right.T))

    @staticmethod
    def _add_products(result, values, weights, fields):
        values = values.astype(result.dtype, copy=False)
        for start in range(0, len(weights), 8):
            w = weights[start:start+8]
            y = values @ fields[start:start+8].reshape(len(w), -1).T
            result += .5 * np.einsum("ika,jka,a->ij", y.conj(), y, w, optimize=True)

    def hamiltonian(self, h, g, core):
        one, weights, fields = _one_body_fields(h, g)
        result = self.correction + self.linear(one) + core * np.eye(len(self.projected))
        self._add_products(result, self.projected, weights, fields)
        self._add_products(result, self.outside, weights, fields)
        return .5 * (result + result.conj().T)


def transition_rdms(vectors, images, basis, n):
    """Packed <i|E(p,q)|j> and <i|e(p,q,r,s)|j> in the whitened EC basis.

    Adapt the reduced hopping transfers of bond_response and the spin-free
    generators of Dobrautz et al., JCP 151, 094104 (2019),
    doi:10.1063/1.5108908. The Gram products include directions
    outside the EC subspace. No determinant or CSF coefficients are formed.
    """
    rank = basis.shape[1]
    vectors = basis.T @ vectors
    images = np.tensordot(basis.T, images, axes=1)
    i, j = np.tril_indices(rank)
    d1 = np.empty((len(i), n, n), dtype=images.dtype)
    d2 = np.empty((len(i), n, n, n, n), dtype=images.dtype)
    for k, (a, b) in enumerate(zip(i, j)):
        one = vectors[a].conj() @ images[b]
        gram = images[a].conj().T @ images[b]
        d1[k], d2[k] = _normal_order_rdms(one, gram, n)
    return d1, d2
