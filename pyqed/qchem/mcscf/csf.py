"""Direct spin-free unitary generators on genealogically coupled full-CAS paths."""
from bisect import bisect_left
from copy import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import cached_property, lru_cache
from math import comb
from operator import index

import numpy as np
from scipy import sparse
from numba import njit

from pyqed.parallel import resolve_workers

# Shavitt steps: empty, singly occupied raising/lowering 2S, doubly occupied.
_OCC = (0, 1, 1, 2)
_DELTA = (0, 1, -1, 0)
_MASKS = ((0,), (1, 2), (1, 2), (3,))
_M = (0, 1, -1, 0)
_DIRECT_LIMIT = 2048  # 32 MiB for a real dense Hamiltonian.


def _dimension(n, electrons, spin):
    a, b = (electrons+spin)//2, (electrons-spin)//2
    choose = lambda k: comb(n,k) if 0 <= k <= n else 0
    return choose(a)*choose(b)-choose(a+1)*choose(b-1)


def _paths(norb, nelec, spin2, *, prefix_min=None):
    # Extend only prefixes that can reach the requested (N,2S) vertex.
    # Lexicographic parent/step order is also the public coefficient order.
    paths = np.empty((1, 0), dtype=np.uint8)
    left = np.array([nelec])
    spin = np.array([0])
    for remaining in reversed(range(norb)):
        electrons = left[:, None] - _OCC
        coupled = spin[:, None] + _DELTA
        reachable = np.minimum(electrons, 2 * remaining - electrons)
        valid = (coupled >= 0) & (abs(spin2 - coupled) <= reachable)
        site = norb - remaining
        if prefix_min and site in prefix_min:
            valid &= electrons <= nelec - prefix_min[site]
        parent, step = np.nonzero(valid)
        paths = np.column_stack((paths[parent], step.astype(np.uint8)))
        left, spin = electrons[parent, step], coupled[parent, step]
    return tuple(paths.view(f"V{norb}").ravel().tolist())


@lru_cache(maxsize=None)
def _adjacent(j, a, b):
    """Nonzero local changes for E(i,i+1), with spectator prefix spin j/2."""
    from pyqed.narg.qchem.su2_core import cg

    mid = j + _DELTA[a]
    end = mid + _DELTA[b]
    terms = {}
    for x in _MASKS[a]:
        for y in _MASKS[b]:
            # Evaluate a spin scalar in the highest-weight component of the
            # two-site output multiplet. Prefix and suffix are spectators.
            m = end - _M[x] - _M[y]
            ket = (cg(j, m, abs(_M[x]), _M[x], mid, m + _M[x]) *
                   cg(mid, m + _M[x], abs(_M[y]), _M[y], end, end))
            for bit in (1, 2):
                if x & bit or not y & bit:
                    continue
                xx, yy = x | bit, y ^ bit
                # Local order is left-up, left-down, right-up, right-down.
                between = (x >> 1) if bit == 1 else (y & 1)
                phase = 1 - 2 * between
                for aa in range(4):
                    if xx not in _MASKS[aa]:
                        continue
                    jj = j + _DELTA[aa]
                    for bb in range(4):
                        if yy not in _MASKS[bb] or jj < 0 or jj + _DELTA[bb] != end:
                            continue
                        bra = (cg(j, m, abs(_M[xx]), _M[xx], jj, m + _M[xx]) *
                               cg(jj, m + _M[xx], abs(_M[yy]), _M[yy], end, end))
                        key = bytes([aa, bb])
                        terms[key] = terms.get(key, 0.0) + phase * bra * ket
    return tuple((key, value) for key, value in terms.items() if value)


def _determinant_reference(mc):
    """Uncouple Shavitt paths at the stored spin projection, one orbital at a time.

    Each Clebsch–Gordan step maps a coupled prefix and an uncoupled suffix
    to the next mixed basis. Roots share the transform without constructing
    a determinant-by-CSF matrix. The input solver keeps its CSF representation.
    """
    if getattr(mc, "ci_basis", None) != "csf":
        return mc
    from pyqed.narg.qchem.su2_core import cg
    from pyqed.qchem.ci.fci import get_fci_string_basis
    from .casci import _reference_active_occupations

    n = mc.ncas
    na, nb = mc.nelecas_spin
    ms = na - nb
    spin = mc.multiplicity - 1
    if abs(ms) > spin or (spin-ms) % 2:
        raise ValueError("CSF determinant expansion requires a compatible spin projection")
    paths = np.frombuffer(b"".join(mc.csf_paths), dtype=np.uint8).reshape(-1, n)
    amplitudes = np.asarray(mc.ci).T
    max_j = min(na + nb, 2*n - na - nb)
    weights = np.zeros((2, 2, max_j+1, 2*max_j+1))
    for step, delta in enumerate((1, -1)):
        for zidx, z in enumerate((1, -1)):
            for j in range(max_j+1):
                for m in range(-j, j+1, 2):
                    end_m = m+z
                    if abs(end_m) <= max_j:
                        weights[step, zidx, j, end_m+max_j] = cg(j, m, 1, z, j+delta, end_m)

    key_type = np.dtype(f"V{n}")
    for site in reversed(range(n)):
        step = paths[:, site]
        closed = (step == 0) | (step == 3)
        labels, terms = [paths[closed]], [amplitudes[closed]]
        singles = np.flatnonzero(~closed)
        if not singles.size:
            continue
        local = step[singles] - 1
        j = np.asarray(_DELTA, dtype=np.int8)[paths[singles, :site]].sum(axis=1)
        m = ms - np.asarray(_M, dtype=np.int8)[paths[singles, site+1:]].sum(axis=1)
        for zidx in range(2):
            weight = weights[local, zidx, j, m+max_j]
            keep = weight != 0
            source = singles[keep]
            rows = paths[source]
            rows[:, site] = zidx+1
            labels.append(rows)
            terms.append(amplitudes[source] * weight[keep, None])
        keys = np.concatenate(labels).view(key_type).ravel()
        order = np.argsort(keys, kind="stable")
        keys = keys[order]
        starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1])+1]
        paths = keys[starts].view(np.uint8).reshape(-1, n)
        amplitudes = np.add.reduceat(np.concatenate(terms)[order], starts, axis=0)

    binary = get_fci_string_basis(_reference_active_occupations((na, nb), n))
    alpha, beta = paths & 1, paths >> 1

    def addresses(strings, basis):
        keys = basis.view(key_type).ravel()
        order = np.argsort(keys)
        return order[np.searchsorted(keys[order], strings.view(key_type).ravel())]

    rows = addresses(alpha, binary.alpha_occ)*binary.nbeta + addresses(beta, binary.beta_occ)
    # Move each alpha creation operator to the left of all earlier betas.
    beta_parity = np.zeros(len(rows), dtype=np.int8)
    phase = np.ones(len(rows), dtype=np.int8)
    for a, b in zip(alpha.T, beta.T):
        phase *= 1 - 2*(a.astype(np.int8) & beta_parity)
        beta_parity ^= b.astype(np.int8)
    ci = np.zeros((amplitudes.shape[1], len(binary)), dtype=amplitudes.dtype)
    ci[:, rows] = amplitudes.T * phase
    from .casci import CASCIFrame
    if isinstance(mc, CASCIFrame):
        from dataclasses import replace
        return replace(mc, binary=binary, ci=tuple(ci), csf_paths=None)
    view = copy(mc)
    view.binary, view.ci = binary, ci
    view.csf_paths = view._csf_hamiltonian = None
    view.solver_backend = "csf_expansion"
    view._property_operator_cache = {}
    return view


@lru_cache(maxsize=None)
def _rotation_block(j, pair):
    """Paths with the same spectator spins and two-site electron number."""
    a, b = pair
    pairs = [bytes((i, k)) for i in range(4) for k in range(4)
             if _OCC[i] + _OCC[k] == _OCC[a] + _OCC[b]
             and j + _DELTA[i] >= 0 and _DELTA[i] + _DELTA[k] == _DELTA[a] + _DELTA[b]]
    if pair != pairs[0] or len(pairs) == 1:
        return None
    e = np.zeros((len(pairs), len(pairs)))
    for col, (i, k) in enumerate(pairs):
        for dest, w in _adjacent(j, i, k):
            e[pairs.index(dest), col] = w
    return pairs, e.T - e


@njit(cache=True, nogil=True)
def _vertex_groups(steps, p, vertex, order):
    """Stable counting sort by the prefix (N,2S) vertex and the two local steps."""
    stride = steps.shape[1] + 1
    counts = np.zeros(16 * (vertex.max() + 1), dtype=np.intp)
    for i in range(len(vertex)):
        label = 16 * vertex[i] + 4 * steps[i, p] + steps[i, p + 1]
        counts[label] += 1
    labels = np.flatnonzero(counts)
    ends = np.cumsum(counts)
    cursor = ends - counts
    for i in range(len(vertex)):
        step = steps[i, p]
        label = 16 * vertex[i] + 4 * step + steps[i, p + 1]
        order[cursor[label]] = i
        cursor[label] += 1
        vertex[i] += _DELTA[step] + stride * _OCC[step]
    return labels, ends[labels]


def _adjacent_generators(paths, norb, *, rotation_blocks=None, cuts=(), rotations_only=False):
    """Build raising generators on ordered paths closed under moves to earlier sites."""
    dimension = len(paths)
    steps = np.frombuffer(b"".join(paths), dtype=np.uint8).reshape(dimension, norb)
    occ = np.asarray(_OCC, dtype=np.uint8)[steps]
    vertex = np.zeros(dimension, dtype=np.intp)
    index_dtype = np.int32 if dimension < 2**31 else np.int64
    order = np.empty(dimension, dtype=index_dtype)

    def address(path):
        row = bisect_left(paths, path)
        if row == dimension or paths[row] != path:
            raise ValueError("CSF generator leaves the supplied ordered path sector")
        return row

    nearest = []
    for p in range(norb - 1):
        # Lexicographic ranks of two paths separated by a local replacement
        # differ by the same offset for every common suffix. The offset depends
        # only on the prefix (N,2S) vertex and the two steps at p,p+1.
        labels, ends = _vertex_groups(steps, p, vertex, order)
        rows, cols, values = [], [], []
        blocks = {}
        start = 0
        for label, end in zip(labels, ends):
            group = order[start:end]
            start = end
            col = group[0]
            path = paths[col]
            j = int(label // 16 % (norb + 1))
            if rotation_blocks is not None and p+1 not in cuts:
                pair = path[p:p+2]
                block = _rotation_block(j, pair)
                if block is not None:
                    pairs, g = block
                    offsets = [address(path[:p] + dest + path[p+2:]) - col for dest in pairs]
                    groups_for_block = blocks.setdefault((j, pair), (g, []))[1]
                    groups_for_block.append((group[:, None] + offsets).astype(index_dtype))
            if rotations_only:
                continue
            for pair, weight in _adjacent(j, path[p], path[p + 1]):
                row = address(path[:p] + pair + path[p+2:])
                rows.append(group + (row - col))
                cols.append(group)
                values.append(np.full(len(group), weight))
        if not rotations_only:
            shape = (dimension, dimension)
            if rows:
                op = sparse.csr_matrix((np.concatenate(values),
                                        (np.concatenate(rows), np.concatenate(cols))), shape=shape)
            else:
                op = sparse.csr_matrix(shape)
            nearest.append(op)
        if rotation_blocks is not None:
            rotation_blocks.append([(g, np.concatenate(ids)) for g, ids in blocks.values()])

    return occ, nearest


def _forward_generators(nearest, p):
    from .direct_ci import _cpp_attr
    commutator = _cpp_attr("generator_commutator")
    for q in range(p+1, len(nearest)+1):
        if q == p+1:
            forward = nearest[p]
        else:
            # [E(p,q-1), E(q-1,q)] = E(p,q) in the complete spin irrep.
            right = nearest[q-1]
            if (commutator is not None and forward.nnz + right.nnz <= 65536
                    and forward.indptr.dtype == right.indptr.dtype == np.int32):
                arrays = commutator((forward.indptr, forward.indices, forward.data),
                                    (right.indptr, right.indices, right.data))
                forward = sparse.csr_matrix(arrays, shape=right.shape)
            else:
                forward = forward @ right - right @ forward
        yield q, forward


def directed_operators(occ, nearest, p):
    """Ordered E(p,q) operators (including the reverse orientation)."""
    yield (p, p), sparse.diags(occ[:, p], format="csr", dtype=float)
    for q, forward in _forward_generators(nearest, p):
        yield (p, q), forward
        yield (q, p), forward.T.tocsr()


@lru_cache(maxsize=1)
def density_operators(paths, n):
    """Share the integral-independent density generators for the most recent CSF basis."""
    occ, nearest = _adjacent_generators(paths, n)
    operators = dict(item for p in range(n) for item in directed_operators(occ, nearest, p))
    return tuple(operators[p, q] for p in range(n) for q in range(n))


@njit(cache=True, nogil=True)
def _apply_csr_rows(ptr, cols, values, ci, start, out):
    """Apply consecutive generator rows without copying a sparse submatrix."""
    for row in range(len(out)):
        total = 0.0
        for k in range(ptr[start+row], ptr[start+row+1]):
            total += values[k] * ci[cols[k]]
        out[row] = total


def project_pair_factors(operators, one, factors, states, *, block_bytes=4 << 20):
    """Project a spin-free Hamiltonian into columns of full-CAS CSF states.

    Combine the spin generators of Dobrautz et al. (2019),
    doi:10.1063/1.5108908, with Coulomb factors as in Beebe and Linderberg
    (1977), doi:10.1002/qua.560120408. This adaptation forms Gram matrices
    of one-body images, exact for the supplied Hermitian factors with
    (pq|rs) = sum_P L[P,p,q] L[P,r,s]. No scalar term or density tensor.
    Pass density_operators(paths, n) in the same order as the states.
    block_bytes targets the image panels, with at least one CSF row.
    """
    one, factors, states = map(np.asarray, (one, factors, states))
    if (one.ndim != 2 or one.shape[0] != one.shape[1] or not len(one)
            or factors.ndim != 3 or factors.shape[1:] != one.shape
            or len(operators) != one.size or states.ndim != 2 or not states.shape[1]
            or len(states) != operators[0].shape[1] or block_bytes <= 0):
        raise ValueError("Expected square one-body matrix, (P,n,n) factors and CSF columns")
    if (not np.isfinite(one).all() or not np.isfinite(factors).all()
            or not np.allclose(one, one.T.conj(), atol=1e-11, rtol=1e-11)
            or not np.allclose(factors, factors.swapaxes(1, 2).conj(), atol=1e-11, rtol=1e-11)):
        raise ValueError("Expected finite Hermitian one-body matrix and pair factors")
    # E_pq E_rs = e_pqrs + delta_qr E_ps. Remove the extra one-body term.
    effective = one - .5*np.einsum("Ppq,Pqs->ps", factors, factors)
    dtype = np.result_type(one, factors, states, float)
    dim, k = states.shape
    pairs = one.size
    rank = max(1, min(len(factors), pairs))
    width = min(dim, max(1, block_bytes // ((pairs+2*rank+2)*k*dtype.itemsize)))
    images = np.empty((pairs, width*k), dtype=dtype)
    out = np.zeros((k, k), dtype=dtype)
    for start in range(0, dim, width):
        stop = min(start+width, dim)
        y = images[:, :(stop-start)*k]
        for i, op in enumerate(operators):
            rows = op if width == dim else op[start:stop]
            y[i] = (rows @ states).ravel()
        out += states[start:stop].conj().T @ (effective.ravel() @ y).reshape(-1, k)
        for a in range(0, len(factors), rank):
            l = factors[a:a+rank].reshape(-1, pairs)
            z = (l @ y).reshape(-1, k)
            out += .5*(z.conj().T @ z)
    return out


def transition_rdms(operators, n, bra, ket, rank, *, block_bytes=32 << 20):
    """Spin-free active transition densities on a fixed total-spin graph.

    Sum over intermediate CSFs in panels. The memory target covers the
    generator-image panels, excluding the returned orbital density tensors.
    """
    dtype = np.result_type(bra, ket, float)
    if rank == 1:
        one = [np.vdot(bra, op @ ket) for op in operators]
        return np.asarray(one).reshape(n, n), None
    if rank != 2:
        raise ValueError("Transition density rank must be 1 or 2")

    pairs = len(operators)
    same = bra is ket
    # Complex conjugation can need a further panel in the Gram product.
    panels = 1 + int(not same) + int(np.issubdtype(dtype, np.complexfloating))
    width = min(len(ket), max(1, block_bytes // (pairs * dtype.itemsize * panels)))
    right = np.empty((pairs, width), dtype=dtype)
    left = right if same else np.empty_like(right)
    one = np.zeros(pairs, dtype=dtype)
    gram = np.zeros((pairs, pairs), dtype=dtype)
    for start in range(0, len(ket), width):
        stop = min(start + width, len(ket))
        a, b = left[:, :stop-start], right[:, :stop-start]
        for k, op in enumerate(operators):
            _apply_csr_rows(op.indptr, op.indices, op.data, ket, start, b[k])
            if not same:
                _apply_csr_rows(op.indptr, op.indices, op.data, bra, start, a[k])
        one += b @ bra[start:stop].conj()
        gram += a.conj() @ b.T
    return _normal_order_rdms(one, gram, n)


def _normal_order_rdms(one, gram, n):
    one = one.reshape(n, n)
    two = gram.reshape(n, n, n, n).swapaxes(0, 1)
    # E(p,q) E(r,s) = e(p,q,r,s) + delta(q,r) E(p,s).
    for q in range(n):
        two[:, q, q, :] -= one
    return one, two


def two_electron_pairs(paths, n, roots):
    """Spin-adapted spatial amplitudes scaled to squared norm two per unit root.

    A doubly occupied Shavitt path contributes sqrt(2) on the diagonal.
    Two open shells have symmetric singlet or antisymmetric triplet amplitudes.
    """
    if not paths or sum(_OCC[i] for i in paths[0]) != 2:
        return None
    steps = np.frombuffer(b"".join(paths), dtype=np.uint8).reshape(len(paths), n)
    p = (steps != 0).argmax(axis=1)
    q = n-1-(steps[:, ::-1] != 0).argmax(axis=1)
    sign = np.where(steps[np.arange(len(paths)), q] == 1, -1., 1.)
    pairs = []
    for root in roots:
        amplitude = np.zeros((n, n), dtype=np.result_type(root, float))
        amplitude[p, q] = root
        amplitude[q, p] = sign * root
        amplitude.flat[::n+1] *= np.sqrt(2.)
        pairs.append(amplitude)
    return pairs


def symmetric_images(operators, n, root, p, q):
    """Apply (E_pq + E_qp)/2 once per unordered pair for a real CSF root."""
    images = np.empty((len(p), len(root)), dtype=np.result_type(root, float))
    tmp = np.empty(len(root), dtype=images.dtype)
    for i, j, row in zip(p, q, images):
        op = operators[i*n+j]
        _apply_csr_rows(op.indptr, op.indices, op.data, root, 0, row)
        if i != j:
            op = operators[j*n+i]
            _apply_csr_rows(op.indptr, op.indices, op.data, root, 0, tmp)
            row += tmp
            row *= .5
    return images


def weighted_rdms(paths, n, ci, weights, *, block_bytes=32 << 20):
    """Contract weighted root panels through each spin-free generator."""
    weights = np.asarray(weights, dtype=float)
    if not np.all(np.isfinite(weights)):
        raise ValueError("CSF density weights must be finite")
    ci = np.asarray(ci)
    dtype = np.result_type(ci, float)
    nonzero = np.flatnonzero(weights)
    if not nonzero.size:
        return np.zeros((n, n), dtype=dtype), np.zeros((n,)*4, dtype=dtype)
    amplitudes = two_electron_pairs(paths, n, (ci[i] for i in nonzero))
    if amplitudes is not None:
        one = np.zeros((n, n), dtype=dtype)
        two = np.zeros((n,)*4, dtype=dtype)
        for i, a in zip(nonzero, amplitudes):
            bra = weights[i] * a.conj()
            one += bra @ a.T
            if i == nonzero[0]:
                np.einsum('pr,qs->pqrs', bra, a, out=two)
            else:
                two += np.einsum('pr,qs->pqrs', bra, a)
        return one, two
    operators = density_operators(paths, n)
    if nonzero.size == 1:
        i = nonzero[0]
        c = ci[i]
        one, two = transition_rdms(operators, n, c, c, 2, block_bytes=block_bytes)
        if weights[i] != 1:
            one *= weights[i]
            two *= weights[i]
        return one, two
    pairs, dim = len(operators), ci.shape[1]
    one = np.zeros(pairs, dtype=dtype)
    gram = np.zeros((pairs, pairs), dtype=dtype)
    # Equal signs share one Gram product, including signed response weights.
    for sign in (1, -1):
        selected = np.flatnonzero(sign*weights > 0)
        for offset in range(0, len(selected), 8):
            roots = selected[offset:offset+8]
            c = np.ascontiguousarray(ci[roots].T * np.sqrt(sign*weights[roots]))
            width = max(1, block_bytes // ((pairs+1)*len(roots)*dtype.itemsize*
                                            (1+int(np.iscomplexobj(c)))))
            for start in range(0, dim, width):
                stop = min(start+width, dim)
                image = np.empty((pairs, (stop-start)*len(roots)), dtype=dtype)
                for k, op in enumerate(operators):
                    rows = op if stop-start == dim else op[start:stop]
                    image[k] = (rows @ c).ravel()
                one += sign * (image @ c[start:stop].conj().ravel())
                gram += sign * (image.conj() @ image.T)
    return _normal_order_rdms(one, gram, n)


def _path_offsets(n, ne, spin):
    """Lexicographic address increments for each reachable prefix and step."""
    offsets = np.zeros((n, ne+1, n+1, 4), dtype=np.int64)
    counts = np.zeros((ne+1, n+1), dtype=np.int64)
    counts[ne, spin] = 1
    for p in reversed(range(n)):
        total = np.zeros_like(counts)
        for a, (occupation, delta) in enumerate(zip(_OCC, _DELTA)):
            offsets[p, :, :, a] = total
            src = slice(max(0, -delta), min(n+1, n+1-delta))
            dest = slice(max(0, delta), min(n+1, n+1+delta))
            total[:ne+1-occupation, src] += counts[occupation:, dest]
        counts = total
    return offsets


@lru_cache(maxsize=1)
def _incoming_steps(max_spin):
    """Local ket replacements for each bra pair and entering doubled spin."""
    rules = {}
    for j in range(max_spin + 1):
        for a in range(4):
            for b in range(4):
                if min(j + _DELTA[a], j + _DELTA[a] + _DELTA[b]) < 0:
                    continue
                for (x, y), weight in _adjacent(j, a, b):
                    rules.setdefault((j, 4*x+y), []).append((4*a+b, weight))
    shape = (max_spin+1, 16, max(map(len, rules.values()), default=0))
    pairs = np.zeros(shape, dtype=np.uint8)
    weights = np.zeros(shape)
    for key, changes in rules.items():
        for k, (pair, weight) in enumerate(changes):
            pairs[key + (k,)] = pair
            weights[key + (k,)] = weight
    return pairs, weights


def _generators(paths, norb, pool, *, sector=None):
    """Packed Hermitian E(p,q)+E(q,p), with E(p,p) on the diagonal."""
    from .direct_ci import _cpp_attr
    build_links = _cpp_attr("csf_adjacent_links")
    # For very sparse spin sectors the prefix-rank table can exceed the path
    # data itself (in particular at maximal spin). Use address lookup there.
    use_ranks = (sector is not None and build_links is not None and len(paths) < 2**31
                 and (sector[0]+1)*(norb+1) <= 8*len(paths))
    if not use_ranks:
        occ, nearest = _adjacent_generators(paths, norb)
    else:
        ne, spin = sector
        steps = np.frombuffer(b"".join(paths), dtype=np.uint8).reshape(-1, norb)
        occ = np.asarray(_OCC, dtype=np.uint8)[steps]
        arrays = build_links(steps, _path_offsets(norb, ne, spin),
                             *_incoming_steps(min(ne, 2*norb-ne)))
        nearest = [sparse.csr_matrix(link, shape=(len(paths), len(paths))) for link in arrays]

    def from_orbital(p):
        return [sparse.diags(occ[:, p], format="csr", dtype=float),
                *(op + op.T for q,op in _forward_generators(nearest,p))]

    groups = map(from_orbital, range(norb)) if pool is None else pool.map(from_orbital, range(norb))
    return occ, [op for group in groups for op in group]


def _tile_workers(dim, pairs, workers):
    # Each intermediate CSF contracts a pairs-by-pairs integral matrix.
    return min(workers, max(1, dim * pairs**2 // (128 << 10)))


def _build_graph(norb, nelec, spin2, workers):
    """Build the integral-independent generators for one spin sector."""
    from .direct_ci import _cpp_attr

    paths = _paths(norb, nelec, spin2)
    dim = len(paths)
    p, q = np.triu_indices(norb)
    count = min(workers, dim, (dim * len(p) + 65535) // 65536)
    cuts = np.linspace(0, dim, count + 1, dtype=int)
    pool = ThreadPoolExecutor(max_workers=count) if count > 1 else nullcontext(None)
    with pool as executor:
        occ, generators = _generators(paths, norb, executor, sector=(nelec, spin2))
        off = np.flatnonzero(p != q).astype(np.int32)
        pack = _cpp_attr("csf_pack_tiles")
        if (pack is not None and _cpp_attr("csf_sigma_tile") is not None
                and all(op.indptr.dtype == np.int32 for op in generators)):
            buffers = [(op.indptr, op.indices, op.data) for op in generators]
            width = 128
            tile_workers = _tile_workers(dim, len(p), workers) if count == 1 else 1
            if dim > width and tile_workers > 1:
                # Give each worker several tiles; keep the BLAS panels aligned.
                width = min(width, 16 * ((dim + 64*tile_workers - 1) // (64*tile_workers)))

            def partition(i):
                return pack(buffers, int(cuts[i]), int(cuts[i+1]), width, off)

            actions = map if executor is None else executor.map
            blocks, parts = zip(*actions(partition, range(count)))
            norms = parts[0] if count == 1 else np.concatenate(parts, axis=1)
            return paths, occ, norms, blocks
        elif count == 1:
            blocks = [sparse.vstack(generators, format="csr")]
        else:
            blocks = [sparse.vstack([op[a:b] for op in generators], format="csr")
                      for a, b in zip(cuts[:-1], cuts[1:])]
    norms = np.empty((len(off), dim))
    for i, k in enumerate(off):
        op = generators[k]
        norms[i] = np.bincount(op.indices, weights=np.square(op.data), minlength=dim)
    return paths, occ, norms, blocks


_graph = lru_cache(maxsize=1)(_build_graph)


@lru_cache(maxsize=1)
def _frontier_graph():
    # Keep the twenty model CSFs separate from the full-sector graph cache.
    return _build_graph(4, 4, 0, 1)


class _Hamiltonian:
    def __init__(self, eri, blocks, workers):
        from .direct_ci import _cpp_attr
        self.tile_action = _cpp_attr("csf_sigma_tile")
        self.eri = np.ascontiguousarray(eri)
        self.blocks = blocks
        # Larger graphs are already partitioned across the outer worker pool.
        self.tile_workers = 1
        if len(blocks) == 1 and isinstance(blocks[0], tuple):
            self.tile_workers = min(workers, len(blocks[0][0]) - 1)
        # Budget both real generator-image panels across the active workers.
        rows = sum(len(eri) * b[-1] if isinstance(b, tuple) else b.shape[0] for b in blocks)
        self.block_columns = max(1, (32 << 20) // (2 * rows * self.tile_workers * self.eri.itemsize))

    @staticmethod
    def integral_matrix(h, eri, nelec, occ, norms):
        p, q = np.triu_indices(len(h))
        effective_h = h - 0.5 * np.einsum("pqqs->ps", eri)
        pair_eri = 0.5 * eri[p[:, None], q[:, None], p, q]
        coulomb = np.einsum("pprr->pr", eri)
        diag = occ @ effective_h.diagonal() + 0.5 * np.sum((occ @ coulomb) * occ, axis=1)
        diag += pair_eri.diagonal()[p != q] @ norms
        # Sum_p E_pp is N times the identity. Fold the one-body operator into
        # the two generator applications without changing the preconditioner.
        if nelec:
            shift = effective_h[p, q] / (2 * nelec)
            pair_eri[p == q, :] += shift
            pair_eri[:, p == q] += shift[:, None]
        return pair_eri, diag

    @classmethod
    def from_integrals(cls, h, eri, nelec, occ, norms, blocks, workers):
        pair_eri, diag = cls.integral_matrix(h, eri, nelec, occ, norms)
        operator = cls(pair_eri, blocks, _tile_workers(len(occ), len(pair_eri), workers))
        operator.diagonal = diag
        return operator

    def model_generators(self, ci):
        """Project the packed Hermitian one-body generators onto real model roots."""
        dim, nroots = ci.shape
        pairs = len(self.eri)
        model = np.zeros((pairs, nroots, nroots))
        cuts = np.linspace(0, dim, len(self.blocks)+1, dtype=int)
        for block, start, stop in zip(self.blocks, cuts[:-1], cuts[1:]):
            if not isinstance(block, tuple):
                for ket in range(nroots):
                    action = (block @ ci[:, ket]).reshape(pairs, stop-start)
                    model[:, :, ket] += action @ ci[start:stop]
                continue
            offsets, slots, cols, weights, width = block
            for a, b in zip(offsets[:-1], offsets[1:]):
                bra = ci[start:min(start+width, stop)]
                for ket in range(nroots):
                    action = np.bincount(slots[a:b], weights=weights[a:b]*ci[cols[a:b], ket],
                                         minlength=pairs*width).reshape(pairs, width)
                    model[:, :, ket] += action[:, :len(bra)] @ bra
                start += width
        return .5 * (model + model.transpose(0, 2, 1))

    def apply(self, c, executor=None, workspaces=None):
        if c.ndim == 2 and c.shape[1] > self.block_columns:
            sigma = np.empty(c.shape, dtype=np.result_type(c, self.eri))
            for start in range(0, c.shape[1], self.block_columns):
                cols = slice(start, start + self.block_columns)
                sigma[:, cols] = self.apply(c[:, cols], executor, workspaces)
            return sigma

        def contract(block):
            if isinstance(block, tuple):
                offsets, slots, cols, weights, width = block
                def apply_real(v):
                    args = (offsets, slots, cols, weights, self.eri, v, width, self.tile_workers)
                    if workspaces is None:
                        return self.tile_action(*args)
                    return self.tile_action(*args, workspaces[id(block)])
                if np.iscomplexobj(c):
                    return apply_real(c.real) + 1j * apply_real(c.imag)
                return apply_real(c)
            images = block @ c
            contracted = self.eri @ images.reshape(len(self.eri), -1)
            return block.T @ contracted.reshape(images.shape)

        if len(self.blocks) == 1:
            return contract(self.blocks[0])
        actions = map if executor is None else executor.map
        return sum(actions(contract, self.blocks))


def _path_irreps(occ, orbital_ids, table):
    # Doubly occupied orbitals are totally symmetric in real scalar irreps.
    labels = np.zeros(len(occ), dtype=int)
    for p, irrep in enumerate(orbital_ids):
        singly = occ[:, p] == 1
        labels[singly] = table[labels[singly], irrep]
    return labels


class _FullSpinHamiltonian:
    """Build unrestricted links only when a property needs the full spin space."""
    def __init__(self, h, eri, nelec, spin, workers):
        self.h, self.eri = h.copy(), eri.copy()
        self.nelec, self.spin, self.workers = nelec, spin, workers

    @cached_property
    def operator(self):
        _, occ, norms, blocks = _graph(len(self.h), self.nelec, self.spin, self.workers)
        return _Hamiltonian.from_integrals(self.h, self.eri, self.nelec, occ, norms,
                                           blocks, self.workers)

    @property
    def diagonal(self):
        return self.operator.diagonal

    def apply(self, c):
        return self.operator.apply(c)

    def model_generators(self, ci):
        return self.operator.model_generators(ci)


def _direct_matrix(groups, integrals, dimension):
    """Assemble connected CSF matrix elements by summing over intermediate paths."""
    matrix = np.zeros((dimension, dimension))
    for pairs, generators in groups:
        nrows = generators.shape[0] // len(pairs)
        coo = generators.tocoo()
        if not coo.nnz:
            continue
        pair, row = np.divmod(coo.row, nrows)
        order = np.argsort(row, kind="stable")
        v = integrals[np.ix_(pairs, pairs)]
        for entries in np.split(order, np.flatnonzero(np.diff(row[order])) + 1):
            neighbors, col = np.unique(coo.col[entries], return_inverse=True)
            image = np.zeros((len(pairs), len(neighbors)))
            image[pair[entries], col] = coo.data[entries]
            matrix[np.ix_(neighbors, neighbors)] += image.T @ (v @ image)
    return matrix


def _symmetry_target(mc, wfnsym):
    from pyqed.qchem.symmetry import build_active_space_symmetry, irrep_product_table
    symmetry = getattr(mc.mol, "symmetry_info", None)
    if symmetry is None:
        raise ValueError("CSF symmetry targeting requires finite Abelian molecular symmetry metadata")
    table = irrep_product_table(symmetry.group)
    info = mc._set_symmetry_metadata(build_active_space_symmetry(
        mc.mf, mc.ncore, mc.ncas, mo_coeff=mc.mo_coeff))
    target = info.group.irrep_id(wfnsym) if isinstance(wfnsym, str) else index(wfnsym)
    if not 0 <= target < len(table) or any(i < 0 or i >= len(table) for i in info.orbital_ids):
        raise ValueError("Unresolved orbital or wavefunction irrep")
    return info, target, table


def _frontier_guess(h, eri, paths, nelec, anchor, guess, selected=None):
    """Embed the CAS(4,4) ground state with doubly occupied and empty spectators."""
    start = nelec//2 - 2
    end = start + 4
    if start < 0 or end > len(h):
        return
    core = slice(0, start)
    active = slice(start, end)
    prefix, suffix = bytes([3])*start, bytes(len(h)-end)
    anchor_path = paths[anchor if selected is None else selected[anchor]]
    if not anchor_path.startswith(prefix) or not anchor_path.endswith(suffix):
        return
    model_h = (h[active, active] + 2*np.einsum("abii->ab", eri[active,active,core,core])
               - np.einsum("aiib->ab", eri[active,core,core,active]))
    model_paths, occ, norms, blocks = _frontier_graph()
    model = _Hamiltonian.from_integrals(model_h, eri[active,active,active,active],
                                        4, occ, norms, blocks, 1)
    matrix = model.apply(np.eye(len(model_paths)))
    addresses = [bisect_left(paths, prefix + p + suffix) for p in model_paths]
    if selected is not None:
        # Closed-shell spectators carry the identity irrep. Keep exactly the
        # frontier paths present in the full target, including excited irreps.
        ranks = np.searchsorted(selected, addresses)
        keep = np.flatnonzero(selected[np.minimum(ranks, len(selected)-1)] == addresses)
        addresses = ranks[keep].tolist()
        matrix = matrix[np.ix_(keep, keep)]
    _, vectors = np.linalg.eigh(matrix)
    root = vectors[:, 0]
    if root[addresses.index(anchor)] < 0:
        root = -root
    guess *= .01
    guess[addresses] += root


def _recycle_correction(action, guess, cache, sector):
    """Carry a Davidson expansion direction across operators in one spin sector."""
    if cache.get('sector') != sector:
        cache.clear()
        cache['sector'] = sector
    previous = cache.get('direction')
    if previous is not None:
        root = guess[:, 0]
        norm = np.linalg.norm(root)
        if norm > 0:
            root = root / norm
            extra = previous - root * np.vdot(root, previous)
            size = np.linalg.norm(extra)
            if size > 1e-8:
                guess = np.column_stack((root, extra / size))

    calls = 0
    def apply(block):
        nonlocal calls
        result = action(block)
        # The compiled solver applies H to the guess block, then to its
        # first independent preconditioned correction.
        if calls == 1:
            cache['direction'] = block.reshape(len(guess), -1)[:, 0].copy()
        calls += 1
        return result
    return apply, guess


def with_integrals(mc, h, eri):
    """Reuse the spin graph for a trial or derivative Hamiltonian."""
    workers = resolve_workers(mc.direct_ci_workers)
    _, occ, norms, blocks = _graph(mc.ncas, mc.nelecas_total, mc.multiplicity-1, workers)
    operator = copy(mc)
    operator._csf_hamiltonian = _Hamiltonian.from_integrals(
        h, eri, mc.nelecas_total, occ, norms, blocks, workers)
    return operator


def solve(mc, nstates, mo_coeff, ci0, use_cholesky, wfnsym, solvent_response=None, csf_action="factorized"):
    """Direct fixed-spin CASCI adaptation of Dobrautz et al., JCP 151, 094104
    (2019), doi:10.1063/1.5108908. Full real restricted CAS, fixed total spin.
    """
    from .casci import _resolve_use_cholesky, _slice_active_orbitals
    from .direct_ci import davidson_lowest, transform_active_space_spatial_integrals

    mc.converged = False
    mc.state_irreps = mc.wfnsym = None
    mc.solver_backend = mc.e_core = mc.nstates = None
    mc.direct_ci_diagnostics = {}
    mc.e_tot = mc.ci = mc.csf_paths = mc._csf_hamiltonian = None
    if csf_action not in {"direct", "factorized"}:
        raise ValueError("csf_action must be direct or factorized")
    if hasattr(mc, "ras_spaces") or mc.spin_purification:
        raise NotImplementedError("CSF iteration supports a full CAS without spin penalties")
    if solvent_response is not None and str(solvent_response).lower() not in {"none", "false"}:
        raise NotImplementedError("CSF iteration does not support solvent response")
    if mc.multiplicity is None:
        raise ValueError("Specify multiplicity=2*S+1 for method='csf'")
    nelec = mc.nelecas_total
    spin2 = mc.multiplicity - 1
    if mc.ncas < 1 or spin2 > min(nelec, 2*mc.ncas-nelec) or (nelec-spin2) % 2:
        raise ValueError("Incompatible orbital count, electron count and multiplicity")
    mo = np.asarray(mc.mf.mo_coeff if mo_coeff is None else mo_coeff)
    if mo.ndim != 2 or np.iscomplexobj(mo):
        raise NotImplementedError("CSF iteration requires real restricted spatial orbitals")
    if mc.ncore + mc.ncas > mo.shape[1]:
        raise ValueError("Active space exceeds the available orbitals")

    dim = _dimension(mc.ncas, nelec, spin2)
    if wfnsym is None and csf_action == "direct" and dim > _DIRECT_LIMIT:
        raise ValueError(f"Direct CSF matrix assembly supports at most {_DIRECT_LIMIT} target paths")
    nstates = index(nstates)
    if not 1 <= nstates <= dim:
        raise ValueError(f"Requested {nstates} roots from a sector of dimension {dim}")
    if ci0 is not None:
        rows = np.atleast_2d(ci0)
        if rows.ndim != 2 or not len(rows) or rows.shape[1] != dim:
            raise ValueError("ci0 must contain one CSF vector per row")
        if not np.all(np.isfinite(rows)):
            raise ValueError("Nonfinite coefficients in CSF initial guess")
        ci0 = rows[:nstates].T
    if abs(mc.nelecas_spin[0]-mc.nelecas_spin[1]) > spin2:
        raise ValueError("Active alpha/beta occupations are incompatible with the CSF multiplicity")

    mc._clear_symmetry_metadata()
    mc.binary = mc._direct_solver = mc.spin_string_connectivity = mc.SC1 = mc.SC2 = None
    mc._property_operator_cache.clear()
    mc.mo_coeff = mo
    mc.mo_core, mc.mo_cas = _slice_active_orbitals(mo, mc.ncore, mc.ncas)
    mc.use_cholesky = _resolve_use_cholesky(mc.mf, use_cholesky)
    h, eri, core = transform_active_space_spatial_integrals(mc.mf, mo, mc.ncas, mc.ncore, mc.use_cholesky)
    if np.iscomplexobj(h) or np.iscomplexobj(eri):
        raise NotImplementedError("CSF iteration requires real spin-free molecular integrals")
    workers = resolve_workers(mc.direct_ci_workers)
    blocks = ()
    selected = None
    groups = None
    sector_counts = {}
    direct = None
    if wfnsym is not None:
        info, target, table = _symmetry_target(mc, wfnsym)
        ids = np.asarray(info.orbital_ids)
        products = table[ids[:, None], ids]
        forbidden = products[:, :, None, None] != products
        if (np.max(np.abs(h[products != 0]), initial=0) > 1e-8
                or np.max(np.abs(eri[forbidden]), initial=0) > 1e-8):
            raise ValueError("Hamiltonian integrals break the requested orbital symmetry")
        mc.wfnsym = info.group.irrep_names[target]
    elif csf_action == "direct":
        ids, table, target = (0,)*mc.ncas, ((0,),), 0
    if wfnsym is not None or csf_action == "direct":
        from .csf_sector import sector_graph
        paths, addresses, occ, norms, groups, counts = sector_graph(
            mc.ncas, nelec, spin2, workers, tuple(ids), tuple(map(tuple, table)), target,
            tiles=csf_action != "direct")
        pair_eri, diag = _Hamiltonian.integral_matrix(h, eri, nelec, occ, norms)
        hamiltonian = _FullSpinHamiltonian(h, eri, nelec, spin2, workers)
        if wfnsym is not None:
            selected = addresses
            sector_counts = dict(zip(info.group.irrep_names, counts))
            dim = len(selected)
            if nstates > dim:
                raise ValueError(f"Requested {nstates} roots from a sector of dimension {dim}")
            if ci0 is not None:
                ci0 = ci0[selected]
                ci0 = ci0[:, np.linalg.norm(ci0, axis=0) > 1e-12]
                if not ci0.shape[1]:
                    ci0 = None
    else:
        paths, occ, norms, blocks = _graph(mc.ncas, nelec, spin2, workers)
        hamiltonian = _Hamiltonian.from_integrals(h, eri, nelec, occ, norms, blocks, workers)
        pair_eri, diag = hamiltonian.eri, hamiltonian.diagonal
    if csf_action == "direct":
        if selected is not None and dim > _DIRECT_LIMIT:
            raise ValueError(f"Direct CSF matrix assembly supports at most {_DIRECT_LIMIT} target paths")
        direct = _direct_matrix(groups, pair_eri, dim)
    group_actions = [] if groups is None or direct is not None else [
        _Hamiltonian(pair_eri[np.ix_(pairs, pairs)], [block], 1)
        for pairs, block in groups if isinstance(block, tuple) or block.nnz]
    if ci0 is None:
        # Include every spatial symmetry block even when the lowest diagonal
        # CSFs belong to a single block.
        ci0 = np.random.default_rng(4829).normal(size=(dim, nstates)) / np.sqrt(dim)
        if nstates == 1:
            anchor = np.argmin(diag)
            ci0[anchor, 0] += 4
            # The model has only twenty paths. Amortize its diagonalization
            # before using it for an unfiltered moderate-size singlet.
            model_threshold = 256 if selected is None else 65536
            if spin2 == 0 and len(paths) >= model_threshold:
                _frontier_guess(h, eri, paths, nelec, anchor, ci0[:, 0], selected)
        else:
            ci0[np.argsort(diag)[:nstates], np.arange(nstates)] += 4
    count = len(blocks)
    if groups is not None:
        count = min(workers, len(group_actions))
    pool = ThreadPoolExecutor(max_workers=count) if count > 1 else nullcontext(None)
    from .direct_ci import _cpp_attr
    scratch = _cpp_attr("csf_tile_workspace")
    tiles = blocks if groups is None else [g.blocks[0] for g in group_actions]
    workspaces = {id(b): scratch() for b in tiles if isinstance(b, tuple)} if scratch else None
    with pool as executor:
        def action(c):
            if direct is not None:
                return direct @ c
            if groups is not None:
                mapper = map if executor is None else executor.map
                return sum(mapper(lambda group: group.apply(c, workspaces=workspaces), group_actions), np.zeros_like(c))
            return hamiltonian.apply(c, executor, workspaces)

        tol = mc.direct_ci_residual_tol if mc.direct_ci_residual_tol is not None else 1e-8
        energy_tol = getattr(mc, "tol", 0)
        compiled = False
        if mc.direct_ci_native_davidson and not energy_tol and not np.iscomplexobj(ci0):
            from pyqed.linalg.davidson_kernels import davidson_operator
            compiled = davidson_operator is not None
        if compiled:
            from pyqed.davidson import davidson
            search = getattr(mc, '_csf_search', None)
            if search is not None and nstates == 1 and dim > 1:
                spatial = (tuple(ids), tuple(map(tuple, table)), target) if selected is not None else None
                action, ci0 = _recycle_correction(action, ci0, search, (mc.ncas, nelec, spin2, spatial))
            energies, vectors, diagnostics = davidson(
                action, nstates, matmat=action, diag=diag, tolerance=tol,
                iterations=mc.direct_ci_max_cycle,
                space=mc.direct_ci_max_subspace, guess=ci0, dtype=float, backend="compiled",
                memory_limit=np.iinfo(np.intp).max)
        else:
            energies, vectors, diagnostics = davidson_lowest(
                action, diag, nroots=nstates, tol=tol, energy_tol=energy_tol or 1e-10,
                max_cycle=mc.direct_ci_max_cycle, max_subspace=mc.direct_ci_max_subspace,
                guess=ci0, matvec_block=action if nstates > 1 else None, return_info=True)
    mc.nstates = nstates
    mc._csf_hamiltonian = hamiltonian
    mc.csf_paths = paths
    mc._csf_density_sector = ((mc.ncas, nelec, spin2, tuple(ids), tuple(map(tuple, table)), target)
                              if selected is not None else None)
    if selected is None:
        mc.ci = vectors.T
    else:
        mc.ci = np.zeros((nstates, len(paths)), dtype=vectors.dtype)
        mc.ci[:, selected] = vectors.T
    diagnostics.update(csf_action=csf_action, csf_dimension=dim, csf_irrep_counts=sector_counts)
    mc.e_core, mc.e_tot = core, energies + core
    mc.target_s2 = spin2 * (spin2 + 2) / 4
    mc.solver_backend = "csf"
    if mc.wfnsym is not None:
        mc.state_irreps = (mc.wfnsym,) * nstates
    mc.direct_ci_diagnostics = diagnostics
    mc.converged = True
    return mc
