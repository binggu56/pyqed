"""One-electron links from a selected spatial irrep of a genealogical spin basis.

A creation spinor opens at the first site, propagates through spectator sites,
and closes with annihilation at the last. Local factors follow from the same
Clebsch–Gordan convention as the adjacent unitary-group generators in csf.py.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import lru_cache

import numpy as np
from numba import njit
from scipy import sparse

from pyqed.narg.qchem.su2_core import cg
from .csf import _DELTA, _M, _MASKS, _OCC, _path_irreps, _path_offsets, _paths


def _spinor_factor(site, k, b, ket_step, bra_step):
    """Reduced factor with doubled prefix spins k and b on entry to a site."""
    K, B = k + _DELTA[ket_step], b + _DELTA[bra_step]
    if min(b, K, B) < 0:
        return 0.
    change = _OCC[bra_step] - _OCC[ket_step]
    if change != (1, 0, -1)[site]:
        return 0.
    if site == 2:
        if B != K:
            return 0.
        components = (1, -1)
        scale = 1.
    else:
        if abs(B-K) != 1:
            return 0.
        # One highest-weight component determines the reduced spinor.
        component = B-K
        components = (component,)
        scale = cg(K, K, 1, component, B, B)
    value = 0.
    for component in components:
        bit = 1 if component == 1 else 2
        m = K if site == 2 else B-component
        for x in _MASKS[ket_step]:
            y = (x | bit) if site == 0 else (x & ~bit) if site == 2 else x
            if y not in _MASKS[bra_step]:
                continue
            mk, mb = m-_M[x], B-_M[y]
            ket = cg(k, mk, abs(_M[x]), _M[x], K, m)
            bra = cg(b, mb, abs(_M[y]), _M[y], B, B)
            previous = 1. if site == 0 else cg(k, mk, 1, component, b, mb)
            # Jordan-Wigner parity between endpoints, including the local
            # up-spin orbital in a down-spin creation or annihilation.
            parity = (_OCC[ket_step] if site != 2 else 0)
            if site != 1 and bit == 2:
                parity += x & 1
            value += (-1)**parity * ket * bra * previous
    return value / scale


@lru_cache(maxsize=1)
def _segment_factors(max_spin):
    factors = np.zeros((2, 3, max_spin+1, 3, 4, 4))
    for site in range(3):
        for k in range(max_spin+1):
            for diff in ((0,) if site == 0 else (-1, 1)):
                b = k+diff
                if not 0 <= b <= max_spin:
                    continue
                for a in range(4):
                    for d in range(4):
                        w = _spinor_factor(site, k, b, a, d)
                        factors[0, site, k, diff+1, a, d] = w
                        factors[1, site, b, 1-diff, d, a] = w
    return factors


@njit(cache=True, nogil=True)
def _pair_links(p, q, steps, electrons, spins, ranks, selected, row_map, offsets, factors, direction=-1, index_dtype=np.int32,
                max_links=2147483647):
    """Walk only source-sector paths and connected destination segments."""
    ncol = len(selected)
    ptr = np.zeros(ncol+1, dtype=np.int32)
    rows = np.empty(min(max(ncol, 1), max_links), dtype=index_dtype)
    values = np.empty(len(rows))
    # Depth-first traversal leaves at most three unvisited siblings per site.
    stack = np.empty((4*(q-p+1)+1, 4), dtype=np.int64)
    weights = np.empty(len(stack))
    count = 0
    for col in range(ncol):
        for reverse in range(2):
            if direction >= 0 and direction != reverse:
                continue
            if reverse == 0 and (steps[col,p] == 3 or steps[col,q] == 0):
                continue
            if reverse == 1 and (steps[col,p] == 0 or steps[col,q] == 3):
                continue
            stack[0,0], stack[0,1] = p, electrons[col,p]
            stack[0,2], stack[0,3] = spins[col,p], ranks[col,p]
            weights[0] = 1.
            top = 1
            while top:
                top -= 1
                pos, ne, spin, rank = stack[top]
                weight = weights[top]
                k = spins[col,pos]
                a = steps[col,pos]
                site = 0 if pos == p else 2 if pos == q else 1
                for d in range(4):
                    factor = factors[reverse,site,k,spin-k+1,a,d]
                    if factor == 0.:
                        continue
                    # For local excitation blocks the address is the CSF path
                    # itself, with two bits per genealogical step.
                    address = rank + ((d << (2*pos)) if row_map is None else offsets[pos,ne,spin,d])
                    if pos < q:
                        stack[top,0], stack[top,1] = pos+1, ne+_OCC[d]
                        stack[top,2], stack[top,3] = spin+_DELTA[d], address
                        weights[top] = weight*factor
                        top += 1
                    else:
                        row = address + selected[col] - ranks[col,q+1]
                        if row_map is not None:
                            row = row_map[row]
                        if count == len(rows):
                            if count >= max_links:
                                raise MemoryError("Local spin-path links exceed the workspace limit.")
                            capacity = min(2*count, max_links)
                            new_rows = np.empty(capacity, dtype=rows.dtype)
                            new_values = np.empty(capacity)
                            new_rows[:count], new_values[:count] = rows, values
                            rows, values = new_rows, new_values
                        rows[count], values[count] = row, weight*factor
                        count += 1
        ptr[col+1] = count
    return values[:count], rows[:count], ptr


def _sector_paths(n, ne, spin, ids, table_rows):
    paths = _paths(n, ne, spin)
    steps = np.frombuffer(b"".join(paths), dtype=np.uint8).reshape(len(paths), n)
    occ = np.asarray(_OCC, dtype=np.uint8)[steps]
    labels = _path_irreps(occ, ids, np.asarray(table_rows))
    return paths, steps, occ, labels


sector_paths = lru_cache(maxsize=1)(_sector_paths)


@lru_cache(maxsize=1)
def sector_graph(n, ne, spin, workers, ids, table_rows, target, *, tiles=True, singly_occupied=()):
    data = sector_paths(n, ne, spin, ids, table_rows)
    return _sector_graph(data, n, ne, spin, workers, ids, table_rows, target,
                         tiles=tiles, singly_occupied=singly_occupied)


def _sector_graph(data, n, ne, spin, workers, ids, table_rows, target, *,
                  tiles=True, singly_occupied=(), source_rows=None):
    from .direct_ci import _cpp_attr
    paths, steps, occ, labels = data
    counts = np.bincount(labels, minlength=len(table_rows))
    allowed = labels == target
    for orbital in singly_occupied:
        allowed &= occ[:, orbital] <= 1
    selected = np.flatnonzero(allowed) if source_rows is None else source_rows
    if source_rows is not None and not np.all(allowed[selected]):
        raise ValueError("Selected CSF paths violate the spatial symmetry.")
    if not len(selected):
        raise ValueError("Requested CSF symmetry sector has dimension zero")
    steps, occ = steps[selected], occ[selected]
    zeros = np.zeros(len(selected), dtype=np.int32)
    electrons = np.column_stack((zeros, np.cumsum(occ, axis=1, dtype=np.int32)))
    spins = np.column_stack((zeros, np.cumsum(np.asarray(_DELTA)[steps], axis=1, dtype=np.int32)))
    offsets = _path_offsets(n, ne, spin)
    increments = offsets[np.arange(n), electrons[:,:-1], spins[:,:-1], steps]
    ranks = np.column_stack((zeros, np.cumsum(increments, axis=1)))
    factors = _segment_factors(min(ne, 2*n-ne))
    row_map = np.empty(len(paths), dtype=np.int32)
    for label, count in enumerate(counts):
        row_map[labels == label] = np.arange(count, dtype=np.int32)
    p, q = np.triu_indices(n)
    table = np.asarray(table_rows)
    pair_ids = table[np.asarray(ids)[p], np.asarray(ids)[q]]
    links = _cpp_attr("csf_segment_links") or _pair_links

    def generator(i):
        if p[i] == q[i]:
            if singly_occupied or source_rows is not None:
                # Only sources obey the reference cap. Intermediate rows
                # span the complete irrep, including paths outside the RAS.
                op = sparse.csr_matrix((occ[:, p[i]].astype(float),
                    (row_map[selected], np.arange(len(selected)))),
                    shape=(counts[target], len(selected)))
            else:
                op = sparse.diags(occ[:,p[i]], format="csr", dtype=float)
        else:
            arrays = links(p[i], q[i], steps, electrons, spins, ranks,
                                 selected, row_map, offsets, factors)
            nrows = counts[table[target, pair_ids[i]]]
            op = sparse.csc_matrix(arrays, shape=(nrows, len(selected))).tocsr()
        return op
    pool = ThreadPoolExecutor(workers) if workers > 1 and len(selected) >= 512 else nullcontext(None)
    with pool as executor:
        mapper = map if executor is None else executor.map
        operators = list(mapper(generator, range(len(p))))
    norms = np.empty((np.sum(p != q), len(selected)))
    for row, i in enumerate(np.flatnonzero(p != q)):
        op = operators[i]
        norms[row] = np.bincount(op.indices, weights=op.data**2, minlength=len(selected))
    pack = _cpp_attr("csf_pack_tiles") if tiles and _cpp_attr("csf_sigma_tile") else None
    groups = []
    for g in np.unique(pair_ids):
        pairs = np.flatnonzero(pair_ids == g)
        ops = [operators[i] for i in pairs]
        rows = ops[0].shape[0]
        if rows and pack and all(op.indptr.dtype == np.int32 for op in ops):
            block = pack([(op.indptr, op.indices, op.data) for op in ops], 0, int(rows), 128)
        else:
            block = sparse.vstack(ops, format="csr")
        groups.append((pairs, block))
    return paths, selected, occ, norms, groups, tuple(counts.tolist())


@lru_cache(maxsize=1)
def _density_blocks(n, ne, spin, ids, table_rows, target):
    """Restrict directed generators to their source and destination irreps."""
    from .csf import density_operators
    paths, _, _, labels = sector_paths(n, ne, spin, ids, table_rows)
    selected = np.flatnonzero(labels == target)
    table = np.asarray(table_rows)
    orbital = np.asarray(ids)
    destinations = table[target, table[orbital[:, None], orbital]].ravel()
    operators = density_operators(paths, n)
    groups = []
    for dest in np.unique(destinations):
        pairs = np.flatnonzero(destinations == dest)
        rows = np.flatnonzero(labels == dest)
        ops = [operators[k][rows][:, selected] for k in pairs]
        groups.append((pairs, ops, dest == target))
    return selected, groups


def sector_rdms(sector, ci, *, block_bytes=32 << 20):
    """Ground- or excited-state densities with a single spatial irrep."""
    from .csf import _normal_order_rdms
    selected, groups = _density_blocks(*sector)
    c = ci[selected]
    if np.count_nonzero(c) != np.count_nonzero(ci):
        return None
    n = sector[0]
    one = np.zeros(n*n, dtype=c.dtype)
    gram = np.zeros((n*n, n*n), dtype=c.dtype)
    for pairs, ops, same in groups:
        size = ops[0].shape[0]
        width = max(1, block_bytes // (2*len(pairs)*c.itemsize))
        for start in range(0, size, width):
            stop = min(start+width, size)
            image = np.stack([(op if stop-start == size else op[start:stop]) @ c for op in ops])
            if same:
                one[pairs] += image @ c[start:stop].conj()
            gram[np.ix_(pairs, pairs)] += image.conj() @ image.T
    return _normal_order_rdms(one, gram, n)
