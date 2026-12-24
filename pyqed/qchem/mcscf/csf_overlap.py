"""Spin-coupled orbital transformations for CAS and first-order wavefunctions.

Adjacent rotations adapt Malmqvist, Int. J. Quantum Chem. 30, 479 (1986),
doi:10.1002/qua.560300404, to the genealogical paths of Dobrautz et al.,
JCP 151, 094104 (2019), doi:10.1063/1.5108908.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from numba import njit

from .csf import _adjacent_generators, _dimension, _paths


@njit(cache=True, nogil=True)
def _rotate_blocks(v, ids, rotation):
    # Spectator paths label disjoint blocks, so the transform can run in place.
    size = rotation.shape[0]
    column = np.empty(size, dtype=v.dtype)
    for block in ids:
        for k in range(v.shape[1]):
            for i in range(size):
                column[i] = v[block[i], k]
            for i in range(size):
                value = 0.0
                for j in range(size):
                    value += rotation[i, j] * column[j]
                v[block[i], k] = value


@njit(cache=True, nogil=True)
def _occupation_product(factors, occ):
    table = np.column_stack((np.ones_like(factors), factors, factors * factors))
    result = np.ones(len(occ), dtype=factors.dtype)
    for row in range(len(occ)):
        for p in range(occ.shape[1]):
            result[row] *= table[p, occ[row, p]]
    return result


def rotate_orbitals(matrix, coefficients, occ, rotation_blocks):
    """Apply an orthogonal or unitary orbital map by adjacent rotations."""
    r = matrix.copy()
    complex_map = np.iscomplexobj(r)
    rotations = []
    for j in range(len(matrix)):
        for b in reversed(range(j + 1, len(matrix))):
            a = b - 1
            x, y = r[a, j], r[b, j]
            if y == 0:
                continue
            phases = None
            if complex_map:
                phases = np.array([x / abs(x) if x else 1.0, y / abs(y)])
                r[[a, b]] *= phases.conj()[:, None]
                x, y = abs(x), abs(y)
            radius = np.hypot(x, y)
            c, s = x / radius, y / radius
            r[[a, b]] = np.array([[c, s], [-s, c]]) @ r[[a, b]]
            rotations.append((a, b, c, s, phases))
    diagonal = r.diagonal()
    if complex_map:
        weights = _occupation_product(diagonal / abs(diagonal), occ)
    else:
        weights = _occupation_product(np.sign(diagonal), occ)
    v = weights[:, None] * coefficients
    for a, b, c, s, phases in reversed(rotations):
        # A spatial two-orbital rotation acts on two spin species.
        # Its generator has eigenvalues 0, ±i, ±2i. Interpolating the
        # exponential on that spectrum gives this exact quartic.
        d = 1 - c
        cubic, quartic = s * d / 3, d * d / 6
        for g, ids in rotation_blocks[a]:
            g2 = g @ g
            rotation = (
                np.eye(len(g))
                + (s + cubic) * g
                + (d + quartic) * g2
                + cubic * (g2 @ g)
                + quartic * (g2 @ g2)
            )
            _rotate_blocks(v, ids, rotation)
        if phases is not None:
            v *= (phases[0] ** occ[:, a] * phases[1] ** occ[:, b])[:, None]
    return v


def _stable_pivots(singular, spatial):
    """Count singular values above one tenth of the full map's spectral norm."""
    # An upper bound usually certifies every pivot on a neighboring geometry.
    # At the boundary use the spectral norm to preserve the exact partition.
    magnitude = np.abs(spatial)
    bound = np.sqrt(magnitude.sum(axis=0).max()) * np.sqrt(magnitude.sum(axis=1).max())
    if singular[-1] > 0.1 * bound:
        return len(singular)
    return np.count_nonzero(singular > 0.1 * np.linalg.norm(spatial, 2))


def _factor_closed_core(spatial, nc):
    """Remove stable doubly occupied orbital pairs by an exact Schur complement."""
    prefactor = 1.0
    if nc:
        core = spatial[:nc, :nc]
        # Relative to the whole map: even a well-conditioned tiny core can
        # amplify cancellation in the active Schur complement.
        u, scales, vh = np.linalg.svd(core)
        stable = _stable_pivots(scales, spatial)
        if 0 < stable < nc:
            # Rotate within the filled core to isolate its well-conditioned
            # pairs. Both spin species acquire the same determinant phase.
            spatial = spatial.copy()
            spatial[:nc] = u.conj().T @ spatial[:nc]
            spatial[:, :nc] = spatial[:, :nc] @ vh.conj().T
            prefactor = (np.linalg.det(u) * np.linalg.det(vh)) ** 2
        nc = stable
        if nc:
            core = spatial[:nc, :nc]
            spatial = spatial[nc:, nc:] - spatial[nc:, :nc] @ np.linalg.solve(
                core, spatial[:nc, nc:]
            )
            prefactor *= np.linalg.det(core) ** 2
    return spatial, nc, prefactor


@lru_cache(maxsize=1)
def _rotation_graph(n, electrons, spin):
    paths = _paths(n, electrons, spin)
    blocks = []
    occ, _ = _adjacent_generators(paths, n, rotation_blocks=blocks, rotations_only=True)
    return paths, occ, blocks


def project_roots(frame, spatial):
    """Project stored CSFs onto a new CAS with identical core and active sizes.

    The orbital map is ordered new-by-old. Return unnormalized rows so their
    inner products also give the physical overlaps used for root homing.
    A poorly overlapping core or insufficient workspace calls for a fresh guess.
    """
    size = frame.ncore + frame.ncas
    spatial = np.asarray(spatial)[:size, :size]
    if spatial.shape != (size, size) or not np.all(np.isfinite(spatial)):
        raise ValueError("CSF projection requires a finite core/active orbital map")
    active, removed, prefactor = _factor_closed_core(spatial, frame.ncore)
    if removed != frame.ncore:
        return None
    dim = len(frame.csf_paths)
    limit = frame.csf_overlap_memory_mb
    if limit is not None:
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError("csf_overlap_memory_mb must be positive and finite, or None")
        itemsize = np.result_type(active, np.asarray(frame.ci)).itemsize
        if dim * (192*frame.ncas + 4*itemsize*len(frame.ci)) > limit*1024**2:
            return None
    paths, occ, blocks = _rotation_graph(frame.ncas, sum(frame.nelecas_spin), frame.multiplicity-1)
    if paths != frame.csf_paths:
        raise ValueError("CSF scanner projection requires canonical path ordering")
    u, singular, vh = np.linalg.svd(active)
    ket = rotate_orbitals(vh, np.asarray(frame.ci).T, occ, blocks)
    ket *= _occupation_product(singular, occ)[:, None]
    return prefactor * rotate_orbitals(u, ket, occ, blocks).T


def cas_overlap(bra, ket, spatial, workers, *, group_size=None):
    """Exact spin-coupled CAS overlap by orbital SVD and adjacent rotations.

    Adapts Malmqvist (1986), doi:10.1002/qua.560300404. A stable common
    closed core is factored out. Otherwise include it in the spin sector.
    Rectangular maps are zero padded; singular values retain their full weight.
    For equal panels of consecutive roots, group_size computes only matched
    group pairs, e.g. simultaneous bra and ket trajectories at each time.
    """
    spatial = np.asarray(spatial)
    sizes = (bra.ncore + bra.ncas, ket.ncore + ket.ncas)
    if spatial.ndim != 2 or any(a < b for a, b in zip(spatial.shape, sizes)):
        raise ValueError("Orbital overlap does not cover the core and active orbitals")
    spatial = spatial[: sizes[0], : sizes[1]].astype(
        np.result_type(spatial, float), copy=False
    )
    if not all(np.all(np.isfinite(x)) for x in (spatial, bra.ci, ket.ci)):
        raise ValueError("Orbital overlaps and CI coefficients must be finite")

    def quantum(mc):
        na, nb = mc.nelecas_spin
        return na + nb + 2 * mc.ncore, mc.multiplicity - 1, na - nb

    sector_label = quantum(bra)
    electrons, spin, _ = sector_label
    if group_size is not None:
        if group_size < 1 or len(bra.ci) != len(ket.ci) or len(bra.ci) % group_size:
            raise ValueError("Expected matching complete CSF root groups")
        groups = (len(bra.ci)//group_size, group_size, group_size)
    if sector_label != quantum(ket):
        return np.zeros(
            (len(bra.ci), len(ket.ci)) if group_size is None else groups,
            dtype=np.result_type(spatial, np.asarray(bra.ci), np.asarray(ket.ci)),
        )

    nc = min(bra.ncore, ket.ncore)
    spatial, nc, prefactor = _factor_closed_core(spatial, nc)
    n = max(spatial.shape)
    dtype = np.result_type(spatial, np.asarray(bra.ci), np.asarray(ket.ci))
    dim = _dimension(n, electrons - 2 * nc, spin)
    limits = [
        frame.csf_overlap_memory_mb
        for frame in (bra, ket)
        if frame.csf_overlap_memory_mb is not None
    ]
    if limits:
        if any(not np.isfinite(limit) or limit <= 0 for limit in limits):
            raise ValueError(
                "csf_overlap_memory_mb must be positive and finite, or None"
            )
        # Allow for path enumeration, address tables, rotation blocks and root panels.
        estimated = dim * (192 * n + 2 * dtype.itemsize * (len(bra.ci) + len(ket.ci)))
        if estimated > min(limits) * 1024**2:
            raise MemoryError(
                f"CSF overlap with {dim:,} paths needs an estimated "
                f"{estimated / 1024**2:,.0f} MiB; csf_overlap_memory_mb "
                f"is {min(limits):g} MiB"
            )

    paths, occ, blocks = _rotation_graph(n, electrons - 2 * nc, spin)
    indices = (
        {p: i for i, p in enumerate(paths)}
        if any(frame.csf_paths != paths for frame in (bra, ket))
        else None
    )
    u, singular, vh = np.linalg.svd(
        np.pad(spatial, [(0, n - k) for k in spatial.shape])
    )

    def transform(mc, rotation):
        if mc.csf_paths == paths:
            return rotate_orbitals(rotation, np.asarray(mc.ci).T, occ, blocks)
        core = mc.ncore - nc
        empty = bytes(n - core - mc.ncas)
        rows = [indices[bytes([3]) * core + p + empty] for p in mc.csf_paths]
        coefficients = np.zeros((len(paths), len(mc.ci)), dtype=np.asarray(mc.ci).dtype)
        # Convert grouped alpha/beta core creation order to orbital order.
        sign = (-1) ** (core * mc.nelecas_spin[0] + core * (core - 1) // 2)
        coefficients[rows] = sign * np.asarray(mc.ci).T
        return rotate_orbitals(rotation, coefficients, occ, blocks)

    if workers > 1 and len(paths) >= 16384:
        with ThreadPoolExecutor(max_workers=2) as pool:
            left, right = pool.map(transform, (bra, ket), (u.conj().T, vh))
    else:
        left, right = transform(bra, u.conj().T), transform(ket, vh)
    right = _occupation_product(singular, occ)[:, None] * right
    if group_size is not None:
        shape = (groups[0], group_size, len(paths))
        return prefactor * (left.conj().T.reshape(shape) @ right.T.reshape(shape).swapaxes(1, 2))
    return prefactor * (left.conj().T @ right)
