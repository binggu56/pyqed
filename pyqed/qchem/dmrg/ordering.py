"""Ordering spatial orbitals along the DMRG chain."""

import numpy as np
from scipy.sparse.csgraph import connected_components, laplacian


def fiedler_order(couplings):
    """Return orbital indices in site order for a symmetric coupling graph.

    Adapted from the exchange ordering of Olivares-Amaya et al., J. Chem.
    Phys. 142, 034102 (2015), doi:10.1063/1.4905329. The weights can also
    include hopping and driving terms. Each connected component is ordered
    separately. Keep the original order if sorting the relaxed solution
    increases the discrete weighted squared distance. This proxy gives no
    guarantee on entanglement, truncation error or runtime.
    """
    weights = np.asarray(couplings, dtype=float)
    if weights.ndim != 2 or weights.shape[0] != weights.shape[1]:
        raise ValueError("Expected a square orbital coupling matrix")
    if (not np.isfinite(weights).all() or np.any(weights < 0)
            or not np.allclose(weights, weights.T, atol=1e-12, rtol=1e-10)):
        raise ValueError("Couplings must be finite, symmetric and nonnegative")
    weights = (weights + weights.T) / 2
    np.fill_diagonal(weights, 0)
    count, labels = connected_components(weights > 0, directed=False)
    order = np.argsort(labels, kind="stable")
    for group in range(count):
        sites = np.flatnonzero(labels[order] == group)
        if len(sites) < 3:
            continue
        ids = order[sites]
        block = weights[np.ix_(ids, ids)]
        _, vectors = np.linalg.eigh(laplacian(block))
        candidate = np.argsort(vectors[:, 1], kind="stable")
        if ids[candidate[0]] > ids[candidate[-1]]:
            candidate = candidate[::-1]
        distance = np.subtract.outer(sites, sites) ** 2
        if np.sum(block[np.ix_(candidate, candidate)] * distance) < np.sum(block * distance):
            order[sites] = ids[candidate]
    return order


def radial_inner_order(model):
    """Order inner MOs with the FE-DVR shells fixed at the right end.

    Adapt Olivares-Amaya et al. (2015), doi:10.1063/1.4905329. Use exchange
    plus absolute one-electron hopping. A single extra vertex represents
    the bridge in the spectral relaxation. Score both orientations using
    the actual exterior sites and retain the input order if it is better.
    This distance objective does not bound MPS errors.
    """
    n = model.ninner
    h = abs(model.h[:n].toarray())
    factors = model.inner_factors
    weights = h[:, :n] + np.einsum("pij,pij->ij", factors, factors)
    bridge = h[:, n:]
    graph = np.zeros((n + 1, n + 1))
    graph[:n, :n] = weights
    graph[:n, n] = graph[n, :n] = bridge.sum(axis=1)
    order = fiedler_order(graph)
    order = order[order != n]
    ids = np.arange(n)
    internal = np.subtract.outer(ids, ids) ** 2
    external = np.subtract.outer(ids, np.arange(n, model.nsites)) ** 2

    def cost(perm):
        inner = np.sum(weights[np.ix_(perm, perm)] * internal) / 2
        return float(inner + np.sum(bridge[perm] * external))

    best = min((ids, order, order[::-1]), key=cost)
    return best, dict(before=cost(ids), after=cost(best))
