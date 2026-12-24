"""Reference-aligned electronic matrix cuts for the CGLDR bath."""

from itertools import combinations

import numpy as np

from .anharmonic import matrix_residuals
from .overlap import _matrix_derivatives


def cut_axes(request, names):
    """Include both axial cuts whenever a joint cut is requested."""
    if request is True:
        request = names
    elif request is False or request is None:
        return ()
    elif isinstance(request, str):
        request = (request,)
    groups = set()
    for item in request:
        group = (item,) if isinstance(item, str) else tuple(item)
        if (len(group) not in (1, 2) or len(set(group)) != len(group)
                or any(name not in names for name in group)):
            raise ValueError("Anharmonic cuts require expanded coordinate names or distinct pairs")
        axes = tuple(sorted(names.index(name) for name in group))
        groups.update((i,) for i in axes)
        groups.add(axes)
    return tuple(sorted(groups, key=lambda axes: (len(axes), axes)))


def aligned_bath(solver, reference, energies, states, geometry, grids, cuts, step,
                 *, derivatives=None):
    """Differentiate and sample the same anchored Hamiltonian, caching only small blocks."""
    n = len(grids)
    cache = {tuple(np.zeros(n)): np.diag(energies).astype(complex)}
    minimum = np.inf
    switched = 0

    def matrix(delta):
        nonlocal minimum, switched
        key = tuple(delta)
        if key not in cache:
            h, roots, spectrum = solver.aligned_hamiltonian(reference, geometry(delta), states)
            minimum = min(minimum, float(min(spectrum)))
            switched += int(tuple(roots) != tuple(sorted(states)))
            cache[key] = h
        return cache[key]

    if derivatives is None:
        h0, f, g = _matrix_derivatives(matrix, n, step)
    else:
        h0 = matrix(np.zeros(n))
        f, g = derivatives
    residuals = matrix_residuals(matrix, h0, f, g, grids, cuts)
    return f, g, residuals, dict(evaluations=len(cache),
                                 minimum_overlap_singular_value=minimum if len(cache) > 1 else None,
                                 changed_root_sets=switched)


def corrected_potential(energies, f, g, grids, residuals):
    """Encode the quadratic terms and tabulated residuals as real DVR products."""
    from .coarse_grained import SeparableHamiltonian

    operators = []
    factors = [[] for _ in grids]
    identity = [np.ones_like(q) for q in grids]

    def add(block, local):
        operators.append(block)
        for i, column in enumerate(factors):
            column.append(local.get(i, identity[i]))

    add(energies[..., None] * np.eye(energies.shape[-1]), {})
    for i, q in enumerate(grids):
        add(f[..., i, :, :], {i: q})
        add(.5*g[..., i, i, :, :], {i: q*q})
    for i, j in combinations(range(len(grids)), 2):
        add(g[..., i, j, :, :], {i: grids[i], j: grids[j]})
    for axes, table in residuals.items():
        # Cardinal DVR functions keep complex electronic blocks Hermitian.
        for index in np.ndindex(*(len(grids[i]) for i in axes)):
            block = table[(Ellipsis, *index, slice(None), slice(None))]
            if np.any(block):
                add(block, {i: np.arange(len(grids[i])) == k for i, k in zip(axes, index)})
    return SeparableHamiltonian(np.stack(operators, axis=-3), tuple(map(np.stack, factors)))
