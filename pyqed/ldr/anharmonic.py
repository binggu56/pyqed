"""Anharmonic corrections to a quadratic electronic matrix expansion."""

import numpy as np


def matrix_residuals(matrix, h0, f, g, grids, cuts):
    """Tabulate one- and two-mode remainders of aligned electronic matrices.

    Adapt the quadratic expansion of CGLDR (https://arxiv.org/abs/2601.16913)
    by subtracting its Taylor terms and the lower-dimensional cuts. No
    three-mode remainder or response of the reference links is included.
    Mode axes precede the (possibly batched) matrix axes of h0.
    """
    tables = {}
    for axes in sorted(cuts, key=len):
        if len(axes) not in (1, 2):
            raise ValueError("Expected one or two modes per cut")
        shape = tuple(len(grids[i]) for i in axes)
        values = []
        for index in np.ndindex(shape):
            q = np.zeros(len(grids))
            for i, k in zip(axes, index):
                q[i] = grids[i][k]
            delta = np.asarray(matrix(q)) - h0
            for i, k in zip(axes, index):
                delta = delta - q[i] * f[i] - .5 * q[i]**2 * g[i, i]
                if len(axes) == 2:
                    delta = delta - tables[i,][k]
            if len(axes) == 2:
                i, j = axes
                delta = delta - q[i] * q[j] * g[i, j]
            values.append(delta)
        tables[axes] = np.stack(values).reshape(*shape, *np.shape(h0))
    return tables


def _signed_knots(knots):
    k = np.asarray(knots, dtype=float)
    if (k.ndim != 1 or len(k) < 2 or not np.isfinite(k).all()
            or not k[0] < 0 < k[-1] or np.any(k == 0) or np.any(np.diff(k) <= 0)):
        raise ValueError("Expected increasing nonzero knots on both sides of zero")
    return k


def cut_factors(knots, x):
    """Cardinal factors for the H3S axial correction documented in docs/h3s.md.

    Interpolate the remainder divided by x cubed. The bounded extension
    beyond the signed scan is an empirical extrapolation.
    """
    from scipy.interpolate import BarycentricInterpolator

    k = _signed_knots(knots)
    x = np.asarray(x, dtype=float)
    for edge, inner in ((k[0], min(k[1], 0.)), (k[-1], max(k[-2], 0.))):
        width = edge - inner
        u = (x - edge) / width
        x = np.where(u > 0, edge + width * np.tanh(u), x)
    cardinal = BarycentricInterpolator(k, np.eye(len(k)))
    return {"single": cardinal(x) * (x[..., None] / k)**3}


def oscillator_factors(knots, size, *, order=64):
    """Project axial factors onto dimensionless oscillator functions.

    Use Gauss-Legendre panels split at the two outer knots, extending
    ten oscillator lengths beyond the highest classical turning point.
    """
    from pyqed.narg.functional import hermite_function_values
    from scipy.special import roots_legendre

    k = _signed_knots(knots)
    if size < 1:
        raise ValueError("Expected a positive oscillator basis size")
    radius = np.sqrt(2 * size - 1) + 10.
    edges = np.unique(np.clip([-radius, k[0], k[-1], radius], -radius, radius))
    nodes, weights = roots_legendre(order)
    half = np.diff(edges)[:, None] / 2
    q = (edges[:-1, None] + half * (nodes + 1)).ravel()
    w = (half * weights).ravel()
    basis = hermite_function_values(q, size)
    factors = cut_factors(k, q)["single"]
    return {"single": np.einsum("x,xk,xi,xj->kij", w, factors, basis, basis)}
