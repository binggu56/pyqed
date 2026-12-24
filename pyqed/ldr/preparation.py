"""Local harmonic preparation and projection of Cartesian transition dipoles."""
import numpy as np
from scipy.linalg import eigh


def quadratic_minimum(axes, potential):
    """Stationary point and Hessian of a local quadratic on a nonuniform grid.

    Differentiate the three-point Lagrange interpolants on coordinate lines
    and planes. Only the nearest stencil around the sampled minimum is used.
    """
    if not np.isfinite(potential).all() or np.iscomplexobj(potential):
        raise ValueError("Harmonic preparation requires a finite real surface")
    idx = np.unravel_index(np.argmin(potential), potential.shape)
    if any(i == 0 or i == len(x)-1 for i, x in zip(idx, axes)):
        raise ValueError("The minimum must be interior on every axis. Extend or refine the grid")
    center = np.array([x[i] for x, i in zip(axes, idx)])
    n = len(axes)
    grad = np.empty(n)
    hess = np.empty((n, n))
    first = []
    for i, (x, k) in enumerate(zip(axes, idx)):
        offsets = x[k-1:k+2] - center[i]
        weights = np.linalg.inv(np.array([np.ones(3), offsets, offsets**2 / 2]))
        first.append(weights[:, 1])
        key = list(idx)
        key[i] = slice(k-1, k+2)
        line = potential[tuple(key)] - potential[idx]
        grad[i], hess[i, i] = line @ weights[:, 1:]
        for j in range(i):
            plane = key.copy()
            plane[j] = slice(idx[j]-1, idx[j]+2)
            values = potential[tuple(plane)] - potential[idx]
            hess[i, j] = hess[j, i] = first[j] @ values @ first[i]
    if np.linalg.eigvalsh(hess)[0] <= 0:
        raise ValueError("The sampled minimum needs a positive definite Hessian")
    minimum = center - np.linalg.solve(hess, grad)
    for x, i, q in zip(axes, idx, minimum):
        if not min(x[i-1], x[i+1]) <= q <= max(x[i-1], x[i+1]):
            raise ValueError("Quadratic minimum lies outside its local stencil. Refine the grid")
    return minimum, hess


def harmonic_modes(hessian, inverse_mass):
    """Frequencies and mass-normalized internal modes for the Wilson GF problem."""
    # G H V = V omega^2 with V.T G^-1 V = I. Normal coordinates are V^-1 dq.
    squared, modes = eigh(hessian, inverse_mass, type=3)
    if squared[0] <= 0:
        raise ValueError("Harmonic frequencies must be positive")
    return np.sqrt(squared), modes


def harmonic_envelope(dyn, potential):
    """Sample a coupled Gaussian using the inverse mass metric frozen at equilibrium."""
    from pyqed import gwp

    center, hessian = quadratic_minimum(dyn.x, potential)
    metric = getattr(dyn.scan_provider, "inverse_mass_metric", None)
    if callable(metric):
        inverse_mass = metric(center)
    elif dyn.axis_kinetics is not None:
        masses = np.asarray(dyn.dvr.mass, dtype=float)
        if not np.isfinite(masses).all() or np.any(masses <= 0):
            raise ValueError("Positive DVR masses are required for harmonic preparation")
        inverse_mass = np.diag(1 / masses)
    else:
        raise ValueError("Harmonic preparation needs product DVR masses or a molecular metric")
    frequencies, modes = harmonic_modes(hessian, inverse_mass)
    transform = np.linalg.inv(modes)
    dq = np.asarray(dyn.points) - center
    values = np.ones(dyn.ngrid, dtype=complex)
    for row, omega in zip(transform, frequencies):
        values *= gwp(dq @ row, a=omega)
    envelope = values.reshape(dyn.shape)
    for i, axis in enumerate(dyn.dvr.axes):
        weights = np.broadcast_to(getattr(axis, "w", dyn.dvr.dx[i]), dyn.shape[i])
        envelope *= np.sqrt(weights).reshape((-1,) + (1,)*(dyn.ndim-i-1))
    return envelope


def project_dipole(dipole, envelope, polarization):
    """Project a local vector transition onto one real linear polarization."""
    if polarization is None:
        weighted = (dipole * envelope[..., None]).reshape(-1, 3)
        strength = (weighted.conj().T @ weighted).real
        values, vectors = np.linalg.eigh(strength)
        if values[-1] <= 0:
            raise ValueError("The transition has zero strength on this envelope")
        if np.isclose(values[-1], values[-2], rtol=1e-9, atol=0):
            raise ValueError("Degenerate transition strengths. Specify polarization explicitly")
        axis = vectors[:, -1]
        if axis[np.argmax(abs(axis))] < 0:
            axis = -axis
    else:
        axis = np.asarray(polarization)
        if axis.shape != (3,) or np.iscomplexobj(axis) or not np.isfinite(axis).all() or not np.linalg.norm(axis):
            raise ValueError("polarization must be a finite nonzero real Cartesian vector")
        axis = axis / np.linalg.norm(axis)
    return dipole @ axis, axis
