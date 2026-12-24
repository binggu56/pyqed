"""One-coordinate kinetic factors. Mass is supplied by the inverse metric."""

import numpy as np


def unit_kinetic(axis):
    """Return the projected p²/2, including components outside the momentum basis."""
    t = np.asarray(axis.t()) * float(axis.mass)
    if t.shape != (axis.npts, axis.npts):
        raise ValueError("Kinetic matrix does not match the DVR axis")
    return t


def independent(field, axis=-1):
    return np.allclose(field, np.take(field, [0], axis=axis), rtol=1e-12, atol=1e-14)


def sine_quadrature(dvr):
    from pyqed.dvr.dvr_1d import SineDVR, PODVR

    if not isinstance(dvr, (SineDVR, PODVR)):
        return None
    if not hasattr(dvr, "_keo_quadrature"):
        primitive = dvr.primitive if isinstance(dvr, PODVR) else dvr
        n = primitive.npts
        indices = np.arange(1, n + 1)
        transform = np.sqrt(2.0 / (n + 1)) * np.sin(
            np.pi * np.outer(indices, indices) / (n + 1)
        )
        if isinstance(dvr, PODVR):
            transform = transform @ dvr.fbr @ dvr.U
        nodes, weights = np.polynomial.legendre.leggauss(2 * n + 32)
        nodes = primitive.xmin + (nodes + 1) * primitive.L / 2
        weights *= primitive.L / 2
        wave = indices * np.pi / primitive.L
        phase = np.outer(nodes - primitive.xmin, wave)
        basis = np.sqrt(2.0 / primitive.L) * np.sin(phase) @ transform
        derivative = np.sqrt(2.0 / primitive.L) * (np.cos(phase) * wave) @ transform
        dvr._keo_quadrature = nodes, weights, basis, derivative
    return dvr._keo_quadrature


def _sine_galerkin_derivative(dvr, powers, kind, *, bra=False, ket=False):
    """Integrate derivative factors before contracting sine/PODVR bases.

    Projecting momentum first loses derivative components outside the retained
    basis, so P† f P does not represent the Galerkin variable-metric kinetic
    energy. Gauss-Legendre quadrature retains those components explicitly.
    """
    data = sine_quadrature(dvr)
    if data is None:
        return None
    nodes, weights, basis, derivative = data
    a, b = powers
    field = (
        nodes**a
        if kind in {"radial", "cartesian"}
        else np.sin(nodes) ** a * np.cos(nodes) ** b
    )
    left = derivative if bra else basis
    right = derivative if ket else basis
    return (
        (1j if bra else 1.0)
        * (-1j if ket else 1.0)
        * (left.conj().T @ ((weights * field)[:, None] * right))
    )


def _linear_samples(x, nodes):
    """Linear interpolation with constant continuation to the endpoints."""
    if len(x) == 1:
        return np.ones((len(nodes), 1))
    j = np.clip(np.searchsorted(x, nodes), 1, len(x) - 1)
    a = np.clip((nodes - x[j - 1]) / (x[j] - x[j - 1]), 0, 1)
    eye = np.eye(len(x))
    return (1 - a[:, None]) * eye[j - 1] + a[:, None] * eye[j]


def _quadrature(axis):
    """Return a field sampling map and quadrature-weighted derivative rows."""
    from .dvr_1d import SineDVR, HermiteDVR, FEDVR

    n = axis.npts
    data = sine_quadrature(axis)
    if data is not None:
        x, w, _, d = data
        if isinstance(axis, SineDVR):
            # Cosine interpolation on the interior sine grid. The field, unlike
            # the wavefunction, need not vanish at either endpoint.
            modes = np.arange(n) * np.pi / axis.L
            v = np.cos(np.outer(axis.x - axis.xmin, modes))
            f = np.cos(np.outer(x - axis.xmin, modes))
            sampling = np.linalg.solve(v.T, f.T).T
        else:
            sampling = _linear_samples(axis.x, x)
        return sampling, np.sqrt(w)[:, None] * d
    if isinstance(axis, HermiteDVR):
        # The derivative of the last retained oscillator needs one extra shell.
        ladder = np.diag(np.sqrt(np.arange(1, n + 1) / 2), 1)
        x, u = np.linalg.eigh(ladder + ladder.T)
        d = axis.alpha * (ladder - ladder.T)[:, :n] @ axis.transform
        return _linear_samples(axis.x, axis.center + x / axis.alpha), u.T @ d
    if isinstance(axis, FEDVR):
        # Preserve both one-sided derivatives of a shared element node.
        rows, points = [], []
        offset = int(axis.boundary == "dirichlet")
        for e, (left, right) in enumerate(zip(axis.edges[:-1], axis.edges[1:])):
            h = (right - left) / 2
            ids = e * (axis.n_lobatto - 1) + np.arange(axis.n_lobatto) - offset
            keep = (ids >= 0) & (ids < n)
            row = np.zeros((axis.n_lobatto, n))
            row[:, ids[keep]] = (
                np.sqrt(axis.ref_w[:, None] / h)
                * axis.ref_D[:, keep]
                / np.sqrt(axis.w[ids[keep]])
            )
            rows.append(row)
            points.extend(left + h * (axis.ref_x + 1))
        return _linear_samples(axis.x, np.asarray(points)), np.vstack(rows)
    if getattr(axis, "periodic", False) and hasattr(axis, "kx"):
        # Preserve the signed FFT Nyquist mode for the same-axis weak form.
        d = np.fft.ifft(axis.kx[:, None] * np.fft.fft(np.eye(n), axis=0), axis=0)
        return np.eye(n), d
    return None


def kinetic_lines(axis, field):
    """Integrate p† G p / 2 along the last dimension of sampled G.

    Constant fields use the full projected kinetic matrix. For sampled
    fields use basis quadrature and interpolation where available. For
    other bases weight the missing derivative Gram matrix by the line
    mean (a constant-field closure, approximate for varying coefficients).
    Mixed and Coriolis operators must use the original first derivatives.
    This adapts Podolsky's kinetic form, doi:10.1103/PhysRev.32.812.
    The caller supplies the coordinate measure and scalar correction.
    """
    g = np.asarray(field)
    if g.ndim == 0 or g.shape[-1] != (
        axis.npts if hasattr(axis, "npts") else len(axis.x)
    ):
        raise ValueError("Metric line length must match the DVR")
    has_t = hasattr(axis, "t") and hasattr(axis, "mass")
    if has_t and independent(g):
        return g[..., :1, None] * unit_kinetic(axis)
    if not has_t:
        # A user-supplied closed derivative space has no separate kinetic matrix.
        d = np.asarray(axis.momentum())
        return 0.5 * (d.conj().T @ (g[..., None] * d))
    if not hasattr(axis, "_metric_quadrature"):
        axis._metric_quadrature = _quadrature(axis)
    data = axis._metric_quadrature
    if data is not None:
        sample, d = data
        return 0.5 * (d.conj().T @ ((g @ sample.T)[..., None] * d))
    d = np.asarray(axis.momentum())
    t = 0.5 * (d.conj().T @ (g[..., None] * d))
    missing = unit_kinetic(axis) - 0.5 * (d.conj().T @ d)
    return t + g.mean(-1)[..., None, None] * missing


def bend_factors(axis):
    """Cosine kinetic and sine momentum factors in valence coordinates."""
    if getattr(axis, "measure", None) == "sin_theta":
        return axis.kinetic_factor(cosine_power=1), axis.derivative_factor(sine_power=1)
    cos = _sine_galerkin_derivative(axis, (0, 1), "polar", bra=True, ket=True)
    if cos is not None:
        return cos, _sine_galerkin_derivative(axis, (1, 0), "polar", ket=True)
    return 2 * kinetic_lines(axis, np.cos(axis.x)), np.sin(axis.x)[
        :, None
    ] * axis.momentum()
