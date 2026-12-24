"""Polar DVR with endpoint regularity and sine-weighted inner product."""

import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.special import roots_legendre


class SinCotDVR:
    r"""Sine-enriched cotangent DVR for a full polar angle.

    Orthonormalizes ``cos(k theta), k=0,...,npts-3``, ``sin(theta)``,
    and ``sin(2 theta)`` in measure ``sin(theta) dtheta`` and diagonalizes
    cot(theta). This is a quadrature-built adaptation of G. Schiffel and
    U. Manthe, Chemical Physics 374, 118–125 (2010),
    https://doi.org/10.1016/j.chemphys.2010.07.006.
    Local multiplication uses the DVR approximation, including repulsive
    csc-squared terms; finite-grid convergence is still required. It is not
    an m-dependent associated-Legendre representation.

    ``x`` contains theta in radians, not cos(theta). ``t()`` represents
    ``-1/(2 mass sin(theta)) d_theta sin(theta) d_theta``. The derivative
    momentum is not Hermitian in this weighted measure; use its adjoint on
    the bra side. These operators must not be combined with a flat-measure
    Podolsky pseudopotential.
    """

    measure = "sin_theta"
    periodic = False

    def __init__(self, npts, mass=1., quadrature_points=None):
        if not isinstance(npts, (int, np.integer)) or npts < 4:
            raise ValueError("SinCotDVR requires integer npts >= 4.")
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError("mass must be finite and positive.")
        self.npts = int(npts)
        self.mass = float(mass)
        self.xmin, self.xmax, self.L = 0., np.pi, np.pi
        count = max(128, 4 * self.npts) if quadrature_points is None else int(quadrature_points)
        if count < 2 * self.npts:
            raise ValueError("quadrature_points must be at least twice npts.")
        nodes, weights = roots_legendre(count)
        self.quadrature_x = .5 * np.pi * (nodes + 1.)
        self.quadrature_w = .5 * np.pi * weights * np.sin(self.quadrature_x)
        raw, derivative = self._raw_basis(self.quadrature_x)
        normalized, triangular = qr(np.sqrt(self.quadrature_w)[:, None] * raw, mode="economic")
        coefficients = solve_triangular(triangular, np.eye(self.npts))
        cotangent = normalized.T @ (normalized / np.tan(self.quadrature_x)[:, None])
        cot_values, transform = np.linalg.eigh(.5 * (cotangent + cotangent.T))
        order = np.argsort(np.arctan2(1., cot_values))
        self.cot = cot_values[order]
        self.x = np.arctan2(1., self.cot)
        self.U = transform[:, order]
        constant = self.U.T @ triangular[:, 0]
        self.U *= np.where(constant < 0., -1., 1.)[None, :]
        self._coefficients = coefficients @ self.U
        self._values = (normalized @ self.U) / np.sqrt(self.quadrature_w)[:, None]
        basis_derivatives = derivative @ coefficients
        self._derivatives = basis_derivatives @ self.U
        kinetic = .5 * basis_derivatives.T @ (self.quadrature_w[:, None] * basis_derivatives)
        self._unit_kinetic = self.U.T @ kinetic @ self.U
        self._unit_kinetic = .5 * (self._unit_kinetic + self._unit_kinetic.T)
        self.constant = self.U.T @ triangular[:, 0]
        self.w = self.constant**2
        self.dx = float(np.mean(np.diff(self.x)))

    def _raw_basis(self, theta):
        theta = np.atleast_1d(theta)
        orders = np.arange(self.npts - 2)
        values = np.column_stack((np.cos(theta[:, None] * orders), np.sin(theta), np.sin(2. * theta)))
        derivatives = np.column_stack((-orders * np.sin(theta[:, None] * orders), np.cos(theta), 2. * np.cos(2. * theta)))
        return values, derivatives

    def f(self, x=None):
        """Evaluate DVR basis functions in sine-weighted measure."""
        return self._raw_basis(self.x if x is None else x)[0] @ self._coefficients

    def t(self, hc=1., mc2=None):
        mass = self.mass if mc2 is None else float(mc2)
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError("mass must be finite and positive.")
        return hc**2 / mass * self._unit_kinetic

    def momentum(self):
        """Projected -i d/dtheta in sine-weighted measure (not Hermitian)."""
        return -1j * self._values.T @ (self.quadrature_w[:, None] * self._derivatives)

    def kinetic_factor(self, sine_power=0, cosine_power=0):
        """Integrate the two derivatives with the metric before projection."""
        q = self.quadrature_x
        weight = self.quadrature_w * np.sin(q)**sine_power * np.cos(q)**cosine_power
        return self._derivatives.T @ (weight[:, None] * self._derivatives)

    def derivative_factor(self, sine_power=0, cosine_power=0, *, adjoint=False):
        """Quadrature matrix for f(theta) p_theta, or its adjoint."""
        q = self.quadrature_x
        multiplier = np.sin(q)**sine_power * np.cos(q)**cosine_power
        operator = -1j * self._values.T @ ((self.quadrature_w * multiplier)[:, None] * self._derivatives)
        return operator.conj().T if adjoint else operator
