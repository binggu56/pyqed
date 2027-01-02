#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Local exchange-correlation functionals.
"""

import numpy as np

from pyqed.qchem._libxc import LIBXC_NAMES, get_restricted_functional, has_libxc_backend as has_libxc_backend


RHO_CUTOFF = 1e-15
VWN_A = 0.0310907
VWN_B = 3.72744
VWN_C = 12.9352
VWN_X0 = -0.10498
_LDA_EXCHANGE = {'lda_x', 'lda'}
_LDA_CORRELATION = {'lda_c_vwn', 'vwn'}
_LDA_XC = {'svwn', 'svwn5', 'alda', 'lda_vwn', 'lda_xc_vwn', 'lda_x,vwn', 'lda,vwn',
           'slater,vwn', 'slater,vwn5'}
_LDA_NAMES = _LDA_EXCHANGE | _LDA_CORRELATION | _LDA_XC


def _clip_density(rho):
    return np.clip(np.asarray(rho, dtype=float), RHO_CUTOFF, None)


def xc_type(xc):
    """
    XC family used by the requested functional.
    """
    name = xc.lower()

    if name in _LDA_NAMES:
        return 'LDA'

    if name in LIBXC_NAMES:
        return get_restricted_functional(name).xctype

    raise NotImplementedError(f"XC functional '{xc}' is not implemented.")


def needs_gradients(xc):
    """
    Whether the functional requires density gradients on the numerical grid.
    """
    return xc_type(xc) in ('GGA', 'MGGA')


def hybrid_coeff(xc):
    """
    Fraction of exact exchange used by the functional.
    """
    name = xc.lower()
    if name in LIBXC_NAMES:
        return get_restricted_functional(name).hyb
    return 0.0


def lda_x_energy_density(rho):
    """
    Dirac exchange energy per particle for spin-restricted LDA.
    """
    rho = _clip_density(rho)
    prefactor = -(3.0 / 4.0) * (3.0 / np.pi) ** (1.0 / 3.0)
    return prefactor * rho ** (1.0 / 3.0)


def lda_x_potential(rho):
    """
    Dirac exchange potential for spin-restricted LDA.
    """
    rho = _clip_density(rho)
    prefactor = -(3.0 / np.pi) ** (1.0 / 3.0)
    return prefactor * rho ** (1.0 / 3.0)


def lda_x_fxc(rho):
    """
    Derivative of the Dirac exchange potential with respect to density.
    """
    rho = _clip_density(rho)
    prefactor = -(1.0 / 3.0) * (3.0 / np.pi) ** (1.0 / 3.0)
    return prefactor * rho ** (-2.0 / 3.0)


def _vwn_eps_from_x(x):
    """
    Vosko-Wilk-Nusair correlation energy per particle for the unpolarized gas.
    """
    q = np.sqrt(4.0 * VWN_C - VWN_B * VWN_B)
    x = np.asarray(x, dtype=float)

    xx = x * x
    capital_x = xx + VWN_B * x + VWN_C
    x0sq = VWN_X0 * VWN_X0
    capital_x0 = x0sq + VWN_B * VWN_X0 + VWN_C

    atan_term = np.arctan(q / (2.0 * x + VWN_B))
    term1 = np.log(xx / capital_x)
    term2 = 2.0 * VWN_B / q * atan_term
    term3 = (VWN_B * VWN_X0 / capital_x0) * (
        np.log((x - VWN_X0) ** 2 / capital_x)
        + 2.0 * (2.0 * VWN_X0 + VWN_B) / q * atan_term
    )
    return VWN_A * (term1 + term2 - term3)


def lda_c_vwn_energy_density(rho):
    """
    VWN correlation energy per particle for spin-restricted LDA.

    Unpolarized parameterization of Vosko, Wilk, and Nusair, Can. J. Phys.
    58, 1200 (1980), doi:10.1139/p80-159; no spin interpolation. The potential
    and higher kernels analytically differentiate this same parameterization.
    """
    rho = _clip_density(rho)
    rs = (3.0 / (4.0 * np.pi * rho)) ** (1.0 / 3.0)
    x = np.sqrt(rs)
    return _vwn_eps_from_x(x)


def lda_c_vwn_potential(rho):
    """
    VWN correlation potential for spin-restricted LDA.

    Evaluated analytically from v_c = d(rho * eps_c)/d rho.
    """
    return _vwn_energy_potential(rho)[1]


def _vwn_energy_potential(rho):
    """Shared unpolarized VWN energy/potential; no unused higher derivatives.

    Same parameterization and density clipping as lda_c_vwn_energy_density;
    an algebraic reorganization, not a change of functional.
    """
    rho = _clip_density(rho)
    x = np.sqrt((3.0 / (4.0 * np.pi * rho)) ** (1.0 / 3.0))
    energy = _vwn_eps_from_x(x)
    c = VWN_B * VWN_X0 / (VWN_X0**2 + VWN_B*VWN_X0 + VWN_C)
    numerator = (c-1) * (x+VWN_B) + c*VWN_X0
    derivative = 2*VWN_A*(1/x-c/(x-VWN_X0)+numerator/(x*x+VWN_B*x+VWN_C))
    return energy, energy-x*derivative/6.0


def lda_c_vwn_fxc(rho):
    """
    Derivative of the VWN correlation potential with respect to density.
    """
    rho = _clip_density(rho)
    x = (3.0 / (4.0 * np.pi * rho)) ** (1.0 / 6.0)
    e1, e2, _ = _vwn_x_derivatives(x)
    return -x * (5 * e1 - x * e2) / (36 * rho)


def _vwn_x_derivatives(x):
    """First three analytic x derivatives of the unpolarized VWN energy."""
    denominator = x*x + VWN_B*x + VWN_C
    slope = 2*x + VWN_B
    c = VWN_B * VWN_X0 / (VWN_X0**2 + VWN_B*VWN_X0 + VWN_C)
    a = c - 1
    numerator = a * (x + VWN_B) + c * VWN_X0
    e1 = 1/x - c/(x-VWN_X0) + numerator/denominator
    e2 = -1/x**2 + c/(x-VWN_X0)**2 + a/denominator - numerator*slope/denominator**2
    e3 = (2/x**3 - 2*c/(x-VWN_X0)**3 - 2*a*slope/denominator**2
          - 2*numerator/denominator**2 + 2*numerator*slope**2/denominator**3)
    return 2*VWN_A*e1, 2*VWN_A*e2, 2*VWN_A*e3


def eval_kxc(rho, xc='lda_x'):
    """Analytic third derivative of the LDA XC energy density."""
    name = xc.lower()
    rho = _clip_density(rho)
    exchange = (2.0 / 9.0) * (3.0 / np.pi)**(1.0 / 3.0) * rho**(-5.0 / 3.0)
    if name in _LDA_EXCHANGE:
        return exchange
    x = (3.0 / (4.0 * np.pi * rho)) ** (1.0 / 6.0)
    e1, e2, e3 = _vwn_x_derivatives(x)
    correlation = x * (35*e1 - 3*x*e2 - x*x*e3) / (216*rho*rho)
    if name in _LDA_CORRELATION:
        return correlation
    if name in _LDA_XC:
        return exchange + correlation
    raise NotImplementedError(f"Third-order XC kernel for '{xc}' is not implemented.")


def eval_fxc(rho, xc='lda_x'):
    """
    Evaluate the restricted second derivative d(v_xc)/d(rho) on a grid.
    """
    name = xc.lower()

    if name in _LDA_EXCHANGE:
        return lda_x_fxc(rho)

    if name in _LDA_CORRELATION:
        return lda_c_vwn_fxc(rho)

    if name in _LDA_XC:
        return lda_x_fxc(rho) + lda_c_vwn_fxc(rho)

    if name == 'pz':
        return get_restricted_functional(name).eval_second(rho)[2]

    raise NotImplementedError(
        f"Second-order XC kernel for '{xc}' is not implemented."
    )


def eval_xc(rho, xc='lda_x', grad_rho=None, *, tau=None):
    """
    Evaluate exchange-correlation quantities on a numerical grid.
    """
    name = xc.lower()

    if name in _LDA_EXCHANGE:
        eps_xc = lda_x_energy_density(rho)
        v_xc = lda_x_potential(rho)
        return eps_xc, v_xc

    if name in _LDA_CORRELATION:
        return _vwn_energy_potential(rho)

    if name in _LDA_XC:
        eps_x = lda_x_energy_density(rho)
        v_x = lda_x_potential(rho)
        eps_c, v_c = _vwn_energy_potential(rho)
        return eps_x + eps_c, v_x + v_c

    if name in LIBXC_NAMES:
        if name == 'pz':
            return get_restricted_functional(name).eval(rho)
        exc, *derivs = get_restricted_functional(name).eval(rho, grad_rho=grad_rho, tau=tau)
        return exc, tuple(derivs)

    raise NotImplementedError(f"XC functional '{xc}' is not implemented.")


def xc_kernel(rho, grad, xc, *, derivatives=None):
    """Energy density and its first two derivatives in Cartesian density variables."""
    n = len(rho)
    potential = np.zeros((4, n))
    kernel = np.zeros((4, 4, n))
    if xc_type(xc) == 'LDA':
        eps, potential[0] = eval_xc(rho, xc=xc)
        kernel[0, 0] = eval_fxc(rho, xc=xc)
    else:
        if derivatives is None:
            derivatives = get_restricted_functional(xc).eval_second(rho, grad)
        eps, vr, vs, frr, frs, fss = derivatives[:6]
        potential[0] = vr
        potential[1:] = 2 * vs * grad
        kernel[0, 0] = frr
        kernel[0, 1:] = kernel[1:, 0] = 2 * frs * grad
        kernel[1:, 1:] = 4 * fss * grad[:, None] * grad[None, :] + 2 * vs * np.eye(3)[:, :, None]
    return rho * eps, potential, kernel


def mixed_gga_kernel(z, a, i, j, xc):
    """Bilinear GGA third derivative in Cartesian density variables.

    For each pair of variations a[i], a[j], return the variation of the
    potential. Include the mixed sigma term from the gradient dot product.
    """
    _, _, _, _, frs, fss, trrr, trrs, trss, tsss = xc
    rho, grad = a[:, 0], a[:, 1:]
    sigma1 = 2 * np.einsum('kg,xkg->xg', z[1:], grad)
    vs1 = frs * rho + fss * sigma1
    out = np.empty((len(i), 4, a.shape[-1]))
    for row, (p, q) in enumerate(zip(i, j)):
        rr = rho[p] * rho[q]
        rs = rho[p] * sigma1[q] + rho[q] * sigma1[p]
        ss = sigma1[p] * sigma1[q]
        sigma2 = 2 * np.einsum('kg,kg->g', grad[p], grad[q])
        out[row, 0] = trrr * rr + trrs * rs + trss * ss + frs * sigma2
        vs2 = trrs * rr + trss * rs + tsss * ss + fss * sigma2
        out[row, 1:] = 2 * (z[1:] * vs2 + grad[p] * vs1[q] + grad[q] * vs1[p])
    return out
