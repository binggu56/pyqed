#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct 28 00:01:55 2024

@author: bingg
"""

from pyqed.parallel import resolve_workers

import os
import re
import sys
import math
import ctypes
import multiprocessing as mp
import time
import hashlib
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from scipy.linalg.blas import dsyrk
from scipy.linalg import cython_blas as _ri_blas
import pyqed
_CYTHON_COMPILED = False
try:
    _CYTHON_COMPILED = bool(getattr(__import__("cython"), "compiled", False))
except ImportError:  # pragma: no cover - optional
    pass
njit = None


PI = math.pi
PI_1P5 = PI ** 1.5
ERI_PREFAC = 2.0 * (PI ** 2.5)

_NATIVE_PAR_SIGNATURES = None
_NATIVE_PAR_PAIRS = None
_NATIVE_PAR_PAIR_BOUNDS = None
_NATIVE_PAR_SCREEN_TOL = 0.0
_NATIVE_RI_AO_SIGNATURES = None
_NATIVE_RI_AUX_SIGNATURES = None
_NATIVE_RI_PAIR_BOUNDS = None
_NATIVE_RI_AUX_DIAG = None
_NATIVE_RI_SCREEN_TOL = 0.0
_NATIVE_RI_CY_PACKED = None
_NATIVE_RI_CY_AUX_PACKED = None
_NATIVE_RI_LAST_KERNEL_INFO = {}
_NUMBA_AVAILABLE = njit is not None
_NUMBA_DENSE_ERI_ENABLED = False
_BASIS_ACCEL = None
_OS_BLOCKED_MAX_NAO = 32
_CPP_CARTESIAN_MAX_L = 6
_basis_cy = None
_rys_cy = None
if os.environ.get("PYQED_LOAD_BASIS_CY", "1").strip().lower() in {"1", "true", "yes", "on"}:
    try:
        from . import _basis_cy
    except Exception:  # pragma: no cover - optional accelerator
        _basis_cy = None
    try:
        from . import _rys_cy
    except Exception:  # pragma: no cover - optional accelerator
        _rys_cy = None
try:
    from . import _integrals_cpp
except Exception:  # pragma: no cover - optional accelerator
    _integrals_cpp = None


def _env_flag(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _load_basis_accel():
    global _BASIS_ACCEL
    if _BASIS_ACCEL is not None:
        return _BASIS_ACCEL

    here = os.path.dirname(__file__)
    candidates = [
        os.path.join(here, "_basis_accel.dylib"),
        os.path.join(here, "_basis_accel.so"),
    ]
    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            lib = ctypes.CDLL(path)
            func = lib.compute_dense_eri
            func.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags=("C_CONTIGUOUS",)),
                np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS",)),
                np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS",)),
                np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS",)),
                np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags=("C_CONTIGUOUS",)),
                np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS",)),
                ctypes.c_double,
                np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags=("C_CONTIGUOUS", "WRITEABLE")),
                ctypes.POINTER(ctypes.c_longlong),
                ctypes.POINTER(ctypes.c_longlong),
            ]
            func.restype = ctypes.c_int
            _BASIS_ACCEL = lib
            return _BASIS_ACCEL
        except OSError:
            continue

    _BASIS_ACCEL = False
    return _BASIS_ACCEL

# @njit(float64(int64, int64, int64, float64, float64, float64), parallel=True)
@lru_cache(maxsize=65536)
def E(i: int, j:int, t:int, Qx:float, a:float, b:float):
    '''
    Recursive definition of Hermite Gaussian coefficients.

    Returns a float.
    a: orbital exponent on Gaussian 'a' (e.g. alpha in the text)
    b: orbital exponent on Gaussian 'b' (e.g. beta in the text)
    i,j: orbital angular momentum number on Gaussian 'a' and 'b'
    t: number nodes in Hermite (depends on type of integral,
    e.g. always zero for overlap integrals)
    Qx: distance between origins of Gaussian 'a' and 'b'

    Refs
        https://joshuagoings.com/assets/integrals.pdf
    '''
    p = a + b
    q = a*b/p
    if (t < 0) or (t > (i + j)):
        # out of bounds for t
        return 0.0
    elif i == j == t == 0:
        # base case
        return np.exp(-q*Qx*Qx) # K_AB
    elif j == 0:
        # decrement index i
        return (1/(2*p))*E(i-1,j,t-1,Qx,a,b) - \
        (q*Qx/a)*E(i-1,j,t,Qx,a,b) + \
        (t+1)*E(i-1,j,t+1,Qx,a,b)
    else:
        # decrement index j
        return (1/(2*p))*E(i,j-1,t-1,Qx,a,b) + \
        (q*Qx/b)*E(i,j-1,t,Qx,a,b) + \
        (t+1)*E(i,j-1,t+1,Qx,a,b)

def overlap(a,lmn1,A,b,lmn2,B):
    ''' Evaluates overlap integral between two Gaussians
    Returns a float.
    a: orbital exponent on Gaussian 'a' (e.g. alpha in the text)
    b: orbital exponent on Gaussian 'b' (e.g. beta in the text)
    lmn1: int tuple containing orbital angular momentum (e.g. (1,0,0))
    for Gaussian 'a'
    lmn2: int tuple containing orbital angular momentum for Gaussian 'b'
    A: list containing origin of Gaussian 'a', e.g. [1.0, 2.0, 0.0]
    B: list containing origin of Gaussian 'b'
    '''
    l1,m1,n1 = lmn1 # shell angular momentum on Gaussian 'a'
    l2,m2,n2 = lmn2 # shell angular momentum on Gaussian 'b'
    S1 = E(l1,l2,0,A[0]-B[0],a,b) # X
    S2 = E(m1,m2,0,A[1]-B[1],a,b) # Y
    S3 = E(n1,n2,0,A[2]-B[2],a,b) # Z
    return S1*S2*S3*((PI/(a+b))**1.5)

def S(a,b):
    '''Evaluates overlap between two contracted Gaussians
    Returns float.
    Arguments:
    a: contracted Gaussian 'a', BasisFunction object
    b: contracted Gaussian 'b', BasisFunction object
    '''
    s = 0.0
    for ia, wa in enumerate(a.prim_weights):
        for ib, wb in enumerate(b.prim_weights):
            s += wa*wb*\
                overlap(a.exps[ia],a.shell,a.origin,
                b.exps[ib],b.shell,b.origin)
    return s


def cross_overlap(mol_bra, mol_ket):
    """Contracted Gaussian cross-geometry overlap in each molecule's AO basis.

    Bra and ket may have different geometries, basis sizes, and Cartesian/
    spherical conventions. Primitive normalization is carried by the existing
    contraction weights. No external integral engine is used.
    """
    basis_bra, transform_bra = mol_bra._cart_basis()
    basis_ket, transform_ket = mol_ket._cart_basis()
    matrix = np.empty((len(basis_bra), len(basis_ket)))
    for i, bra in enumerate(basis_bra):
        for j, ket in enumerate(basis_ket):
            matrix[i, j] = S(bra, ket)
    if transform_bra is not None:
        matrix = transform_bra.T @ matrix
    if transform_ket is not None:
        matrix = matrix @ transform_ket
    return matrix


from scipy.special import factorial2
from scipy.special import hyp1f1


# @jit(int64(int64))
def fact2(n: int):
    """
    double factorial n!!

    Parameters
    ----------
    n : int
        int.

    Raises
    ------
    ValueError
        DESCRIPTION.

    Returns
    -------
    TYPE
        DESCRIPTION.

    """
    if n >= 0:
        return factorial2(n)
    elif n % 2:
        return (-1)**(abs(n+1)//2) * 1/factorial2(abs(n+2))
    else:
        raise ValueError('Factorial2 is not defined for negative even number.')


# @jit
@lru_cache(maxsize=16384)
def boys(n,T):
    return hyp1f1(n+0.5,n+1.5,-T)/(2.0*n+1.0)

class ContractedGaussian(object):
    ''' A class that contains all contracted Gaussian basis function data
    Attributes:
    origin: array/list containing the coordinates of the Gaussian origin
    shell: tuple of angular momentum
    exps: list of primitive Gaussian exponents
    coefs: list of primitive Gaussian coefficients
    norm: list of normalization factors for Gaussian primitives
    '''
    def __init__(
        self,
        origin=None,
        shell=(0, 0, 0),
        exps=None,
        coefs=None,
        norm=None,
        prim_weights=None,
        normalize=True,
    ):
        if origin is None:
            origin = [0.0, 0.0, 0.0]
        if exps is None:
            exps = []
        if coefs is None:
            coefs = []
        self.origin = np.asarray(origin)
        self.shell = tuple(int(x) for x in shell)
        self.exps = np.asarray(exps, dtype=float)
        self.coefs = np.asarray(coefs, dtype=float).copy()
        if normalize:
            self.norm = None
            self.prim_weights = None
            self.normalize()
        else:
            if norm is None or prim_weights is None:
                raise ValueError("norm and prim_weights are required when normalize=False.")
            self.norm = np.asarray(norm, dtype=float).copy()
            self.prim_weights = np.asarray(prim_weights, dtype=float).copy()

    def normalize(self):
        ''' Routine to normalize the basis functions, in case they
        do not integrate to unity.
        '''
        l,m,n = self.shell
        L = l+m+n

        # self.norm is a list of length equal to number primitives
        # normalize primitives first (PGBFs)
        self.norm = np.sqrt(np.power(2,2*(l+m+n)+1.5)*np.power(self.exps,l+m+n+1.5)/fact2(2*l-1)/fact2(2*m-1)/fact2(2*n-1)/PI_1P5)
        # now normalize the contracted basis functions (CGBFs)
        # Eq. 1.44 of Valeev integral whitepaper
        prefactor = PI_1P5 * fact2(2*l - 1)*fact2(2*m-1)*fact2(2*n - 1)/np.power(2.0,L)

        N = 0.0
        num_exps = len(self.exps)

        for ia in range(num_exps):
            for ib in range(num_exps):
                N += self.norm[ia]*self.norm[ib]*self.coefs[ia]*self.coefs[ib]/np.power(self.exps[ia] + self.exps[ib],L+1.5)

        # print(prefactor, N)

        N = N * prefactor
        N = np.power(N,-0.5)
        for ia in range(num_exps):
            self.coefs[ia] *= N
        self.prim_weights = self.norm * self.coefs


@lru_cache(maxsize=8192)
def _normalized_contracted_gaussian_template(shell, exps, coefs):
    """Return normalized contraction arrays independent of the AO center."""
    gto = ContractedGaussian(
        origin=(0.0, 0.0, 0.0),
        shell=tuple(int(x) for x in shell),
        exps=np.asarray(exps, dtype=float),
        coefs=np.asarray(coefs, dtype=float),
    )
    return (
        tuple(float(x) for x in gto.exps),
        tuple(float(x) for x in gto.coefs),
        tuple(float(x) for x in gto.norm),
        tuple(float(x) for x in gto.prim_weights),
    )

def kinetic(a,lmn1,A,b,lmn2,B):
    ''' Evaluates kinetic energy integral between two Gaussians
    Returns a float.
    a: orbital exponent on Gaussian 'a' (e.g. alpha in the text)
    b: orbital exponent on Gaussian 'b' (e.g. beta in the text)
    lmn1: int tuple containing orbital angular momentum (e.g. (1,0,0))
    for Gaussian 'a'
    lmn2: int tuple containing orbital angular momentum for Gaussian 'b'
    A: list containing origin of Gaussian 'a', e.g. [1.0, 2.0, 0.0]
    B: list containing origin of Gaussian 'b'
    '''
    l1,m1,n1 = lmn1
    l2,m2,n2 = lmn2
    term0 = b*(2*(l2+m2+n2)+3)*\
    overlap(a,(l1,m1,n1),A,b,(l2,m2,n2),B)
    term1 = -2*np.power(b,2)*\
    (overlap(a,(l1,m1,n1),A,b,(l2+2,m2,n2),B) +
    overlap(a,(l1,m1,n1),A,b,(l2,m2+2,n2),B) +
    overlap(a,(l1,m1,n1),A,b,(l2,m2,n2+2),B))
    term2 = -0.5*(l2*(l2-1)*overlap(a,(l1,m1,n1),A,b,(l2-2,m2,n2),B) +
        m2*(m2-1)*overlap(a,(l1,m1,n1),A,b,(l2,m2-2,n2),B) +
        n2*(n2-1)*overlap(a,(l1,m1,n1),A,b,(l2,m2,n2-2),B))

    return term0+term1+term2

def T(a,b):
    '''Evaluates kinetic energy between two contracted Gaussians
    Returns float.
    Arguments:
    a: contracted Gaussian 'a', BasisFunction object
    b: contracted Gaussian 'b', BasisFunction object
    '''
    t = 0.0
    for ia, wa in enumerate(a.prim_weights):
        for ib, wb in enumerate(b.prim_weights):
            t += wa*wb*\
            kinetic(a.exps[ia],a.shell,a.origin,\
            b.exps[ib],b.shell,b.origin)
    return t

# @jit
@lru_cache(maxsize=131072)
def R(t,u,v,n,p,PCx,PCy,PCz,RPC):
    ''' Returns the Coulomb auxiliary Hermite integrals
    Returns a float.
    Arguments:
    t,u,v: order of Coulomb Hermite derivative in x,y,z
    (see defs in Helgaker and Taylor)
    n: order of Boys function
    PCx,y,z: Cartesian vector distance between Gaussian
    composite center P and nuclear center C
    RPC: Distance between P and C
    '''
    T = p*RPC*RPC
    val = 0.0
    if t == u == v == 0:
        val += np.power(-2*p,n)*boys(n,T)
    elif t == u == 0:
        if v > 1:
            val += (v-1)*R(t,u,v-2,n+1,p,PCx,PCy,PCz,RPC)
        val += PCz*R(t,u,v-1,n+1,p,PCx,PCy,PCz,RPC)
    elif t == 0:
        if u > 1:
            val += (u-1)*R(t,u-2,v,n+1,p,PCx,PCy,PCz,RPC)
        val += PCy*R(t,u-1,v,n+1,p,PCx,PCy,PCz,RPC)
    else:
        if t > 1:
            val += (t-1)*R(t-2,u,v,n+1,p,PCx,PCy,PCz,RPC)
        val += PCx*R(t-1,u,v,n+1,p,PCx,PCy,PCz,RPC)
    return val

def gaussian_product_center(a,A,b,B):
    return (a*A+b*B)/(a+b)


@lru_cache(maxsize=65536)
def _nuclear_attraction_cached(a,l1,m1,n1,Ax,Ay,Az,b,l2,m2,n2,Bx,By,Bz,Cx,Cy,Cz):
    p = a + b
    px = (a * Ax + b * Bx) / p
    py = (a * Ay + b * By) / p
    pz = (a * Az + b * Bz) / p
    dx = px - Cx
    dy = py - Cy
    dz = pz - Cz
    rpc = math.sqrt(dx * dx + dy * dy + dz * dz)

    val = 0.0
    abx = Ax - Bx
    aby = Ay - By
    abz = Az - Bz
    for t in range(l1 + l2 + 1):
        ex = E(l1, l2, t, abx, a, b)
        for u in range(m1 + m2 + 1):
            exy = ex * E(m1, m2, u, aby, a, b)
            for v in range(n1 + n2 + 1):
                val += exy * E(n1, n2, v, abz, a, b) * R(t, u, v, 0, p, dx, dy, dz, rpc)

    return val * (2.0 * PI / p)


def nuclear_attraction(a,lmn1,A,b,lmn2,B,C):
    ''' Evaluates kinetic energy integral between two Gaussians
    Returns a float.
    a: orbital exponent on Gaussian 'a' (e.g. alpha in the text)
    b: orbital exponent on Gaussian 'b' (e.g. beta in the text)
    lmn1: int tuple containing orbital angular momentum (e.g. (1,0,0))
    for Gaussian 'a'
    lmn2: int tuple containing orbital angular momentum for Gaussian 'b'
    A: list containing origin of Gaussian 'a', e.g. [1.0, 2.0, 0.0]
    B: list containing origin of Gaussian 'b'
    C: list containing origin of nuclear center 'C'
    '''
    l1,m1,n1 = lmn1
    l2,m2,n2 = lmn2
    return _nuclear_attraction_cached(
        a, l1, m1, n1, A[0], A[1], A[2],
        b, l2, m2, n2, B[0], B[1], B[2],
        C[0], C[1], C[2],
    )




def point_charge(a,b,C):
    '''Evaluates electron-nuclear attraction

    $%overlap between two contracted Gaussians

    Returns float.
    Arguments:
    a: contracted Gaussian 'a', BasisFunction object
    b: contracted Gaussian 'b', BasisFunction object
    C: center of nucleus
    '''
    v = 0.0
    for ia, wa in enumerate(a.prim_weights):
        for ib, wb in enumerate(b.prim_weights):
            v += wa*wb*\
                nuclear_attraction(a.exps[ia],a.shell,a.origin,
                b.exps[ib],b.shell,b.origin,C)
    return v


@lru_cache(maxsize=1048576)
def _electron_repulsion_cached(
    a,l1,m1,n1,Ax,Ay,Az,
    b,l2,m2,n2,Bx,By,Bz,
    c,l3,m3,n3,Cx,Cy,Cz,
    d,l4,m4,n4,Dx,Dy,Dz,
):
    p = a + b
    q = c + d
    alpha = p * q / (p + q)

    px = (a * Ax + b * Bx) / p
    py = (a * Ay + b * By) / p
    pz = (a * Az + b * Bz) / p
    qx = (c * Cx + d * Dx) / q
    qy = (c * Cy + d * Dy) / q
    qz = (c * Cz + d * Dz) / q
    dx = px - qx
    dy = py - qy
    dz = pz - qz
    rpq = math.sqrt(dx * dx + dy * dy + dz * dz)

    abx = Ax - Bx
    aby = Ay - By
    abz = Az - Bz
    cdx = Cx - Dx
    cdy = Cy - Dy
    cdz = Cz - Dz

    val = 0.0
    for t in range(l1 + l2 + 1):
        ex_ab = E(l1, l2, t, abx, a, b)
        for u in range(m1 + m2 + 1):
            exy_ab = ex_ab * E(m1, m2, u, aby, a, b)
            for v in range(n1 + n2 + 1):
                xyz_ab = exy_ab * E(n1, n2, v, abz, a, b)
                for tau in range(l3 + l4 + 1):
                    ex_cd = E(l3, l4, tau, cdx, c, d)
                    for nu in range(m3 + m4 + 1):
                        exy_cd = ex_cd * E(m3, m4, nu, cdy, c, d)
                        for phi in range(n3 + n4 + 1):
                            sign = -1.0 if ((tau + nu + phi) & 1) else 1.0
                            val += (
                                xyz_ab
                                * exy_cd
                                * E(n3, n4, phi, cdz, c, d)
                                * sign
                                * R(t + tau, u + nu, v + phi, 0, alpha, dx, dy, dz, rpq)
                            )

    return val * (ERI_PREFAC / (p * q * math.sqrt(p + q)))


def electron_repulsion(a,lmn1,A,b,lmn2,B,c,lmn3,C,d,lmn4,D):
    ''' Evaluates kinetic energy integral between two Gaussians
    Returns a float.
    a,b,c,d: orbital exponent on Gaussian 'a','b','c','d'
    lmn1,lmn2
    lmn3,lmn4: int tuple containing orbital angular momentum
    for Gaussian 'a','b','c','d', respectively
    A,B,C,D: list containing origin of Gaussian 'a','b','c','d'
    '''
    l1,m1,n1 = lmn1
    l2,m2,n2 = lmn2
    l3,m3,n3 = lmn3
    l4,m4,n4 = lmn4
    return _electron_repulsion_cached(
        a, l1, m1, n1, A[0], A[1], A[2],
        b, l2, m2, n2, B[0], B[1], B[2],
        c, l3, m3, n3, C[0], C[1], C[2],
        d, l4, m4, n4, D[0], D[1], D[2],
    )

def ERI(a,b,c,d):
    '''Evaluates overlap between two contracted Gaussians
    Returns float.
    Arguments:
    a: contracted Gaussian 'a', BasisFunction object
    b: contracted Gaussian 'b', BasisFunction object
    c: contracted Gaussian 'b', BasisFunction object
    d: contracted Gaussian 'b', BasisFunction object
    '''
    eri = 0.0
    for ja, wa in enumerate(a.prim_weights):
        for jb, wb in enumerate(b.prim_weights):
            for jc, wc in enumerate(c.prim_weights):
                for jd, wd in enumerate(d.prim_weights):
                    eri += wa*wb*wc*wd*\
                    electron_repulsion(a.exps[ja],a.shell,a.origin,\
                    b.exps[jb],b.shell,b.origin,\
                    c.exps[jc],c.shell,c.origin,\
                    d.exps[jd],d.shell,d.origin)
    return eri


@lru_cache(maxsize=262144)
def _single_gaussian_coulomb_cached(
    a,l1,m1,n1,Ax,Ay,Az,
    b,l2,m2,n2,Bx,By,Bz,
):
    p = a
    q = b
    alpha = p * q / (p + q)
    dx = Ax - Bx
    dy = Ay - By
    dz = Az - Bz
    rab = math.sqrt(dx * dx + dy * dy + dz * dz)

    val = 0.0
    for t in range(l1 + 1):
        ex_a = E(l1, 0, t, 0.0, a, 0.0)
        for u in range(m1 + 1):
            exy_a = ex_a * E(m1, 0, u, 0.0, a, 0.0)
            for v in range(n1 + 1):
                xyz_a = exy_a * E(n1, 0, v, 0.0, a, 0.0)
                for tau in range(l2 + 1):
                    ex_b = E(l2, 0, tau, 0.0, b, 0.0)
                    for nu in range(m2 + 1):
                        exy_b = ex_b * E(m2, 0, nu, 0.0, b, 0.0)
                        for phi in range(n2 + 1):
                            sign = -1.0 if ((tau + nu + phi) & 1) else 1.0
                            val += (
                                xyz_a
                                * exy_b
                                * E(n2, 0, phi, 0.0, b, 0.0)
                                * sign
                                * R(t + tau, u + nu, v + phi, 0, alpha, dx, dy, dz, rab)
                            )

    return val * (ERI_PREFAC / (p * q * math.sqrt(p + q)))


def single_gaussian_coulomb(a, lmn1, A, b, lmn2, B):
    """Coulomb integral between two primitive Cartesian Gaussians."""
    l1, m1, n1 = lmn1
    l2, m2, n2 = lmn2
    return _single_gaussian_coulomb_cached(
        a, l1, m1, n1, A[0], A[1], A[2],
        b, l2, m2, n2, B[0], B[1], B[2],
    )


@lru_cache(maxsize=262144)
def _three_center_coulomb_cached(
    a,l1,m1,n1,Ax,Ay,Az,
    b,l2,m2,n2,Bx,By,Bz,
    c,l3,m3,n3,Cx,Cy,Cz,
):
    p = a + b
    q = c
    alpha = p * q / (p + q)
    px = (a * Ax + b * Bx) / p
    py = (a * Ay + b * By) / p
    pz = (a * Az + b * Bz) / p
    dx = px - Cx
    dy = py - Cy
    dz = pz - Cz
    rpc = math.sqrt(dx * dx + dy * dy + dz * dz)

    abx = Ax - Bx
    aby = Ay - By
    abz = Az - Bz

    val = 0.0
    for t in range(l1 + l2 + 1):
        ex_ab = E(l1, l2, t, abx, a, b)
        for u in range(m1 + m2 + 1):
            exy_ab = ex_ab * E(m1, m2, u, aby, a, b)
            for v in range(n1 + n2 + 1):
                xyz_ab = exy_ab * E(n1, n2, v, abz, a, b)
                for tau in range(l3 + 1):
                    ex_c = E(l3, 0, tau, 0.0, c, 0.0)
                    for nu in range(m3 + 1):
                        exy_c = ex_c * E(m3, 0, nu, 0.0, c, 0.0)
                        for phi in range(n3 + 1):
                            sign = -1.0 if ((tau + nu + phi) & 1) else 1.0
                            val += (
                                xyz_ab
                                * exy_c
                                * E(n3, 0, phi, 0.0, c, 0.0)
                                * sign
                                * R(t + tau, u + nu, v + phi, 0, alpha, dx, dy, dz, rpc)
                            )

    return val * (ERI_PREFAC / (p * q * math.sqrt(p + q)))


def three_center_coulomb(a, lmn1, A, b, lmn2, B, c, lmn3, C):
    """Primitive three-center Coulomb integral ``(ab|c)``."""
    l1, m1, n1 = lmn1
    l2, m2, n2 = lmn2
    l3, m3, n3 = lmn3
    return _three_center_coulomb_cached(
        a, l1, m1, n1, A[0], A[1], A[2],
        b, l2, m2, n2, B[0], B[1], B[2],
        c, l3, m3, n3, C[0], C[1], C[2],
    )


def two_center_coulomb(a, b):
    """Contracted auxiliary Coulomb metric element ``(a|b)``."""
    val = 0.0
    for ia, wa in enumerate(a.prim_weights):
        for ib, wb in enumerate(b.prim_weights):
            val += (
                wa
                * wb
                * single_gaussian_coulomb(
                    a.exps[ia], a.shell, a.origin,
                    b.exps[ib], b.shell, b.origin,
                )
            )
    return val


def three_center_eri(a, b, c):
    """Contracted three-center Coulomb integral ``(ab|c)``."""
    val = 0.0
    for ia, wa in enumerate(a.prim_weights):
        for ib, wb in enumerate(b.prim_weights):
            for ic, wc in enumerate(c.prim_weights):
                val += (
                    wa
                    * wb
                    * wc
                    * three_center_coulomb(
                        a.exps[ia], a.shell, a.origin,
                        b.exps[ib], b.shell, b.origin,
                        c.exps[ic], c.shell, c.origin,
                    )
                )
    return val


def _basis_signature(basis_fn):
    return (
        tuple(int(x) for x in basis_fn.shell),
        tuple(float(x) for x in basis_fn.origin),
        tuple(float(x) for x in basis_fn.exps),
        tuple(float(x) for x in basis_fn.prim_weights),
    )


def _canonical_quartet_signature(sig_a, sig_b, sig_c, sig_d):
    pair_ab = (sig_a, sig_b) if sig_a <= sig_b else (sig_b, sig_a)
    pair_cd = (sig_c, sig_d) if sig_c <= sig_d else (sig_d, sig_c)
    if pair_ab <= pair_cd:
        return pair_ab + pair_cd
    return pair_cd + pair_ab


def _signatures_are_sp_only(signatures):
    for shell, _origin, _exps, _weights in signatures:
        shell = tuple(int(x) for x in shell)
        if shell == (0, 0, 0):
            continue
        if shell in {(1, 0, 0), (0, 1, 0), (0, 0, 1)}:
            continue
        return False
    return True


def _signatures_max_l(signatures):
    if not signatures:
        return 0
    return max(sum(int(x) for x in sig[0]) for sig in signatures)


def _cpp_dense_eri_available():
    return _integrals_cpp is not None and hasattr(_integrals_cpp, "compute_dense_eri_cartesian")


def _cpp_dense_eri_supported(signatures, max_l=_CPP_CARTESIAN_MAX_L):
    return _cpp_dense_eri_available() and _signatures_max_l(signatures) <= int(max_l)


def _cpp_s8_eri_supported(signatures, max_l=_CPP_CARTESIAN_MAX_L):
    return (
        _integrals_cpp is not None
        and hasattr(_integrals_cpp, "compute_eri_s8_cartesian")
        and _signatures_max_l(signatures) <= int(max_l)
    )


def _cpp_direct_eri_supported(signatures, max_l=_CPP_CARTESIAN_MAX_L):
    return (
        _integrals_cpp is not None
        and hasattr(_integrals_cpp, "direct_jk_cartesian")
        and _signatures_max_l(signatures) <= int(max_l)
    )


def _normalize_eri_backend(requested):
    requested = str(requested).strip().lower().replace("_", "-")
    aliases = {"c++": "cpp", "reference": "python"}
    requested = aliases.get(requested, requested)
    if requested not in {"auto", "cpp", "rys", "python"}:
        raise ValueError("eri_backend must be 'auto', 'cpp', 'rys', or 'python'.")
    return requested


def _reference_integrals_requested(mol, eri_backend=None):
    if eri_backend is None:
        eri_backend = getattr(
            mol,
            "builtin_eri_backend",
            getattr(mol, "native_eri_backend", "auto"),
        )
    if _normalize_eri_backend(eri_backend) == "python":
        return True
    ri_backend = str(
        getattr(
            mol,
            "builtin_ri_tensor_backend",
            getattr(mol, "native_ri_tensor_backend", "auto"),
        )
    ).strip().lower().replace("_", "-")
    return ri_backend in {"python", "serial"}


def _compiled_integral_error(component):
    return RuntimeError(
        f"The compiled {component} accelerator is unavailable. Install a platform "
        "wheel or build PyQED with a supported C/C++ toolchain. For an explicit "
        "slow reference calculation, select eri_backend='python' (and "
        "ri_tensor_backend='python' for RI)."
    )


def _resolve_eri_backend(requested, signatures, operation="dense"):
    requested = _normalize_eri_backend(requested)
    if operation not in {"dense", "direct", "factors"}:
        raise ValueError("Unknown ERI backend operation.")

    if requested == "auto":
        if operation == "direct":
            if _cpp_direct_eri_supported(signatures):
                return "cpp"
            raise _compiled_integral_error("direct J/K")
        if _cpp_dense_eri_supported(signatures):
            return "cpp"
        max_l = _signatures_max_l(signatures)
        raise RuntimeError(
            "The compiled ERI accelerator is unavailable or does not support "
            f"the requested basis (max angular momentum {max_l}; supported "
            f"maximum {_CPP_CARTESIAN_MAX_L}). Select eri_backend='python' only "
            "for an explicit slow reference calculation."
        )

    if requested == "cpp":
        supported = (
            _cpp_direct_eri_supported(signatures)
            if operation == "direct"
            else _cpp_dense_eri_supported(signatures)
        )
        if not supported:
            max_l = _signatures_max_l(signatures)
            raise RuntimeError(
                f"The C++ {operation} ERI kernel is unavailable or does not support "
                f"the requested basis (max angular momentum {max_l}; "
                f"supported maximum {_CPP_CARTESIAN_MAX_L})."
            )
        return "cpp"

    if operation == "direct":
        if requested == "rys":
            if _rys_cy is None or not hasattr(_rys_cy, "direct_jk_spherical_sp_rys"):
                raise RuntimeError("The compiled Rys direct-J/K kernel is unavailable.")
            return "rys"
        raise ValueError("Direct JK supports eri_backend='auto', 'cpp', or 'rys'.")
    if requested == "rys":
        if _rys_cy is None or not hasattr(_rys_cy, "compute_dense_eri_blocked_rys"):
            raise _compiled_integral_error("Rys ERI")
        if not _signatures_are_sp_only(signatures):
            raise RuntimeError("The production Rys ERI backend currently supports only Cartesian s/p bases.")
    return requested


@lru_cache(maxsize=262144)
def _contracted_eri_from_signatures_cached(sig_a, sig_b, sig_c, sig_d):
    shell_a, origin_a, exps_a, weights_a = sig_a
    shell_b, origin_b, exps_b, weights_b = sig_b
    shell_c, origin_c, exps_c, weights_c = sig_c
    shell_d, origin_d, exps_d, weights_d = sig_d

    eri = 0.0
    for ja, wa in enumerate(weights_a):
        for jb, wb in enumerate(weights_b):
            for jc, wc in enumerate(weights_c):
                for jd, wd in enumerate(weights_d):
                    eri += wa * wb * wc * wd * _electron_repulsion_cached(
                        exps_a[ja], shell_a[0], shell_a[1], shell_a[2], origin_a[0], origin_a[1], origin_a[2],
                        exps_b[jb], shell_b[0], shell_b[1], shell_b[2], origin_b[0], origin_b[1], origin_b[2],
                        exps_c[jc], shell_c[0], shell_c[1], shell_c[2], origin_c[0], origin_c[1], origin_c[2],
                        exps_d[jd], shell_d[0], shell_d[1], shell_d[2], origin_d[0], origin_d[1], origin_d[2],
                    )
    return eri


def _contracted_eri_from_signatures(sig_a, sig_b, sig_c, sig_d):
    return _contracted_eri_from_signatures_cached(
        *_canonical_quartet_signature(sig_a, sig_b, sig_c, sig_d)
    )


@lru_cache(maxsize=262144)
def _contracted_two_center_coulomb_from_signatures_cached(sig_a, sig_b):
    shell_a, origin_a, exps_a, weights_a = sig_a
    shell_b, origin_b, exps_b, weights_b = sig_b

    val = 0.0
    for ia, wa in enumerate(weights_a):
        for ib, wb in enumerate(weights_b):
            val += wa * wb * _single_gaussian_coulomb_cached(
                exps_a[ia], shell_a[0], shell_a[1], shell_a[2], origin_a[0], origin_a[1], origin_a[2],
                exps_b[ib], shell_b[0], shell_b[1], shell_b[2], origin_b[0], origin_b[1], origin_b[2],
            )
    return val


def _contracted_two_center_coulomb_from_signatures(sig_a, sig_b):
    if sig_b < sig_a:
        sig_a, sig_b = sig_b, sig_a
    return _contracted_two_center_coulomb_from_signatures_cached(sig_a, sig_b)


@lru_cache(maxsize=524288)
def _contracted_three_center_from_signatures_cached(sig_a, sig_b, sig_c):
    shell_a, origin_a, exps_a, weights_a = sig_a
    shell_b, origin_b, exps_b, weights_b = sig_b
    shell_c, origin_c, exps_c, weights_c = sig_c

    val = 0.0
    for ia, wa in enumerate(weights_a):
        for ib, wb in enumerate(weights_b):
            for ic, wc in enumerate(weights_c):
                val += wa * wb * wc * _three_center_coulomb_cached(
                    exps_a[ia], shell_a[0], shell_a[1], shell_a[2], origin_a[0], origin_a[1], origin_a[2],
                    exps_b[ib], shell_b[0], shell_b[1], shell_b[2], origin_b[0], origin_b[1], origin_b[2],
                    exps_c[ic], shell_c[0], shell_c[1], shell_c[2], origin_c[0], origin_c[1], origin_c[2],
                )
    return val


def _contracted_three_center_from_signatures(sig_a, sig_b, sig_c):
    if sig_b < sig_a:
        sig_a, sig_b = sig_b, sig_a
    return _contracted_three_center_from_signatures_cached(sig_a, sig_b, sig_c)


@lru_cache(maxsize=4096)
def _active_primitives(exponents, coefficients):
    exponents = np.asarray(exponents, dtype=np.float64)
    coefficients = np.asarray(coefficients, dtype=np.float64)
    if exponents.shape != coefficients.shape:
        raise ValueError("Primitive exponents and weights must have matching shapes.")
    active = coefficients != 0.0
    exponents, coefficients = exponents[active], coefficients[active]
    exponents.flags.writeable = coefficients.flags.writeable = False
    return exponents, coefficients


def _pack_signatures_for_numba(signatures):
    nsig = len(signatures)
    packed_primitives = []
    for _, _, sig_exps, sig_weights in signatures:
        packed_primitives.append(_active_primitives(tuple(sig_exps), tuple(sig_weights)))

    max_prim = max((len(item[0]) for item in packed_primitives), default=0)
    shells = np.zeros((nsig, 3), dtype=np.int64)
    origins = np.zeros((nsig, 3), dtype=np.float64)
    exps = np.zeros((nsig, max_prim), dtype=np.float64)
    weights = np.zeros((nsig, max_prim), dtype=np.float64)
    nprim = np.zeros((nsig,), dtype=np.int64)

    for idx, sig in enumerate(signatures):
        shell, origin, _, _ = sig
        sig_exps, sig_weights = packed_primitives[idx]
        shells[idx, :] = np.asarray(shell, dtype=np.int64)
        origins[idx, :] = np.asarray(origin, dtype=np.float64)
        n = len(sig_exps)
        nprim[idx] = n
        exps[idx, :n] = sig_exps
        weights[idx, :n] = sig_weights

    return shells, origins, exps, weights, nprim


def _compute_dense_eri_serial_c(signatures, pair_bounds, screen_tol):
    lib = _load_basis_accel()
    if not lib:
        return None

    shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
    nao = len(signatures)
    max_prim = exps.shape[1]
    eri = np.zeros((nao, nao, nao, nao), dtype=np.float64)
    computed = ctypes.c_longlong(0)
    skipped = ctypes.c_longlong(0)
    status = lib.compute_dense_eri(
        int(nao),
        int(max_prim),
        np.ascontiguousarray(shells.reshape(-1), dtype=np.int64),
        np.ascontiguousarray(origins.reshape(-1), dtype=np.float64),
        np.ascontiguousarray(exps.reshape(-1), dtype=np.float64),
        np.ascontiguousarray(weights.reshape(-1), dtype=np.float64),
        np.ascontiguousarray(nprim.reshape(-1), dtype=np.int64),
        np.ascontiguousarray(np.asarray(pair_bounds, dtype=np.float64).reshape(-1)),
        float(screen_tol),
        eri.reshape(-1),
        ctypes.byref(computed),
        ctypes.byref(skipped),
    )
    if status != 0:
        return None
    return eri, int(computed.value), int(skipped.value)


def _compute_dense_eri_serial_cython(signatures, pair_bounds, screen_tol):
    if _basis_cy is None:
        return None

    shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
    try:
        eri, computed, skipped = _basis_cy.compute_dense_eri(
            np.ascontiguousarray(shells, dtype=np.int64),
            np.ascontiguousarray(origins, dtype=np.float64),
            np.ascontiguousarray(exps, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
            np.ascontiguousarray(nprim, dtype=np.int64),
            np.ascontiguousarray(pair_bounds, dtype=np.float64),
            float(screen_tol),
        )
    except Exception:
        return None
    return np.asarray(eri, dtype=np.float64), int(computed), int(skipped)


def _compute_dense_eri_serial_cython_blocked(signatures, pair_bounds, screen_tol):
    if _basis_cy is None:
        return None

    shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
    shell_blocks = _contiguous_shell_blocks_from_signatures(signatures)
    shell_starts = np.asarray([start for start, _ in shell_blocks], dtype=np.int64)
    shell_stops = np.asarray([stop for _, stop in shell_blocks], dtype=np.int64)
    try:
        eri, computed, skipped = _basis_cy.compute_dense_eri_blocked(
            np.ascontiguousarray(shells, dtype=np.int64),
            np.ascontiguousarray(origins, dtype=np.float64),
            np.ascontiguousarray(exps, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
            np.ascontiguousarray(nprim, dtype=np.int64),
            np.ascontiguousarray(pair_bounds, dtype=np.float64),
            np.ascontiguousarray(shell_starts, dtype=np.int64),
            np.ascontiguousarray(shell_stops, dtype=np.int64),
            float(screen_tol),
        )
    except Exception:
        return None
    return np.asarray(eri, dtype=np.float64), int(computed), int(skipped)


def _compute_dense_eri_serial_cpp_ssss(signatures, pair_bounds, screen_tol):
    if _integrals_cpp is None:
        return None
    if not all(tuple(int(x) for x in sig[0]) == (0, 0, 0) for sig in signatures):
        return None

    shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
    try:
        eri, computed, skipped = _integrals_cpp.compute_dense_eri_ssss(
            np.ascontiguousarray(shells, dtype=np.int64),
            np.ascontiguousarray(origins, dtype=np.float64),
            np.ascontiguousarray(exps, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
            np.ascontiguousarray(nprim, dtype=np.int64),
            np.ascontiguousarray(pair_bounds, dtype=np.float64),
            float(screen_tol),
        )
    except Exception:
        return None
    return np.asarray(eri, dtype=np.float64), int(computed), int(skipped)


def _compute_dense_eri_serial_cpp_cartesian(
    signatures,
    pair_bounds,
    screen_tol,
    max_l=_CPP_CARTESIAN_MAX_L,
    workers=None,
):
    workers = resolve_workers(workers)
    if not _cpp_dense_eri_available():
        return None
    if _signatures_max_l(signatures) > int(max_l):
        return None

    shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
    try:
        eri, computed, skipped = _integrals_cpp.compute_dense_eri_cartesian(
            np.ascontiguousarray(shells, dtype=np.int64),
            np.ascontiguousarray(origins, dtype=np.float64),
            np.ascontiguousarray(exps, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
            np.ascontiguousarray(nprim, dtype=np.int64),
            np.ascontiguousarray(pair_bounds, dtype=np.float64),
            float(screen_tol),
            int(max_l),
            int(max(1, workers)),
        )
    except Exception:
        return None
    return np.asarray(eri, dtype=np.float64), int(computed), int(skipped)


def _compute_eri_s8_cpp_cartesian(
    signatures,
    pair_bounds,
    screen_tol,
    max_l=_CPP_CARTESIAN_MAX_L,
    workers=None,
):
    workers = resolve_workers(workers)
    if _integrals_cpp is None or not hasattr(_integrals_cpp, "compute_eri_s8_cartesian"):
        return None
    if _signatures_max_l(signatures) > int(max_l):
        return None

    shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
    try:
        eri_s8, computed, skipped = _integrals_cpp.compute_eri_s8_cartesian(
            np.ascontiguousarray(shells, dtype=np.int64),
            np.ascontiguousarray(origins, dtype=np.float64),
            np.ascontiguousarray(exps, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
            np.ascontiguousarray(nprim, dtype=np.int64),
            np.ascontiguousarray(pair_bounds, dtype=np.float64),
            float(screen_tol),
            int(max_l),
            int(max(1, workers)),
        )
    except Exception:
        return None
    return np.asarray(eri_s8, dtype=np.float64), int(computed), int(skipped)


def direct_jk_cartesian_cpp(
    shells,
    origins,
    exps,
    weights,
    nprim,
    pair_bounds,
    dm,
    screen_tol=0.0,
    workers=None,
    max_l=_CPP_CARTESIAN_MAX_L,
):
    workers = resolve_workers(workers)
    if (
        _integrals_cpp is None
        or not hasattr(_integrals_cpp, "direct_jk_cartesian")
        or np.iscomplexobj(dm)
    ):
        return None
    try:
        vj, vk, computed, skipped = _integrals_cpp.direct_jk_cartesian(
            np.ascontiguousarray(shells, dtype=np.int64),
            np.ascontiguousarray(origins, dtype=np.float64),
            np.ascontiguousarray(exps, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
            np.ascontiguousarray(nprim, dtype=np.int64),
            np.ascontiguousarray(pair_bounds, dtype=np.float64),
            np.ascontiguousarray(dm, dtype=np.float64),
            float(screen_tol),
            int(max_l),
            int(max(1, workers)),
        )
    except Exception:
        return None
    return (
        np.asarray(vj, dtype=np.float64),
        np.asarray(vk, dtype=np.float64),
        int(computed),
        int(skipped),
    )


def direct_jk_spherical_cpp(
    shells,
    origins,
    exps,
    weights,
    nprim,
    pair_bounds,
    transform,
    dm,
    screen_tol=0.0,
    workers=None,
    max_l=_CPP_CARTESIAN_MAX_L,
    rys_max_rank=-1,
    native_plan=None,
    symmetric_density=None,
):
    workers = resolve_workers(workers)
    if (
        _integrals_cpp is None
        or not hasattr(_integrals_cpp, "direct_jk_spherical")
        or np.iscomplexobj(dm)
    ):
        return None
    use_rys = int(rys_max_rank) >= 0
    dm_c = np.ascontiguousarray(dm, dtype=np.float64)
    try:
        if (
            native_plan is not None
            and hasattr(_integrals_cpp, "direct_jk_spherical_plan")
        ):
            symmetric_hint = -1 if symmetric_density is None else int(bool(symmetric_density))
            vj, vk, computed, skipped = _integrals_cpp.direct_jk_spherical_plan(
                native_plan,
                dm_c,
                float(screen_tol),
                int(max(1, workers)),
                int(rys_max_rank) if use_rys else -1,
                symmetric_hint,
            )
        else:
            shells_c = np.ascontiguousarray(shells, dtype=np.int64)
            origins_c = np.ascontiguousarray(origins, dtype=np.float64)
            exps_c = np.ascontiguousarray(exps, dtype=np.float64)
            weights_c = np.ascontiguousarray(weights, dtype=np.float64)
            nprim_c = np.ascontiguousarray(nprim, dtype=np.int64)
            pair_bounds_c = np.ascontiguousarray(pair_bounds, dtype=np.float64)
            transform_c = np.ascontiguousarray(transform, dtype=np.float64)
            vj, vk, computed, skipped = _integrals_cpp.direct_jk_spherical(
                shells_c,
                origins_c,
                exps_c,
                weights_c,
                nprim_c,
                pair_bounds_c,
                transform_c,
                dm_c,
                float(screen_tol),
                int(max_l),
                int(max(1, workers)),
                int(rys_max_rank) if use_rys else -1,
            )
    except Exception:
        return None
    return (
        np.asarray(vj, dtype=np.float64),
        np.asarray(vk, dtype=np.float64),
        int(computed),
        int(skipped),
    )


def direct_veff_spherical_cpp(*args, **kwargs):
    direct = direct_jk_spherical_cpp(*args, **kwargs)
    if direct is None:
        return None
    vj, vk, computed, skipped = direct
    return vj - 0.5 * vk, computed, skipped


def direct_veff_cartesian_cpp(
    shells,
    origins,
    exps,
    weights,
    nprim,
    pair_bounds,
    dm,
    screen_tol=0.0,
    workers=None,
    max_l=_CPP_CARTESIAN_MAX_L,
):
    workers = resolve_workers(workers)
    if (
        _integrals_cpp is not None
        and hasattr(_integrals_cpp, "direct_veff_cartesian")
        and not np.iscomplexobj(dm)
    ):
        try:
            veff, computed, skipped = _integrals_cpp.direct_veff_cartesian(
                np.ascontiguousarray(shells, dtype=np.int64),
                np.ascontiguousarray(origins, dtype=np.float64),
                np.ascontiguousarray(exps, dtype=np.float64),
                np.ascontiguousarray(weights, dtype=np.float64),
                np.ascontiguousarray(nprim, dtype=np.int64),
                np.ascontiguousarray(pair_bounds, dtype=np.float64),
                np.ascontiguousarray(dm, dtype=np.float64),
                float(screen_tol),
                int(max_l),
                int(max(1, workers)),
            )
            return np.asarray(veff, dtype=np.float64), int(computed), int(skipped)
        except Exception:
            pass

    direct = direct_jk_cartesian_cpp(
        shells,
        origins,
        exps,
        weights,
        nprim,
        pair_bounds,
        dm,
        screen_tol=screen_tol,
        workers=workers,
        max_l=max_l,
    )
    if direct is None:
        return None
    vj, vk, computed, skipped = direct
    return vj - 0.5 * vk, computed, skipped


def _compute_cartesian_shell_quartet_block_cython(signatures, shell_block, use_iterative=False):
    if _basis_cy is None:
        return None
    shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
    p0, p1, q0, q1, r0, r1, s0, s1 = map(int, shell_block)
    try:
        block = _basis_cy.compute_cartesian_shell_quartet_block(
            np.ascontiguousarray(shells, dtype=np.int64),
            np.ascontiguousarray(origins, dtype=np.float64),
            np.ascontiguousarray(exps, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
            np.ascontiguousarray(nprim, dtype=np.int64),
            p0, p1, q0, q1, r0, r1, s0, s1,
            bool(use_iterative),
        )
    except Exception:
        return None
    return np.asarray(block, dtype=np.float64)


def _pivoted_cholesky_from_integral_oracle_cython(signatures, pair_bounds, tol=1e-8, max_rank=None, screen_tol=0.0, packed=False):
    if _basis_cy is None:
        return None

    shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
    try:
        factors_packed, pairs = _basis_cy.compute_pivoted_cholesky_factors(
            np.ascontiguousarray(shells, dtype=np.int64),
            np.ascontiguousarray(origins, dtype=np.float64),
            np.ascontiguousarray(exps, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
            np.ascontiguousarray(nprim, dtype=np.int64),
            np.ascontiguousarray(pair_bounds, dtype=np.float64),
            float(tol),
            max_rank,
            float(screen_tol),
        )
    except Exception:
        return None

    factors_packed = np.asarray(factors_packed, dtype=np.float64)
    pairs = np.asarray(pairs, dtype=np.int64)
    if packed:
        return PackedRIFactors(_remap_packed_pair_factors(factors_packed, pairs, len(signatures)), len(signatures))
    return _unpack_packed_pair_factors(factors_packed, pairs, len(signatures))


def _pivoted_cholesky_from_integral_oracle_cython_blocked(signatures, pair_bounds, shell_starts, shell_stops, tol=1e-8, max_rank=None, screen_tol=0.0, packed=False):
    if _basis_cy is None:
        return None

    shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
    try:
        factors_packed, pairs = _basis_cy.compute_pivoted_cholesky_factors_blocked(
            np.ascontiguousarray(shells, dtype=np.int64),
            np.ascontiguousarray(origins, dtype=np.float64),
            np.ascontiguousarray(exps, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
            np.ascontiguousarray(nprim, dtype=np.int64),
            np.ascontiguousarray(pair_bounds, dtype=np.float64),
            np.ascontiguousarray(shell_starts, dtype=np.int64),
            np.ascontiguousarray(shell_stops, dtype=np.int64),
            float(tol),
            max_rank,
            float(screen_tol),
        )
    except Exception:
        return None

    factors_packed = np.asarray(factors_packed, dtype=np.float64)
    pairs = np.asarray(pairs, dtype=np.int64)
    if packed:
        return PackedRIFactors(_remap_packed_pair_factors(factors_packed, pairs, len(signatures)), len(signatures))
    return _unpack_packed_pair_factors(factors_packed, pairs, len(signatures))


if _NUMBA_AVAILABLE:
    @njit(cache=True)
    def _boys_numba(n, T):
        if T < 1e-12:
            return 1.0 / (2.0 * n + 1.0)

        if T < 30.0:
            term = 1.0 / (2.0 * n + 1.0)
            value = term
            for k in range(1, 256):
                term *= -T / k
                add = term / (2.0 * n + 2.0 * k + 1.0)
                value += add
                if abs(add) < 1e-16:
                    break
            return value

        sqrt_T = math.sqrt(T)
        value = 0.5 * math.sqrt(math.pi / T) * math.erf(sqrt_T)
        if n == 0:
            return value

        exp_T = math.exp(-T)
        for m in range(n):
            value = ((2.0 * m + 1.0) * value - exp_T) / (2.0 * T)
        return value


    @njit(cache=True)
    def _E_numba(i, j, t, Qx, a, b, memo):
        if t < 0 or t > (i + j):
            return 0.0

        cached = memo[i, j, t]
        if not math.isnan(cached):
            return cached

        p = a + b
        q = a * b / p
        if i == 0 and j == 0 and t == 0:
            value = math.exp(-q * Qx * Qx)
        elif j == 0:
            value = (
                (1.0 / (2.0 * p)) * _E_numba(i - 1, j, t - 1, Qx, a, b, memo)
                - (q * Qx / a) * _E_numba(i - 1, j, t, Qx, a, b, memo)
                + (t + 1.0) * _E_numba(i - 1, j, t + 1, Qx, a, b, memo)
            )
        else:
            value = (
                (1.0 / (2.0 * p)) * _E_numba(i, j - 1, t - 1, Qx, a, b, memo)
                + (q * Qx / b) * _E_numba(i, j - 1, t, Qx, a, b, memo)
                + (t + 1.0) * _E_numba(i, j - 1, t + 1, Qx, a, b, memo)
            )

        memo[i, j, t] = value
        return value


    @njit(cache=True)
    def _R_numba(t, u, v, n, p, PCx, PCy, PCz, RPC, memo):
        if t < 0 or u < 0 or v < 0:
            return 0.0

        cached = memo[t, u, v, n]
        if not math.isnan(cached):
            return cached

        if t == 0 and u == 0 and v == 0:
            value = ((-2.0 * p) ** n) * _boys_numba(n, p * RPC * RPC)
        elif t == 0 and u == 0:
            value = 0.0
            if v > 1:
                value += (v - 1.0) * _R_numba(t, u, v - 2, n + 1, p, PCx, PCy, PCz, RPC, memo)
            value += PCz * _R_numba(t, u, v - 1, n + 1, p, PCx, PCy, PCz, RPC, memo)
        elif t == 0:
            value = 0.0
            if u > 1:
                value += (u - 1.0) * _R_numba(t, u - 2, v, n + 1, p, PCx, PCy, PCz, RPC, memo)
            value += PCy * _R_numba(t, u - 1, v, n + 1, p, PCx, PCy, PCz, RPC, memo)
        else:
            value = 0.0
            if t > 1:
                value += (t - 1.0) * _R_numba(t - 2, u, v, n + 1, p, PCx, PCy, PCz, RPC, memo)
            value += PCx * _R_numba(t - 1, u, v, n + 1, p, PCx, PCy, PCz, RPC, memo)

        memo[t, u, v, n] = value
        return value


    @njit(cache=True)
    def _primitive_eri_numba(
        a, l1, m1, n1, Ax, Ay, Az,
        b, l2, m2, n2, Bx, By, Bz,
        c, l3, m3, n3, Cx, Cy, Cz,
        d, l4, m4, n4, Dx, Dy, Dz,
    ):
        p = a + b
        q = c + d
        alpha = p * q / (p + q)

        px = (a * Ax + b * Bx) / p
        py = (a * Ay + b * By) / p
        pz = (a * Az + b * Bz) / p
        qx = (c * Cx + d * Dx) / q
        qy = (c * Cy + d * Dy) / q
        qz = (c * Cz + d * Dz) / q
        dx = px - qx
        dy = py - qy
        dz = pz - qz
        rpq = math.sqrt(dx * dx + dy * dy + dz * dz)

        abx = Ax - Bx
        aby = Ay - By
        abz = Az - Bz
        cdx = Cx - Dx
        cdy = Cy - Dy
        cdz = Cz - Dz

        memo_abx = np.full((l1 + 1, l2 + 1, l1 + l2 + 1), np.nan)
        memo_aby = np.full((m1 + 1, m2 + 1, m1 + m2 + 1), np.nan)
        memo_abz = np.full((n1 + 1, n2 + 1, n1 + n2 + 1), np.nan)
        memo_cdx = np.full((l3 + 1, l4 + 1, l3 + l4 + 1), np.nan)
        memo_cdy = np.full((m3 + 1, m4 + 1, m3 + m4 + 1), np.nan)
        memo_cdz = np.full((n3 + 1, n4 + 1, n3 + n4 + 1), np.nan)

        tx_max = l1 + l2 + l3 + l4
        uy_max = m1 + m2 + m3 + m4
        vz_max = n1 + n2 + n3 + n4
        nmax = tx_max + uy_max + vz_max + 1
        memo_r = np.full((tx_max + 1, uy_max + 1, vz_max + 1, nmax), np.nan)

        value = 0.0
        for t in range(l1 + l2 + 1):
            ex_ab = _E_numba(l1, l2, t, abx, a, b, memo_abx)
            for u in range(m1 + m2 + 1):
                exy_ab = ex_ab * _E_numba(m1, m2, u, aby, a, b, memo_aby)
                for v in range(n1 + n2 + 1):
                    xyz_ab = exy_ab * _E_numba(n1, n2, v, abz, a, b, memo_abz)
                    for tau in range(l3 + l4 + 1):
                        ex_cd = _E_numba(l3, l4, tau, cdx, c, d, memo_cdx)
                        for nu in range(m3 + m4 + 1):
                            exy_cd = ex_cd * _E_numba(m3, m4, nu, cdy, c, d, memo_cdy)
                            for phi in range(n3 + n4 + 1):
                                sign = -1.0 if ((tau + nu + phi) & 1) else 1.0
                                value += (
                                    xyz_ab
                                    * exy_cd
                                    * _E_numba(n3, n4, phi, cdz, c, d, memo_cdz)
                                    * sign
                                    * _R_numba(
                                        t + tau,
                                        u + nu,
                                        v + phi,
                                        0,
                                        alpha,
                                        dx,
                                        dy,
                                        dz,
                                        rpq,
                                        memo_r,
                                    )
                                )

        return value * (ERI_PREFAC / (p * q * math.sqrt(p + q)))


    @njit(cache=True)
    def _contracted_eri_numba(shells, origins, exps, weights, nprim, p, q, r, s):
        value = 0.0
        np_p = nprim[p]
        np_q = nprim[q]
        np_r = nprim[r]
        np_s = nprim[s]

        for ip in range(np_p):
            wp = weights[p, ip]
            ap = exps[p, ip]
            for iq in range(np_q):
                wq = weights[q, iq]
                aq = exps[q, iq]
                for ir in range(np_r):
                    wr = weights[r, ir]
                    ar = exps[r, ir]
                    for is_ in range(np_s):
                        ws = weights[s, is_]
                        a_s = exps[s, is_]
                        value += (
                            wp
                            * wq
                            * wr
                            * ws
                            * _primitive_eri_numba(
                                ap,
                                shells[p, 0], shells[p, 1], shells[p, 2],
                                origins[p, 0], origins[p, 1], origins[p, 2],
                                aq,
                                shells[q, 0], shells[q, 1], shells[q, 2],
                                origins[q, 0], origins[q, 1], origins[q, 2],
                                ar,
                                shells[r, 0], shells[r, 1], shells[r, 2],
                                origins[r, 0], origins[r, 1], origins[r, 2],
                                a_s,
                                shells[s, 0], shells[s, 1], shells[s, 2],
                                origins[s, 0], origins[s, 1], origins[s, 2],
                            )
                        )
        return value


    @njit(cache=True)
    def _compute_dense_eri_serial_numba(shells, origins, exps, weights, nprim, pair_bounds, screen_tol):
        nao = shells.shape[0]
        eri = np.zeros((nao, nao, nao, nao), dtype=np.float64)
        computed = 0
        skipped = 0

        for p in range(nao):
            for q in range(p + 1):
                bound_pq = pair_bounds[p, q]
                for r in range(p + 1):
                    s_max = q if r == p else r
                    for s in range(s_max + 1):
                        if screen_tol > 0.0 and bound_pq * pair_bounds[r, s] < screen_tol:
                            skipped += 1
                            continue

                        value = _contracted_eri_numba(shells, origins, exps, weights, nprim, p, q, r, s)
                        if screen_tol > 0.0 and abs(value) < screen_tol:
                            skipped += 1
                            continue

                        eri[p, q, r, s] = value
                        eri[q, p, r, s] = value
                        eri[p, q, s, r] = value
                        eri[q, p, s, r] = value
                        eri[r, s, p, q] = value
                        eri[s, r, p, q] = value
                        eri[r, s, q, p] = value
                        eri[s, r, q, p] = value
                        computed += 1

        return eri, computed, skipped


def _unique_ao_pairs(nao):
    npair = nao * (nao + 1) // 2
    pairs = np.empty((npair, 2), dtype=np.int32)
    idx = 0
    for p in range(nao):
        nfill = p + 1
        pairs[idx : idx + nfill, 0] = p
        pairs[idx : idx + nfill, 1] = np.arange(nfill, dtype=np.int32)
        idx += nfill
    return pairs


def _assemble_symmetric_rows(nao, workers, kernel, packed, count=1):
    """Finish independent lower-triangle batches before the next parallel stage."""
    chunk = max(1, nao // (4*workers))
    intervals = [(start, min(start+chunk, nao)) for start in range(0, nao, chunk)]
    def compute_rows(interval):
        start, stop = interval
        return start, kernel(*packed, start, stop)
    matrices = tuple(np.empty((nao, nao), dtype=np.float64) for _ in range(count))
    with ThreadPoolExecutor(max_workers=min(workers, len(intervals))) as pool:
        for start, blocks in pool.map(compute_rows, intervals):
            if count == 1:
                blocks = (blocks,)
            for matrix, block in zip(matrices, blocks):
                matrix[start:start+len(block)] = block
    rows, cols = np.tril_indices(nao, -1)
    for matrix in matrices:
        matrix[cols, rows] = matrix[rows, cols]
    return matrices


def _compute_pair_bounds(signatures, workers=None):
    workers = resolve_workers(workers)
    nao = len(signatures)
    if _basis_cy is not None and hasattr(_basis_cy, "compute_pair_bounds"):
        shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
        if workers > 1 and nao >= 64 and hasattr(_basis_cy, "compute_pair_bounds_rows"):
            return _assemble_symmetric_rows(
                nao, workers, _basis_cy.compute_pair_bounds_rows,
                (shells, origins, exps, weights, nprim))[0]
        try:
            return np.asarray(
                _basis_cy.compute_pair_bounds(
                    np.ascontiguousarray(shells, dtype=np.int64),
                    np.ascontiguousarray(origins, dtype=np.float64),
                    np.ascontiguousarray(exps, dtype=np.float64),
                    np.ascontiguousarray(weights, dtype=np.float64),
                    np.ascontiguousarray(nprim, dtype=np.int64),
                ),
                dtype=np.float64,
            )
        except Exception:
            pass
    bounds = np.zeros((nao, nao), dtype=float)
    for p in range(nao):
        sig_p = signatures[p]
        for q in range(p + 1):
            val = _contracted_eri_from_signatures(sig_p, signatures[q], sig_p, signatures[q])
            bound = math.sqrt(max(abs(float(np.real(val))), 0.0))
            bounds[p, q] = bounds[q, p] = bound
    return bounds


def _store_eri_eightfold(eri, p, q, r, s, value):
    eri[p, q, r, s] = value
    eri[q, p, r, s] = value
    eri[p, q, s, r] = value
    eri[q, p, s, r] = value
    eri[r, s, p, q] = value
    eri[s, r, p, q] = value
    eri[r, s, q, p] = value
    eri[s, r, q, p] = value


def _store_eri_eightfold_batch(eri, p, q, r, s, values):
    p, q, r, s, values = np.broadcast_arrays(
        np.asarray(p, dtype=np.intp),
        np.asarray(q, dtype=np.intp),
        np.asarray(r, dtype=np.intp),
        np.asarray(s, dtype=np.intp),
        np.asarray(values, dtype=float),
    )
    eri[p, q, r, s] = values
    eri[q, p, r, s] = values
    eri[p, q, s, r] = values
    eri[q, p, s, r] = values
    eri[r, s, p, q] = values
    eri[s, r, p, q] = values
    eri[r, s, q, p] = values
    eri[s, r, q, p] = values


def _contracted_shell_key_from_signature(sig):
    shell, origin, exps, weights = sig
    return (sum(shell), origin, exps, weights)


def _shell_blocks_from_signatures(signatures):
    blocks = {}
    for idx, sig in enumerate(signatures):
        key = _contracted_shell_key_from_signature(sig)
        if key not in blocks:
            blocks[key] = []
        blocks[key].append(idx)
    return [np.asarray(indices, dtype=np.int32) for indices in blocks.values()]


def _contiguous_shell_blocks_from_signatures(signatures):
    blocks = []
    start = 0
    nao = len(signatures)
    while start < nao:
        shell, origin, exps, _weights = signatures[start]
        l = sum(shell)
        ncart = (l + 1) * (l + 2) // 2
        stop = start + ncart
        if stop > nao:
            raise ValueError("Invalid Cartesian shell partition in signature list.")
        ref = (l, origin, exps)
        if any((sum(signatures[k][0]), signatures[k][1], signatures[k][2]) != ref for k in range(start, stop)):
            raise ValueError("Signature ordering is not contiguous by Cartesian shell.")
        blocks.append((start, stop))
        start = stop
    return blocks


def _shell_blocks_from_basis_cart(basis_cart):
    blocks = []
    start = 0
    nao = len(basis_cart)
    while start < nao:
        sig = _cart_shell_signature(basis_cart[start])
        l = sig[1]
        ncart = (l + 1) * (l + 2) // 2
        stop = start + ncart
        if stop > nao:
            raise ValueError("Invalid Cartesian shell partition in builtin basis.")
        if any(_cart_shell_signature(basis_cart[k]) != sig for k in range(start, stop)):
            raise ValueError("Builtin Cartesian shell ordering is not contiguous.")
        blocks.append((start, stop))
        start = stop
    return blocks


def _compute_one_electron_shellblocked(basis_cart, atcoords, atnums):
    nao = len(basis_cart)
    overlap_mat = np.eye(nao, dtype=float)
    kinetic_mat = np.zeros((nao, nao), dtype=float)
    vnuc_mat = np.zeros((nao, nao), dtype=float)

    shell_blocks = _shell_blocks_from_basis_cart(basis_cart)
    for bi, (istart, istop) in enumerate(shell_blocks):
        block_i = basis_cart[istart:istop]
        ni = istop - istart
        for bj in range(bi + 1):
            jstart, jstop = shell_blocks[bj]
            block_j = basis_cart[jstart:jstop]
            nj = jstop - jstart

            s_block = np.zeros((ni, nj), dtype=float)
            t_block = np.zeros((ni, nj), dtype=float)
            v_block = np.zeros((ni, nj), dtype=float)

            for ii, gto_i in enumerate(block_i):
                jj_stop = ii + 1 if bi == bj else nj
                for jj in range(jj_stop):
                    gto_j = block_j[jj]
                    s_ij = float(S(gto_i, gto_j))
                    t_ij = float(T(gto_i, gto_j))
                    v_ij = 0.0
                    for c in range(len(atnums)):
                        v_ij -= atnums[c] * float(point_charge(gto_i, gto_j, atcoords[c]))
                    s_block[ii, jj] = s_ij
                    t_block[ii, jj] = t_ij
                    v_block[ii, jj] = v_ij
                    if bi == bj and ii != jj:
                        s_block[jj, ii] = s_ij
                        t_block[jj, ii] = t_ij
                        v_block[jj, ii] = v_ij

            overlap_mat[istart:istop, jstart:jstop] = s_block
            kinetic_mat[istart:istop, jstart:jstop] = t_block
            vnuc_mat[istart:istop, jstart:jstop] = v_block
            if bi != bj:
                overlap_mat[jstart:jstop, istart:istop] = s_block.T
                kinetic_mat[jstart:jstop, istart:istop] = t_block.T
                vnuc_mat[jstart:jstop, istart:istop] = v_block.T

    return overlap_mat, kinetic_mat, vnuc_mat


def _compute_one_electron_shellblocked_cython(signatures, atcoords, atnums, workers=None):
    if _basis_cy is None:
        return None
    shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
    workers = resolve_workers(workers)
    if workers > 1 and len(signatures) >= 64 and hasattr(_basis_cy, "compute_one_electron_rows"):
        return _assemble_symmetric_rows(
            len(signatures), workers, _basis_cy.compute_one_electron_rows,
            (shells, origins, exps, weights, nprim,
             np.ascontiguousarray(atcoords, dtype=np.float64),
             np.ascontiguousarray(atnums, dtype=np.float64)), count=3)
    try:
        overlap, kinetic, vnuc = _basis_cy.compute_one_electron(
            np.ascontiguousarray(shells, dtype=np.int64),
            np.ascontiguousarray(origins, dtype=np.float64),
            np.ascontiguousarray(exps, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
            np.ascontiguousarray(nprim, dtype=np.int64),
            np.ascontiguousarray(atcoords, dtype=np.float64),
            np.ascontiguousarray(atnums, dtype=np.float64),
        )
    except Exception:
        return None
    return (
        np.asarray(overlap, dtype=np.float64),
        np.asarray(kinetic, dtype=np.float64),
        np.asarray(vnuc, dtype=np.float64),
    )


def _shell_pair_blocks_from_signatures(signatures, pair_bounds):
    shell_blocks = _shell_blocks_from_signatures(signatures)
    pair_blocks = []
    pair_to_index = {(int(p), int(q)): idx for idx, (p, q) in enumerate(_unique_ao_pairs(len(signatures)))}

    for i, block_i in enumerate(shell_blocks):
        for j in range(i + 1):
            block_j = shell_blocks[j]
            p_idx = np.repeat(block_i, block_j.size).astype(np.int32, copy=False)
            q_idx = np.tile(block_j, block_i.size).astype(np.int32, copy=False)
            if i == j:
                mask = p_idx >= q_idx
                p_idx = p_idx[mask]
                q_idx = q_idx[mask]

            pair_block_bounds = pair_bounds[p_idx, q_idx]
            pair_indices = np.asarray(
                [pair_to_index[(max(int(p), int(q)), min(int(p), int(q)))] for p, q in zip(p_idx, q_idx)],
                dtype=np.int32,
            )
            pair_blocks.append(
                {
                    "p": p_idx,
                    "q": q_idx,
                    "pair_indices": pair_indices,
                    "bounds": pair_block_bounds,
                    "bound_max": float(pair_block_bounds.max()) if pair_block_bounds.size else 0.0,
                    "sig_p": tuple(signatures[int(p)] for p in p_idx),
                    "sig_q": tuple(signatures[int(q)] for q in q_idx),
                }
            )

    return pair_blocks


def _compute_dense_eri_serial_aopairs(signatures, pair_bounds, screen_tol):
    nao = len(signatures)
    eri = np.zeros((nao, nao, nao, nao), dtype=float)
    pairs = _unique_ao_pairs(nao)
    pair_bound_vec = pair_bounds[pairs[:, 0], pairs[:, 1]]
    skipped = 0
    computed = 0

    for pq_idx in range(len(pairs)):
        p, q = pairs[pq_idx]
        bound_pq = pair_bound_vec[pq_idx]
        sig_p = signatures[p]
        sig_q = signatures[q]
        r_keep = []
        s_keep = []
        value_keep = []

        for rs_idx in range(pq_idx + 1):
            r, s = pairs[rs_idx]
            if screen_tol > 0.0 and bound_pq * pair_bound_vec[rs_idx] < screen_tol:
                skipped += 1
                continue

            value = float(
                _contracted_eri_from_signatures(sig_p, sig_q, signatures[r], signatures[s])
            )
            if screen_tol > 0.0 and abs(value) < screen_tol:
                skipped += 1
                continue

            r_keep.append(r)
            s_keep.append(s)
            value_keep.append(value)
            computed += 1

        if value_keep:
            _store_eri_eightfold_batch(
                eri,
                p,
                q,
                np.asarray(r_keep, dtype=np.intp),
                np.asarray(s_keep, dtype=np.intp),
                np.asarray(value_keep, dtype=float),
            )

    return eri, computed, skipped


def _compute_dense_eri_serial_shellblocked(signatures, pair_bounds, screen_tol):
    nao = len(signatures)
    eri = np.zeros((nao, nao, nao, nao), dtype=float)
    pair_blocks = _shell_pair_blocks_from_signatures(signatures, pair_bounds)
    skipped = 0
    computed = 0

    for pq_block_idx, pq_block in enumerate(pair_blocks):
        pq_bound = pq_block["bound_max"]
        pq_bounds = pq_block["bounds"]
        pq_p = pq_block["p"]
        pq_q = pq_block["q"]
        pq_sig_p = pq_block["sig_p"]
        pq_sig_q = pq_block["sig_q"]
        npq = len(pq_p)

        for rs_block_idx in range(pq_block_idx + 1):
            rs_block = pair_blocks[rs_block_idx]
            nrs = len(rs_block["p"])
            if screen_tol > 0.0 and pq_bound * rs_block["bound_max"] < screen_tol:
                if pq_block_idx == rs_block_idx:
                    skipped += npq * (npq + 1) // 2
                else:
                    skipped += npq * nrs
                continue

            rs_bounds = rs_block["bounds"]
            rs_p = rs_block["p"]
            rs_q = rs_block["q"]
            rs_sig_p = rs_block["sig_p"]
            rs_sig_q = rs_block["sig_q"]

            p_keep = []
            q_keep = []
            r_keep = []
            s_keep = []
            values_keep = []

            for pq_local in range(npq):
                p = int(pq_p[pq_local])
                q = int(pq_q[pq_local])
                bound_pq = float(pq_bounds[pq_local])
                sig_p = pq_sig_p[pq_local]
                sig_q = pq_sig_q[pq_local]
                rs_stop = pq_local + 1 if pq_block_idx == rs_block_idx else nrs

                for rs_local in range(rs_stop):
                    if screen_tol > 0.0 and bound_pq * float(rs_bounds[rs_local]) < screen_tol:
                        skipped += 1
                        continue

                    value = float(
                        _contracted_eri_from_signatures(
                            sig_p, sig_q, rs_sig_p[rs_local], rs_sig_q[rs_local]
                        )
                    )
                    if screen_tol > 0.0 and abs(value) < screen_tol:
                        skipped += 1
                        continue

                    p_keep.append(p)
                    q_keep.append(q)
                    r_keep.append(int(rs_p[rs_local]))
                    s_keep.append(int(rs_q[rs_local]))
                    values_keep.append(value)
                    computed += 1

            if values_keep:
                _store_eri_eightfold_batch(
                    eri,
                    np.asarray(p_keep, dtype=np.intp),
                    np.asarray(q_keep, dtype=np.intp),
                    np.asarray(r_keep, dtype=np.intp),
                    np.asarray(s_keep, dtype=np.intp),
                    np.asarray(values_keep, dtype=float),
                )

    return eri, computed, skipped


def _compute_dense_eri_serial_shellblocked_rys(signatures, pair_bounds, screen_tol):
    from .rys import contracted_eri_from_signatures_rys, supports_signature_quartet_rys

    nao = len(signatures)
    eri = np.zeros((nao, nao, nao, nao), dtype=float)
    shell_blocks = _contiguous_shell_blocks_from_signatures(signatures)
    nshell = len(shell_blocks)
    skipped = 0
    computed = 0
    shell_pair_bounds = np.zeros((nshell, nshell), dtype=float)
    for ish, (p0, p1) in enumerate(shell_blocks):
        for jsh, (q0, q1) in enumerate(shell_blocks):
            shell_pair_bounds[ish, jsh] = float(np.max(pair_bounds[p0:p1, q0:q1]))

    shells = origins = exps = weights = nprim = None
    if _rys_cy is not None:
        shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
        shells = np.ascontiguousarray(shells, dtype=np.int64)
        origins = np.ascontiguousarray(origins, dtype=np.float64)
        exps = np.ascontiguousarray(exps, dtype=np.float64)
        weights = np.ascontiguousarray(weights, dtype=np.float64)
        nprim = np.ascontiguousarray(nprim, dtype=np.int64)

    for ish, (p0, p1) in enumerate(shell_blocks):
        np_ = p1 - p0
        sig_p = signatures[p0]
        for jsh, (q0, q1) in enumerate(shell_blocks[: ish + 1]):
            nq_ = q1 - q0
            sig_q = signatures[q0]
            bound_pq = shell_pair_bounds[ish, jsh]
            for ksh, (r0, r1) in enumerate(shell_blocks[: ish + 1]):
                nr_ = r1 - r0
                sig_r = signatures[r0]
                lsh_max = jsh if ksh == ish else ksh
                for lsh, (s0, s1) in enumerate(shell_blocks[: lsh_max + 1]):
                    ns_ = s1 - s0
                    sig_s = signatures[s0]
                    bound_rs = shell_pair_bounds[ksh, lsh]
                    if screen_tol > 0.0 and bound_pq * bound_rs < screen_tol:
                        npair_pq = (np_ * (np_ + 1)) // 2 if ish == jsh else np_ * nq_
                        npair_rs = (nr_ * (nr_ + 1)) // 2 if ksh == lsh else nr_ * ns_
                        skipped += (npair_pq * (npair_pq + 1)) // 2 if (ish == ksh and jsh == lsh) else npair_pq * npair_rs
                        continue

                    block = None
                    use_rys_block = (
                        _rys_cy is not None
                        and _signatures_are_sp_only((sig_p, sig_q, sig_r, sig_s))
                        and supports_signature_quartet_rys(sig_p, sig_q, sig_r, sig_s)
                    )
                    if use_rys_block:
                        block = _rys_cy.compute_cartesian_shell_quartet_block_rys(
                            shells, origins, exps, weights, nprim, p0, p1, q0, q1, r0, r1, s0, s1
                        )
                        block = np.asarray(block, dtype=float)

                    if block is None:
                        block = np.empty((np_, nq_, nr_, ns_), dtype=float)
                        for ip, p in enumerate(range(p0, p1)):
                            for iq, q in enumerate(range(q0, q1)):
                                for ir, r in enumerate(range(r0, r1)):
                                    for is_, s in enumerate(range(s0, s1)):
                                        if supports_signature_quartet_rys(
                                            signatures[p], signatures[q], signatures[r], signatures[s]
                                        ):
                                            block[ip, iq, ir, is_] = float(
                                                contracted_eri_from_signatures_rys(
                                                    signatures[p], signatures[q], signatures[r], signatures[s]
                                                )
                                            )
                                        else:
                                            raise RuntimeError(
                                                "The Rys ERI backend encountered an unsupported shell quartet."
                                            )

                    if screen_tol > 0.0:
                        small = np.abs(block) < screen_tol
                        skipped += int(np.count_nonzero(small))
                        block = np.where(small, 0.0, block)

                    eri[p0:p1, q0:q1, r0:r1, s0:s1] = block
                    eri[q0:q1, p0:p1, r0:r1, s0:s1] = block.transpose(1, 0, 2, 3)
                    eri[p0:p1, q0:q1, s0:s1, r0:r1] = block.transpose(0, 1, 3, 2)
                    eri[q0:q1, p0:p1, s0:s1, r0:r1] = block.transpose(1, 0, 3, 2)
                    eri[r0:r1, s0:s1, p0:p1, q0:q1] = block.transpose(2, 3, 0, 1)
                    eri[s0:s1, r0:r1, p0:p1, q0:q1] = block.transpose(3, 2, 0, 1)
                    eri[r0:r1, s0:s1, q0:q1, p0:p1] = block.transpose(2, 3, 1, 0)
                    eri[s0:s1, r0:r1, q0:q1, p0:p1] = block.transpose(3, 2, 1, 0)

                    npair_pq = (np_ * (np_ + 1)) // 2 if ish == jsh else np_ * nq_
                    npair_rs = (nr_ * (nr_ + 1)) // 2 if ksh == lsh else nr_ * ns_
                    computed += (npair_pq * (npair_pq + 1)) // 2 if (ish == ksh and jsh == lsh) else npair_pq * npair_rs

    return eri, computed, skipped


def _compute_dense_eri_spherical_shellblocked(
    signatures,
    pair_bounds,
    screen_tol,
    *,
    backend="auto",
    workers=None,
    packed=False,
):
    """Build dense spherical ERIs without allocating a Cartesian AO tensor."""
    workers = resolve_workers(workers)
    backend = _resolve_eri_backend(backend, signatures, operation="dense")
    shell_ranges = _contiguous_shell_blocks_from_signatures(signatures)
    shell_transforms = []
    spherical_ranges = []
    spherical_stop = 0
    for cart_start, cart_stop in shell_ranges:
        angular_momentum = int(sum(signatures[cart_start][0]))
        transform = _cart2sph_unit_block(angular_momentum)
        if transform.shape[0] != cart_stop - cart_start:
            raise ValueError("Cartesian shell size does not match its spherical transform.")
        shell_transforms.append(transform)
        spherical_start = spherical_stop
        spherical_stop += transform.shape[1]
        spherical_ranges.append((spherical_start, spherical_stop))

    global_transform = np.zeros((len(signatures), spherical_stop), dtype=float)
    for (cart_start, cart_stop), (sph_start, sph_stop), transform in zip(
        shell_ranges,
        spherical_ranges,
        shell_transforms,
    ):
        global_transform[cart_start:cart_stop, sph_start:sph_stop] = transform

    if backend == "cpp":
        if _integrals_cpp is None or not hasattr(
            _integrals_cpp, "compute_dense_eri_spherical"
        ):
            raise _compiled_integral_error("spherical ERI")
        shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
        eri, computed, skipped = _integrals_cpp.compute_dense_eri_spherical(
            np.ascontiguousarray(shells, dtype=np.int64),
            np.ascontiguousarray(origins, dtype=np.float64),
            np.ascontiguousarray(exps, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
            np.ascontiguousarray(nprim, dtype=np.int64),
            np.ascontiguousarray(pair_bounds, dtype=np.float64),
            np.ascontiguousarray(global_transform, dtype=np.float64),
            float(screen_tol),
            int(_CPP_CARTESIAN_MAX_L),
            int(max(1, workers)),
            12,
            bool(packed),
        )
        return (
            (np.asarray(eri, dtype=np.float64), int(computed), int(skipped)),
            f"cpp-rys-spherical-shellblocked-generated-hrr-sparse-transform-lmax{_CPP_CARTESIAN_MAX_L}",
        )

    npair = spherical_stop * (spherical_stop + 1) // 2
    eri = np.zeros(npair * (npair + 1) // 2 if packed else (spherical_stop,) * 4, dtype=float)
    nshell = len(shell_ranges)
    shell_transform_l1 = [
        float(np.max(np.sum(np.abs(transform), axis=0)))
        for transform in shell_transforms
    ]
    shell_pair_bounds = np.zeros((nshell, nshell), dtype=float)
    for ish, (p0, p1) in enumerate(shell_ranges):
        for jsh, (q0, q1) in enumerate(shell_ranges):
            shell_pair_bounds[ish, jsh] = (
                float(np.max(pair_bounds[p0:p1, q0:q1]))
                * shell_transform_l1[ish]
                * shell_transform_l1[jsh]
            )

    shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
    shells = np.ascontiguousarray(shells, dtype=np.int64)
    origins = np.ascontiguousarray(origins, dtype=np.float64)
    exps = np.ascontiguousarray(exps, dtype=np.float64)
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    nprim = np.ascontiguousarray(nprim, dtype=np.int64)
    computed = 0
    skipped = 0

    for ish, (p0, p1) in enumerate(shell_ranges):
        np_ = p1 - p0
        for jsh in range(ish + 1):
            q0, q1 = shell_ranges[jsh]
            nq_ = q1 - q0
            bound_pq = shell_pair_bounds[ish, jsh]
            for ksh in range(ish + 1):
                r0, r1 = shell_ranges[ksh]
                nr_ = r1 - r0
                lsh_max = jsh if ksh == ish else ksh
                for lsh in range(lsh_max + 1):
                    s0, s1 = shell_ranges[lsh]
                    ns_ = s1 - s0
                    bound_rs = shell_pair_bounds[ksh, lsh]
                    nsp_p = shell_transforms[ish].shape[1]
                    nsp_q = shell_transforms[jsh].shape[1]
                    nsp_r = shell_transforms[ksh].shape[1]
                    nsp_s = shell_transforms[lsh].shape[1]
                    npair_pq = (
                        (nsp_p * (nsp_p + 1)) // 2
                        if ish == jsh
                        else nsp_p * nsp_q
                    )
                    npair_rs = (
                        (nsp_r * (nsp_r + 1)) // 2
                        if ksh == lsh
                        else nsp_r * nsp_s
                    )
                    unique_count = (
                        (npair_pq * (npair_pq + 1)) // 2
                        if ish == ksh and jsh == lsh
                        else npair_pq * npair_rs
                    )
                    if screen_tol > 0.0 and bound_pq * bound_rs < screen_tol:
                        skipped += unique_count
                        continue

                    block = None
                    if backend == "rys" and _rys_cy is not None:
                        from .rys import supports_signature_quartet_rys

                        representatives = (
                            signatures[p0], signatures[q0], signatures[r0], signatures[s0]
                        )
                        if (
                            _signatures_are_sp_only(representatives)
                            and supports_signature_quartet_rys(*representatives)
                        ):
                            block = _rys_cy.compute_cartesian_shell_quartet_block_rys(
                                shells,
                                origins,
                                exps,
                                weights,
                                nprim,
                                p0,
                                p1,
                                q0,
                                q1,
                                r0,
                                r1,
                                s0,
                                s1,
                            )
                    if block is None and backend != "python" and _basis_cy is not None:
                        block = _basis_cy.compute_cartesian_shell_quartet_block(
                            shells,
                            origins,
                            exps,
                            weights,
                            nprim,
                            p0,
                            p1,
                            q0,
                            q1,
                            r0,
                            r1,
                            s0,
                            s1,
                            False,
                        )
                    if block is None and backend != "python":
                        raise _compiled_integral_error("spherical shell-quartet")
                    if block is None:
                        block = np.empty((np_, nq_, nr_, ns_), dtype=float)
                        for ip, p in enumerate(range(p0, p1)):
                            for iq, q in enumerate(range(q0, q1)):
                                for ir, r in enumerate(range(r0, r1)):
                                    for is_, s in enumerate(range(s0, s1)):
                                        block[ip, iq, ir, is_] = float(
                                            _contracted_eri_from_signatures(
                                                signatures[p],
                                                signatures[q],
                                                signatures[r],
                                                signatures[s],
                                            )
                                        )
                    block = np.asarray(block, dtype=float)
                    if block.shape != (np_, nq_, nr_, ns_):
                        raise ValueError("Native Cartesian shell-quartet kernel returned an invalid shape.")
                    transformed = np.einsum(
                        "pa,qb,rc,sd,pqrs->abcd",
                        shell_transforms[ish],
                        shell_transforms[jsh],
                        shell_transforms[ksh],
                        shell_transforms[lsh],
                        block,
                        optimize=True,
                    )
                    if screen_tol > 0.0:
                        transformed = np.where(
                            np.abs(transformed) < screen_tol,
                            0.0,
                            transformed,
                        )
                    a0, a1 = spherical_ranges[ish]
                    b0, b1 = spherical_ranges[jsh]
                    c0, c1 = spherical_ranges[ksh]
                    d0, d1 = spherical_ranges[lsh]
                    if packed:
                        ab = _packed_pair_pair_indices(np.arange(a0, a1)[:, None], np.arange(b0, b1)[None, :])
                        cd = _packed_pair_pair_indices(np.arange(c0, c1)[:, None], np.arange(d0, d1)[None, :])
                        eri[_packed_pair_pair_indices(ab[:, :, None, None], cd[None, None, :, :])] = transformed
                    else:
                        eri[a0:a1, b0:b1, c0:c1, d0:d1] = transformed
                        eri[b0:b1, a0:a1, c0:c1, d0:d1] = transformed.transpose(1, 0, 2, 3)
                        eri[a0:a1, b0:b1, d0:d1, c0:c1] = transformed.transpose(0, 1, 3, 2)
                        eri[b0:b1, a0:a1, d0:d1, c0:c1] = transformed.transpose(1, 0, 3, 2)
                        eri[c0:c1, d0:d1, a0:a1, b0:b1] = transformed.transpose(2, 3, 0, 1)
                        eri[d0:d1, c0:c1, a0:a1, b0:b1] = transformed.transpose(3, 2, 0, 1)
                        eri[c0:c1, d0:d1, b0:b1, a0:a1] = transformed.transpose(2, 3, 1, 0)
                        eri[d0:d1, c0:c1, b0:b1, a0:a1] = transformed.transpose(3, 2, 1, 0)
                    computed += unique_count

    source = "rys" if backend == "rys" else "python"
    return (eri, computed, skipped), f"{source}-spherical-shellblocked"


def _global_cartesian_to_spherical_transform(signatures):
    shell_ranges = _contiguous_shell_blocks_from_signatures(signatures)
    blocks = []
    nsph = 0
    for cart_start, cart_stop in shell_ranges:
        angular_momentum = int(sum(signatures[cart_start][0]))
        block = _cart2sph_unit_block(angular_momentum)
        if block.shape[0] != cart_stop - cart_start:
            raise ValueError("Cartesian shell size does not match its spherical transform.")
        blocks.append((cart_start, cart_stop, nsph, nsph + block.shape[1], block))
        nsph += block.shape[1]
    transform = np.zeros((len(signatures), nsph), dtype=np.float64)
    for cart_start, cart_stop, sph_start, sph_stop, block in blocks:
        transform[cart_start:cart_stop, sph_start:sph_stop] = block
    return np.ascontiguousarray(transform), blocks


def _transform_pair_factors_to_spherical(pair_factors, primary_transform):
    pair_factors = np.asarray(pair_factors, dtype=np.float64)
    primary_transform = np.asarray(primary_transform, dtype=np.float64)
    ncart = primary_transform.shape[0]
    if pair_factors.ndim != 2 or pair_factors.shape[1] != ncart*(ncart+1)//2:
        raise ValueError("Cartesian CD factors have an inconsistent pair shape.")
    return mo_pair_factors(pair_factors, primary_transform, packed=True).pair_factors


def _matrix_free_spherical_cd_factors(
    signatures,
    pair_bounds,
    primary_transform,
    tol=1e-8,
    max_rank=None,
    screen_tol=0.0,
    workers=None,
    rys_cache_mib=64,
    backend="auto",
    fixed_pivots=None,
):
    """Pivoted CD with selected ERI columns and unchanged residual threshold.

    Shells through f use direct column extraction and a bounded integral-value
    shell-block cache (``rys_cache_mib``, in addition to the
    recurrence cache); overflow is recomputed, never expanded
    into an unbounded dense ERI tensor. Higher shells retain the Coulomb-column
    path. This is an algebraic reorganization of the existing CD algorithm,
    not a new decomposition or a relaxed screening approximation.
    Retain the accepted pivots for analytic response; symmetry-related maxima
    in a Cholesky row need not reproduce the original pivot choice.
    ``fixed_pivots`` rebuilds that same differentiable factor model at nearby
    geometries, without reselecting pivots or applying a residual cutoff.
    """
    workers = resolve_workers(workers)
    backend = _resolve_eri_backend(backend, signatures, operation="factors")
    tol = float(tol)
    if tol <= 0.0:
        raise ValueError("low_rank_tol must be positive for CD builds.")
    nsph = int(primary_transform.shape[1])
    npair = nsph * (nsph + 1) // 2
    rank_limit = npair if max_rank is None else min(int(max_rank), npair)
    if fixed_pivots is not None:
        fixed_pivots = np.asarray(fixed_pivots)
        if (fixed_pivots.ndim != 1 or fixed_pivots.dtype.kind not in 'iu'
                or len(np.unique(fixed_pivots)) != len(fixed_pivots)
                or np.any(fixed_pivots < 0) or np.any(fixed_pivots >= npair)):
            raise ValueError('Fixed CD pivots must be unique AO-pair indices.')
        if len(fixed_pivots) > rank_limit:
            raise ValueError('Fixed CD pivots exceed the requested rank limit.')
        rank_limit = len(fixed_pivots)
    if rank_limit < 0:
        raise ValueError("low_rank_max_rank must be nonnegative.")

    native_methods = (
        "build_spherical_direct_jk_plan",
        "spherical_direct_jk_plan_diagonal",
        "spherical_direct_jk_plan_stats",
        "direct_j_spherical_plan",
    )
    if backend in {"cpp", "rys"} and _integrals_cpp is not None and all(
        hasattr(_integrals_cpp, method) for method in native_methods
    ):
        effective_screen_tol = float(screen_tol or 0.0)
        if effective_screen_tol > 0.0:
            effective_screen_tol = min(effective_screen_tol, 0.1 * tol)
        shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
        shells = np.ascontiguousarray(shells, dtype=np.int64)
        origins = np.ascontiguousarray(origins, dtype=np.float64)
        exps = np.ascontiguousarray(exps, dtype=np.float64)
        weights = np.ascontiguousarray(weights, dtype=np.float64)
        nprim = np.ascontiguousarray(nprim, dtype=np.int64)
        pair_bounds = np.ascontiguousarray(pair_bounds, dtype=np.float64)
        primary_transform = np.ascontiguousarray(primary_transform, dtype=np.float64)
        plan_started = time.perf_counter()
        try:
            native_plan = _integrals_cpp.build_spherical_direct_jk_plan(
                shells,
                origins,
                exps,
                weights,
                nprim,
                pair_bounds,
                primary_transform,
                effective_screen_tol,
                int(_CPP_CARTESIAN_MAX_L),
                12,
                max(1, int(rys_cache_mib)) * 1024**2,
                max(1, int(workers)),
                0,
            )
        except Exception as exc:
            raise RuntimeError("The compiled spherical CD plan failed.") from exc
        if native_plan is not None:
            plan_seconds = time.perf_counter() - plan_started
            diagonal = np.asarray(
                _integrals_cpp.spherical_direct_jk_plan_diagonal(native_plan),
                dtype=np.float64,
            ).copy()
            if diagonal.shape != (npair,) or not np.all(np.isfinite(diagonal)):
                raise RuntimeError("Native spherical CD returned an invalid ERI diagonal.")
            np.maximum(diagonal, 0.0, out=diagonal)
            rows, cols = np.tril_indices(nsph)
            capacity = min(rank_limit, 64)
            chol = np.empty((capacity, npair), dtype=np.float64)
            dm = None
            rank = 0
            pivots = []
            computed_total = 0
            skipped_total = 0
            columns_started = time.perf_counter()
            for step in range(rank_limit):
                pivot = int(np.argmax(diagonal) if fixed_pivots is None else fixed_pivots[step])
                if fixed_pivots is None and float(diagonal[pivot]) <= tol:
                    break
                selected = _integrals_cpp.eri_column_spherical_plan(
                    native_plan, pivot, effective_screen_tol)
                if selected is None:
                    if dm is None:
                        dm = np.zeros((nsph, nsph), dtype=np.float64)
                    dm.fill(0.0)
                    p, q = int(rows[pivot]), int(cols[pivot])
                    dm[p, q] = dm[q, p] = 1.0 if p == q else 0.5
                    vj, computed, skipped = _integrals_cpp.direct_j_spherical_plan(
                        native_plan, dm, effective_screen_tol, max(1, int(workers)), 12, 1)
                    column = np.asarray(vj, dtype=np.float64)[rows, cols].copy()
                else:
                    column, computed, skipped = selected
                computed_total += int(computed)
                skipped_total += int(skipped)
                if rank:
                    column -= chol[:rank].T @ chol[:rank, pivot]
                delta = float(column[pivot])
                if fixed_pivots is not None and delta <= 0:
                    raise ValueError('Fixed CD pivot lost positive definiteness.')
                if fixed_pivots is None and delta <= tol:
                    diagonal[pivot] = 0.0
                    continue
                if rank == capacity:
                    new_capacity = min(rank_limit, max(1, 2 * capacity))
                    grown = np.empty((new_capacity, npair), dtype=np.float64)
                    grown[:rank] = chol[:rank]
                    chol = grown
                    capacity = new_capacity
                vector = column / math.sqrt(delta)
                chol[rank] = vector
                pivots.append(pivot)
                rank += 1
                diagonal -= vector * vector
                np.maximum(diagonal, 0.0, out=diagonal)

            columns_seconds = time.perf_counter() - columns_started
            peak_factor_bytes = int(chol.nbytes)
            if rank:
                chol.resize((rank, npair), refcheck=False)
                spherical_pairs = chol
            else:
                spherical_pairs = np.empty((0, npair), dtype=np.float64)
            factors = PackedRIFactors(spherical_pairs, nsph)
            plan_stats = _integrals_cpp.spherical_direct_jk_plan_stats(native_plan)
            info = {
                "algorithm": "matrix-free-pivoted-cholesky",
                "builder": "cpp-rys-matrix-free-spherical-pair",
                "working_basis": "spherical",
                "source_basis": "spherical",
                "tol": tol,
                "screen_tol": float(effective_screen_tol),
                "cartesian_nao": int(primary_transform.shape[0]),
                "spherical_nao": nsph,
                "rank": int(rank),
                "factor_bytes": int(factors.pair_factors.nbytes),
                "peak_factor_bytes": peak_factor_bytes,
                "plan_bytes": int(plan_stats.get("task_bytes", 0))
                + int(plan_stats.get("recurrence_cache_bytes", 0))
                + int(plan_stats.get("spherical_plan_cache_bytes", 0))
                + int(plan_stats.get("column_cache_bytes", 0))
                + int(plan_stats.get("coulomb_task_index_bytes", 0)),
                "column_cache_bytes": int(plan_stats.get("column_cache_bytes", 0)),
                "plan_build_seconds": float(plan_seconds),
                "column_build_seconds": float(columns_seconds),
                "computed_shell_quartets": int(computed_total),
                "skipped_shell_quartets": int(skipped_total),
                "allocated_dense_eri": False,
                "_factor_data": dict(factors=factors, nao=nsph,
                    pivots=np.asarray(pivots, dtype=int), transform=primary_transform),
            }
            return factors, info

    if fixed_pivots is not None:
        raise RuntimeError('Fixed CD pivots require the compiled spherical column kernel.')
    if backend == "cpp":
        raise _compiled_integral_error("spherical Cholesky-decomposition")

    max_column_l1 = float(np.max(np.sum(np.abs(primary_transform), axis=0)))
    residual_amplification = max(1.0, max_column_l1 ** 4)
    cartesian_tol = tol / residual_amplification
    effective_screen_tol = float(screen_tol or 0.0)
    if effective_screen_tol > 0.0:
        effective_screen_tol = min(effective_screen_tol, 0.1 * cartesian_tol)

    shell_blocks = _contiguous_shell_blocks_from_signatures(signatures)
    shell_starts = np.asarray([start for start, _stop in shell_blocks], dtype=np.int64)
    shell_stops = np.asarray([stop for _start, stop in shell_blocks], dtype=np.int64)
    cartesian = None
    builder = "python-matrix-free"
    if backend != "python":
        cartesian = _pivoted_cholesky_from_integral_oracle_cython_blocked(
            signatures,
            pair_bounds,
            shell_starts,
            shell_stops,
            tol=cartesian_tol,
            max_rank=max_rank,
            screen_tol=effective_screen_tol,
            packed=True,
        )
        builder = "cython-matrix-free-blocked"
    if cartesian is None:
        if backend != "python":
            raise _compiled_integral_error("spherical Cholesky-decomposition")
        cartesian = _pivoted_cholesky_from_integral_oracle(
            signatures,
            pair_bounds,
            tol=cartesian_tol,
            max_rank=max_rank,
            screen_tol=effective_screen_tol,
            packed=True,
        )
        builder = "python-matrix-free"

    cartesian_pairs = _as_ri_pair_factors(cartesian, len(signatures))
    spherical_pairs = _transform_pair_factors_to_spherical(
        cartesian_pairs, primary_transform
    )
    if spherical_pairs.size:
        nonzero = np.any(spherical_pairs != 0.0, axis=1)
        spherical_pairs = np.ascontiguousarray(spherical_pairs[nonzero])
    factors = PackedRIFactors(spherical_pairs, primary_transform.shape[1])
    from .eri_response import _cholesky_data
    info = {
        "algorithm": "matrix-free-pivoted-cholesky",
        "builder": f"{builder}-cartesian-to-spherical-pair",
        "working_basis": "spherical",
        "source_basis": "cartesian",
        "tol": tol,
        "cartesian_tol": float(cartesian_tol),
        "screen_tol": float(effective_screen_tol),
        "residual_amplification_bound": float(residual_amplification),
        "cartesian_nao": int(primary_transform.shape[0]),
        "spherical_nao": int(primary_transform.shape[1]),
        "rank": int(factors.shape[0]),
        "factor_bytes": int(factors.pair_factors.nbytes),
        "allocated_dense_eri": False,
        "_factor_data": _cholesky_data(cartesian, len(signatures)),
    }
    return factors, info


def _ri_scratch_file():
    scratch = os.environ.get("PYQED_SCRATCH_DIR") or (
        "/private/tmp" if os.path.isdir("/private/tmp") else "/tmp")
    os.makedirs(scratch, exist_ok=True)
    return tempfile.TemporaryFile(dir=scratch)


def _ri_storage(shape, dtype=np.float64, *, memory_mb=32):
    """Use anonymous scratch above the in-memory threshold for this array."""
    size = math.prod(shape) * np.dtype(dtype).itemsize
    if size <= memory_mb * 2**20:
        return np.empty(shape, dtype=dtype)
    with _ri_scratch_file() as file:
        file.truncate(size)
        return np.memmap(file, mode="r+", dtype=dtype, shape=shape)


def _ri_panel_storage(shape, memory_mb):
    """Return an array or a scratch file to map once all panels are written."""
    if hasattr(os, "pwrite") and math.prod(shape)*8 > memory_mb * 2**20:
        return None, _ri_scratch_file()
    return _ri_storage(shape, memory_mb=memory_mb), None


def _write_ri_panel(file, panel, start, npair):
    """Write each contiguous row before mapping, avoiding sparse mmap faults."""
    fd = file.fileno()
    offset = start * panel.itemsize
    stride = npair * panel.itemsize
    for row in panel:
        data = memoryview(row).cast("B")
        while data:
            n = os.pwrite(fd, data, offset)
            if n == 0:
                raise OSError("Short write to RI scratch file")
            offset += n
            data = data[n:]
        offset += stride - row.nbytes


def _project_ri_metric(metric, transform):
    """Apply the shell-local Cartesian-to-spherical map on both metric axes."""
    if transform is None:
        return metric
    if transform.shape[0] < 128:
        return transform.T @ metric @ transform
    from scipy.sparse import csr_matrix
    rows = csr_matrix(transform.T)
    return (rows @ (rows @ metric).T).T


def _transform_ri_tensors_to_spherical(metric, j3_pair, primary_transform, aux_transform):
    metric = np.asarray(metric, dtype=np.float64)
    j3_pair = np.asarray(j3_pair, dtype=np.float64)
    primary_transform = np.asarray(primary_transform, dtype=np.float64)
    aux_transform = np.asarray(aux_transform, dtype=np.float64)
    naux_cart = aux_transform.shape[0]
    nao_cart, nao_sph = primary_transform.shape
    nsph_pairs = nao_sph*(nao_sph+1)//2
    if metric.shape != (naux_cart, naux_cart):
        raise ValueError("Cartesian RI metric shape is inconsistent with the auxiliary transform.")
    if j3_pair.shape != (naux_cart, nao_cart*(nao_cart+1)//2):
        raise ValueError("Cartesian RI three-center tensor has an inconsistent pair shape.")

    primary_spherical = mo_pair_factors(j3_pair, primary_transform, packed=True).pair_factors
    metric_spherical = _project_ri_metric(metric, aux_transform)
    j3_spherical = _ri_storage((aux_transform.shape[1], nsph_pairs))
    pair_block = max(1, (16 << 20)//max(8*naux_cart, 1))
    for start in range(0, nsph_pairs, pair_block):
        stop = min(start+pair_block, nsph_pairs)
        j3_spherical[:, start:stop] = aux_transform.T @ primary_spherical[:, start:stop]
    return (
        np.ascontiguousarray(metric_spherical, dtype=np.float64),
        np.ascontiguousarray(j3_spherical, dtype=np.float64),
    )


def _compute_dense_eri_with_backend(
    signatures,
    pair_bounds,
    screen_tol,
    backend="auto",
    workers=None,
):
    workers = resolve_workers(workers)
    backend = _resolve_eri_backend(backend, signatures, operation="dense")
    workers = max(1, int(workers))

    if backend == "cpp":
        result = _compute_dense_eri_serial_cpp_cartesian(
            signatures,
            pair_bounds,
            screen_tol,
            workers=workers,
        )
        if result is None:
            raise RuntimeError("The selected C++ dense ERI kernel failed.")
        return result, f"cpp-cartesian-lmax{_CPP_CARTESIAN_MAX_L}"

    if backend == "rys":
        if _rys_cy is not None and _signatures_are_sp_only(signatures):
            shell_blocks = _contiguous_shell_blocks_from_signatures(signatures)
            shell_starts = np.asarray([start for start, _stop in shell_blocks], dtype=np.int64)
            shell_stops = np.asarray([stop for _start, stop in shell_blocks], dtype=np.int64)
            shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
            result = _rys_cy.compute_dense_eri_blocked_rys(
                np.ascontiguousarray(shells, dtype=np.int64),
                np.ascontiguousarray(origins, dtype=np.float64),
                np.ascontiguousarray(exps, dtype=np.float64),
                np.ascontiguousarray(weights, dtype=np.float64),
                np.ascontiguousarray(nprim, dtype=np.int64),
                np.ascontiguousarray(pair_bounds, dtype=np.float64),
                shell_starts,
                shell_stops,
                float(screen_tol),
            )
            eri, computed, skipped = result
            return (
                (np.asarray(eri, dtype=np.float64), int(computed), int(skipped)),
                "rys-cython-blocked",
            )
        return (
            _compute_dense_eri_serial_shellblocked_rys(signatures, pair_bounds, screen_tol),
            "rys-python-shellblocked",
        )

    if workers > 1:
        return (
            _compute_dense_eri_parallel(signatures, pair_bounds, screen_tol, workers),
            "python-parallel",
        )
    return (
        _compute_dense_eri_serial_shellblocked(signatures, pair_bounds, screen_tol),
        "python-shellblocked",
    )


def _compute_dense_eri_serial(signatures, pair_bounds, screen_tol):
    result, _builder = _compute_dense_eri_with_backend(
        signatures,
        pair_bounds,
        screen_tol,
        backend="auto",
        workers=1,
    )
    return result


def _init_builtin_eri_worker(signatures, pairs, pair_bounds, screen_tol):
    global _NATIVE_PAR_SIGNATURES, _NATIVE_PAR_PAIRS, _NATIVE_PAR_PAIR_BOUNDS, _NATIVE_PAR_PAIR_BOUND_VEC, _NATIVE_PAR_SCREEN_TOL
    _NATIVE_PAR_SIGNATURES = signatures
    _NATIVE_PAR_PAIRS = pairs
    _NATIVE_PAR_PAIR_BOUNDS = pair_bounds
    _NATIVE_PAR_PAIR_BOUND_VEC = pair_bounds[pairs[:, 0], pairs[:, 1]]
    _NATIVE_PAR_SCREEN_TOL = float(screen_tol)


def _eri_chunk_worker(start, stop):
    p_idx = []
    q_idx = []
    r_idx = []
    s_idx = []
    values = []
    skipped = 0

    for pq_idx in range(start, stop):
        p, q = _NATIVE_PAR_PAIRS[pq_idx]
        bound_pq = _NATIVE_PAR_PAIR_BOUND_VEC[pq_idx]
        sig_p = _NATIVE_PAR_SIGNATURES[p]
        sig_q = _NATIVE_PAR_SIGNATURES[q]
        for rs_idx in range(pq_idx + 1):
            r, s = _NATIVE_PAR_PAIRS[rs_idx]
            if _NATIVE_PAR_SCREEN_TOL > 0.0 and bound_pq * _NATIVE_PAR_PAIR_BOUND_VEC[rs_idx] < _NATIVE_PAR_SCREEN_TOL:
                skipped += 1
                continue

            value = float(
                _contracted_eri_from_signatures(sig_p, sig_q, _NATIVE_PAR_SIGNATURES[r], _NATIVE_PAR_SIGNATURES[s])
            )
            if _NATIVE_PAR_SCREEN_TOL > 0.0 and abs(value) < _NATIVE_PAR_SCREEN_TOL:
                skipped += 1
                continue

            p_idx.append(p)
            q_idx.append(q)
            r_idx.append(r)
            s_idx.append(s)
            values.append(value)

    return (
        np.asarray(p_idx, dtype=np.int32),
        np.asarray(q_idx, dtype=np.int32),
        np.asarray(r_idx, dtype=np.int32),
        np.asarray(s_idx, dtype=np.int32),
        np.asarray(values, dtype=float),
        skipped,
    )


def _compute_dense_eri_parallel(signatures, pair_bounds, screen_tol, workers):
    nao = len(signatures)
    eri = np.zeros((nao, nao, nao, nao), dtype=float)
    pairs = _unique_ao_pairs(nao)
    if len(pairs) == 0:
        return eri, 0, 0

    chunk = max(1, len(pairs) // max(workers * 4, 1))
    tasks = [(start, min(start + chunk, len(pairs))) for start in range(0, len(pairs), chunk)]
    skipped = 0
    computed = 0

    start_methods = mp.get_all_start_methods()
    ctx = mp.get_context("fork") if "fork" in start_methods else None
    executor_kwargs = {}
    if ctx is not None:
        executor_kwargs["mp_context"] = ctx

    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_builtin_eri_worker,
            initargs=(signatures, pairs, pair_bounds, screen_tol),
            **executor_kwargs,
        ) as pool:
            for p_idx, q_idx, r_idx, s_idx, values, chunk_skipped in pool.map(
                _eri_chunk_worker_from_task, tasks
            ):
                skipped += int(chunk_skipped)
                computed += int(values.size)
                if values.size:
                    _store_eri_eightfold_batch(eri, p_idx, q_idx, r_idx, s_idx, values)
    except (PermissionError, OSError):
        return _compute_dense_eri_serial_shellblocked(signatures, pair_bounds, screen_tol)

    return eri, computed, skipped


def _eri_chunk_worker_from_task(task):
    return _eri_chunk_worker(*task)


def _remap_packed_pair_factors(factors_packed, pairs, nao):
    factors_packed = np.asarray(factors_packed)
    pairs = np.asarray(pairs, dtype=np.int64)
    npair = int(nao) * (int(nao) + 1) // 2
    factors = np.zeros((factors_packed.shape[0], npair), dtype=factors_packed.dtype)
    for pair_idx, (i, j) in enumerate(pairs):
        factors[:, _packed_pair_index(int(i), int(j))] = factors_packed[:, pair_idx]
    return factors


def _unpack_packed_pair_factors(factors_packed, pairs, nao):
    rank = factors_packed.shape[0]
    factors = np.zeros((rank, nao, nao), dtype=factors_packed.dtype)
    for pair_idx, (i, j) in enumerate(pairs):
        factors[:, i, j] = factors_packed[:, pair_idx]
        if i != j:
            factors[:, j, i] = factors_packed[:, pair_idx]
    return factors


def _pivoted_cholesky_from_integral_oracle(signatures, pair_bounds, tol=1e-8, max_rank=None, screen_tol=0.0, packed=False):
    nao = len(signatures)
    pairs = _unique_ao_pairs(nao)
    npair = len(pairs)
    if max_rank is None:
        max_rank = npair
    max_rank = min(int(max_rank), npair)

    diag = np.array(
        [max(float(np.real(pair_bounds[i, j] * pair_bounds[i, j])), 0.0) for i, j in pairs],
        dtype=float,
    )
    columns = []
    pair_blocks = _shell_pair_blocks_from_signatures(signatures, pair_bounds)

    for _ in range(max_rank):
        pivot = int(np.argmax(diag))
        delta = float(diag[pivot])
        if delta <= tol:
            break

        pi, pj = pairs[pivot]
        pivot_bound = pair_bounds[pi, pj]
        col = np.zeros(npair, dtype=float)
        pivot_sig_i = signatures[pi]
        pivot_sig_j = signatures[pj]
        for pair_block in pair_blocks:
            if screen_tol > 0.0 and pivot_bound * pair_block["bound_max"] < screen_tol:
                continue

            pair_indices = pair_block["pair_indices"]
            values = np.zeros(pair_indices.size, dtype=float)
            for local_idx, pair_idx in enumerate(pair_indices):
                if screen_tol > 0.0 and pivot_bound * float(pair_block["bounds"][local_idx]) < screen_tol:
                    continue
                values[local_idx] = float(
                    _contracted_eri_from_signatures(
                        pair_block["sig_p"][local_idx],
                        pair_block["sig_q"][local_idx],
                        pivot_sig_i,
                        pivot_sig_j,
                    )
                )
            col[pair_indices] = values

        if columns:
            chol = np.asarray(columns)
            col -= chol.T @ chol[:, pivot].conj()

        delta = float(np.real(col[pivot]))
        if delta <= tol:
            diag[pivot] = 0.0
            continue

        vector = col / math.sqrt(delta)
        columns.append(vector)
        diag -= np.real(vector * vector.conj())
        diag = np.maximum(diag, 0.0)

    factors_packed = (
        np.asarray(columns, dtype=float)
        if columns
        else np.empty((0, npair), dtype=float)
    )
    if packed:
        return PackedRIFactors(factors_packed, nao)
    return _unpack_packed_pair_factors(factors_packed, pairs, nao)

ALIAS = {
    'minao'      : 'ano-r0.1.gbs',
    '631g'       : '6-31g.1.gbs',
    'sto3g'      : "sto-3g.1.gbs",
    'sto6g'      : 'sto-6g.1.gbs',
    '631g**'     : "6-31g_st__st_.0.gbs",
    '6311g**'    : "6-311g_st__st_.0.gbs",
    '6311g'      : "6-311g.0.gbs",
    '631g++'     : "/6-31g++.gbs",
    '631g*'      : "6-31g_st_.0.gbs",
    '631+g*'     : "6-31+g_st_.0.gbs",
    '631+g(d)'   : "6-31+g_st_.0.gbs",
    '631+g**'    : "6-31+g_st__st_.0.gbs",
    '631+g(d,p)' : "6-31+g_st__st_.0.gbs",
    '631++g*'    : "6-31++g_st_.0.gbs",
    '631++g(d)'  : "6-31++g_st_.0.gbs",
    '631++g**'   : "6-31++g_st__st_.0.gbs",
    '631++g(d,p)': "6-31++g_st__st_.0.gbs",
    'ccpvdz'     : 'cc-pvdz.0.gbs'    ,
    'ccpvtz'     : 'cc-pvtz.0.gbs'    ,
    'ccpvqz'     : 'cc-pvqz.0.gbs'    ,
    'ccpv5z'     : 'cc-pv5z.0.gbs'    ,
    'ccpvdpdz'   : 'cc-pvdpdz.dat'  ,
    'augccpvdz'  : 'aug-cc-pvdz.0.gbs',
    'augccpvtz'  : 'aug-cc-pvtz.0.gbs',
    'augccpvqz'  : 'aug-cc-pvqz.0.gbs',
    'augccpv5z'  : 'aug-cc-pv5z.0.gbs',
    'augccpvdpdz': 'aug-cc-pvdpdz.dat',
    'ccpvdzdk'   : 'cc-pvdz-dk.dat' ,
    'ccpvtzdk'   : 'cc-pvtz-dk.dat' ,
    'ccpvqzdk'   : 'cc-pvqz-dk.dat' ,
    'ccpv5zdk'   : 'cc-pv5z-dk.dat' ,
    'ccpvdzdkh'  : 'cc-pvdz-dk.dat' ,
    'ccpvtzdkh'  : 'cc-pvtz-dk.dat' ,
    'ccpvqzdkh'  : 'cc-pvqz-dk.dat' ,
    'ccpv5zdkh'  : 'cc-pv5z-dk.dat' ,
}


def _normalize_basis_lookup_name(name):
    return str(name).replace('-', '').replace(' ', '').lower()


def _basis_dict_from_pyscf_data(data_by_symbol):
    basis_dict = {}
    for symbol, shells in data_by_symbol.items():
        converted = []
        for shell in shells:
            angular_momentum = shell[0]
            if not isinstance(angular_momentum, (int, np.integer)):
                raise NotImplementedError(
                    "Spinor/kappa-resolved PySCF basis data are not supported."
                )
            rows = np.asarray(shell[1:], dtype=float)
            if rows.ndim != 2 or rows.shape[1] < 2:
                raise ValueError(f"Invalid basis shell for element {symbol!r}.")
            converted.append((
                int(angular_momentum),
                np.asarray(rows[:, 0], dtype=float),
                np.asarray(rows[:, 1:], dtype=float),
            ))
        basis_dict[str(symbol)] = converted
    return basis_dict


def load_basis_dict(basis, atoms):
    """Load native basis data, accepting explicit or PySCF-named tables."""
    if hasattr(basis, "items"):
        raw = dict(basis)
        if all(
            isinstance(shell, tuple) and len(shell) == 3
            for shells in raw.values()
            for shell in shells
        ):
            return raw
        return _basis_dict_from_pyscf_data(raw)

    try:
        return parse_gbs(_basis_path(basis))
    except ValueError as native_error:
        try:
            from pyscf import gto as pyscf_gto
        except ImportError:  # pragma: no cover - optional dependency
            raise native_error
        symbols = tuple(dict.fromkeys(str(symbol) for symbol in atoms))
        try:
            data = {
                symbol: pyscf_gto.basis.load(str(basis), symbol)
                for symbol in symbols
            }
        except Exception:
            raise native_error from None
        return _basis_dict_from_pyscf_data(data)


@lru_cache(maxsize=256)
def _basis_path(basis_name):
    if not isinstance(basis_name, str):
        raise NotImplementedError('Customized basis not supported yet.')

    basis_dir = os.path.abspath(f'{pyqed.__file__}/../qchem/basis_set/')
    key = _normalize_basis_lookup_name(basis_name)
    if key in ALIAS:
        aliased = os.path.join(basis_dir, ALIAS[key].lstrip('/'))
        if os.path.exists(aliased):
            return aliased

    candidates = []
    for entry in os.listdir(basis_dir):
        stem = re.sub(r'\.(?:[01]\.)?(?:gbs|dat)$', '', entry, flags=re.IGNORECASE)
        if _normalize_basis_lookup_name(stem) == key:
            candidates.append(entry)

    if not candidates:
        raise ValueError(
            f"Unsupported basis '{basis_name}' for the builtin integral driver."
        )

    def _basis_sort_key(name):
        lower = name.lower()
        if lower.endswith('.0.gbs'):
            return (0, lower)
        if lower.endswith('.1.gbs'):
            return (1, lower)
        return (2, lower)

    return os.path.join(basis_dir, sorted(candidates, key=_basis_sort_key)[0])


def _auxbasis_defines_symbols(auxbasis, symbols):
    try:
        basis_dict = parse_gbs(_basis_path(auxbasis))
    except ValueError:
        return False
    return all(symbol in basis_dict for symbol in symbols)


def _default_auxbasis_name(primary_basis, purpose="jk", required_symbols=None):
    basis = str(primary_basis)
    lower = basis.lower()
    purpose = str(purpose or "jk").lower().replace("_", "-")
    prefer_jk = purpose in {"auto", "j", "jk", "scf", "hf", "rhf"}
    required_symbols = tuple(dict.fromkeys(required_symbols or ()))

    def choose(candidate):
        try:
            _basis_path(candidate)
        except ValueError:
            return None
        if required_symbols and not _auxbasis_defines_symbols(candidate, required_symbols):
            return None
        return candidate

    if lower.startswith("6-311"):
        candidate = choose("cc-pvtz-jkfit")
        if candidate is not None:
            return candidate
    if lower.startswith("6-31"):
        candidate = choose("cc-pvdz-jkfit")
        if candidate is not None:
            return candidate
    if prefer_jk:
        candidates = (
            f"{basis}-jkfit",
            f"{basis}-j",
            f"{basis}-rifit",
            f"{basis}_st_-j",
            f"{basis}_st_-rifit",
            "def2-universal-jkfit",
            "def2-sv(p)-jkfit",
            "def2-universal-jfit",
        )
    else:
        candidates = (
            f"{basis}-rifit",
            f"{basis}-jkfit",
            f"{basis}-j",
            f"{basis}_st_-rifit",
            f"{basis}_st_-j",
            "def2-svp-rifit",
            "def2-universal-jfit",
            "def2-universal-jkfit",
        )
    for candidate in candidates:
        candidate = choose(candidate)
        if candidate is not None:
            return candidate
    raise ValueError(
        "Native RI requires an auxiliary basis. Pass options={'auxbasis': '...'} "
        f"or use a primary basis with a bundled RI/J-fit partner; no default was found for {basis!r}."
    )


def _compute_aux_coulomb_metric(aux_signatures):
    naux = len(aux_signatures)
    metric = np.zeros((naux, naux), dtype=float)
    for p in range(naux):
        for q in range(p + 1):
            value = _contracted_two_center_coulomb_from_signatures(
                aux_signatures[p], aux_signatures[q]
            )
            metric[p, q] = value
            metric[q, p] = value
    return metric


def _compute_native_ri_tensors_cython(signatures, aux_signatures):
    if _basis_cy is None:
        return None
    shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
    aux_shells, aux_origins, aux_exps, aux_weights, aux_nprim = _pack_signatures_for_numba(aux_signatures)
    try:
        metric, j3 = _basis_cy.compute_ri_tensors(
            np.ascontiguousarray(shells, dtype=np.int64),
            np.ascontiguousarray(origins, dtype=np.float64),
            np.ascontiguousarray(exps, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
            np.ascontiguousarray(nprim, dtype=np.int64),
            np.ascontiguousarray(aux_shells, dtype=np.int64),
            np.ascontiguousarray(aux_origins, dtype=np.float64),
            np.ascontiguousarray(aux_exps, dtype=np.float64),
            np.ascontiguousarray(aux_weights, dtype=np.float64),
            np.ascontiguousarray(aux_nprim, dtype=np.int64),
        )
    except Exception:
        return None
    return np.asarray(metric, dtype=np.float64), np.asarray(j3, dtype=np.float64)


def _compute_native_ri_pair_tensors_cpp(
    signatures, aux_signatures, pair_bounds, ri_screen_tol,
    primary_transform=None, aux_transform=None, factor_options=None, pair_support=None, workers=None,
    *, omega=0.,
):
    """Build packed integrals, or stream them into metric-whitened factors.

    Positive ``omega`` selects erfc(omega*r)/r in both the metric and triplets.
    ``workers`` uses the shared integral thread pool for metric and shell-pair
    work; streamed whitening callbacks run on the calling thread. Parallel
    shell pairs are scheduled by estimated contraction cost within each
    bounded streaming block, without changing primitive summation order.

    Streaming adapts PySCF's shell-block/whitening organization (Sun et al.,
    WIREs Comput. Mol. Sci. 8, e1340, 2018, doi:10.1002/wcms.1340), not its
    libcint engine. The OS/HGP integrals and screening are unchanged. Complete
    supported shells and shell-ordered transforms are required when streaming.
    """
    global _NATIVE_RI_LAST_KERNEL_INFO
    _NATIVE_RI_LAST_KERNEL_INFO = {}
    if _integrals_cpp is None or not hasattr(_integrals_cpp, "compute_ri_tensors_packed"):
        return None
    shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
    aux_shells, aux_origins, aux_exps, aux_weights, aux_nprim = _pack_signatures_for_numba(aux_signatures)
    transforms = () if primary_transform is None else (
        np.ascontiguousarray(primary_transform, dtype=np.float64),
        np.ascontiguousarray(aux_transform, dtype=np.float64),
    )
    workers = resolve_workers(workers)
    factors = factor_info = operator = projected_metric = None
    scratch = result = None
    whitening_seconds = block_seconds = 0.0
    blocks = peak_pairs = 0
    if factor_options is not None:
        build_data = factor_options.get("build_data")
        nprimary = len(signatures) if primary_transform is None else primary_transform.shape[1]
        naux = len(aux_signatures) if aux_transform is None else aux_transform.shape[1]
        npair = nprimary*(nprimary+1)//2
        block_size = factor_options.get("block_size")
        block_size = max(1, int(block_size)) if block_size is not None else max(1, (16 << 20)//max(8*naux, 1))

        def consume(array, start, stop):
            nonlocal factors, factor_info, operator, whitening_seconds, block_seconds, blocks, peak_pairs
            nonlocal projected_metric, scratch
            begin = time.perf_counter()
            if start is None:
                projected_metric = _project_ri_metric(array, aux_transform)
                operator, factor_info = _ri_metric_operator(
                    projected_metric, factor_options.get("tol", 1e-10), factor_options.get("solver", "auto"))
                if (build_data is not None and factor_info["metric_solver"] == "cholesky"
                        and operator.nbytes + pair_bounds.nbytes + 8*len(array) <= 32 << 20):
                    build_data.update(root=operator, norms=np.sqrt(abs(np.diag(array))))
                shape = (factor_info["metric_rank"], npair)
                memory_mb = factor_options.get("memory_mb", 32)
                factors, scratch = _ri_panel_storage(shape, memory_mb)
                factor_info["block_size"] = block_size
            else:
                out = None if scratch is not None else factors[:, start:stop]
                panel = _whiten_ri_block(operator, array, factor_info["metric_solver"],
                                         out=out, workers=workers)
                if scratch is not None:
                    _write_ri_panel(scratch, panel, start, npair)
                blocks += 1
                peak_pairs = max(peak_pairs, stop-start)
                block_seconds += time.perf_counter()-begin
            whitening_seconds += time.perf_counter()-begin

        transforms = (*transforms, consume, block_size) if transforms else (None, None, consume, block_size)
    if pair_support is not None:
        if transforms:
            raise ValueError('Pair-selected RI tensors require unprojected output.')
        support = np.asarray(pair_support, dtype=bool)
        if support.shape != (len(signatures), len(signatures)) or not np.array_equal(support, support.T):
            raise ValueError('RI pair support must be a symmetric AO square mask.')
        transforms = (None, None, None, 0, np.ascontiguousarray(support))
    try:
        result = _integrals_cpp.compute_ri_tensors_packed(
            np.ascontiguousarray(shells, dtype=np.int64),
            np.ascontiguousarray(origins, dtype=np.float64),
            np.ascontiguousarray(exps, dtype=np.float64),
            np.ascontiguousarray(weights, dtype=np.float64),
            np.ascontiguousarray(nprim, dtype=np.int64),
            np.ascontiguousarray(aux_shells, dtype=np.int64),
            np.ascontiguousarray(aux_origins, dtype=np.float64),
            np.ascontiguousarray(aux_exps, dtype=np.float64),
            np.ascontiguousarray(aux_weights, dtype=np.float64),
            np.ascontiguousarray(aux_nprim, dtype=np.int64),
            np.ascontiguousarray(pair_bounds, dtype=np.float64),
            float(ri_screen_tol),
            *(tuple(transforms) + (None, None, None, 0, None)[len(transforms):]),
            int(workers),
            float(omega),
        )
        metric, j3_pair, computed, skipped, shell_blocked, metric_seconds, triplet_seconds = result
    except Exception:
        if omega or factor_options is not None or pair_support is not None:
            raise
        return None
    finally:
        if scratch is not None:
            with scratch:
                if result is not None:
                    factors = np.memmap(scratch, mode="r+", dtype=np.float64,
                                        shape=(factor_info["metric_rank"], npair))
    if projected_metric is not None:
        metric = projected_metric
    elif primary_transform is not None:
        metric = _project_ri_metric(metric, aux_transform)
    ntask = len(_contiguous_shell_blocks_from_signatures(signatures)) if shell_blocked else len(signatures)
    kernel_info = {
        "tensor_kernel": "cpp-shell-block-vrr-hrr" if shell_blocked else "cpp-ao-loop-packed",
        "parallel_mode": "threads" if workers > 1 else "serial",
        "workers": int(workers),
        "shell_blocked": bool(shell_blocked),
        "task_count": ntask*(ntask+1)//2,
        "spherical_output": primary_transform is not None,
        "metric_seconds": float(metric_seconds),
        "triplet_seconds": float(triplet_seconds-block_seconds),
    }
    if factor_options is not None:
        j3_pair = factors
        kernel_info.update(
            streamed=True, factor_info=factor_info, whitening_seconds=whitening_seconds,
            block_count=blocks, peak_block_pairs=peak_pairs, whitening_workers=int(workers))
        if build_data is not None:
            build_data["kernel_info"] = kernel_info
    _NATIVE_RI_LAST_KERNEL_INFO = kernel_info
    return (
        np.asarray(metric, dtype=np.float64),
        np.asarray(j3_pair, dtype=np.float64),
        int(computed),
        int(skipped),
    )


def _compute_native_ri_pair_tensors_cython(signatures, aux_signatures, pair_bounds, ri_screen_tol):
    global _NATIVE_RI_LAST_KERNEL_INFO
    _NATIVE_RI_LAST_KERNEL_INFO = {}
    if _basis_cy is None or not hasattr(_basis_cy, "compute_ri_tensors_packed"):
        return None
    shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
    aux_shells, aux_origins, aux_exps, aux_weights, aux_nprim = _pack_signatures_for_numba(aux_signatures)
    shells = np.ascontiguousarray(shells, dtype=np.int64)
    origins = np.ascontiguousarray(origins, dtype=np.float64)
    exps = np.ascontiguousarray(exps, dtype=np.float64)
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    nprim = np.ascontiguousarray(nprim, dtype=np.int64)
    aux_shells = np.ascontiguousarray(aux_shells, dtype=np.int64)
    aux_origins = np.ascontiguousarray(aux_origins, dtype=np.float64)
    aux_exps = np.ascontiguousarray(aux_exps, dtype=np.float64)
    aux_weights = np.ascontiguousarray(aux_weights, dtype=np.float64)
    aux_nprim = np.ascontiguousarray(aux_nprim, dtype=np.int64)
    pair_bounds = np.ascontiguousarray(pair_bounds, dtype=np.float64)
    if hasattr(_basis_cy, "compute_ri_j3_packed_range_shell_blocked_cached"):
        max_primary_l = max((sum(sig[0]) for sig in signatures), default=0)
        if max_primary_l <= 2 and len(aux_signatures) * (len(signatures) * (len(signatures) + 1) // 2) <= 2_000_000:
            try:
                metric = np.asarray(
                    _basis_cy.compute_aux_metric(
                        aux_shells,
                        aux_origins,
                        aux_exps,
                        aux_weights,
                        aux_nprim,
                    ),
                    dtype=np.float64,
                )
                aux_diag = np.ascontiguousarray(
                    np.sqrt(np.maximum(np.abs(np.diag(metric)), 0.0)),
                    dtype=np.float64,
                )
                shell_blocks = _contiguous_shell_blocks_from_signatures(signatures)
                aux_shell_blocks = _contiguous_shell_blocks_from_signatures(aux_signatures)
                shell_starts = np.ascontiguousarray([start for start, _ in shell_blocks], dtype=np.int64)
                shell_stops = np.ascontiguousarray([stop for _, stop in shell_blocks], dtype=np.int64)
                aux_shell_starts = np.ascontiguousarray([start for start, _ in aux_shell_blocks], dtype=np.int64)
                aux_shell_stops = np.ascontiguousarray([stop for _, stop in aux_shell_blocks], dtype=np.int64)
                shell_pair_cache = _precompute_shell_pair_geometry(
                    shell_starts,
                    shell_stops,
                    origins,
                    exps,
                    nprim,
                )
                j3_pair, computed, skipped = _basis_cy.compute_ri_j3_packed_range_shell_blocked_cached(
                    shells,
                    origins,
                    exps,
                    weights,
                    nprim,
                    aux_shells,
                    aux_origins,
                    aux_exps,
                    aux_weights,
                    aux_nprim,
                    0,
                    int(aux_shells.shape[0]),
                    pair_bounds,
                    aux_diag,
                    shell_starts,
                    shell_stops,
                    aux_shell_starts,
                    aux_shell_stops,
                    *shell_pair_cache,
                    float(ri_screen_tol),
                )
                _NATIVE_RI_LAST_KERNEL_INFO = {
                    "tensor_kernel": "shell-block-vrr-hrr",
                    "parallel_mode": "serial",
                    "shell_blocked": True,
                    "shell_pair_cache": True,
                    "task_count": 1,
                    "max_primary_l": int(max_primary_l),
                }
                return (
                    metric,
                    np.asarray(j3_pair, dtype=np.float64),
                    int(computed),
                    int(skipped),
                )
            except Exception:
                pass
    try:
        metric, j3_pair, computed, skipped = _basis_cy.compute_ri_tensors_packed(
            shells,
            origins,
            exps,
            weights,
            nprim,
            aux_shells,
            aux_origins,
            aux_exps,
            aux_weights,
            aux_nprim,
            pair_bounds,
            float(ri_screen_tol),
        )
    except Exception:
        return None
    _NATIVE_RI_LAST_KERNEL_INFO = {
        "tensor_kernel": "ao-loop-packed",
        "parallel_mode": "serial",
        "shell_blocked": False,
        "task_count": 1,
    }
    return (
        np.asarray(metric, dtype=np.float64),
        np.asarray(j3_pair, dtype=np.float64),
        int(computed),
        int(skipped),
    )


def _precompute_shell_pair_geometry(shell_starts, shell_stops, origins, exps, nprim):
    nshell = int(len(shell_starts))
    max_prim = int(exps.shape[1])
    pair_cap = max_prim * max_prim
    n_pair_shell = nshell * nshell
    pair_n = np.zeros(n_pair_shell, dtype=np.int64)
    pair_a = np.zeros((n_pair_shell, pair_cap), dtype=np.float64)
    pair_b = np.zeros_like(pair_a)
    pair_p = np.zeros_like(pair_a)
    pair_px = np.zeros_like(pair_a)
    pair_py = np.zeros_like(pair_a)
    pair_pz = np.zeros_like(pair_a)

    for ish, p0 in enumerate(np.asarray(shell_starts, dtype=np.int64)):
        p0 = int(p0)
        for jsh, q0 in enumerate(np.asarray(shell_starts, dtype=np.int64)):
            q0 = int(q0)
            idx = ish * nshell + jsh
            out = 0
            ax, ay, az = origins[p0]
            bx, by, bz = origins[q0]
            for ip in range(int(nprim[p0])):
                aval = float(exps[p0, ip])
                for iq in range(int(nprim[q0])):
                    bval = float(exps[q0, iq])
                    pval = aval + bval
                    pair_a[idx, out] = aval
                    pair_b[idx, out] = bval
                    pair_p[idx, out] = pval
                    pair_px[idx, out] = (aval * ax + bval * bx) / pval
                    pair_py[idx, out] = (aval * ay + bval * by) / pval
                    pair_pz[idx, out] = (aval * az + bval * bz) / pval
                    out += 1
            pair_n[idx] = out

    return pair_n, pair_a, pair_b, pair_p, pair_px, pair_py, pair_pz


def _init_builtin_ri_cython_worker(
    shells,
    origins,
    exps,
    weights,
    nprim,
    aux_shells,
    aux_origins,
    aux_exps,
    aux_weights,
    aux_nprim,
    pair_bounds,
    aux_diag,
    shell_starts,
    shell_stops,
    aux_shell_starts,
    aux_shell_stops,
    shell_pair_cache,
    use_shell_blocked,
    ri_screen_tol,
):
    global _NATIVE_RI_CY_PACKED
    _NATIVE_RI_CY_PACKED = (
        shells,
        origins,
        exps,
        weights,
        nprim,
        aux_shells,
        aux_origins,
        aux_exps,
        aux_weights,
        aux_nprim,
        pair_bounds,
        aux_diag,
        shell_starts,
        shell_stops,
        aux_shell_starts,
        aux_shell_stops,
        shell_pair_cache,
        bool(use_shell_blocked),
        float(ri_screen_tol or 0.0),
    )


def _ri_three_center_pair_cython_chunk_worker(task):
    start, stop = task
    (
        shells,
        origins,
        exps,
        weights,
        nprim,
        aux_shells,
        aux_origins,
        aux_exps,
        aux_weights,
        aux_nprim,
        pair_bounds,
        aux_diag,
        shell_starts,
        shell_stops,
        aux_shell_starts,
        aux_shell_stops,
        shell_pair_cache,
        use_shell_blocked,
        ri_screen_tol,
    ) = _NATIVE_RI_CY_PACKED
    if use_shell_blocked:
        try:
            if shell_pair_cache is not None and hasattr(_basis_cy, "compute_ri_j3_packed_range_shell_blocked_cached"):
                (
                    shell_pair_n,
                    shell_pair_a,
                    shell_pair_b,
                    shell_pair_p,
                    shell_pair_px,
                    shell_pair_py,
                    shell_pair_pz,
                ) = shell_pair_cache
                block, computed, skipped = _basis_cy.compute_ri_j3_packed_range_shell_blocked_cached(
                    shells,
                    origins,
                    exps,
                    weights,
                    nprim,
                    aux_shells,
                    aux_origins,
                    aux_exps,
                    aux_weights,
                    aux_nprim,
                    int(start),
                    int(stop),
                    pair_bounds,
                    aux_diag,
                    shell_starts,
                    shell_stops,
                    aux_shell_starts,
                    aux_shell_stops,
                    shell_pair_n,
                    shell_pair_a,
                    shell_pair_b,
                    shell_pair_p,
                    shell_pair_px,
                    shell_pair_py,
                    shell_pair_pz,
                    ri_screen_tol,
                )
            else:
                block, computed, skipped = _basis_cy.compute_ri_j3_packed_range_shell_blocked(
                    shells,
                    origins,
                    exps,
                    weights,
                    nprim,
                    aux_shells,
                    aux_origins,
                    aux_exps,
                    aux_weights,
                    aux_nprim,
                    int(start),
                    int(stop),
                    pair_bounds,
                    aux_diag,
                    shell_starts,
                    shell_stops,
                    aux_shell_starts,
                    aux_shell_stops,
                    ri_screen_tol,
                )
        except Exception:
            block, computed, skipped = _basis_cy.compute_ri_j3_packed_range(
                shells,
                origins,
                exps,
                weights,
                nprim,
                aux_shells,
                aux_origins,
                aux_exps,
                aux_weights,
                aux_nprim,
                int(start),
                int(stop),
                pair_bounds,
                aux_diag,
                ri_screen_tol,
            )
    else:
        block, computed, skipped = _basis_cy.compute_ri_j3_packed_range(
            shells,
            origins,
            exps,
            weights,
            nprim,
            aux_shells,
            aux_origins,
            aux_exps,
            aux_weights,
            aux_nprim,
            int(start),
            int(stop),
            pair_bounds,
            aux_diag,
            ri_screen_tol,
        )
    return start, np.asarray(block, dtype=np.float64), int(computed), int(skipped)


def _init_builtin_aux_metric_cython_worker(
    aux_shells,
    aux_origins,
    aux_exps,
    aux_weights,
    aux_nprim,
):
    global _NATIVE_RI_CY_AUX_PACKED
    _NATIVE_RI_CY_AUX_PACKED = (
        aux_shells,
        aux_origins,
        aux_exps,
        aux_weights,
        aux_nprim,
    )


def _aux_metric_cython_chunk_worker(task):
    start, stop = task
    aux_shells, aux_origins, aux_exps, aux_weights, aux_nprim = _NATIVE_RI_CY_AUX_PACKED
    block = _basis_cy.compute_aux_metric_range(
        aux_shells,
        aux_origins,
        aux_exps,
        aux_weights,
        aux_nprim,
        int(start),
        int(stop),
    )
    return start, np.asarray(block, dtype=np.float64)


def _compute_aux_metric_cython_parallel(
    aux_shells,
    aux_origins,
    aux_exps,
    aux_weights,
    aux_nprim,
    workers,
):
    if _basis_cy is None or not hasattr(_basis_cy, "compute_aux_metric_range") or int(workers) <= 1:
        return None
    naux = int(aux_shells.shape[0])
    if naux == 0:
        return np.zeros((0, 0), dtype=np.float64)

    chunk = max(1, min(64, naux // max(int(workers) * 4, 1) or 1))
    tasks = [(start, min(start + chunk, naux)) for start in range(0, naux, chunk)]
    metric = np.zeros((naux, naux), dtype=np.float64)

    start_methods = mp.get_all_start_methods()
    ctx = mp.get_context("fork") if "fork" in start_methods else None
    executor_kwargs = {}
    if ctx is not None:
        executor_kwargs["mp_context"] = ctx

    try:
        with ProcessPoolExecutor(
            max_workers=int(workers),
            initializer=_init_builtin_aux_metric_cython_worker,
            initargs=(aux_shells, aux_origins, aux_exps, aux_weights, aux_nprim),
            **executor_kwargs,
        ) as pool:
            for start, block in pool.map(_aux_metric_cython_chunk_worker, tasks, chunksize=1):
                stop = start + block.shape[0]
                metric[start:stop, :] = block
                for p in range(start, stop):
                    local_p = p - start
                    metric[:p + 1, p] = block[local_p, :p + 1]
    except Exception:
        return None

    return metric


def _compute_native_ri_pair_tensors_cython_parallel(
    signatures,
    aux_signatures,
    pair_bounds,
    ri_screen_tol,
    workers,
):
    global _NATIVE_RI_LAST_KERNEL_INFO
    _NATIVE_RI_LAST_KERNEL_INFO = {}
    if (
        _basis_cy is None
        or not hasattr(_basis_cy, "compute_aux_metric")
        or not hasattr(_basis_cy, "compute_ri_j3_packed_range")
        or int(workers) <= 1
    ):
        return None

    shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
    aux_shells, aux_origins, aux_exps, aux_weights, aux_nprim = _pack_signatures_for_numba(aux_signatures)
    shells = np.ascontiguousarray(shells, dtype=np.int64)
    origins = np.ascontiguousarray(origins, dtype=np.float64)
    exps = np.ascontiguousarray(exps, dtype=np.float64)
    weights = np.ascontiguousarray(weights, dtype=np.float64)
    nprim = np.ascontiguousarray(nprim, dtype=np.int64)
    aux_shells = np.ascontiguousarray(aux_shells, dtype=np.int64)
    aux_origins = np.ascontiguousarray(aux_origins, dtype=np.float64)
    aux_exps = np.ascontiguousarray(aux_exps, dtype=np.float64)
    aux_weights = np.ascontiguousarray(aux_weights, dtype=np.float64)
    aux_nprim = np.ascontiguousarray(aux_nprim, dtype=np.int64)
    pair_bounds = np.ascontiguousarray(pair_bounds, dtype=np.float64)

    metric = _compute_aux_metric_cython_parallel(
        aux_shells,
        aux_origins,
        aux_exps,
        aux_weights,
        aux_nprim,
        workers,
    )
    if metric is None:
        try:
            metric = np.asarray(
                _basis_cy.compute_aux_metric(
                    aux_shells,
                    aux_origins,
                    aux_exps,
                    aux_weights,
                    aux_nprim,
                ),
                dtype=np.float64,
            )
        except Exception:
            return None

    naux = int(aux_shells.shape[0])
    nao = int(shells.shape[0])
    if naux == 0:
        return metric, np.zeros((0, nao * (nao + 1) // 2), dtype=np.float64), 0, 0

    npair = nao * (nao + 1) // 2
    aux_diag = np.ascontiguousarray(np.sqrt(np.maximum(np.abs(np.diag(metric)), 0.0)), dtype=np.float64)
    max_primary_l = max((sum(sig[0]) for sig in signatures), default=0)
    use_shell_blocked_j3 = (
        hasattr(_basis_cy, "compute_ri_j3_packed_range_shell_blocked_cached")
        and max_primary_l <= 2
    )
    if use_shell_blocked_j3:
        shell_blocks = _contiguous_shell_blocks_from_signatures(signatures)
        aux_shell_blocks = _contiguous_shell_blocks_from_signatures(aux_signatures)
        shell_starts = np.ascontiguousarray([start for start, _ in shell_blocks], dtype=np.int64)
        shell_stops = np.ascontiguousarray([stop for _, stop in shell_blocks], dtype=np.int64)
        aux_shell_starts = np.ascontiguousarray([start for start, _ in aux_shell_blocks], dtype=np.int64)
        aux_shell_stops = np.ascontiguousarray([stop for _, stop in aux_shell_blocks], dtype=np.int64)
        shell_pair_cache = _precompute_shell_pair_geometry(
            shell_starts,
            shell_stops,
            origins,
            exps,
            nprim,
        )
    else:
        shell_starts = np.zeros(0, dtype=np.int64)
        shell_stops = np.zeros(0, dtype=np.int64)
        aux_shell_starts = np.zeros(0, dtype=np.int64)
        aux_shell_stops = np.zeros(0, dtype=np.int64)
        shell_pair_cache = None
    bytes_per_aux = max(1, npair * np.dtype(np.float64).itemsize)
    if use_shell_blocked_j3:
        target_block_bytes = 16 * 1024 * 1024
        byte_limited_chunk = max(1, target_block_bytes // bytes_per_aux)
        work_limited_chunk = max(1, naux // max(int(workers) * 3, 1))
        chunk = max(1, max(byte_limited_chunk, work_limited_chunk))
    else:
        target_block_bytes = 4 * 1024 * 1024
        byte_limited_chunk = max(1, target_block_bytes // bytes_per_aux)
        work_limited_chunk = max(1, naux // max(int(workers) * 4, 1))
        chunk = max(1, min(byte_limited_chunk, max(1, work_limited_chunk)))
    if use_shell_blocked_j3:
        tasks = []
        task_start = None
        task_stop = None
        rows_in_task = 0
        for start, stop in zip(aux_shell_starts.tolist(), aux_shell_stops.tolist()):
            if task_start is None:
                task_start = int(start)
            task_stop = int(stop)
            rows_in_task += int(stop) - int(start)
            if rows_in_task >= chunk:
                tasks.append((task_start, task_stop))
                task_start = None
                task_stop = None
                rows_in_task = 0
        if task_start is not None:
            tasks.append((task_start, task_stop))
    else:
        tasks = [(start, min(start + chunk, naux)) for start in range(0, naux, chunk)]
    j3_pair = np.zeros((naux, npair), dtype=np.float64)
    computed = 0
    skipped = 0

    if use_shell_blocked_j3:
        def compute_thread_task(task):
            start, stop = task
            block, block_computed, block_skipped = _basis_cy.compute_ri_j3_packed_range_shell_blocked_cached(
                shells,
                origins,
                exps,
                weights,
                nprim,
                aux_shells,
                aux_origins,
                aux_exps,
                aux_weights,
                aux_nprim,
                int(start),
                int(stop),
                pair_bounds,
                aux_diag,
                shell_starts,
                shell_stops,
                aux_shell_starts,
                aux_shell_stops,
                *shell_pair_cache,
                ri_screen_tol,
            )
            return int(start), np.asarray(block, dtype=np.float64), int(block_computed), int(block_skipped)

        try:
            with ThreadPoolExecutor(max_workers=int(workers)) as pool:
                for start, block, block_computed, block_skipped in pool.map(compute_thread_task, tasks):
                    j3_pair[start:start + block.shape[0]] = block
                    computed += int(block_computed)
                    skipped += int(block_skipped)
            _NATIVE_RI_LAST_KERNEL_INFO = {
                "tensor_kernel": "shell-block-vrr-hrr",
                "parallel_mode": "thread",
                "shell_blocked": True,
                "shell_pair_cache": True,
                "task_count": int(len(tasks)),
                "chunk_rows": int(chunk),
                "workers": int(workers),
                "max_primary_l": int(max_primary_l),
            }
            return metric, j3_pair, computed, skipped
        except Exception:
            return None

    start_methods = mp.get_all_start_methods()
    ctx = mp.get_context("fork") if "fork" in start_methods else None
    executor_kwargs = {}
    if ctx is not None:
        executor_kwargs["mp_context"] = ctx

    try:
        with ProcessPoolExecutor(
            max_workers=int(workers),
            initializer=_init_builtin_ri_cython_worker,
            initargs=(
                shells,
                origins,
                exps,
                weights,
                nprim,
                aux_shells,
                aux_origins,
                aux_exps,
                aux_weights,
                aux_nprim,
                pair_bounds,
                aux_diag,
                shell_starts,
                shell_stops,
                aux_shell_starts,
                aux_shell_stops,
                shell_pair_cache,
                use_shell_blocked_j3,
                ri_screen_tol,
            ),
            **executor_kwargs,
        ) as pool:
            for start, block, block_computed, block_skipped in pool.map(
                _ri_three_center_pair_cython_chunk_worker, tasks, chunksize=1
            ):
                j3_pair[start:start + block.shape[0]] = block
                computed += int(block_computed)
                skipped += int(block_skipped)
    except Exception:
        return None

    _NATIVE_RI_LAST_KERNEL_INFO = {
        "tensor_kernel": "ao-loop-packed",
        "parallel_mode": "process",
        "shell_blocked": False,
        "task_count": int(len(tasks)),
        "chunk_rows": int(chunk),
        "workers": int(workers),
    }
    return metric, j3_pair, computed, skipped


def _resolve_ri_tensor_backend(mol):
    backend = str(
        getattr(mol, "builtin_ri_tensor_backend", getattr(mol, "native_ri_tensor_backend", "auto"))
    ).lower().replace("_", "-")
    aliases = {
        "compiled": "cython",
        "c": "cython",
        "c++": "cpp",
        "native": "auto",
        "serial": "python",
    }
    backend = aliases.get(backend, backend)
    if backend not in {"auto", "cython", "cpp", "python"}:
        raise ValueError("builtin_ri_tensor_backend must be 'auto', 'cpp', 'cython', or 'python'.")
    return backend


def _compute_three_center_tensor_from_signatures(signatures, aux_signatures):
    naux = len(aux_signatures)
    nao = len(signatures)
    j3 = np.zeros((naux, nao, nao), dtype=float)
    for p, aux_sig in enumerate(aux_signatures):
        for i in range(nao):
            for j in range(i + 1):
                value = _contracted_three_center_from_signatures(
                    signatures[i], signatures[j], aux_sig
                )
                j3[p, i, j] = value
                j3[p, j, i] = value
    return j3


def _compute_three_center_pair_tensor_from_signatures(signatures, aux_signatures, pair_bounds=None, ri_screen_tol=0.0):
    naux = len(aux_signatures)
    nao = len(signatures)
    npair = nao * (nao + 1) // 2
    aux_diag = np.ones(naux, dtype=float)
    if ri_screen_tol > 0.0:
        aux_diag = np.array([
            math.sqrt(max(abs(float(np.real(_contracted_two_center_coulomb_from_signatures(sig, sig)))), 0.0))
            for sig in aux_signatures
        ])
    j3 = np.zeros((naux, npair), dtype=float)
    computed = 0
    skipped = 0
    for p, aux_sig in enumerate(aux_signatures):
        pair = 0
        for i in range(nao):
            for j in range(i + 1):
                if (
                    ri_screen_tol > 0.0
                    and pair_bounds is not None
                    and pair_bounds[i, j] * aux_diag[p] < ri_screen_tol
                ):
                    skipped += 1
                    pair += 1
                    continue
                value = _contracted_three_center_from_signatures(
                    signatures[i], signatures[j], aux_sig
                )
                j3[p, pair] = value
                computed += 1
                pair += 1
    return j3, computed, skipped


def _init_builtin_ri_worker(signatures, aux_signatures, pair_bounds=None, aux_diag=None, ri_screen_tol=0.0):
    global _NATIVE_RI_AO_SIGNATURES, _NATIVE_RI_AUX_SIGNATURES
    global _NATIVE_RI_PAIR_BOUNDS, _NATIVE_RI_AUX_DIAG, _NATIVE_RI_SCREEN_TOL
    _NATIVE_RI_AO_SIGNATURES = signatures
    _NATIVE_RI_AUX_SIGNATURES = aux_signatures
    _NATIVE_RI_PAIR_BOUNDS = pair_bounds
    _NATIVE_RI_AUX_DIAG = aux_diag
    _NATIVE_RI_SCREEN_TOL = float(ri_screen_tol or 0.0)


def _ri_three_center_chunk_worker(task):
    start, stop = task
    signatures = _NATIVE_RI_AO_SIGNATURES
    aux_signatures = _NATIVE_RI_AUX_SIGNATURES
    nao = len(signatures)
    block = np.zeros((stop - start, nao, nao), dtype=float)
    for local_p, p in enumerate(range(start, stop)):
        aux_sig = aux_signatures[p]
        for i in range(nao):
            sig_i = signatures[i]
            for j in range(i + 1):
                value = _contracted_three_center_from_signatures(sig_i, signatures[j], aux_sig)
                block[local_p, i, j] = value
                block[local_p, j, i] = value
    return start, block


def _ri_three_center_pair_chunk_worker(task):
    start, stop = task
    signatures = _NATIVE_RI_AO_SIGNATURES
    aux_signatures = _NATIVE_RI_AUX_SIGNATURES
    pair_bounds = _NATIVE_RI_PAIR_BOUNDS
    aux_diag = _NATIVE_RI_AUX_DIAG
    ri_screen_tol = _NATIVE_RI_SCREEN_TOL
    nao = len(signatures)
    npair = nao * (nao + 1) // 2
    block = np.zeros((stop - start, npair), dtype=float)
    computed = 0
    skipped = 0
    for local_p, p in enumerate(range(start, stop)):
        aux_sig = aux_signatures[p]
        pair = 0
        for i in range(nao):
            sig_i = signatures[i]
            for j in range(i + 1):
                if (
                    ri_screen_tol > 0.0
                    and pair_bounds is not None
                    and aux_diag is not None
                    and pair_bounds[i, j] * aux_diag[p] < ri_screen_tol
                ):
                    skipped += 1
                    pair += 1
                    continue
                block[local_p, pair] = _contracted_three_center_from_signatures(
                    sig_i, signatures[j], aux_sig
                )
                computed += 1
                pair += 1
    return start, block, computed, skipped


def _compute_three_center_tensor_parallel(signatures, aux_signatures, workers):
    naux = len(aux_signatures)
    nao = len(signatures)
    if workers <= 1 or naux == 0:
        return _compute_three_center_tensor_from_signatures(signatures, aux_signatures)

    chunk = max(1, naux // max(workers * 4, 1))
    tasks = [(start, min(start + chunk, naux)) for start in range(0, naux, chunk)]
    j3 = np.zeros((naux, nao, nao), dtype=float)

    start_methods = mp.get_all_start_methods()
    ctx = mp.get_context("fork") if "fork" in start_methods else None
    executor_kwargs = {}
    if ctx is not None:
        executor_kwargs["mp_context"] = ctx

    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_builtin_ri_worker,
            initargs=(signatures, aux_signatures),
            **executor_kwargs,
        ) as pool:
            for start, block in pool.map(_ri_three_center_chunk_worker, tasks):
                j3[start:start + block.shape[0]] = block
    except (PermissionError, OSError):
        return _compute_three_center_tensor_from_signatures(signatures, aux_signatures)

    return j3


def _compute_three_center_pair_tensor_parallel(
    signatures,
    aux_signatures,
    workers,
    pair_bounds=None,
    ri_screen_tol=0.0,
):
    naux = len(aux_signatures)
    nao = len(signatures)
    if workers <= 1 or naux == 0:
        return _compute_three_center_pair_tensor_from_signatures(
            signatures,
            aux_signatures,
            pair_bounds=pair_bounds,
            ri_screen_tol=ri_screen_tol,
        )

    aux_diag = None
    if ri_screen_tol > 0.0:
        aux_diag = np.array([
            math.sqrt(max(abs(float(np.real(_contracted_two_center_coulomb_from_signatures(sig, sig)))), 0.0))
            for sig in aux_signatures
        ])

    npair = nao * (nao + 1) // 2
    chunk = max(1, naux // max(workers * 4, 1))
    tasks = [(start, min(start + chunk, naux)) for start in range(0, naux, chunk)]
    j3 = np.zeros((naux, npair), dtype=float)
    computed = 0
    skipped = 0

    start_methods = mp.get_all_start_methods()
    ctx = mp.get_context("fork") if "fork" in start_methods else None
    executor_kwargs = {}
    if ctx is not None:
        executor_kwargs["mp_context"] = ctx

    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_builtin_ri_worker,
            initargs=(signatures, aux_signatures, pair_bounds, aux_diag, ri_screen_tol),
            **executor_kwargs,
        ) as pool:
            for start, block, block_computed, block_skipped in pool.map(
                _ri_three_center_pair_chunk_worker, tasks
            ):
                j3[start:start + block.shape[0]] = block
                computed += int(block_computed)
                skipped += int(block_skipped)
    except Exception:
        return _compute_three_center_pair_tensor_from_signatures(
            signatures,
            aux_signatures,
            pair_bounds=pair_bounds,
            ri_screen_tol=ri_screen_tol,
        )

    return j3, computed, skipped


def _ri_metric_operator(metric, tol, solver):
    solver = str(solver or "auto").lower().replace("_", "-")
    if solver not in {"auto", "cholesky", "eig", "eigh"}:
        raise ValueError("builtin_ri_metric_solver must be 'auto', 'cholesky', or 'eigh'.")
    if solver in {"auto", "cholesky"}:
        try:
            return np.asfortranarray(np.linalg.cholesky(metric)), {
                "metric_solver": "cholesky", "metric_rank": int(metric.shape[0])}
        except np.linalg.LinAlgError:
            if solver == "cholesky":
                raise
    evals, evecs = np.linalg.eigh(metric)
    keep = evals > float(tol)
    if not np.any(keep):
        raise ValueError("Auxiliary Coulomb metric has no eigenvalues above ri_metric_tol.")
    return evecs[:, keep].T / np.sqrt(evals[keep])[:, None], {
        "metric_solver": "eigh", "metric_rank": int(np.count_nonzero(keep)),
        "metric_min_eig": float(evals[0]), "metric_max_eig": float(evals[-1])}


def _whiten_ri_block(operator, block, solver, *, out=None, workers=None):
    """Solve independent pair columns into packed storage without an inverse.

    The shared integral pool is reused sequentially after shell assembly.
    BLAS threads must remain one; no full three-center tensor is introduced.
    """
    workers = resolve_workers(workers)
    if out is None:
        out = np.empty((operator.shape[0], block.shape[1]), dtype=np.float64)
    if _integrals_cpp is not None and hasattr(_integrals_cpp, "whiten_ri_block"):
        _integrals_cpp.whiten_ri_block(
            operator, block, out, workers, solver == "cholesky",
            _ri_blas.__pyx_capi__["dtrsm" if solver == "cholesky" else "dgemm"])
    elif solver == "cholesky":
        from scipy.linalg.blas import dtrsm
        out[:] = dtrsm(1.0, operator, block.T, lower=True, trans_a=1,
                       side=1, overwrite_b=True).T
    else:
        out[:] = operator @ block
    return out


def _metric_factorize_ri(
    metric, j3_pair, tol=1e-10, solver="auto", block_size=None, disk_backed=False, workers=None,
    *, memory_mb=32,
):
    """Whiten packed three-center factors in bounded pair blocks.

    Disk-backed output preserves the same RI metric and rank selection; it
    changes storage only. Temporary files are released with the arrays.
    """
    metric = np.asarray(metric, dtype=np.float64)
    j3_pair = np.asarray(j3_pair, dtype=np.float64)
    naux, npair = j3_pair.shape
    if block_size is None:
        block_size = max(1, min(npair, (16 << 20) // max(8 * naux, 1)))
    else:
        block_size = max(1, int(block_size))

    operator, info = _ri_metric_operator(metric, tol, solver)
    shape = (info["metric_rank"], npair)
    factors, scratch = _ri_panel_storage(shape, memory_mb if disk_backed else math.inf)
    try:
        for start in range(0, npair, block_size):
            stop = min(start + block_size, npair)
            block = np.array(j3_pair[:, start:stop], order="C", copy=True)
            out = None if scratch is not None else factors[:, start:stop]
            panel = _whiten_ri_block(operator, block, info["metric_solver"], out=out, workers=workers)
            if scratch is not None:
                _write_ri_panel(scratch, panel, start, npair)
                del panel
        if scratch is not None:
            factors = np.memmap(scratch, mode="r+", dtype=np.float64, shape=shape)
    finally:
        if scratch is not None:
            scratch.close()
    return factors, {**info, "block_size": int(block_size)}


def _builtin_ri_worker_count(mol, nao, naux):
    return _builtin_worker_count(mol, nao)


def _native_ri_cache_enabled(mol):
    return bool(getattr(mol, "builtin_ri_cache", getattr(mol, "native_ri_cache", True)))


def _native_ri_cache_dir(mol):
    cache_dir = getattr(mol, "builtin_ri_cache_dir", getattr(mol, "native_ri_cache_dir", None))
    if cache_dir is None:
        cache_dir = os.environ.get("PYQED_RI_CACHE_DIR")
    if cache_dir is None:
        cache_dir = os.path.join(tempfile.gettempdir(), "pyqed-ri-cache")
    return os.path.abspath(os.path.expanduser(str(cache_dir)))


def _native_ri_cache_key(
    mol,
    signatures,
    aux_signatures,
    auxbasis,
    purpose,
    ri_screen_tol,
    metric_tol,
    metric_solver,
    tensor_backend,
):
    payload = (
        "pyqed-native-ri-v6",
        getattr(pyqed, "__version__", None),
        tuple(getattr(mol, "atom_symbols", lambda: [])()),
        tuple(np.round(np.asarray(getattr(mol, "atom_coords", lambda: np.zeros((0, 3)))()), 12).reshape(-1).tolist()),
        repr(getattr(mol, "basis", None)),
        str(auxbasis),
        str(purpose),
        int(getattr(mol, "charge", 0)),
        int(getattr(mol, "spin", 0)),
        float(ri_screen_tol),
        float(metric_tol),
        str(metric_solver),
        str(tensor_backend),
        str(getattr(mol, "builtin_coord_type", getattr(mol, "native_coord_type", "spherical"))),
        signatures,
        aux_signatures,
    )
    return hashlib.sha1(repr(payload).encode("utf-8")).hexdigest()


def _basis_file_fingerprint(basis_name):
    if hasattr(basis_name, 'items'):
        basis = load_basis_dict(basis_name, tuple(basis_name))
        data = {key: [(int(l), np.asarray(e).tolist(), np.asarray(c).tolist())
                      for l, e, c in shells] for key, shells in basis.items()}
        return ('explicit', hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest())
    path = _basis_path(basis_name)
    stat = os.stat(path)
    return (os.path.basename(path), int(stat.st_size), int(stat.st_mtime_ns))


def _native_ri_fast_cache_key(
    mol,
    signatures,
    auxbasis,
    purpose,
    ri_screen_tol,
    metric_tol,
    metric_solver,
    tensor_backend,
):
    payload = (
        "pyqed-native-ri-fast-v2",
        getattr(pyqed, "__version__", None),
        tuple(getattr(mol, "atom_symbols", lambda: [])()),
        tuple(np.round(np.asarray(getattr(mol, "atom_coords", lambda: np.zeros((0, 3)))()), 12).reshape(-1).tolist()),
        repr(getattr(mol, "basis", None)),
        _basis_file_fingerprint(getattr(mol, "basis", None)),
        str(auxbasis),
        _basis_file_fingerprint(auxbasis),
        str(purpose),
        int(getattr(mol, "charge", 0)),
        int(getattr(mol, "spin", 0)),
        float(ri_screen_tol),
        float(metric_tol),
        str(metric_solver),
        str(tensor_backend),
        str(getattr(mol, "builtin_coord_type", getattr(mol, "native_coord_type", "spherical"))),
        signatures,
    )
    return hashlib.sha1(repr(payload).encode("utf-8")).hexdigest()


def _native_ri_cache_path(mol, cache_key):
    return os.path.join(_native_ri_cache_dir(mol), f"native-ri-{cache_key}.npz")


def _native_ri_cache_array_path(mol, cache_key):
    return os.path.join(_native_ri_cache_dir(mol), f"native-ri-{cache_key}.factors.npy")


def _native_ri_cache_info_path(mol, cache_key):
    return os.path.join(_native_ri_cache_dir(mol), f"native-ri-{cache_key}.json")


def _load_native_ri_factor_cache(mol, cache_key):
    if not _native_ri_cache_enabled(mol):
        return None
    array_path = _native_ri_cache_array_path(mol, cache_key)
    info_path = _native_ri_cache_info_path(mol, cache_key)
    if os.path.exists(array_path) and os.path.exists(info_path):
        try:
            mmap_mode = getattr(mol, "builtin_ri_cache_mmap", getattr(mol, "native_ri_cache_mmap", "r"))
            if mmap_mode is True:
                mmap_mode = "r"
            elif mmap_mode is False:
                mmap_mode = None
            factors_pair = np.load(array_path, mmap_mode=mmap_mode, allow_pickle=False)
            with open(info_path, "r", encoding="utf-8") as handle:
                info = json.load(handle)
        except Exception:
            return None
        info["cache_hit"] = True
        info["cache_file"] = array_path
        info["cache_info_file"] = info_path
        info["cache_format"] = "npy-mmap" if isinstance(factors_pair, np.memmap) else "npy"
        return factors_pair, info

    path = _native_ri_cache_path(mol, cache_key)
    if not os.path.exists(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            factors_pair = np.asarray(data["factors_pair"], dtype=np.float64)
            info_json = str(data["info_json"].item())
        info = json.loads(info_json)
    except Exception:
        return None
    info["cache_hit"] = True
    info["cache_file"] = path
    info["cache_format"] = "npz"
    return factors_pair, info


def _write_native_ri_factor_cache(mol, cache_key, factors_pair, info):
    if not _native_ri_cache_enabled(mol):
        return
    cache_dir = _native_ri_cache_dir(mol)
    try:
        os.makedirs(cache_dir, exist_ok=True)
        array_path = _native_ri_cache_array_path(mol, cache_key)
        info_path = _native_ri_cache_info_path(mol, cache_key)
        tmp_array = f"{array_path}.{os.getpid()}.tmp"
        tmp_info = f"{info_path}.{os.getpid()}.tmp"
        cache_info = dict(info)
        cache_info["cache_hit"] = False
        cache_info["cache_file"] = array_path
        cache_info["cache_info_file"] = info_path
        cache_info["cache_format"] = "npy"
        with open(tmp_array, "wb") as handle:
            np.save(handle, np.asarray(factors_pair, dtype=np.float64), allow_pickle=False)
        with open(tmp_info, "w", encoding="utf-8") as handle:
            json.dump(cache_info, handle, sort_keys=True, default=lambda value: np.asarray(value).tolist())
            handle.write("\n")
        os.replace(tmp_array, array_path)
        os.replace(tmp_info, info_path)
    except Exception:
        return


def _native_one_electron_cache_enabled(mol):
    default = _native_ri_cache_enabled(mol)
    return bool(getattr(mol, "builtin_one_electron_cache", getattr(mol, "native_one_electron_cache", default)))


def _native_one_electron_cache_key(mol, signatures, atcoords, atnums):
    payload = (
        "pyqed-native-one-electron-v1",
        getattr(pyqed, "__version__", None),
        tuple(getattr(mol, "atom_symbols", lambda: [])()),
        tuple(np.round(np.asarray(atcoords, dtype=float), 12).reshape(-1).tolist()),
        tuple(np.asarray(atnums, dtype=float).reshape(-1).tolist()),
        repr(getattr(mol, "basis", None)),
        signatures,
    )
    return hashlib.sha1(repr(payload).encode("utf-8")).hexdigest()


def _native_one_electron_cache_path(mol, cache_key):
    return os.path.join(_native_ri_cache_dir(mol), f"native-onee-{cache_key}.npz")


def _load_native_one_electron_cache(mol, cache_key):
    if not _native_one_electron_cache_enabled(mol):
        return None
    path = _native_one_electron_cache_path(mol, cache_key)
    if not os.path.exists(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            overlap = np.asarray(data["overlap"], dtype=np.float64)
            kinetic = np.asarray(data["kinetic"], dtype=np.float64)
            vnuc = np.asarray(data["vnuc"], dtype=np.float64)
    except Exception:
        return None
    return overlap, kinetic, vnuc, path


def _write_native_one_electron_cache(mol, cache_key, overlap, kinetic, vnuc):
    if not _native_one_electron_cache_enabled(mol):
        return
    cache_dir = _native_ri_cache_dir(mol)
    try:
        os.makedirs(cache_dir, exist_ok=True)
        path = _native_one_electron_cache_path(mol, cache_key)
        tmp = f"{path}.{os.getpid()}.tmp.npz"
        np.savez(
            tmp,
            overlap=np.asarray(overlap, dtype=np.float64),
            kinetic=np.asarray(kinetic, dtype=np.float64),
            vnuc=np.asarray(vnuc, dtype=np.float64),
        )
        os.replace(tmp, path)
    except Exception:
        return


def _resolve_native_ri_storage(mol, purpose):
    storage = str(getattr(mol, "builtin_ri_storage", getattr(mol, "native_ri_storage", "auto"))).lower()
    if storage == "auto":
        purpose_key = str(purpose or "jk").lower().replace("_", "-")
        storage = "full" if purpose_key in {"auto", "j", "jk", "scf", "hf", "rhf"} else "packed"
    if storage not in {"packed", "full"}:
        raise ValueError("builtin_ri_storage/native_ri_storage must be 'auto', 'packed', or 'full'.")
    return storage


def _build_native_ri_factors(mol, atoms, atcoords, basis_cart, *, omega=0.):
    auxbasis = getattr(mol, "builtin_auxbasis", getattr(mol, "native_auxbasis", None))
    purpose = getattr(mol, "builtin_ri_purpose", getattr(mol, "native_ri_purpose", "jk"))
    if auxbasis is None:
        auxbasis = _default_auxbasis_name(mol.basis, purpose=purpose, required_symbols=atoms)

    signatures = tuple(_basis_signature(fn) for fn in basis_cart)
    coord_type = str(
        getattr(mol, "builtin_coord_type", getattr(mol, "native_coord_type", "spherical"))
    ).lower()
    spherical = coord_type in {"p", "spherical"}
    primary_transform = None
    primary_nao = len(signatures)
    if spherical:
        primary_transform, _ = _global_cartesian_to_spherical_transform(signatures)
        primary_nao = primary_transform.shape[1]
    ri_screen_tol = getattr(mol, "builtin_ri_screen_tol", getattr(mol, "native_ri_screen_tol", None))
    if ri_screen_tol is None:
        ri_screen_tol = getattr(mol, "builtin_eri_screen_tol", getattr(mol, "native_eri_screen_tol", 1.0e-12))
    ri_screen_tol = float(ri_screen_tol or 0.0)
    tol = float(getattr(mol, "builtin_ri_metric_tol", getattr(mol, "native_ri_metric_tol", 1e-10)))
    metric_solver = getattr(mol, "builtin_ri_metric_solver", getattr(mol, "native_ri_metric_solver", "auto"))
    tensor_backend = _resolve_ri_tensor_backend(mol)
    requested_tensor_backend = tensor_backend
    effective_tensor_backend = None
    storage = _resolve_native_ri_storage(mol, purpose)
    if omega:
        # The scalar and Cython fallbacks only implement the Coulomb kernel.
        if tensor_backend not in {"auto", "cpp"}:
            raise ValueError("Short-range RI requires ri_tensor_backend='auto' or 'cpp'.")
        tensor_backend, storage = "cpp", "packed"
    cache_key = _native_ri_fast_cache_key(
        mol,
        signatures,
        auxbasis,
        purpose,
        ri_screen_tol,
        tol,
        metric_solver,
        tensor_backend,
    )
    if omega:
        cache_key = hashlib.sha256(f"erfc:{float(omega).hex()}:{cache_key}".encode()).hexdigest()
    ri_timings = {}
    t0 = time.perf_counter()
    cached = _load_native_ri_factor_cache(mol, cache_key)
    ri_timings["cache_lookup"] = time.perf_counter() - t0
    if cached is not None:
        factors_pair, info = cached
        info["storage"] = storage
        info["timings"] = {key: float(value) for key, value in ri_timings.items()}
        factors = PackedRIFactors(factors_pair, primary_nao) if storage == "packed" else _pair_factors_to_full(factors_pair, primary_nao)
        return factors, info

    t0 = time.perf_counter()
    aux_dict = load_basis_dict(auxbasis, atoms)
    try:
        aux_signatures = _make_contraction_signatures(aux_dict, atoms, atcoords, coord_types="c")
    except KeyError as exc:
        raise ValueError(
            f"Auxiliary basis {auxbasis!r} does not define element {exc.args[0]!r} "
            "needed by this molecule."
        ) from exc
    aux_transform = None
    if spherical:
        aux_transform, _ = _global_cartesian_to_spherical_transform(aux_signatures)
    ri_timings["auxbasis_setup"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    workers = _builtin_ri_worker_count(mol, len(basis_cart), len(aux_signatures))
    # The primary Schwarz bounds are independent of the auxiliary interaction.
    full = getattr(mol, '_ri_metric_data', {}).get(False)
    if omega and full and full['primary'] == signatures and full['bounds'] is not None:
        pair_bounds = full['bounds']
    else:
        pair_bounds = (_compute_pair_bounds(signatures, workers=workers) if ri_screen_tol > 0.0
                       else np.zeros((len(signatures), len(signatures))))
    ri_timings["pair_bounds"] = time.perf_counter() - t0

    legacy_cache_key = _native_ri_cache_key(
        mol,
        signatures,
        aux_signatures,
        auxbasis,
        purpose,
        ri_screen_tol,
        tol,
        metric_solver,
        tensor_backend,
    )
    if not omega and legacy_cache_key != cache_key:
        t0 = time.perf_counter()
        cached = _load_native_ri_factor_cache(mol, legacy_cache_key)
        ri_timings["legacy_cache_lookup"] = time.perf_counter() - t0
        if cached is not None:
            factors_pair, info = cached
            info["storage"] = storage
            info["cache_key"] = cache_key
            info["legacy_cache_key"] = legacy_cache_key
            info["timings"] = {**dict(info.get("timings", {}) or {}), **ri_timings}
            _write_native_ri_factor_cache(mol, cache_key, factors_pair, info)
            factors = PackedRIFactors(factors_pair, primary_nao) if storage == "packed" else _pair_factors_to_full(factors_pair, primary_nao)
            return factors, info

    tensors = None
    tensor_builder = None
    spherical_output = False
    build_data = {}
    t0 = time.perf_counter()
    if tensor_backend in {"auto", "cpp"}:
        try:
            tensors = _compute_native_ri_pair_tensors_cpp(
                signatures,
                aux_signatures,
                pair_bounds,
                ri_screen_tol,
                primary_transform if spherical else None,
                aux_transform if spherical else None,
                factor_options={"tol": tol, "solver": metric_solver,
                                "build_data": build_data,
                                "block_size": getattr(mol, "builtin_ri_block_size", None)},
                workers=workers, omega=omega,
            )
        except ValueError as exc:
            # Unsupported projected shells can still use the packed AO kernel.
            if (tensor_backend != "auto" or str(exc) !=
                    "Projected or short-range RI output requires supported complete Cartesian shells."):
                raise
        if tensors is not None:
            tensor_builder = "cpp-kernel-packed"
            spherical_output = spherical
            if spherical_output:
                tensor_builder = "shell-spherical-packed"
            effective_tensor_backend = "cpp"
        elif tensor_backend == "cpp":
            raise RuntimeError("The requested C++ RI tensor kernel is unavailable or failed.")

    if tensors is None and tensor_backend in {"auto", "cython"}:
        if workers > 1:
            tensors = _compute_native_ri_pair_tensors_cython_parallel(
                signatures,
                aux_signatures,
                pair_bounds,
                ri_screen_tol,
                workers,
            )
            if tensors is not None:
                tensor_builder = "cython-kernel-packed-parallel"
        if tensors is None:
            tensors = _compute_native_ri_pair_tensors_cython(signatures, aux_signatures, pair_bounds, ri_screen_tol)
        if tensors is not None:
            if tensor_builder is None:
                tensor_builder = "cython-kernel-packed"
                workers = 1
            effective_tensor_backend = "cython"
        elif tensor_backend == "cython":
            raise RuntimeError("builtin_ri_tensor_backend='cython' was requested, but no compiled RI tensor kernel is available.")

    if tensors is None and tensor_backend == "auto":
        raise _compiled_integral_error("RI tensor")

    if tensors is None:
        metric = _compute_aux_coulomb_metric(aux_signatures)
        j3_pair, ri_computed, ri_skipped = _compute_three_center_pair_tensor_parallel(
            signatures,
            aux_signatures,
            workers,
            pair_bounds=pair_bounds,
            ri_screen_tol=ri_screen_tol,
        )
        tensor_builder = "python-parallel" if workers > 1 else "python"
        effective_tensor_backend = "python"
    else:
        metric, j3_pair, ri_computed, ri_skipped = tensors
        if effective_tensor_backend != "cpp" and tensor_builder != "cython-kernel-packed-parallel":
            workers = 1
    ri_timings["tensor_build"] = time.perf_counter() - t0
    if spherical and not spherical_output:
        t0 = time.perf_counter()
        metric, j3_pair = _transform_ri_tensors_to_spherical(
            metric,
            j3_pair,
            primary_transform,
            aux_transform,
        )
        ri_timings["spherical_transform"] = time.perf_counter() - t0
        tensor_builder = f"{tensor_builder}-spherical-pair-blocked"
    # Never infer whether this fit was whitened from a previous kernel call.
    kernel_info = build_data.pop("kernel_info", {})
    if effective_tensor_backend == "cython":
        kernel_info = dict(_NATIVE_RI_LAST_KERNEL_INFO or {})
    t0 = time.perf_counter()
    if effective_tensor_backend == "cpp" and kernel_info.get("streamed"):
        factors_pair, factor_info = j3_pair, kernel_info["factor_info"]
        ri_timings["metric_factorize"] = kernel_info["whitening_seconds"]
        ri_timings["tensor_build"] -= ri_timings["metric_factorize"]
    else:
        factors_pair, factor_info = _metric_factorize_ri(
            metric, j3_pair, tol=tol, solver=metric_solver,
            block_size=getattr(mol, "builtin_ri_block_size", getattr(mol, "native_ri_block_size", None)),
            disk_backed=True, workers=workers,
        )
        ri_timings["metric_factorize"] = time.perf_counter() - t0
    del j3_pair
    # A diagonal element is a Rayleigh quotient. Only the ambiguous case
    # needs an eigensolve to check the threshold after a successful Cholesky.
    if factor_info["metric_solver"] == "cholesky" and not np.max(metric.diagonal()) > tol:
        start = time.perf_counter()
        evals = np.linalg.eigvalsh(metric)
        ri_timings["metric_factorize"] += time.perf_counter() - start
        if not evals[-1] > tol:
            raise ValueError(
                f"Auxiliary Coulomb metric for {auxbasis!r} has no eigenvalues above ri_metric_tol={tol:g}."
            )
        factor_info.update(metric_min_eig=float(evals[0]), metric_max_eig=float(evals[-1]))
    factors = PackedRIFactors(factors_pair, primary_nao) if storage == "packed" else _pair_factors_to_full(factors_pair, primary_nao)
    info = {
        "auxbasis": auxbasis,
        "omega": float(omega),
        "purpose": purpose,
        "naux": len(aux_signatures),
        "metric_rank": int(factor_info["metric_rank"]),
        "metric_min_eig": factor_info.get("metric_min_eig"),
        "metric_max_eig": factor_info.get("metric_max_eig"),
        "metric_solver": factor_info["metric_solver"],
        "block_size": factor_info["block_size"],
        "workers": int(workers),
        "tensor_builder": tensor_builder,
        "tensor_kernel": kernel_info.get("tensor_kernel"),
        "parallel_mode": kernel_info.get("parallel_mode"),
        "kernel_info": kernel_info,
        "tensor_backend": requested_tensor_backend,
        "effective_tensor_backend": effective_tensor_backend,
        "storage": storage,
        "pair_shape": tuple(int(x) for x in factors_pair.shape),
        "working_basis": "spherical" if spherical else "cartesian",
        "primary_nao": int(primary_nao),
        "auxiliary_nao": int(metric.shape[0]),
        "primary_nao_cartesian": int(len(signatures)),
        "auxiliary_nao_cartesian": int(len(aux_signatures)),
        "screen_tol": float(ri_screen_tol),
        "three_center_computed": int(ri_computed),
        "three_center_screened": int(ri_skipped),
        "cache_hit": False,
        "cache_key": cache_key,
        "timings": {key: float(value) for key, value in ri_timings.items()},
    }
    t0 = time.perf_counter()
    _write_native_ri_factor_cache(mol, cache_key, factors_pair, info)
    info["timings"]["cache_write"] = float(time.perf_counter() - t0)
    if "root" in build_data and effective_tensor_backend == "cpp":
        # Keep at most one small Cholesky root per range on this molecule.
        # Exclude numerical arrays from build metadata and the on-disk cache.
        build_data.update(key=cache_key, primary=signatures, auxiliary=tuple(aux_signatures),
                          bounds=pair_bounds if ri_screen_tol > 0. else None)
        mol._ri_metric_data = {**getattr(mol, '_ri_metric_data', {}), bool(omega): build_data}
    return factors, info


def _reset_builtin_integral_caches():
    """
    Clear recurrence caches before building a fresh builtin AO integral set.

    The memoized Hermite/Boys helpers remove a lot of duplicated scalar work
    inside a single build. Clearing them between builds keeps memory bounded.
    """
    E.cache_clear()
    boys.cache_clear()
    R.cache_clear()
    _nuclear_attraction_cached.cache_clear()
    _electron_repulsion_cached.cache_clear()
    _single_gaussian_coulomb_cached.cache_clear()
    _three_center_coulomb_cached.cache_clear()
    _contracted_eri_from_signatures_cached.cache_clear()
    _contracted_two_center_coulomb_from_signatures_cached.cache_clear()
    _contracted_three_center_from_signatures_cached.cache_clear()
    try:
        from . import rys as _rys_mod
    except Exception:
        _rys_mod = None
    if _rys_mod is not None:
        for name in (
            "_primitive_eri_ssss_rys_cached",
            "_primitive_psss_block_rys_cached",
            "_primitive_ppss_block_rys_cached",
            "_primitive_psps_block_rys_cached",
            "_primitive_ppps_block_rys_cached",
            "_primitive_pppp_block_rys_cached",
            "_contracted_eri_ssss_rys_cached",
            "_contracted_eri_psss_rys_cached",
            "_contracted_eri_ppss_rys_cached",
            "_contracted_eri_psps_rys_cached",
            "_contracted_eri_ppps_rys_cached",
            "_contracted_eri_pppp_rys_cached",
        ):
            fn = getattr(_rys_mod, name, None)
            if fn is not None and hasattr(fn, "cache_clear"):
                fn.cache_clear()


def _builtin_worker_count(mol, nao):
    return int(mol.workers)


def _select_builtin_auto_eri_representation(mol, nao_cart):
    """
    Pick a native ERI representation that avoids dense tensors for larger AO
    spaces while preserving dense defaults for small/debug calculations.
    """
    threshold = int(getattr(mol, "builtin_auto_ri_min_nao", getattr(mol, "native_auto_ri_min_nao", 24)))
    if int(nao_cart) < threshold:
        return "dense"
    try:
        purpose = getattr(mol, "builtin_ri_purpose", getattr(mol, "native_ri_purpose", "jk"))
        _basis_path(_default_auxbasis_name(mol.basis, purpose=purpose))
    except Exception:
        return "factors"
    return "ri"


def _ao_unique_pairs(nao):
    return [(i, j) for i in range(nao) for j in range(i + 1)]


def _ao_pair_indices(nao):
    return np.tril_indices(int(nao))


def _ao_pair_index_matrix(nao):
    idx = np.arange(int(nao), dtype=np.int64)
    i = idx[:, None]
    j = idx[None, :]
    hi = np.maximum(i, j)
    lo = np.minimum(i, j)
    return hi * (hi + 1) // 2 + lo


def _packed_pair_pair_indices(ij, kl):
    ij = np.asarray(ij, dtype=np.int64)
    kl = np.asarray(kl, dtype=np.int64)
    hi = np.maximum(ij, kl)
    lo = np.minimum(ij, kl)
    return hi * (hi + 1) // 2 + lo


def _density_to_pair_vector(dm, nao):
    rows, cols = _ao_pair_indices(nao)
    pair_dm = np.asarray(dm)[cols, rows].astype(np.result_type(dm), copy=True)
    offdiag = rows != cols
    pair_dm[offdiag] += np.asarray(dm)[rows[offdiag], cols[offdiag]]
    return pair_dm


def _symmetric_matrix_to_pair_vector(mat, nao):
    rows, cols = _ao_pair_indices(nao)
    return np.asarray(mat)[rows, cols]


def _pair_vector_to_symmetric_matrix(values, nao):
    rows, cols = _ao_pair_indices(nao)
    mat = np.empty((nao, nao), dtype=np.asarray(values).dtype)
    mat[rows, cols] = values
    mat[cols, rows] = values
    return mat


def _pair_factors_to_full(pair_factors, nao):
    pair_factors = np.asarray(pair_factors)
    if (pair_factors.dtype == np.float64 and _basis_cy is not None
            and hasattr(_basis_cy, "unpack_pair_factors")):
        return _basis_cy.unpack_pair_factors(np.ascontiguousarray(pair_factors), int(nao))
    rows, cols = _ao_pair_indices(nao)
    full = np.zeros((pair_factors.shape[0], nao, nao), dtype=pair_factors.dtype)
    full[:, rows, cols] = pair_factors
    full[:, cols, rows] = pair_factors
    return full


def _factor_exchange(factors, dm, block_size=None, *, right_factors=None):
    """Contract symmetric real AO factors on either side of a general density."""
    if right_factors is None:
        right_factors = factors
    nao = dm.shape[0]
    if block_size is None:
        block_size = max(1, (16 * 1024 * 1024) // max(1, nao * nao * factors.dtype.itemsize))
    else:
        block_size = max(1, int(block_size))
    result = np.zeros((nao, nao), dtype=np.result_type(factors, right_factors, dm))
    components = [(np.ascontiguousarray(dm.real), 1)]
    if np.iscomplexobj(dm):
        components.append((np.ascontiguousarray(dm.imag), 1j))
    capacity = min(block_size, len(factors))
    work = np.empty((nao * capacity, nao), dtype=np.result_type(factors, right_factors, dm.real))
    product = np.empty((nao, nao), dtype=work.dtype)
    for start in range(0, len(factors), block_size):
        block = factors[start:start + block_size]
        naux = len(block)
        # Symmetry of each left AO pair lets us sum over (P,j) with a
        # transpose view, without rearranging a whole panel to (i,P,j).
        left = block.reshape(nao * naux, nao).T
        right = right_factors[start:start + naux]
        intermediate = work[:nao * naux]
        for density, weight in components:
            np.matmul(density, right, out=intermediate.reshape(naux, nao, nao))
            np.matmul(left, intermediate, out=product)
            result += weight * product
    return result


def _pair_factor_blocks_to_vk(pair_factors, dm, nao, block_size=None):
    pair_factors = np.asarray(pair_factors)
    if block_size is None:
        target_bytes = 16 * 1024 * 1024
        bytes_per_factor = max(1, int(nao) * int(nao) * pair_factors.dtype.itemsize)
        block_size = max(1, min(pair_factors.shape[0], target_bytes // bytes_per_factor))
    else:
        block_size = max(1, int(block_size))

    vk = np.zeros((nao, nao), dtype=np.result_type(pair_factors, dm))
    for start in range(0, pair_factors.shape[0], block_size):
        stop = min(start + block_size, pair_factors.shape[0])
        factors = _pair_factors_to_full(pair_factors[start:stop], nao)
        vk += _factor_exchange(factors, dm)
    return vk


def _ri_occ_block_size(nao, nocc, naux=None, target_bytes=4 * 1024 * 1024):
    bytes_per_factor = max(1, int(nao) * int(nao) * 8)
    bytes_per_bc = max(1, int(nao) * int(nocc) * 8)
    bytes_per_aux = bytes_per_factor + bytes_per_bc
    block_size = max(1, int(target_bytes) // bytes_per_aux)
    if naux is not None:
        block_size = min(block_size, max(1, int(naux)))
    return block_size


def _ri_auxiliary_count(pairs, nao, workers):
    # Amortize launching a task over at least 2 MiB of packed input. Bound
    # private J, K, packed J and the compiled 2 MiB transform per worker.
    private = (2 << 20) + 8 * (2*nao*nao + pairs.shape[1])
    return max(1, min(workers, pairs.nbytes // (2 << 20), (96 << 20) // private))


def _occupied_auxiliary_jk(pairs, weighted, count):
    """Reduce independent GIL-free BLAS panels in auxiliary order."""
    blas = _ri_blas.__pyx_capi__
    kernel = _integrals_cpp.contract_jk_ri_occupied

    def contract(block):
        return kernel(block, weighted, 1, blas['dgemm'], blas['dsyrk'])

    if count == 1:
        return contract(pairs)
    with ThreadPoolExecutor(max_workers=count) as pool:
        parts = pool.map(contract, np.array_split(pairs, count))
        j, k = next(parts)
        for dj, dk in parts:
            j += dj
            k += dk
    return j, k


def _contract_jk_ri_occ_packed(pair_factors, mo_coeff, mo_occ, nao, block_size=None, workers=None):
    workers = resolve_workers(workers)
    pair_factors = np.asarray(pair_factors, dtype=np.float64)
    mo_coeff = np.ascontiguousarray(mo_coeff, dtype=np.float64)
    mo_occ = np.asarray(mo_occ, dtype=np.float64)
    if (
        _env_flag("PYQED_QCHEM_CPP_RI_JK", default=False)
        and _integrals_cpp is not None
        and hasattr(_integrals_cpp, "contract_jk_ri_occ_packed")
    ):
        try:
            vj, vk = _integrals_cpp.contract_jk_ri_occ_packed(
                np.ascontiguousarray(pair_factors, dtype=np.float64),
                mo_coeff,
                np.ascontiguousarray(mo_occ, dtype=np.float64),
                int(nao),
                int(max(1, workers)),
            )
            return np.asarray(vj, dtype=np.float64), np.asarray(vk, dtype=np.float64)
        except Exception:
            pass
    occ_idx = np.abs(mo_occ) > 1e-14
    if not np.any(occ_idx):
        return np.zeros((nao, nao), dtype=np.float64), np.zeros((nao, nao), dtype=np.float64)

    c_occ = np.ascontiguousarray(mo_coeff[:, occ_idx], dtype=np.float64)
    occ = mo_occ[occ_idx]
    # On small macOS systems a single Accelerate panel avoids both the
    # expanded NumPy blocks and thread-team setup on each SCF iteration.
    small_panel = sys.platform == "darwin" and 32 <= nao < 128 and len(pair_factors) >= nao
    # The shared AO-row kernel has at most ceil(nao/128) tasks. Partition
    # over auxiliaries when several complete transforms fit in one panel.
    auxiliary = (sys.platform == "linux" and workers > 1 and nao >= 64 and len(pair_factors) >= nao
                 and 2*nao*(nao + len(occ))*8 <= (2 << 20) and pair_factors.flags.c_contiguous)
    use_shared_panels = small_panel or auxiliary or nao >= 256 or (
        sys.platform == "darwin" and workers == 1 and nao >= 128
        and len(pair_factors) >= nao
    )
    if (block_size is None and use_shared_panels and np.all(occ >= 0)
            and _integrals_cpp is not None
            and hasattr(_integrals_cpp, 'contract_jk_ri_occupied')):
        weighted = np.ascontiguousarray(c_occ*np.sqrt(occ)[None, :])
        if sys.platform == "darwin":
            return _integrals_cpp.contract_jk_ri_occupied(pair_factors, weighted, 1 if small_panel else workers)
        if auxiliary:
            return _occupied_auxiliary_jk(pair_factors, weighted,
                                          _ri_auxiliary_count(pair_factors, nao, workers))
        return _integrals_cpp.contract_jk_ri_occupied(
            pair_factors, weighted, workers, _ri_blas.__pyx_capi__['dgemm'],
            _ri_blas.__pyx_capi__['dsyrk'])
    return _contract_jk_ri_occ_blocks(pair_factors, c_occ, occ, block_size)


def _contract_jk_ri_occ_blocks(source, c_occ, occ, block_size):
    """Accumulate J in the input layout and K from one occupied panel at a time."""
    nao, nocc = c_occ.shape
    packed = source.ndim == 2
    if block_size is None:
        block_size = _ri_occ_block_size(nao, nocc, len(source))
    else:
        block_size = max(1, int(block_size))
    c_weighted = (c_occ * occ).ravel()
    sqrt_occ = np.sqrt(np.abs(occ))
    negative = occ < 0
    groups = ((1., ~negative), (-1., negative)) if negative.any() else ((1., slice(None)),)
    vj = np.zeros(source.shape[1:], dtype=np.float64)
    vk = np.zeros((nao, nao), dtype=np.float64, order='F')
    for start in range(0, len(source), block_size):
        block = np.ascontiguousarray(source[start:start+block_size])
        factors = _pair_factors_to_full(block, nao) if packed else block
        bc = factors.reshape(-1, nao) @ c_occ
        coeff = bc.reshape(len(block), -1) @ c_weighted
        vj += (coeff @ block.reshape(len(block), -1)).reshape(vj.shape)
        del factors, block
        bc *= sqrt_occ
        columns = bc.reshape(-1, nao, nocc).transpose(1, 0, 2)
        for sign, group in groups:
            matrix = np.ascontiguousarray(columns[:, :, group])
            if matrix.size:
                vk = dsyrk(sign, matrix.reshape(nao, -1).T, trans=1, beta=1.,
                           c=vk, lower=1, overwrite_c=1)
            del matrix
        del columns, bc
    for row in range(nao):
        vk[row, row+1:] = vk[row+1:, row]
    return (_pair_vector_to_symmetric_matrix(vj, nao) if packed else vj), vk


def _contract_jk_ri_occ_full(eri_factors, mo_coeff, mo_occ, nao, block_size=None):
    eri_factors = np.asarray(eri_factors, dtype=np.float64)
    mo_coeff = np.ascontiguousarray(mo_coeff, dtype=np.float64)
    mo_occ = np.asarray(mo_occ, dtype=np.float64)
    occ_idx = np.abs(mo_occ) > 1e-14
    if not np.any(occ_idx):
        return np.zeros((nao, nao), dtype=np.float64), np.zeros((nao, nao), dtype=np.float64)

    c_occ = np.ascontiguousarray(mo_coeff[:, occ_idx], dtype=np.float64)
    return _contract_jk_ri_occ_blocks(eri_factors, c_occ, mo_occ[occ_idx], block_size)


class PackedRIFactors:
    """
    Real symmetric RI/DF factors stored over unique AO or MO pairs.

    NumPy sees this as the traditional ``(naux, nao, nao)`` tensor when an
    array is requested, while pair-aware code can consume ``pair_factors``
    directly and avoid materializing the full symmetric matrices.
    """

    __array_priority__ = 1000

    def __init__(self, pair_factors, nao, copy=False):
        pair_factors = np.asarray(pair_factors, dtype=np.float64)
        if copy:
            pair_factors = np.ascontiguousarray(pair_factors, dtype=np.float64).copy()
        elif not pair_factors.flags.c_contiguous:
            pair_factors = np.ascontiguousarray(pair_factors, dtype=np.float64)
        nao = int(nao)
        npair = nao * (nao + 1) // 2
        if pair_factors.ndim != 2 or pair_factors.shape[1] != npair:
            raise ValueError("pair_factors shape is inconsistent with nao.")
        self.pair_factors = pair_factors
        self.nao = nao
        self.shape = (pair_factors.shape[0], nao, nao)
        self.pair_shape = pair_factors.shape
        self.dtype = pair_factors.dtype
        self.ndim = 3

    def __array__(self, dtype=None):
        full = _pair_factors_to_full(self.pair_factors, self.nao)
        if dtype is not None:
            full = full.astype(dtype, copy=False)
        return full

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        return np.asarray(self)[key]

    def copy(self):
        return PackedRIFactors(self.pair_factors.copy(), self.nao)

    def block(self, start, stop):
        """Expand only an auxiliary block, in the current AO or MO frame."""
        return _pair_factors_to_full(self.pair_factors[start:stop], self.nao)

    def project_rows(self, rows, columns):
        """Multiply symmetric factors by trial columns in bounded AO blocks."""
        data = self.pair_factors[rows]
        n, k = columns.shape
        if n != self.nao:
            raise ValueError("Orbital rows must match the packed factor dimension.")
        result = np.empty((len(data), n, k), dtype=np.result_type(data, columns))
        size = _ri_occ_block_size(n, k, len(data))
        for start in range(0, len(data), size):
            panel = slice(start, start + size)
            block = _pair_factors_to_full(data[panel], n)
            np.matmul(block, columns, out=result[panel])
        return result

    def select(self, left, right, auxiliary=slice(None)):
        """Read an orbital-pair subblock without expanding spectator orbitals."""
        rows, cols = np.atleast_1d(np.arange(self.nao)[left]), np.atleast_1d(np.arange(self.nao)[right])
        hi, lo = np.maximum(rows[:, None], cols), np.minimum(rows[:, None], cols)
        return self.pair_factors[auxiliary, hi*(hi+1)//2+lo]


def _as_ri_pair_factors(eri_factors, nao):
    if isinstance(eri_factors, PackedRIFactors):
        return eri_factors.pair_factors
    arr = np.asarray(eri_factors)
    if arr.ndim == 2:
        npair = int(nao) * (int(nao) + 1) // 2
        if arr.shape[1] != npair:
            raise ValueError("RI pair-factor shape is inconsistent with nao.")
        return arr
    if arr.ndim == 3:
        if arr.shape[1:] != (nao, nao):
            raise ValueError("RI factor shape is inconsistent with nao.")
        # Copy each contiguous lower row across the auxiliary index. This
        # avoids regenerating pair indices and temporary vectors per factor.
        out = np.empty((len(arr), nao*(nao+1)//2), dtype=arr.dtype)
        for i in range(nao):
            offset = i*(i+1)//2
            out[:, offset:offset+i+1] = arr[:, i, :i+1]
        return out
    raise ValueError("RI factors must have shape (naux, nao, nao) or (naux, npair).")


def pack_eri_s4(eri):
    """
    Pack a four-index AO ERI tensor into unique AO-pair storage.

    The returned matrix is indexed by unordered AO pairs ``(i >= j)`` and
    stores ``(ij|kl)`` without metric scaling. It is intended for symmetric AO
    density contractions and compact archival of dense builtin builds.
    """
    eri = np.asarray(eri)
    if eri.ndim != 4 or len(set(eri.shape)) != 1:
        raise ValueError("pack_eri_s4 expects a square rank-4 ERI tensor.")
    nao = eri.shape[0]
    i, j = _ao_pair_indices(nao)
    return eri[i[:,None],j[:,None],i[None,:],j[None,:]]


def _packed_pair_index(i, j):
    if i < j:
        i, j = j, i
    return i * (i + 1) // 2 + j


def _packed_pair_pair_index(ij, kl):
    if ij < kl:
        ij, kl = kl, ij
    return ij * (ij + 1) // 2 + kl


def pack_eri_s8(eri):
    """
    Pack ERIs into eight-fold unique AO-pair-pair storage.

    The vector stores only ``ij >= kl`` over unordered AO pairs. This is the
    compact memory counterpart of the eight permutation assignments used by
    the dense shell builders.
    """
    eri = np.asarray(eri)
    if eri.ndim != 4 or len(set(eri.shape)) != 1:
        raise ValueError("pack_eri_s8 expects a square rank-4 ERI tensor.")
    nao = eri.shape[0]
    pairs = _ao_unique_pairs(nao)
    npair = len(pairs)
    packed = np.empty((npair * (npair + 1)) // 2, dtype=eri.dtype)
    for ij, (i, j) in enumerate(pairs):
        for kl in range(ij + 1):
            k, l = pairs[kl]
            packed[_packed_pair_pair_index(ij, kl)] = eri[i, j, k, l]
    return packed


def unpack_eri_s4(eri_s4, nao):
    """
    Expand unique AO-pair ERI storage back to a full four-index tensor.
    """
    eri_s4 = np.asarray(eri_s4)
    pairs = _ao_unique_pairs(int(nao))
    npair = len(pairs)
    if eri_s4.shape != (npair, npair):
        raise ValueError("eri_s4 shape is inconsistent with nao.")
    pair_index=np.empty((nao,nao),dtype=int)
    i,j=np.asarray(pairs,dtype=int).reshape(-1,2).T
    pair_index[i,j]=pair_index[j,i]=np.arange(npair)
    return eri_s4[pair_index[:,:,None,None],pair_index[None,None,:,:]]


def unpack_eri_s8(eri_s8, nao):
    """
    Expand eight-fold AO-pair-pair ERI storage back to a full tensor.
    """
    eri_s8 = np.asarray(eri_s8)
    pairs = _ao_unique_pairs(int(nao))
    npair = len(pairs)
    if eri_s8.shape != ((npair * (npair + 1)) // 2,):
        raise ValueError("eri_s8 shape is inconsistent with nao.")
    eri = np.empty((nao, nao, nao, nao), dtype=eri_s8.dtype)
    for ij, (i, j) in enumerate(pairs):
        for kl, (k, l) in enumerate(pairs):
            value = eri_s8[_packed_pair_pair_index(ij, kl)]
            eri[i, j, k, l] = value
            eri[j, i, k, l] = value
            eri[i, j, l, k] = value
            eri[j, i, l, k] = value
            eri[k, l, i, j] = value
            eri[l, k, i, j] = value
            eri[k, l, j, i] = value
            eri[l, k, j, i] = value
    return eri


def _eri_s8_to_pair_matrix(eri_s8, nao):
    eri_s8 = np.asarray(eri_s8)
    nao = int(nao)
    npair = nao * (nao + 1) // 2
    if eri_s8.shape != ((npair * (npair + 1)) // 2,):
        raise ValueError("eri_s8 shape is inconsistent with nao.")
    pair_ids = np.arange(npair, dtype=np.int64)
    return np.ascontiguousarray(
        eri_s8[_packed_pair_pair_indices(pair_ids[:, None], pair_ids[None, :])]
    )


def pivoted_cholesky_eri_s8(eri_s8, nao, tol=1e-8, max_rank=None, return_pivots=False):
    """
    Pivoted-Cholesky factorization of packed eight-fold AO ERIs.

    The returned factors live directly in the unique AO-pair space with shape
    ``(rank, nao * (nao + 1) // 2)``.
    """
    pair_mat = _eri_s8_to_pair_matrix(eri_s8, nao)
    npair = pair_mat.shape[0]
    if max_rank is None:
        max_rank = npair
    max_rank = min(int(max_rank), npair)

    diag = np.real(np.diag(pair_mat)).copy()
    chol = np.zeros((npair, max_rank), dtype=pair_mat.dtype)
    rank = 0
    pivots = []

    for _ in range(max_rank):
        pivot = int(np.argmax(diag))
        delta = float(diag[pivot])
        if delta <= tol:
            break

        col = np.array(pair_mat[:, pivot], copy=True)
        if rank > 0:
            col -= chol[:, :rank] @ chol[pivot, :rank].conj()

        delta = float(np.real(col[pivot]))
        if delta <= tol:
            diag[pivot] = 0.0
            continue

        chol[:, rank] = col / math.sqrt(delta)
        diag -= np.real(chol[:, rank] * chol[:, rank].conj())
        diag = np.maximum(diag, 0.0)
        pivots.append(pivot)
        rank += 1

    factors = np.ascontiguousarray(chol[:, :rank].T)
    if return_pivots:
        return factors, tuple(pivots)
    return factors


def _eri_pair_slabs(source, nao, target_bytes=16 << 20):
    """Yield bounded contiguous runs of (i,j) rows, retaining packed columns."""
    pairs = np.arange(nao*(nao+1)//2, dtype=np.int64)
    # Allow for index arithmetic, packed rows and expanded exchange blocks.
    row_bytes = 4*pairs.nbytes + 2*nao**2*source.itemsize
    width = max(1, target_bytes // max(1, row_bytes))
    for i in range(nao):
        first = i*(i+1)//2
        for j in range(0, i+1, width):
            start, stop = first+j, first+min(i+1, j+width)
            if source.ndim == 1:
                yield i, j, source[_packed_pair_pair_indices(pairs[start:stop, None], pairs)]
            else:
                yield i, j, source[start:stop]


def _contract_packed_jk(source, density, nao, *, exchange=True):
    """Apply s4 or s8 ERIs to one density or a batch on the final axis."""
    if density.ndim not in (2, 3) or density.shape[:2] != (nao, nao):
        raise ValueError("dm shape is inconsistent with nao.")
    single = density.ndim == 2
    if single:
        density = density[..., None]
    packed = _density_to_pair_vector(density, nao)
    j = np.empty(density.shape, dtype=np.result_type(source, density))
    k = np.zeros_like(j)
    for i, start, rows in _eri_pair_slabs(source, nao):
        stop = start + len(rows)
        off = min(i, stop)
        j[i, start:stop] = rows @ packed
        j[start:off, i] = j[i, start:off]
        if exchange:
            # Each off-diagonal pair contributes to both exchange rows.
            block = _pair_factors_to_full(rows, nao)
            k[i] += (block @ density[start:stop]).sum(axis=0)
            k[start:off] += block[:off-start] @ density[i]
            del block
    return (j[..., 0], k[..., 0]) if single else (j, k)


def contract_jk_s4(eri_s4, dm, nao):
    """
    Contract packed AO-pair ERIs with a symmetric density matrix.
    """
    eri_s4 = np.asarray(eri_s4)
    dm = np.asarray(dm)
    nao = int(nao)
    if (
        _basis_cy is not None
        and hasattr(_basis_cy, "contract_jk_s4")
        and not np.iscomplexobj(eri_s4)
        and not np.iscomplexobj(dm)
    ):
        return _basis_cy.contract_jk_s4(
            np.ascontiguousarray(eri_s4, dtype=np.float64),
            np.ascontiguousarray(dm, dtype=np.float64),
            nao,
        )
    npair = nao*(nao+1)//2
    if eri_s4.shape != (npair, npair):
        raise ValueError("eri_s4 shape is inconsistent with nao.")
    return _contract_packed_jk(eri_s4, dm, nao)


def _hermitian_to_roundoff(dm, nao):
    if nao <= 0 or dm.shape != (nao, nao):
        return False
    scale = np.max(np.abs(dm))
    return np.max(np.abs(dm - dm.conj().T)) <= 64*np.finfo(float).eps*scale


def contract_jk_s8(eri_s8, dm, nao, workers=None):
    """
    Contract real eight-fold packed AO ERIs with a real or complex density.
    """
    workers = resolve_workers(workers)
    eri_s8 = np.asarray(eri_s8)
    dm = np.asarray(dm)
    nao = int(nao)
    prefer_cpp = _env_flag("PYQED_QCHEM_CPP_JK", default=True)
    if (
        prefer_cpp
        and _integrals_cpp is not None
        and hasattr(_integrals_cpp, "contract_jk_s8")
        and not np.iscomplexobj(eri_s8)
        and not np.iscomplexobj(dm)
    ):
        try:
            vj, vk = _integrals_cpp.contract_jk_s8(
                np.ascontiguousarray(eri_s8, dtype=np.float64),
                np.ascontiguousarray(dm, dtype=np.float64),
                nao,
                int(max(1, workers)),
            )
            return np.asarray(vj, dtype=np.float64), np.asarray(vk, dtype=np.float64)
        except Exception:
            pass
    if (
        _basis_cy is not None
        and hasattr(_basis_cy, "contract_jk_s8")
        and not np.iscomplexobj(eri_s8)
        and not np.iscomplexobj(dm)
    ):
        return _basis_cy.contract_jk_s8(
            np.ascontiguousarray(eri_s8, dtype=np.float64),
            np.ascontiguousarray(dm, dtype=np.float64),
            nao,
        )
    if (
        _integrals_cpp is not None
        and hasattr(_integrals_cpp, "contract_jk_s8")
        and not np.iscomplexobj(eri_s8)
        and not np.iscomplexobj(dm)
    ):
        try:
            vj, vk = _integrals_cpp.contract_jk_s8(
                np.ascontiguousarray(eri_s8, dtype=np.float64),
                np.ascontiguousarray(dm, dtype=np.float64),
                nao,
                int(max(1, workers)),
            )
            return np.asarray(vj, dtype=np.float64), np.asarray(vk, dtype=np.float64)
        except Exception:
            pass
    if (
        prefer_cpp
        and _integrals_cpp is not None
        and hasattr(_integrals_cpp, "contract_jk_s8")
        and not np.iscomplexobj(eri_s8)
        and np.iscomplexobj(dm)
    ):
        if hasattr(_integrals_cpp, "contract_hermitian_s8") and _hermitian_to_roundoff(dm, nao):
            return _integrals_cpp.contract_hermitian_s8(eri_s8, dm, nao, workers, True)
        # Linearity preserves imaginary antisymmetric coherences. The existing
        # full-density compiled exchange kernel also handles nonsymmetric D.
        eri = np.ascontiguousarray(eri_s8, dtype=np.float64)
        jr, kr = _integrals_cpp.contract_jk_s8(
            eri, np.ascontiguousarray(dm.real), nao, int(max(1, workers)))
        ji, ki = _integrals_cpp.contract_jk_s8(
            eri, np.ascontiguousarray(dm.imag), nao, int(max(1, workers)))
        return jr + 1j * ji, kr + 1j * ki
    npair = nao * (nao + 1) // 2
    if eri_s8.shape != ((npair * (npair + 1)) // 2,):
        raise ValueError("eri_s8 shape is inconsistent with nao.")
    return _contract_packed_jk(eri_s8, dm, nao)


def contract_k_s8(eri_s8, dm, nao, workers=None):
    """Exchange only, K[i,k] = sum(j,l) (ij|kl) D[j,l].

    For real s8 integrals and a Hermitian density to roundoff, stream each
    unique quartet once and recover the pair-reversed term by adjunction.
    General transition densities use the full nonsymmetric contraction.
    """
    dm = np.asarray(dm)
    eri_s8 = np.asarray(eri_s8)
    nao = int(nao)
    if (np.isrealobj(eri_s8) and hasattr(_integrals_cpp, "contract_hermitian_s8")
            and _env_flag("PYQED_QCHEM_CPP_JK", default=True)
            and _hermitian_to_roundoff(dm, nao)):
        return _integrals_cpp.contract_hermitian_s8(eri_s8, dm, nao, resolve_workers(workers))
    return contract_jk_s8(eri_s8, dm, nao, workers=workers)[1]


def contract_veff_s8_mo(eri_s8, mo_coeff, mo_occ, nao, workers=None):
    """
    Contract eight-fold packed AO ERIs for an RHF MO density and return
    ``J - 0.5 K`` directly.
    """
    workers = resolve_workers(workers)
    if (
        _env_flag("PYQED_QCHEM_CPP_JK", default=True)
        and _integrals_cpp is not None
        and hasattr(_integrals_cpp, "contract_veff_s8_occ")
        and not np.iscomplexobj(eri_s8)
        and not np.iscomplexobj(mo_coeff)
        and not np.iscomplexobj(mo_occ)
    ):
        try:
            veff = _integrals_cpp.contract_veff_s8_occ(
                np.ascontiguousarray(eri_s8, dtype=np.float64),
                np.ascontiguousarray(mo_coeff, dtype=np.float64),
                np.ascontiguousarray(mo_occ, dtype=np.float64),
                int(max(1, workers)),
            )
            return np.asarray(veff, dtype=np.float64)
        except Exception:
            pass
    return None


def contract_veff_s8(eri_s8, dm, nao, workers=None):
    """
    Contract eight-fold packed AO ERIs with an AO density and return
    ``J - 0.5 K`` directly.
    """
    workers = resolve_workers(workers)
    if (
        _env_flag("PYQED_QCHEM_CPP_JK", default=True)
        and _integrals_cpp is not None
        and hasattr(_integrals_cpp, "contract_veff_s8")
        and not np.iscomplexobj(eri_s8)
        and not np.iscomplexobj(dm)
    ):
        try:
            veff = _integrals_cpp.contract_veff_s8(
                np.ascontiguousarray(eri_s8, dtype=np.float64),
                np.ascontiguousarray(dm, dtype=np.float64),
                int(nao),
                int(max(1, workers)),
            )
            return np.asarray(veff, dtype=np.float64)
        except Exception:
            pass
    return None


def ao2mo_s8(eri_s8, mo_left, mo_right=None, mo_left_2=None, mo_right_2=None, *, workers=None):
    """
    Transform eight-fold packed AO ERIs to a dense chemist-notation MO tensor.

    Equal real coefficient matrices use two packed half transformations,
    with independent rows partitioned across ``workers``. Other broad target
    spaces use four successive one-index contractions when the
    dense AO tensor occupies at most 256 MiB (temporary arrays add overhead).
    Otherwise transform the AO-pair matrix as ``P_left.T @ G @ P_right``
    without expanding an ``nao**4`` tensor. All routes are exact.
    """
    workers = resolve_workers(workers)
    eri_s8 = np.asarray(eri_s8)
    mo_left = np.asarray(mo_left)
    if mo_right is None:
        mo_right = mo_left
    if mo_left_2 is None:
        mo_left_2 = mo_left
    if mo_right_2 is None:
        mo_right_2 = mo_right
    mo_right = np.asarray(mo_right)
    mo_left_2 = np.asarray(mo_left_2)
    mo_right_2 = np.asarray(mo_right_2)
    coefficients = (mo_left, mo_right, mo_left_2, mo_right_2)
    if any(coeff.ndim != 2 for coeff in coefficients):
        raise ValueError("MO coefficients must be 2D arrays.")
    nao = mo_left.shape[0]
    if any(coeff.shape[0] != nao for coeff in coefficients):
        raise ValueError("MO coefficients must share the same AO dimension.")
    npair = int(nao) * (int(nao) + 1) // 2
    if eri_s8.shape != ((npair * (npair + 1)) // 2,):
        raise ValueError("eri_s8 shape is inconsistent with the MO coefficients.")
    same_coefficients = all(np.array_equal(coeff, mo_left) for coeff in coefficients[1:])
    if same_coefficients and not np.iscomplexobj(eri_s8) and not np.iscomplexobj(mo_left):
        from .ao2mo import ao2mo_packed
        return ao2mo_packed(eri_s8,mo_left,workers=workers)
    rows, cols = _ao_pair_indices(nao)

    # For broad MO spaces, four one-index contractions cost O(n^5),
    # whereas the packed pair-matrix products below cost O(n^6).
    # Keep the packed route for small target spaces or large AO tensors.
    if min(c.shape[1] for c in coefficients) >= nao // 2 and nao**4 * np.dtype(
        np.result_type(eri_s8, *coefficients)
    ).itemsize <= 256 * 1024**2:
        ids = np.arange(nao)
        pairs = _packed_pair_pair_indices(ids[:, None], ids[None, :])
        dense = eri_s8[_packed_pair_pair_indices(
            pairs[:, :, None, None], pairs[None, None, :, :]
        )]
        from .ao2mo import _transform_dense_general
        return _transform_dense_general(dense, coefficients)

    def pair_transform(left, right):
        left = left.conj()
        transformed = left[rows, :, None] * right[cols, None, :]
        offdiag = rows != cols
        transformed[offdiag] += left[cols[offdiag], :, None] * right[rows[offdiag], None, :]
        return np.ascontiguousarray(transformed.reshape(npair, left.shape[1] * right.shape[1]))

    pair_mo_left = pair_transform(mo_left, mo_right)
    pair_mo_right = pair_transform(mo_left_2, mo_right_2)
    pair_ids = np.arange(npair, dtype=np.int64)
    eri_s4 = np.asarray(eri_s8)[_packed_pair_pair_indices(pair_ids[:, None], pair_ids[None, :])]
    eri_mo = pair_mo_left.T @ (eri_s4 @ pair_mo_right)
    return eri_mo.reshape(
        mo_left.shape[1],
        mo_right.shape[1],
        mo_left_2.shape[1],
        mo_right_2.shape[1],
    )


def contract_j_ri(eri_factors, dm, nao):
    """Coulomb-only contraction of packed or full CD/RI factors."""
    dm = np.asarray(dm)
    if isinstance(eri_factors, PackedRIFactors) or np.asarray(eri_factors).ndim == 2:
        factors = _as_ri_pair_factors(eri_factors, nao)
        potential = _factor_coulomb(factors, _density_to_pair_vector(dm, nao))
        return _pair_vector_to_symmetric_matrix(potential, nao)
    factors = np.asarray(eri_factors)
    if not (factors.flags.c_contiguous or factors.flags.f_contiguous):
        # Contract arbitrary strides directly without copying the full tensor.
        charges = np.einsum('pkl,lk->p', factors, dm)
        return np.einsum('p,pij->ij', charges, factors)
    order = 'F' if factors.flags.f_contiguous else 'C'
    flat = factors.reshape(len(factors), nao*nao, order=order)
    potential = _factor_coulomb(flat, dm.T.ravel(order=order))
    return potential.reshape(nao, nao, order=order)


def _factor_coulomb(factors, density):
    """Apply the real factor Gram matrix without converting factors to complex."""
    real = factors.T @ (factors @ np.ascontiguousarray(density.real))
    if np.iscomplexobj(density):
        imag = factors.T @ (factors @ np.ascontiguousarray(density.imag))
        return real + 1j * imag
    return real


def contract_jk_ri(eri_factors, dm, nao):
    """
    Contract RI/DF factors with a symmetric AO density matrix.

    Pair-stored factors avoid materializing the full ``(P, i, j)`` tensor.
    Full tensors are still accepted for compatibility.
    """
    dm = np.ascontiguousarray(dm)
    nao = int(nao)
    if isinstance(eri_factors, PackedRIFactors) or np.asarray(eri_factors).ndim == 2:
        pair_factors = _as_ri_pair_factors(eri_factors, nao)
        pair_dm = _density_to_pair_vector(dm, nao)
        j_pairs = _factor_coulomb(pair_factors, pair_dm)
        vj = _pair_vector_to_symmetric_matrix(j_pairs, nao)
        vk = _pair_factor_blocks_to_vk(pair_factors, dm, nao)
        return vj, vk

    eri_factors = np.ascontiguousarray(eri_factors, dtype=np.float64)
    vj = _factor_coulomb(eri_factors.reshape(len(eri_factors), nao * nao),
                         dm.T.reshape(-1)).reshape(nao, nao)
    vk = _factor_exchange(eri_factors, dm)
    return vj, vk


def contract_veff_ri(eri_factors, dm, nao):
    """
    Contract RI/DF factors with an AO density and return ``J - 0.5 K``.
    """
    vj, vk = contract_jk_ri(eri_factors, dm, nao)
    return vj - 0.5 * vk


def contract_jk_ri_mo(eri_factors, mo_coeff, mo_occ, nao, workers=None):
    """
    Contract RI/DF factors for an idempotent MO density.

    This evaluates the same J/K matrices as ``contract_jk_ri`` for
    ``dm = C occ C.T`` but avoids the full-density exchange contraction.
    Packed factors use auxiliary-blocked BLAS contractions by default, with
    only one block expanded to symmetric AO matrices. This exact contraction
    reordering leaves the RI approximation unchanged. BLAS controls threading.
    Exchange is accumulated in place with symmetric rank-k BLAS updates;
    expanded panels are released before occupied columns are packed, keeping
    the same auxiliary scratch bound and avoiding the generic einsum loop.
    On Linux, medium real systems with nonnegative occupations use independent
    auxiliary panels and an ordered reduction within a 96 MiB scratch budget.
    For large real packed systems with nonnegative occupations, AO-row BLAS
    tasks use ``workers`` while sharing one factor and one occupied transform.
    Exchange tasks own disjoint lower-triangle tiles; no worker-local factor
    or exchange matrices are allocated. On macOS the same occupied-panel
    kernel uses Accelerate and also serves small contractions on a single
    worker and medium one-worker contractions.
    Explicit ``block_size`` in the helper
    selects the NumPy reference. The scalar integral-extension reference is
    opt-in (``PYQED_QCHEM_CPP_RI_JK=1``). All routes are exact contraction
    reorderings of the same RI approximation, with BLAS threads kept at one.
    """
    workers = resolve_workers(workers)
    nao = int(nao)
    if isinstance(eri_factors, PackedRIFactors) or np.asarray(eri_factors).ndim == 2:
        pair_factors = _as_ri_pair_factors(eri_factors, nao)
        return _contract_jk_ri_occ_packed(pair_factors, mo_coeff, mo_occ, nao, workers=workers)
    return _contract_jk_ri_occ_full(eri_factors, mo_coeff, mo_occ, nao)


def contract_veff_ri_mo(eri_factors, mo_coeff, mo_occ, nao, workers=None):
    """
    Contract RI/DF factors for an RHF occupied MO density and return
    ``J - 0.5 K``.
    """
    workers = resolve_workers(workers)
    vj, vk = contract_jk_ri_mo(
        eri_factors,
        mo_coeff,
        mo_occ,
        nao,
        workers=workers,
    )
    return vj - 0.5 * vk


def _ri_pair_kernel(source, dtype):
    """Select the optional half-transform once per fixed orbital frame."""
    if (source.ndim == 2 and dtype == np.float64 and np.can_cast(source.dtype, dtype)
            and _env_flag("PYQED_QCHEM_CPP_RI_AO2MO", True)):
        from .ao2mo import _compiled_blas_kernel
        return _compiled_blas_kernel("packed_half_transform", warn=False)
    return None


def mo_pair_factors(eri_factors, mo_left, mo_right=None, *, packed=False, out=None):
    """
    Transform RI factors to an orbital pair block.

    With ``packed=True``, equal real coefficient matrices and symmetric real
    factors produce unscaled lower-triangular MO pairs in auxiliary blocks.
    This matrix symmetry does not require molecular point-group symmetry.
    Packed AO factors use the same two matrix products as an s8 half
    transformation. Real double-precision inputs use compiled BLAS when
    available. The NumPy path also supports complex rectangular blocks.
    """
    from .ao2mo import _transform_pair_rows

    source = (eri_factors.pair_factors if isinstance(eri_factors, PackedRIFactors)
              else np.asarray(eri_factors))
    mo_left = np.asarray(mo_left)
    mo_right = mo_left if mo_right is None else np.asarray(mo_right)
    nao, nmo = mo_left.shape
    if mo_right.ndim != 2 or len(mo_right) != nao:
        raise ValueError('MO coefficients must share the same AO dimension.')
    if source.ndim == 2:
        source = _as_ri_pair_factors(source, nao)
    elif source.shape[1:] != (nao, nao):
        raise ValueError('Factor dimensions do not match the coefficient matrix.')

    if packed:
        if (np.iscomplexobj(source) or np.iscomplexobj(mo_left)
                or np.iscomplexobj(mo_right) or not np.array_equal(mo_left, mo_right)):
            raise ValueError('Packed MO factors require equal real coefficient matrices.')
        shape = (len(source), nmo*(nmo+1)//2)
        dtype = np.dtype(float)
    else:
        if out is not None:
            raise ValueError('Reusable factor output requires packed=True.')
        shape = (len(source), nmo, mo_right.shape[1])
        dtype = np.result_type(source, mo_left, mo_right)

    result = _ri_storage(shape, dtype=dtype) if out is None else out.pair_factors
    if out is not None and (result.shape != shape or result.dtype != dtype or
                           not result.flags.c_contiguous or not result.flags.writeable or
                           np.shares_memory(source, result)):
        raise ValueError('Packed factor output must be writable, disjoint float64 storage of the required shape.')
    kernel = _ri_pair_kernel(source, dtype)
    left = np.ascontiguousarray(mo_left, dtype=dtype)
    right = None if packed else np.ascontiguousarray(mo_right, dtype=dtype)
    # Bound rectangular products, AO work matrices and any layout copies.
    width = nmo if packed else mo_right.shape[1]
    work = 3*nao**2 + nao*min(nmo, width) + nmo*width + math.prod(shape[1:])
    block = max(1, (64 << 20)//max(1, dtype.itemsize*work))
    if not nao or not nmo or not width:
        result.fill(0)
    else:
        for start in range(0, len(source), block):
            stop = min(start+block, len(source))
            if packed and source.ndim == 3:
                dense = source[start:stop]
                if not np.allclose(dense, dense.transpose(0,2,1), rtol=1e-12, atol=1e-12):
                    raise ValueError('Packed MO factors require symmetric real input factors.')
            result[start:stop] = _transform_pair_rows(source, left, right, start, stop, kernel)
    return PackedRIFactors(result, nmo) if packed else result


def transform_ri_factors_to_mo_pair(eri_factors, mo_left, mo_right=None):
    """
    Compatibility alias for :func:`mo_pair_factors`.
    """
    return mo_pair_factors(eri_factors, mo_left, mo_right)


def build_builtin(mol):
    """
    Build AO integrals with pyqed's builtin Gaussian integral engine.
    """
    total_start = time.perf_counter()
    timings = {}
    _reset_builtin_integral_caches()
    atoms = mol.atom_symbols()
    atcoords = np.asarray(mol.atom_coords(), dtype=float)
    atnums = np.asarray(mol.atom_charges(), dtype=float)

    t0 = time.perf_counter()
    basis_dict = load_basis_dict(mol.basis, atoms)
    basis_cart = make_contractions(basis_dict, atoms, atcoords, coord_types='c')
    timings["basis_setup"] = time.perf_counter() - t0
    nao_cart = len(basis_cart)
    signatures = tuple(_basis_signature(fn) for fn in basis_cart)
    requested_eri_backend = _normalize_eri_backend(
        getattr(mol, "builtin_eri_backend", getattr(mol, "native_eri_backend", "auto"))
    )
    if (
        (_basis_cy is None or not hasattr(_basis_cy, "compute_one_electron"))
        and not _reference_integrals_requested(mol, requested_eri_backend)
    ):
        raise _compiled_integral_error("one-electron integral")

    t0 = time.perf_counter()
    one_electron_cache_key = _native_one_electron_cache_key(mol, signatures, atcoords, atnums)
    one_electron_cached = _load_native_one_electron_cache(mol, one_electron_cache_key)
    timings["one_electron_cache_lookup"] = time.perf_counter() - t0
    if one_electron_cached is not None:
        overlap_mat, kinetic_mat, vnuc_mat, _ = one_electron_cached
        one_electron_builder = "cache"
        timings["one_electron"] = 0.0
        timings["one_electron_cache_hit"] = 1.0
    else:
        timings["one_electron_cache_hit"] = 0.0
        t0 = time.perf_counter()
        one_electron_result = _compute_one_electron_shellblocked_cython(
            signatures, atcoords, atnums, workers=mol.workers)
        if one_electron_result is not None:
            overlap_mat, kinetic_mat, vnuc_mat = one_electron_result
            one_electron_builder = "cython-shellblocked"
        else:
            overlap_mat, kinetic_mat, vnuc_mat = _compute_one_electron_shellblocked(
                basis_cart,
                atcoords,
                atnums,
            )
            one_electron_builder = "python-shellblocked"
        timings["one_electron"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        _write_native_one_electron_cache(mol, one_electron_cache_key, overlap_mat, kinetic_mat, vnuc_mat)
        timings["one_electron_cache_write"] = time.perf_counter() - t0

    eri_screen_tol = float(
        getattr(mol, "builtin_eri_screen_tol", getattr(mol, "native_eri_screen_tol", 1.0e-10)) or 0.0
    )
    direct_scf_tol = float(
        getattr(
            mol,
            "builtin_direct_scf_tol",
            getattr(mol, "native_direct_scf_tol", 1.0e-13),
        )
        or 0.0
    )
    if eri_screen_tol < 0.0 or direct_scf_tol < 0.0:
        raise ValueError("eri_screen_tol and direct_scf_tol must be non-negative.")
    eri_representation = getattr(
        mol,
        "builtin_eri_representation",
        getattr(mol, "native_eri_representation", "dense"),
    )
    aosym = str(getattr(mol, "builtin_aosym", getattr(mol, "native_aosym", "s1"))).lower()
    coord_type = str(
        getattr(mol, "builtin_coord_type", getattr(mol, "native_coord_type", "spherical"))
    ).lower()
    if coord_type in ("p", "spherical"):
        coord_type = "spherical"
    elif coord_type in ("c", "cartesian"):
        coord_type = "cartesian"
    else:
        raise ValueError("builtin_coord_type/native_coord_type must be 'spherical' or 'cartesian'.")

    requested_eri_representation = eri_representation
    if eri_representation == "auto":
        eri_representation = _select_builtin_auto_eri_representation(mol, nao_cart)
        if eri_representation == "dense" and aosym == "s1":
            aosym = "s8"

    screen_tol = direct_scf_tol if eri_representation == "direct" else eri_screen_tol

    if eri_representation not in {"none", "dense", "dense+factors", "factors", "ri", "dense+ri", "direct"}:
        raise ValueError(
            "builtin_eri_representation must be 'auto', 'none', 'dense', 'dense+factors', "
            "'factors', 'ri', 'dense+ri', or 'direct'. Use builtin_aosym for 's4'/'s8' storage."
        )
    if aosym not in {"s1", "s4", "s8"}:
        raise ValueError("builtin_aosym/native_aosym must be 's1', 's4', or 's8'.")
    if aosym != "s1" and eri_representation == "ri":
        aosym = "s1"
    if aosym != "s1" and eri_representation == "dense+ri":
        raise ValueError("builtin_aosym does not apply to the RI factors in dense+ri builds.")

    eri_backend = None
    if eri_representation == "direct":
        eri_backend = _resolve_eri_backend(
            requested_eri_backend,
            signatures,
            operation="direct",
        )
    elif eri_representation not in {"ri", "none"}:
        eri_backend = _resolve_eri_backend(
            requested_eri_backend,
            signatures,
            operation="factors" if eri_representation == "factors" else "dense",
        )

    workers = _builtin_worker_count(mol, nao_cart)
    computed = 0
    skipped = 0
    eri = None
    eri_s4 = None
    eri_s8 = None
    factors = None
    pair_bounds = None
    direct_jk_data = None
    dense_builder = None
    factor_builder = None
    ri_info = None
    cd_info = None
    eri_is_spherical = False
    factors_are_spherical = False
    dense_eri_working_basis = None
    pack_s4 = aosym == "s4" and eri_representation in {"dense", "dense+factors"}
    pack_s8 = aosym == "s8" and eri_representation in {"dense", "dense+factors"}

    if eri_representation in {"dense", "dense+factors", "dense+ri", "direct"}:
        if screen_tol > 0.0:
            t0 = time.perf_counter()
            pair_bounds = _compute_pair_bounds(signatures, workers=workers)
            timings["pair_bounds"] = time.perf_counter() - t0
        else:
            pair_bounds = np.zeros((nao_cart, nao_cart), dtype=float)
            timings["pair_bounds"] = 0.0

    if (
        eri_representation == "dense"
        and aosym == "s8"
        and coord_type == "cartesian"
        and eri_backend == "cpp"
        and _cpp_s8_eri_supported(signatures)
        and not bool(getattr(mol, "builtin_build_factors", getattr(mol, "native_build_factors", False)))
    ):
        t0 = time.perf_counter()
        cpp_s8 = _compute_eri_s8_cpp_cartesian(
            signatures,
            pair_bounds,
            screen_tol,
            workers=workers,
        )
        if cpp_s8 is not None:
            eri_s8, computed, skipped = cpp_s8
            timings["dense_eri"] = time.perf_counter() - t0
            dense_builder = f"cpp-cartesian-s8-lmax{_CPP_CARTESIAN_MAX_L}"
            dense_eri_working_basis = "cartesian"
            pack_s8 = False

    if eri_representation in {"dense", "dense+factors"} and aosym == "s8" and coord_type == "spherical":
        t0 = time.perf_counter()
        (eri_s8, computed, skipped), dense_builder = _compute_dense_eri_spherical_shellblocked(
            signatures, pair_bounds, screen_tol, backend=eri_backend, workers=workers, packed=True,
        )
        timings["packed_s8_eri"] = time.perf_counter() - t0
        dense_eri_working_basis = "spherical"
        pack_s8 = False
        if eri_representation == "dense+factors" or bool(
            getattr(mol, "builtin_build_factors", getattr(mol, "native_build_factors", False))
        ):
            t0 = time.perf_counter()
            nsph = _global_cartesian_to_spherical_transform(signatures)[0].shape[1]
            factors_pair = pivoted_cholesky_eri_s8(
                eri_s8, nsph,
                tol=float(getattr(mol, "builtin_low_rank_tol", 1e-8)),
                max_rank=getattr(mol, "builtin_low_rank_max_rank", None),
            )
            factors = PackedRIFactors(factors_pair, nsph)
            factors_are_spherical = True
            timings["low_rank_factors"] = time.perf_counter() - t0
            factor_builder = "s8-pair-pivoted-cholesky"

    if eri_representation in {"dense", "dense+factors", "dense+ri"} and eri_s8 is None:
        t0 = time.perf_counter()
        if coord_type == "spherical":
            (eri, computed, skipped), dense_builder = _compute_dense_eri_spherical_shellblocked(
                signatures,
                pair_bounds,
                screen_tol,
                backend=eri_backend,
                workers=workers,
            )
            eri_is_spherical = True
            dense_eri_working_basis = "spherical"
        else:
            (eri, computed, skipped), dense_builder = _compute_dense_eri_with_backend(
                signatures,
                pair_bounds,
                screen_tol,
                backend=eri_backend,
                workers=workers,
            )
            dense_eri_working_basis = "cartesian"
        timings["dense_eri"] = time.perf_counter() - t0

        if eri_representation == "dense+ri":
            t0 = time.perf_counter()
            factors, ri_info = _build_native_ri_factors(mol, atoms, atcoords, basis_cart)
            factors_are_spherical = coord_type == "spherical"
            timings["ri_factors"] = time.perf_counter() - t0
            factor_builder = "native-ri"
        elif eri_representation == "dense+factors" or bool(
            getattr(mol, "builtin_build_factors", getattr(mol, "native_build_factors", False))
        ):
            from pyqed.qchem.hf.rhf import pivoted_cholesky_eri

            t0 = time.perf_counter()
            factors = pivoted_cholesky_eri(
                eri,
                tol=float(
                    getattr(mol, "builtin_low_rank_tol", getattr(mol, "native_low_rank_tol", 1e-8))
                ),
                max_rank=getattr(
                    mol,
                    "builtin_low_rank_max_rank",
                    getattr(mol, "native_low_rank_max_rank", None),
                ),
            )
            factors_are_spherical = eri_is_spherical
            timings["low_rank_factors"] = time.perf_counter() - t0
            factor_builder = (
                "cpp-dense-pivoted-cholesky"
                if str(dense_builder or "").startswith("cpp-cartesian")
                else "pivoted-cholesky-dense"
            )

    elif eri_representation in {"dense", "dense+factors", "dense+ri"} and eri_s8 is not None:
        pass
    elif eri_representation == "ri":
        t0 = time.perf_counter()
        factors, ri_info = _build_native_ri_factors(mol, atoms, atcoords, basis_cart)
        factors_are_spherical = coord_type == "spherical"
        timings["ri_factors"] = time.perf_counter() - t0
        factor_builder = "native-ri"
    elif eri_representation == "direct":
        aosym = "s8"
        if eri_backend == "rys" and coord_type != "spherical":
            raise ValueError("The Rys direct-J/K backend currently requires spherical AOs.")
        shells, origins, exps, weights, nprim = _pack_signatures_for_numba(signatures)
        direct_kernel = (
            "rys-cpp-spherical-direct-jk"
            if coord_type == "spherical" and eri_backend == "rys"
            else "cpp-spherical-direct-jk"
            if coord_type == "spherical" and hasattr(_integrals_cpp, "direct_jk_spherical")
            else "cpp-cartesian-direct-jk"
        )

        shell_blocks = _cart_shell_blocks(basis_cart)
        shell_starts = np.asarray([start for start, _stop, _l in shell_blocks], dtype=np.int64)
        shell_stops = np.asarray([stop for _start, stop, _l in shell_blocks], dtype=np.int64)
        spherical_starts = np.asarray(
            np.cumsum([0] + [2 * l + 1 for _start, _stop, l in shell_blocks[:-1]]),
            dtype=np.int64,
        )
        direct_jk_data = {
            "shells": np.ascontiguousarray(shells, dtype=np.int64),
            "origins": np.ascontiguousarray(origins, dtype=np.float64),
            "exps": np.ascontiguousarray(exps, dtype=np.float64),
            "weights": np.ascontiguousarray(weights, dtype=np.float64),
            "nprim": np.ascontiguousarray(nprim, dtype=np.int64),
            "pair_bounds": np.ascontiguousarray(pair_bounds, dtype=np.float64),
            "shell_starts": shell_starts,
            "shell_stops": shell_stops,
            "spherical_starts": spherical_starts,
            "rys_max_rank": (
                12 if eri_backend == "rys"
                else 3 if coord_type == "spherical" and requested_eri_backend == "auto"
                else -1
            ),
            "rys_cache_mib": int(
                getattr(
                    mol,
                    "builtin_rys_cache_mib",
                    getattr(mol, "native_rys_cache_mib", 256),
                )
            ),
            "rys_spherical_cache_mib": int(
                getattr(
                    mol,
                    "builtin_rys_spherical_cache_mib",
                    getattr(mol, "native_rys_spherical_cache_mib", 0),
                )
            ),
            "workers": int(workers),
            "screen_tol": float(screen_tol),
            "kernel": direct_kernel,
            "aosym": aosym,
            "screening": "schwarz+density",
            "last_mode": None,
            "last_computed": None,
            "last_skipped": None,
            "calls": 0,
            "total_computed": 0,
            "total_skipped": 0,
        }
        dense_builder = direct_kernel
    elif eri_representation == "factors":
        t0 = time.perf_counter()
        pair_bounds = _compute_pair_bounds(signatures)
        timings["pair_bounds"] = time.perf_counter() - t0
        low_rank_tol = float(
            getattr(mol, "builtin_low_rank_tol", getattr(mol, "native_low_rank_tol", 1e-8))
        )
        low_rank_max_rank = getattr(
            mol,
            "builtin_low_rank_max_rank",
            getattr(mol, "native_low_rank_max_rank", None),
        )
        if coord_type == "spherical":
            primary_transform, _ = _global_cartesian_to_spherical_transform(signatures)
            t0 = time.perf_counter()
            factors, cd_info = _matrix_free_spherical_cd_factors(
                signatures,
                pair_bounds,
                primary_transform,
                tol=low_rank_tol,
                max_rank=low_rank_max_rank,
                screen_tol=screen_tol,
                workers=workers,
                rys_cache_mib=min(
                    64,
                    int(
                        getattr(
                            mol,
                            "builtin_rys_cache_mib",
                            getattr(mol, "native_rys_cache_mib", 256),
                        )
                    ),
                ),
                backend=eri_backend,
            )
            timings["low_rank_factors"] = time.perf_counter() - t0
            factors_are_spherical = True
            factor_builder = cd_info["builder"]
        elif eri_backend == "cpp":
            if coord_type == "cartesian" and aosym == "s8" and _cpp_s8_eri_supported(signatures):
                t0 = time.perf_counter()
                cpp_s8 = _compute_eri_s8_cpp_cartesian(
                    signatures,
                    pair_bounds,
                    screen_tol,
                    workers=workers,
                )
                timings["packed_s8_eri"] = time.perf_counter() - t0
                if cpp_s8 is not None:
                    eri_s8_source, computed, skipped = cpp_s8
                    dense_builder = f"cpp-cartesian-s8-lmax{_CPP_CARTESIAN_MAX_L}-factor-source"
                    dense_eri_working_basis = "cartesian"
                    t0 = time.perf_counter()
                    factors_pair = pivoted_cholesky_eri_s8(
                        eri_s8_source,
                        len(signatures),
                        tol=low_rank_tol,
                        max_rank=low_rank_max_rank,
                    )
                    factors = PackedRIFactors(factors_pair, len(signatures))
                    timings["low_rank_factors"] = time.perf_counter() - t0
                    factor_builder = "cpp-s8-pair-pivoted-cholesky"

            if factors is None:
                t0 = time.perf_counter()
                if coord_type == "spherical":
                    (cpp_eri, computed, skipped), source_builder = (
                        _compute_dense_eri_spherical_shellblocked(
                            signatures,
                            pair_bounds,
                            screen_tol,
                            backend="cpp",
                            workers=workers,
                        )
                    )
                    factors_are_spherical = True
                    dense_eri_working_basis = "spherical"
                else:
                    (cpp_eri, computed, skipped), source_builder = _compute_dense_eri_with_backend(
                        signatures,
                        pair_bounds,
                        screen_tol,
                        backend="cpp",
                        workers=workers,
                    )
                    dense_eri_working_basis = "cartesian"
                timings["dense_eri"] = time.perf_counter() - t0
                dense_builder = f"{source_builder}-factor-source"
                t0 = time.perf_counter()
                factor_nao = cpp_eri.shape[0]
                if aosym == "s8":
                    factors_pair = pivoted_cholesky_eri_s8(
                        pack_eri_s8(cpp_eri),
                        factor_nao,
                        tol=low_rank_tol,
                        max_rank=low_rank_max_rank,
                    )
                    factors = PackedRIFactors(factors_pair, factor_nao)
                    factor_builder = "cpp-s8-pair-pivoted-cholesky"
                else:
                    from pyqed.qchem.hf.rhf import pivoted_cholesky_eri

                    factors = pivoted_cholesky_eri(
                        cpp_eri,
                        tol=low_rank_tol,
                        max_rank=low_rank_max_rank,
                    )
                    factor_builder = "cpp-dense-pivoted-cholesky"
                timings["low_rank_factors"] = time.perf_counter() - t0

        elif eri_backend == "python":
            packed_factors = aosym == "s8"
            t0 = time.perf_counter()
            factors = _pivoted_cholesky_from_integral_oracle(
                signatures,
                pair_bounds,
                tol=low_rank_tol,
                max_rank=low_rank_max_rank,
                screen_tol=screen_tol,
                packed=packed_factors,
            )
            timings["low_rank_factors"] = time.perf_counter() - t0
            factor_builder = "python-oracle-packed" if packed_factors else "python-oracle"

        else:
            t0 = time.perf_counter()
            if coord_type == "spherical":
                (eri_source, computed, skipped), source_builder = (
                    _compute_dense_eri_spherical_shellblocked(
                        signatures,
                        pair_bounds,
                        screen_tol,
                        backend=eri_backend,
                        workers=workers,
                    )
                )
                factors_are_spherical = True
                dense_eri_working_basis = "spherical"
            else:
                (eri_source, computed, skipped), source_builder = _compute_dense_eri_with_backend(
                    signatures,
                    pair_bounds,
                    screen_tol,
                    backend=eri_backend,
                    workers=workers,
                )
                dense_eri_working_basis = "cartesian"
            timings["dense_eri"] = time.perf_counter() - t0
            dense_builder = f"{source_builder}-factor-source"
            t0 = time.perf_counter()
            factor_nao = eri_source.shape[0]
            if aosym == "s8":
                factors_pair = pivoted_cholesky_eri_s8(
                    pack_eri_s8(eri_source),
                    factor_nao,
                    tol=low_rank_tol,
                    max_rank=low_rank_max_rank,
                )
                factors = PackedRIFactors(factors_pair, factor_nao)
                factor_builder = f"{eri_backend}-s8-pair-pivoted-cholesky"
            else:
                from pyqed.qchem.hf.rhf import pivoted_cholesky_eri

                factors = pivoted_cholesky_eri(
                    eri_source,
                    tol=low_rank_tol,
                    max_rank=low_rank_max_rank,
                )
                factor_builder = f"{eri_backend}-dense-pivoted-cholesky"
            timings["low_rank_factors"] = time.perf_counter() - t0

    cd_factor_data = None
    if factors is not None and ri_info is None:
        from .eri_response import _cholesky_data
        if cd_info is not None:
            cd_factor_data = cd_info.pop('_factor_data', None)
        if cd_factor_data is None:
            source_transform = None
            if factors_are_spherical and coord_type == 'spherical':
                source_transform, _ = _global_cartesian_to_spherical_transform(signatures)
            cd_factor_data = _cholesky_data(factors, factors.shape[1], source_transform)

    t0 = time.perf_counter()
    transform = None
    max_cartesian_shell_quartet_elements = None
    basis_out = basis_cart
    if coord_type == "spherical":
        blocks = _cart_shell_blocks(basis_cart)
        max_cartesian_shell_quartet_elements = max(
            (stop - start) ** 4 for start, stop, _l in blocks
        )
        nsph = sum(2 * l + 1 for _, _, l in blocks)
        transform = np.zeros((nao_cart, nsph), dtype=float)
        col = 0
        for start, stop, l in blocks:
            blk = _cart2sph_unit_block(l)
            ncols = blk.shape[1]
            transform[start:stop, col:col + ncols] = blk
            col += ncols

        if (
            direct_jk_data is not None
            and str(direct_jk_data["kernel"]).endswith("spherical-direct-jk")
        ):
            if direct_jk_data["rys_cache_mib"] < 1:
                raise ValueError("rys_cache_mib must be a positive integer.")
            if direct_jk_data["rys_spherical_cache_mib"] < 0:
                raise ValueError("rys_spherical_cache_mib must be nonnegative.")
            direct_jk_data["transform"] = np.ascontiguousarray(transform, dtype=np.float64)
            if (
                _integrals_cpp is not None
                and hasattr(_integrals_cpp, "build_spherical_direct_jk_plan")
            ):
                try:
                    direct_jk_data["native_plan"] = _integrals_cpp.build_spherical_direct_jk_plan(
                        direct_jk_data["shells"],
                        direct_jk_data["origins"],
                        direct_jk_data["exps"],
                        direct_jk_data["weights"],
                        direct_jk_data["nprim"],
                        direct_jk_data["pair_bounds"],
                        direct_jk_data["transform"],
                        float(direct_jk_data["screen_tol"]),
                        int(_CPP_CARTESIAN_MAX_L),
                        int(direct_jk_data.get("rys_max_rank", -1)),
                        int(direct_jk_data["rys_cache_mib"]) * 1024**2,
                        int(direct_jk_data["workers"]),
                        int(direct_jk_data["rys_spherical_cache_mib"]) * 1024**2,
                    )
                except Exception:
                    direct_jk_data["native_plan"] = None

        overlap_mat = np.einsum('pi,pq,qj->ij', transform, overlap_mat, transform, optimize=True)
        hcore_mat = np.einsum('pi,pq,qj->ij', transform, kinetic_mat + vnuc_mat, transform, optimize=True)
        if eri is not None and not eri_is_spherical:
            eri = np.einsum('pa,qb,rc,sd,pqrs->abcd', transform, transform, transform, transform, eri, optimize=True)
        if factors is not None and not factors_are_spherical:
            factors = np.einsum('pa,rpq,qb->rab', transform, factors, transform, optimize=True)
        basis_out = basis_cart
        mol.cart = False
    else:
        hcore_mat = kinetic_mat + vnuc_mat
        mol.cart = True
    timings["ao_transform"] = time.perf_counter() - t0

    if pack_s4 and eri is not None:
        eri_s4 = pack_eri_s4(eri)
        eri = None
    elif pack_s8 and eri is not None:
        eri_s8 = pack_eri_s8(eri)
        eri = None

    mol.nao = overlap_mat.shape[0]
    mol.overlap = overlap_mat
    mol.hcore = hcore_mat
    mol.eri = eri
    mol.eri_s4 = eri_s4
    mol.eri_s8 = eri_s8
    mol.eri_factors = factors
    mol._cd_factor_data = cd_factor_data
    mol._builtin_direct_jk_data = direct_jk_data
    mol.builtin_resolved_eri_representation = eri_representation
    mol.builtin_resolved_aosym = aosym
    mol.builtin_resolved_eri_backend = eri_backend
    mol.native_resolved_eri_representation = eri_representation
    mol.native_resolved_aosym = aosym
    mol.native_resolved_eri_backend = eri_backend
    mol._bas = basis_out
    mol._bas_cart = basis_cart if transform is not None else None
    mol._ao_cart2sph = transform
    if basis_out:
        for fn in basis_out:
            setattr(fn, "coord_type", coord_type)
    mol.nbas = mol.nao
    mol._builtin_build_info = {
        "integral_engine": "native",
        "basis": str(mol.basis),
        "input_unit": str(getattr(mol, "unit", "bohr")),
        "coordinate_unit": "bohr",
        "atom_symbols": list(atoms),
        "atom_coords_bohr": np.asarray(atcoords, dtype=float).tolist(),
        "geometry_hash": mol.geometry_hash(),
        "coord_type": coord_type,
        "requested_representation": requested_eri_representation,
        "representation": eri_representation,
        "aosym": aosym,
        "dense_storage": (
            "s8" if eri_s8 is not None
            else ("s4" if eri_s4 is not None else ("dense" if eri is not None else None))
        ),
        "eri_backend": eri_backend,
        "eri_backend_requested": requested_eri_backend,
        "eri_backend_selected": eri_backend,
        "one_electron_builder": one_electron_builder,
        "cpp_cartesian_max_l": _CPP_CARTESIAN_MAX_L,
        "workers": workers,
        "screen_tol": screen_tol,
        "rys_cache_mib": (
            None if direct_jk_data is None else direct_jk_data.get("rys_cache_mib")
        ),
        "rys_spherical_cache_mib": (
            None
            if direct_jk_data is None
            else direct_jk_data.get("rys_spherical_cache_mib")
        ),
        "quartets_computed": int(computed),
        "quartets_screened": int(skipped),
        "factor_rank": None if factors is None else int(factors.shape[0]),
        "factor_storage": (
            "packed-pair"
            if isinstance(factors, PackedRIFactors)
            else ("full" if factors is not None else None)
        ),
        "factor_pair_shape": (
            tuple(int(x) for x in factors.pair_shape)
            if isinstance(factors, PackedRIFactors)
            else None
        ),
        "dense_builder": dense_builder,
        "dense_eri_working_basis": dense_eri_working_basis,
        "allocated_cartesian_dense_eri": dense_eri_working_basis == "cartesian",
        "cartesian_dense_eri_elements": (
            int(nao_cart ** 4) if dense_eri_working_basis is not None else None
        ),
        "max_cartesian_shell_quartet_elements": max_cartesian_shell_quartet_elements,
        "factor_builder": factor_builder,
        "cd": cd_info,
        "ri": ri_info,
        "direct_jk": None if direct_jk_data is None else {
            "kernel": direct_jk_data.get("kernel"),
            "aosym": direct_jk_data.get("aosym"),
            "screening": direct_jk_data.get("screening"),
        },
        "timings": {key: float(value) for key, value in timings.items()},
        "build_time": float(time.perf_counter() - total_start),
    }
    mol._native_build_info = mol._builtin_build_info
    return


def build_native(mol):
    """
    Backward-compatible alias for the builtin AO integral builder.
    """
    return build_builtin(mol)



@lru_cache(maxsize=None)
def parse_gbs(gbs_basis_file):
    """Parse Gaussian94 basis set file.

    Parameters
    ----------
    gbs_basis_file : str
        Path to the Gaussian94 basis set file.

    Returns
    -------
    basis_dict : dict of str to list of 3-tuple of (int, np.ndarray, np.ndarray)
        Dictionary of the element to the list of angular momentum, exponents, and contraction
        coefficients associated with each contraction at the given atom.

    Notes
    -----
    Angular momentum symbol is hard-coded into this function. This means that if the selected basis
    set has an angular momentum greater than "k", an error will be raised.

    Since Gaussian94 basis format does not explicitly state which contractions are generalized, we
    infer that subsequent contractions belong to the same generalized shell if they have the same
    exponents and angular momentum. If two contractions are not one after another or if they are
    associated with more than one angular momentum, they are treated to be segmented contractions.

    """
    # pylint: disable=R0914
    with open(gbs_basis_file) as basis_fh:
        gbs_basis = basis_fh.read()
    # splits file into 'element', 'basis stuff', 'element',' basis stuff'
    # e.g., ['H','stuff with exponents & coefficients\n', 'C', 'stuff with etc\n']
    data = re.split(r"\n\s*(\w[\w]?)\s+\w+\s*\n", gbs_basis)
    dict_angmom = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4, "h": 5, "i": 6, "k": 7}
    # remove first part
    if "\n" in data[0]:  # pragma: no branch
        data = data[1:]
    # atoms: stride of 2 get the ['H','C', etc]. basis: take strides of 2 to skip elements
    atoms = data[::2]
    basis = data[1::2]
    # trim out headers at the end
    output = {}
    for atom, shells in zip(atoms, basis):
        output.setdefault(atom, [])

        shells = re.split(r"\n?\s*(\w+)\s+\w+\s+\w+\.\w+\s*\n", shells)
        # remove the ends
        atom_basis = shells[1:]
        # get angular momentums
        angmom_shells = atom_basis[::2]
        # get exponents and coefficients
        exps_coeffs_shells = atom_basis[1::2]

        for angmom_seg, exp_coeffs in zip(angmom_shells, exps_coeffs_shells):
            angmom_seg = [dict_angmom[i.lower()] for i in angmom_seg]
            exps = []
            coeffs_seg = []
            exp_coeffs = exp_coeffs.split("\n")
            for line in exp_coeffs:
                test = re.search(
                    r"^\s*([0-9\.DE\+\-]+)\s+((?:(?:[0-9\.DE\+\-]+)\s+)*(?:[0-9\.DE\+\-]+))\s*$",
                    line,
                )
                try:
                    exp, coeff_seg = test.groups()
                    coeff_seg = re.split(r"\s+", coeff_seg)
                except AttributeError:
                    continue
                # clean up
                exp = float(exp.lower().replace("d", "e"))
                coeff_seg = [float(i.lower().replace("d", "e")) for i in coeff_seg if i is not None]
                exps.append(exp)
                coeffs_seg.append(coeff_seg)
            exps = np.array(exps)
            coeffs_seg = np.array(coeffs_seg)
            # if len(angmom_seg) == 1:
            #     coeffs_seg = coeffs_seg[:, None]
            for i, angmom in enumerate(angmom_seg):
                # ensure previous and current exps are same length before using np.allclose()
                if output[atom] and len(output[atom][-1][1]) == len(exps):
                    # check if current exp's should be added to previous generalized contraction
                    hstack = np.allclose(output[atom][-1][1], exps)
                else:
                    hstack = False
                if output[atom] and output[atom][-1][0] == angmom and hstack:
                    output[atom][-1] = (
                        angmom,
                        exps,
                        np.hstack([output[atom][-1][2], coeffs_seg[:, i : i + 1]]),
                    )
                else:
                    output[atom].append((angmom, exps, coeffs_seg[:, i : i + 1]))

    return output


def make_contractions(basis_dict, atoms, coords, coord_types):
    """Return the contractions that correspond to the given atoms for the given basis.

    Parameters
    ----------
    basis_dict : dict of str to list of 3-tuple of (int, np.ndarray, np.ndarray)
        Parsed basis dictionary consumed by :func:`make_contractions`.
    atoms : N-list/tuple of str
        Atoms at which the contractions are centered.
    coords : np.ndarray(N, 3)
        Coordinates of each atom.
    coord_types : {"cartesian"/"c", list/tuple of "cartesian"/"c" or "spherical"/"p", "spherical"/"p"}
        Types of the coordinate system for the contractions.
        If "cartesian" or "c", then all of the contractions are treated as Cartesian contractions.
        If "spherical" or "p", then all of the contractions are treated as spherical contractions.
        If list/tuple, then each entry must be a "cartesian" (or "c") or "spherical" (or "p") to specify the
        coordinate type of each `GeneralizedContractionShell` instance.
        Default value is "spherical".

    Returns
    -------
    basis : tuple of GeneralizedContractionShell
        Contractions for each atom.
        Contractions are ordered in the same order as in the values of `basis_dict`.

    Raises
    ------
    TypeError
        If `atoms` is not a list or tuple of strings.
        If `coords` is not a two-dimensional `numpy` array with 3 columns.
        If `tol` is not a float.
        If `ovr` is not boolean
    ValueError
        If the length of atoms is not equal to the number of rows of `coords`.

    """
    if not (isinstance(atoms, (list, tuple)) and all(isinstance(i, str) for i in atoms)):
        raise TypeError("Atoms must be provided as a list or tuple.")
    if not (isinstance(coords, np.ndarray) and coords.ndim == 2 and coords.shape[1] == 3):
        raise TypeError(
            "Coordinates must be provided as a two-dimensional `numpy` array with three columns."
        )

    if len(atoms) != coords.shape[0]:
        raise ValueError("Number of atoms must be equal to the number of rows in the coordinates.")

    basis = []
    # expected number of coordinates
    num_coord_types = sum([len(basis_dict[i]) for i in atoms])

    # check and assign coord_types
    if isinstance(coord_types, str):
        if coord_types not in ["c", "cartesian", "p", "spherical"]:
            raise ValueError(
                f"If coord_types is a string, it must be either 'spherical'/'p' or 'cartesian'/'c'."
                f"got {coord_types}"
            )
        coord_types = [coord_types] * num_coord_types

    if len(coord_types) != num_coord_types:
        raise ValueError(
            f"If coord_types is a list, it must be the same length as the total number of contractions."
            f"got {len(coord_types)}"
        )

    # make shells

    for icenter, (atom, coord) in enumerate(zip(atoms, coords)):
        for angmom, exps, coeffs in basis_dict[atom]:
            coeffs = np.asarray(coeffs, dtype=float)
            if coeffs.ndim == 1:
                coeffs = coeffs[:, None]
            exps_tuple = tuple(float(x) for x in np.asarray(exps, dtype=float))
            for icontr in range(coeffs.shape[1]):
                for shell in _shell(angmom):
                    coefs_tuple = tuple(float(x) for x in coeffs[:, icontr])
                    tpl_exps, tpl_coefs, tpl_norm, tpl_prim_weights = (
                        _normalized_contracted_gaussian_template(
                            tuple(int(x) for x in shell),
                            exps_tuple,
                            coefs_tuple,
                        )
                    )
                    basis.append(
                        ContractedGaussian(
                            origin=coord,
                            shell=shell,
                            exps=tpl_exps,
                            coefs=tpl_coefs,
                            norm=tpl_norm,
                            prim_weights=tpl_prim_weights,
                            normalize=False,
                        )
                    )
    return tuple(basis)


def _make_contraction_signatures(basis_dict, atoms, coords, coord_types="c"):
    """Build builtin integral signatures directly, without GTO objects."""
    if not (isinstance(atoms, (list, tuple)) and all(isinstance(i, str) for i in atoms)):
        raise TypeError("Atoms must be provided as a list or tuple.")
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise TypeError("Coordinates must be a two-dimensional array with three columns.")
    if len(atoms) != coords.shape[0]:
        raise ValueError("Number of atoms must be equal to the number of rows in the coordinates.")
    if coord_types not in {"c", "cartesian"}:
        raise ValueError("Direct builtin signatures currently support Cartesian coord_types only.")

    signatures = []
    for atom, coord in zip(atoms, coords):
        if atom not in basis_dict:
            raise KeyError(atom)
        origin = tuple(float(x) for x in coord)
        for angmom, exps, coeffs in basis_dict[atom]:
            coeffs = np.asarray(coeffs, dtype=float)
            if coeffs.ndim == 1:
                coeffs = coeffs[:, None]
            exps_tuple = tuple(float(x) for x in np.asarray(exps, dtype=float))
            for icontr in range(coeffs.shape[1]):
                for shell in _shell(int(angmom)):
                    shell_tuple = tuple(int(x) for x in shell)
                    coefs_tuple = tuple(float(x) for x in coeffs[:, icontr])
                    tpl_exps, _tpl_coefs, _tpl_norm, tpl_prim_weights = (
                        _normalized_contracted_gaussian_template(
                            shell_tuple,
                            exps_tuple,
                            coefs_tuple,
                        )
                    )
                    signatures.append(
                        (
                            shell_tuple,
                            origin,
                            tpl_exps,
                            tuple(float(x) for x in tpl_prim_weights),
                        )
                    )
    return tuple(signatures)


def _shell(l):
    """
    Enumerate Cartesian angular-momentum components for shell ``l``.

    The ordering matches the usual Cartesian convention used by libcint/PySCF,
    e.g. for ``d``:
    ``xx, xy, xz, yy, yz, zz`` and for ``f``:
    ``xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz``.
    """
    if l < 0:
        raise ValueError(f"Angular momentum must be non-negative, got l={l}.")

    shells = []
    for lx in range(l, -1, -1):
        remaining = l - lx
        for ly in range(remaining, -1, -1):
            lz = remaining - ly
            shells.append((lx, ly, lz))
    return shells


def _cart_shell_signature(fn):
    return (
        tuple(np.round(np.asarray(fn.origin, dtype=float), 12).tolist()),
        int(sum(fn.shell)),
        tuple(np.round(np.asarray(fn.exps, dtype=float), 12).tolist()),
        tuple(np.round(np.asarray(fn.coefs, dtype=float), 12).tolist()),
    )


def _cart_shell_blocks(basis_cart):
    blocks = []
    start = 0
    nao_cart = len(basis_cart)
    while start < nao_cart:
        sig = _cart_shell_signature(basis_cart[start])
        l = sig[1]
        ncart = (l + 1) * (l + 2) // 2
        stop = start + ncart
        if stop > nao_cart:
            raise ValueError("Invalid Cartesian shell partition in builtin basis.")
        if any(_cart_shell_signature(basis_cart[k]) != sig for k in range(start, stop)):
            raise ValueError("Builtin Cartesian shell ordering is not contiguous.")
        blocks.append((start, stop, l))
        start = stop
    return blocks


def _odd_double_factorial(value):
    result = 1
    for factor in range(value, 0, -2):
        result *= factor
    return result


def _generated_cart2sph_unit_block(l):
    cartesian = _shell(l)
    ncart = len(cartesian)
    overlap = np.zeros((ncart, ncart), dtype=float)
    for row, left in enumerate(cartesian):
        for column, right in enumerate(cartesian):
            value = 1.0
            for left_power, right_power in zip(left, right):
                total = left_power + right_power
                if total % 2:
                    value = 0.0
                    break
                value *= _odd_double_factorial(total - 1) / math.sqrt(
                    _odd_double_factorial(2 * left_power - 1) *
                    _odd_double_factorial(2 * right_power - 1)
                )
            overlap[row, column] = value

    transform = np.zeros((ncart, 2 * l + 1), dtype=float)
    factorial = math.factorial
    for column, signed_m in enumerate(range(-l, l + 1)):
        m = abs(signed_m)
        polynomial = {}
        for radial_power in range((l - m) // 2 + 1):
            legendre = (
                (-1) ** radial_power * factorial(2 * l - 2 * radial_power) /
                (
                    2 ** l * factorial(radial_power) * factorial(l - radial_power) *
                    factorial(l - 2 * radial_power - m)
                )
            )
            for y_power in range(m + 1):
                xy_coefficient = math.comb(m, y_power) * (1j ** y_power)
                for radial_x in range(radial_power + 1):
                    for radial_y in range(radial_power - radial_x + 1):
                        radial_z = radial_power - radial_x - radial_y
                        multinomial = factorial(radial_power) / (
                            factorial(radial_x) * factorial(radial_y) * factorial(radial_z)
                        )
                        powers = (
                            m - y_power + 2 * radial_x,
                            y_power + 2 * radial_y,
                            l - 2 * radial_power - m + 2 * radial_z,
                        )
                        polynomial[powers] = polynomial.get(powers, 0.0j) + (
                            legendre * xy_coefficient * multinomial
                        )
        for row, powers in enumerate(cartesian):
            coefficient = polynomial.get(powers, 0.0j)
            real_coefficient = coefficient.imag if signed_m < 0 else coefficient.real
            transform[row, column] = real_coefficient * math.sqrt(
                _odd_double_factorial(2 * powers[0] - 1) *
                _odd_double_factorial(2 * powers[1] - 1) *
                _odd_double_factorial(2 * powers[2] - 1)
            )
        norm = math.sqrt(transform[:, column] @ overlap @ transform[:, column])
        transform[:, column] /= norm
    transform.setflags(write=False)
    return transform


@lru_cache(maxsize=None)
def _cart2sph_unit_block(l):
    """
    Cartesian -> real-spherical transform for the builtin unit-normalized
    Cartesian AO convention.

    Rows follow `_shell(l)` ordering. Columns match the real-spherical AO
    ordering used by PySCF/libcint:
    - d:  xy, yz, z^2, xz, x2-y2
    - f: -3, -2, -1, 0, +1, +2, +3
    """
    if l == 0:
        return np.array([[1.0]], dtype=float)
    if l == 1:
        return np.eye(3, dtype=float)
    if l == 2:
        return np.array(
            [
                [0.0, 0.0, -0.5, 0.0, 0.86602540378443864676],
                [1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, -0.5, 0.0, -0.86602540378443864676],
                [0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0],
            ],
            dtype=float,
        )
    if l == 3:
        return np.array(
            [
                [0.0, 0.0, 0.0, 0.0, -0.61237243569579452455, 0.0, 0.79056941504209483299],
                [1.0606601717798212866, 0.0, -0.27386127875258305686, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, -0.67082039324993690892, 0.0, 0.86602540378443864676, 0.0],
                [0.0, 0.0, 0.0, 0.0, -0.27386127875258305686, 0.0, -1.0606601717798212866],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0954451150103322269, 0.0, 0.0],
                [-0.79056941504209483299, 0.0, -0.61237243569579452455, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, -0.67082039324993690892, 0.0, -0.86602540378443864676, 0.0],
                [0.0, 0.0, 1.0954451150103322269, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            ],
            dtype=float,
        )
    if l == 4:
        return np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.375, 0.0, -0.55901699437494742410, 0.0, 0.73950997288745200532],
                [1.1180339887498948482, 0.0, -0.42257712736425828875, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, -0.89642145700079522998, 0.0, 0.79056941504209483299, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.21957751641341996535, 0.0, 0.0, 0.0, -1.2990381056766579701],
                [0.0, 1.0606601717798212866, 0.0, -0.40089186286863657703, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, -0.87831006565367986142, 0.0, 0.98198050606196571570, 0.0, 0.0],
                [-1.1180339887498948482, 0.0, -0.42257712736425828875, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, -0.40089186286863657703, 0.0, -1.0606601717798212866, 0.0],
                [0.0, 0.0, 1.1338934190276816816, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.19522860933439363997, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.375, 0.0, 0.55901699437494742410, 0.0, 0.73950997288745200532],
                [0.0, -0.79056941504209483299, 0.0, -0.89642145700079522998, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, -0.87831006565367986142, 0.0, -0.98198050606196571570, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.19522860933439363997, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=float,
        )
    if 5 <= l <= _CPP_CARTESIAN_MAX_L:
        return _generated_cart2sph_unit_block(l)
    raise NotImplementedError(
        "Builtin spherical AO transform supports angular momenta "
        f"0 <= l <= {_CPP_CARTESIAN_MAX_L}, got l={l}."
    )



if __name__=='__main__':

    # kin_e = np.trace(dm.dot(k_int1e))
    # print("Kinetic energy (Hartree):", kin_e)

    import time

    # Define atomic symbols and coordinates (i.e., basis function centers)
    atoms = ["F", "F"]
    atcoords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    basis_dir = os.path.abspath(f'{pyqed.__file__}/../qchem/basis_set/')

    basis_dict = parse_gbs(basis_dir+'/6-31g.1.gbs')
    basis = make_contractions(basis_dict, atoms, atcoords, 'c')

    # print([g.exps for g in basis])

    print(len(basis))

    # # To obtain the total number of AOs we compute the cartesian components for each angular momentum
    # total_ao = 0
    # print(f"Number of generalized shells: {len(basis)}") # Output 6
    # for shell in basis:
    #     total_ao += shell.angmom_components_cart.shape[0]

    # print("Total number of AOs: ", total_ao) # output 10


    # myOrigin = [0.0, 0.0, 0.0]
    # myShell = (0,0,0) # p‐orbitals would be (1,0,0) or (0,1,0) or (0,0,1), etc.
    # myExps = [3.42525091, 0.62391373, 0.16885540]
    # myCoefs = [0.15432897, 0.53532814, 0.44463454]
    # a = ContractedGaussian(origin=myOrigin,shell=myShell,exps=myExps,coefs=myCoefs)


    # H2 = [0.0, 0.0, 1.0]
    # myShell = (0,0,0) # p‐orbitals would be (1,0,0) or (0,1,0) or (0,0,1), etc.
    # myExps = [3.42525091, 0.62391373, 0.16885540]
    # myCoefs = [0.15432897, 0.53532814, 0.44463454]
    # b = ContractedGaussian(origin=H2,shell=myShell,exps=myExps,coefs=myCoefs)

    # basis = [a, b]

    def ao_ints(basis, coords):
        nao = len(basis)
        natom, _ = coords.shape

        s = np.eye(nao)
        for i in range(nao):
            for j in range(i):
                s[i,j] = S(basis[i], basis[j])
                s[j,i] = s[i,j]

        t = np.zeros((nao, nao))
        for i in range(nao):
            for j in range(i+1):
                t[i,j] = T(basis[i], basis[j])
                if i != j: t[j,i] = t[i,j]

        v = np.zeros((nao,nao))
        for i in range(nao):
            for j in range(i+1):
                for C in range(natom):
                    v[i,j] -= point_charge(basis[i], basis[j], coords[C])
                if i != j: v[j,i] = v[i,j]

        eri = np.zeros((nao, nao, nao, nao))
        for p in range(nao):
            for q in range(p):
                for r in range(nao):
                    for s in range(r):
                        eri[p,q,r,s] = ERI(basis[p], basis[q], basis[r], basis[s])

        return s, t, v, eri

    # print(basis[0].exps, basis[0].coefs)
    print(atcoords[1])
    print(point_charge(basis[0], basis[0], atcoords[1]))

    start_time = time.time()
    ao_ints(basis, atcoords)
    end_time = time.time()

    print(end_time-start_time)

    # s,t, v, eri = ao_ints(basis, atcoords)
    # print(t)
    # point_charge(a, a, myOrigin))
    # print(v)

    # from pyqed.qchem import Molecule
    # mol = Molecule(atom = [
    # ['H' , (0. , 0. , 0)],
    # ['H' , (0. , 0. , 1.)], ], basis='631g')
    # mol.build()

    # print(mol._bas[0].)

    # mol.build()
    # print(mol.eri)
