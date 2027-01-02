#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Minimal libxc wrapper for restricted DFT functionals.

This module intentionally exposes only the small subset of functionality
needed by pyqed's native AO-based DFT layer.
"""

from ctypes import c_char_p, c_double, c_int, c_void_p, c_size_t, cdll
from functools import lru_cache
from ctypes.util import find_library
import os
from pathlib import Path

import numpy as np


def _range_hybrid(name, omega, short, long):
    return {'libxc_name': name, 'xctype': 'GGA', 'hyb': long,
            'range': (omega, short, long - short)}


_SUPPORTED_XC = {
    'm06': {'libxc_names': ('HYB_MGGA_X_M06', 'MGGA_C_M06'), 'xctype': 'MGGA', 'hyb': .27},
    'm06-2x': {'libxc_names': ('HYB_MGGA_X_M06_2X', 'MGGA_C_M06_2X'), 'xctype': 'MGGA', 'hyb': .54},
    **{name.lower(): {'libxc_names': (f'MGGA_X_{name}', f'MGGA_C_{name}'),
                      'xctype': 'MGGA', 'hyb': 0.}
       for name in ('TPSS', 'SCAN', 'R2SCAN')},
    'pz': {'libxc_names': ('LDA_X', 'LDA_C_PZ'), 'xctype': 'LDA', 'hyb': 0.0},
    'bp86': {'libxc_names': ('GGA_X_B88', 'GGA_C_P86'), 'xctype': 'GGA', 'hyb': 0.},
    'pw91': {'libxc_names': ('GGA_X_PW91', 'GGA_C_PW91'), 'xctype': 'GGA', 'hyb': 0.},
    'b3pw91': {'libxc_name': 'HYB_GGA_XC_B3PW91', 'xctype': 'GGA', 'hyb': .20},
    'cam-b3lyp': _range_hybrid('HYB_GGA_XC_CAM_B3LYP', .33, .19, .65),
    'wb97x': _range_hybrid('HYB_GGA_XC_WB97X', .30, .157706, 1.),
    'lc-wpbe': _range_hybrid('HYB_GGA_XC_LC_WPBE', .40, 0., 1.),
    'pbe0': {'libxc_name': 'HYB_GGA_XC_PBEH', 'xctype': 'GGA', 'hyb': 0.25},
    'pbe': {'libxc_names': ('GGA_X_PBE', 'GGA_C_PBE'), 'xctype': 'GGA', 'hyb': 0.},
    'blyp': {'libxc_names': ('GGA_X_B88', 'GGA_C_LYP'), 'xctype': 'GGA', 'hyb': 0.},
    'b3lyp': {'libxc_name': 'HYB_GGA_XC_B3LYP', 'xctype': 'GGA', 'hyb': 0.20},
    'b3lyp5': {'libxc_name': 'HYB_GGA_XC_B3LYP5', 'xctype': 'GGA', 'hyb': 0.20},
}

_ALIASES = {
    'b3-lyp': 'b3lyp', 'b3lypg': 'b3lyp',
    'gga_xc_pbe': 'pbe', 'gga_xc_blyp': 'blyp', 'pbe1pbe': 'pbe0', 'camb3lyp': 'cam-b3lyp',
    'm062x': 'm06-2x', 'ωb97x': 'wb97x', 'lc-ωpbe': 'lc-wpbe', 'lcwpbe': 'lc-wpbe',
    **{info['libxc_name'].lower(): name for name, info in _SUPPORTED_XC.items()
       if 'libxc_name' in info},
}
_SUPPORTED_XC.update({alias: _SUPPORTED_XC[name] for alias, name in _ALIASES.items()})

LIBXC_NAMES = frozenset(_SUPPORTED_XC)
B3LYP_NAMES = frozenset(name for name in LIBXC_NAMES
                       if _ALIASES.get(name, name) in ('b3lyp', 'b3lyp5'))
CAM_B3LYP_NAMES = frozenset(name for name in LIBXC_NAMES
                           if _ALIASES.get(name, name) == 'cam-b3lyp')
RANGE_PARAMETERS = {name: info['range'] for name, info in _SUPPORTED_XC.items() if 'range' in info}


def _find_libxc_backend():
    """Locate standalone Libxc, optionally selected by PYQED_LIBXC_LIBRARY."""
    explicit = os.environ.get('PYQED_LIBXC_LIBRARY')
    if explicit:
        return explicit
    library = find_library('xc')
    if library:
        return library
    for root in ('/opt/homebrew/lib', '/usr/local/lib', '/usr/lib'):
        for name in ('libxc.dylib', 'libxc.so'):
            path = Path(root)/name
            if path.is_file():
                return str(path)
    raise OSError('Standalone Libxc not found; install libxc or set PYQED_LIBXC_LIBRARY.')


class _LibXC:
    """Exchange and correlation through the public Libxc C API."""
    def __init__(self):
        self._lib = cdll.LoadLibrary(str(_find_libxc_backend()))
        signatures = {
            'xc_func_get_info': ([c_void_p], c_void_p),
            'xc_func_info_get_flags': ([c_void_p], c_int),
            'xc_func_alloc': ([], c_void_p),
            'xc_func_init': ([c_void_p, c_int, c_int], c_int),
            'xc_func_end': ([c_void_p], None),
            'xc_func_free': ([c_void_p], None),
            'xc_functional_get_number': ([c_char_p], c_int),
            'xc_lda_exc_vxc': ([c_void_p, c_size_t]+[c_void_p]*3, None),
            'xc_lda_fxc': ([c_void_p, c_size_t]+[c_void_p]*2, None),
            'xc_gga_exc_vxc': ([c_void_p, c_size_t]+[c_void_p]*5, None),
            'xc_gga_fxc': ([c_void_p, c_size_t]+[c_void_p]*5, None),
            'xc_gga_kxc': ([c_void_p, c_size_t]+[c_void_p]*6, None),
            'xc_mgga_exc_vxc': ([c_void_p, c_size_t]+[c_void_p]*9, None),
        }
        for name, (args, result) in signatures.items():
            function = getattr(self._lib, name)
            function.argtypes, function.restype = args, result

    def functional_number(self, name):
        return int(self._lib.xc_functional_get_number(name.encode()))

    def init_functional(self, numbers):
        handles = []
        try:
            for number in numbers:
                handle = self._lib.xc_func_alloc()
                if not handle:
                    raise MemoryError('Libxc allocation failed')
                if self._lib.xc_func_init(handle, int(number), 1) != 0:
                    self._lib.xc_func_free(handle)
                    raise ValueError(f'Libxc initialization failed: {number}')
                handles.append(handle)
        except Exception:
            self.end_functional(handles)
            raise
        return tuple(handles)

    def end_functional(self, handles):
        for handle in handles:
            self._lib.xc_func_end(handle)
            self._lib.xc_func_free(handle)

    def eval_xc(self, handles, facs, rho, nvar, deriv=1):
        if deriv not in (1, 2, 3) or nvar not in (1, 4) or (deriv == 3 and nvar != 4):
            raise ValueError('Require LDA order <= 2 or GGA order <= 3')
        rho = np.ascontiguousarray(rho, dtype=np.float64).reshape(nvar, -1)
        n = rho.shape[1]
        rows = (2 if nvar == 1 else 3) if deriv == 1 else (3 if nvar == 1 else 6)
        if deriv == 3:
            rows = 10
        result = np.zeros((rows, n))
        sigma = np.ascontiguousarray(np.sum(rho[1:]**2, axis=0))
        ptr = lambda array: array.ctypes.data_as(c_void_p)
        for handle, factor in zip(handles, facs):
            out = np.zeros_like(result)
            if nvar == 1:
                self._lib.xc_lda_exc_vxc(handle, n, ptr(rho[0]), ptr(out[0]), ptr(out[1]))
                if deriv == 2:
                    self._lib.xc_lda_fxc(handle, n, ptr(rho[0]), ptr(out[2]))
            else:
                args = (handle, n, ptr(rho[0]), ptr(sigma))
                self._lib.xc_gga_exc_vxc(*args, *(ptr(row) for row in out[:3]))
                if deriv >= 2:
                    self._lib.xc_gga_fxc(*args, *(ptr(row) for row in out[3:6]))
                if deriv == 3:
                    self._lib.xc_gga_kxc(*args, *(ptr(row) for row in out[6:10]))
            result += factor*out
        return result


_LIBXC = None


def _get_libxc():
    global _LIBXC
    if _LIBXC is None:
        _LIBXC = _LibXC()
    return _LIBXC


class RestrictedLibXCFunctional:
    """
    Cached restricted-spin libxc functional handle.
    """

    def __init__(self, xc):
        self.name = xc.lower()
        if self.name not in _SUPPORTED_XC:
            raise ValueError(f"Unsupported libxc functional '{xc}'.")

        info = _SUPPORTED_XC[self.name]
        libxc_names = info.get('libxc_names')
        if libxc_names is None:
            libxc_names = (info['libxc_name'],)
        libxc = _get_libxc()
        self._libxc = libxc
        numbers = tuple(libxc.functional_number(name) for name in libxc_names)
        if any(number < 0 for number in numbers):
            raise ValueError(f"Unsupported libxc functional '{xc}'.")

        self.handle = libxc.init_functional(numbers)
        if self.handle is None:
            raise ValueError(f"Failed to initialize libxc functional '{xc}'.")

        self.xctype = info['xctype']
        self.nvar = {'LDA': 1, 'GGA': 4, 'MGGA': 5}[self.xctype]
        self.hyb = info['hyb']
        self.facs = (1.0,) * len(numbers)
        self._pbe_derivatives_validated = 0

    def eval(self, rho, grad_rho=None, *, tau=None):
        """
        Evaluate ``exc`` and first derivatives for a restricted density.
        """
        rho = np.asarray(rho, dtype=float)
        if self.xctype == 'LDA':
            out = self._libxc.eval_xc(self.handle, self.facs, rho, nvar=1, deriv=1)
            return out[0], out[1]

        if grad_rho is None:
            raise ValueError("GGA functionals require density gradients.")
        grad_rho = np.asarray(grad_rho, dtype=float)
        if grad_rho.shape[0] != 3:
            raise ValueError("grad_rho must have shape (3, ngrids).")

        if self.xctype == 'MGGA':
            if rho.ndim != 1 or grad_rho.shape != (3, rho.size) or np.shape(tau) != rho.shape:
                raise ValueError(f'{self.name} requires rho, its gradient, and kinetic energy density tau.')
            inputs = np.ascontiguousarray([rho, np.sum(grad_rho**2, axis=0),
                                           np.zeros_like(rho), tau], dtype=float)
            result = np.zeros((5, rho.size))
            for handle in self.handle:
                out = np.zeros_like(result)
                self._libxc._lib.xc_mgga_exc_vxc(
                    handle, rho.size, *(a.ctypes.data_as(c_void_p) for a in (*inputs, *out)))
                result += out
            if np.any(result[3]):
                raise NotImplementedError('Laplacian dependence is not supported')
            return result[0], result[1], result[2], result[4]

        out = self._libxc.eval_xc(
            self.handle,
            self.facs,
            np.vstack((rho, grad_rho)),
            nvar=4,
            deriv=1,
        )
        return out[0], out[1], out[2]

    def eval_second(self, rho, grad_rho=None):
        """Return exc and derivatives through fxc, omitting sigma terms for LDA."""
        if self.xctype == 'MGGA':
            raise NotImplementedError(f'{self.name} response is not implemented')
        if self.xctype == 'LDA':
            return self._libxc.eval_xc(self.handle, self.facs, rho, nvar=1, deriv=2)
        if grad_rho is None:
            raise ValueError("GGA functionals require density gradients.")
        self._validate_pbe_derivatives(2)
        return self._libxc.eval_xc(self.handle, self.facs,
            np.vstack((rho, grad_rho)), nvar=4, deriv=2)

    def eval_third(self, rho, grad_rho):
        """GGA derivatives through kxc in Libxc order.

        Adds rho-rho-rho, rho-rho-sigma, rho-sigma-sigma, sigma-sigma-sigma
        to eval_second. Uses the public xc_gga_kxc API, with no numerical
        differentiation: https://libxc.gitlab.io/manual/libxc-5.1.x/.
        """
        if self.xctype != 'GGA':
            raise NotImplementedError("Third derivatives require a GGA functional here.")
        for handle in self.handle:
            lib = self._libxc._lib
            if not lib.xc_func_info_get_flags(lib.xc_func_get_info(handle)) & (1 << 3):
                raise RuntimeError(f"Libxc lacks third derivatives (kxc) for {self.name}.")
        self._validate_pbe_derivatives(3)
        return self._libxc.eval_xc(self.handle, self.facs,
            np.vstack((rho, grad_rho)), nvar=4, deriv=3)

    def _validate_pbe_derivatives(self, order):
        """Reject cancellation-prone builds at the analytic zero-gradient limit.

        PBE (doi:10.1103/PhysRevLett.77.3865) is smooth in sigma at positive
        density. Some Libxc builds lose this limit in fxc/kxc. This cached
        backend check changes neither the input density nor its derivatives;
        there is no clipping, numerical derivative, or replacement functional.
        """
        if self.name not in ('pbe', 'gga_xc_pbe') or self._pbe_derivatives_validated >= order:
            return
        probe = np.zeros((4, 4))
        probe[0] = .005
        probe[1] = np.sqrt([0., 1e-28, 1e-24, 1e-20])
        values = self._libxc.eval_xc(self.handle, self.facs, probe, nvar=4, deriv=order)
        error = np.max(abs(values-values[:, :1])/np.maximum(1., abs(values[:, :1])))
        if not np.isfinite(values).all() or error > 1e-6:
            raise RuntimeError(
                'Selected Libxc build fails PBE zero-gradient fxc/kxc continuity. '
                'Select a validated library with PYQED_LIBXC_LIBRARY; '
                'no derivative fallback is used.')
        self._pbe_derivatives_validated = order

    def __del__(self):
        handle = getattr(self, 'handle', None)
        libxc = getattr(self, '_libxc', None)
        if handle is not None and libxc is not None:
            libxc.end_functional(handle)


@lru_cache(maxsize=16)
def get_restricted_functional(xc):
    return RestrictedLibXCFunctional(xc)


def has_libxc_backend():
    try:
        _get_libxc()
        return True
    except OSError:
        return False
