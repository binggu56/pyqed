"""Shared matrix products for CPU response contractions."""
from pathlib import Path
import sys

import numpy as np

_UNLOADED = object()
_multiply = _UNLOADED if sys.platform == 'darwin' else None
build_error = None


def _load_product():
    try:
        from ._matrix_product import multiply
        return multiply, None
    except ModuleNotFoundError as error:
        if error.name != "pyqed.linalg._matrix_product":
            raise
        from ._extension import load_extension
        root = Path(__file__).parent
        kernel, reason = load_extension('pyqed.linalg._matrix_product',
            root/'matrix_product.cpp', [root/'matrix_product.hpp'])
        return getattr(kernel, 'multiply', None), reason


def has_real_product():
    """Load the optional macOS float64 product once, when first needed."""
    global _multiply, build_error
    if _multiply is _UNLOADED:
        _multiply, build_error = _load_product()
    return _multiply is not None


def matmul(a, b, out=None):
    """Use Accelerate for large float64 products on macOS, NumPy otherwise."""
    a, b = np.asarray(a), np.asarray(b)
    if (_multiply is None or a.ndim != 2 or b.ndim != 2
            or a.dtype != np.float64 or b.dtype != np.float64
            or a.shape[1] != b.shape[0] or a.size * b.shape[1] < 32768
            or not a.flags.aligned or not b.flags.aligned):
        return np.matmul(a, b, out=out)
    if _multiply is _UNLOADED and not has_real_product():
        return np.matmul(a, b, out=out)
    shape = (a.shape[0], b.shape[1])
    if out is None:
        out = np.empty(shape, dtype=np.float64)
    elif (not isinstance(out, np.ndarray) or out.shape != shape
          or out.dtype != np.float64 or not out.flags.aligned
          or out.strides[1] != 8 or out.strides[0] < 8 * shape[1]
          or np.may_share_memory(a, out) or np.may_share_memory(b, out)):
        return np.matmul(a, b, out=out)
    _multiply(a, b, out)
    return out
