"""AO-to-MO transformations of molecular electron-repulsion integrals."""

from pyqed.parallel import resolve_workers

import numpy as np
from concurrent.futures import ThreadPoolExecutor
from numbers import Integral
import warnings

try:
    from . import _ao2mo
except ImportError:
    _ao2mo = None


def _compiled_blas_kernel(name, *, warn=True):
    kernel = None if _ao2mo is None else getattr(_ao2mo, name, None)
    if _ao2mo is not None and getattr(_ao2mo, 'has_blas', False) and callable(kernel):
        return kernel
    if not warn:
        return None
    reason = ('extension could not be loaded' if _ao2mo is None else
              'build has no compiled BLAS support' if not getattr(_ao2mo, 'has_blas', False) else
              f'build is missing {name}')
    warnings.warn(
        f'AO-to-MO compiled BLAS kernel {name} is unavailable ({reason}); '
        'using the NumPy fallback. Install or rebuild PyQED with '
        'compiled BLAS support to enable acceleration.',
        RuntimeWarning, stacklevel=3,
    )
    return None


def _transform_dense_general(eri, coefficients):
    """Four one-index products for complex or unequal orbital spaces."""
    left, right, left2, right2 = coefficients
    nao = left.shape[0]
    tmp = eri @ right2
    tmp = left2.conj().T @ tmp
    tmp = left.conj().T @ tmp.reshape(nao, -1)
    return (right.T @ tmp.reshape(left.shape[1], nao, left2.shape[1]*right2.shape[1])).reshape(
        left.shape[1], right.shape[1], left2.shape[1], right2.shape[1])


def ao2mo_dense(eri, mo_coeff):
    """Return dense chemists' MO ERIs for one coefficient matrix.

    Real AO ERIs must have eightfold permutation symmetry. The real compiled
    path transforms independent AO and MO pairs in two half transformations,
    each using two matrix products. This is an exact change of basis without
    screening or truncation. Complex inputs use four full one-index products,
    conjugating the first and third orbital coefficients.
    Real inputs use the shared pair-half fallback with a ``RuntimeWarning``
    if the compiled BLAS kernel is unavailable.
    """
    eri, c = np.asarray(eri), np.asarray(mo_coeff)
    if c.ndim != 2 or eri.shape != (c.shape[0],) * 4:
        raise ValueError("Expected dense (nao,nao,nao,nao) ERIs and (nao,nmo) coefficients.")
    nao, nmo = c.shape
    if nmo == 0:
        return np.empty((0,) * 4, dtype=np.result_type(eri, c))
    if not np.iscomplexobj(eri) and not np.iscomplexobj(c):
        kernel = _compiled_blas_kernel('dense_pair_transform')
        if kernel is not None:
            return kernel(eri, c)
        return _transform_pairs(eri, c, kernel=None, workers=1)
    return _transform_dense_general(eri, (c,c,c,c))


def ao2mo_packed(eri_s8, mo_coeff, *, workers=None):
    """Transform real s8 AO integrals using two independent-pair halves.

    Reuses the compiled packed half-transform when available; otherwise uses
    bounded batches of one-index matrix products. This is an exact change of
    basis, without fitting or screening. AO integrals remain packed, while the
    pair intermediates and returned MO tensor are in memory. This dense-output
    API is for existing CASSCF/general callers, not production molecular CC.
    With compiled BLAS, workers partition independent rows in sufficiently
    large spaces; keep BLAS at one thread per worker.
    Missing compiled BLAS support emits a ``RuntimeWarning`` before fallback.
    """
    workers = resolve_workers(workers)
    source, c = np.asarray(eri_s8), np.asarray(mo_coeff)
    if isinstance(workers, bool) or not isinstance(workers, Integral) or workers < 1:
        raise ValueError('workers must be a positive integer.')
    if c.ndim != 2 or np.iscomplexobj(c) or np.iscomplexobj(source):
        raise ValueError('Expected real s8 integrals and real (nao,nmo) coefficients.')
    nao,nmo = c.shape
    ap = nao*(nao+1)//2
    if nao < 1 or source.shape != (ap*(ap+1)//2,):
        raise ValueError('s8 integral shape is inconsistent with the coefficients.')
    if nmo == 0:
        return np.empty((0,)*4,dtype=np.float64)
    kernel = _compiled_blas_kernel('packed_half_transform')
    return _transform_pairs(source,c,kernel=kernel,workers=workers)


def _transform_pair_rows(data, left, right, start, stop, kernel):
    """Transform a block of symmetric AO matrices from s8, s4 or RI rows.

    A missing right coefficient requests the real lower triangle. Otherwise
    return rectangular pairs, contracting the narrower orbital space first.
    """
    nao, nl = left.shape
    if data.ndim == 2:
        # Slice before a possible contiguous copy in the compiled kernel.
        data = data[start:stop]
        start, stop = 0, len(data)
    if kernel is not None:
        if right is None:
            return kernel(data, left, start, stop)
        nr = right.shape[1]
        if nl < nr:
            return kernel(data, right, start, stop, left).reshape(stop-start, nr, nl).swapaxes(1, 2)
        return kernel(data, left, start, stop, right).reshape(stop-start, nl, nr)
    from .basis import _packed_pair_pair_indices, _pair_factors_to_full

    if data.ndim == 1:
        rows = np.arange(start, stop)[:, None]
        data = data[_packed_pair_pair_indices(rows, np.arange(nao*(nao+1)//2))]
    if data.ndim == 2:
        matrices = _pair_factors_to_full(data, nao)
    elif data.ndim == 3:
        matrices = data[start:stop]
    else:
        i, j = np.tril_indices(nao)
        matrices = data[i[start:stop], j[start:stop]]
    if right is None:
        i, j = np.tril_indices(nl)
        return (left.T @ (matrices @ left))[:, i, j]
    if nl < right.shape[1]:
        return (left.conj().T @ matrices) @ right
    return left.conj().T @ (matrices @ right)


def _transform_pairs(source, c, *, kernel, workers, right=None):
    """Shared pair-half engine, including the real dense/packed fallback."""
    nao, nmo = c.shape
    ap = nao * (nao + 1) // 2
    mp = nmo * (nmo + 1) // 2 if right is None else nmo * right.shape[1]
    source, c = np.ascontiguousarray(source, dtype=float), np.ascontiguousarray(
        c, dtype=float
    )
    from .basis import _ao_pair_index_matrix

    def transform_rows(data, start, stop):
        return _transform_pair_rows(data, c, right, start, stop, kernel).reshape(stop-start, mp)

    count = (
        1
        if nao < 40 or kernel is None
        else min(int(workers), max(1, min(ap, mp) // 64))
    )
    pool = ThreadPoolExecutor(max_workers=count) if count > 1 else None
    try:

        def half(data, nrows):
            result = np.empty((nrows, mp))
            batch = (
                max(16, (nrows + count * 4 - 1) // (count * 4))
                if kernel is not None
                else 32
            )
            if pool is None:
                for start in range(0, nrows, batch):
                    stop = min(nrows, start + batch)
                    result[start:stop] = transform_rows(data, start, stop)
            else:
                intervals = [
                    (start, min(nrows, start + batch))
                    for start in range(0, nrows, batch)
                ]
                futures = [
                    pool.submit(transform_rows, data, start, stop)
                    for start, stop in intervals
                ]
                for (start, stop), future in zip(intervals, futures):
                    result[start:stop] = future.result()
            return result

        first = half(source, ap)
        rows = np.ascontiguousarray(first.T)
        del first
        pairs = half(rows, mp)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    if right is not None:
        return pairs.reshape(nmo, right.shape[1], nmo, right.shape[1])
    ids = _ao_pair_index_matrix(nmo)
    return pairs[ids[:, :, None, None], ids[None, None, :, :]]


def ao2mo_excitation(eri_s8, mo_coeff, noccupied, *, workers=None):
    """Exact (p i|q j) integrals, with i,j in inactive plus active orbitals.

    Reuses the packed half-transform with rectangular target pairs. No AO
    tensor is expanded and no three-/four-virtual integrals are formed.
    This supplies H|reference> for CAS and RAS; it is not the complete MO ERI.
    """
    c, source = np.asarray(mo_coeff), np.asarray(eri_s8)
    if c.ndim != 2 or np.iscomplexobj(c) or np.iscomplexobj(source):
        raise ValueError("Expected real coefficients and packed real integrals.")
    if (
        isinstance(noccupied, bool)
        or not isinstance(noccupied, Integral)
        or not 0 < noccupied <= c.shape[1]
    ):
        raise ValueError("noccupied must select a nonempty prefix of the MO space.")
    ap = c.shape[0] * (c.shape[0] + 1) // 2
    if source.shape != (ap * (ap + 1) // 2,):
        raise ValueError("s8 integral shape is inconsistent with the coefficients.")
    return _transform_pairs(
        source,
        c,
        kernel=_compiled_blas_kernel("packed_half_transform"),
        workers=resolve_workers(workers),
        right=np.ascontiguousarray(c[:, :noccupied], dtype=float),
    )
