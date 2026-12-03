"""Exact cross-orbital overlaps of restricted singlet single excitations."""

import numpy as np
from scipy.linalg import det, lu_factor, lu_solve


def singlet_singles_overlap(s, x, y, *, occupied_bra, occupied_ket,
                           transitions_bra=None, transitions_ket=None,
                           include_ground=False):
    """Contract normalized singlet-CIS configuration overlaps with state columns.

    ``s`` is the spatial MO cross overlap (bra conjugation already included).
    ``x`` and ``y`` are transition-by-state arrays. Occupied orbital indices
    include frozen orbitals. Optional transition tables have rows ``(slot, a)``:
    replace occupied *slot* by absolute virtual MO index ``a`` without sorting.
    By default all occupied-to-unoccupied transitions are used, occupied first.
    ``include_ground`` prepends the closed-shell reference on both sides.

    Exact adaptation of Lowdin, Phys. Rev. 97, 1474 (1955),
    doi:10.1103/PhysRev.97.1474, using the matrix determinant lemma and Schur
    complement to contract row/column replacements. Inspired by Lee et al.,
    JCTC 15, 882-891 (2019), doi:10.1021/acs.jctc.8b01049; this is neither
    their spin-flip factorization nor their truncated Leibniz approximation.
    Restricted closed-shell singlet singles only; amplitudes are not normalized
    here. No near-geometry, orbital-alignment, or reference-overlap division
    approximation is made. Poorly conditioned occupied blocks use streamed
    direct determinants. Full response X/Y metrics remain pseudo-overlaps.
    """
    s = np.asarray(s)
    x, y = np.asarray(x), np.asarray(y)
    if s.ndim != 2 or x.ndim != 2 or y.ndim != 2:
        raise ValueError('Overlap and state columns must be two-dimensional.')
    ob, ok = np.asarray(occupied_bra, dtype=int), np.asarray(occupied_ket, dtype=int)
    for occ, size in ((ob, s.shape[0]), (ok, s.shape[1])):
        if (occ.ndim != 1 or len(np.unique(occ)) != len(occ)
                or np.any(occ < 0) or np.any(occ >= size)):
            raise ValueError('Invalid occupied orbital indices.')
    if len(ob) != len(ok):
        raise ValueError('Singlet overlaps require the same electron count.')

    def transitions(table, occ, size, columns):
        virtual = np.setdiff1d(np.arange(size), occ)
        if table is None:
            table = np.array([(i, a) for i in range(len(occ)) for a in virtual], dtype=int)
        table = np.asarray(table, dtype=int)
        if table.size == 0:
            table = table.reshape(0, 2)
        if table.ndim != 2 or table.shape[1] != 2:
            raise ValueError('Singles transition tables must have shape (ntransitions, 2).')
        if (len(table) != len(columns) or np.any(table[:, 0] < 0)
                or np.any(table[:, 0] >= len(occ))
                or np.any(~np.isin(table[:, 1], virtual))):
            raise ValueError('Invalid singles transition table or amplitude dimensions.')
        virtual = np.unique(table[:, 1])
        return table, virtual

    tb, vb = transitions(transitions_bra, ob, s.shape[0], x)
    tk, vk = transitions(transitions_ket, ok, s.shape[1], y)
    dtype = np.result_type(s, x, y, float)
    a = np.asarray(s[np.ix_(ob, ok)], dtype=dtype)
    # Avoid cancellation between large inverse factors near a singular block.
    if len(ob) and np.linalg.cond(a) > 1.e6:
        return _determinant_contraction(s, ob, ok, tb, tk, x, y, include_ground)
    if len(ob):
        lu, pivots = lu_factor(a)
        h = lu_solve((lu, pivots), np.eye(len(ob), dtype=dtype))
        determinant = np.prod(np.diag(lu)) * (-1)**np.count_nonzero(pivots != np.arange(len(ob)))
    else:
        h, determinant = a.copy(), 1.
    # A well-conditioned block can still have a determinant whose square
    # underflows; multiplying inverse factors afterward cannot recover it.
    if abs(determinant) < np.sqrt(np.finfo(float).tiny):
        return _determinant_contraction(s, ob, ok, tb, tk, x, y, include_ground)
    u = s[np.ix_(vb, ok)] @ h
    v = h @ s[np.ix_(ob, vk)]
    w = s[np.ix_(vb, vk)] - u @ s[np.ix_(ob, vk)]
    xb = np.zeros((len(ob), len(vb), x.shape[1]), dtype=dtype)
    yk = np.zeros((len(ok), len(vk), y.shape[1]), dtype=dtype)
    np.add.at(xb, (tb[:, 0], np.searchsorted(vb, tb[:, 1])), x)
    np.add.at(yk, (tk[:, 0], np.searchsorted(vk, tk[:, 1])), y)
    left = np.einsum('iax,ai->x', xb.conj(), u)
    right = np.einsum('jby,jb->y', yk, v)
    transported = np.einsum('ji,jby->iby', h, yk, optimize=True)
    transported = np.einsum('iby,ab->iay', transported, w, optimize=True)
    # Same-spin replacements give h_ji*w_ab + u_ai*v_jb; opposite-spin
    # replacements contribute a second u_ai*v_jb term.
    excited = determinant**2 * (
        np.einsum('iax,iay->xy', xb.conj(), transported, optimize=True)
        + 2 * np.outer(left, right))
    if not include_ground:
        return excited
    out = np.empty((x.shape[1]+1, y.shape[1]+1), dtype=dtype)
    out[0, 0] = determinant**2
    out[0, 1:] = np.sqrt(2) * determinant**2 * right
    out[1:, 0] = np.sqrt(2) * determinant**2 * left
    out[1:, 1:] = excited
    return out


def _determinant_contraction(s, ob, ok, tb, tk, x, y, include_ground):
    """Stream Lowdin minors when the occupied inverse would be unstable."""
    def excitations(occ, table):
        out = np.tile(occ, (len(table), 1))
        out[np.arange(len(table)), table[:, 0]] = table[:, 1]
        return out

    eb, ek = excitations(ob, tb), excitations(ok, tk)
    def minor(i, j):
        return det(s[np.ix_(i, j)])
    reference = minor(ob, ok)
    left = np.array([minor(i, ok) for i in eb])
    right = np.array([minor(ob, j) for j in ek])
    offset = int(include_ground)
    out = np.zeros((x.shape[1]+offset, y.shape[1]+offset),
                   dtype=np.result_type(s, x, y, float))
    for p, i in enumerate(eb):
        row = reference * np.array([minor(i, j) for j in ek]) + left[p]*right
        out[offset:, offset:] += np.outer(x[p].conj(), row @ y)
    if include_ground:
        out[0, 0] = reference**2
        out[0, 1:] = np.sqrt(2)*reference*(right @ y)
        out[1:, 0] = np.sqrt(2)*reference*(x.conj().T @ left)
    return out
