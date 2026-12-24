"""Analytic response of fixed-rank reference-projected RHF active spaces.

Reference-MO adaptation of AVAS, Sayfutyarova et al., JCTC 13, 4063 (2017),
doi:10.1021/acs.jctc.7b00128. Differentiates the polar projection, including
Lowdin AO metrics, rather than assuming orbital stationarity. Requires fixed
AO ordering, positive overlap, and constant full projection rank. Complement
orbitals use a smooth local gauge; their subspaces equal the SVD complements.
"""
import numpy as np
from scipy.linalg import solve_sylvester


def _constant(value, n):
    value = np.asarray(value)
    return value, np.zeros((n, *value.shape)), np.zeros((n, n, *value.shape))


def _transpose(a):
    return tuple(x.swapaxes(-1, -2).conj() for x in a)


def _product(a, b):
    v = a[0] @ b[0]
    d = a[1] @ b[0] + a[0] @ b[1]
    dd = (a[2] @ b[0] + a[0] @ b[2]
          + a[1][:, None] @ b[1][None, :] + a[1][None, :] @ b[1][:, None])
    return v, d, dd


def _sqrt(a):
    w, u = np.linalg.eigh(a[0])
    if np.any(w < 1e-12):
        raise ValueError('Projected orbital metric is singular')
    v = (u * np.sqrt(w)) @ u.T.conj()
    d = np.array([solve_sylvester(v, v, x) for x in a[1]])
    dd = np.empty_like(a[2])
    for i in range(len(d)):
        for j in range(len(d)):
            dd[i, j] = solve_sylvester(v, v, a[2][i, j]-d[i]@d[j]-d[j]@d[i])
    return v, d, dd


def _inverse(a):
    v = np.linalg.inv(a[0])
    d = -v @ a[1] @ v
    dd = (-v @ a[2] @ v + v @ a[1][:, None] @ v @ a[1][None, :] @ v
          + v @ a[1][None, :] @ v @ a[1][:, None] @ v)
    return v, d, dd


def _orthonormalize(x, s):
    if x[0].shape[-1] == 0:
        return x
    return _product(x, _inverse(_sqrt(_product(_product(_transpose(x), s), x))))


def projected_orbital_response(canonical, response, response2, overlap, overlap1,
                              overlap2, reference_coeff, reference_overlap,
                              coeff, ncore, ncas, nelecas, *, align_active=False,
                              alignment_target=None, orbital_order=None):
    """Return first/second coefficient responses in the base CAS MO frame.

    Inputs are canonical coefficient responses C'=C U and C''=C U2, and
    Cartesian-direction overlap derivatives. With align_active, also
    differentiate EC's final polar alignment across the entire active block.
    Optional alignment_target supplies the physical AO-to-reference-active
    overlap and its first and second derivatives for this last rotation.
    """
    n = len(response)
    if response2 is None:
        response2 = np.zeros((n, n, *response.shape[1:]))
        overlap2 = np.zeros((n, n, *overlap.shape))
    s = overlap, overlap1, overlap2
    c = canonical, canonical @ response, canonical @ response2
    target = _sqrt(_constant(reference_overlap, n))[0] @ reference_coeff
    root_s = _sqrt(s)
    nocc = ncore + nelecas // 2
    # Project occupied and virtual columns in their original RHF groups.
    selection_ids = ncore + np.arange(ncas)
    if orbital_order is not None:
        selection_ids = selection_ids[np.argsort(orbital_order)]
    split = nocc - ncore
    active, complements = [], []
    for block, selection, complement in (
        (slice(0, nocc), selection_ids[:split], slice(0, ncore)),
        (slice(nocc, None), selection_ids[split:], slice(ncore+ncas, None))):
        space = tuple(x[..., block] for x in c)
        projector = _product(space, _transpose(space))
        x = _product(_product(projector, root_s), _constant(target[:, selection], n))
        a = _orthonormalize(x, s)
        active.append(a)
        p = tuple(x-y for x, y in zip(projector, _product(a, _transpose(a))))
        y = _product(_product(p, s), _constant(coeff[:, complement], n))
        complements.append(_orthonormalize(y, s))
    if orbital_order is not None:
        active = [tuple(np.concatenate(parts, axis=-1)[..., orbital_order] for parts in zip(*active))]
    if align_active:
        a = tuple(np.concatenate(parts, axis=-1) for parts in zip(*active))
        if alignment_target is None:
            labels = _constant(target[:, ncore:ncore+ncas], n)
            alignment_target = _product(root_s, labels)
        b = _product(_transpose(a), alignment_target)
        polar = _product(b, _inverse(_sqrt(_product(_transpose(b), b))))
        active = [_product(a, polar)]
    ordered = (complements[0], *active, complements[1])
    values = [np.concatenate([x[k] for x in ordered], axis=-1) for k in range(3)]
    if not np.allclose(values[0], coeff, atol=1e-7, rtol=1e-7):
        raise ValueError('Base orbitals do not match the reference projection')
    dual = coeff.conj().T @ overlap
    return dual @ values[1], dual @ values[2]
