"""Change of basis for spin-adapted full-CAS reference coefficients."""
from copy import copy

import numpy as np

# Shavitt steps 0, 1, 2, 3 denote empty, spin raising, lowering and paired.
_DELTA = (0, 1, -1, 0)
_M = (0, 1, -1, 0)


def _determinant_reference(mc):
    """Uncouple Shavitt paths at the stored spin projection, one orbital at a time.

    Each Clebsch–Gordan step maps a coupled prefix and an uncoupled suffix
    to the next mixed basis. Roots share the transform without constructing
    a determinant-by-CSF matrix. The input solver keeps its CSF representation.
    """
    if getattr(mc, "ci_basis", None) != "csf":
        return mc
    from pyqed.narg.qchem.su2_core import cg
    from pyqed.qchem.ci.fci import get_fci_string_basis
    from .casci import _reference_active_occupations

    n = mc.ncas
    na, nb = mc.nelecas_spin
    ms = na - nb
    spin = mc.multiplicity - 1
    if abs(ms) > spin or (spin-ms) % 2:
        raise ValueError("CSF determinant expansion requires a compatible spin projection")
    if n == 0:
        raise ValueError("CSF paths require at least one active orbital")
    paths = np.frombuffer(b"".join(mc.csf_paths), dtype=np.uint8).reshape(-1, n)
    amplitudes = np.asarray(mc.ci).T
    if amplitudes.ndim != 2 or len(amplitudes) != len(paths):
        raise ValueError("Expected one CSF coefficient per path and root")
    max_j = min(na + nb, 2*n - na - nb)
    weights = np.zeros((2, 2, max_j+1, 2*max_j+1))
    for step, delta in enumerate((1, -1)):
        for zidx, z in enumerate((1, -1)):
            for j in range(max_j+1):
                for m in range(-j, j+1, 2):
                    end_m = m+z
                    if abs(end_m) <= max_j:
                        weights[step, zidx, j, end_m+max_j] = cg(j, m, 1, z, j+delta, end_m)

    key_type = np.dtype(f"V{n}")
    for site in reversed(range(n)):
        step = paths[:, site]
        closed = (step == 0) | (step == 3)
        labels, terms = [paths[closed]], [amplitudes[closed]]
        singles = np.flatnonzero(~closed)
        if not singles.size:
            continue
        local = step[singles] - 1
        j = np.asarray(_DELTA, dtype=np.int8)[paths[singles, :site]].sum(axis=1)
        m = ms - np.asarray(_M, dtype=np.int8)[paths[singles, site+1:]].sum(axis=1)
        for zidx in range(2):
            weight = weights[local, zidx, j, m+max_j]
            keep = weight != 0
            source = singles[keep]
            rows = paths[source]
            rows[:, site] = zidx+1
            labels.append(rows)
            terms.append(amplitudes[source] * weight[keep, None])
        keys = np.concatenate(labels).view(key_type).ravel()
        order = np.argsort(keys, kind="stable")
        keys = keys[order]
        starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1])+1]
        paths = keys[starts].view(np.uint8).reshape(-1, n)
        amplitudes = np.add.reduceat(np.concatenate(terms)[order], starts, axis=0)

    binary = get_fci_string_basis(_reference_active_occupations((na, nb), n))
    alpha, beta = paths & 1, paths >> 1

    def addresses(strings, basis):
        keys = basis.view(key_type).ravel()
        order = np.argsort(keys)
        return order[np.searchsorted(keys[order], strings.view(key_type).ravel())]

    rows = addresses(alpha, binary.alpha_occ)*binary.nbeta + addresses(beta, binary.beta_occ)
    # Move each alpha creation operator to the left of all earlier betas.
    beta_parity = np.zeros(len(rows), dtype=np.int8)
    phase = np.ones(len(rows), dtype=np.int8)
    for a, b in zip(alpha.T, beta.T):
        phase *= 1 - 2*(a.astype(np.int8) & beta_parity)
        beta_parity ^= b.astype(np.int8)
    ci = np.zeros((amplitudes.shape[1], len(binary)), dtype=amplitudes.dtype)
    ci[:, rows] = amplitudes.T * phase
    view = copy(mc)
    view.binary, view.ci = binary, ci
    view.csf_paths = None
    view.solver_backend = "csf_expansion"
    view._property_operator_cache = {}
    return view
