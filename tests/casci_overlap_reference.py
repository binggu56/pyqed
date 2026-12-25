"""Validation-only former dense SVD/string-space CASCI overlap implementation.

Production CASCI biorthogonal overlaps use Malmqvist CI replacements. This
reference intentionally materializes string transforms and solves in string
space; it is restricted to matching product-ordered complete CAS bases.
"""
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from opt_einsum import contract
from pyqed.qchem.mcscf.casci import (
    _occupation_lists, _string_transform_matrix, _basis_spin_strings,
    _as_state_ci_matrix, _prepare_biorthogonal_overlap, mo_overlap,
)

def _string_singular_weights(sigma, occ_strings):
    """Diagonal singular-value weights in the determinant/string representation."""
    occ_lists = _occupation_lists(occ_strings)
    if len(occ_lists) == 0:
        return np.empty((0,), dtype=sigma.dtype)
    out = np.empty((len(occ_lists),), dtype=sigma.dtype)
    for i, occ in enumerate(occ_lists):
        out[i] = np.prod(sigma[occ]) if len(occ) > 0 else 1.0
    return out


def _reconstruct_string_overlap_from_svd(u, sigma, right_vh, occ_strings, dtype):
    """Exact determinant-space reconstruction from the orbital-space SVD.

    For a fixed-electron string basis built from all combinations of occupied
    orbitals in a given one-particle space, Cauchy-Binet gives

    ``W(S) = W(U) @ diag(w(sigma)) @ W(Vh)``

    where ``S = U diag(sigma) Vh`` and ``W`` denotes the induced transform in
    determinant/string space. The right factor must be passed in ``Vh``
    orientation; using ``V`` instead gives the wrong determinant-space map.
    """
    left = _string_transform_matrix(u, occ_strings, dtype)
    right = _string_transform_matrix(right_vh, occ_strings, dtype)
    weights = np.diag(_string_singular_weights(sigma, occ_strings))
    return left @ weights @ right


def _transform_ci_tensors_to_biorthogonal_basis(ci_tensors, alpha_transform, beta_transform):
    """Apply exact inverse transforms with one factorization per spin space.

    All roots share the factorizations. Identical alpha/beta transforms share
    a factorization too. Transposes here are ordinary, not Hermitian.
    """
    states, na, nb = ci_tensors.shape
    alpha_lu = lu_factor(alpha_transform)
    beta_lu = alpha_lu if beta_transform is alpha_transform else lu_factor(beta_transform)
    if np.any(np.diag(alpha_lu[0]) == 0) or np.any(np.diag(beta_lu[0]) == 0):
        raise np.linalg.LinAlgError('Singular string-space biorthogonal transform')
    rhs = ci_tensors.transpose(1, 0, 2).reshape(na, states*nb)
    rotated = lu_solve(alpha_lu, rhs).reshape(na, states, nb).transpose(1, 0, 2)
    rhs = rotated.transpose(2, 0, 1).reshape(nb, states*na)
    return lu_solve(beta_lu, rhs).reshape(nb, states, na).transpose(1, 2, 0)


def _biorthogonal_ci_overlap_from_prep(cibra, ciket, prep, dtype):
    """Biorthogonal CI overlap from precomputed active-space overlap prep."""
    nsd_bra = cibra.binary.shape[0]
    nsd_ket = ciket.binary.shape[0]
    bra_alpha, bra_beta = _basis_spin_strings(cibra.binary)
    ket_alpha, ket_beta = _basis_spin_strings(ciket.binary)

    nalpha_bra, nbeta_bra = len(bra_alpha), len(bra_beta)
    nalpha_ket, nbeta_ket = len(ket_alpha), len(ket_beta)

    if nalpha_bra * nbeta_bra != nsd_bra or nalpha_ket * nbeta_ket != nsd_ket:
        raise ValueError("Biorthogonal overlap candidate requires separable alpha/beta determinant grids.")
    if not np.array_equal(bra_alpha, ket_alpha) or not np.array_equal(bra_beta, ket_beta):
        raise ValueError("Biorthogonal overlap candidate requires matching alpha and beta string bases.")

    ci_bra = _as_state_ci_matrix(cibra.ci, nsd_bra).reshape((-1, nalpha_bra, nbeta_bra))
    ci_ket = _as_state_ci_matrix(ciket.ci, nsd_ket).reshape((-1, nalpha_ket, nbeta_ket))

    g_left_alpha = _string_transform_matrix(prep.x_left, bra_alpha, dtype)
    g_left_beta = (g_left_alpha if np.array_equal(bra_alpha, bra_beta)
                   else _string_transform_matrix(prep.x_left, bra_beta, dtype))
    g_right_alpha = _string_transform_matrix(prep.x_right, ket_alpha, dtype)
    g_right_beta = (g_right_alpha if np.array_equal(ket_alpha, ket_beta)
                    else _string_transform_matrix(prep.x_right, ket_beta, dtype))

    ci_bra_bio = _transform_ci_tensors_to_biorthogonal_basis(ci_bra, g_left_alpha, g_left_beta)
    ci_ket_bio = _transform_ci_tensors_to_biorthogonal_basis(ci_ket, g_right_alpha, g_right_beta)

    return prep.core_factor * contract('Xab,Yab->XY', ci_bra_bio.conj(), ci_ket_bio)


def _biorthogonal_ci_overlap_candidate(cibra, ciket, s=None):
    """Private candidate overlap using active-space biorthogonal CI transforms."""
    s = mo_overlap(cibra, ciket, s=s)

    dtype = np.result_type(s, np.asarray(cibra.ci), np.asarray(ciket.ci))

    prep = _prepare_biorthogonal_overlap(
        s,
        cibra.ncore,
        ciket.ncore,
        cibra.ncas,
        ciket.ncas,
        dtype,
    )
    return _biorthogonal_ci_overlap_from_prep(cibra, ciket, prep, dtype)
