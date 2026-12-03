"""Difference-frequency density response of a real singlet static GW/TDA model."""

import numpy as np


def _kernel_action(density, integrals, screened, factorized):
    """Restricted 2J[v] - K[W] action, with W = v - screened screened.T."""
    if factorized:
        charge = np.einsum('Prs,rs->P', integrals, density)
        result = 2 * np.einsum('P,Ppq->pq', charge, integrals)
        result -= np.einsum('Ppr,rs,Psq->pq', integrals, density, integrals, optimize=True)
    else:
        result = 2 * np.einsum('pqrs,rs->pq', integrals, density)
        result -= np.einsum('prsq,rs->pq', integrals, density)
    result += np.einsum('Ppr,rs,Psq->pq', screened, density, screened, optimize=True)
    return result


def pair_density(xi, xj, gap, spectrum, kernel, tol):
    """Spin-summed double residue in the TDA, with zero electronic hyperkernel."""
    no, nv = xi.shape
    roots, vectors = spectrum
    if np.min(abs(abs(roots) - abs(gap))) <= tol:
        raise ValueError('State separation coincides with a quadratic-response pole.')
    bra = np.zeros((no + nv, no + nv))
    ket = np.zeros_like(bra)
    bra[:no, no:] = xi
    ket[no:, :no] = xj.T
    # Idempotency fixes both diagonal blocks. The opposite-frequency residue
    # places the bra in ov and the ket in vo.
    density = ket @ bra - bra @ ket
    field = kernel(density)
    left, right = kernel(bra), kernel(ket)
    source = left @ ket - ket @ left + right @ bra - bra @ right
    # (gap - L)D = [K(D_diag),P_occ] + [K(bra),ket] + [K(ket),bra].
    # In TDA the vo and ov sectors of L have eigenvalues +Omega and -Omega.
    vo = (source[no:, :no] + field[no:, :no]).T.ravel()
    ov = (source[:no, no:] - field[:no, no:]).ravel()
    density[no:, :no] = (vectors @ ((vectors.T @ vo) / (gap - roots))).reshape(no, nv).T
    density[:no, no:] = (vectors @ ((vectors.T @ ov) / (gap + roots))).reshape(no, nv)
    return density


def quadratic_densities(bse, ids, spectrum, integrals, poles, couplings, factorized, tol):
    no = bse.nocc
    nmo = bse.mo_coeff.shape[1]
    if len(ids) < 2:
        return np.empty((0, nmo, nmo))
    screened = np.moveaxis(couplings * (2 / np.sqrt(np.diag(poles))), -1, 0)

    def kernel(density):
        return _kernel_action(density, integrals, screened, factorized)

    densities = np.empty((len(ids)*(len(ids)-1)//2, nmo, nmo))
    for k, (i, j) in enumerate(zip(*np.triu_indices(len(ids), 1))):
        p, q = ids[i], ids[j]
        densities[k] = pair_density(bse.x[:, p].reshape(no, -1), bse.x[:, q].reshape(no, -1),
                                    bse.e[q] - bse.e[p], spectrum, kernel, tol)
    return densities


def force_form(bse, ids, modes, densities, nac_ground, degeneracy_tol):
    """Contract the operator-only nuclear perturbation with each pair density."""
    from pyqed.qchem.basis_derivatives import electron_nuclear_derivatives
    c = bse.mo_coeff
    operator = c.T @ electron_nuclear_derivatives(bse.mol, modes) @ c
    offset = int(nac_ground)
    d = np.zeros((len(ids)+offset, len(ids)+offset, len(modes)))
    i, j = np.triu_indices(len(ids), 1)
    gaps = bse.e[ids[j]] - bse.e[ids[i]]
    d[i+offset, j+offset] = np.einsum('pij,kji->pk', densities, operator) / gaps[:, None]
    if nac_ground:
        if np.any(abs(bse.e[ids]) <= degeneracy_tol):
            raise ValueError('Ground-state force-form NAC requires a finite excitation gap.')
        ov = operator[:, :bse.nocc, bse.nocc:].reshape(len(modes), -1)
        d[0, 1:] = np.sqrt(2) * (bse.x[:, ids].T @ ov.T) / bse.e[ids, None]
    return d - d.swapaxes(0, 1)
