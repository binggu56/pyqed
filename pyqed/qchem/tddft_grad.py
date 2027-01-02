"""Analytic native singlet LDA TDA/TDDFT energy gradients.

State-contracted adjoint differentiation of the adiabatic response eigenproblem,
adapting the auxiliary-functional organization of Furche and Ahlrichs,
J. Chem. Phys. 117, 7433 (2002), doi:10.1063/1.1508368. This is an adaptation,
not a reproduction of their implementation. AO overlap, Hamiltonian, ERI,
orbital response, third XC derivatives, and moving Becke-grid terms are kept.
The supported case is real, closed-shell pure LDA with exact or CD/RI ERIs
and isolated response roots. GGA/hybrids, solvent and embedding are unsupported.
CD/RI retain factorized contractions and differentiate their own approximation;
see eri_response for fixed-rank/pivot restrictions and method references.
The production path uses dense/iterative orbital-space CPKS and direct state/pair
contractions; the private forward implementation is a validation reference.
Integral derivatives use the project-local Gaussian engine, with
no libcint derivative calls or external SCF.
The native grid's density cutoff and AO screening remain; convergence with
respect to these thresholds and quadrature is still required.
"""

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from .dft.grid import becke_weight_response
from .dft.xc import eval_xc, eval_fxc, eval_kxc, xc_type, hybrid_coeff, RHO_CUTOFF


def excited_state_gradients(td):
    """Return all total-state gradients using analytic LDA orbital adjoints.

    See the module docstring for formulation, reference, and restrictions.
    No nuclear or density finite differences, mirrored SCF, or mirrored TDDFT
    gradients are used. CPKS adjoints share an operator; CD/RI contractions
    do not reconstruct four-index AO ERIs.
    """
    return _lda_response(td)[0]


def _lda_response(td, *, with_nac=False):
    from .tddft_response import TDDFTResponse
    response = TDDFTResponse(td)
    response.run(with_nac=with_nac)
    td.response = response
    return response.gradients, response.couplings


def _forward_lda_response(td, *, with_nac=False):
    """Contract one-coordinate-at-a-time CPKS derivatives into forces and PWA.

    PWA adapts Zhang and Herbert, JCP 142, 064109 (2015), Eq. (33),
    doi:10.1063/1.4907376, omitting quadratic transition-density response.
    The orbital connection includes AO motion. Uniform translation is
    projected out of the final NAC vectors (not a full ETF implementation).
    Restrictions are identical to the analytic LDA gradients above.
    """
    from .eri_response import CoulombIntegrals
    from .tddft_nac import _TDDFTDerivativeData, _TDDFTNAC
    from .basis_derivatives import _ao_atom_indices

    mf, mol = td._scf, td.mol
    if not hasattr(mf, 'xc') or xc_type(mf.xc) != 'LDA' or hybrid_coeff(mf.xc):
        raise NotImplementedError('Native analytic TDDFT gradients require pure LDA RKS.')
    if (getattr(td, 'with_solvent', None) is not None
            or getattr(mf, 'with_solvent', None) is not None
            or getattr(mf, '_embedding_coords', None) is not None):
        raise NotImplementedError('Native analytic TDDFT gradients do not support solvent or embedding.')
    if not mf.converged:
        raise RuntimeError('Converge RKS before evaluating TDDFT gradients.')
    if len(td.e) > 1 and np.min(abs(np.diff(np.sort(td.e)))) < 1e-8:
        raise ValueError('Degenerate excited-state gradients require a subspace treatment.')

    ground = mf._gradient_driver()
    ground._ensure_ao_grad()
    grid = mf.grid
    phi, weights = np.asarray(grid.ao), np.asarray(grid.weights)
    coeff, eps, dm = mf.mo_coeff, mf.mo_energy, mf.dm
    if np.iscomplexobj(coeff):
        raise NotImplementedError('Native analytic TDDFT gradients require real orbitals.')
    occ, vir = np.flatnonzero(mf.mo_occ > 0), np.flatnonzero(mf.mo_occ == 0)
    if not np.all(mf.mo_occ[occ] == 2):
        raise NotImplementedError('Native analytic TDDFT gradients require integer closed-shell occupations.')
    co, cv = coeff[:, occ], coeff[:, vir]
    no, nv = len(occ), len(vir)
    eri = CoulombIntegrals(mol)
    overlap_bra = ground.get_ovlp()
    hcore_derivative = ground.hcore_generator()
    rho = np.einsum('gu,uv,gv->g', phi, dm, phi, optimize=True)
    _, potential = eval_xc(rho, mf.xc)
    fxc, kxc = eval_fxc(rho, mf.xc), eval_kxc(rho, mf.xc)
    response_fxc = np.where(rho > RHO_CUTOFF, fxc, 0)
    kxc = np.where(rho > RHO_CUTOFF, kxc, 0)

    def density_response(density):
        drho = np.einsum('gu,uv,gv->g', phi, density, phi, optimize=True)
        return (eri.j(density)
                + phi.T @ ((weights * response_fxc * drho)[:, None] * phi))

    # Unknowns are occupied-virtual orbital rotations, U_ai.
    cp = np.diag((eps[vir, None] - eps[occ]).ravel())
    for a in range(nv):
        for i in range(no):
            density = 2 * np.outer(cv[:, a], co[:, i])
            cp[:, a*no+i] += (cv.T @ density_response(density + density.T) @ co).ravel()
    if np.linalg.cond(cp) > 1e12:
        raise ValueError('Singular CPKS response: ground-state reference is unstable or degenerate.')
    cp_factor = lu_factor(cp)
    moving = getattr(grid, 'moves_with_atoms', False)
    dweights = (becke_weight_response(grid.coords, mol.atom_coords(), grid.owners,
                                      grid.local_weights) if moving else None)
    ao_owner = _ao_atom_indices(mol)
    po, pv = phi @ co, phi @ cv
    pair = np.einsum('gi,ga->gia', po, pv).reshape(len(weights), -1)

    def transform(integrals, left, right, left2, right2):
        return integrals.transform(left, right, left2, right2).reshape(no*nv, no*nv)

    result = np.empty((len(td.e)+1, mol.natom, 3))
    result[0] = ground.grad_elec(with_hartree=False) + ground.nuclear()
    nac = np.zeros((len(result), len(result), mol.natom, 3)) if with_nac else None
    for atom in range(mol.natom):
        mask = (ao_owner == atom)
        dh = hcore_derivative(atom)
        for axis in range(3):
            ds = overlap_bra[atom, axis]
            ds = ds + ds.T
            sm = coeff.T @ ds @ coeff
            direction = np.zeros((mol.natom, 3))
            direction[atom, axis] = 1.
            deri = eri.derivative(direction)
            dj = deri.j(dm)
            result[0, atom, axis] += .5 * np.einsum('pq,pq->', dj, dm).real
            dphi = -grid.ao_grad[axis] * mask[None, :]
            dw = np.zeros_like(weights)
            if moving:
                dphi = dphi + grid.ao_grad[axis] * (grid.owners == atom)[:, None]
                dw = dweights[atom, :, axis]
            drho_explicit = 2 * np.einsum('gu,uv,gv->g', dphi, dm, phi, optimize=True)
            dv = phi.T @ ((dw*potential + weights*response_fxc*drho_explicit)[:, None] * phi)
            mixed = dphi.T @ ((weights*potential)[:, None] * phi)
            df_explicit = dh[axis] + dj + dv + mixed + mixed.T
            density_metric = -2 * co @ sm[np.ix_(occ, occ)] @ co.T
            df_base = df_explicit + density_response(density_metric)
            rhs = eps[occ][None, :] * sm[np.ix_(vir, occ)] - cv.T @ df_base @ co
            uvo = lu_solve(cp_factor, rhs.ravel()).reshape(nv, no)
            u = -.5 * sm
            u[np.ix_(vir, occ)] = uvo
            u[np.ix_(occ, vir)] = -sm[np.ix_(occ, vir)] - uvo.T
            dc = coeff @ u
            dco, dcv = dc[:, occ], dc[:, vir]
            ddm = 2 * (dco @ co.T + co @ dco.T)
            df = df_explicit + density_response(ddm)
            # Parallel-transport gauge within occupied/virtual subspaces;
            # retain off-diagonal Fock derivatives instead of dividing by gaps.
            fm = coeff.T @ df @ coeff + u.T * eps[None, :] + eps[:, None] * u
            da = (np.einsum('ij,ab->iajb', np.eye(no), fm[np.ix_(vir, vir)])
                  - np.einsum('ji,ab->iajb', fm[np.ix_(occ, occ)], np.eye(nv))).reshape(no*nv, no*nv)
            kernel = 2 * (transform(deri, co, cv, co, cv)
                          + transform(eri, dco, cv, co, cv)
                          + transform(eri, co, dcv, co, cv)
                          + transform(eri, co, cv, dco, cv)
                          + transform(eri, co, cv, co, dcv))
            dpo, dpv = dphi @ co + phi @ dco, dphi @ cv + phi @ dcv
            dpair = (np.einsum('gi,ga->gia', dpo, pv)
                     + np.einsum('gi,ga->gia', po, dpv)).reshape(len(weights), -1)
            drho = drho_explicit + np.einsum('gu,uv,gv->g', phi, ddm, phi, optimize=True)
            kernel += pair.T @ ((2*(dw*fxc + weights*kxc*drho))[:, None] * pair)
            mixed = dpair.T @ ((2*weights*fxc)[:, None] * pair)
            kernel += mixed + mixed.T
            da += kernel
            if with_nac:
                ket_overlap = overlap_bra[atom, axis].T
                connection = u + coeff.T @ ket_overlap @ coeff
                # Native response matrices use (i,a); Eq. (33) uses (a,i).
                da_ai = da.reshape(no, nv, no, nv).transpose(1, 0, 3, 2).reshape(no*nv, no*nv)
                db_ai = kernel.reshape(no, nv, no, nv).transpose(1, 0, 3, 2).reshape(no*nv, no*nv)
                derivatives = _TDDFTDerivativeData(connection[None], da_ai[None], db_ai[None])
                nac[:, :, atom, axis] = _TDDFTNAC(td, derivatives).matrix()[:, :, 0]
            for state, (x, y) in enumerate(td.xy, 1):
                x = np.asarray(x).ravel()
                y = np.zeros_like(x) if y is None or np.ndim(y) == 0 else np.asarray(y).ravel()
                norm = x @ x - y @ y
                if norm <= 0:
                    raise ValueError('TDDFT root has a nonpositive response norm.')
                domega = (x @ da @ x + y @ da @ y + 2*x @ kernel @ y) / norm
                result[state, atom, axis] = result[0, atom, axis] + domega
    if with_nac:
        nac -= nac.mean(axis=2, keepdims=True)
        nac = nac.reshape(len(result), len(result), -1)
    return result, nac
