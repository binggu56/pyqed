#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared KS-SCF helpers for AO-based DFT.
"""

import logging
import numpy as np
from scipy.linalg import eigh
from pyqed.parallel import resolve_workers

from .grid import (
    AOGrid,
    _grid_partials,
    build_gga_potential_matrix,
    build_local_potential_matrix,
    density_and_gradient_on_grid,
    occupied_density_on_grid,
    xc_energy_from_grid,
)
from .xc import eval_xc, hybrid_coeff, needs_gradients, xc_type




def project_density(reference, mol):
    """Project occupied orbitals into a new AO basis and restore its metric.

    Closed-shell SCF guess only: the electronic equations are reconverged.
    A rank-deficient projection returns None to request the ordinary guess.
    """
    if reference is None or getattr(reference, 'mo_coeff', None) is None:
        return None
    occupation = np.asarray(reference.mo_occ)
    if not np.all(occupation[occupation > 0] == 2) or not np.isclose(occupation.sum(), mol.nelec):
        raise ValueError('SCF transport requires unchanged closed-shell occupations.')
    occupied = reference.mo_coeff[:, occupation > 0]
    from ..hf.rhf import _cross_ao_overlap_matrix
    overlap = mol.overlap
    projected = np.linalg.solve(overlap, _cross_ao_overlap_matrix(mol, reference.mol) @ occupied)
    metric = projected.conj().T @ overlap @ projected
    values, vectors = np.linalg.eigh((metric+metric.conj().T)*.5)
    if values.size and values.min() < 1e-10:
        return None
    projected = projected @ ((vectors/np.sqrt(values)) @ vectors.conj().T)
    return 2*projected @ projected.conj().T


def make_rdm1(mo_coeff, mo_occ):
    """
    One-particle density matrix in the AO basis.
    """
    mo_occ = np.asarray(mo_occ)
    mocc = mo_coeff[:, mo_occ > 0]
    return np.dot(mocc * mo_occ[mo_occ > 0], mocc.conj().T)


def get_j(mol, dm):
    """
    Coulomb matrix in the AO basis.
    """
    from pyqed.qchem.hf.rhf import get_jk
    factors = getattr(mol, 'eri_factors', None)
    if factors is not None:
        from pyqed.qchem.basis import contract_j_ri
        return contract_j_ri(factors, dm, mol.nao)
    if getattr(mol, 'eri', None) is not None:
        return np.einsum('ijkl,lk->ij', mol.eri, dm, optimize=True)
    return get_jk(mol, dm)[0]


def get_k(mol, dm):
    """
    Exchange matrix in the AO basis.
    """
    from pyqed.qchem.hf.rhf import get_jk

    return get_jk(mol, dm, eri_factors=getattr(mol, 'eri_factors', None))[1]


def get_dft_jk(mol, dm, xc, *, coulomb_only=False, orbitals=None, jk=None, short_k=None):
    """Build J and the exchange matrix normalized to the functional's HF fraction.

    Supplied J/K are full-range. Range-separated hybrids also require the
    short-range exchange contraction for the same density.
    """
    from .range_separation import parameters, short_range_exchange

    omega, alpha, beta = parameters(xc)
    if coulomb_only:
        return get_j(mol, dm), None
    if jk is None and orbitals is not None and getattr(mol, 'eri_factors', None) is not None:
        coefficients, occupations = orbitals
        if np.isrealobj(coefficients):
            from pyqed.qchem.basis import contract_jk_ri_mo
            jk = contract_jk_ri_mo(mol.eri_factors, coefficients, occupations, mol.nao)
    if jk is None:
        from pyqed.qchem.hf.rhf import get_jk
        jk = get_jk(mol, dm)
    j, k = jk
    if omega:
        if short_k is None:
            sr = short_range_exchange(mol, omega)
            if sr.factors is not None and orbitals is not None:
                from ..ri_exchange import OccupiedRI
                coeff, occ = orbitals
                occupied = coeff[:, occ > 0] * np.sqrt(occ[occ > 0] / 2.)
                short_k = OccupiedRI(sr.factors, mol.nao, cache_bytes=0).get_k(occupied)
            else:
                short_k = sr.contract(dm)
        k = k - beta / (alpha + beta) * short_k
    return j, k


def assemble_fock(hcore, j, k, vxc, hyb):
    fock = hcore + j + vxc
    if k is not None:
        fock = fock - 0.5 * hyb * k
    return fock


def scf_settings(mf):
    """Iteration controls to carry to a new geometry or SCF run."""
    names = ('max_cycle', 'conv_tol', 'conv_tol_grad', 'damping', 'diis',
             'diis_start_cycle', 'diis_space', 'verbose')
    return {name: getattr(mf, name) for name in names}


def build_xc(dm, grid, xc='lda_x', *, occupied=None, workers=None):
    """
    Build grid density, XC potential matrix, and XC energy.
    """
    family = xc_type(xc)
    is_lda = family == 'LDA'
    ao_grad = None if is_lda else getattr(grid, 'ao_grad', None)
    if not is_lda and ao_grad is None:
        raise ValueError(f"XC functional '{xc}' requires AO gradients on the grid.")
    ao = grid.ao
    rho = np.empty(len(ao))
    nao = ao.shape[1]
    dtype = np.result_type(ao, ao_grad, np.float64)

    def contract(slices):
        energy = 0.0
        potential = np.zeros((nao, nao), dtype=dtype)
        for sl in slices:
            values, weights = ao[sl], grid.weights[sl]
            gradients = None if is_lda else ao_grad[:, sl]
            if occupied is None:
                density, grad = density_and_gradient_on_grid(dm, values, gradients)
            else:
                density, grad = occupied_density_on_grid(occupied, values, gradients)
            rho[sl] = density
            if is_lda:
                eps, vrho = eval_xc(density, xc=xc)
                potential += build_local_potential_matrix(vrho, weights, values)
            elif family == 'MGGA':
                # Positive kinetic energy density, with spin-summed density matrix.
                tau = np.zeros(len(values))
                for da in gradients:
                    if occupied is None:
                        tau += .5*np.einsum('gi,gi->g', da @ dm, da.conj()).real
                    else:
                        dpsi = da @ occupied
                        tau += np.einsum('gi,gi->g', dpsi, dpsi.conj()).real
                eps, (vrho, vsigma, vtau) = eval_xc(density, xc, grad, tau=tau)
                potential += build_gga_potential_matrix(vrho, vsigma, grad, weights, values, gradients)
                for da in gradients:
                    potential += da.conj().T @ ((.5*weights*vtau)[:, None]*da)
            else:
                eps, (vrho, vsigma) = eval_xc(density, xc=xc, grad_rho=grad)
                potential += build_gga_potential_matrix(vrho, vsigma, grad, weights, values, gradients)
            energy += xc_energy_from_grid(density, eps, weights)
        return energy, potential

    partials = _grid_partials(contract, len(ao), 8192, resolve_workers(workers),
                              dtype.itemsize * (8 * nao + 16), dtype.itemsize * nao**2)
    exc, vxc_mat = next(partials)
    for energy, potential in partials:
        exc += energy
        vxc_mat += potential
    return rho, exc, vxc_mat


def ensure_grid_for_xc(mol, grid, xc):
    """
    Make sure the numerical grid carries all information required by ``xc``.
    """
    if not needs_gradients(xc):
        return grid

    if getattr(grid, 'ao_grad', None) is not None:
        return grid

    if getattr(grid, 'coords', None) is not None:
        grid.attach_gradients(mol)
        return grid

    return AOGrid.atom_centered(mol, with_grad=True)


def diagonalize(fock, overlap):
    """
    Solve the generalized eigenvalue problem FC = SCE.
    """
    return eigh(fock, overlap)


def init_guess_by_hcore(hcore, overlap, mo_occ):
    """
    Core Hamiltonian initial guess.
    """
    mo_energy, mo_coeff = diagonalize(hcore, overlap)
    dm = make_rdm1(mo_coeff, mo_occ)
    return mo_energy, mo_coeff, dm


def ks_energy(dm, hcore, j, exc, vxc_mat, e_nuc=0.0, k=None, hyb=0.0):
    """
    Restricted Kohn-Sham total energy.

    The direct KS expression is

        E = Tr[D H_core] + 1/2 Tr[D J] - hyb/4 Tr[D K] + E_xc + E_nuc

    so the explicit XC potential matrix is not part of the final energy.
    ``vxc_mat`` is kept in the signature for API compatibility with callers
    that already build it alongside ``exc``.
    """
    e_one = np.einsum('ij,ji->', hcore, dm).real
    e_coul = 0.5 * np.einsum('ij,ji->', j, dm).real
    e_hyb = 0.0
    if k is not None and hyb != 0.0:
        e_hyb = -0.25 * hyb * np.einsum('ij,ji->', k, dm).real
    return e_one + e_coul + e_hyb + exc + e_nuc


def run_rks(mol, grid, dm0=None, init_guess='hcore', xc='lda_x',
            max_cycle=50, conv_tol=1e-8, damping=0.25, verbose=0,
            diis=True, diis_start_cycle=2, diis_space=8, conv_tol_grad=None):
    """
    Restricted Kohn-Sham SCF using AO integrals and a precomputed numerical grid.

    Convergence requires total-energy change below ``conv_tol`` and the
    maximum orthonormal-AO physical Fock commutator below ``conv_tol_grad``.
    Density change is diagnostic only. ``conv_tol_grad=None`` conservatively
    uses ``conv_tol``; it does not use PySCF's square-root energy threshold
    or occupied-virtual gradient norm. Physical-Fock canonicalization is
    retained for response calculations.
    Uses finite-history commutator Pulay DIIS (P. Pulay, J. Comput. Chem.
    3, 556–560, 1982, doi:10.1002/jcc.540030413), adapted with density
    damping during startup or singular extrapolation. This is not energy
    DIIS and does not guarantee convergence. Set ``diis=False`` for damping
    throughout. DIIS history is local to this run, never shared by geometries.
    """
    if mol.nelec % 2 or getattr(mol, 'spin', 0) != 0:
        raise ValueError("RKS requires a closed shell with an even electron count and spin=0.")
    if grid.nao != mol.nao:
        raise ValueError("grid.nao must match mol.nao.")
    conv_tol_grad = conv_tol if conv_tol_grad is None else conv_tol_grad
    if conv_tol <= 0 or conv_tol_grad <= 0:
        raise ValueError('SCF convergence tolerances must be positive.')

    grid = ensure_grid_for_xc(mol, grid, xc)

    overlap = mol.overlap
    from pyqed.qchem.hf.rhf import make_scf_diis_extrapolator
    eigenvalues, eigenvectors = eigh(overlap)
    orth = eigenvectors / np.sqrt(eigenvalues)
    extrapolate = make_scf_diis_extrapolator(diis_space, diis_start_cycle) if diis else None
    hcore = mol.hcore
    e_nuc = getattr(mol, 'e_nuc', None)
    if e_nuc is None and hasattr(mol, 'energy_nuc'):
        e_nuc = mol.energy_nuc()
    if e_nuc is None:
        e_nuc = 0.0
    hyb = hybrid_coeff(xc)
    nocc = mol.nelec // 2

    mo_occ = np.zeros(mol.nao)
    mo_occ[:nocc] = 2.0

    if dm0 is not None:
        dm = np.asarray(dm0)
        mo_energy, mo_coeff = diagonalize(hcore, overlap)
    elif init_guess == 'hcore':
        mo_energy, mo_coeff, dm = init_guess_by_hcore(hcore, overlap, mo_occ)
    else:
        raise ValueError("Only init_guess='hcore' is currently supported.")

    converged = False
    density_orbitals = None
    e_last = None

    if verbose:
        logging.info("\n {:4s} {:16s} {:12s}".format('iter', 'total energy', 'de'))

    scf_iter = -1
    reuse_potential = False
    for scf_iter in range(max_cycle):
        if not reuse_potential:
            j, k = get_dft_jk(mol, dm, xc, coulomb_only=(hyb == 0.0))
            rho, exc, vxc_mat = build_xc(dm, grid, xc=xc, workers=mol.workers)
        fock = assemble_fock(hcore, j, k, vxc_mat, hyb)

        effective_fock = fock
        if extrapolate is not None:
            effective_fock, _ = extrapolate(fock, dm, overlap, orth, scf_iter+1)
        used_diis = effective_fock is not fock
        mo_energy, mo_coeff = diagonalize(effective_fock, overlap)
        dm_new = make_rdm1(mo_coeff, mo_occ)
        j_new, k_new = get_dft_jk(mol, dm_new, xc, coulomb_only=(hyb == 0.0),
                                  orbitals=(mo_coeff, mo_occ))
        rho_new, exc_new, vxc_mat_new = build_xc(
            dm_new, grid, xc=xc, occupied=mo_coeff[:, :nocc], workers=mol.workers)
        e_tot = ks_energy(
            dm_new,
            hcore,
            j_new,
            exc_new,
            vxc_mat_new,
            e_nuc=e_nuc,
            k=k_new,
            hyb=hyb,
        )
        de = None if e_last is None else e_tot - e_last

        if verbose:
            logging.info("{:3d} {:16.10f} {:12.4e}".format(
                scf_iter, e_tot, 0.0 if de is None else de))

        # A stationary output energy alone can hide an unconverged mixed
        # density and stale orbital energies, especially after a geometry step.
        density_error = np.max(np.abs(dm_new - dm))
        physical_fock = assemble_fock(hcore, j_new, k_new, vxc_mat_new, hyb)
        residual = physical_fock @ dm_new @ overlap - overlap @ dm_new @ physical_fock
        residual_error = np.max(np.abs(orth.T @ residual @ orth))
        if (e_last is not None and abs(de) < conv_tol
                and residual_error < conv_tol_grad):
            converged = True
            dm = dm_new
            j, k, rho, exc, vxc_mat = j_new, k_new, rho_new, exc_new, vxc_mat_new
            fock = physical_fock
            # Preserve the occupied factor of dm_new before canonicalization.
            # Its final orbitals can differ at the SCF residual tolerance.
            density_orbitals = mo_coeff[:, mo_occ > 0]
            # Response uses physical canonical orbital energies, not DIIS
            # eigenvalues (which can be stale even for a stationary density).
            mo_energy, mo_coeff = diagonalize(fock, overlap)
            break

        mixing = 0.0 if used_diis else damping
        dm = (1.0 - mixing) * dm_new + mixing * dm
        reuse_potential = mixing == 0.0
        if reuse_potential:
            j, k, rho, exc, vxc_mat = j_new, k_new, rho_new, exc_new, vxc_mat_new
        e_last = e_tot

    return {
        'converged': converged,
        'iterations': scf_iter+1,
        'energy_change': de,
        'density_change': density_error,
        'residual': residual_error,
        'e_tot': e_tot,
        'mo_energy': mo_energy,
        'mo_coeff': mo_coeff,
        'mo_occ': mo_occ,
        'dm': dm,
        '_density_orbitals': density_orbitals,
        'hcore': hcore,
        'j': j,
        'k': k,
        'vxc': vxc_mat,
        'fock': fock,
        'rho': rho,
        'exc': exc,
        'hyb': hyb,
        'grid': grid,
    }
