#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Native nuclear gradients for AO-based RKS.
"""

from copy import copy

import numpy as np

from pyqed.qchem.mol import grad_nuc
from pyqed.qchem.basis_derivatives import (
    _ao_atom_indices, one_electron_derivatives,
    one_index_one_electron_derivatives,
)

from .grid import becke_weight_response
from .xc import eval_xc, hybrid_coeff, xc_type
from ..response import _derivative_key


class _Gradients:
    """
    Analytic nuclear gradients for native ``pyqed.qchem.dft.RKS`` objects.

    Notes
    -----
    Restricted LDA, GGA and global-hybrid GGA gradients include frozen-grid
    and atom-centered moving-grid response. The finite-basis KS formulation
    follows Pople, Gill and Johnson, Chem. Phys. Lett. 199, 557-560 (1992),
    https://doi.org/10.1016/0009-2614(92)85009-Y, with the global-hybrid
    exact-exchange energy differentiated explicitly. This is an adaptation,
    not a reproduction of their implementation. CAM-B3LYP adds analytic
    short-range exchange derivatives. For fitted short-range exchange,
    the RI-K adaptation (Weigend, doi:10.1039/B204199P) includes the
    moving erfc metric and auxiliary basis at fixed rank and screening.
    Meta-GGAs, unrestricted references and dispersion forces are unsupported.
    AO integral derivatives use the project-local Gaussian engine explicitly;
    there is no libcint/PySCF derivative fallback. Exact and CD/RI ERIs are
    supported. The latter include factor and auxiliary-metric response;
    see ``eri_response`` for references and fixed-pivot/rank restrictions.
    XC forces contract the Hermitian density before quadrature and share
    density/XC intermediates within each call, including moving-grid response.
    The active gradient evaluates XC in ``grid_block_size`` point blocks
    (default 2048), retaining only block-local AO Hessians and density products.
    SCF AO values and first derivatives may still span the full grid. Internal
    matrix-response helpers retain their full-grid reference behavior.
    This changes contraction order only, with no additional approximation.
    Hartree and exact-exchange forces use contracted reverse differentiation, adapting the
    fixed-pivot CD derivatives of Aquilante, Lindh and Pedersen, JCP 129,
    034106 (2008), https://doi.org/10.1063/1.2955755; pivot/rank switches
    are not differentiated. This contraction changes no gradient terms.
    """

    def __init__(self, mf, *, shared=False):
        self.base = mf
        self.mol = mf.mol
        self.grid = mf.grid
        self.de = None
        self.de_elec = None
        self.de_nuc = None
        self.derivative_info = None
        self.grid_block_size = 2048
        self.cached = self._hcore = self._overlap = None
        self._shared = shared
        cache = mf._gradient_cache if shared else None
        if cache is not None and cache[0] == _derivative_key(mf):
            self.cached, self._hcore, self._overlap = cache[1:]

    def store(self, gradient):
        """Publish a complete ground gradient and at most 32 MiB of AO derivatives."""
        hcore, overlap = self._hcore, self._overlap
        if sum(a.nbytes for a in (hcore, overlap) if a is not None) > 32 << 20:
            hcore = overlap = None
        self.base._gradient_cache = (_derivative_key(self.base), gradient.copy(), hcore, overlap)

    def _require_scf(self):
        self.base._require_current_scf()

    def _validate_grid(self):
        reasons = []
        if xc_type(self.base.xc) not in ('LDA', 'GGA'):
            reasons.append(
                f"XC functional '{self.base.xc}' needs native {xc_type(self.base.xc)} response terms."
            )

        if getattr(self.grid, 'moves_with_atoms', False):
            if getattr(self.grid, 'owners', None) is None:
                reasons.append(
                    "moving grids need per-point owner metadata to evaluate quadrature response."
                )
            if getattr(self.grid, 'local_weights', None) is None:
                reasons.append(
                    "moving grids need local quadrature weights to evaluate Becke-weight response."
                )

        if reasons:
            raise NotImplementedError(" ".join(reasons))
        if self.grid.coords is None:
            if self.grid.moves_with_atoms:
                raise ValueError("Grid coordinates are required for moving-grid response.")
            if self.grid.ao_hess is None and xc_type(self.base.xc) == 'GGA':
                raise ValueError("Grid coordinates are required to build AO Hessians.")

    def _ensure_ao_grad(self):
        if getattr(self.grid, 'ao_grad', None) is None:
            if getattr(self.grid, 'coords', None) is None:
                raise ValueError(
                    "Grid coordinates are required to build AO gradients for nuclear gradients."
                )
            self.grid.attach_gradients(self.mol)

    def _ensure_ao_hess(self):
        if getattr(self.grid, 'ao_hess', None) is None:
            if getattr(self.grid, 'coords', None) is None:
                raise ValueError(
                    "Grid coordinates are required to build AO Hessians for GGA nuclear gradients."
                )
            self.grid.attach_hessians(self.mol)

    def make_rdm1e(self, mo_energy=None, mo_coeff=None, mo_occ=None):
        if mo_energy is None:
            mo_energy = self.base.mo_energy
        if mo_coeff is None:
            mo_coeff = self.base.mo_coeff
        if mo_occ is None:
            mo_occ = self.base.mo_occ

        mo0 = mo_coeff[:, mo_occ > 0]
        mo0e = mo0 * (mo_energy[mo_occ > 0] * mo_occ[mo_occ > 0])
        return np.dot(mo0e, mo0.T.conj())

    def get_ovlp(self):
        """Bra-center overlap derivatives, shaped (natom, 3, nao, nao)."""
        if self._overlap is None:
            bra = one_index_one_electron_derivatives(
                self.mol, kernel='overlap', index='bra', backend='native'
            )
            if self._shared:
                self._overlap = bra
            return bra
        return self._overlap

    def hcore_derivatives(self):
        if self._hcore is None:
            hcore = one_electron_derivatives(self.mol, kernel='hcore', backend='native')
            if self._shared:
                self._hcore = hcore
            return hcore
        return self._hcore

    def hcore_generator(self):
        derivatives = self.hcore_derivatives()
        return lambda atom: derivatives[atom]

    def _xc_data(self, dm):
        self._ensure_ao_grad()
        # Real AO values and a Hermitian RKS density let both differentiated
        # density factors share the same AO-density product.
        ao_dm = self.grid.ao @ dm.T
        rho = np.einsum('gu,gu->g', self.grid.ao, ao_dm).real
        rho_grad = None
        gga = xc_type(self.base.xc) != 'LDA'
        if gga or getattr(self.grid, 'moves_with_atoms', False):
            rho_grad = 2.0 * np.einsum('kgu,gu->kg', self.grid.ao_grad, ao_dm).real
        grad_dm = self.grid.ao_grad @ dm.T if gga else None
        eps, potential = eval_xc(rho, xc=self.base.xc, grad_rho=rho_grad)
        return rho, rho_grad, eps, potential, ao_dm, grad_dm

    def get_xc(self, dm=None):
        if dm is None:
            dm = self.base.dm
        return self._xc_basis_response(self._xc_data(dm))

    def _xc_basis_response(self, data, *, atom_resolved=False):
        _, rho_grad, _, potential, ao_dm, grad_dm = data
        lda = xc_type(self.base.xc) == 'LDA'
        vrho = potential if lda else potential[0]
        # Contract the density before quadrature to avoid AO-pair intermediates
        # when only the final atomic gradient is needed.
        ao = ao_dm if atom_resolved else self.grid.ao
        output = 'ku' if atom_resolved else 'kuv'
        partner = 'gu' if atom_resolved else 'gv'
        vxc = -np.einsum(
            f'g,kgu,{partner}->{output}',
            self.grid.weights * np.asarray(vrho, dtype=float),
            self.grid.ao_grad, ao, optimize=True,
        )
        if not lda:
            self._ensure_ao_hess()
            weighted_gga = 2.0 * self.grid.weights * np.asarray(potential[1], dtype=float)
            vxc -= np.einsum(
                f'g,lg,lkgu,{partner}->{output}',
                weighted_gga, rho_grad, self.grid.ao_hess, ao, optimize=True,
            )
            ao_grad = grad_dm if atom_resolved else self.grid.ao_grad
            partner = 'lgu' if atom_resolved else 'lgv'
            vxc -= np.einsum(
                f'g,lg,kgu,{partner}->{output}',
                weighted_gga, rho_grad, self.grid.ao_grad, ao_grad, optimize=True,
            )
        if atom_resolved:
            owners = _ao_atom_indices(self.mol)
            return 2.0 * np.stack([
                np.bincount(owners, weights=row.real, minlength=self.mol.natom)
                for row in vxc
            ], axis=1)
        return vxc

    def get_xc_grid_response(self, dm=None, atmlst=None):
        if dm is None:
            dm = self.base.dm

        natm = self.mol.natom
        if atmlst is None:
            atmlst = tuple(range(natm))
        else:
            atmlst = tuple(atmlst)

        if not getattr(self.grid, 'moves_with_atoms', False):
            return np.zeros((len(atmlst), 3), dtype=float)

        if getattr(self.grid, 'owners', None) is None or getattr(self.grid, 'local_weights', None) is None:
            raise NotImplementedError(
                "Moving-grid XC response requires grid owner and local-weight metadata."
            )

        return self._xc_grid_response(self._xc_data(dm), atmlst)

    def _xc_grid_response(self, data, atmlst, dw=None):
        if not getattr(self.grid, 'moves_with_atoms', False):
            return np.zeros((len(atmlst), 3), dtype=float)
        rho, rho_grad, eps_xc, potential, ao_dm, grad_dm = data
        weights = np.asarray(self.grid.weights, dtype=float)
        owners = np.asarray(self.grid.owners, dtype=int)
        if xc_type(self.base.xc) == 'LDA':
            point_response = np.asarray(potential, dtype=float)[None, :] * rho_grad
        else:
            self._ensure_ao_hess()
            rho_hess = 2.0 * (
                np.einsum('klgu,gu->klg', self.grid.ao_hess, ao_dm)
                + np.einsum('kgu,lgu->klg', self.grid.ao_grad, grad_dm)
            ).real
            vrho, vsigma = potential
            point_response = np.asarray(vrho, dtype=float)[None, :] * rho_grad
            point_response += 2.0 * np.asarray(vsigma, dtype=float)[None, :] * np.einsum(
                'lg,mlg->mg',
                rho_grad,
                rho_hess,
                optimize=True,
            )

        exc_density = rho * np.asarray(eps_xc, dtype=float)
        if dw is None:
            weight_response = becke_weight_response(
                self.grid.coords, self.mol.atom_coords(), owners,
                self.grid.local_weights, values=exc_density)
        else:
            # The hybrid directional response already has these derivatives
            # for the same grid. Contract them with the ground-state density.
            weight_response = np.einsum('agx,g->ax', dw, exc_density)
        point_response = np.stack([
            np.bincount(owners, weights=(weights * row).real, minlength=self.mol.natom)
            for row in point_response
        ], axis=1)
        return (weight_response.real + point_response)[list(atmlst)]

    def _xc_gradient_blocks(self, dm, dw=None):
        """Sum basis and moving-grid forces without retaining full-grid Hessians."""
        if self.grid_block_size < 1:
            raise ValueError('grid_block_size must be positive.')
        grid = self.grid
        basis_force = np.zeros((self.mol.natom, 3))
        grid_force = np.zeros_like(basis_force)
        for start in range(0, len(grid.weights), self.grid_block_size):
            stop = min(start+self.grid_block_size, len(grid.weights))
            block = copy(self)
            block.grid = copy(grid)
            for name in ('ao', 'weights', 'coords', 'owners', 'local_weights'):
                value = getattr(grid, name)
                setattr(block.grid, name, None if value is None else value[start:stop])
            block.grid.ao_grad = None if grid.ao_grad is None else grid.ao_grad[:, start:stop]
            block.grid.ao_hess = None if grid.ao_hess is None else grid.ao_hess[:, :, start:stop]
            data = block._xc_data(dm)
            basis_force += block._xc_basis_response(data, atom_resolved=True)
            grid_force += block._xc_grid_response(data, range(self.mol.natom),
                                                  None if dw is None else dw[:, start:stop])
        return basis_force, grid_force

    def grad_elec(self, mo_energy=None, mo_coeff=None, mo_occ=None, atmlst=None,
                  *, with_hartree=True, dw=None, xc_gradient=None):
        """Electronic gradient; with_hartree=False omits both J and hybrid K response."""
        self._require_scf()
        self._validate_grid()

        # Use the same converged density as the energy and joint TD response.
        # Re-diagonalizing the physical Fock can change it at the SCF tolerance.
        dm0 = self.base.dm
        dme0 = self.make_rdm1e(mo_energy=mo_energy, mo_coeff=mo_coeff, mo_occ=mo_occ)
        hcore_deriv = self.hcore_generator()
        s1 = self.get_ovlp()
        if xc_gradient is None:
            basis, moving = self._xc_gradient_blocks(dm0, dw)
            xc_gradient = basis + moving
        if with_hartree:
            from ..eri_response import CoulombIntegrals
            coulomb = CoulombIntegrals(self.mol)
            hartree = coulomb.contract_derivatives(
                [[(.5, dm0, dm0)]], exchange_fraction=.5*hybrid_coeff(self.base.xc)
            )[0]
            from .range_separation import parameters, short_range_exchange
            omega, alpha, beta = parameters(self.base.xc)
            if omega:
                hartree += .25*beta*short_range_exchange(self.mol, omega).exchange_gradient(dm0)
            self.derivative_info = getattr(coulomb, 'derivative_info', None)

        natm = self.mol.natom
        if atmlst is None:
            atmlst = tuple(range(natm))
        else:
            atmlst = tuple(atmlst)

        de = np.zeros((len(atmlst), 3), dtype=float)
        for k, ia in enumerate(atmlst):
            h1ao = hcore_deriv(ia)
            de[k] += np.einsum('xij,ij->x', h1ao, dm0, optimize=True).real
            de[k] += xc_gradient[ia]
            de[k] -= 2.0 * np.einsum(
                'xij,ij->x', s1[ia], dme0, optimize=True
            ).real
            if with_hartree:
                de[k] += hartree[ia].real
        return de

    def electronic(self, atmlst=None):
        self._require_scf()
        return self.grad_elec(atmlst=atmlst)

    def nuclear(self, atmlst=None):
        return grad_nuc(self.mol, atmlst=atmlst)

    def run(self, atmlst=None):
        """Evaluate gradients using the molecule's integral execution settings."""
        self.de_nuc = self.nuclear(atmlst=atmlst)
        self.de_elec = self.electronic(atmlst=atmlst)
        self.de = self.de_nuc + self.de_elec
        return self.de
