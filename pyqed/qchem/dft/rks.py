#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AO-based restricted Kohn-Sham DFT.
"""

import numpy as np

from .._libxc import CAM_B3LYP_NAMES
from .grid import AOGrid, _moving_grid_context
from .scf import (
    assemble_fock, build_xc, ensure_grid_for_xc, get_dft_jk, get_j, get_k,
    ks_energy, make_rdm1, run_rks, scf_settings,
)
from .xc import hybrid_coeff, needs_gradients


class RKS:
    """
    Restricted Kohn-Sham DFT with AO integrals and numerical XC integration.

    Notes
    -----
    This implementation is intentionally lightweight:
    - it does not depend on PySCF;
    - it assumes ``mol`` already carries ``overlap``, ``hcore``, ``nao``,
      ``nelec``, and an ERI representation (dense, packed, or factors);
    - ``mol.build(eri='cd', options={'low_rank_tol': 1e-10})`` enables
      Cholesky-factor Coulomb and hybrid exchange contractions without
      reconstructing four-index ERIs during SCF. Accuracy depends on the
      factorization threshold. CD derivatives and TDDFT response use the
      factorized integral engine; see the gradient/response documentation
      for functional restrictions;
    - RKS and real-time TDDFT share local (lda, vwn, svwn/alda, pz),
      GGA (pbe, blyp, bp86, pw91), global hybrid (b3lyp, b3lyp5, b3pw91, pbe0),
      range-separated (cam-b3lyp, wb97x, lc-wpbe) and meta-GGA (tpss,
      scan, r2scan, m06, m06-2x) choices. See
      :class:`pyqed.qchem.rttddft.RTTDDFT` for functional references.
      Nuclear gradients are unavailable for meta-GGAs.
    - if ``grid`` is omitted, a default atom-centered grid is generated.

    B3LYP uses 20% full-range PyQED exact exchange and Libxc's semilocal
    terms with VWN-RPA correlation (xc='b3lyp') or VWN5 (xc='b3lyp5').
    This closed-shell implementation adapts the three-parameter hybrid of
    Becke (doi:10.1063/1.464913) with LYP correlation following Stephens
    et al. (doi:10.1021/j100096a001). Basis and quadrature errors remain,
    and no dispersion correction is included.

    PBE0 implements the standard global hybrid, 25% HF exchange + 75% PBE
    exchange + PBE correlation, using standalone Libxc and PyQED exchange.
    Reference: Adamo and Barone, J. Chem. Phys. 110, 6158 (1999),
    doi:10.1063/1.478522. This implements the functional, not a reproduction
    of their numerical code; finite Gaussian bases, quadrature and optional
    integral factorization introduce numerical approximations. Restricted
    closed-shell calculations only. CAM-B3LYP uses its published fixed range parameter.
    With both full- and short-range RI, CAM-B3LYP defaults to ``conv_tol=1e-10``
    to reduce residual orbital errors in small-gap response. A supplied
    ``conv_tol_grad`` overrides the commutator tolerance independently.
    """

    def __init__(self, mol, grid=None, xc='lda_x', init_guess='hcore'):
        self.mol = mol
        if grid is None:
            self.grid = AOGrid.atom_centered(mol, with_grad=needs_gradients(xc))
        else:
            self.grid = grid
        self.xc = xc
        self.init_guess = init_guess
        self.max_cycle = 50
        fitted_cam = (xc.lower() in CAM_B3LYP_NAMES
                      and mol.builtin_options.get('short_range_exchange') == 'ri')
        self.conv_tol = 1e-10 if fitted_cam else 1e-8
        self.conv_tol_grad = None
        self.damping = 0.25
        self.diis = True
        self.diis_start_cycle = 2
        self.diis_space = 8
        self.verbose = 0

        self.e_tot = None
        self.mo_energy = None
        self.mo_coeff = None
        self.mo_occ = None
        self.dm = None
        self.hcore = None
        self.j = None
        self.k = None
        self.vxc = None
        self.fock = None
        self.rho = None
        self.exc = None
        self.converged = False
        self._scf_generation = 0
        self._scf_context = None
        self._gradient_cache = None
        self.hyb = hybrid_coeff(xc)

        self.nocc = self.mol.nelec // 2
        self.nao = self.mol.nao
        self.nmo = self.mol.nao
        self.nelec = self.mol.nelec
        self.grid = ensure_grid_for_xc(mol, self.grid, xc)

    def _rebuild_moving_grid(self, xc=None):
        if not getattr(self.grid, 'moves_with_atoms', False):
            return

        settings = getattr(self.grid, 'settings', {}) or {}
        with_grad = bool(getattr(self.grid, 'ao_grad', None) is not None)
        if xc is not None:
            with_grad = with_grad or needs_gradients(xc)
        context = _moving_grid_context(self.mol, settings, with_grad)
        if getattr(self.grid, '_build_context', None) == context:
            return
        grid_keys = ('n_radial', 'n_angular', 'radial_scale', 'angular_grid',
                     'radial_grid', 'screen_basis', 'tol_screen')
        options = {key: settings[key] for key in grid_keys if key in settings}
        self.grid = AOGrid.atom_centered(self.mol, with_grad=with_grad, **options)

    def make_rdm1(self):
        if self.mo_coeff is None or self.mo_occ is None:
            raise ValueError("No converged orbitals are available yet.")
        return make_rdm1(self.mo_coeff, self.mo_occ)

    def get_hcore(self):
        return self.mol.hcore

    def get_ovlp(self):
        return self.mol.overlap

    def dipole(self, center=None, basis='ao'):
        if center is None:
            center = self.mol.center_of_mass()
        operator = -np.asarray(self.mol.moment_integral(center=center), dtype=float)
        key = str(basis).lower()
        if key == 'ao':
            return operator
        if key == 'mo':
            if self.mo_coeff is None:
                raise ValueError("Run RKS before requesting MO dipole integrals.")
            return np.einsum(
                'xpq,pi,qj->xij',
                operator,
                self.mo_coeff.conj(),
                self.mo_coeff,
                optimize=True,
            )
        raise ValueError("basis must be 'ao' or 'mo'.")

    def energy_nuc(self):
        return self.mol.energy_nuc()

    def grad(self, atmlst=None):
        """Return the analytic ground-state energy gradient in hartree/bohr.

        After SCF, the result has shape ``(natom, 3)``. Supply zero-based
        atom indices in ``atmlst`` for selected rows in the given order.
        A full gradient shares the ground-state derivative and up to
        32 MiB of core and overlap derivatives with TDA/TDDFT on this
        reference. Running SCF again clears the cache. Rebuild and
        reconverge after changing geometry, integral settings or grid.
        Direct and joint TD gradients use the converged energy density.

        Restricted LDA, GGA and hybrid gradients adapt Pople, Gill and
        Johnson (doi:10.1016/0009-2614(92)85009-Y), including moving-grid
        response. CD/RI derivatives
        assume fixed pivots or rank. CAM-B3LYP includes the short-range
        exchange derivative and, for RI-K, the moving auxiliary basis and
        metric at fixed screening (Weigend, doi:10.1039/B204199P).
        """
        from ..mol import _gradient_atom_indices
        self._require_current_scf()
        atoms = _gradient_atom_indices(self.mol, atmlst)
        driver = self._gradient_driver(shared=True)
        if driver.cached is not None:
            return driver.cached[atoms]
        gradient = driver.run(atmlst=atoms)
        if atoms == list(range(self.mol.natom)):
            driver.store(gradient)
        return gradient

    def _gradient_driver(self, *, shared=False):
        from .grad import _Gradients
        return _Gradients(self, shared=shared)

    def _reference_context(self):
        from ..response import _hamiltonian_key
        # LDA may attach AO gradients lazily after the SCF calculation.
        return _hamiltonian_key(self), id(self.grid.ao_grad) if needs_gradients(self.xc) else None

    def _require_current_scf(self):
        if not self.converged or self.dm is None:
            raise ValueError("Run the RKS calculation to convergence first.")
        if self._scf_context is not None and self._scf_context != self._reference_context():
            raise ValueError("RKS geometry, Hamiltonian or grid changed. Run RKS again.")

    def Hessian(self):
        from .hessian import Hessian
        return Hessian(self)

    def optimize_geometry(
        self,
        backend='scipy',
        method='BFGS',
        maxiter=50,
        gtol=1e-3,
        callback=None,
        **kwargs,
    ):
        from .geomopt import optimize_geometry
        return optimize_geometry(
            self,
            backend=backend,
            method=method,
            maxiter=maxiter,
            gtol=gtol,
            callback=callback,
            **kwargs,
        )

    def get_j(self, dm=None):
        if dm is None:
            if self.dm is None:
                raise ValueError("No density matrix is available yet.")
            dm = self.dm
        return get_j(self.mol, dm)

    def get_fock_energy(self, dm=None, *, jk=None, occupied=None, short_k=None):
        """Return field-free Fock and electronic energy from one KS build.

        ``jk`` may supply full-range J/K evaluated for this density, e.g. from
        occupied orbitals. ``short_k`` supplies unscaled erfc exchange for
        the same density. The range correction is applied here when needed.
        ``occupied`` supplies doubly occupied coefficients satisfying
        D = 2 C C† for the same density, enabling direct orbital XC evaluation.
        Intermediates are shared within this call, without a persistent cache
        that could go stale when the density, functional, or grid changes.
        """
        self.grid = ensure_grid_for_xc(self.mol, self.grid, self.xc)
        if dm is None:
            if self.dm is None:
                raise ValueError("No density matrix is available yet.")
            dm = self.dm
        hyb = hybrid_coeff(self.xc)
        if hyb == 0.0 and jk is None:
            j, k = self.get_j(dm), None
        else:
            j, k = get_dft_jk(self.mol, dm, self.xc, jk=jk, short_k=short_k)
        _, exc, vxc = build_xc(dm, self.grid, xc=self.xc, occupied=occupied, workers=self.mol.workers)
        hcore = self.get_hcore()
        fock = assemble_fock(hcore, j, k, vxc, hyb)
        energy = ks_energy(dm, hcore, j, exc, vxc, k=k, hyb=hyb)
        return fock, energy

    def get_k(self, dm=None):
        """Return unscaled restricted exchange, including for post-SCF GW."""
        return get_k(self.mol, self.make_rdm1() if dm is None else dm)

    def get_veff(self, dm=None):
        return self.get_fock_energy(dm)[0] - self.get_hcore()

    def get_fock(self, dm=None):
        return self.get_fock_energy(dm)[0]

    def energy_elec(self, dm=None):
        return self.get_fock_energy(dm)[1]

    def run(self, dm0=None, **kwargs):
        """Run SCF, retaining the final iterate and raising if it does not converge."""
        self.converged = False
        self._scf_context = None
        self._scf_generation += 1
        self._gradient_cache = None
        xc = kwargs.get('xc', self.xc)
        self._rebuild_moving_grid(xc)
        out = run_rks(
            self.mol,
            self.grid,
            dm0=dm0,
            init_guess=kwargs.get('init_guess', self.init_guess),
            xc=xc,
            **{name: kwargs.get(name, value) for name, value in scf_settings(self).items()},
        )
        self.xc = xc
        for name, value in out.items():
            setattr(self, name, value)
        if not self.converged:
            raise RuntimeError('RKS SCF did not converge.')
        self._scf_context = self._reference_context()
        return self

    def RTTDDFT(self, interaction_ao=None, field=None, *, xc=None, **kwargs):
        """
        Propagate with this reference's functional or select ``xc`` for dynamics
        alone. An override keeps the initial density and does not repeat SCF.
        """
        from pyqed.qchem.rttddft import RTTDDFT
        return RTTDDFT(self, interaction_ao=interaction_ao, field=field, xc=xc, **kwargs)

    def TDA(self):
        """
        Convenience constructor for linear-response TDA.
        """
        from pyqed.qchem.tddft import TDA
        return TDA(self)

    def TDDFT(self):
        """
        Convenience constructor for linear-response TDDFT.
        """
        from pyqed.qchem.tddft import TDDFT
        return TDDFT(self)
