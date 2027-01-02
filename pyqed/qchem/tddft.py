#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Linear-response restricted TDA/TDDFT for native pyqed mean-field objects.
"""

import numpy as np
from scipy.linalg import eigh

from .dft.scf import ensure_grid_for_xc
from .dft.xc import eval_fxc, hybrid_coeff, xc_type


def _uses_hybrid_gradient(mf):
    from ._libxc import B3LYP_NAMES, RANGE_PARAMETERS

    xc = getattr(mf, 'xc', '').lower()
    return xc in B3LYP_NAMES or xc in RANGE_PARAMETERS


class _Gradients:
    """
    Analytic nuclear gradients for native ``pyqed.qchem.tddft`` excited states.

    Notes
    -----
    Native pure-LDA TDA/TDDFT uses analytic orbital adjoints. B3LYP,
    B3LYP5 and CAM-B3LYP use CPKS response via
    :mod:`pyqed.qchem.dft.hybrid_response`.
    Both include moving-grid and third XC derivatives. See
    ``pyqed.qchem.tddft_grad`` for restrictions and the adaptation of Furche and
    Ahlrichs, JCP 117, 7433 (2002), doi:10.1063/1.1508368.
    ``backend='pyscf'`` is an explicit reference calculation, not the native
    energy derivative. Native PWA couplings share the native CPKS derivatives.
    """

    def __init__(self, td, backend='native'):
        if backend not in ('native', 'pyscf'):
            raise ValueError("Gradient backend must be 'native' or 'pyscf'.")
        self.base = td
        self.backend = backend

    def _build_mirror(self):
        try:
            from pyscf import dft as pyscf_dft
            from pyscf import tdscf as pyscf_tdscf
        except Exception as exc:
            raise NotImplementedError(
                "The PySCF reference gradient requires a local PySCF installation."
            ) from exc

        mol = self.base.mol
        if not hasattr(mol, 'topyscf'):
            raise NotImplementedError(
                "Analytic excited-state gradients require a pyqed Molecule with topyscf()."
            )

        pmol = mol.topyscf()
        if hasattr(self.base._scf, 'xc'):
            mf = pyscf_dft.RKS(pmol)
            mf.xc = self.base._scf.xc
        else:
            from pyscf import scf
            mf = scf.RHF(pmol)
        mf.verbose = 0
        mf.conv_tol = min(getattr(self.base._scf, 'conv_tol', 1e-9), 1e-9)

        dm0 = getattr(self.base._scf, 'dm', None)
        if dm0 is not None:
            permutation = mol.pyscf_ao_permutation(pmol)
            inverse = np.argsort(permutation)
            mf.kernel(dm0=np.asarray(dm0)[np.ix_(inverse, inverse)])
        else:
            mf.kernel()
        if not mf.converged:
            raise RuntimeError('SCF mirror did not converge at the trajectory geometry.')

        if self.base.response_method == 'tda':
            td = pyscf_tdscf.TDA(mf)
        else:
            td = pyscf_tdscf.TDDFT(mf)

        target_states = len(self.base.e) if getattr(self.base, 'e', None) is not None else 1
        td.nstates = target_states
        td.kernel()
        if not np.all(td.converged):
            raise RuntimeError('TDDFT mirror did not converge at the trajectory geometry.')

        from .tddft_nac import _assign_roots, _response_overlap
        self._mirror_order, _ = _assign_roots(_response_overlap(self.base, td))

        return mf, td

    def run(self, state=1, atmlst=None):
        if self.backend == 'native' and _uses_hybrid_gradient(self.base._scf):
            from .dft.hybrid_response import gradient
            from .excited_derivatives import _gradient_atoms
            result = gradient(self.base, state, _gradient_atoms(self.base, state, atmlst))
            if not np.all(np.isfinite(result)):
                raise FloatingPointError('Nonfinite analytic excited-state derivative.')
            return result
        if state == 0:
            return self.base._scf.grad(atmlst=atmlst)

        if self.backend == 'native':
            from .tddft_grad import excited_state_gradients
            grad = excited_state_gradients(self.base)[state]
            return grad.copy() if atmlst is None else grad[atmlst]

        mf, td = self._build_mirror()
        if state > len(td.e):
            raise ValueError(
                f"Requested excited state {state} but only {len(td.e)} states are available."
            )
        grad = td.nuc_grad_method().kernel(state=int(self._mirror_order[state]), atmlst=atmlst)
        return np.asarray(grad, dtype=float)



def _eig_hermitian(a, nstates=None):
    e, x = eigh(a)
    if nstates is not None:
        e = e[:nstates]
        x = x[:, :nstates]
    return e, x


def _ov_blocks(mf):
    if mf.mo_energy is None or mf.mo_coeff is None or mf.mo_occ is None:
        raise ValueError("Run SCF before constructing TDA/TDDFT.")
    mo_energy = np.asarray(mf.mo_energy)
    mo_coeff = np.asarray(mf.mo_coeff)
    mo_occ = np.asarray(mf.mo_occ)

    occidx = np.where(mo_occ > 0)[0]
    viridx = np.where(mo_occ == 0)[0]

    orbo = mo_coeff[:, occidx]
    orbv = mo_coeff[:, viridx]
    return mo_energy, mo_coeff, occidx, viridx, orbo, orbv


def _lda_kernel_ovov(mf, orbo, orbv):
    grid = ensure_grid_for_xc(mf.mol, mf.grid, mf.xc)
    rho = np.einsum('gu,uv,gv->g', grid.ao, mf.dm, grid.ao, optimize=True).real
    fxc = eval_fxc(rho, mf.xc)

    rho_o = np.einsum('gu,ui->gi', grid.ao, orbo, optimize=True)
    rho_v = np.einsum('gu,ua->ga', grid.ao, orbv, optimize=True)
    dim = orbo.shape[1]*orbv.shape[1]
    kernel = np.zeros((dim, dim))
    for start in range(0, len(rho), 512):
        s = slice(start, start+512)
        pairs = (rho_o[s, :, None]*rho_v[s, None, :]).reshape(len(rho_o[s]), dim)
        kernel += pairs.T @ ((2*grid.weights[s]*fxc[s])[:, None]*pairs)
    return kernel.reshape(orbo.shape[1], orbv.shape[1], orbo.shape[1], orbv.shape[1])


def _dense_eri(mol):
    eri = getattr(mol, 'eri', None)
    if eri is not None:
        return eri

    eri_s4 = getattr(mol, 'eri_s4', None)
    if eri_s4 is not None:
        from pyqed.qchem.basis import unpack_eri_s4

        return unpack_eri_s4(eri_s4, mol.nao)

    eri_s8 = getattr(mol, 'eri_s8', None)
    if eri_s8 is not None:
        from pyqed.qchem.basis import unpack_eri_s8

        return unpack_eri_s8(eri_s8, mol.nao)

    raise ValueError("TDDFT requires mol.eri, mol.eri_s4, or mol.eri_s8.")


def _pcm_kernel_ovov(mf, solvent):
    """
    Singlet PCM response kernel in the occupied-virtual basis.

    The native TDDFT matrices use the same spin-adapted singlet convention as
    the Coulomb term in ``get_ab``.  The PCM response is a direct density
    response and therefore contributes the same ``ovov`` block to A and B.
    """
    _, _, _, _, orbo, orbv = _ov_blocks(mf)
    nocc = orbo.shape[1]
    nvir = orbv.shape[1]

    kernel = np.empty((nocc, nvir, nocc, nvir), dtype=float)
    for j in range(nocc):
        for b in range(nvir):
            dm_jb = np.einsum("p,q->pq", orbo[:, j], orbv[:, b].conj(), optimize=True)
            v_jb = solvent._B_dot_x(dm_jb)
            kernel[:, :, j, b] = np.einsum(
                "pi,pq,qa->ia",
                orbo.conj(),
                v_jb,
                orbv,
                optimize=True,
            ).real
    return 2.0 * kernel


def _response_integrals(mol, left, right, other_left, other_right):
    """MO integral blocks for the explicitly dense response reference."""
    from .basis import mo_pair_factors

    factors = getattr(mol, "eri_factors", None)
    if factors is not None:
        first = mo_pair_factors(factors, left, right)
        second = mo_pair_factors(factors, other_left, other_right)
        return np.einsum("Pij,Pkl->ijkl", first, second, optimize=True)
    return np.einsum(
        "pqrs,pi,qj,rk,sl->ijkl",
        _dense_eri(mol),
        left,
        right,
        other_left,
        other_right,
        optimize=True,
    )


def get_ab(mf):
    """
    Restricted singlet A/B matrices for linear-response TDDFT.

    Notes
    -----
    Supports RHF (TDHF) and RKS with LDA, GGA, global hybrids including
    B3LYP, and CAM-B3LYP. GGA and hybrid kernels use the same blocked
    response action as the matrix-free solver.
    """
    if hasattr(mf, 'xc') and xc_type(mf.xc) == 'GGA':
        from types import SimpleNamespace
        from .transition_response import TransitionResponse
        response = TransitionResponse(SimpleNamespace(_scf=mf))
        dim = response.no*response.nv
        ka, kb = response.kernels(np.eye(dim))
        ka.flat[::dim+1] += response.gap
        shape = (response.no, response.nv, response.no, response.nv)
        return ka.reshape(shape), kb.reshape(shape)

    mo_energy, mo_coeff, occidx, viridx, orbo, orbv = _ov_blocks(mf)
    nocc = len(occidx)
    nvir = len(viridx)

    e_ia = mo_energy[viridx] - mo_energy[occidx, None]
    a = np.diag(e_ia.ravel()).reshape(nocc, nvir, nocc, nvir)
    b = np.zeros_like(a)

    eri_iajb = _response_integrals(mf.mol, orbo, orbv, orbo, orbv)
    a += 2.0 * eri_iajb
    b += 2.0 * eri_iajb

    hyb = 0.0
    if hasattr(mf, 'xc'):
        hyb = hybrid_coeff(mf.xc)
    elif mf.__class__.__name__.lower() == 'rhf':
        hyb = 1.0

    if hyb != 0.0:
        eri_ijab = _response_integrals(mf.mol, orbo, orbo, orbv, orbv)
        a -= hyb * np.transpose(eri_ijab, (0, 2, 1, 3))

        eri_jaib = _response_integrals(mf.mol, orbo, orbv, orbo, orbv)
        b -= hyb * np.transpose(eri_jaib, (2, 1, 0, 3))

    if hasattr(mf, 'xc'):
        xctype = xc_type(mf.xc)
        if xctype == 'LDA':
            kxc = _lda_kernel_ovov(mf, orbo, orbv)
            a += kxc
            b += kxc
        else:
            raise NotImplementedError(
                f"Linear-response TDDFT does not support the {xctype} kernel for '{mf.xc}'."
            )

    return a, b


class TDA:
    """
    Restricted singlet TDA on top of RHF or native RKS references.

    Call :meth:`nac` after :meth:`run` for current-geometry couplings. The
    attached evaluator uses pure-LDA orbital adjoints or B3LYP/B3LYP5/CAM-B3LYP
    CPKS response. It adapts the PWA equations of Zhang and Herbert,
    J. Chem. Phys. 142, 064109 (2015), doi:10.1063/1.4907376.  Analytic
    integral, grid, and orbital-response derivatives are obtained internally
    from the same electronic-structure calculation as the forces. Exact and
    CD/RI ERIs are supported for real closed-shell isolated roots.
    CAM-B3LYP supports exact or separately RI-fitted short-range exchange.
    Other GGAs/hybrids, solvent and embedding are unsupported. CD/RI response is
    local to fixed pivots/rank; see ``eri_response``. Uniform translation
    is projected out; quadratic transition-density terms are omitted.
    Full quadratic response is unavailable in the molecular scanner.
    Overlap NACs are TDA-only, including for RHF references.
    """

    def __init__(self, mf):
        self._scf = mf
        self.mol = mf.mol
        self.backend = 'pyqed'
        self._nac_method = 'pwa'
        self._clear_solution()
        _, _, occidx, viridx, _, _ = _ov_blocks(mf)
        self.nocc = len(occidx)
        self.nvir = len(viridx)

    def _clear_solution(self):
        self.a = self.b = self.e = self.xy = self.nstates = None
        self._next_energy = self._reference_key = None
        self.solver_info = {}
        self._derivative_cache = None
        self._response_blocks = None
        self._geometry_scanner = None

    def _reference_state(self):
        from .dft.rks import RKS
        from .response import _electronic_key
        mf = self._scf
        if isinstance(mf, RKS):
            mf._require_current_scf()
            return _electronic_key(mf, extra=(getattr(mf, '_density_orbitals', None),))

    def _require_reference(self):
        if self._reference_key is not None and self._reference_key != self._reference_state():
            raise ValueError("The SCF solution changed. Run TDA/TDDFT again before taking derivatives.")

    def get_ab(self):
        a, b = get_ab(self._scf)
        solvent = getattr(self, "with_solvent", None)
        if solvent is not None:
            pcm_kernel = _pcm_kernel_ovov(self._scf, solvent)
            a = a + pcm_kernel
            b = b + pcm_kernel
            self.pcm_response_kernel = pcm_kernel
        self.a = a
        self.b = b
        return a, b

    def PCM(self, solvent_obj=None, dm=None, equilibrium_solvation=False, **kwargs):
        """
        Attach PCM linear response to TDA/TDDFT.

        By default this follows the non-equilibrium vertical-excitation
        convention and uses an optical dielectric for the fast solvent
        response.  Pass ``equilibrium_solvation=True`` to use the equilibrium
        dielectric from the supplied/reference solvent object.
        """
        from pyqed.qchem import solvent

        td = solvent.PCM(
            self,
            solvent_obj=solvent_obj,
            dm=dm,
            equilibrium_solvation=equilibrium_solvation,
        )
        for key, value in kwargs.items():
            setattr(td.with_solvent, key, value)
        return td

    def grad(self, state=1, *, atmlst=None, method='analytic', backend='native', **options):
        """Return the nuclear gradient of the total state energy.

        Use the current TDA/TDDFT solution. State 1 is the first excited
        state (default) and state 0 is the ground state. The result has
        shape ``(natom, 3)`` in hartree/bohr, or one row per zero-based
        atom in ``atmlst``, in the requested order. Full analytic excited-state
        gradients share the default PWA response with :meth:`nac` and
        reuse the ground gradient with ``mf.grad()`` on the same RKS reference. Set
        ``td.nac_method = None`` to compute gradients alone.
        Converge RKS again after changing molecular or grid inputs. Repeat
        the TD solve after every new RKS solution.

        The native analytic method uses orbital adjoints for pure LDA.
        For a root-followed numerical check, ``method='finite_difference'``
        accepts ``step`` (bohr), ``min_overlap`` and ``gap_tolerance`` (hartree).
        ``backend='pyscf'`` selects an external excited-state reference.

        For B3LYP, B3LYP5 and CAM-B3LYP, singlet TDA/TDDFT gradients adapt
        Furche and Ahlrichs (JCP 117, 7433, doi:10.1063/1.1508368) using
        CPKS and Libxc third derivatives. Verified Cartesian reflections
        reduce the XC matrix on symmetric atom-centered grids. With two
        Cholesky RI fits, the solver can build and factor CPKS in common
        reflection sectors and return the solution in the input MO basis.
        For a few full TDDFT roots without sectors, two cached RI operators
        can instead serve state-pair adjoints. A block GMRES adaptation
        (Saad and Schultz, doi:10.1137/0907058) applies XC on the grid
        and checks the original equations with independent induced fields.
        On large atom-centered grids, a second, smaller quadrature can
        precondition GMRES. The full XC action, the final residual and
        all moving-grid derivatives use the requested quadrature.
        A stalled iteration retries with dense LU. Otherwise the driver
        uses forward CPKS for the requested nuclear directions.
        CAM-B3LYP includes the analytic short-range exchange derivative
        at fixed omega. With short-range RI, the erfc metric and moving
        auxiliary basis enter
        at fixed metric rank and screening mask (Weigend RI-K adaptation,
        doi:10.1039/B204199P).
        With molecular symmetry enabled, the two-fit CAM-B3LYP driver
        checks grid and state symmetry before reusing nuclear directions.
        Matching full-range and short-range bases share a derivative
        shell pass. Each fit keeps its own metric and screening mask.
        With cached spherical Cholesky fits, each atomic displacement
        uses only moving auxiliary rows and AO pairs, retaining both
        terms of the metric response. Large state-pair adjoints use
        auxiliary panels to bound their packed weights to 768 MiB.
        Requires isolated roots and a real closed-shell, full-rank gas-phase
        reference. Hybrid response records ``cpks``, ``directions``, ``max_cpks_residual``
        and ``minimum_gap`` (hartree) in ``td.solver_info['derivatives']``.
        The CPKS check scales each residual by max(1, RHS norm) and
        requires at most 1e-9. Root isolation uses a 1e-7 hartree cutoff.
        """
        from .excited_derivatives import _gradient_atoms

        if self.e is None or self.xy is None:
            raise ValueError("Run TDA/TDDFT before requesting gradients.")
        self._require_reference()
        atoms = _gradient_atoms(self, state, atmlst)
        if method == 'finite_difference':
            if backend != 'native':
                raise ValueError('Finite-difference forces use the native Hamiltonian only.')
            from .excited_derivatives import _finite_difference_gradient
            return _finite_difference_gradient(self, state, atoms, **options)
        if method != 'analytic':
            raise ValueError('method must be analytic or finite_difference.')
        if options:
            raise TypeError(f"Unexpected analytic gradient options: {', '.join(options)}")
        if backend == 'native' and self.nac_method == 'pwa':
            from .tddft_nac import _shared_gradient
            gradient = _shared_gradient(self, state, atoms)
            if gradient is not None:
                return gradient
        return _Gradients(self, backend=backend).run(state, None if atmlst is None else atoms)

    @property
    def response_method(self):
        return getattr(self, '_response_method', 'tddft' if isinstance(self, TDDFT) else 'tda')

    @property
    def nac_method(self):
        """Couplings for nac() and new scanners: 'pwa', TDA 'overlap_fd', or None."""
        return self._nac_method

    @nac_method.setter
    def nac_method(self, method):
        if isinstance(method, str):
            method = method.lower()
        if method == 'quadratic':
            raise NotImplementedError("Molecular quadratic-response NACs are unavailable.")
        if method == 'overlap_fd' and self.response_method != 'tda':
            raise NotImplementedError("overlap_fd requires TDA. Use 'pwa' for full TDDFT.")
        if method not in ('pwa', 'overlap_fd', None):
            raise ValueError("nac_method must be 'pwa', 'overlap_fd', or None.")
        self._nac_method = method
        self._derivative_cache = None
        self._geometry_scanner = None

    def nac(self, *, nstates=None):
        """Return derivative couplings for the solved states at this geometry.

        The array has shape ``(nstates, nstates, 3*natom)`` in inverse bohr.
        The optional count includes the ground state at index zero. By
        default all solved roots are included. Analytic PWA shares a
        response with :meth:`grad` for the current solution. Set ``td.nac_method`` to
        ``'overlap_fd'`` for numerical TDA overlaps or ``None`` for zeros.
        Repeat the TD solve if the underlying RKS solution changes.
        A small gap amplifies numerical errors. Check convergence with
        respect to the grid and SCF and TD tolerances, and align phases
        before comparing couplings from different solutions.
        Use ``td.evaluate(coords)`` for energies, gradients and couplings
        together at another geometry.

        ``'pwa'`` selects analytic LDA, B3LYP, B3LYP5 or CAM-B3LYP response for
        isolated real restricted singlet roots (exact or CD/RI ERIs).
        It adapts Zhang--Herbert Eq. (33), JCP 142, 064109 (2015),
        doi:10.1063/1.4907376, omitting quadratic transition-density terms
        and projecting out uniform translation, not implementing full ETFs.
        Hybrids share the gradient's CPKS response and include both
        X/Y amplitudes and moving-grid derivatives. They use the same grid
        reflection checks as :meth:`grad` for the XC matrix. CAM-B3LYP (Yanai,
        Tew and Handy, doi:10.1016/j.cplett.2004.06.011) uses 19% short-
        and 65% long-range exchange at fixed omega = 0.33 bohr^-1.
        With ``eri='ri', options={'short_range_exchange': 'ri'}`` the
        erfc fit is differentiated at fixed rank and screening mask,
        including auxiliary motion (adapted RI-K, doi:10.1039/B204199P).
        For symmetry-equivalent atoms the two-fit driver applies both
        state signs and the Cartesian transformation to each coupling.
        The shared RI response reconstructs equivalent auxiliary centers
        with each fit's screening mask and retains both exchange permutations.
        As in :meth:`grad`, cached spherical Cholesky fits contract
        the moving AO pairs and auxiliary rows directly. Common reflection
        sectors can serve CPKS and the neighboring-root check. For few
        roots, transition fields and state-pair Fock projections reuse
        the same occupied and virtual amplitude products in both fits.
        Ground-to-excited PWA connections reuse the transition fields
        when the full-grid CPKS residual passes. Otherwise the block
        solve refines those connections along with the state pairs.
        Other GGAs/hybrids, solvent and embedding are unsupported. CD/RI factor
        response is local to fixed pivots/rank; see ``eri_response``.
        """
        from .tddft_nac import nac
        self._require_reference()
        return nac(self, nstates=nstates)

    def _get_geometry_scanner(self):
        if self.e is None:
            raise ValueError("Run TDA/TDDFT before using it as a scanner.")
        if any(getattr(obj, 'with_solvent', None) is not None
               for obj in (self, self._scf)):
            raise NotImplementedError(
                'Molecular TDDFT scanners do not support PCM response/forces yet.'
            )
        if self._geometry_scanner is None:
            from pyqed.namd.mf import _TDDFTScanner

            if getattr(self._scf, 'mm_mol', None) is not None:
                raise NotImplementedError('Pass fixed point charges through the molecular scanner.')
            grid = getattr(self._scf, 'grid', None)
            if grid is not None and not getattr(grid, 'moves_with_atoms', False):
                raise NotImplementedError('Molecular scanners require an atom-centered moving DFT grid.')
            self._geometry_scanner = _TDDFTScanner(
                self.mol,
                nstates=self.nstates,
                xc=getattr(self._scf, 'xc', None),
                method=self.response_method,
                nac_method='analytic' if self.nac_method == 'pwa' else self.nac_method or 'none',
                reference_td=self,
                point_charge_coords=getattr(self._scf, '_embedding_coords', None),
                point_charges=getattr(self._scf, '_embedding_charges', None),
            )
        return self._geometry_scanner

    def evaluate(self, coords):
        """Return total energies, gradients, and NACs at ``coords``."""
        return self._get_geometry_scanner().evaluate(coords)

    def __call__(self, coords):
        return self.evaluate(coords)

    def as_scanner(self, *, with_nac=None):
        """Return this geometry evaluator, or a fresh trajectory scanner with with_nac=True."""
        if with_nac is None:
            return self
        return self._get_geometry_scanner().as_scanner(with_nac=with_nac)

    def normal_modes(self, mass=None, *, workers=None, cache_dir=None):
        """Ground-state modes normalized in electron-mass atomic units."""
        return self._get_geometry_scanner().normal_modes(mass=mass, workers=workers, cache_dir=cache_dir)

    def point_data(self, coords):
        return self._get_geometry_scanner().point_data(coords)

    def validate_surface_hopping(self):
        if self.nac_method is None:
            raise ValueError("Surface hopping requires td.nac_method = 'pwa' or TDA 'overlap_fd'.")
        self._get_geometry_scanner()

    def state_overlap(self, coords_ref, coords_other, ref_data=None, other_data=None):
        return self._get_geometry_scanner().state_overlap(
            coords_ref, coords_other, ref_data=ref_data, other_data=other_data)

    def _contract_multipole(self, ints, hermi=True, xy=None):
        """
        Contract a spin-independent one-electron operator with TD amplitudes.

        This follows the restricted singlet convention used by PySCF:
        Hermitian operators contract with ``X + Y`` and anti-Hermitian
        operators with ``X - Y``.  The factor of two is the spin trace.
        """
        if xy is None:
            xy = self.xy
        if xy is None:
            raise ValueError("Run TDDFT/TDA before requesting transition moments.")

        ints = np.asarray(ints)
        if ints.ndim == 2:
            ints = ints.reshape((1,) + ints.shape)
        elif ints.ndim == 3 and ints.shape[0] != 3 and ints.shape[-1] == 3:
            ints = np.moveaxis(ints, -1, 0)
        if ints.ndim != 3:
            raise ValueError("Operator integrals must have shape (nao, nao) or (ncomp, nao, nao).")

        _, _, _, _, orbo, orbv = _ov_blocks(self._scf)
        ints_ov = np.einsum('xpq,pi,qa->xia', ints, orbo, orbv.conj(), optimize=True)

        values = []
        for x, y in xy:
            x = np.asarray(x)
            y = np.asarray(y)
            norm = np.vdot(x, x).real - np.vdot(y, y).real
            if norm <= 0.0:
                raise ValueError("TD amplitudes have non-positive RPA norm.")
            scale = np.sqrt(0.5 / norm)
            amp = scale * (x + y if hermi else x - y)
            values.append(2.0 * np.einsum('xia,ia->x', ints_ov, amp, optimize=True))
        values = np.asarray(values)
        return values[:, 0] if values.shape[1] == 1 else values

    def transition_dipole(self, center=None):
        """
        Length-gauge transition dipole moments in the PySCF convention.

        The returned operator is the position operator ``r - center`` rather
        than the electronic dipole ``-r``.
        """
        if center is None:
            center = self.mol.nuc_charge_center()
        ints = self.mol.moment_integral(center=np.asarray(center, dtype=float))
        return self._contract_multipole(ints, hermi=True)

    def kick_response(self, times, strength=1e-4, axis='x'):
        """Return the induced electronic dipole (ntime, 3) in atomic units.

        Spectral form of Kubo linear response (doi:10.1143/JPSJ.12.570)
        for the real singlet roots computed by this TDA or TDDFT run.
        Uses the same exp(-i strength mu_axis) kick as RTTDDFT, with
        elapsed times since the kick. Only the computed roots contribute.
        No broadening, permanent dipole or nonlinear terms are included.
        """
        from .rttdhf import _axis_to_index

        times = np.asarray(times, dtype=float)
        if times.ndim != 1 or not np.isfinite(times).all() or np.any(times < 0):
            raise ValueError("Expected finite nonnegative elapsed times in one dimension.")
        if not isinstance(axis, str) and axis not in (0, 1, 2):
            raise ValueError("Expected a Cartesian kick axis.")
        index = _axis_to_index(axis)
        if np.ndim(strength) or not np.isrealobj(strength) or not np.isfinite(strength):
            raise ValueError("Kick strength must be a finite real scalar.")
        mu = self.transition_dipole()
        # The two position matrix elements cancel the electronic charge signs.
        weights = mu[:, index, None] * mu
        return -2 * strength * (np.sin(np.outer(times, self.e)) @ weights)

    def transition_magnetic_dipole(self, center=None, convention='standard'):
        """
        Transition magnetic dipole moments.

        By default this follows the standard orbital magnetic-dipole
        convention, ``-0.5 * r x grad``.  Use ``convention='pyscf'`` or
        ``'raw'`` to reproduce PySCF's unhalved transition-vector convention.
        """
        if center is None:
            center = self.mol.nuc_charge_center()
        ints = self.mol.magnetic_dipole_integral(
            center=np.asarray(center, dtype=float),
            convention=convention,
        )
        return self._contract_multipole(ints, hermi=False)

    def _run_for_derivatives(self, nstates):
        """Solve the upper neighbour with the requested roots, outside the tracked set."""
        if nstates >= self.nocc * self.nvir:
            return self.run(nstates)
        self._run(nstates + 1, tolerance=1e-10, neighbor=False)
        self._save_neighbor()
        return self

    def _save_neighbor(self):
        """Keep a checked isolation energy out of the public state list."""
        self.solver_info['neighbor_residual'] = float(self.solver_info['response_residuals'][-1])
        self._next_energy = self.e[-1]
        self.e = self.e[:-1]
        self.xy.pop()
        self.nstates = len(self.e) + 1
        if 'locked_roots' in self.solver_info:
            self.solver_info['locked_roots'] = min(len(self.e), self.solver_info['locked_roots'])
        for key in ('response_residuals', 'residual_norms', 'projected_residual_norms', 'energy_change'):
            if key in self.solver_info:
                self.solver_info[key] = self.solver_info[key][:-1]

    def run(self, nstates=None, *, solver='davidson', tolerance=1e-9,
            iterations=200, space=None):
        """Solve selected roots without building full A/B (default: three roots).

        Uses blocked Casida response (1995, doi:10.1142/9789812830586_0005)
        and restarted Davidson (1975, doi:10.1016/0021-9991(75)90065-0).
        These are adaptations, not reproductions of reference software.
        Real singlet LDA/GGA, global hybrids, CAM-B3LYP and TDHF; CD/RI accuracy is inherited
        from the SCF integral representation. Full pure-LDA TDDFT uses the
        Hermitian squared-frequency equation and requires positive gaps and
        selected squared roots. This is not a complete stability analysis.
        TDHF and full hybrid TDDFT normally use nonsymmetric Davidson.
        Neither solver guarantees completeness. For two CAM-B3LYP RI fits,
        reuse bounded A+B and A-B blocks when the discrete grid and both
        fits admit the same reflections. Stable sector Casida solutions seed
        one global Davidson solve. Without sectors, bounded J/K matrices
        can be shared with CPKS while XC stays matrix-free during Davidson.
        For a few low roots, a positive A-B and positive gap-plus-J/K
        preconditioner allow a Hermitian solve including the upper neighbor.
        Check roots with the unreduced action and use it
        throughout if the reduction is unavailable or fails this check.
        Solver failures raise without a dense or external-solver fallback.
        ``solver='dense'`` explicitly requests the reference implementation.
        ``get_ab()`` explicitly materializes matrices for diagnostics.
        """
        return self._run(nstates, solver=solver, tolerance=tolerance,
                         iterations=iterations, space=space, neighbor=True)

    def _run(self, nstates, *, solver='davidson', tolerance, iterations=200, space=None, neighbor):
        self._clear_solution()
        self._reference_key = self._reference_state()
        if solver == 'dense':
            return self._run_dense(nstates)
        if solver != 'davidson':
            raise ValueError("solver must be 'davidson' or 'dense'")
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('tolerance must be finite and positive.')
        if (isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer))
                or iterations < 1):
            raise ValueError('iterations must be a positive integer.')
        from .transition_response import TransitionResponse, _orbital_block_action, _orbital_block_guess
        dim = self.nocc*self.nvir
        roots = min(3, dim) if nstates is None else nstates
        if isinstance(roots, bool) or int(roots) != roots or not 1 <= roots <= dim:
            raise ValueError('nstates must be between 1 and nocc*nvir')
        roots = int(roots)
        self.a = self.b = None
        self._response_method = 'tddft' if isinstance(self, TDDFT) else 'tda'
        response = TransitionResponse(self)
        tda = self._response_method == 'tda'
        direct = response.tda if tda else response.rpa
        controls = dict(tolerance=tolerance, iterations=iterations, space=space)
        # Retain one more candidate for the derivative isolation check.
        count = min(dim, roots + 1)
        blocks = response._davidson_blocks(self._scf, count)
        sectors = blocks is not None
        if not sectors:
            blocks = response._davidson_jk(self._scf)
        if blocks is None:
            return self._solve_davidson(roots, response.gap, direct, **controls,
                                        casida=None if response.exchange else response.casida)

        from .excited_orbital_response import (
            _GridResponse, _ITERATIVE_MIN_VO, _ResponseBlocks, _response_key,
        )
        gap = response.gap.reshape(self.nocc, self.nvir).T
        key = _response_key(self._scf, response.short_range)

        def check(vectors):
            return response._check_roots(direct, vectors)

        if (not sectors and not tda and dim >= _ITERATIVE_MIN_VO and np.all(gap > 0)
                and space is None and roots <= (3 if neighbor else 4)):
            # Share the preconditioner with CPKS. Check the upper neighbor
            # in the same global solve as the requested roots.
            plus = _GridResponse(self._scf, response.co, response.cv,
                                 response.xc_hessian, gap, blocks[0])
            target = count if neighbor else roots
            tol = min(1.e-10, tolerance)
            solution = plus.casida(blocks[1], target, tol, iterations)
            plus.projections = None
            if solution is not None:
                solved = self._store_solution(*solution, check, direct, tol)
                if solved is not None:
                    if target > roots:
                        self._save_neighbor()
                    self._response_blocks = _ResponseBlocks(key, plus.jk, factor=plus.factor)
                    self.solver_info['ri_response_bytes'] = plus.jk.nbytes + plus.factor[0].nbytes
                    return self
            del plus, solution
        guess = _orbital_block_guess(gap, *blocks, count, tda=tda) if sectors else None
        action = _orbital_block_action(gap, *blocks, tda=tda,
                                       grid=None if sectors else response._grid_action)
        solved = self._solve_davidson(roots, response.gap, action, guess=guess, check=check, **controls)
        if solved is None:
            del blocks, action, guess
            self._solve_davidson(roots, response.gap, direct, **controls)
            self.solver_info['response_blocks_rejected' if sectors else 'ri_response_rejected'] = True
            return self
        self._response_blocks = _ResponseBlocks(key, *blocks, guess)
        if sectors:
            self.solver_info['response_block_sizes'] = tuple(map(len, blocks[0].parts))
        else:
            self.solver_info['ri_response_bytes'] = sum(m.nbytes for m in blocks)
        return self

    def _solve_davidson(self, roots, gap, action, *, tolerance, iterations=200,
                        space=None, casida=None, check=None, guess=None):
        """Use the same root selection and residual checks for a derivative probe."""
        from pyqed.linalg import davidson, davidson_nonsymmetric
        from ._libxc import RANGE_PARAMETERS
        full = self.response_method == 'tddft'
        if guess is not None:
            guess = guess[:, :roots]
        elif (getattr(self._scf, 'xc', '').lower() in RANGE_PARAMETERS
              and getattr(self.mol, 'eri_factors', None) is not None and np.all(gap > 0)):
            # With no sector solves the lowest orbital gaps alone may all
            # miss a low state. Add a trial spanning the other transitions.
            guess = np.zeros((len(gap) * (2 if full else 1), 1))
            guess[:len(gap), 0] = 1. / gap
        controls = dict(tolerance=tolerance, iterations=iterations, space=space, guess=guess)
        if full and casida is None:
            e, v, info = davidson_nonsymmetric(lambda x: action(x[:, None])[:, 0],
                roots, diag=np.r_[gap, -gap], matmat=action,
                selection='positive_real', **controls)
            pivots = v[np.argmax(abs(v), axis=0), np.arange(v.shape[1])]
            v *= np.exp(-1j*np.angle(pivots))
            if np.max(abs(e.imag)) > 1e-8 or np.max(abs(v.imag)) > 1e-7:
                raise ValueError('Complex TDHF roots or amplitudes are unsupported.')
            e, v = e.real, v.real
            x, y = np.split(v, 2)
        else:
            if full and np.any(gap <= 0):
                raise ValueError('Casida response requires positive orbital gaps.')
            diagonal = gap**2 if full else gap
            apply = casida if full else action
            e, v, info = davidson(lambda x: apply(x[:, None])[:, 0], roots,
                diag=diagonal, matmat=apply, dtype=float, backend='compiled', **controls)
            if full:
                if np.any(e <= 0):
                    raise ValueError('Nonpositive squared TDDFT frequency: unstable reference.')
                e = np.sqrt(e)
                plus = np.sqrt(gap[:, None]/e)*v
                minus = np.sqrt(e/gap[:, None])*v
                x, y = (plus+minus)/2, (plus-minus)/2
            else:
                x, y = v, np.zeros_like(v)
        return self._store_solution(e, x, y, info, check, action, tolerance)

    def _store_solution(self, e, x, y, info, check, action, tolerance):
        """Publish only roots verified in the original unsquared equations."""
        roots = len(e)
        vectors = np.vstack((x, y)) if self.response_method == 'tddft' else x
        residual = (action if check is None else check)(vectors) - vectors*e
        residuals = np.linalg.norm(residual, axis=0)/np.maximum(1., np.linalg.norm(vectors, axis=0))
        if check is not None and not np.all(residuals <= tolerance):
            return None
        if not np.all(residuals <= max(10*tolerance, 1e-10)):
            raise RuntimeError(f'TD response residual check failed: {residuals}')
        self.e = e
        self.xy = [(x[:, k].reshape(self.nocc, self.nvir), y[:, k].reshape(self.nocc, self.nvir)) for k in range(roots)]
        self.solver_info = dict(info, response_residuals=residuals)
        self.nstates = roots+1
        self._geometry_scanner = None
        return self

    def _run_dense(self, nstates=None):
        self._response_method = 'tda'
        a, _ = self.get_ab()
        dim = self.nocc * self.nvir
        e, x = _eig_hermitian(a.reshape(dim, dim), nstates=nstates)
        self.e = e
        self.xy = [
            (x[:, i].reshape(self.nocc, self.nvir), np.zeros((self.nocc, self.nvir)))
            for i in range(x.shape[1])
        ]
        self.nstates = len(self.e) + 1
        self._geometry_scanner = None
        return self


class TDDFT(TDA):
    """
    Restricted singlet linear-response TDDFT.

    The adiabatic Casida equations (doi:10.1142/9789812830586_0005) use
    the reference's semilocal Hessian and hybrid exchange in both blocks.
    B3LYP and B3LYP5 use 20% full-range exchange (Stephens et al.,
    doi:10.1021/j100096a001). CAM-B3LYP uses the fixed range separation
    of Yanai, Tew and Handy (doi:10.1016/j.cplett.2004.06.011).
    For symmetric double RI fits, sector Casida solutions can initialize
    global harmonic Davidson (Morgan, doi:10.1016/0024-3795(91)90381-6).
    Without those sectors, a pair of projected J/K matrices can be
    shared with the hybrid CPKS and neighboring-root calculations when
    both fit within 384 MiB. Davidson then applies XC on the grid.
    With positive A-B and a positive fitted preconditioner, a few low
    TDDFT roots and their upper neighbor can use a single Hermitian
    Davidson solve (doi:10.1016/0021-9991(75)90065-0). The final residual
    uses the original X/Y equations, full grid and both complete RI fits.
    This does not certify stability or the completeness of interior roots.
    These adaptations omit frequency dependence and XC memory.
    """

    def run(self, nstates=None, using_tda=False, **kwargs):
        if using_tda:
            self._clear_solution()
            # Keep the requested response method even on a TDDFT instance.
            tda = TDA(self._scf)
            tda.nac_method = self.nac_method
            if hasattr(self, 'with_solvent'):
                tda.with_solvent = self.with_solvent
            tda.run(nstates=nstates, **kwargs)
            self.__dict__.update(tda.__dict__)
            return self
        return super().run(nstates=nstates, **kwargs)

    def _run_dense(self, nstates=None):

        self._response_method = 'tddft'

        a, b = self.get_ab()
        dim = self.nocc * self.nvir
        a2 = a.reshape(dim, dim)
        b2 = b.reshape(dim, dim)
        ham = np.block([[a2, b2], [-b2, -a2]])
        e, vec = np.linalg.eig(ham)

        mask = (e.real > 1e-8) & (np.abs(e.imag) < 1e-7)
        e = e.real[mask]
        vec = vec[:, mask].real
        order = np.argsort(e)
        e = e[order]
        vec = vec[:, order]

        if nstates is not None:
            e = e[:nstates]
            vec = vec[:, :nstates]

        self.e = e
        self.xy = []
        for i in range(vec.shape[1]):
            x = vec[:dim, i].reshape(self.nocc, self.nvir)
            y = vec[dim:, i].reshape(self.nocc, self.nvir)
            self.xy.append((x, y))
        self.nstates = len(self.e) + 1
        self._geometry_scanner = None
        return self
