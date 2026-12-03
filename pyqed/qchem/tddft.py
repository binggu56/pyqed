#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Linear-response restricted TDA/TDDFT for native pyqed mean-field objects.
"""

import numpy as np
from scipy.linalg import eigh

from .dft.scf import ensure_grid_for_xc
from .dft.xc import eval_fxc, hybrid_coeff, xc_type


class Gradients:
    """
    Analytic nuclear gradients for native ``pyqed.qchem.tddft`` excited states.

    Notes
    -----
    The default differentiates native pure-LDA TDA/TDDFT energies analytically
    with orbital adjoints, including moving-grid and third XC derivatives. See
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
        self._mirror_scf = None
        self._mirror_td = None
        self._native_gradients = None

    def dump_flags(self):
        return self

    def _build_mirror(self):
        if self._mirror_td is not None:
            return self._mirror_scf, self._mirror_td

        try:
            from pyscf import dft as pyscf_dft
            from pyscf import tdscf as pyscf_tdscf
        except Exception as exc:
            raise NotImplementedError(
                "Analytic excited-state gradients for pyqed TDDFT currently require "
                "a local PySCF installation."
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

        self._mirror_scf = mf
        self._mirror_td = td
        return mf, td

    def run(self, state=1, atmlst=None):
        if state == 0:
            grad = self.base._scf.nuc_grad_method().run(atmlst=atmlst)
            return np.asarray(grad, dtype=float)

        if state < 0:
            raise ValueError("state must be >= 0.")

        if self.backend == 'native':
            if state > len(self.base.e):
                raise ValueError('Requested excited state is outside the computed roots.')
            if self._native_gradients is None:
                from .tddft_grad import excited_state_gradients
                self._native_gradients = excited_state_gradients(self.base)
            grad = self._native_gradients[state]
            return grad.copy() if atmlst is None else grad[list(atmlst)].copy()

        mf, td = self._build_mirror()
        if state > len(td.e):
            raise ValueError(
                f"Requested excited state {state} but only {len(td.e)} states are available."
            )
        grad = td.nuc_grad_method().kernel(state=int(self._mirror_order[state]), atmlst=atmlst)
        return np.asarray(grad, dtype=float)

    kernel = run


def _eig_hermitian(a, nstates=None):
    e, x = eigh(a)
    if nstates is not None:
        e = e[:nstates]
        x = x[:, :nstates]
    return e, x


def _ov_blocks(mf):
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
    This initial native implementation supports:
    - RHF references as TDHF (no XC kernel)
    - RKS references with LDA-family kernels (`lda`, `svwn`, etc.)

    GGA/global-hybrid and CAM-B3LYP kernels use the shared blocked response action.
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
                f"Linear-response TDDFT currently supports only LDA-family kernels, got '{mf.xc}'."
            )

    return a, b


class TDA:
    """
    Restricted singlet TDA on top of RHF or native RKS references.

    Nonadiabatic couplings are configured through :meth:`nac`.  The
    attached evaluator uses native pure-LDA orbital adjoints and implements
    an adaptation of the PWA equations of Zhang and Herbert,
    J. Chem. Phys. 142, 064109 (2015), doi:10.1063/1.4907376.  Analytic
    integral, grid, and orbital-response derivatives are obtained internally
    from the same electronic-structure calculation as the forces. Exact and
    CD/RI ERIs are supported for real closed-shell isolated roots;
    GGA/hybrids, solvent and embedding are unsupported. CD/RI response is
    local to fixed pivots/rank; see ``eri_response``. Uniform translation
    is projected out; quadratic transition-density terms are omitted.
    Full quadratic response is unavailable in the molecular scanner.
    Overlap NACs are TDA-only, including for RHF references.
    """

    def __init__(self, mf):
        self._scf = mf
        self.mol = mf.mol
        self.a = None
        self.b = None
        self.e = None
        self.xy = None
        self.nstates = None
        self.backend = 'pyqed'
        self._nac_mode = 'analytic'
        self._nac_approximation = 'pwa'
        self._geometry_scanner = None

        _, _, occidx, viridx, _, _ = _ov_blocks(mf)
        self.nocc = len(occidx)
        self.nvir = len(viridx)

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

    def nuc_grad_method(self, backend="pyscf"):
        return Gradients(self, backend=backend)

    def nuc_grad(self, backend='native'):
        return Gradients(self, backend=backend)

    @property
    def response_method(self):
        return getattr(self, '_response_method', 'tddft' if isinstance(self, TDDFT) else 'tda')

    def nac(self, approximation='pwa'):
        """Configure derivative couplings and return ``self``.

        ``'pwa'`` selects native analytic pure-LDA response (exact or CD/RI ERIs).
        It adapts Zhang--Herbert Eq. (33), JCP 142, 064109 (2015),
        doi:10.1063/1.4907376, omitting quadratic transition-density terms
        and projecting out uniform translation, not implementing full ETFs.
        GGA/hybrids, solvent, and embedding are unsupported. CD/RI factor
        response is local to fixed pivots/rank; see ``eri_response``.
        Full quadratic response is not
        implemented for molecular scanners and is rejected at setup. Use
        ``'overlap_fd'`` for TDA determinant-overlap couplings or ``None`` to turn
        couplings off.  Molecular geometry, orbitals, response amplitudes, and
        their analytic derivatives are taken from this TDDFT calculation.
        """
        if approximation is None or str(approximation).lower() == 'none':
            self._nac_mode = 'none'
        else:
            approximation = str(approximation).lower()
            if approximation == 'quadratic':
                raise NotImplementedError(
                    "Molecular quadratic-response NACs are unavailable; use nac('pwa')."
                )
            if approximation == 'overlap_fd':
                if self.response_method != 'tda':
                    raise NotImplementedError(
                        "overlap_fd requires TDA; full X/Y TDDFT must use nac('pwa')."
                    )
                self._nac_mode = 'overlap_fd'
            elif approximation == 'pwa':
                self._nac_mode = 'analytic'
                self._nac_approximation = approximation
            else:
                raise ValueError(
                    "NAC approximation must be 'pwa', 'quadratic', "
                    "'overlap_fd', or None."
                )
        self._geometry_scanner = None
        return self

    def _get_geometry_scanner(self):
        if self.e is None:
            raise ValueError("Run TDA/TDDFT before using it as a scanner.")
        if self._geometry_scanner is None:
            from pyqed.namd.mf import _TDDFTScanner

            if any(getattr(obj, 'with_solvent', None) is not None
                   for obj in (self, self._scf)):
                raise NotImplementedError(
                    'Molecular TDDFT scanners do not support PCM response/forces yet.'
                )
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
                nac_method=self._nac_mode,
                nac_approximation=self._nac_approximation,
                reference=self._scf,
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
        if self._nac_mode not in {"overlap_fd", "analytic"}:
            raise ValueError("TDDFT surface hopping requires td.nac('pwa') or TDA td.nac('overlap_fd').")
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

    def run(self, nstates=None, *, solver='davidson', tolerance=1e-9,
            iterations=200, space=None):
        """Solve selected roots without building A/B (default: three roots).

        Uses blocked Casida response (1995, doi:10.1142/9789812830586_0005)
        and restarted Davidson (1975, doi:10.1016/0021-9991(75)90065-0).
        These are adaptations, not reproductions of reference software.
        Real singlet pure LDA and TDHF only; CD/RI accuracy is inherited
        from the SCF integral representation. Full pure-LDA TDDFT uses the
        Hermitian squared-frequency equation and requires positive gaps and
        selected squared roots. This is not a complete stability analysis.
        TDHF uses nonsymmetric Davidson, without an interior-root completeness
        guarantee. Failures raise; no dense or external-solver fallback.
        ``solver='dense'`` explicitly requests the reference implementation.
        ``get_ab()`` explicitly materializes matrices for diagnostics.
        """
        if solver == 'dense':
            return self._run_dense(nstates)
        if solver != 'davidson':
            raise ValueError("solver must be 'davidson' or 'dense'")
        from pyqed.linalg import davidson, davidson_nonsymmetric
        from .transition_response import TransitionResponse
        dim = self.nocc*self.nvir
        roots = min(3, dim) if nstates is None else nstates
        if isinstance(roots, bool) or int(roots) != roots or not 1 <= roots <= dim:
            raise ValueError('nstates must be between 1 and nocc*nvir')
        roots = int(roots)
        self.a = self.b = None
        self._response_method = 'tddft' if isinstance(self, TDDFT) else 'tda'
        response = TransitionResponse(self)
        full = self._response_method == 'tddft'
        controls = dict(tolerance=tolerance, iterations=iterations, space=space)
        if full and response.exchange:
            action = response.rpa
            e, v, info = davidson_nonsymmetric(lambda x: action(x[:, None])[:, 0],
                roots, diag=np.r_[response.gap, -response.gap], matmat=action,
                selection='positive_real', **controls)
            pivots = v[np.argmax(abs(v), axis=0), np.arange(v.shape[1])]
            v *= np.exp(-1j*np.angle(pivots))
            if np.max(abs(e.imag)) > 1e-8 or np.max(abs(v.imag)) > 1e-7:
                raise ValueError('Complex TDHF roots or amplitudes are unsupported.')
            e, v = e.real, v.real
            x, y = np.split(v, 2)
        else:
            if full and np.any(response.gap <= 0):
                raise ValueError('Casida response requires positive orbital gaps.')
            action = response.casida if full else response.tda
            diagonal = response.gap**2 if full else response.gap
            e, v, info = davidson(lambda x: action(x[:, None])[:, 0], roots,
                diag=diagonal, matmat=action, dtype=float, backend='compiled', **controls)
            if full:
                if np.any(e <= 0):
                    raise ValueError('Nonpositive squared TDDFT frequency: unstable reference.')
                e = np.sqrt(e)
                plus = np.sqrt(response.gap[:, None]/e)*v
                minus = np.sqrt(e/response.gap[:, None])*v
                x, y = (plus+minus)/2, (plus-minus)/2
            else:
                x, y = v, np.zeros_like(v)
        residual = response.rpa(np.vstack((x, y))) - np.vstack((x, y))*e if full else response.tda(x)-x*e
        residuals = np.linalg.norm(residual, axis=0)/np.maximum(1., np.linalg.norm(np.vstack((x, y)), axis=0))
        if np.max(residuals) > max(10*tolerance, 1e-10):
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
    """

    def run(self, nstates=None, using_tda=False, **kwargs):
        if using_tda:
            # Keep the requested response method even on a TDDFT instance.
            tda = TDA(self._scf)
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
