#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real-time TDDFT propagation in an AO basis.
"""

from copy import copy

import numpy as np
from scipy.linalg import eigh, expm

from .ri_exchange import OccupiedRI
from .dft.range_separation import parameters, short_range_exchange
from .dft.xc import hybrid_coeff, needs_gradients

from .rttdhf import RTTDHF, gaussian_pulse


class RTTDDFT(RTTDHF):
    """
    Real-time TDDFT propagation starting from a converged RKS reference.

    Propagation uses a Löwdin-orthogonalized AO basis. Fixed steps support
    explicit midpoint and a one-build extrapolated midpoint predictor
    (see :meth:`run`). By default use the reference functional. Passing
    ``xc`` selects a different adiabatic functional for all energy and Fock
    evaluations without rerunning SCF. The initial density may then evolve
    even without a field. The reference and its integration grid are unchanged.

    Restricted, length-gauge propagation with no XC memory. ``alda`` denotes
    Slater exchange plus VWN5 correlation. ``lda`` is exchange only. Hybrids
    use instantaneous exchange with the functional's fixed fractions.
    With ``eri='ri', options={'short_range_exchange': 'ri'}`` on the molecule,
    SCF and propagation share a separate erfc-metric fit adapted from Weigend
    RI-K (doi:10.1039/B204199P). This adds auxiliary-basis error and supports
    fixed geometry only. CAM-B3LYP uses Yanai, Tew and Handy's parameters
    (doi:10.1016/j.cplett.2004.06.011).
    Meta-GGAs use ordinary kinetic energy density without a current correction
    (see Bates and Furche, doi:10.1063/1.4759080 for the gauge limitation).

    Additional Libxc functionals adapted here for adiabatic propagation:
    BP86 (doi:10.1103/PhysRevA.38.3098 and 10.1103/PhysRevB.33.8822),
    PW91 (10.1103/PhysRevB.46.6671), B3PW91 (10.1063/1.464913),
    ωB97X (10.1063/1.2834918), LC-ωPBE (10.1063/1.2409292),
    TPSS (10.1103/PhysRevLett.91.146401), SCAN (10.1103/PhysRevLett.115.036402),
    r²SCAN (10.1021/acs.jpclett.0c02405), M06-2X (10.1007/s00214-007-0310-x).
    """

    def __init__(self, mf, interaction_ao=None, field=None, s_thresh=1e-12, *, xc=None):
        if mf.mo_coeff is None or mf.dm is None:
            raise ValueError("Run RKS before starting real-time TDDFT.")
        super().__init__(mf, interaction_ao=interaction_ao, field=field, s_thresh=s_thresh)
        self._ks = mf
        if xc is not None:
            if not isinstance(xc, str) or not xc.strip():
                raise ValueError("xc must be a functional name.")
            xc = xc.strip().lower()
            if needs_gradients(xc) and mf.grid.ao_grad is None and mf.grid.coords is None:
                raise ValueError(f"{xc} requires grid coordinates or AO gradients.")
            # Attaching gradients to a reference LDA grid changes its metadata.
            self._ks = copy(mf)
            self._ks.grid = copy(mf.grid)
            self._ks.xc = xc
            self._ks.hyb = hybrid_coeff(xc)

    @property
    def xc(self):
        """Exchange-correlation functional used during propagation."""
        return self._ks.xc

    def _orbital_fock_energy(self, coefficients, time, field):
        dm = 2 * coefficients @ coefficients.conj().T
        jk = None if self.ri_exchange is None else self.ri_exchange.get_jk(coefficients, dm)
        short_k = None if self.short_ri is None else self.short_ri.get_k(coefficients)
        fock, energy = self._ks.get_fock_energy(dm, jk=jk, occupied=coefficients, short_k=short_k)
        return energy + self.e_nuc, self._with_field(fock, time, field)

    def run(self, dt, nsteps, dm0=None, field=None, t0=0.0, store_dm=True,
            kick=None, representation='orbitals', ri_cache_bytes=64*1024**2,
            *, propagator='midpoint'):
        """Propagate occupied orbitals (default) or the reference density.

        The explicit exponential midpoint predictor evaluates F at the start
        and predicted half-step, then applies a unitary full-step exponential.
        This is a second-order adaptation in the spirit of the exponential
        integrators surveyed by Castro, Marques and Rubio, JCP 121, 3425–3433
        (2004), DOI:10.1063/1.1774980; not a reproduction of self-consistent
        ETRS or a higher-order Magnus method. No timestep error guarantee is
        implied. Orbitals span the full AO basis; only occupied columns evolve.

        ``propagator='extrapolated'`` uses quadratic extrapolation from the
        three latest field-free endpoint Focks and samples the applied field
        at the midpoint. The first two steps use F_0 and 2 F_1 - F_0, including
        after a density restart. The exponential step remains second order.
        This adaptation uses endpoint history and omits the self-consistent
        correction of Zhu and Herbert (JCP 148, 044117, 2018,
        doi:10.1063/1.5004675). It needs one initial KS build and one per
        step, including the final energy. Check timestep convergence and
        energy drift. Unitarity alone does not ensure long-time stability.

        Restricted closed-shell projectors only in orbital mode. Fractional
        occupations require ``representation='density'``. ``dm0`` is validated
        and factorized once; subsequent steps neither truncate nor reproject
        the density. The RI layout cache is bounded and rebuilt on every run.
        The geometry, basis and integral factors must stay fixed during a run.
        Set ``store_dm=False`` for long trajectories to bound history memory.
        ``orbitals`` holds final AO occupied coefficients; ``dm`` final density.
        """
        if not np.isfinite(dt) or dt <= 0 or int(nsteps) != nsteps or nsteps < 0:
            raise ValueError('dt must be positive and nsteps a nonnegative integer.')
        if ri_cache_bytes < 0:
            raise ValueError('RI cache budget must be nonnegative.')
        nsteps = int(nsteps)
        self.local_errors = None
        self.rejected_steps = 0
        self.ri_exchange = None
        self.short_ri = None
        self.orbitals = None
        self.electron_counts = None
        self.orthogonality_errors = None
        self.representation = representation
        if representation == 'density':
            return super().run(dt, nsteps, dm0=dm0, field=field, t0=t0,
                               store_dm=store_dm, kick=kick, propagator=propagator)
        if representation != 'orbitals':
            raise ValueError("representation must be 'orbitals' or 'density'.")
        history = self._start_propagator(propagator)
        dm = np.asarray(self._scf.dm if dm0 is None else dm0, dtype=complex)
        if not np.allclose(dm, dm.conj().T, atol=1e-10, rtol=0):
            raise ValueError('Initial density must be Hermitian.')
        if kick is not None:
            dm = self.kick(dm=dm, **kick)
        x, _ = self._build_orthogonalizer()
        occupations, vectors = eigh(self.ao_to_orth(dm))
        occupied = occupations > 1
        if (not np.allclose(occupations, 2*occupied, atol=1e-8, rtol=0)
                or 2*np.count_nonzero(occupied) != self.mol.nelec):
            raise ValueError("Orbital propagation requires a closed-shell projector; use representation='density'.")
        q = vectors[:, occupied]
        factors = getattr(self.mol, 'eri_factors', None)
        if factors is not None and hybrid_coeff(self.xc) != 0:
            omega, _, _ = parameters(self.xc)
            if omega:
                short = short_range_exchange(self.mol, omega)
                if short.factors is not None:
                    # Full contiguous factors already expose the BLAS layout as a view.
                    full_view = (isinstance(factors, np.ndarray) and factors.ndim == 3
                                 and factors.flags.c_contiguous)
                    budget = ri_cache_bytes if full_view else ri_cache_bytes // 2
                    self.short_ri = OccupiedRI(short.factors, self.mol.nao, cache_bytes=budget)
                    ri_cache_bytes -= budget
            self.ri_exchange = OccupiedRI(factors, self.mol.nao, cache_bytes=ri_cache_bytes)
        self.times = t0 + dt*np.arange(nsteps+1)
        self.dms = np.empty((nsteps+1,)+dm.shape, complex) if store_dm else None
        self.energies = np.empty(nsteps+1)
        self.dipoles = np.empty((nsteps+1,3))
        self.fields = np.empty((nsteps+1,3))
        self.electron_counts = np.empty(nsteps+1)
        self.orthogonality_errors = np.empty(nsteps+1)
        build_field = field if history is None else 0.
        for step, time in enumerate(self.times):
            c = x @ q
            dm = 2*c@c.conj().T
            energy, fock = self._orbital_fock_energy(c, time, build_field)
            self.energies[step] = energy
            self.dipoles[step] = self.dipole_moment(dm)
            self.fields[step] = self.field_vector(time,field)
            self.electron_counts[step] = self.electron_count(dm)
            self.orthogonality_errors[step] = np.linalg.norm(q.conj().T@q-np.eye(q.shape[1]))
            if store_dm:
                self.dms[step] = dm
            if step < nsteps:
                if history is not None:
                    u = self._extrapolated_unitary(fock, history, time, dt, field)
                    q = u @ q
                else:
                    q = self._orbital_step(q, time, dt, field, fock)
        self.orbitals = c
        self.dm = dm
        return self

    def _orbital_step(self, q, time, dt, field, fock):
        x, _ = self._build_orthogonalizer()
        half = expm(-.5j*dt*self.operator_to_orth(fock))@q
        _, midpoint = self._orbital_fock_energy(x@half, time+.5*dt, field)
        return expm(-1j*dt*self.operator_to_orth(midpoint))@q

    def run_adaptive(self, t_end, dt, *, tol=1e-7, dt_min=1e-6,
                     dt_max=None, max_trials=100000, dm0=None, field=None,
                     t0=0., store_dm=False, kick=None, ri_cache_bytes=64*1024**2):
        """Adaptive second-order midpoint with unitary step doubling.

        Uses the standard step-doubling strategy described in the GSL ODE
        manual (https://www.gnu.org/software/gsl/doc/html/ode-initval.html),
        adapted to the exponential midpoint method cited in :meth:`run`.
        Accepts two half steps without Richardson extrapolation. Error is
        ||D_fine-D_coarse||_F / (3 max(1, ||D_fine||_F)) in the orthogonal
        AO basis, independent of occupied-orbital gauge. ``tol`` controls
        estimated local density error, not global phase or spectral error.
        Accepted endpoints are stored on an irregular time grid. Bound
        ``dt_max`` to resolve pulses; no estimator can detect every unsampled
        narrow pulse. Rejected trials do not modify the accepted state.
        """
        dt_max = dt if dt_max is None else dt_max
        if (not np.all(np.isfinite([t0, t_end, dt, dt_min, dt_max, tol]))
                or t_end < t0 or not 0 < dt_min <= dt <= dt_max or tol <= 0
                or int(max_trials) != max_trials or max_trials < 1):
            raise ValueError('Invalid adaptive interval, timestep bounds, tolerance or trial limit.')
        self.run(dt, 0, dm0=dm0, field=field, t0=t0, store_dm=store_dm,
                 kick=kick, ri_cache_bytes=ri_cache_bytes)
        x, xinv = self._build_orthogonalizer()
        q = xinv @ self.orbitals
        names = ['times', 'energies', 'dipoles', 'fields', 'electron_counts',
                 'orthogonality_errors'] + (['dms'] if store_dm else [])
        history = {name: list(getattr(self, name)) for name in names}
        self.rejected_steps = 0
        errors = [0.]
        time = float(t0)
        _, fock = self._orbital_fock_energy(x@q, time, field)
        self.success = False
        try:
            for trial in range(int(max_trials)):
                if time >= t_end:
                    self.success = True
                    break
                h = min(dt, t_end-time)
                if time+h == time:
                    raise RuntimeError('Adaptive timestep cannot advance floating-point time.')
                coarse = self._orbital_step(q, time, h, field, fock)
                half = self._orbital_step(q, time, h/2, field, fock)
                _, half_fock = self._orbital_fock_energy(x@half, time+h/2, field)
                fine = self._orbital_step(half, time+h/2, h/2, field, half_fock)
                density = 2*fine@fine.conj().T
                error = np.linalg.norm(density-2*coarse@coarse.conj().T)/(3*max(1., np.linalg.norm(density)))
                if not np.isfinite(error):
                    raise RuntimeError('Nonfinite adaptive error estimate.')
                factor = 2. if error == 0 else np.clip(.9*(tol/error)**(1/3), .2, 2.)
                if error <= tol:
                    q = fine
                    time = min(t_end, time+h)
                    self.orbitals = x@q
                    self.dm = 2*self.orbitals@self.orbitals.conj().T
                    energy, fock = self._orbital_fock_energy(self.orbitals, time, field)
                    values = [time, energy, self.dipole_moment(self.dm), self.field_vector(time, field),
                              self.electron_count(self.dm), np.linalg.norm(q.conj().T@q-np.eye(q.shape[1]))]
                    if store_dm:
                        values.append(self.dm.copy())
                    for name, value in zip(names, values):
                        history[name].append(value)
                    errors.append(error)
                else:
                    self.rejected_steps += 1
                    if h <= dt_min:
                        raise RuntimeError('Adaptive tolerance cannot be met at dt_min.')
                dt = min(dt_max, max(dt_min, h*factor))
            self.success = time >= t_end
            if not self.success:
                raise RuntimeError('Adaptive trial limit exceeded.')
        finally:
            for name in names:
                setattr(self, name, np.asarray(history[name]))
            self.local_errors = np.asarray(errors)
        return self

    def get_fock(self, dm, time=0.0, field=None):
        """
        Instantaneous AO Kohn-Sham Fock matrix, optionally including a field.
        """
        fock = np.asarray(self._ks.get_fock(dm), dtype=complex)
        return self._with_field(fock, time, field)

    def energy_and_fock(self, dm, time=0.0, field=None):
        """Share the instantaneous KS build between energy and propagation."""
        fock, energy = self._ks.get_fock_energy(dm)
        return energy + self.e_nuc, self._with_field(fock, time, field)

    def energy(self, dm=None):
        """
        Field-free Kohn-Sham total energy for the current density matrix.
        """
        if dm is None:
            dm = self.dm
        return self._ks.energy_elec(dm) + self.e_nuc


RealTimeTDDFT = RTTDDFT
