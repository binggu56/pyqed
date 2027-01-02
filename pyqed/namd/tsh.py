"""Fewest-switches trajectory surface hopping.

This module implements an adaptation of Tully's fewest-switches surface
hopping (FSSH) algorithm [J. C. Tully, *J. Chem. Phys.* **93**, 1061--1071
(1990), https://doi.org/10.1063/1.459170].  Classical nuclei are advanced by
velocity Verlet, electronic amplitudes by a unitary exponential midpoint step,
and accepted hops conserve energy by rescaling momentum parallel to the
nonadiabatic-coupling vector.

The implementation is not an exact reproduction of the 1990 program.  It
supports arbitrary numbers of adiabatic states and nuclear coordinates, but
uses Granucci–Persico energy-based decoherence by default and omits frustrated-hop velocity reversal,
thermostats, or complex-valued derivative couplings. Molecular TDDFT adapters
track isolated roots and phases independently for each trajectory; exact
degenerate subspaces and roots leaving the retained window are unsupported.
An electronic-structure adapter must supply
energies, gradients, and consistently gauged derivative couplings in atomic
units.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import copy

import numpy as np


AdiabaticEvaluator = Callable[
    [np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
]


def _as_vector(value, size, name):
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = np.full(size, float(array))
    else:
        array = np.ravel(array)
    if array.shape != (size,):
        raise ValueError(f"{name} must be scalar or have shape ({size},).")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def diabatic_to_adiabatic(hamiltonian, gradient, *, gap_tolerance=1.0e-12):
    """Convert a diabatic Hamiltonian and its gradient to adiabatic data.

    This helper is intended for isolated points or models with an externally
    fixed eigenvector gauge.  Production trajectory evaluators must maintain a
    continuous gauge between geometries.  Complex-valued derivative couplings
    are not supported by the trajectory driver.
    """
    hamiltonian = np.asarray(hamiltonian)
    gradient = np.asarray(gradient)
    if hamiltonian.ndim != 2 or hamiltonian.shape[0] != hamiltonian.shape[1]:
        raise ValueError("hamiltonian must be square.")
    nstates = hamiltonian.shape[0]
    if gradient.ndim != 3 or gradient.shape[1:] != (nstates, nstates):
        raise ValueError("gradient must have shape (ndim, nstates, nstates).")
    if not np.allclose(hamiltonian, hamiltonian.conj().T):
        raise ValueError("hamiltonian must be Hermitian.")

    energies, vectors = np.linalg.eigh(hamiltonian)
    return _adiabatic_derivatives(energies, vectors, gradient, gap_tolerance)


def _adiabatic_derivatives(energies, vectors, gradient, gap_tolerance):
    nstates = len(energies)
    transformed = np.einsum(
        "pi,xpq,qj->xij", vectors.conj(), gradient, vectors, optimize=True
    )
    gradients = np.real(np.diagonal(transformed, axis1=1, axis2=2).T)
    couplings = np.zeros((nstates, nstates, gradient.shape[0]), dtype=complex)
    for left in range(nstates):
        for right in range(left + 1, nstates):
            gap = energies[right] - energies[left]
            if abs(gap) <= gap_tolerance:
                raise ValueError(
                    "adiabatic derivative coupling is undefined at a degenerate point."
                )
            value = transformed[:, left, right] / gap
            couplings[left, right] = value
            couplings[right, left] = -value.conj()
    return np.real_if_close(energies), gradients, np.real_if_close(couplings)


class _VibronicEvaluator:
    def __init__(self, model):
        self.model = model
        self.frame = None

    def __call__(self, q):
        energies, self.frame = np.linalg.eigh(self.model.electronic_hamiltonian(q, include_harmonic=True))
        gradient = self.model.electronic_gradient(q, include_harmonic=True)
        return _adiabatic_derivatives(energies, self.frame, gradient.transpose(2, 0, 1), 1e-12)

    @staticmethod
    def tracking_overlap(previous, current):
        return previous.T @ current


class TullyModel:
    """Base class for the one-dimensional two-state models of Tully (1990)."""

    ndim = 1
    nstates = 2

    def diabatic(self, position):
        """Return ``(H, dH/dR)`` in atomic units."""
        raise NotImplementedError

    def __call__(self, position):
        position = _as_vector(position, 1, "position")
        hamiltonian, gradient = self.diabatic(position)
        return self._adiabatic_two_state(hamiltonian, gradient)

    @staticmethod
    def _adiabatic_two_state(hamiltonian, gradient):
        hamiltonian = np.asarray(hamiltonian, dtype=float)
        gradient = np.asarray(gradient, dtype=float)
        v11, v12, v22 = hamiltonian[0, 0], hamiltonian[0, 1], hamiltonian[1, 1]
        theta = 0.5 * np.arctan2(2.0 * v12, v11 - v22)
        sine, cosine = np.sin(theta), np.cos(theta)
        vectors = np.array([[-sine, cosine], [cosine, sine]])
        energies = np.einsum("pi,pq,qi->i", vectors, hamiltonian, vectors)
        transformed = np.einsum(
            "pi,xpq,qj->xij", vectors, gradient, vectors, optimize=True
        )
        gradients = np.diagonal(transformed, axis1=1, axis2=2).T.copy()
        couplings = np.zeros((2, 2, 1), dtype=float)
        gap = energies[1] - energies[0]
        couplings[0, 1] = transformed[:, 0, 1] / gap
        couplings[1, 0] = -couplings[0, 1]
        return energies, gradients, couplings


class TullySimpleAvoidedCrossing(TullyModel):
    """Tully model 1: single avoided crossing."""

    def __init__(self, a=0.01, b=1.6, c=0.005, d=1.0):
        self.a, self.b, self.c, self.d = map(float, (a, b, c, d))

    def diabatic(self, position):
        x = float(np.ravel(position)[0])
        v11 = np.copysign(self.a, x) * (1.0 - np.exp(-self.b * abs(x)))
        v12 = self.c * np.exp(-self.d * x * x)
        dv11 = self.a * self.b * np.exp(-self.b * abs(x))
        dv12 = -2.0 * self.c * self.d * x * np.exp(-self.d * x * x)
        h = np.array([[v11, v12], [v12, -v11]])
        dh = np.array([[[dv11, dv12], [dv12, -dv11]]])
        return h, dh


class TullyDualAvoidedCrossing(TullyModel):
    """Tully model 2: dual avoided crossing."""

    def __init__(self, a=0.10, b=0.28, c=0.015, d=0.06, e0=0.05):
        self.a, self.b, self.c, self.d, self.e0 = map(float, (a, b, c, d, e0))

    def diabatic(self, position):
        x = float(np.ravel(position)[0])
        v22 = -self.a * np.exp(-self.b * x * x) + self.e0
        v12 = self.c * np.exp(-self.d * x * x)
        dv22 = 2.0 * self.a * self.b * x * np.exp(-self.b * x * x)
        dv12 = -2.0 * self.c * self.d * x * np.exp(-self.d * x * x)
        h = np.array([[0.0, v12], [v12, v22]])
        dh = np.array([[[0.0, dv12], [dv12, dv22]]])
        return h, dh


class TullyExtendedCoupling(TullyModel):
    """Tully model 3: extended coupling with reflection."""

    def __init__(self, a=0.0006, b=0.10, c=0.90):
        self.a, self.b, self.c = map(float, (a, b, c))

    def diabatic(self, position):
        x = float(np.ravel(position)[0])
        exponential = np.exp(-self.c * abs(x))
        if x < 0.0:
            v12 = self.b * exponential
            dv12 = self.b * self.c * exponential
        else:
            v12 = self.b * (2.0 - exponential)
            dv12 = self.b * self.c * exponential
        h = np.array([[self.a, v12], [v12, -self.a]])
        dh = np.array([[[0.0, dv12], [dv12, 0.0]]])
        return h, dh


class FewestSwitchesSurfaceHopping:
    """Propagate an ensemble with Tully's fewest-switches algorithm.

    The coherent step adapts the second-order Magnus method of Hochbruck
    and Lubich (2003), doi:10.1137/S0036142902403875, by interpolating
    endpoint generators to the midpoint before stochastic hops and EDC.

    Parameters
    ----------
    evaluator
        Callable returning ``(energies, gradients, derivative_couplings)`` for
        one position, or a real LVC/QVC model in Hartree with dimensionless
        modes. Model masses default to 1/omega. The surfaces include the common
        harmonic potential. Isolated roots are tracked by eigenvector overlap.
        For a callable the output shapes are ``(nstates,)``, ``(nstates, ndim)``, and
        ``(nstates, nstates, ndim)``.  All quantities must use atomic units.
    nstates, ndim
        Electronic-state and nuclear-coordinate dimensions.
    mass
        Scalar mass or one mass per nuclear coordinate.
    seed
        Seed for reproducible, independent per-trajectory random streams.
    decoherence, edc_constant
        Use 'edc' (default) or 'none' for bare FSSH. The EDC parameter C is
        in Hartree and defaults to 0.1.

    Notes
    -----
    This is an adaptation of J. C. Tully, *J. Chem. Phys.* **93**, 1061
    (1990), https://doi.org/10.1063/1.459170.  It uses a unitary electronic
    step and velocity-Verlet nuclei. The default hop probabilities use Eq. (23)
    of Mai, Marquetand and González, Int. J. Quantum Chem. 115, 1215 (2015),
    https://doi.org/10.1002/qua.24891, for any number of states. The electronic
    propagator uses PyQED's endpoint energies and couplings and step-averaged
    nuclear velocity. After hop selection it applies Eq. (17)
    of Granucci and Persico, JCP 126, 134114 (2007), doi:10.1063/1.2715585,
    using the final momentum and active surface. This phenomenological damping
    uses the total nuclear kinetic energy. Frustrated hops retain the momentum.
    The evaluator is responsible for a
    continuous electronic gauge and state ordering. The TDDFT constructor
    performs signed overlap assignment separately for each trajectory.
    Derivative couplings must
    currently be real-valued.
    """

    def __init__(self, evaluator, nstates=None, ndim=None, mass=None, seed=None,
                 *, decoherence="edc", edc_constant=0.1):
        from pyqed.qchem.vibronic import LVC

        if isinstance(evaluator, LVC):
            if nstates not in (None, evaluator.nstates) or ndim not in (None, evaluator.nmodes):
                raise ValueError("nstates and ndim must match the vibronic model.")
            nstates, ndim = evaluator.nstates, evaluator.nmodes
            if not np.all(np.isfinite(evaluator.omega) & (evaluator.omega > 0)):
                raise ValueError("Dimensionless modes require positive finite frequencies.")
            if mass is None:
                mass = 1.0 / evaluator.omega
            self.default_position = np.zeros(ndim)
            evaluator = _VibronicEvaluator(evaluator)
        if nstates is None or ndim is None:
            raise TypeError("Supply nstates and ndim for a custom evaluator, or use FSSH.from_method for molecular methods.")
        self.evaluator = evaluator
        self.nstates = int(nstates)
        self.ndim = int(ndim)
        if self.nstates < 1 or self.ndim < 1:
            raise ValueError("nstates and ndim must be positive.")
        self.mass = _as_vector(1.0 if mass is None else mass, self.ndim, "mass")
        if np.any(self.mass <= 0.0):
            raise ValueError("mass must be positive.")
        if decoherence not in ("edc", "none"):
            raise ValueError("decoherence must be 'edc' or 'none'.")
        self.decoherence = decoherence
        self.edc_constant = float(edc_constant)
        if not np.isfinite(self.edc_constant) or self.edc_constant < 0:
            raise ValueError("edc_constant must be finite and nonnegative (Hartree).")
        self.seed = seed
        self.sampled = False

    @classmethod
    def from_method(cls, method, *, mass=None, seed=None, decoherence="edc", edc_constant=0.1,
                    **scanner_options):
        """Construct FSSH from a molecular GW/TDA, KS-TDA or TDDFT method.

        The method supplies its geometry scanner and Cartesian nuclear masses.
        An explicit mass overrides the masses inferred from the molecule.
        For KS-TDA/TDDFT, configure td.nac_method before construction.
        For GW/TDA, set tda.nac_method before construction. Scanner options
        include device and response_method.
        CPU response_method="adjoint" uses the PWA pullback adapted from
        Tölle et al., doi:10.1021/acs.jpclett.5c02219. See TDA.nac for its
        references and restrictions. Each trajectory keeps its own electronic
        frame for warm starts and signed overlap assignment.
        """
        if not callable(getattr(method, "as_scanner", None)):
            raise TypeError("The electronic method must provide as_scanner().")
        scanner = method.as_scanner(with_nac=True, **scanner_options)
        driver = scanner if callable(getattr(scanner, "tracking_overlap", None)) else method
        validate = getattr(method, "validate_surface_hopping", None) or getattr(driver, "validate_surface_hopping", None)
        if callable(validate):
            validate()
        elif getattr(driver, "nac_method", None) not in {"overlap_fd", "analytic"}:
            raise ValueError("TDDFT surface hopping requires td.nac_method = 'pwa' "
                             "or, for TDA, 'overlap_fd'.")
        if not hasattr(driver, "mol") or not hasattr(driver, "nstates"):
            raise TypeError("The molecular driver must provide mol and nstates.")
        mol = driver.mol
        mass_override = mass is not None
        try:
            coordinates = mol.atom_coords(unit="Bohr")
        except TypeError:
            coordinates = mol.atom_coords()
        coordinates = np.asarray(coordinates, dtype=float)
        if coordinates.ndim != 2 or coordinates.shape[1] != 3:
            raise ValueError("driver.mol.atom_coords() must have shape (natom, 3).")

        if mass is None:
            from pyqed.units import amu2au

            try:
                atomic_masses = mol.atom_mass_list(isotope_avg=True)
            except TypeError:
                atomic_masses = mol.atom_mass_list()
            atomic_masses = np.asarray(atomic_masses, dtype=float)
            if atomic_masses.shape != (coordinates.shape[0],):
                raise ValueError(
                    "driver.mol.atom_mass_list() must return one mass per atom."
                )
            mass = np.repeat(atomic_masses * amu2au, 3)

        dynamics = cls(
            scanner,
            decoherence=decoherence, edc_constant=edc_constant,
            nstates=int(driver.nstates),
            ndim=coordinates.size,
            mass=mass,
            seed=seed,
        )
        dynamics.electronic_driver = driver
        dynamics._mass_override = mass_override
        dynamics.default_position = coordinates.reshape(-1).copy()
        return dynamics

    def _evaluate(self, position, trajectory=None):
        position = np.asarray(position, dtype=float)
        tracked = trajectory is not None and callable(getattr(self.evaluator, 'tracking_overlap', None))
        if tracked:
            from pyqed.qchem.tddft_nac import _assign_roots

            previous = self._scanners[trajectory]
            # Stage the new frame until overlap assignment and data validation succeed.
            scanner = copy(self.evaluator if previous is None else previous)
            if previous is None:
                scanner.frame = None
            energies, gradients, couplings = scanner(position)
            order, phases = np.arange(self.nstates), np.ones(self.nstates)
            if previous is not None:
                overlap = self._state_transforms[trajectory].T @ scanner.tracking_overlap(previous.frame, scanner.frame)
                order, phases = _assign_roots(overlap, fixed_ground=not isinstance(scanner, _VibronicEvaluator))
            transform = np.eye(self.nstates)[:, order] * phases
            energies = energies[order]
            gradients = gradients[order]
            couplings = couplings[order][:, order] * phases[:, None, None] * phases[None, :, None]
        else:
            energies, gradients, couplings = self.evaluator(position)
        energies = np.asarray(energies, dtype=float)
        gradients = np.asarray(gradients, dtype=float)
        couplings = np.asarray(couplings, dtype=complex)
        if energies.shape != (self.nstates,):
            raise ValueError(f"energies must have shape ({self.nstates},).")
        if gradients.shape != (self.nstates, self.ndim):
            raise ValueError(
                f"gradients must have shape ({self.nstates}, {self.ndim})."
            )
        expected = (self.nstates, self.nstates, self.ndim)
        if couplings.shape != expected:
            raise ValueError(f"derivative_couplings must have shape {expected}.")
        if not (
            np.all(np.isfinite(energies))
            and np.all(np.isfinite(gradients))
            and np.all(np.isfinite(couplings))
        ):
            raise ValueError("electronic data must contain only finite values.")
        if not np.allclose(couplings + couplings.swapaxes(0, 1).conj(), 0.0, atol=1e-9):
            raise ValueError("derivative couplings must be anti-Hermitian.")
        if np.max(np.abs(couplings.imag), initial=0.0) > 1.0e-12:
            raise ValueError("complex-valued derivative couplings are not supported.")
        if tracked:
            self._scanners[trajectory] = scanner
            self._state_transforms[trajectory] = transform
        return energies, gradients, couplings.real

    def sample(
        self,
        ntraj,
        position=None,
        momentum=None,
        *,
        initial_state=0,
        amplitudes=None,
        position_std=0.0,
        momentum_std=0.0,
        temperature=0.0,
        temperature_unit="K",
        mode_indices=None,
        hessian_workers=None,
        hessian_cache=None,
    ):
        """Initialize trajectories.

        For an object constructed by :meth:`from_tddft`, leaving both
        ``position`` and ``momentum`` unset samples the harmonic vibrational
        Wigner distribution.  Supplying either gives the Cartesian Gaussian
        interface used by model Hamiltonians.
        """
        if (position is None and momentum is None
                and callable(getattr(getattr(self, "electronic_driver", None), "normal_modes", None))):
            return self.sample_wigner(
                ntraj,
                initial_state=initial_state,
                amplitudes=amplitudes,
                temperature=temperature,
                temperature_unit=temperature_unit,
                mode_indices=mode_indices,
                hessian_workers=hessian_workers,
                hessian_cache=hessian_cache,
            )
        self.ntraj = int(ntraj)
        if self.ntraj < 1:
            raise ValueError("ntraj must be positive.")
        if position is None:
            if not hasattr(self, "default_position"):
                raise ValueError(
                    "position is required unless the driver was constructed "
                    "with a molecular convenience constructor."
                )
            position = self.default_position
        position = _as_vector(position, self.ndim, "position")
        momentum = _as_vector(0.0 if momentum is None else momentum,
                              self.ndim, "momentum")
        position_std = _as_vector(position_std, self.ndim, "position_std")
        momentum_std = _as_vector(momentum_std, self.ndim, "momentum_std")
        if np.any(position_std < 0.0) or np.any(momentum_std < 0.0):
            raise ValueError("sampling standard deviations must be nonnegative.")

        streams = np.random.SeedSequence(self.seed).spawn(self.ntraj + 1)
        initial_rng = np.random.default_rng(streams[0])
        self._rngs = [np.random.default_rng(stream) for stream in streams[1:]]
        self.positions = position + initial_rng.normal(
            scale=position_std, size=(self.ntraj, self.ndim)
        )
        self.momenta = momentum + initial_rng.normal(
            scale=momentum_std, size=(self.ntraj, self.ndim)
        )

        states = np.asarray(initial_state, dtype=int)
        if states.ndim == 0:
            states = np.full(self.ntraj, int(states))
        if states.shape != (self.ntraj,) or np.any((states < 0) | (states >= self.nstates)):
            raise ValueError("initial_state must identify one valid state per trajectory.")
        self.active_states = states.copy()

        if amplitudes is None:
            self.amplitudes = np.zeros((self.ntraj, self.nstates), dtype=complex)
            self.amplitudes[np.arange(self.ntraj), self.active_states] = 1.0
        else:
            amplitudes = np.asarray(amplitudes, dtype=complex)
            if amplitudes.shape == (self.nstates,):
                amplitudes = np.broadcast_to(amplitudes, (self.ntraj, self.nstates)).copy()
            if amplitudes.shape != (self.ntraj, self.nstates):
                raise ValueError(
                    f"amplitudes must have shape ({self.nstates},) or "
                    f"({self.ntraj}, {self.nstates})."
                )
            norms = np.linalg.norm(amplitudes, axis=1)
            if np.any(norms == 0.0):
                raise ValueError("each initial electronic amplitude must have nonzero norm.")
            self.amplitudes = amplitudes / norms[:, None]
        self.sampled = True
        self._scanners = [None] * self.ntraj
        self._state_transforms = [None] * self.ntraj
        return self

    def sample_wigner(
        self,
        ntraj,
        *,
        initial_state=0,
        amplitudes=None,
        temperature=0.0,
        temperature_unit="K",
        mode_indices=None,
        hessian_workers=None,
        hessian_cache=None,
    ):
        r"""Sample harmonic normal-mode positions and momenta from Wigner W.

        The variances of each mass-weighted mode are

        .. math::

            \langle Q_k^2\rangle = \frac{\coth(\omega_k/2T)}{2\omega_k},
            \qquad
            \langle P_k^2\rangle = \frac{\omega_k}{2}
            \coth(\omega_k/2T).

        ``temperature=0`` selects the vibrational ground-state Wigner
        distribution.  Translation and rotation modes are excluded.
        """
        if not callable(getattr(getattr(self, "electronic_driver", None), "normal_modes", None)):
            raise ValueError("Wigner sampling requires a molecular driver with normal modes.")
        options = {}
        if hessian_workers not in (None, 1) or hessian_cache is not None:
            options = dict(workers=hessian_workers, cache_dir=hessian_cache)
        if getattr(self, '_mass_override', False):
            frequencies, modes, _, equilibrium = self.electronic_driver.normal_modes(mass=self.mass, **options)
        else:
            frequencies, modes, _, equilibrium = self.electronic_driver.normal_modes(**options)
        frequencies = np.asarray(frequencies)
        modes = np.asarray(modes, dtype=float)
        equilibrium = np.asarray(equilibrium, dtype=float).reshape(-1, 3)
        from pyqed.namd.mf import (
            _select_vibrational_mode_indices,
            _thermal_wigner_variances,
        )
        indices = _select_vibrational_mode_indices(
            frequencies, equilibrium, mode_indices=mode_indices)
        if indices.size == 0:
            raise ValueError("The molecule has no vibrational normal modes.")
        omega = np.real(frequencies[indices])
        modes = modes[indices]
        if temperature_unit == "K":
            from pyqed.units import au2k
            temperature_au = float(temperature) / au2k
        elif temperature_unit == "au":
            temperature_au = float(temperature)
        else:
            raise ValueError("temperature_unit must be 'K' or 'au'.")
        if temperature_au < 0:
            raise ValueError("temperature must be non-negative.")
        q_var, p_var = _thermal_wigner_variances(omega, temperature_au)

        ntraj = int(ntraj)
        streams = np.random.SeedSequence(self.seed).spawn(ntraj + 1)
        rng = np.random.default_rng(streams[0])
        q = rng.normal(size=(ntraj, len(indices))) * np.sqrt(q_var)
        p_mode = rng.normal(size=(ntraj, len(indices))) * np.sqrt(p_var)
        modes_flat = modes.reshape(len(indices), self.ndim)
        positions = equilibrium.reshape(-1) + q @ modes_flat
        momenta = p_mode @ (modes_flat * self.mass[None, :])

        # Use the common electronic-state initializer, then replace its
        # Cartesian point samples by the correlated normal-mode samples.
        self.sample(
            ntraj,
            position=equilibrium.reshape(-1),
            momentum=0.0,
            initial_state=initial_state,
            amplitudes=amplitudes,
        )
        self.positions = positions
        self.momenta = momenta
        self.normal_mode_coordinates = q
        self.normal_mode_momenta = p_mode
        self.vibrational_frequencies = omega
        self.normal_mode_indices = indices
        return self

    @staticmethod
    def _propagate_amplitudes(amplitudes, energies, tau, dt, active_state):
        """Exponentiate the midpoint generator and return its active-state column."""
        effective = np.diag(energies.astype(complex)) - 1j * tau
        eigenvalues, eigenvectors = np.linalg.eigh(effective)
        phase = np.exp(-1j * eigenvalues * dt)
        propagated = eigenvectors @ (phase * (eigenvectors.conj().T @ amplitudes))
        column = eigenvectors @ (phase * eigenvectors[active_state].conj())
        return propagated, column

    @staticmethod
    def hop_probabilities(previous, propagated, active_state, active_column):
        """SHARC finite-step probabilities before decoherence (Mai et al., Eq. 23).

        `active_column[j]` is the propagator element from the active state to j.
        Negative branches are clipped, with SHARC's normalization if their
        remaining sum exceeds one. DOI: 10.1002/qua.24891.
        """
        old = previous[active_state]
        magnitude = abs(old)
        new_magnitude = abs(propagated[active_state])
        probabilities = np.zeros(len(previous))
        if new_magnitude >= magnitude:
            return probabilities

        # Factor the population difference to retain small losses.
        ratio = new_magnitude / magnitude
        loss = ((magnitude - new_magnitude) / magnitude) * (1.0 + ratio)
        weights = np.real(propagated * np.conj(active_column) * (old.conjugate() / magnitude))
        # Cancellation-free form of 1 - Re((c_new[a]/c_old[a]) * conj(U[a,a])).
        # Direct subtraction can round to zero for almost diagonal propagators.
        off_diagonal = np.abs(active_column)**2
        off_diagonal[active_state] = 0.
        diagonal = (propagated[active_state] / old) * np.conj(active_column[active_state])
        denominator = 0.5 * magnitude * (
            loss + abs(1.-diagonal)**2 + ratio**2 * off_diagonal.sum()
        )
        weights[active_state] = 0.
        positive = np.maximum(weights, 0.)
        total = positive.sum()
        if total == 0.:
            return probabilities
        # Cap the sum before dividing, as in the SHARC reference routine.
        if loss * total >= denominator:
            return positive / total
        return (positive / denominator) * loss

    def _rescale_momentum(self, momentum, direction, energy_gap):
        direction = np.asarray(direction, dtype=float)
        inverse_mass = 1.0 / self.mass
        quadratic = 0.5 * np.dot(direction * inverse_mass, direction)
        if quadratic <= 1.0e-28:
            return False, momentum
        linear = np.dot(momentum * inverse_mass, direction)
        discriminant = linear * linear - 4.0 * quadratic * energy_gap
        if discriminant < 0.0:
            return False, momentum
        root = np.sqrt(max(0.0, discriminant))
        candidates = ((-linear + root) / (2.0 * quadratic), (-linear - root) / (2.0 * quadratic))
        scale = min(candidates, key=abs)
        return True, momentum + scale * direction

    def _apply_edc(self, amplitudes, energies, momenta, active_states, dt):
        kinetic = .5 * np.sum(momenta**2 / self.mass, axis=1)
        scale = kinetic / (kinetic + self.edc_constant) if self.edc_constant else np.ones_like(kinetic)
        rows = np.arange(len(active_states))
        active = amplitudes[rows, active_states]
        gaps = abs(energies - energies[rows, active_states, None])
        decay = dt * scale[:, None] * gaps
        # expm1 retains the transferred population even for small decay rates.
        transfer = np.sum(abs(amplitudes)**2 * -np.expm1(-2 * decay), axis=1)
        amplitudes *= np.exp(-decay)
        magnitude = abs(active)
        phase = np.divide(active, magnitude, out=np.ones_like(active), where=magnitude > 0)
        amplitudes[rows, active_states] = phase * np.sqrt(magnitude**2 + transfer)

    def _record(self, time, positions, momenta, amplitudes, active_states, energies):
        self._times.append(float(time))
        self._position_history.append(positions.copy())
        self._momentum_history.append(momenta.copy())
        self._amplitude_history.append(amplitudes.copy())
        self._active_state_history.append(active_states.copy())
        kinetic = 0.5 * np.sum(momenta * momenta / self.mass, axis=1)
        self._energy_history.append(kinetic + energies[np.arange(self.ntraj), active_states])

    def run(self, dt, nt, *, nout=1):
        """Propagate the sampled ensemble and populate trajectory histories."""
        if not self.sampled:
            raise RuntimeError("call sample() before run().")
        dt = float(dt)
        nt, nout = int(nt), int(nout)
        if not np.isfinite(dt) or dt <= 0.0 or nt < 0 or nout < 1:
            raise ValueError("dt must be positive, nt nonnegative, and nout positive.")

        positions = self.positions.copy()
        momenta = self.momenta.copy()
        amplitudes = self.amplitudes.copy()
        active_states = self.active_states.copy()
        self.success = False
        data = [self._evaluate(position, index) for index, position in enumerate(positions)]
        energies = np.array([point[0] for point in data])

        self.hop_count = 0
        self.frustrated_hop_count = 0
        self._times = []
        self._position_history = []
        self._momentum_history = []
        self._amplitude_history = []
        self._active_state_history = []
        self._energy_history = []
        self._record(0.0, positions, momenta, amplitudes, active_states, energies)

        for step in range(1, nt + 1):
            previous_data = data
            previous_velocity = momenta / self.mass
            for index, (_, gradients, _) in enumerate(previous_data):
                state = active_states[index]
                momenta[index] -= 0.5 * dt * gradients[state]
            positions += dt * momenta / self.mass

            data = [self._evaluate(position, index) for index, position in enumerate(positions)]
            energies = np.array([point[0] for point in data])
            for index, (state_energies, gradients, couplings) in enumerate(data):
                state = active_states[index]
                momenta[index] -= 0.5 * dt * gradients[state]
                old_energies, _, old_couplings = previous_data[index]
                tau_start = old_couplings @ previous_velocity[index]
                tau_end = couplings @ (momenta[index] / self.mass)
                midpoint_tau = 0.5 * (tau_start + tau_end)
                midpoint_energies = 0.5 * (old_energies + state_energies)
                propagated, column = self._propagate_amplitudes(
                    amplitudes[index], midpoint_energies, midpoint_tau, dt, state
                )
                probabilities = self.hop_probabilities(
                    amplitudes[index], propagated, state, column
                )
                amplitudes[index] = propagated
                draw = self._rngs[index].random()
                cumulative = np.cumsum(probabilities)
                candidates = np.flatnonzero(draw < cumulative)
                if candidates.size:
                    target = int(candidates[0])
                    gap = state_energies[target] - state_energies[state]
                    accepted, new_momentum = self._rescale_momentum(
                        momenta[index], np.real(couplings[state, target]), gap
                    )
                    if accepted:
                        momenta[index] = new_momentum
                        active_states[index] = target
                        self.hop_count += 1
                    else:
                        self.frustrated_hop_count += 1

            if self.decoherence == "edc":
                self._apply_edc(amplitudes, energies, momenta, active_states, dt)

            if step % nout == 0 or step == nt:
                self._record(
                    step * dt, positions, momenta, amplitudes, active_states, energies
                )

        self.positions = positions
        self.momenta = momenta
        self.amplitudes = amplitudes
        self.active_states = active_states
        self.times = np.asarray(self._times)
        self.position_history = np.asarray(self._position_history)
        self.momentum_history = np.asarray(self._momentum_history)
        self.amplitude_history = np.asarray(self._amplitude_history)
        self.active_state_history = np.asarray(self._active_state_history)
        self.energy_history = np.asarray(self._energy_history)
        self.population_history = np.mean(abs(self.amplitude_history) ** 2, axis=1)
        identity = np.arange(self.nstates)
        self.surface_population_history = np.mean(
            self.active_state_history[:, :, None] == identity, axis=1
        )
        self.success = True
        self.message = "Propagation completed."
        return self


FSSH = FewestSwitchesSurfaceHopping


__all__ = [
    "AdiabaticEvaluator",
    "FSSH",
    "FewestSwitchesSurfaceHopping",
    "TullyDualAvoidedCrossing",
    "TullyExtendedCoupling",
    "TullyModel",
    "TullySimpleAvoidedCrossing",
    "diabatic_to_adiabatic",
]
