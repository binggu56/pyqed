Nonadiabatic Molecular Dynamics
===============================

The :mod:`pyqed.namd` package contains adiabatic and diabatic wavepacket
dynamics utilities.

Main source modules:

* ``pyqed.namd.adiabatic``
* ``pyqed.namd.diabatic``
* ``pyqed.namd.eckart``
* ``pyqed.namd.gmat``
* ``pyqed.namd.liquid_ldr``

Liquid-phase LDR helpers live in ``pyqed.namd.liquid_ldr``.  The module
contains analytic liquid-driven LDR propagation, solvent-embedded CASCI LDR
snapshots, Berry/no-Berry geometric diagnostics, hot-spot ranking, convergence
checks, and readiness gates.  See :doc:`geometric_quantum_dynamics` for the
end-to-end workflow and example commands.

This page is static because several legacy NAMD helper files are not currently
valid importable Python modules, which makes autodoc unsuitable for RTD.

Fewest-switches surface hopping
-------------------------------

``pyqed.namd.tsh`` provides mixed quantum--classical trajectory surface
hopping.  The public driver accepts an adiabatic electronic evaluator that
returns energies, energy gradients, and derivative couplings in atomic units::

   from pyqed.namd import FSSH, TullySimpleAvoidedCrossing

   model = TullySimpleAvoidedCrossing()
   dynamics = FSSH(model, nstates=2, ndim=1, mass=2000.0, seed=7)
   dynamics.sample(200, position=-8.0, momentum=15.0, initial_state=0)
   dynamics.run(dt=1.0, nt=2200, nout=20)

For a real LVC or QVC model in Hartree, pass the model directly::

   from pyqed.models import pyrazine
   from pyqed.namd import FSSH
   from pyqed.units import fs

   dynamics = FSSH(pyrazine.lvc(), seed=7)
   dynamics.sample(1, position=[0., 0.], momentum=[1., 0.], initial_state=2)
   dynamics.run(dt=0.01 * fs, nt=10)

Dimensionless normal modes have effective masses of 1/omega. The model
supplies the common harmonic potential and analytic diabatic gradients.
In the instantaneous eigenbasis, diagonal gradient elements give surface
gradients and off-diagonal elements divided by the signed energy gap give
derivative couplings. Each trajectory tracks all roots by signed overlaps.
Gaps at or below 1e-12 Hartree raise an error.

For a solved molecular electronic method, ``FSSH.from_method(method)`` uses
the object's geometry scanner. GW/TDA, KS-TDA and TDDFT share this entry
point. Each trajectory calls its scanner with its current coordinates and
warm-starts from its own last electronic solution. For molecular GW/TDA,
``FSSH.from_method(tda)`` evaluates all total-energy
gradients and analytic singlet derivative couplings together and tracks
the electronic phases of each trajectory. See :doc:`gw_bse` for the
equations, supported references, and a reproducible three-surface benchmark.

All FSSH constructors use the SHARC finite-step hopping rule, including
multistate GW/TDA. Let :math:`c'=Uc` be the coherent step before EDC,
:math:`a` the current surface, and :math:`P_a=|c_a|^2`. For a decreasing
active population and :math:`b\ne a`, the trial probabilities are

.. math::

   w_b = \operatorname{Re}\left[c'_b U_{ba}^* c_a^*\right],\qquad
   g_{a\to b}=\max\!\left(0,\left(1-\frac{|c'_a|^2}{P_a}\right)
                  \frac{w_b}{P_a-w_a}\right).

The driver sets the active-state entry to zero and scales the probabilities
to sum to one if their clipped sum exceeds one. An empty active state or
an increasing or constant active population gives zero hopping probability.
In two states this reduces to the positive fractional active-population loss.
For three or more states the active propagator column allocates that loss
among targets. PyQED obtains the column from the same eigendecomposition
as the amplitude update. This implements Eq. (23) of Mai, Marquetand and
González, *Int. J. Quantum Chem.* **115**, 1215–1231 (2015),
`doi:10.1002/qua.24891 <https://doi.org/10.1002/qua.24891>`_, with PyQED's
electronic propagator. Define the endpoint Hamiltonian in the tracked adiabatic
basis as :math:`H_n=\mathrm{diag}(E_n)-i\,v_n\cdot d_n` in atomic units.
The step uses :math:`U=\exp[-i\Delta t(H_n+H_{n+1})/2]`, with the final
velocity evaluated before the hop. This is the exponential midpoint rule
applied to the linear interpolation of the two endpoint Hamiltonians, an
adaptation of the second-order Magnus integrator (Hochbruck and Lubich,
*SIAM J. Numer. Anal.* **41** (2003), doi:10.1137/S0036142902403875).
It reuses the two velocity-Verlet geometries and requires a smooth, consistently
phase-tracked frame. Second-order accuracy applies to coherent propagation on
a smooth segment; stochastic hops and the split decoherence step are separate.

Accepted hops rescale momentum along the derivative-coupling vector while
conserving total energy.  The implementation is an adaptation of J. C. Tully,
"Molecular dynamics with electronic transitions," *J. Chem. Phys.* **93**,
1061--1071 (1990), `doi:10.1063/1.459170
<https://doi.org/10.1063/1.459170>`_.  It uses velocity-Verlet nuclear motion
and the unitary electronic step above.

All FSSH constructors default to the energy-based decoherence correction
(EDC) of Granucci and Persico, J. Chem. Phys. 126, 134114 (2007),
`Eq. (17) <https://doi.org/10.1063/1.2715585>`_. After the hop decision,
each trajectory damps the amplitudes on the inactive surfaces using the final
active surface :math:`a` and total nuclear kinetic energy :math:`K`.
In atomic units,

.. math::

   c_j' = c_j \exp\!\left[-\Delta t |E_j-E_a|\frac{K}{K+C}\right],
   \qquad j\ne a.

The active amplitude retains its phase and absorbs the lost population.
If its magnitude is exactly zero, the implementation chooses phase zero.
The default is ``edc_constant=0.1`` Hartree. Equal-energy states have zero
damping; at positive :math:`C`, zero kinetic energy also gives zero damping.
Setting :math:`C=0` selects gap-only damping. Use ``decoherence="none"``
for bare FSSH, including when reproducing calculations performed before EDC
became the default. EDC is a phenomenological approximation; the use of the
total kinetic energy makes its rate sensitive to spectator degrees of freedom.
Frustrated hops retain the nuclear momentum.
