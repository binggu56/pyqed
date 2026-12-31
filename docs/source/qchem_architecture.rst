Quantum Chemistry Architecture
==============================

This page documents the structure and conventions of the native
``pyqed.qchem`` code. It is intended for contributors adding methods or
debugging numerical differences against external packages.

Package Layout
--------------

Important modules:

* ``pyqed.qchem.mol``: molecule object, geometry, basis setup, and build
  options.
* ``pyqed.qchem.basis``: native Gaussian basis and integral construction.
* ``pyqed.qchem.hf``: RHF/UHF drivers, low-rank JK, and HF analysis helpers.
* ``pyqed.qchem.dft``: native RKS, grids, XC wrappers, gradients, and Hessians.
* ``pyqed.qchem.ci``: CISD/FCI-style CI solvers and overlaps.
* ``pyqed.qchem.mcscf``: CASCI, CASSCF, orbital optimization, and active-space
  CI helpers.
* ``pyqed.qchem.mp``: MP2, UMP2, and COMP2.
* ``pyqed.qchem.tddft``: native linear-response TDA/TDDFT.
* ``pyqed.qchem.dmrg``: quantum-chemistry DMRG and DMRG-SCF-facing code.
* ``pyqed.qchem.tools``: density/cube/viewing helpers.

Backend Boundaries
------------------

The preferred pattern is:

1. Keep the public method class small.
2. Pull integral/data access from the mean-field or molecule object.
3. Put tensor kernels in small helper functions.
4. Add tests that compare dense and factorized paths where both exist.
5. Avoid importing optional heavy backends at module import time.

Optional dependencies should be imported inside the function that needs them,
not at top level. This keeps Read the Docs and minimal installations usable.

Integral Conventions
--------------------

PyQED uses chemist's two-electron integral notation in most quantum chemistry
code:

.. math::

   (pq|rs) =
   \int\int
   \phi_p(1)\phi_q(1)
   r_{12}^{-1}
   \phi_r(2)\phi_s(2)
   \,d1\,d2.

Dense ERIs are typically stored as ``eri[p, q, r, s]`` in this convention.
Factorized ERIs use

.. math::

   (pq|rs) \approx \sum_L L^L_{pq} L^L_{rs},

with factors stored as arrays shaped like ``(naux, nao, nao)`` or transformed
MO-pair analogues.

The native molecule build options are documented in :doc:`backends`.

RDM Conventions
---------------

RDM conventions should be stated explicitly in every new method. The common
active-space convention is spin-traced spatial-orbital RDMs:

.. math::

   \gamma_{pq} =
   \langle E_{pq} \rangle,
   \qquad
   E_{pq} = \sum_\sigma a^\dagger_{p\sigma} a_{q\sigma}.

The corresponding two-particle RDM is stored with four spatial indices and is
contracted with spatial-orbital integrals in the active-space energy
expressions. Before comparing against external packages, verify index order and
spin summation. Do not rely on matching array shape alone.

Practical comparison checklist:

* Confirm whether the RDM is spin-orbital or spin-traced spatial-orbital.
* Confirm whether the two-RDM order is ``pqrs`` or a transposed convention.
* Confirm whether inactive-core contributions are included.
* Confirm whether the density is in AO, MO, active-only, or full orbital space.
* Confirm whether the package uses physicist's or chemist's ERI notation.

Adding a New Method
-------------------

Recommended workflow:

1. Start from a small dense implementation with clear tensor contractions.
2. Add tests on H2 or H4 where exact reference values are cheap.
3. Add a factorized path only after the dense path is correct.
4. Compare dense and factorized results at tight tolerances.
5. Add a PySCF comparison test when PySCF has the same method and convention.
6. Keep optional PySCF imports inside tests or optional backend functions.
7. Add a docs page or example that does not import the method during RTD build.

Testing Strategy
----------------

Useful test categories:

* shape and symmetry tests for integral and RDM tensors
* energy comparisons against exact diagonalization for tiny systems
* dense-vs-factorized equivalence tests
* scanner/rebuild tests across nearby geometries
* finite-difference checks for gradients
* regression tests for public examples

When a method supports both dense and factorized integrals, tests should verify
that the factorized path does not silently build dense MO ERIs unless the
algorithm explicitly requires them.

Read the Docs Safety
--------------------

RTD builds import Sphinx configuration and any autodoc-targeted modules. To
keep documentation builds stable:

* Do not run calculations, plotting, file loading, or data downloads at module
  import time.
* Put demos under ``if __name__ == "__main__":``.
* Import optional packages inside functions.
* Prefer static guide pages for modules that still have import-time side
  effects.
* Run ``python -m sphinx -E -W -b html docs/source /tmp/pyqed-docs`` before
  pushing docs changes.

Related Pages
-------------

* :doc:`qchem`
* :doc:`backends`
* :doc:`hf_analysis`
* :doc:`mp2_comp2`
* :doc:`guide/guide_qchem_mcscf`

Choosing an RT-TDDFT functional
-------------------------------

For dynamics starting from a stationary ground state, set the functional
on RKS. Both the occupied-orbital and density propagators inherit it::

    from pyqed.qchem import Molecule, RKS

    mol = Molecule(atom="H 0 0 0; H 0 0 1.4", unit="bohr", basis="sto-3g").build()
    mf = RKS(mol, xc="pbe0").run()
    rt = mf.RTTDDFT().run(dt=0.05, nsteps=10, kick=dict(axis="z", strength=0.001))

To compare potentials from the same initial density, use
``mf.RTTDDFT(xc="wb97x")`` or ``RTTDDFT(mf, xc="wb97x")``. The override
applies to energies, fixed steps and adaptive steps. It leaves the RKS
solution and its grid unchanged. A different functional can drive motion
even without a field because the initial density need no longer be stationary.
Inspect ``rt.xc`` for the selected functional. Names are case-insensitive.

* Local choices include ``lda`` (Slater exchange only), ``vwn`` (correlation
  only), ``svwn`` (also ``alda`` or ``svwn5``, Slater plus VWN5) and ``pz``
  (Slater plus Perdew–Zunger correlation).
* GGAs include ``pbe``, ``blyp``, ``bp86`` and ``pw91``. Global hybrids
  ``b3lyp``, ``b3pw91`` and ``pbe0`` use 20%, 20% and 25% exact exchange.
* Range-separated hybrids use fixed short- and long-range exact-exchange
  fractions. In inverse bohr, ``cam-b3lyp`` uses ω = 0.33 (19% to 65%),
  ``wb97x`` uses ω = 0.30 (15.7706% to 100%) and ``lc-wpbe`` uses
  ω = 0.40 (0% to 100%). PyQED combines full-range exchange with the
  exact or fitted short-range contraction. There is no tuning or added
  dispersion correction. Nuclear gradients for range-separated hybrids
  are unsupported. CAM-B3LYP follows Yanai, Tew and Handy
  (https://doi.org/10.1016/j.cplett.2004.06.011). The short-range
  integrals use incomplete Boys moments with Obara–Saika recurrence
  (https://doi.org/10.1063/1.450106) and a McMurchie–Davidson fallback
  (https://doi.org/10.1016/0021-9991(78)90092-X).
* Meta-GGAs include ``tpss``, ``scan``, ``r2scan``, ``m06`` (27% exact
  exchange) and ``m06-2x`` (54%). These use ordinary positive kinetic
  energy density in the length gauge. They omit the paramagnetic current
  correction and associated vector potential, so gauge invariance is
  not guaranteed. See Bates and Furche, https://doi.org/10.1063/1.4759080.
  Meta-GGAs support RKS energies and real-time propagation
  only. Check quadrature convergence separately.

These are adiabatic applications of ground-state functionals to restricted
densities, without XC memory. Standalone Libxc supplies the semilocal terms
for ``pz`` and all gradient-dependent choices. Set ``PYQED_LIBXC_LIBRARY``
if needed. A custom grid needs AO gradients or coordinates to switch from
a local to a gradient-dependent functional.

Functional references for the new choices are Becke and Perdew for BP86
(https://doi.org/10.1103/PhysRevA.38.3098 and https://doi.org/10.1103/PhysRevB.33.8822),
Perdew et al. for PW91 (https://doi.org/10.1103/PhysRevB.46.6671), Becke for
B3PW91 (https://doi.org/10.1063/1.464913), Chai and Head-Gordon for ωB97X
(https://doi.org/10.1063/1.2834918), Vydrov and Scuseria for LC-ωPBE
(https://doi.org/10.1063/1.2409292), Tao et al. for TPSS
(https://doi.org/10.1103/PhysRevLett.91.146401), Sun et al. for SCAN
(https://doi.org/10.1103/PhysRevLett.115.036402), Furness et al. for r²SCAN
(https://doi.org/10.1021/acs.jpclett.0c02405) and Zhao and Truhlar for
M06-2X (https://doi.org/10.1007/s00214-007-0310-x).

Short-range exchange in real time
---------------------------------

By default, range-separated hybrids use exact packed short-range integrals,
including when full-range integrals use RI. For a Hermitian complex density,
the exchange kernel reads each unique quartet once and uses the adjoint for
the reverse pair order. It skips Coulomb for the short-range correction.
General transition densities retain the nonsymmetric contraction.

To fit both ranges, select short-range RI before the ground-state calculation::

    from pyqed.qchem import Molecule, RKS

    mol = Molecule(atom="Li 0 0 0; H .2 .1 3", unit="bohr", basis="sto-3g")
    mol.build(eri="ri", auxbasis="def2-universal-jkfit",
              options={"short_range_exchange": "ri"})
    mf = RKS(mol, xc="cam-b3lyp").run()
    rt = mf.RTTDDFT().run(dt=0.05, nsteps=10, kick=dict(axis="z", strength=0.01))

This adapts Weigend's RI-K (https://doi.org/10.1039/B204199P) to the screened
operator. Both the auxiliary metric and three-center integrals use
:math:`\mathrm{erfc}(\omega r)/r`, with incomplete Boys moments in the
Obara–Saika recurrence (https://doi.org/10.1063/1.450106). The compiled
molecular builder whitens streamed blocks and stores packed AO-pair factors
separately for each range parameter. No short-range quartet array is built.
For CAM-B3LYP (Yanai, Tew and Handy, https://doi.org/10.1016/j.cplett.2004.06.011),
the exchange combination is :math:`0.65 K - 0.46 K_{\mathrm{SR}}`.

RKS and both real-time representations share the same fit. Orbital propagation
contracts occupied columns directly. Both ranges share the ``ri_cache_bytes``
budget. When the full-range factors are already contiguous AO matrices,
the entire budget goes to unpacking short-range factors. Density propagation
accepts general densities.
The fit requires complete supported Gaussian shells and the compiled RI
builder. Check the auxiliary basis and metric cutoff against the observable
of interest. Nuclear derivatives for range-separated hybrids
are unavailable.

RT-TDDFT KS-build reuse
-----------------------

``RKS.get_fock_energy(dm)`` returns the field-free Fock matrix and electronic
energy from one XC evaluation and one full-range J/K contraction for hybrids.
Range-separated hybrids also evaluate short-range exchange.
The default ``propagator="midpoint"`` reuses each endpoint Fock in the
half-step predictor. A trajectory of ``n`` steps costs ``2*n+1`` KS builds.
For one new build per fixed step, select ``propagator="extrapolated"``::

    rt = mf.RTTDDFT().run(dt=0.05, nsteps=80, propagator="extrapolated",
                          kick=dict(axis="x", strength=0.01))

Both the orbital and density representations evaluate the true endpoint KS
energy, including the nuclear contribution and excluding the applied field.
The extrapolated method needs ``n+1`` KS builds in total, including the initial
state. It uses one matrix exponential per step. Given the field-free endpoint
Focks :math:`F_n`, the internal midpoint prediction is

.. math::

    \widetilde{F}_{n+1/2} = (15 F_n - 10 F_{n-1} + 3 F_{n-2})/8.

This is quadratic Lagrange extrapolation. The first two steps use
:math:`F_0` and :math:`2F_1-F_0`, so their sum integrates a linearly varying
internal Fock over the two steps. The applied field is sampled directly at
each midpoint, including startup. Each run starts with empty history, even
when ``dm0`` comes from a prior run. Splitting a trajectory into short calls
repeats startup and can change the result.

This fixed-step, second-order adaptation of exponential midpoint (Castro,
Marques and Rubio, https://doi.org/10.1063/1.1774980) uses endpoint prediction
only. It omits the self-consistent corrections studied by Zhu and Herbert,
J. Chem. Phys. **148**, 044117 (2018), https://doi.org/10.1063/1.5004675.
The unitary update preserves orbital orthonormality but does not guarantee
time reversibility or bounded energy drift. Check the timestep against the
desired observable and duration. ``run_adaptive`` retains midpoint step doubling.

``benchmarks/benchmark_rt_propagators.py`` compares the two fixed-step methods
at the same timestep and at equal build counts. It reports warmed runtimes,
dipole and orthogonal-basis density errors at common times against midpoint
with eightfold refinement, and field-free energy drift. Timings exclude SCF,
grid construction and dipole integrals. Run from the repository root::

    PYTHONPATH=. python benchmarks/benchmark_rt_propagators.py /tmp/cam-rt --systems water benzene

For Hermitian densities, the packed s8 kernel contracts complex exchange
directly. Only the real symmetric density contributes to Coulomb. General
transition densities and direct integrals use separate real and imaginary
contractions. Both paths retain imaginary exchange coherences.
The midpoint integration formula and functional approximations are unchanged.

Occupied-orbital real-time propagation
--------------------------------------

``RTTDDFT.run`` now defaults to ``representation='orbitals'`` for restricted
closed-shell projectors. Each occupied column evolves in the complete AO
space; initial virtual orbitals are not propagated separately or excluded
from subsequent mixing. The AO density ``D = 2 C C†`` is still formed for
Coulomb and observables; XC density/gradients and RI/CD exchange contract
the occupied columns directly.
The full Fock matrix and its matrix exponential are still used. This reduces
exchange work without approximating the density by discarding eigenvalues.
Fractional/nonprojector initial densities must use ``representation='density'``.

The default orbital step uses the same explicit exponential midpoint predictor as the
density path. This is a second-order adaptation of the exponential integration
approach discussed by A. Castro, M. A. L. Marques and A. Rubio, *Propagators for
the time-dependent Kohn–Sham equations*, J. Chem. Phys. **121**, 3425–3433 (2004),
https://doi.org/10.1063/1.1774980. It is not a reproduction of self-consistent
ETRS or a higher-order Magnus scheme. Fixed-step
accuracy must be checked for the pulse, basis, functional and duration used.
No orthonormalizing projection is applied between steps.

Occupied RI exchange uses ``K = 2 sum_P (L_P C)(L_P C)†`` with the supplied
real RI/CD factors. A single real matrix product transforms the real and
imaginary occupied columns together. Only the smaller occupied products
need reordering for the final contraction. See F. Weigend, *A fully direct RI-HF algorithm:
Implementation, optimised auxiliary basis sets, demonstration of accuracy and
efficiency*, PCCP **4**, 4285–4291 (2002), https://doi.org/10.1039/B204199P.
The blocked implementation uses that identity; it does not reproduce that
paper's integral generation/screening machinery. RI/CD factorization errors
are unchanged from the underlying ground-state calculation.

The occupied exchange driver caches transformed auxiliary-factor layouts up
to ``ri_cache_bytes`` (default 64 MiB, zero disables reuse). This is additional
memory beyond source factors, temporary blocks and stored trajectory arrays.
It caches blocks that fit, leaving the rest uncached, and does not repeatedly
evict/rebuild all blocks when the working set exceeds the budget. Every run
creates a fresh cache. Geometry/basis/factors must remain fixed during a run;
construct a new RT driver after changing the molecular geometry.

For example::

    rt = RTTDDFT(mf, field=pulse).run(
        dt=0.1, nsteps=1000, store_dm=False, ri_cache_bytes=64 * 1024**2)
    occupied_coefficients = rt.orbitals
    final_density = rt.dm

``electron_counts`` and ``orthogonality_errors`` retain scalar diagnostics.
``store_dm=False`` avoids an AO-density history during long trajectories.
A restart uses ``dm0=rt.dm`` and the continued ``t0``. Alternative-potential
subclasses must override ``_orbital_fock_energy`` as well as the density-mode
hooks.

Occupied XC and adaptive propagation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The orbital path evaluates the exact closed-shell identities
``rho = 2 sum_i |psi_i|²`` and
``grad(rho) = 4 Re sum_i psi_i* grad(psi_i)`` in 2048-point blocks.
Real AO functions combine real/imaginary coefficient columns in a real BLAS
product. A shared AO-weighted density avoids three gradient–orbital products. XC
potential assembly still uses the full AO basis and the same grid, functional
and quadrature as the density path. There is no occupied-space truncation of
the Fock operator. ``RKS.get_fock_energy(..., occupied=C)`` assumes the supplied
coefficients and density describe the same doubly occupied state.

``run_adaptive`` adds standard step doubling to the same second-order
exponential midpoint step. It follows the accept-two-half-steps strategy
outlined in the GNU Scientific Library ODE manual,
https://www.gnu.org/software/gsl/doc/html/ode-initval.html, adapted to the
Castro et al. exponential propagation formulation cited above. It is not a
GSL solver or higher-order extrapolated propagator. The accepted state is
unitary; no Richardson orbital extrapolation or reprojection is used.

The error estimate is the Frobenius norm of the fine/coarse orthogonal AO
density difference divided by ``3 max(1, ||D_fine||_F)``. This makes the
criterion independent of rotations among occupied orbitals. The next step
uses a safety factor of 0.9 and a cubic-root controller, with size changes
limited to factors 0.2–2. Rejections retain the previous accepted state;
failure at ``dt_min`` or the trial limit raises an exception, retaining the
accepted history with ``success=False``. Histories contain irregular accepted
endpoints, and ``local_errors`` and ``rejected_steps`` expose the controller.
The tolerance estimates local density error, not global phase, excitation
energy, or spectral accuracy. A narrow unsampled pulse can evade this
estimator: set ``dt_max`` to resolve the fastest field variation and verify
tolerance and timestep convergence. Step doubling costs extra KS builds and
is not inherently faster than a well-chosen fixed step.

For example::

    rt = RTTDDFT(mf, field=pulse).run_adaptive(
        t_end=100., dt=0.1, dt_max=0.2, tol=1e-7,
        store_dm=False, ri_cache_bytes=256 * 1024**2)
