TDDFT and Ehrenfest Dynamics
============================

PyQED contains native linear-response TDDFT/TDA tools and an Ehrenfest dynamics
driver that can use TDDFT state data. The dynamics layer supports both
NAC-based propagation and an overlap-based locally diabatic formulation.

Linear-Response TDDFT
---------------------

The native TDDFT implementation lives in ``pyqed.qchem.tddft``. It builds the
restricted singlet A/B response matrices for RHF or native RKS references:

.. math::

   \begin{pmatrix}
   A & B \\
   -B & -A
   \end{pmatrix}
   \begin{pmatrix}
   X \\
   Y
   \end{pmatrix}
   =
   \omega
   \begin{pmatrix}
   X \\
   Y
   \end{pmatrix}.

TDA solves only the Hermitian A-block problem:

.. math::

   A X = \omega X.

Basic usage:

.. code-block:: python

   mf = mol.RHF().run()

   td = mf.TDDFT().run(nstates=3)
   print(td.e)

   tda = mf.TDA().run(nstates=3)
   print(tda.e)

Native molecular PWA supports pure-LDA, B3LYP, B3LYP5 and CAM-B3LYP RKS references.

Initial CAM-B3LYP solve with RI
-------------------------------

For a symmetry-enabled gas-phase RKS calculation with both Coulomb and
short-range RI fits, ``mf.TDDFT().run(nstates=2, tolerance=1e-10)`` can
reuse the reflection sectors of the orbital response. Both Cholesky fits,
their actual screening masks and the atom-centered XC grid must pass the
reflection checks described below. The solver forms small :math:`A+B`
and :math:`A-B` matrices in these sectors. It uses the full fit for
Coulomb and combines the two exchange products before gathering either
exchange permutation. A symmetric grid contribution needs only one
triangle outside the diagonal tiles.

The lowest orbital gaps can miss a low excitation in another symmetry
sector. To initialize Davidson, the code adapts the
`Casida equations <https://doi.org/10.1142/9789812830586_0005>`_
to each stable sector. For :math:`A-B=LL^T`, it obtains the lowest
squared frequencies of :math:`L^T(A+B)L`, reconstructs the two
amplitudes and merges candidates from every sector. TDA uses the
lowest eigenvectors of :math:`A` in each sector. A single global
`Davidson solve <https://doi.org/10.1016/0021-9991(75)90065-0>`_
retains inter-sector orbital-gap couplings. Full TDDFT uses harmonic
Ritz extraction (Morgan, 1991, https://doi.org/10.1016/0024-3795(91)90381-6).
These adaptations give no general stability or interior-root completeness
guarantee. Without stable sector seeds, the solver can include a trial
spanning the transitions with inverse-gap weights.

The initial sector workspace estimate is limited to 256 MiB, separate
from the MO factor and grid workspaces. When both sets of packed MO factors
fit in the 384 MiB exchange cache, the final residual check reuses them with
**all** pair combinations. It contracts the full quadrature and checks
each root at the requested tolerance. The first derivative call can
reuse these operators and a candidate for the upper neighbor.

Without usable reflection sectors, the two-fit solver can spend the
384 MiB on two projected J/K matrices including orbital gaps. Davidson
applies the GGA kernel to trial vectors. For at least 1,200 transitions,
at most three requested full TDDFT roots and the default subspace size,
the solver tries the Hermitian Casida reduction above. This requires
positive orbital gaps and Cholesky factors of :math:`A-B` and of
:math:`A+B` without the semilocal kernel. The latter factor preconditions
both Davidson and the subsequent orbital response. Three inverse iterations
on a deterministic trial block improve the low-frequency starting space
without evaluating XC. The solve includes one upper neighbor when available.
The original X/Y equations must pass the stricter of the requested tolerance
and :math:`10^{-10}` for every root, including that neighbor.

If factorization or iteration fails, or the residual check fails, the
solver retries with nonsymmetric Davidson. A nonpositive squared frequency
raises an error. If neither representation fits, the solver streams integral
and grid actions. A failed projected-response check also triggers a direct
retry. After rejecting projected J/K matrices, derivatives verify CPKS
solutions against independently induced fields.

``td.solver_info`` reports the final ``response_residuals`` and the
``response_block_sizes`` for reflection sectors or ``ri_response_bytes``
for projected J/K matrices and their retained factors. The Hermitian path
reports ``casida`` and, for a saved neighbor, ``neighbor_residual``.
A new solve clears the cache.

Gradients
---------

PyQED analytically differentiates pure-LDA, B3LYP, B3LYP5 and CAM-B3LYP singlet
TDA/TDDFT total state energies::

   ground_gradient = mf.grad()
   td = mf.TDDFT().run(nstates=3)
   grad = td.grad(state=1)

``td.grad()`` defaults to the first excited state. The result has shape
``(natom, 3)`` in hartree/bohr. Use ``td.grad(state=0)`` for the ground
state or ``td.grad(state=2, atmlst=[0, 2])`` for selected atoms in S2.
For a root-followed finite-difference check, use
``td.grad(state=1, method="finite_difference", step=5e-4)`` with a step in bohr.

Pure LDA uses orbital adjoints. Hybrids use forward CPKS or the state-pair
adjoints described below. Both include analytic integral and XC derivatives
and moving-grid response. For hybrids, the scanner checks the upper neighbor
of the highest requested root when available.
Only the requested states enter tracking and dynamics. Gradients and
PWA couplings share the orbital response and projected XC potentials.
The moving-grid calculation removes uniform translation from the
one-sided overlap derivative and reconstructs one atom's derivatives
from the other centers. This adapts the formulation of
Furche and Ahlrichs, JCP **117**, 7433 (2002),
`doi:10.1063/1.1508368 <https://doi.org/10.1063/1.1508368>`_.
Real closed-shell gas-phase references, exact or CD/RI ERIs and isolated
excited roots are supported. Integral derivatives use PyQED's native
Gaussian engine. ``backend="pyscf"`` remains an
explicit reference calculation whose forces need not match native energies.
RKS convergence requires energy change below ``conv_tol`` and the physical
Fock commutator residual below ``conv_tol_grad``. Density change is diagnostic
only; final orbitals are canonicalized with the physical Fock. Leaving
``conv_tol_grad=None`` conservatively uses ``conv_tol``. An independently
chosen residual tolerance must be validated against forces, phase-aligned
couplings and energy drift rather than energy agreement alone. Set these
attributes on the RKS reference before creating the dynamics scanner.

Callable TDDFT scanner
----------------------

Converged native TDA and TDDFT objects are themselves molecular scanners. They
provide:

* ``evaluate(coords) -> (energies, grads, nac)``
* ``as_scanner()``
* ``point_data(coords)``
* ``state_overlap(coords_ref, coords_other)``
* ``normal_modes()``

Example:

.. code-block:: python

   from pyqed.qchem import RKS

   td = RKS(mol, xc="lda,vwn").run().TDDFT().run(nstates=2)
   td.nac_method = None  # Return zeros for the couplings.

   scanner = td.as_scanner()
   energies, grads, nac = scanner(mol.atom_coords())

For TDA, ``state_overlap`` and ``nac_method = "overlap_fd"`` use the shared exact
restricted singlet-singles contraction described under ``Wavefunction
Overlaps`` in the GW/BSE documentation. TDA amplitudes are normalized in the
singlet-CSF metric (including conversion from PySCF's norm-1/2 convention),
and the closed-shell reference is included. No CISD doubles arrays are
allocated. This adapts Lowdin's determinant algebra (Phys. Rev. 97, 1474,
1955, doi:10.1103/PhysRev.97.1474) using exact determinant updates; it is
inspired by Lee et al. (JCTC 15, 882, 2019,
doi:10.1021/acs.jctc.8b01049), without their TLF approximation. Finite
differences of these overlaps retain the existing step-size error. Full
TDDFT X/Y wavefunction overlaps remain unsupported by this NAC path.

Analytic TDA/TDDFT derivative couplings
---------------------------------------

``td.nac()`` computes the couplings at the current geometry using the solved
orbitals and excitation amplitudes. The default is the analytic
pseudo-wavefunction approximation (PWA).

.. code-block:: python

   mf = RKS(mol, xc="cam-b3lyp").run()
   td = mf.TDDFT().run(nstates=2)
   grad = td.grad(state=1)
   nac = td.nac()  # S0, S1 and S2
   ground = mf.grad()  # Reuses S0 from the same response
   d12 = nac[1, 2].reshape(mol.natom, 3)

The returned array has shape ``(nstates, nstates, 3*natom)``, is
antisymmetric in its state indices, and is expressed in inverse bohr.
``run(nstates=2)`` requests two excited roots. The state count in
``td.nac(nstates=2)`` includes the ground state, so this call returns
the couplings for S0 and S1. Use ``td.evaluate(coords)`` to obtain
energies, gradients and couplings together at a supplied geometry.
``td.nac_method`` controls both direct evaluation and the scanner.

With the default PWA, ``mf.grad()``, ``td.grad()`` and ``td.nac()`` share
derivatives in any order when ``td`` uses the same RKS reference.
Calling a TD method first supplies the ground gradient to ``mf.grad()``.
Calling ``mf.grad()`` first computes only the ground gradient. Subsequent
TD response skips its ground-state contractions and reuses core and
one-sided overlap derivatives when together they fit within 32 MiB.
The orbital response still requires the derivative of the Fock matrix.
The cache retains no four-index integral derivatives.

A full excited-state gradient computes the
couplings for all solved roots. The TD object caches the resulting arrays,
so requesting another covered state, an atom subset or fewer pairs reuses
that response. Returned arrays can be edited independently. Rerunning SCF
invalidates both caches. Changing excitation amplitudes or rerunning TD
preserves the ground gradient for an unchanged reference.
After changing the geometry, quadrature, functional or integral settings,
rebuild the affected inputs and converge RKS again. A new RKS solution
requires a new TD solve. A failed rerun invalidates the old solution.
Keep AO tables and integral buffers immutable while using a reference.

For gradients alone, especially with many excited roots, set
``td.nac_method = None`` before calling ``td.grad()`` to skip the pair calculations.
Restore ``td.nac_method = "pwa"`` to request analytic couplings again. A ground-state
or partial-atom gradient requested first also skips the joint calculation.
For hybrids, requesting a larger set after a truncated ``td.nac(nstates=...)``
requires a new response. The larger calculation can reuse the same
fitted LR operators and preconditioner.

For native pure-LDA PWA, forces and couplings share a CPKS adjoint operator.
For B3LYP, B3LYP5 and CAM-B3LYP, the driver either shares each forward
CPKS solution across roots or contracts state-pair adjoints against
the nuclear perturbations. The same projected derivative
gives excitation gradients on its diagonal and excited-pair numerators off
the diagonal. The latter are divided by the signed energy gap and combined
with occupied and virtual orbital connections. Ground–excited couplings
use the occupied–virtual connection and the RPA-normalized X minus Y.
Both exchange permutations retain 20% exact exchange for B3LYP and B3LYP5.
For CAM-B3LYP the orbital response and both response blocks differentiate
65% full-range exchange minus 46% short-range erfc exchange, including
Gaussian center motion at fixed :math:`\omega=0.33\,a_0^{-1}`.
This uses the range separation of Yanai, Tew and Handy, Chem. Phys. Lett.
**393**, 51 (2004), `doi:10.1016/j.cplett.2004.06.011 <https://doi.org/10.1016/j.cplett.2004.06.011>`_.
CAM-B3LYP uses exact short-range exchange by default. For a separate
short-range fit, build the molecule before RKS with ``eri="ri"`` and
``options={"short_range_exchange": "ri"}``. This RI-K adaptation
(Weigend, https://doi.org/10.1039/B204199P) includes the erfc metric
and auxiliary-center derivatives with fixed rank and screening mask.
For three or more differentiated atoms, matching primary and auxiliary
bases let both fits share one shell traversal. The driver selects the
required Cartesian axes after the root isolation and symmetry checks.
It stores the two primary center contributions and uses translation
invariance for the auxiliary center. The metric needs only one
antisymmetric center contribution.
Each fit can retain up to 1 GiB of center components. Larger fits stream
one atom at a time if the three directions fit in 256 MiB, or one
Cartesian direction at a time otherwise. Each fit uses its own
metric and applies its screening mask before transforming
to spherical AOs. The shell kernel reuses scratch space across shell
pairs. Each fit caches a sparse Cartesian-to-spherical pair transform
when its estimated construction cost fits in 32 MiB. Larger transforms
use the blocked contraction. Neither path adds a screening threshold.

The three-center kernel adapts the Gaussian recurrence of Obara and
Saika, JCP **84**, 3963 (1986), https://doi.org/10.1063/1.450106.
All Cartesian components of an auxiliary shell share the same horizontal
transfer coefficients. The vertical recurrence plan depends on angular
orders, coincidence of the primary centers and the applicable reflections.
For cached first derivatives, the kernel checks each shell triplet for
Cartesian planes through the origin containing all three centers exactly.
A derivative reverses parity along its axis, so only products that are
even after differentiation contribute. The kernel omits the corresponding
zero terms before evaluating the recurrence. Neither near-planarity nor
the point-group label alone permits pruning. The full-range and erfc fits
still evaluate their own radial integrals and metric derivatives.
The orbital and TDDFT response solvers contract
short-range exchange in auxiliary blocks, without a short-range Coulomb
term. For two fits, streamed Davidson can reuse up to 384 MiB of occupied
and virtual exchange blocks across both ranges (16 MiB for one fit).
The cache can serve trial vectors of different block widths. A fit that
exceeds the remaining space is transformed in batches. When GGA pair products exceed the grid cache,
narrow real trial blocks use the occupied-orbital XC kernel from CPKS.

The streamed fit keeps the Cholesky root, Cartesian auxiliary norms and
primary screening bounds on the molecule if they fit in 32 MiB per
range. The driver checks the fit key and both bases before reuse.
Changing the geometry or rebuilding the molecule clears these arrays.
For disk-loaded Cholesky fits the driver rebuilds the metric as needed.

For multiple atoms and a full-rank Cholesky fit, the driver can reuse
the Coulomb-metric coefficients :math:`Q=M^{-1}V` for the three-center
integrals :math:`V` and metric :math:`M`. For any split
:math:`M'=R+R^T`, the fitted ERI derivative is :math:`W^T Q + Q^T W`
with :math:`W=V'-RQ`. For one nuclear displacement with cached spherical
RI components, :math:`R` is the first-index derivative of the metric.
Only the displaced auxiliary rows and the AO pairs touching the moving
atom are needed. The driver contracts these blocks directly for Coulomb,
exchange and packed transition weights. General transition fields can
expand the blocks on demand. Other directions use :math:`R=M'/2`.
Both splits give the same fixed-rank derivative. The driver solves
:math:`Q^T L=B^T` in auxiliary blocks with the packed AO pairs contiguous,
where :math:`M=LL^T` and :math:`B=L^{-1}V`. Coulomb derivatives reuse
:math:`QD` for an unchanged packed density :math:`D`. Explicit exchange uses the occupied
orbitals that generated the converged SCF density before the final Fock
diagonalization. The driver verifies that they reproduce the stored
density exactly and uses the full density if this check fails or the
factor is too large. Orbital relaxation uses the canonical occupied
orbitals. These arrays have a separate 1 GiB budget per fit. The driver
prepares the directional cache after building CPKS and releases the
expanded derivative factors before moving to the next direction.
Larger fits use directional factor differentiation. For Cholesky RI,
the driver symmetrizes :math:`L^{-1}M'L^{-T}` before extracting its lower
triangle to suppress roundoff amplified by the triangular solves.
Spectral fits retain the response of the discarded metric eigenspace.

For cached three-center derivatives, Cartesian sign flips can relate
auxiliary centers when the geometry, Cartesian powers, exponents and
contraction weights map exactly within numerical precision. The shell
kernel stores only the representative auxiliary rows. Reconstruction applies
the signs of all three functions and the derivative axis, swapping the
two primary derivative slots when the packed AO order reverses. If the
spherical maps preserve the signs and both screening masks are invariant,
the driver can screen and project the representative rows once. It
batches :math:`RQ` over the active rows of each axis when space permits.
Otherwise each fit screens the reconstructed Cartesian entries on the
destination center before projection. This reduction is
independent of the quadrature and the electronic state. Unmatched
centers are evaluated directly. The full core-Hamiltonian gradient can
also use verified reflections to evaluate one packed AO pair per orbit.

For a single displacement, only AO pairs and auxiliary rows belonging
to the displaced center enter the sparse spherical projection. The
metric derivative has support in the moving auxiliary rows and columns.
The driver uses those blocks for :math:`M'Q` when fewer than half the
rows move, and the full product otherwise. Both include the complete
auxiliary response.

The GGA grid response combines occupied overlap changes and center
motion in one potential build per direction. For six or more directions
or a new AO Hessian larger than 64 MiB, the driver evaluates six independent
second derivatives in panels. The same pass builds the transition and
ground-density changes and AO motion terms. Large work arrays can use
temporary files under ``PYQED_SCRATCH_DIR``. Smaller requests can keep a
Hessian grid within the call. The occupied overlap contribution can use
occupied orbitals and their gradients within a separate 32 MiB limit.
Both paths include moving weights and AO Hessians.

On symmetry-enabled atom-centered grids, the XC part of the CPKS matrix
uses Cartesian reflections that preserve the geometry, reference density,
quadrature, point ownership and GGA kernel. The grid permutations must
commute and square to the identity. The code sums the weights of each
orbit, including points on reflection planes, and evaluates the orbital
products at one representative. Only pairs of transitions with matching
reflection parities contribute. A grid kernel generates transition values,
Cartesian gradients and their weighted XC products directly in sector
order. Separate rotations of the occupied and virtual spaces allow
degenerate partners to mix. If no valid reflection remains or either
orbital space fails the parity check, the code contracts the full grid.
Both paths use the same quadrature.
For large response matrices workers update disjoint rows of the lower
triangle from a shared grid panel. Smaller systems can distribute grid
panels instead.

For CAM-B3LYP with two Cholesky RI fits, the driver checks both Cartesian
bases and screening masks before using a reflection for the entire CPKS
system. It forms the Coulomb and both exchange permutations from MO pairs
of equal parity. Crossed exchange can require a different pair sector from
the direct product. The solver factors each block and rotates solutions
and Davidson actions back to the original MO basis. It retains the full
rotated orbital-gap operator, correcting small couplings between sectors
by block solves. A shifted Cholesky test bounds the correction and checks
conditioning across sectors. If the coupling is too large or the bound
fails, the driver uses the dense matrix. The dense path can still reduce
the XC contribution separately.

When the initial LR solve did not retain an upper neighbor to check
root isolation, the two-fit CAM-B3LYP driver can reuse the CPKS matrix
:math:`A+B` and accumulates :math:`A-B` from the same exchange blocks.
Davidson uses these matrices for the extra TDA or TDDFT root and leaves
the requested states unchanged. Each fit can reuse up to 256 MiB
of transformed MO factors. The two contractions share the same
occupied–virtual pair products.
If :math:`A-B` would exceed 256 MiB,
Davidson uses the usual matrix-free response. Both paths require the
same residual tolerance and energy separation.

For hybrid derivatives, ``td.solver_info["derivatives"]`` reports the CPKS
method (``forward``, ``adjoint`` or ``adjoint_lu``), the number
of independent nuclear directions, the largest CPKS residual and the
smallest adjacent gap of a requested root in hartree. The residual is
the Euclidean norm in the original virtual–occupied basis divided by
the larger of one and the right-hand-side norm. Residuals above
:math:`10^{-9}` or nonfinite results raise before the response is cached.
An expanded root search must reproduce the retained energies in order.
The code rejects individual derivatives for gaps below :math:`10^{-7}`
hartree. This guard cannot certify that every low root was found or that
a finite gap is physically converged. Check the gap and couplings against
the quadrature and solver thresholds.

When constructed for CAM-B3LYP with both RI fits, RKS defaults to
``conv_tol=1e-10``. Unless specified separately, ``conv_tol_grad`` uses
that value for the physical Fock commutator. This reduces orbital errors
that can mix close roots. For a close pair, reconverge the reference
and solve the response again at tighter tolerances, for example
``mf.run(conv_tol=1e-11, conv_tol_grad=2e-12, max_cycle=200)`` followed
by ``td = mf.TDDFT().run(nstates=2, tolerance=1e-11)``. Compare signed
couplings only after matching the phases of both states.

For two RI fits the derivative driver can form the sensitivity of each
distinct state pair to both sets of factors once, then contract these
weights with the same factor derivatives used for orbital relaxation.
Both exchange permutations are needed for nonsymmetric transition
densities. For occupied orbitals :math:`O`, virtual orbitals :math:`C_v` and
amplitudes in occupied–virtual order, define :math:`X_i=C_v x_i^T` and
:math:`Y_i=C_v y_i^T`. When the columns of :math:`[O,X_i,Y_i]` are fewer
than the AOs, the BLAS kernel uses these columns to contract the exact
transition :math:`D_i=O X_i^T+Y_i O^T` one auxiliary row at a time.
It drops no amplitudes. The general path reuses both orientations of
each right transition across left states. Both AO orientations fold into
one lower-triangular pair weight. If both fits together would exceed
768 MiB of packed weights, cached spherical center derivatives allow
projection one fit at a time. The driver splits larger fits into
auxiliary rows and keeps the full inner contraction of the metric
response. The projected values for each coordinate and state pair
survive after the temporary weights are released. If compact center
derivatives are unavailable for such a calculation, or there are at
least as many excited states as independent directions, the driver
contracts the transition fields separately for each direction.
These paths use the same integral and solver thresholds.

For a small number of state pairs, the driver also contracts the induced
Fock response against their occupied and virtual difference densities.
It applies the self-adjoint J/K response and the transposed XC kernel
once per pair and reuses the projections for every nuclear direction.
This path requires at least two directions per pair and a projection
workspace estimate within 768 MiB. The block solver can also reuse
occupied–virtual and occupied–occupied pair products for the J/K response
to occupied overlap motion when the packed map fits within 256 MiB.
Otherwise it applies the corresponding response directly.

For full Cartesian TDDFT derivatives with projected J/K matrices, the driver
can eliminate orbital relaxation using state-pair adjoints. This applies to
at least 1,200 transitions and at most three excited roots, when the grid and
pair workspaces fit and there are at least twice as many nuclear directions
as adjoints. Two excited states require three diagonal or off-diagonal
excitation derivatives and two ground–excited connections for PWA.
The driver checks :math:`(A+B)(X+Y)=\omega(X-Y)` with the two orientations
of the AO transition fields. When each relative residual is at most
:math:`10^{-11}`, it reuses the associated ground–excited responses and
solves just the three state-pair equations. Otherwise it refines the
connections in the same block using :math:`X+Y` as the initial guess. Setting
``td.nac_method = None`` before a single excited gradient reduces the
solve to one right-hand side.

The block iteration adapts
`Saad and Schultz's GMRES <https://doi.org/10.1137/0907058>`_.
It applies XC to trial vectors and can cache occupied and virtual values
and first derivatives up to 2,560 MiB. For large atom-centered grids,
the preconditioner can use a second grid with 24 radial points and 50
Lebedev directions per atom. The calculation uses it when the requested
grid has at least ten times as many points and both tables fit the budget.
With :math:`M` the fitted gap plus J/K matrix and :math:`F_c` the coarse XC
response, the left preconditioner is
:math:`(I-T+T^2)M^{-1}`, where :math:`T=M^{-1}F_c`.
The physical matrix action, residual check, weight derivatives and AO
motion all use the requested grid. The derivative kernel contracts
radial moments once for the six distinct Cartesian AO Hessian components.
Moving Becke weights use the reverse product rule, including point motion,
without dividing by switches that can vanish.

The driver releases the cached grid panels before preparing the three-center
derivative planes. A stalled iteration retries
with dense LU. Both adjoint solves check the original equations using
independently induced fields. These checks certify the requested residuals
only. They do not establish global nonsingularity. Ineligible calculations
use forward CPKS. Both forms retain the same moving-grid, auxiliary-basis
and short-range exchange terms.

With molecular symmetry enabled, full moving-grid CAM-B3LYP derivatives
can use equivalent atoms for two Cholesky RI fits. Only Cartesian sign
flips preserving the geometry, basis, quadrature, ground density, both
screening masks and each isolated root up to sign are used. The driver
transforms each coupling with both state signs and the Cartesian signs.
It skips a coordinate only if symmetry forces every component there to
vanish. If no reduction saves work, it uses the translational reduction.

The timing fixture in ``benchmarks/profile_cam_ri.py`` records the initial
LR solve including block construction, seeding and residual checks separately
from SCF and both derivative calls. The benzene case uses the
`benzene equilibrium geometry <https://doi.org/10.1021/jacs.3c03109>`_
and the lowest two singlet excitations. It uses spherical def2-SVP
on both elements, def2-universal-JKFIT for both fits, and a 24 by 50
moving grid on each atom. This tests runtime and numerical consistency.
It does not establish basis or grid convergence or reproduce the
`CIS/6-31G** calculation at the excited-state minimum <https://doi.org/10.1021/jz3006173>`_.

For naphthalene, the same script uses an idealized planar geometry with 1.40 Å C–C and 1.08 Å C–H
distances, the same two fits and the same grid per atom. It targets the
two lowest singlet roots without assigning their characters. The
`reference study <https://backend.orbit.dtu.dk/ws/portalfiles/portal/237765874/JPCA_MCD_CC_MICHL_REVISION.pdf>`_
compares RI-CC2 and TDDFT with aug-cc-pVDZ at the optimized ground-state
geometry. Here the fixed geometry and unaugmented def2-SVP basis on all
centers serve a runtime comparison.

.. rubric:: Validating the distorted geometry

``benchmarks/validate_cam_ri.py`` bends that structure out of plane and
displaces five atoms to break the remaining symmetry. The resulting
18-atom :math:`C_1` structure tests two closely spaced singlets. It uses
spherical def2-SVP without diffuse functions, def2-universal-JKFIT for
both ranges and a moving Treutler–Ahlrichs / Lebedev grid. This is a
numerical stress test separate from the
`optimized structure and aug-cc-pVDZ study <https://doi.org/10.1021/acs.jpca.0c09669>`_.

Run from the repository root with ``PYTHONPATH=.``, a job memory limit
and a separate output directory per grid. Distribute the 204 independent
SCF and LR solves using nonoverlapping subsets of directions with
``displace --indices 0 1 ...`` as needed.

.. code-block:: bash

   python benchmarks/validate_cam_ri.py results center --grid 50 110
   python benchmarks/validate_cam_ri.py results spectrum
   python benchmarks/validate_cam_ri.py results displace
   python benchmarks/validate_cam_ri.py results check

The center uses ``td.grad(state=1)``, ``td.nac()``, ``mf.grad()`` and
``td.grad(state=2)`` on one solution. Add ``--nac-first`` to reverse
the first two calls. The saved ``derivative_times`` always lists the
gradient first. Add ``--profile`` to save ``center.prof`` for pstats.
Use separate fresh runs without profiling for wall times.
The spectrum check diagonalizes
the full singlet Casida problem in transition space. Each displaced
solve targets one extra excited root. Signed overlaps of the transported
X/Y amplitudes assign the roots and their phases. Differences of total
energies check all three gradients. A separate check differentiates
the excitation gap directly. Derivatives of occupied projectors
and transported amplitudes check both ground–excited couplings and both
orders of the excited pair independently of the analytic response.

Richardson extrapolation uses steps of :math:`4\times10^{-4}` and
:math:`2\times10^{-4}` bohr along 51 orthonormal translation-free
directions. The check reconstructs all 54 Cartesian components and
tests translation separately. Rotations remain because the grid is
discrete. Screening is off by default in the benchmark to avoid mask
changes between geometries. Use ``center --screened`` to test default
RI and grid basis screening at the same tight SCF and LR tolerances.
Repeat the center on finer grids before using a small-gap coupling in
dynamics.

In the 50 × 110 unscreened check on this structure, the largest
Cartesian errors after extrapolation were below :math:`7.4\times10^{-9}`
hartree/bohr for the total gradients, :math:`2.3\times10^{-8}`
inverse bohr for ground–excited couplings and :math:`1.11\times10^{-5}`
inverse bohr for the two orders of the excited pair. The relative vector error
of each coupling was below :math:`2.2\times10^{-7}`.

On the same geometry, repeating the analytic calculation with the
default 50 × 110 grid, screening, SCF and LR settings gave maximum
differences against that unscreened numerical reference of
:math:`7.7\times10^{-9}` hartree/bohr for gradients and
:math:`7.8\times10^{-6}` inverse bohr for couplings. The finite-difference
step matters for the close pair. In the worst direction on the
unscreened grid, halving both steps reduced the largest excited-pair
error from :math:`1.14\times10^{-5}` to :math:`2.02\times10^{-6}`
inverse bohr.

Grid sensitivity was much larger. With default screening, the
50 × 110, 75 × 302 and 99 × 590 grids gave excited-pair gaps of
12.059, 12.615 and 12.614 meV and coupling norms of 65.573, 62.022
and 62.066 inverse bohr. The phase-aligned coupling vector changed by
5.57% and then 0.107% relative to the preceding grid. For this geometry,
start at 75 × 302 and check the observable at 99 × 590. A screened
directional check on each of these two grids agreed within
:math:`6.7\times10^{-9}` hartree/bohr and :math:`2.0\times10^{-6}`
inverse bohr. Other geometries, especially near a crossing, require
their own convergence checks.

The auxiliary basis affects the accuracy of the fit. See
:doc:`qchem_architecture` for details. All three hybrids require third
derivatives of the semilocal functional from Libxc.
The hybrid implementation stores the occupied–virtual CPKS matrix and
packed integral derivatives for the requested coordinates with exact ERIs.

Orbital connections include AO motion; direct state/pair contractions retain
the moving grid and third XC derivatives without building A/B derivative
matrices. There are no nuclear finite differences or mirrored
SCF/TDDFT calculation. Both TDA and full X/Y TDDFT are supported, restricted
to real closed-shell references with exact or CD/RI ERIs and isolated roots.
Other GGAs/hybrids, solvent and embedding are unsupported. CD/RI factor and metric
response is local to fixed pivots/rank; see :doc:`qchem_architecture` for
method references, numerical thresholds and implementation restrictions.
RKS and TDDFT/PWA explicitly select native overlap, core-Hamiltonian, and ERI
derivatives. In the LDA adjoint path, CD contracts adjoint weights
inside the shell kernel; RI streams primitive three-center/metric derivatives.
Explicitly PySCF-owned TD objects retain their separate gradient-polarization implementation.
Molecular ``"quadratic"``
response is unavailable and raises at setup; private equation-level QRA
helpers are retained for development only.

For FSSH, ``FSSH(td).sample(ntraj)`` samples both nuclear
positions and momenta from the zero-temperature harmonic Wigner distribution.
Pass ``temperature=300.0`` for thermal Wigner sampling.  Cartesian values can
still be imposed explicitly with ``position=...`` and ``momentum=...``.

Each FSSH trajectory passes its own previous electronic frame as an SCF guess.
Occupied orbitals are projected using cross-geometry AO overlaps and orthonormalized
in the new AO metric. Electron count and SCF convergence requirements are
unchanged. TDDFT solves selected roots using Davidson by default.

The native PWA adapts Eq. (33) of the
pseudo-wavefunction formulation described
by X. Zhang and J. M. Herbert, *J. Chem. Phys.* **142**, 064109 (2015),
`doi:10.1063/1.4907376 <https://doi.org/10.1063/1.4907376>`_, with ETF context
from X. Zhang and J. M. Herbert, *J. Chem. Phys.* **141**, 064104 (2014),
`doi:10.1063/1.4891984 <https://doi.org/10.1063/1.4891984>`_. PWA omits the
quadratic transition-density blocks and does not inherit QRA accuracy claims.
The implementation subtracts the atomwise mean coupling to remove uniform
translation. This projection is not a full electronic-translation-factor
implementation. Native PWA does not depend on the PySCF response solver.
GPU4PySCF is an
optional TDA/PWA validator, not a runtime dependency.

Ehrenfest Equations
-------------------

Ehrenfest dynamics propagates classical nuclei and a coherent electronic state:

.. math::

   i\dot{c}_I =
   E_I c_I
   - i\sum_J \dot{R}\cdot d_{IJ} c_J,

.. math::

   M_A \ddot{R}_A =
   -\sum_{IJ} c_I^* c_J
   \langle \Phi_I | \nabla_A H_e | \Phi_J \rangle.

In the adiabatic NAC representation, derivative couplings are

.. math::

   d_{IJ}(R) = \langle \Phi_I(R) | \nabla_R \Phi_J(R) \rangle.

Overlap-Based Local Diabatic Propagation
----------------------------------------

For the overlap-based path, PyQED computes the state overlap between adjacent
geometries:

.. math::

   S_{IJ}(t,t+\Delta t)
   =
   \langle \Phi_I(R_t) | \Phi_J(R_{t+\Delta t}) \rangle.

The overlap is unitarized to define a local diabatic transformation. Electronic
propagation and force construction are then performed in this locally diabatic
frame, avoiding explicit derivative coupling vectors for the propagation step.

Usage:

.. code-block:: python

   from pyqed.namd.mf import TDDFTEhrenfest, TDDFTDriver

   driver = TDDFTDriver(mol, nstates=3, xc="lda,vwn", nac_method="overlap_fd")
   dyn = TDDFTEhrenfest(mol, ntraj=20, nstates=3, nac_driver=driver)

   dyn.sample(init_state=1, distribution="thermal_wigner", temperature=300.0)
   dyn.run(dt=0.1, nt=100, electronic_representation="overlap")

Use ``electronic_representation="overlap"`` for the locally diabatic overlap
formulation. The default non-overlap path uses the wrapped scanner and NAC
array returned by the driver.

Wigner Sampling
---------------

``TDDFTEhrenfest.sample()`` initializes nuclear positions and momenta from
normal modes. The default distribution is thermal Wigner sampling:

.. math::

   \sigma_q^2 =
   \frac{1}{2\omega}\coth\left(\frac{\omega}{2 k_B T}\right),
   \qquad
   \sigma_p^2 =
   \frac{\omega}{2}\coth\left(\frac{\omega}{2 k_B T}\right).

The implementation also accepts explicit ``q_var`` and ``p_var`` if the user
wants to override the frequency-based defaults.

Choosing NAC or Overlap
-----------------------

* Use NAC propagation when reliable analytic or finite-difference NACs are
  available and you want the traditional adiabatic formulation.
* Use overlap propagation when state overlaps are more robust or cheaper than
  explicit NACs.
* Use ``nac_method="none"`` for purely adiabatic state energies/gradients with
  zero derivative coupling.
* Use ``nac_method="overlap_fd"`` when finite-difference overlaps should be
  converted into approximate NACs.

Related Pages
-------------

* :doc:`pyqed.namd`
* :doc:`qchem`
* :doc:`theory`
* :doc:`geometric_quantum_dynamics`
