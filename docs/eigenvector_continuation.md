# Molecular eigenvector continuation

`pyqed.qchem.EC` learns an electronic subspace from wavefunctions. A prediction can
supply a small Hamiltonian, Ritz energies and physical wavefunction overlaps for
LDR. The class has no nuclear grid, propagation or sampling policy.

## Spin-adapted CASCI

This small regression example uses PyQED's LiH/STO-3G test system, two active
electrons in two spatial orbitals and one inactive orbital. Distances are in bohr.
It checks the interface, without claiming spectroscopic accuracy.

```python
from pyqed.qchem import CASCI, EC, Molecule

mol = Molecule(atom="Li 0 0 0; H 0 0 3", basis="sto-3g", unit="bohr").build(eri="s8")
mf = mol.RHF().run(tol=1e-10, conv_tol_grad=1e-8)
mc = CASCI(mf, ncas=2, nelecas=2, multiplicity=1).run(nstates=3, method="csf")
ec = EC(mol).fit([mc.frame()], states=[0, 1])

left = ec.point(mol)
right = ec.point([[0., 0., 0.], [0., 0., 3.15]])
print(ec.rank, right.energies, ec.link(left, right))
print(ec.link(left, right, method="exact"))
print(ec.residual(mc))
ec.add(mc, states=[2])
```

Use `fit([mc1, mc2, ...], states=[...])` for solved CASCI objects, their compact
`CASCIFrame` snapshots or database records containing a `frame` field. Supply a
common electron count, total spin, active space, canonical full spin-sector CSF
order, AO type and atom order. Compact frames cannot verify all molecular
metadata. Check the database protocol before mixing records. Root indices
are zero based within each record. Omitting `states` takes every available
root on that call. With `EC(mc).fit(geometries, states=[0, 1])`,
a configured CASCI template generates spin-adapted training samples. A callable
scanner can also supply converged CSF samples. Geometry-dependent choices of
the active space should be made consistently by that scanner.

`add` recomputes the reduced basis and derived tables from retained snapshots.
All earlier points become invalid for links. Use `ec.save(path)` and
`EC.load(path)` only with trusted local pickle files. Fitted molecular models
omit the training scanner and the original AO integral cache. They still accept
additional solved samples. Restore a scanner explicitly to generate new ones.

## Orbital convention and the two overlaps

This implementation adapts [Frame et al., PRL 121, 032501 (2018)](https://doi.org/10.1103/PhysRevLett.121.032501)
and the transported molecular representation of [Atalar et al.](https://arxiv.org/abs/2403.12275).
The common coefficient space is defined by the first training frame. The
default polar alignment rotates the active orbitals in atom-following Löwdin
coordinates and counter-rotates training wavefunctions. It cannot restore a
missing orbital when the physical active space changes. Set `align=False`
for an existing common orbital labelling, including the projected pyrazine
workflow. For exact reproduction, use the original reference labels before
RHF projection, or supply the original tracked target orbitals explicitly.

For CASCI and reduced SU(2) DMRG samples, `align="lowdin"` is equivalent to
`align=True`. To test physical maximum overlap, use
`ec = EC(mol, align="physical").fit(samples)`. This adapts
[Schönemann's orthogonal Procrustes solution](https://doi.org/10.1007/BF02289451)
to the cross-geometry Gaussian AO metric. With active coefficients $C_Q$
and the first training frame fixed at $Q_0$, the target orbitals become

$$
C_Q R_Q,\qquad R_Q=\operatorname{polar}
\left[C_Q^\dagger S_{\rm AO}(Q,Q_0) C_{Q_0}\right].
$$

Training coefficients undergo the inverse rotation. Both choices keep
the same RHF occupied and virtual subspace selection. Only the final
active rotation changes. A rank-deficient cross projection is rejected.
Use consistent molecular orientations and origins because the physical
overlap responds to relative translation and rotation. Exact links still
use the full orbital overlap between the two endpoints.

Orbital transport keeps the meaning of each orbital label as the nuclei
move. For example, the bonding orbital of minimal H₂ remains the normalized
sum of the two atom-centered 1s functions. The centers and normalization
change with the bond length. In larger bases a sign flip, permutation or
rotation within an orbital block can obscure this correspondence. Alignment
chooses consistent labels so that a given CSF coefficient has the same
interpretation at each geometry. This operation alone does not optimize
the orbitals or replace the physical overlaps in the nuclear kinetic energy.

For Cartesian inputs of shape (number of atoms, 3), or a PyQED molecule, EC
runs RHF or ROHF with packed AO integrals and projects
the first frame's active closed and virtual labels separately onto the
corresponding target spaces. Keep all singly occupied orbitals active.
For ROHF, order the seed as closed, singly occupied and virtual. Automatic
training sorts fresh ROHF seed orbitals by occupation. ROHF response
derivatives are unsupported. Automatic open-shell QCDMRG uses the ROHF
spin sector and requires a paired core. For coordinate inputs, each
unconverged ROHF target is retried independently with different damping
at fixed tolerances. Persistent failure stops the scan with the geometry
in bohr. Convergence does not establish electronic continuity.
This assumes standard molecular Gaussian AOs, the usual occupied-first ordering
and a stable branch. Explicit `(mf, mo_coeff)` targets bypass RHF and take
orthonormal real orbitals in core, active, external order. A solved CASCI
target supplies the same data. In both cases target CI amplitudes and energies
are unused. Use consistent Hamiltonian conventions. The standard integral
path includes inactive and nuclear energy. It does not reproduce arbitrary
post-SCF, solvent, relativistic or effective Hamiltonian corrections.

### Choosing LDR training geometries

For a fitted EC model, select the roots once. On a charted grid,

```python
from pyqed.ldr import LDR

ec = EC(dmrg).fit(geometries, states=(0, 1))
dyn = LDR(ec, grid=grid).build()
```

`LDR` and `ec.mps(R)` default to the ordered indices in `ec.state_indices`.
An explicit `states=` overrides them for that call. The default survives
`add` and checkpointing. A new fit replaces it. These indices select
energy-ordered Ritz roots at the reference for LDR tracking. They must
exist in the fitted space, and a training root can change its energy
ordering after projection. If you omit `states` during fitting, specify
them in LDR. The EC rank can exceed the number of physical channels.

With `ec=True`, omit `training` for adaptive selection. The solver starts
at the electronic driver's reference geometry. It tests the grid midpoint,
both ends of each coordinate line through that midpoint, and two opposite
corners. It adds the probe with the largest Ritz residual until the maximum
is below `ec_tol` (default $10^{-4}$ hartree) or the entire spin sector is
spanned. This checks only those probes.

For a fixed list, use Cartesian coordinates in bohr in the molecule's
atom order. These points may lie off the DVR grid.

```python
from pyqed.ldr import LDR

dyn = LDR(dmrg, grid=grid, states=(0, 1), ec=True,
          training=[R0, R1, R2]).build()
print(dyn.ec_info["n_training"])
```

The same keyword works with CASCI. On a configured grid, use
`mol.ldr(dmrg, ec=True, training=[R0, R1, R2])`. The first sample sets the EC orbital reference.
The driver adds no other training geometries. The usual grid evaluation
and root selection still apply. Fixed training sets skip the adaptive
residual check, so `ec_info["adaptive"]` is false and `max_residual` is
`None`. Rebuilding with the same candidate root count reuses the fit.

### Triatomic grids

For a `Triatom` at $J=0$, configure the nuclear grid once. The molecule
supplies the coordinates, masses and curvilinear kinetic operator. For
valence coordinates, supply two bond DVRs in bohr and an angle DVR in radians.
For Jacobi coordinates, configure the fragment assignment on the molecule.

Call `mol.plot_coordinates()` to see the body-fixed Cartesian axes and
the three internal values in DVR order. The plot uses the input geometry
and requires UltraPlot and Arial. It works before building a grid.
Atoms A, B and C follow the input order. In the default bond frame B→A
defines $+x$ and C has positive $y$. In the bisector frame $+x$ bisects
the angle, with A below and C above the axis. In both frames $+z$ points
out of the page. The valence axes are the B–A and B–C distances followed
by the angle A–B–C. With `coordinates="qs-qa-theta"` the first two
values are $(r_1+r_2)/\sqrt{2}$ and $(r_1-r_2)/\sqrt{2}$.

With `coordinates="jacobi", jacobi_atoms=(0, (1, 2))`, the directed B→C
axis defines $+x$. The plot marks the BC center of mass (COM). The grid
axes are the BC distance, the distance from that center to A, and the
angle from $+x$ to the COM→A vector. Distances use bohr and angles use
radians. Changing the partition changes the displayed vectors.
Run [the NO₂ example](../examples/namd/no2_coordinates.py) with an output
directory to save all four views as PNG and PDF.

```python
mol.set_dvr(axes)
ec = EC(dmrg).fit(geometries, states=(0, 1))
dyn = mol.ldr(ec).build()
```

Alternatively, use a spin-adapted CASCI or SU(2) DMRG driver to train on
the configured grid.

```python
dyn = mol.ldr(dmrg, states=(0, 1), ec=True).build()
print(dyn.ec_info["n_training"])
excited = mol.ldr(dyn.electronic, states=(1,)).build()
```

For direct CASCI sampling use `mol.ldr(mc, states=(0, 1)).build()`.
An explicit selection overrides the fit for that scan. Requested roots are
indexed by local energy at each geometry and retained in the order given.
The solver computes enough candidate roots to reach the largest index.
Use `dyn.wavepacket(envelope, state=0, energy_order=False)` to prepare the
first retained channel regardless of its position in the energy ordering.

### Automatic triatomic domains

At a nonlinear $J=0$ minimum, configure the grid once with `set_dvr()`.
For a fitted EC model, pass it once for both curvature and the scan.

```python
mol.set_dvr(npts=(15, 15, 21), electronic=ec)
dyn = mol.ldr().build()
```

Omit `electronic=ec` if the same model was supplied as `driver=ec` to
`Triatom`. The solver inherits the selected states. Grid options including
`nsigma`, `full_angle` and `hessian` belong to `set_dvr()`. Without a
curvature provider, PyQED uses closed-shell RHF and its analytic Hessian.
To reuse an existing Hessian pass `hessian=H`. Supply an unweighted Cartesian
matrix in the molecule's atom order and orientation, shaped (9, 9) or
(atom, xyz, atom, xyz), or a (3, 3) matrix in the active coordinates.
Use atomic units and radians. For a fitted EC model with Hamiltonian
derivatives, pass `electronic=ec` to use the isolated lowest Ritz root.
This differentiates the fixed EC subspace along three mass-weighted minimum-norm
internal displacement directions before the scan. Open shells without EC
response require a supplied Hessian.

The input geometry sets the center. Optimize it first. The projection
assumes a stationary point and omits gradient terms. The code rejects
linear references and nonpositive vibrational frequencies. It adapts the
Wilson GF approach (Wilson, Decius and Cross, *Molecular Vibrations*, 1955).
For internal-coordinate Jacobian $B$ and Cartesian mass matrix $M$, use
$G=B M^{-1} B^T$ and displacement matrix $D=M^{-1}B^T G^{-1}$.
The internal Hessian is $D^T H_{\rm cart} D$. For mass-normalized modes
$V$ and frequencies $\omega_k$, the ground-state marginal variances are
$\sigma_i^2=\sum_k V_{ik}^2/(2\omega_k)$. Stretch domains span
$\pm 5\sigma_i$ by default. Adjust with `nsigma`.

The default uses sine DVRs for the stretches and a full polar angle
$[0,\pi]$ with at least four interior nodes. The sine-weighted
`SinCotDVR` adapts [Schiffel and Manthe (2010)](https://doi.org/10.1016/j.chemphys.2010.07.006)
using numerical quadrature. It excludes the singular endpoints and uses
the kinetic energy appropriate to $\sin\theta\,d\theta$. This applies to
both valence and Jacobi bends. With `full_angle=False` the angle uses
the same harmonic window as the stretches and must stay inside $(0,\pi)$.
A local window can resolve a narrow bend with fewer points. Check that the
propagated packet stays away from its edges. For large-amplitude bending,
check angular resolution and EC accuracy near both ends of the full domain.
For dissociation, set explicit stretch limits. Harmonic widths alone give
no convergence guarantee for excited-state motion.

### Factorized triatomic propagation

For $J=0$, `mol.ldr` passes the nuclear kinetic energy as a sum of products
of one-dimensional matrices. This includes the mixed derivatives and the
metric terms for valence, symmetric/antisymmetric stretch and Jacobi
coordinates. The single-surface ground-state solver uses these bare factors.
The time propagator obtains the trace from the product of the factor traces
in each term. Neither step needs a global nuclear kinetic matrix.

On open grids with the default nearest-neighbor links, the kinetic action
applies each factor along its axis while transporting electronic amplitudes
one edge at a time. This reorders the linked products of
[Xie and Gu](https://arxiv.org/abs/2501.05003) without an additional
approximation. For mixed derivatives, the first differing grid index
selects the axis order, with the adjoint path for the reverse pair.
Path averaging uses every active-axis permutation. The sweeps use raw
overlaps without inverses, singular-value truncation or a cache of
long-range electronic blocks. Linked products remain an approximation
to direct overlaps between distant points.

The default build attempts the optional LDR extension. Each compiled
sweep traverses independent lines in parallel using the PyQED worker budget
when OpenMP is enabled. Real links act on complex amplitudes without dropping
phases. Set `PYQED_LDR_OPENMP=off` to compile a serial sweep. If the extension
is absent, the same LPA path runs in NumPy. Rebuild after a source update
with `PYQED_EXTENSION_GROUPS=ldr python setup.py build_ext --inplace`.
After a linked kinetic application, `dyn.kinetic_info["linked_sweep"]`
reports `"compiled"` or `"numpy"`.

To measure warmed kinetic applications, run
`PYTHONPATH=. python benchmarks/no2_lpa.py --out /tmp/no2_lpa`.
Add `--surface /path/to/surface.npz` to include archived two-doublet NO₂
links alongside the synthetic workloads. The script tests the same input
against NumPy, then alternates timing order for eight pairs. It excludes
the electronic scan, setup, potential action and time integration.

After `dyn.run(...)`, inspect `dyn.kinetic_info` for the backend and
term count. Explicit `overlap="full"` retains the supplied all-pairs
electronic tensor and contracts one nuclear row at a time. Explicit
`dyn.kinetic_matrix()`, `dyn.hamiltonian()` and `matrix_free=False`
can still assemble global matrices for small-grid checks.

### Preparing an LDR wavepacket

Choose coordinates before specifying the DVR. This workflow takes a closed-shell
molecule, a singlet active space and Cartesian training geometries in bohr.
The input geometry should be a minimum on the isolated EC ground surface.
Choose a model supporting EC derivatives or supply a separate Hessian.

```python
from pyqed.namd import Triatom
from pyqed.qchem import EC
from pyqed.qchem.dmrg import QCDMRG

def prepare(atom, basis, ncas, nelecas, geometries):
    mol = Triatom(atom, basis=basis, unit="bohr", coordinates="valence")
    mol.build(eri="s8")
    mf = mol.RHF().run()
    dmrg = QCDMRG(mf, ncas=ncas, nelecas=nelecas, D=500)
    ec = EC(dmrg).fit(geometries, states=range(5))
    mol.set_dvr(npts=(15, 15, 21), electronic=ec)
    dyn = mol.ldr().build()
    psi0 = dyn.vertical(state=1)
    dyn.run(psi0, 0.5, 1000)
    return dyn
```

For a fragment grid choose `coordinates="jacobi", jacobi_atoms=(0, (1, 2))`
on `Triatom` and specify domains in $(r_{12}, R_{0,(12)}, \gamma)$ order.
Here the subscripts identify zero-based atoms. The two distances use bohr
and the angle uses radians.

By default `vertical` solves for the vibrational ground state on the lowest
retained surface and applies a constant transition amplitude (Condon).
The single-surface solve includes the configured nuclear kinetic operator
and omits electronic couplings and diagonal adiabatic corrections.
`source=0` and `state=1` count retained states by local energy.
Use `energy_order=False` to count by retained position.
For coupled imaginary-time evolution call `dyn.ground_state()` and read `dyn.state`.

The harmonic approximation and the dipole treatment are independent.

```python
psi0 = dyn.vertical(state=1, harmonic=True, condon=False, polarization=(1, 0, 0))
```

* `harmonic=True` estimates the equilibrium and full Hessian $H$ from
  three-point differences around the sampled source minimum, including mixed
  curvatures. The minimum must be interior and the Hessian positive definite.
  This adaptation of the Wilson GF method (Wilson, Decius and Cross,
  *Molecular Vibrations*, 1955) freezes the inverse mass metric $G$
  at the fitted center. The Gaussian exponent matrix satisfies $A G A = H$
  in atomic units. It uses the sampled surface, without a separate geometry
  optimization or analytic Hessian. Check sensitivity to grid resolution.
  `dyn.gaussian(state=1)` gives the same harmonic Condon packet. Supply both
  `center` and `widths` for independent Gaussians with chosen probability
  standard deviations. Both paths use `pyqed.gwp` and apply quadrature once.
* `condon=False` uses the molecular EC transition vectors in the same local
  phases as the overlaps. Inspect them with `dyn.transition_dipole(state=1)`
  or call `ec.transition_dipole(point, 1, 0)` at one geometry. The source
  envelope is phase aligned before multiplication. You can also supply
  `dipole=` with a projected scalar or Cartesian vector per node.
  Without a specified polarization, vectors use the single real direction
  maximizing integrated strength for this packet. Inspect `dyn.polarization`.
  Degenerate maxima require an explicit direction. This assumes a fixed
  molecular orientation. The normalized packet omits absolute intensity,
  orientational averaging and pulse dynamics.

Reuse the same nuclear state when comparing polarizations or target surfaces.

```python
chi0 = dyn.ground_state(state=0)
psi_x = dyn.vertical(state=1, envelope=chi0, condon=False, polarization=(1, 0, 0))
psi_y = dyn.vertical(state=1, envelope=chi0, condon=False, polarization=(0, 1, 0))
```

### Triatomic scan details

On a configured grid, the lower-level
`mol.scan_pes(driver=mc, ec=True, overlap_method="link-only")` returns
the energies, links and a dictionary with `ec` and `ec_info`. EC scans
keep these results in memory and do not write AO density files.

This adapts [Frame et al.](https://doi.org/10.1103/PhysRevLett.121.032501)
to sparse probes on coordinate fibers and two opposite corners. The largest
sampled Ritz residual drives enrichment. The default tolerance is
$10^{-4}$ hartree. This does not bound errors away from probes, errors
in the orbital space or errors in the second-order links. Target SCF and
active integrals are still evaluated. Check the electronic character
of the selected roots independently near crossings.
Nearest neighbors use exact MPS overlaps for DMRG and the model's link
rule for CASCI. Full grids use exact overlaps. The curvilinear kinetic operator is unchanged.

For CSFs, `ec.basis` contains orthonormal columns $B$ in the common CSF order,
obtained by snapshot SVD. `tol` is relative to the largest singular value.
`ec.metric` is the Gram matrix of the original coefficient vectors after
orbital alignment. The code contracts the target active integrals with the
spin-free one- and two-body transition densities `ec.tdm1` and `ec.tdm2`.
The leading index follows `numpy.tril_indices(ec.rank)`. The two-body array
excludes the factor $1/2$. The storage scales as $O(r^2 n_{\rm act}^4)$ for
rank $r$. No full CSF Hamiltonian is needed for ordinary inference.

Let $W(Q)$ embed the common configuration labels in the actual geometry-dependent
orbital frame. For two predictions $p$ and $p'$ the methods implement

$$
\begin{aligned}
\texttt{hamiltonian}(Q) &= B^\dagger H_{\rm CAS}(Q)B,\\
S_{\rm EC}(Q,Q') &= B^\dagger W(Q)^\dagger W(Q')B,\\
\texttt{overlap}(p,p') &= A(Q)^\dagger S_{\rm EC}(Q,Q') A(Q').
\end{aligned}
$$

`point(Q)` returns the small Hamiltonian, energies and eigenvectors $A$ in
columns. `point(Q, diagonalize=False)` keeps the EC channels, with identity
coefficients and no energies. Each point determines its own side of the
overlap. To obtain $S_{\rm EC}$ directly, use

```python
p = ec.point(Q, diagonalize=False)
q = ec.point(Q_prime, diagonalize=False)
S = ec.overlap(p, q)
```

The default `point` and `overlap`
are suitable for CGLDR with fully sampled coordinates. For additional
coordinates, CGLDR uses the aligned bath matrices described below.
Local roots are energy ordered. Tracking a particular pair
through crossings with other states is a separate selection problem.

### Physical overlaps in EC, LDR and CGLDR

All three use `ec.overlap(left, right)`. Prepare one frame per geometry
when several edges share the same electronic states.

```python
p, q = ec.point(R1), ec.point(R2)
left = ec.overlap_frame(p, states=(1, 0))
right = ec.overlap_frame(q, states=(0, 1))
exact = ec.overlap(left, right)
neighbor = ec.overlap(left, right, method="link")
```

`overlap_frame` defaults to the fit selection. Its columns preserve the
requested order, which can differ at the two endpoints. DMRG reconstructs
the selected reduced MPSs once per point. Other models retain the selected
Ritz columns. Pass the original points directly to obtain the full overlap.
With `diagonalize=False` the point uses the moving EC basis itself.

For the physical cross-geometry basis overlap $S_{ij}$ and selected
Ritz columns $C_i$ and $C_j$, the projected result is
$C_i^\dagger S_{ij} C_j$. Exact contraction of two reconstructed MPS
frames evaluates the same matrix without forming the full basis overlap.
Mixed pairs use the projected expression. The training Gram matrix
`ec.metric` measures linear dependence before whitening and does not
supply the physical overlap between geometries.

Use `method="link"` only for known neighbors. This selects exact
contractions for two explicit MPS frames and the configured `link_method`
otherwise. The latter defaults to second order for compact molecular
points and exact for custom matrix providers. `ec.link(p, q)` is shorthand
for the same neighbor request. Explicit `method="second_order"` uses
the molecular expansion even for reconstructed states. Check it against
the default exact overlap on representative edges.

On a grid carrying its chart, `LDR(ec, grid=grid).build()` with a fit selection uses exact overlaps
for root assignments in every mode. The default stores only nearest-neighbor
edges. DMRG fits use exact overlaps between reconstructed states. Other EC
models use their configured neighbor rule. Longer paths in linked propagation compose those edges
and can differ from direct pairwise overlaps even with exact individual links.
Use `overlap_mode="full"` to compute exact overlaps for every distinct pair.
This requires quadratic storage in the grid size. With `overlap_mode="none"`,
the scan retains the tracked roots without storing overlaps. Call
`build_links()` later to construct edges from the saved frames.

Automatic CGLDR sampling
with `site_layout="composite", reactive_kinetic="prefix-fft"` uses exact DMRG overlaps and the CSF link default for adjacent
points. Its current dense storage still computes nonadjacent pairs exactly.
Direct CGLDR uses exact overlaps for all pairs and rejects automatic caches
marked as containing second-order links. Regenerate a cached grid
with `prepare_electronic_data(force=True)` when changing link methods.

Exact CSF links use PyQED's [Malmqvist orbital transformation](https://doi.org/10.1002/qua.560300404)
adaptation. The second-order method keeps the inactive determinant squared and the
core Schur complement, then expands active minors through second order about
identity. It shares the finite overlap kernel with
`mc.overlap(other, method="second_order")` for CASCI and CASSCF. Both
default to exact overlaps. The finite expansion leaves the analytical
response and curvature routines unchanged. Ordinary CAS calls form
transition densities for each pair of roots. EC reuses the
densities from training and applies the endpoint coefficients to the link.
This approximation to the [determinant overlap formula](https://doi.org/10.1021/acs.jctc.5b01148)
can miss higher-order terms and need not preserve a positive global Gram
matrix. Check it against exact links, especially for large orbital changes.
`residual(Q)` returns absolute norms in hartree within the chosen CAS. It uses
a full spin-sector matrix-free action on the Ritz vectors, with no additional
eigenstate solve. It cannot diagnose missing orbitals outside the CAS.

## EC-CGLDR with aligned bath matrices

A solved Hessian supplies dimensionless normal coordinates through
`coord = NormalModes.from_hessian(hess, labels=labels)`. This calls
`hess.normal_modes(dimensionless=True)` and keeps the positive modes in
the returned order. Optional `targets` select modes in target order
(default units $\mathrm{cm}^{-1}$). Assign spectroscopic labels such as
`"10a"` and `"6a"` from the mode displacements and symmetry. Frequency
order alone does not identify them. Without labels the names are
`"q0"`, `"q1"`, and so on.

This interface check continues the LiH example above. It uses two artificial
Cartesian directions and illustrative frequencies to test the code. LiH
has only one internal vibration.

```python
from pyqed.ldr import CGLDR, NormalModes

coord = NormalModes(
    mol, frequencies=(0.006, 0.004), labels=("R", "x"),
    modes=[[[0., 0., 0.], [0., 0., 0.08]],
           [[0., 0., 0.], [0.04, 0., 0.]]],
)
grid = coord.dvr(domains=((-2, 2), (-2, 2)), npts=(3, 3))
dyn = CGLDR(ec, grid=grid, reaction_coords=("R",), anharmonic=True, bond_dim=8)
psi0 = dyn.initial_state(state=1)
dyn.run(psi0, time_step=0.001, steps=3, output_every=2, integrator="split", save_data=False)
data = dyn.electronic_data
F, G = data.hamiltonian_gradients, data.hamiltonian_hessians
print(dyn.sample_times(), data.metadata["derivative_source"])
```

CGLDR inherits the ordered roots from `EC.fit`. Pass `states=` to override
them for this calculation. Use `build()` to inspect the electronic data
before propagation, or let `run()` prepare them. For a configured DMRG
driver, the following calls illustrate the two training options.

```python
ec = EC(dmrg).fit(geometries, states=(0, 1))
dyn = CGLDR(ec, grid=grid, reaction_coords=("R",)).build()

dyn = CGLDR(dmrg, grid=grid, reaction_coords=("R",),
            states=(0, 1), ec=True).build()
```

Automatic EC uses the LDR residual probes on the sampled coordinates at
the specified bath center. It does not test off-center bath displacements.
Supply `training=geometries` with `ec=True` to replace the probes.
The fitted model is available as `dyn.electronic`. For DMRG fits, a fresh
scan stores selected states in `dyn.mps_frames` and computes exact overlaps
between those states. Bath derivatives still use the aligned EC matrices.
Electronic data caches contain the numerical matrices only. To reconstruct
the states from a fit, call `prepare_electronic_data(force=True)`.

Each row of `modes` gives a Cartesian displacement in bohr per unit
dimensionless coordinate. Frequencies are in atomic units. The sine DVR
uses masses $1/\omega_k$, giving kinetic terms $\omega_k p_k^2/2$.
`coord.dvr(...)` retains the chart as `grid.coord`. Both CGLDR and
`LDR(ec, grid=grid, states=(0, 1))` read it directly. For custom axes,
use `DVR.from_axes(axes, names=names, coord=coord)`. A named subset can
use any axis order. Omitted modes stay at zero.

The adiabatic initial packet uses the chart frequencies. Electronic sampling
can wait until `run`, or use `dyn.prepare_electronic_data()` to inspect the
matrices first. Each site retains its primitive DVR. Set the maximum MPS bond dimension
with `bond_dim`. Specify `time_step` in atomic units and `output_every` in steps.

CGLDR selects the aligned frame automatically for EC with expanded coordinates.
At fixed reaction coordinates $R$, all partial derivatives are with respect
to the secondary coordinates $q$ at their center. Each $R$ has its own
electronic reference. The primary kinetic links between different $R$ use
the EC neighbor policy independently of this local alignment.

For real molecular CSF and MPS snapshots, `grid.coord` supplies the expanded mode vectors
in bath order for `analytic_ec_response`. For other charts, pass
`to_geometry` and `expansion_modes` together. The geometry function supplies
Cartesian coordinates in bohr or a molecule at the bath center. Each expansion
vector gives the displacement in bohr per coordinate unit in expanded-axis order.
One call to `point, F, G = ec.hamiltonian_derivatives(geometry, modes, state_ids)`
computes both derivatives at that geometry, including mixed and off-diagonal
terms. The mode axes come first. CGLDR adds the sampled-grid axes in front.

The implementation adapts [RHF and eigenvector response](https://doi.org/10.1002/9781119019572)
and [reference orbital projection](https://doi.org/10.1021/acs.jctc.7b00128)
to the trained EC space. It differentiates the Löwdin metric, projected
orbitals, optional active polar rotation, integrals and physical overlap
with the anchor. With `align="physical"` the final active rotation also
includes first and mixed second derivatives of the AO overlap with the
fixed first training geometry. For a retained root $i$ the external response in the EC
eigenbasis has components

$$
X_{ai}^{(k)}=\frac{\langle a|\partial_k H_{\rm EC}|i\rangle}{E_i-E_a},
\qquad a\text{ outside the retained group}.
$$

The local polar rotation supplies the internal frame derivatives. Retain
whole degenerate groups. No full CASCI response or training-basis refit
is performed. The molecular path requires full-rank all-electron RHF
and the model's default projected orbitals. One center RHF suffices for
the quadratic expansion, with orbital response still required for each
direction and each distinct direction pair. Anharmonic cuts still use
displaced EC evaluations.

At each sampled reaction geometry, `state_ids` indexes the energy-ordered
EC roots at the bath center. For a displacement $q$ relative to that center,
`ec.aligned_hamiltonian(reference, geometry, state_ids)` ranks all displaced
Ritz states by total squared physical overlap with those center states.
It returns the aligned matrix, selected root indices and singular values.
For the selected overlap $S=U P$, the matrix is
$H(q)=U\,\mathrm{diag}(E(q))\,U^\dagger$. This adapts
[Schönemann (1966)](https://doi.org/10.1007/BF02289451) to the moving
[EC basis](https://doi.org/10.1103/PhysRevLett.121.032501).
Displacement overlaps are exact in the EC space. Neighboring reaction
links retain their raw overlap amplitudes and the usual EC link policy.

Setting `alignment_step=0.01` explicitly requests centered differences
for validation. With no mode vectors, or for providers without analytical
response, the aligned path defaults to differences with step 0.01.
Without mode vectors, `to_geometry` must map the displaced bath coordinates
as well as the reaction coordinates. Check convergence with the step halved.
With $m$ expanded coordinates the stencil uses $1+2m^2$ EC points per anchor.
A singular overlap raises an error. Inspect the
minimum singular value and changes of the selected root set in
`data.metadata["alignment"]` in flattened reaction-grid order. The minimum
is `None` when no displaced points are needed. A small
singular value or a switch can indicate loss of the target manifold.
No tracking between reaction anchors is implied by bath alignment.

By default the potential stops at quadratic order. Set `anharmonic=True`
for all single-mode DVR cuts, or name selected cuts, for example
`anharmonic=("x", ("y", "z"))`. A pair also includes both single cuts.
Each cut is sampled at each reaction anchor. The one-mode addition is

$$
H_i(x)-H_0-F_i x-\tfrac12 G_{ii} x^2.
$$

The extra pair contribution is

$$
H_{ij}(x,y)-H_i(x)-H_j(y)+H_0-G_{ij}xy.
$$

These anchored subtractions follow the mode expansion of
[H. Rabitz and Ö. F. Alış (1999)](https://doi.org/10.1023/A:1019188517934)
adapted to matrix-valued DVR cuts. The complete corrected potential is
stored in `data.separable_hamiltonian` and used by propagation. Do not
add the stored $F,G$ again. The model keeps bath-independent kinetic
links, omits unsampled higher-order couplings and has no guarantee away
from the selected cuts. Full evaluation of the separable potential is for
small tests only. The sampled reaction-grid overlaps remain dense.

Use `prepare_electronic_data(force=True)` after changing the geometry map.
The automatic cache checks the EC fit identifier, mode settings, grid,
correction axes and step. Use the same saved EC fit for cache reuse.

## Reduced SU(2) DMRG

### Explicit electronic states before LDR

Use `ec=True` to train on sparse geometries, reconstruct the selected
electronic states at each DVR node and contract physical overlaps between
them. For a charted grid and a configured spatial SU(2) QCDMRG driver,

```python
from pyqed.ldr import LDR

dyn = LDR(dmrg, grid=grid, states=(0, 1), ec=True).build()
frame = dyn.mps_frames.flat[0]
ground, excited = frame.states
print(frame.energies, frame.mo_coeff.shape)
```

For a triatomic grid use `mol.set_dvr(axes)` followed by
`mol.ldr(dmrg, ec=True).build()`.
Charted grids track roots against the reference. Triatomic scans keep
the lowest roots in energy order. Frame energies are absolute and follow
the retained order. With a fitted model, omit both `ec=True` and `states`.

```python
ec = EC(dmrg).fit(geometries, states=(0, 1))
dyn = LDR(ec, grid=grid).build()
```

LDR reuses the fit and reconstructs the selected MPSs at each node.
Reserve `ec=True` for training from a CASCI or QCDMRG driver.

To work with individual geometries independently of LDR,

```python
ec = dyn.electronic
left = ec.mps(ec.mol, states=(0, 1))
right = ec.mps(geometry, states=(0, 1))
overlap = ec.overlap(left, right)
```

`ec.mps` also accepts an existing diagonalized `ec.point` from that fit.
For snapshot columns $P$, whitening matrix $B$ and selected Ritz columns
$U$, the local MPSs are the columns of $P B U$ in the target orbitals.
This adapts [Frame et al.](https://doi.org/10.1103/PhysRevLett.121.032501)
using direct sums of reduced SU(2) tensors. The orbital transformation
for each edge follows PyQED's adaptation of
[Knecht et al.](https://doi.org/10.1021/acs.jctc.6b00889) with the
inactive core included. No determinant expansion or bond truncation is
used. Bond dimensions can grow to the sum of the training bond dimensions.
The fit shares the direct-sum tensors through the penultimate site.
The final tensor carries the selected Ritz roots as separate columns.
For each exact link, the reduced orbital transformation runs once per
endpoint, leaving the two root indices open for the final contraction.
This preserves the full complex overlap matrix, including the order of
the selected roots. Accessing `frame.states` creates independent single-root
MPSs for inspection. Saved EC fits omit the derived tensor cache.

Triatomic scans reuse the electronic worker pool for exact nearest-neighbor
MPS links. Workers receive point data and regenerate the selected terminal
tensors from their own fit. Set `dyn.build(n_workers=1)` for serial scans.
Exact edge contractions do not remove EC subspace error or the path
approximation for non-neighbor overlaps. Use `overlap_mode="full"` on
charted grids for direct contractions of every pair.

### Training from reduced MPSs

For explicit samples keep the converged PyQED `QCDMRG` drivers after
`driver.run(symmetry="su2", ...)`. The following small example uses the LiH
mean field from the beginning of this page.

```python
from pyqed.qchem.dmrg import QCDMRG

dmrg = QCDMRG(mf, ncas=3, nelecas=2, D=16, spin=0)
ec = EC(dmrg).fit([mol], states=(0, 1))
print(ec.tdm1.shape, ec.tdm2.shape)
ec.save("lih_ec.pkl")
restored = EC.load("lih_ec.pkl")
h = restored.hamiltonian([[0., 0., 0.], [0., 0., 3.15]])
```

With multiple solved geometries use
`EC(mol).fit([driver1, driver2], states=(0, 1))`. Alternatively,
`LDR(dmrg, grid=grid, states=(1, 2), ec=True).build()` uses adaptive training
on sparse grid probes with three candidate singlets. The driver uses
state-averaged, fixed-orbital sweeps with a converged RHF or ROHF
reference. This does not optimize DMRG-SCF orbitals or include PT2.
An additional geometry from `ec.add` changes the basis and triggers a refit.

For spatial SU(2), `QCDMRG(mf, ncas=3, nelecas=2, D=16, ordering="fiedler")`
selects an order on the first EC geometry. Orbital projection preserves this
site order at subsequent geometries and in closed-shell orbital derivatives.
The general default is `ordering="input"`. For independently solved samples
with aligned input labels, pass `ordering=first.orbital_order` after building
the first driver. This tuple lists zero-based active input indices in chain
order. The active MO columns, RDM axes and MPS sites then agree. Use input
order when supplying MO columns that have already been permuted.

The driver allows up to 50 complete left-to-right and right-to-left cycles
and stops early on convergence. EC inherits a previously set sweep limit.

### Reusable transition densities

By default, after orbital alignment the MPS and CSF adapters cache the same packed
spin-free densities in the orthonormal EC basis. For MPS training PyQED
performs a shared, untruncated left-to-right QR sweep over the snapshots
and all directed single excitations. The local operators use the reduced
SU(2) hopping transfers, with a fermion parity string between endpoints.
The implementation adapts the spin-free generator algebra of
[Dobrautz et al., JCP 151, 094104 (2019)](https://doi.org/10.1063/1.5108908)
to MPS operator images. Neither determinant nor CSF expansion is required.

Let $E_{pq}=\sum_\sigma a^\dagger_{p\sigma}a_{q\sigma}$ and
$Y_{pq,i}=E_{pq}|i\rangle$ for an orthonormal EC vector $|i\rangle$.
The second density includes the normal-order correction.

$$
\gamma^{ij}_{pq}=\langle i|Y_{pq,j}\rangle,\qquad
\Gamma^{ij}_{pqrs}=\langle Y_{qp,i}|Y_{rs,j}\rangle
-\delta_{qr}\gamma^{ij}_{ps}.
$$

The shared QR preserves components of $Y$ outside the EC span. Projecting
each generator before taking products would omit those components.
A target contracts $h$ and $g/2$ with the two tables and adds the scalar
core energy to the diagonal. The same tables support real projected-RHF
derivatives and second-order nearest-neighbor links. Checkpointing saves the two
tables together with the fitted basis. Persistent table storage for $n$
active orbitals and rank $r$ is $r(r+1)(n^2+n^4)/2$ scalars. The temporary
QR workspace can be substantially larger, especially at high bond dimension.

Exact MPS overlaps, including those used for root tracking, use the
[Knecht et al.](https://doi.org/10.1021/acs.jctc.6b00889) biorthogonal
strategy adapted in PyQED with balanced LU and reduced orbital gates.
Direct calls to `ec.link` default to reusing the two tables without orbital
gates. Compare representative edges with `ec.link(p, q, method="exact")`
to check the expansion on a given grid.
Residuals still use an untruncated QR of the states and their full
[normal/complementary MPO](https://doi.org/10.1063/1.1449459) images.
An EC-space Hamiltonian alone cannot measure leakage from the EC space.

Use finite fully reduced spatial chains in one common spin and charge
sector. General spatial symmetry multiplets and singular orbital maps are
unsupported. LiH regressions compare individual singlet and triplet
density entries against independent CSFs. Larger active spaces can require
considerably more memory.

### One-body MPOs without a TDM cache

For reduced SU(2) MPS training use `EC(mol, cache_tdm=False).fit(drivers)`.
The model keeps the snapshots, Gram matrix and whitening coefficients.
Both `ec.tdm1` and `ec.tdm2` are `None`. `ec.add` and `ec.save` retain this
choice. Exact overlaps and residuals use their usual algorithms. Analytic
Hamiltonian derivatives require the cached path.

This adapts the spin-free generator algebra above and the
[finite determinant expansion](https://doi.org/10.1021/acs.jctc.5b01148).
Define $E(A)=\sum_{pq}A_{pq}E_{pq}$. For a short directed edge with
$D=S_{\rm eff}-I$ after eliminating the closed core, the active part is

$$
W_{ij}^{(2)}=\delta_{ij}
+\langle i|E(D-D^2/2)|j\rangle
+\tfrac12\langle E(D^\dagger)i|E(D)j\rangle .
$$

Here $D^2$ is a matrix product. A shared reduced QR sweep closes each
hopping string directly into the three weighted one-body channels. The
core factor multiplies the entire result. This retains exactly the terms
in the cached second-order link, including the response outside the EC span.

For real RI integrals the metric-whitened active factors $B_{a,pq}$ already
give $L_a=B_a$ with $\lambda_a=1$. Pass an RI mean field and its orbitals
as `(mf_ri, mo)`. A thin QR on packed pairs preserves $B^\mathsf{T}B$ and
reduces the number of channels to at most $n(n+1)/2$. Neither one-body
path reconstructs the active four-index tensor from these factors.
For dense real pair-symmetric spatial integrals, diagonalize the lower-triangle
pair matrix and expand each eigenvector into a symmetric matrix $L_a$.
With signed eigenvalues $\lambda_a$ and $K_{ps}=\sum_q g_{pqqs}$ the
projected electronic operator including the scalar shift becomes

$$
H_{ij}=E_{\rm core}\delta_{ij}+\langle i|E(h-K/2)|j\rangle
+\tfrac12\sum_a\lambda_a\langle E(L_a)i|E(L_a)j\rangle .
$$

The streaming implementation batches six factors at a time, with no eigenvalue cutoff
or bond truncation. For dense inputs the integral matrix and its eigenvectors still
take $O(n^4)$ memory. The QR workspace depends on snapshot count, bond
dimensions and batch width. This removes $O(r^2 n^4)$ persistent tables
at the cost of new sweeps for every edge and Hamiltonian.

### Compressed one-body images

```python
from pyqed.qchem.ec import EC

ec = EC(mol, image_tol=0.01).fit(dmrg_samples)
H = ec.hamiltonian((mf_ri, mo))
print(ec.image_rank)
```

This option for reduced MPSs replaces the density tables. Let $P$ project
onto the orthonormal EC span. Keep the projected generators $P E_{pq}P$
in full and factor the remaining columns
$Y_{:,jpq}=(1-P)E_{pq}|j\rangle$ by SVD. Products only need their Gram
matrix, so keep $\Sigma_k V_k^\dagger$. The relative Frobenius tolerance
applies to $Y$, including storage rounding when single precision fits the
budget. Products accumulate in double precision.

At fit time compute a small correction from the full and compressed
images at the first sample $Q_0$. Subsequent evaluations use

$$
\widetilde H(Q)=H_k(Q)+H(Q_0)-H_k(Q_0).
$$

This restores the reference matrix up to roundoff. The discarded contribution
can vary away from $Q_0$. Second-order links use the compressed products
directly. Check both observables on held-out geometries since the tolerance
does not bound either error. Training still builds the temporary image block
and its SVD. Savings depend on retained rank and apply to persistent storage.
The default packed TDMs are required for analytic derivatives. The exact
residual MPO and the DMRG snapshot solver still use active four-index ERIs.
## Other electronic methods

Pass an object as `method` and supply one opaque record per training vector.
The object provides `metric(records)`, `hamiltonian(records, geometry)` and,
for moving physical frames, `overlap(records, left_geometry, right_geometry)`.
Each returns a square matrix in the original training order. Only set
`fixed_basis = True` for geometry-independent physical vectors.
The Hamiltonian must include any scalar shift multiplied by the training
metric. Training labels and target geometry records should remain immutable.

For these methods and MPS, if $S=U\Lambda U^\dagger$ is the training metric,
`ec.basis` is the whitening transform $X=U_r\Lambda_r^{-1/2}$. Matrix elements
are reduced as $X^\dagger H X$. The cutoff on Gram eigenvalues is the square
of the relative singular-value tolerance, subject to a roundoff floor. Nearly
dependent records can cause a loss of precision. For generic matrix-provider residuals,
supply `hamiltonian_squared(records, geometry)` with the matrix elements of
the square of the original operator. Squaring the projected matrix would give
spurious zero residuals. Energy-only and diagonal-density-only solvers do not
supply sufficient data. Generic providers and records must be pickleable
to save checkpoints.

### Derivatives from EC training matrix elements

At a target reaction geometry $R$, let $T$ contain the electronic training
vectors, $X$ whiten their constant Gram matrix and $P$ contain the selected
Ritz vectors in original sample coordinates, including $X$. Bath derivatives
are evaluated at $q=0$. The provider needs

$$
D_k=\partial_k(T^\dagger H T),\qquad
D_{kl}=\partial_k\partial_l(T^\dagger H T).
$$

Each matrix includes elements between samples from **different** geometries.
Both derivatives refer to the same target operator. Four-state matrices at
individual training geometries cannot determine those elements. With
molecular CSFs or MPSs, transition densities allow contraction against differentiated
active integrals and the core derivative. These integrals still require a
model for the orbitals and their response at the target.

For a fixed physical basis, let $Q$ contain the remaining Ritz vectors in
training coordinates. Then the local polar-frame derivatives are

$$
\begin{aligned}
Y_{k,ai}&=(Q^\dagger D_k P)_{ai}/(E_i-E_a), \\
F_k&=P^\dagger D_k P, \\
B_{kl}&=P^\dagger D_k Q Y_l + P^\dagger D_l Q Y_k, \\
G_{kl}&=P^\dagger D_{kl}P+\tfrac12(B_{kl}+B_{kl}^\dagger).
\end{aligned}
$$

The denominators only connect retained and excluded Ritz groups. Keep a
degenerate group together. This adapts the [projected response equations](https://doi.org/10.1002/9781119019572)
to [EC](https://doi.org/10.1103/PhysRevLett.121.032501), with local
[polar alignment](https://doi.org/10.1007/BF02289451). The span truncation
omits response outside the fitted EC space.

Implement `hamiltonian_derivatives(records, geometry, modes)` on the
matrix provider. It returns the first and second tensors in the original
training order, shaped `(d,m,m)` and `(d,d,m,m)` for $d$ directions and
$m$ samples. Include scalar terms multiplied by the training metric.
If the physical frame moves, supply `overlap_derivatives` with the same
signature and shapes. Differentiate **only the ket** of
$S(q)=T(0)^\dagger T(q)$, including orbital and AO motion. The implementation
differentiates the polar factor to second order including the product of
frame motion with $Y_k$. For a genuinely fixed basis set `fixed_basis=True`.

```python
ec = EC(None, method=provider).fit(records)
point, F, G = ec.aligned_derivatives(geometry, modes, state_ids=[0, 1])
```

CGLDR uses this path with expansion modes and no explicit alignment step.
The response is analytic in the supplied derivative matrices. If the provider
obtains them by a fit or finite differences, those input errors remain.
`tests/test_ec_cgldr.py` checks complex moving frames at an exact internal
crossing, a redundant snapshot and the mixed curvature of 22 coordinates.
