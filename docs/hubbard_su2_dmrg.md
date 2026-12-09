# Finite-lattice SU(2) Hubbard DMRG

`examples/mps/hubbard_2d_dmrg.py` runs the fully reduced charge × SU(2)
two-site solver in `pyqed.mps.nonabelian`. `--max-bond D` limits the **total
number of multiplets across all sectors**, not the number per sector or the
number of magnetic components. `--nsweeps 1` means one left-to-right pass.
The default lattice has open boundaries, a snake MPS order, and a half-filled
singlet target. Lattice wrapping can be requested independently of the open
MPS boundary condition.

The method adapts S. R. White, “Density matrix formulation for quantum
renormalization groups,” *Physical Review Letters* **69**, 2863–2866 (1992),
DOI [10.1103/PhysRevLett.69.2863](https://doi.org/10.1103/PhysRevLett.69.2863),
using reduced multiplet blocks, normal/complementary operators, metric-aware
local Davidson problems, and two-site SVD truncation. It is not an exact
reproduction of the original implementation. A finite bond budget, local
solver tolerances, and a single pass do not establish ground-state convergence.

The Hubbard operator stores one onsite interaction coefficient per site.
The driver defaults to deterministic two-site center growth in the target
charge and spin sector. It also accepts a saved MPS for fixed-work comparisons.

## GPU sweep checks

With a CUDA-compatible CuPy installation, run the resident sweep checks with
`python -m pytest -q tests/test_resident_nc_sweep.py`. For a fixed-work
Hubbard comparison, run `python benchmarks/hubbard_gpu_sweeps.py STATE.pkl
OUTPUT.json 6 6 8` from the repository root with `PYTHONPATH=.`.
The benchmark synchronizes the device, verifies the exported state energy,
and records the number of resident passes, residuals and component-state cap.
Use `--expected-initial-energy` to verify a particular checkpoint and
`--save-state` to retain the optimized state.

## Norm and solver corrections

The earlier example's generic reduced AutoMPO path gave non-Hermitian local
operators on a plaquette. The revised example uses the established
normal/complementary builder, including its dual right-environment convention.
The generic construction is not used as a physical validation reference.

Merged reduced tensors retain their physical-basis marker. The Hamiltonian
and identity metric both use intermediate-spin-channel-resolved two-site
bases, and the local solver rejects mismatched metric bases before packing.
The metric is retained explicitly; `canonical_local_norm=True` is not used to
bypass an error.

The owned C++ half sweep receives the requested **residual** tolerance, and
unconverged local solves are rejected by default. Python generalized Davidson
explores unused metric support when an exact initial Ritz vector has no
correction direction. It recognizes exhausted support with a small residual;
stable degenerate eigenvectors need not have a fixed individual overlap.
Dense small-reference solves report their actual residual and convergence.
Normal/complementary boundary-route indices use 32-bit storage: a 36-site
run can exceed 65,535 boundary blocks even when the MPS retains only 30
multiplets, so 16-bit route indices are insufficient.

When a final expectation is requested, the optimized C++ state is exported
before contracting it. `energy_source=final_mpo_expectation` therefore cannot
refer to stale Python templates or an unverified terminal local objective.

## Run and inspect

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
MPLCONFIGDIR=/private/tmp/matplotlib-codex \
/opt/anaconda3/bin/python examples/mps/hubbard_2d_dmrg.py \
  --lx 6 --ly 6 --onsite-u 4 --hopping 1 --max-bond 30 --nsweeps 1 \
  --output /private/tmp/hubbard_su2_6x6_u4_totalD30_validated_20261016
```

The central `pyqed.num_workers()` budget sets reduced-kernel threads (four
locally), with no outer Python worker pool. BLAS remains single-threaded.
Setup, sweep, independent verification, and total wall times are recorded
separately. Sweep time includes the requested end-of-pass energy evaluation.
An additional fresh contraction rebuilds both Hamiltonian and identity
boundaries without sweep caches, verifies a positive norm, and checks agreement
with the reported sweep energy. Every local residual must satisfy `1e-7` and
every local convergence flag must be true for `validated=true`.

Outputs are `results.json`, `state.pkl` (local trusted Python restart data),
and `hubbard_su2_energy_residuals.png`. The example's `plot_results(output)`
regenerates the figure from JSON without rerunning DMRG. Validation of this
finite-state energy does not imply ground-state convergence.

`tests/test_hubbard_su2_dmrg.py` checks local Hermiticity, positive compatible
norms, independent contraction agreement, exact 2×2 and 2×3 sector energies,
the total bond cap, state export, and Davidson exploration from exact excited
guesses with positive and singular metrics. Dense/sparse many-body references
are restricted to those small tests.


## Validated one-pass run, 2026-10-16

The requested 6×6, U/t=4, total D=30, half-filled singlet run completed with
open boundaries and snake ordering. Its state energy is **E/t=-13.883034980061**
(E/(36t)=-0.385639860557). This is an energy for the one-pass state,
not a converged ground-state estimate.

| Stage | Wall time (s) |
|---|---:|
| Setup, including initial compression and energy | 104.509 |
| One left-to-right pass, including final energy | 25.955 |
| Additional fresh contraction verification | 10.153 |
| Total | 140.618 |

All 35 local solves converged; maximum residual was 9.97128e-08.
The final norm was 1.000000000000003; fresh and sweep energies agreed to
0.0e+00. The maximum final retained bond multiplicity was 30.
The kernel reported four OpenMP threads, 2272 parallel
regions, and 1996601 contraction tasks. BLAS was restricted to one thread.
All 135 tests in `tests/test_hubbard_su2_dmrg.py` and
`tests/test_nonabelian_tensor.py` passed with the rebuilt kernel.

Artifacts, checkpoint, calculation source, build log, and figure are under
`/private/tmp/hubbard_su2_6x6_u4_totalD30_validated_20261016/`.
The local kernel was rebuilt against `/opt/anaconda3/lib/libomp.dylib` and
`/opt/anaconda3/lib/libopenblasp-r0.3.30.dylib`; the previous installed binary
had links to unavailable runtime libraries. Build files remain under
`/private/tmp/hubbard_su2_debug/` and a copy of the original binary was retained
there as `original_su2_kernel.so`.

## Explicit doping in the example driver

`examples/mps/hubbard_2d_dmrg.py --nelec 32` selects a 32-electron singlet;
without `--nelec` the example uses half filling. Odd electron counts are not
supported by this singlet driver. `--energy-tol 1e-8` enables energy stopping
at full-sweep boundaries, also requiring the default discarded-weight metric
to meet that tolerance; it does not establish convergence in bond dimension
or across spin sectors. The driver records the target electron count and actual
compiled-solver execution counters. For fixed-D energy convergence, add
`--energy-only` to keep recording discarded weight while testing only the
absolute total-energy change between consecutive round trips. The doped periodic 2×2 regression test
checks the energy against fixed-particle-number ED.

`benchmarks/hubbard_doped_dmrg.py` runs the matched 6×6 PBC, 32-electron,
t=0.7, U=2.8 reference with 64 reduced multiplets, after a small ED check on the
same installed kernel. This is real-space snake-ordered `pyqed.mps` DMRG;
it does not impose total crystal momentum. BLAS stays single-threaded and the
SU(2) owner uses the central allocated worker budget.

The 6×6 periodic, 32-electron U/t=4 reference (t=0.7, U=2.8), Slurm job
13490306, completed 40 directional passes at 64 reduced multiplets with
E=-22.18991754754255. All 1,400 local solves used the compiled Davidson and
owned complementary-operator sweep; no local solve failed. A fresh final
contraction agrees with the sweep energy. Total calculation time was
1245.74099 s on four CPUs (Slurm elapsed 22:21 including build/check); peak RSS
4,790,812 KiB. The stopping criterion was **not** met: the final discarded-weight
metric was about 0.00324. This is an unconverged finite-bond variational reference.

The active x-translation overlap is 0.014472244054694609, with identical results
at transformation caps 256 and 512 and norm error below 2e-14 (job 13490440).
This state is not a definite-K state; the number/spin-constrained optimization
must not be described as a K=(2,0) DMRG result. The isolated Linux snapshot used
the existing LAPACK header guard fix and was rebuilt against LP64 MKL. The
2×2 doped ED validation passed before the large run. Results and figures are
under `/private/tmp/hubbard6x6_abelian_20261110/results_dmrg64/`, with reproducible
comparison script `benchmarks/plot_hubbard_dmrg_narg.py`.

## Short half-filled 6×6 reference

Job13493361 ran six directional passes (three round trips) at36 electrons,
t=0.7,U=2.8, PBC in both directions, snake ordering, total spin0 and64 reduced
SU(2) multiplets. The existing validated `source_dmrg64` compiled snapshot
was reused read-only. The driver now accepts `--nelec`; this run used
`--nelec 36 --passes 6`. Crystal momentum is not constrained by this driver.

Physical pass-end energies from full MPO expectations were
-12.74426015,-15.57944365,-16.12060440,-16.41066691,-16.65653371,
and-17.08070110. The independently recomputed final energy is
-17.080701101820914, norm0.9999999999999969, with zero discrepancy against
the final sweep expectation. All210 local solves used compiled Davidson,
direct complementary actions and compiled-owned half sweeps, with no Python
bond callbacks; no local solves failed. Maximum residual9.9802e-8 satisfied
the1e-7 threshold. The run is not converged: the final round trip still
lowered energy by0.67003, and final-pass maximum discarded weight is about
0.00317. This is not a bond-dimension-converged reference.

Total time293.18seconds comprised58.06seconds setup,209.75seconds sweeps,
and25.36seconds verification, using4 OpenMP threads and single-threaded BLAS.
Peak RSS4,987,728KiB (4.757GiB). The small half-filled real-space2×2 preflight
agreed with its matching ED Hamiltonian at-1.47192393842345. This small lattice
uses the real-space driver's distinct-bond convention; it is not the same
2×2 multiedge convention as the plane-wave NARG preflight. The6×6 models
have no such small-lattice bond-counting ambiguity.

The NARG half-filled D64 result is-15.61193709 at K=(0,0), with an Abelian
conditional budget rather than64 SU(2) multiplets. Its energy is higher than
this short DMRG result, but the momentum constraints and retained-space
budgets differ. The DMRG run does not establish the ground-state momentum.

Remote outputs are in
`/share/home/gubingLab/gubing/pyqed_runs/hubbard6x6_abelian_20261110/dmrg_half_short_d9EDWB/results`.
The local run directory contains `results_dmrg_half6` (including restart state,
source provenance and local residual diagnostics), `dmrg_half_submission.json`,
and `half_filled_dmrg_short.png`/`.pdf`. The latter are reproduced with
`benchmarks/plot_hubbard_half_dmrg.py --directory <run-directory>` using physical
pass-end energies, not the intermediate local objectives.

## Deterministic row growth for the open 6×6 lattice

Run `sh examples/mps/run_hubbard_6x6.sh` with the PyQED Python environment
active. The launcher selects `--grow-rows`. Consecutive singly occupied sites
are coupled into nearest-neighbor spin singlets, then the isolated row is
optimized. Each stage appends the same optimized row to the preceding strip
in snake order. The row's virtual particle numbers shift by the strip charge.
The new row is oriented along the snake, exploiting reflection symmetry of
the isolated uniform open row. Fixed row charge makes the initial expectation
of inter-row hopping zero. The driver checks the energy against the sum of
the two constituent energies before accepting each stage.

This is a finite-system warm-up inspired by DMRG block growth (S. R. White,
Phys. Rev. Lett. 69, 2863 (1992), doi:10.1103/PhysRevLett.69.2863).
Each intermediate strip receives two complete two-site DMRG sweeps. The
final lattice uses the requested sweep limit and tolerance. No infinite
environment or thermodynamic-limit energy is calculated.
