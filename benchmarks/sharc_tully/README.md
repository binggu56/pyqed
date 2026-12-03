# SHARC and PyQED on Tully's dual avoided crossing

Use a clean checkout of [SHARC 4.0](https://github.com/sharc-md/sharc4/tree/b081e29cdfaaeb00beeba201ee99e83bf9d7cff8), GNU Fortran, and LAPACK. From the PyQED root:

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
git clone https://github.com/sharc-md/sharc4.git /tmp/sharc4
git -C /tmp/sharc4 checkout b081e29cdfaaeb00beeba201ee99e83bf9d7cff8
python benchmarks/sharc_tully/build.py /tmp/sharc4 /tmp/sharc-tully-build
python benchmarks/tully_dual_scattering.py --output /tmp/dual
python benchmarks/sharc_tully/run.py /tmp/sharc-tully-build/sharc.x --output /tmp/dual
```

The build copies the upstream sources and substitutes an in-memory analytic electronic-structure provider for SHARC's file-based QM read/write block. The resulting executable is specific to this two-state, one-particle input. SHARC supplies its own nuclear and electronic integrators, hopping probabilities, velocity adjustment, and decoherence. The provider independently evaluates the adiabatic energies, gradients and a continuous-gauge derivative coupling from Tully's published two-by-two diabatic Hamiltonian. SHARC uses its standard hopping procedure and one electronic substep per nuclear step. PyQED uses one exponential of the mean of the two endpoint electronic Hamiltonians. Each code uses its own random generator for hopping.

Two settings matter for reproducing this comparison with the pinned SHARC release.

- The standalone driver leaves the army-ants sampling flag uninitialized for a fresh run. The benchmark build initializes it to zero before input parsing, so each trajectory has unit statistical weight. A one-step verbose run checks which hopping routine actually executes before the ensemble starts.
- PyQED implements the original Granucci–Persico amplitude damping, $c_j \leftarrow c_j \exp(-\Delta t/\tau_j)$ for each inactive state. SHARC 4's default EDC uses half that exponent. The input requests SHARC's implemented `edc_legacy` formula. The build enables the legacy method in both the TSH dispatcher and the input reader for the decoherence parameter. Without the input-reader change, this build reported 0.000 Hartree even with `decoherence_param 0.1` in the input file. The preflight checks that the branch executes and that the runtime log reports 0.100 Hartree. Both programs use Eq. (23) of [Mai, Marquetand and González (2015)](https://doi.org/10.1002/qua.24891) for hop selection, evaluated using their respective electronic propagators.

The nuclear mass is 2000 electron masses, and the timestep is one atomic unit. Both codes launch on the lower surface from identical samples of the incident Gaussian's Wigner distribution. The position standard deviation is one bohr. The central PyQED worker budget controls each ensemble pool. Counts in the JSON outputs correspond to reflected lower, reflected upper, transmitted lower and transmitted upper, in that order. The reference propagates the two-component wavepacket in the diabatic basis using symmetric splitting and measures the final populations in the adiabatic basis on each half of the grid. The plot shows marginal 95% Wilson intervals for trajectory counts. The model and packet benchmark the dynamics engine. Molecular GW/TDA forces and couplings require separate validation.

To isolate the effect of hopping randomness, run the shared-draw comparison on the same machine and compiled SHARC executable:

```sh
python benchmarks/sharc_tully/replay.py /tmp/sharc-tully-build/sharc.x /tmp/dual --output /tmp/dual-replay
```

For each initial condition, the replay runs SHARC with per-step output, then supplies its recorded random variates to PyQED's usual propagation and hop selection. The ensemble uses the central CPU worker budget. `replay.json` retains the original PyQED, replayed PyQED, and SHARC scattering channels. When the active-state histories diverge, it also records the first step, geometry, random variate, and each engine's hopping probability. For two states, SHARC's finite-step probability equals the positive fractional loss of the active-state population before decoherence. The diagnostic also evaluates this expression on PyQED's coefficients at the first divergent step. Changing the random stream does not change the electronic equations or the velocity adjustment.

[Tully, JCP 93, 1061 (1990)](https://doi.org/10.1063/1.459170) · [Granucci and Persico, JCP 126, 134114 (2007)](https://doi.org/10.1063/1.2715585) · [Strang, SIAM J. Numer. Anal. 5, 506 (1968)](https://doi.org/10.1137/0705041).
