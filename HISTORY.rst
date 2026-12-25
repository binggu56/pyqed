=======
History
=======

1.0.0rc1 (release candidate)
----------------------------

This candidate builds on 0.3.0. Test it in a fresh environment and rebuild
compiled extensions when changing revisions.

* RHF fills complete symmetry multiplets. Occupied orbitals precede virtual
  orbitals, so use ``mo_occ`` to identify occupations. Added density restarts,
  analytic RI and Cholesky Hessians, and fixes for integral scratch storage.
* CASCI and CASSCF gain symmetry and spin-adapted reference support, packed
  factor transformations, PCM updates and orbital response. CASPT2 includes
  CSF reference handling and XMS gradient work. See the method guides for
  restrictions on each variant and optional device support.
* DMRG adds reduced SU(2) and spatial multiplet sweeps, controlled bond
  expansion, checkpoint support, DMRGSCF improvements and Hubbard iDMRG.
* Legendre DVR now uses the positive semidefinite kinetic form with
  natural Neumann boundaries on a flat coordinate. Recheck results obtained
  with the old kinetic operator. The inherited potential and Hamiltonian
  methods work again. Krylov propagation validates the requested time grid.
* Source builds include the qchem and MPS groups by default. Use Python
  3.10–3.13. Import hierarchy solvers from ``pyqed.heom`` on every platform.
* The distribution includes basis-set notices, omits incomplete scripts,
  and checks the packaged Python modules and compiled extensions. NuSol
  and image utilities handle file arguments more safely.

0.3.0 (2026-09-02)
------------------

* Ship compiled qchem wheels for CPython 3.10--3.13 on Linux, macOS, and
  Windows.
* Build the production qchem accelerators by default for source installs while
  retaining an explicit Python reference-kernel mode for debugging.
* Reject silent fallback from production integral paths to slow Python kernels
  and add ``python -m pyqed.qchem.check_install`` for installation checks.
* Build, test, and publish the platform wheels and source distribution through
  the tagged-release workflow.

0.2.0 (2026-07-11)
------------------

* Reorganized the documentation around installation, a tested quickstart,
  task-oriented guides, examples, API entry points, benchmarks, citation, and
  development.
* Added project governance, support, security, contribution, citation, and
  benchmark-reporting guidance.
* Modernized packaging for Python 3.10--3.13 with a single version source,
  declared dependency groups, portable pure-Python wheels, and opt-in native
  accelerators.
* Added clean-install, quickstart, documentation, native-extension, and tagged
  PyPI release workflows.
* Added a reproducible H2/STO-3G RHF comparison against PySCF, with a
  machine-readable manifest and narrow validation claim.

0.1.0 (2018-08-11)
------------------

* First release on PyPI.
