Installation
============

Use an isolated Python environment and keep the documentation version aligned
with the installed PyQED release or Git commit.

Published release
-----------------

Create and activate a virtual environment:

.. code-block:: bash

   python -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip

On Windows PowerShell, activate it with ``.venv\Scripts\Activate.ps1``.
Then install the release from PyPI:

.. code-block:: bash

   python -m pip install pyqed

The PyPI release can lag behind the development branch.  Before following a
``latest`` documentation page, check which distribution was installed:

.. code-block:: bash

   python -c "from importlib.metadata import version; print(version('pyqed'))"

Building 1.0.0 from source
--------------------------

Clone the tag for PyQED 1.0.0 and install it in editable mode.

.. code-block:: bash

   git clone --branch pyqed-v1.0.0 --single-branch https://github.com/binggu56/pyqed.git
   cd pyqed
   python -m pip install -e .

On Intel Macs, PyQED 1.0.0 requires Numba below 0.63 so pip can install
prebuilt Numba and llvmlite wheels.

The default source build compiles the required qchem accelerators and needs a
supported C/C++ toolchain. It builds the qchem and MPS groups, including
the reduced SU(2) extension. Use a fresh checkout or install the release
wheel in an empty environment. To install from the checkout without an
editable link:

.. code-block:: bash

   python -m pip install .

Build every extension group for a full development installation with:

.. code-block:: bash

   PYQED_EXTENSION_GROUPS=all python -m pip install .

If you specifically need the slow reference kernels for debugging, disable
extension compilation explicitly and select the Python integral paths in the
calculation:

.. code-block:: bash

   PYQED_BUILD_EXTENSIONS=0 python -m pip install .

.. code-block:: python

   from pyqed.qchem import Molecule

   mol = Molecule(
       atom="H 0 0 0; H 0 0 0.74",
       unit="angstrom",
       basis="sto-3g",
       options={"eri_backend": "python", "ri_tensor_backend": "python"},
   )

Automatic backend selection does not silently fall back to these reference
kernels. A missing or unsupported compiled integral kernel is an error.

Native integral extensions use link-time optimization by default. Set
``PYQED_LTO=0`` only when diagnosing a toolchain that cannot link LTO objects.
For a machine-local build, ``PYQED_NATIVE_CPU=1`` also enables the compiler's
host-specific SIMD instruction set; do not use that option for redistributable
wheels.

The native DMRG Davidson backend detects OpenMP automatically.  Linux builds
normally use ``-fopenmp``.  On macOS, install Homebrew ``libomp`` or provide a
runtime with ``PYQED_OPENMP_PREFIX``.  Automatic discovery prefers Homebrew
over the active Conda environment because an older Conda runtime can be placed
first on the Python extension search path.  Both the install-time SU(2) kernel
and optional dense Davidson kernel link the selected runtime by its full
path so they cannot silently select different ``libomp.dylib`` files.
``PYQED_MPS_OPENMP=0`` disables OpenMP, while ``PYQED_MPS_OPENMP=1`` makes a
missing runtime a build error.  Runtime thread selection is explicit through
``DMRG(..., n_threads=N)`` rather than solely through ``OMP_NUM_THREADS``.

The dense Davidson extension is built during installation when supported.
To request a local rebuild if it is missing, set
``PYQED_MPS_AUTO_CPP_DAVIDSON=1`` before importing PyQED.
For the optional TDVP runtime build use ``PYQED_MPS_AUTO_CPP_TDVP=1``.
Symbolic oscillator operators require ``.[symbolic]``. Dense tensor-train
conversion in the optional DMRG overlap path requires TensorLy.

For a redistributable macOS wheel, build against a ``libomp`` whose deployment
target covers the supported macOS versions and bundle or repair that runtime
as part of the wheel.  A machine-local Homebrew path is intentionally local to
that build host.

Record the commit for any research result:

.. code-block:: bash

   git rev-parse HEAD
   git status --short

The second command records whether local modifications were present.

Verify the native path
----------------------

First verify that every production qchem extension can be imported and exposes
its required entry point:

.. code-block:: bash

   python -m pyqed.qchem.check_install

Then run a small end-to-end calculation:

.. code-block:: bash

   python -c "from pyqed.qchem import Molecule; m=Molecule(atom='H 0 0 0; H 0 0 0.74', unit='angstrom', basis='sto-3g'); m.build(); x=m.RHF().run(); print(x.converged, x.e_tot)"

The command should finish with a converged flag and a finite total energy.  If
it fails, include the command and full output in a support request.

Optional dependencies
---------------------

The base installation does not enable every example or backend.  A method page
identifies its optional requirements where known.  Common categories include:

* PySCF for independent comparisons and selected external-backend workflows;
* plotting or visualization packages for figure-generating examples;
* electronic-structure or molecular-dynamics programs used by comparison
  scripts; and
* a C/C++ toolchain for the required qchem accelerators when building from
  source.

Do not install every optional package merely to run the quickstart.  Select a
workflow first, then add only its dependencies.

Documentation environment
-------------------------

Build the documentation from a source checkout with:

.. code-block:: bash

   python -m pip install -r docs/requirements.txt
   python -m sphinx -W --keep-going -b html docs/source /tmp/pyqed-docs

Troubleshooting checklist
-------------------------

When an import or calculation fails, record:

* ``python --version``;
* ``python -m pip show pyqed``;
* the operating system and architecture;
* the exact example or input;
* optional backend and dependency versions; and
* the complete traceback.

See :doc:`support` for the issue template and :doc:`capabilities` for known
maturity boundaries.
