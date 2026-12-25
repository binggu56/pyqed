API entry points
================

PyQED's API documentation is being curated around supported workflows.  This
page maps common tasks to the corresponding modules and guides; it is not a
promise that every public Python name is stable.

Core objects and operators
--------------------------

The top-level :mod:`pyqed` package exposes lightweight utilities and lazily
loads selected objects.  Common numerical and operator helpers live in
:mod:`pyqed.phys`.  Inspect the source and focused tests for behavior not yet
covered by a guide.

Electronic structure
--------------------

* :mod:`pyqed.qchem` -- molecule construction and solver entry points.
* :mod:`pyqed.qchem.hf` -- Hartree--Fock solvers and analysis.
* :mod:`pyqed.qchem.mp` -- perturbation-theory workflows.
* :mod:`pyqed.qchem.mcscf` -- active-space and orbital-optimization workflows.
* :mod:`pyqed.gw` -- molecular GW and BSE-family workflows.
* :mod:`pyqed.pbc` -- periodic electronic-structure paths.

Start with :doc:`qchem`, :doc:`hf_analysis`, :doc:`mp2_comp2`,
:doc:`guide/guide_qchem_mcscf`, and :doc:`gw_bse` rather than constructing
objects from signatures alone.

Dynamics and representations
----------------------------

* :mod:`pyqed.dvr` -- discrete and finite-element variable representations.
* :mod:`pyqed.namd` -- nonadiabatic and locally diabatic dynamics.
* :mod:`pyqed.heom` -- hierarchical open-system solvers.
* :mod:`pyqed.floquet` -- periodically driven models.
* :mod:`pyqed.polariton` -- light--matter model workflows.
* :mod:`pyqed.mps` -- matrix-product-state and related research methods.
* :mod:`pyqed.peps` -- finite PEPS states, boundary contraction, and optimization.
* :mod:`pyqed.protein` -- experimental protein-analysis helpers.

API stability
-------------

The proposed 1.0 interface covers the following calls and results.

* The :doc:`quickstart` uses ``pyqed.qchem.Molecule``, ``build(eri="auto")``,
  ``RHF().run()``, ``converged`` and the total energy ``e_tot`` in Hartree.
* ``pyqed.integrate.solve_ivp`` and ``expm_krylov`` cover the time propagation
  cases in ``tests/test_integrate.py``.
* ``pyqed.superoperator.lindblad_dissipator`` and ``liouvillian`` use the
  vectorization convention of ``dm2vec``.

During the release candidate period, report changes to these calls or their
units. For the final 1.x series we propose retaining these interfaces and
announcing any planned removal in the release notes with a deprecation
warning before the next major version. Numerical corrections may change
results and will be documented. See :doc:`capabilities` for the scope of
the remaining methods, including CAS and DMRG. Their experimental controls,
private helpers and checkpoint formats can change between releases.

Indices
-------

* :ref:`genindex`
* :ref:`modindex`

.. toctree::
   :hidden:

   pyqed.protein
