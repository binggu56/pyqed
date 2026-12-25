"""Release gates for the public installation and quickstart contract."""

from pathlib import Path
import runpy

import pytest

import pyqed
from pyqed.qchem.basis import _basis_path


def test_runtime_version_uses_the_release_source():
    version_file = Path(__file__).parents[1] / "pyqed" / "_version.py"
    assert pyqed.__version__ == runpy.run_path(str(version_file))["__version__"]


def test_required_basis_data_is_packaged():
    basis_file = Path(_basis_path("sto-3g"))
    assert basis_file.is_file()
    assert basis_file.stat().st_size > 0


def test_public_quickstart_runs(capsys):
    quickstart = Path(__file__).parents[1] / "examples" / "quickstart.py"
    namespace = runpy.run_path(str(quickstart))

    assert namespace["mf"].converged
    assert namespace["mf"].e_tot == pytest.approx(-1.116759310293, abs=1.0e-8)
    assert "RHF energy:" in capsys.readouterr().out
