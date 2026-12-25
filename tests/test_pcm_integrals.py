from types import SimpleNamespace

import numpy as np
import pytest

from pyqed.qchem import Molecule
from pyqed.qchem import pcm_integrals
from pyqed.qchem.solvent.pcm import PCM


def test_native_pcm_rys_surface_integrals_match_pyscf_fake_charge_backend():
    pytest.importorskip("pyscf")

    mol = Molecule(
        atom="O 0 0 0; H 0 1.0 0; H 0 0 1.0",
        unit="bohr",
        basis="sto-3g",
    )
    mol.build()

    pcm_pyscf = PCM(mol)
    pcm_pyscf.lebedev_order = 3
    pcm_pyscf.integral_backend = "pyscf"
    pcm_pyscf.build()

    pcm_native = PCM(mol)
    pcm_native.lebedev_order = 3
    pcm_native.integral_backend = "native"
    pcm_native.build()

    np.testing.assert_allclose(
        pcm_native.v_grids_n,
        pcm_pyscf.v_grids_n,
        atol=1e-10,
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        pcm_native._surface_coulomb_tensor(),
        pcm_pyscf._surface_coulomb_tensor(),
        atol=5e-8,
        rtol=5e-8,
    )


def test_pcm_default_integral_backend_is_native_without_pyscf_backend():
    mol = Molecule(
        atom="H 0 0 0; H 0 0 1.4",
        unit="bohr",
        basis="sto-3g",
    )
    mol.build(eri="s8")

    pcm = PCM(mol)
    pcm.lebedev_order = 3
    pcm.build()

    assert pcm.integral_backend == "auto"
    assert pcm._intermediates["integral_backend"] == "native"
    assert pcm.v_grids_n is not None
    assert pcm._surface_coulomb_tensor().shape == (mol.nao, mol.nao, len(pcm.surface["grid_coords"]))


def test_pcm_auto_backend_uses_native_libcint_order_for_pyscf_general_basis():
    pytest.importorskip("pyscf")

    mol = Molecule(
        atom="O 0 0 0; H 0 1.0 0; H 0 0 1.0",
        unit="bohr",
        basis="6-31g",
    )
    mol.build()

    pcm_auto = PCM(mol)
    pcm_auto.verbose = 0
    pcm_auto.lebedev_order = 3
    pcm_auto.build()

    pcm_pyscf = PCM(mol)
    pcm_pyscf.verbose = 0
    pcm_pyscf.lebedev_order = 3
    pcm_pyscf.integral_backend = "pyscf"
    pcm_pyscf.build()

    assert pcm_auto._intermediates["integral_backend"] == "native"
    np.testing.assert_allclose(
        pcm_auto._surface_coulomb_tensor(),
        pcm_pyscf._surface_coulomb_tensor(),
        atol=5e-8,
        rtol=5e-8,
    )


def test_compiled_pcm_rys_surface_integrals_match_python_fallback(monkeypatch):
    if pcm_integrals._rys_cy is None or not hasattr(
        pcm_integrals._rys_cy,
        "compute_surface_charge_ao_coulomb_rys",
    ):
        pytest.skip("Compiled PCM Rys kernel is not available.")

    mol = Molecule(
        atom="H 0 0 0; H 0 0 1.4",
        unit="bohr",
        basis="sto-3g",
    )
    mol.build(eri="s8")

    pcm = PCM(mol)
    pcm.lebedev_order = 3
    pcm.integral_backend = "native"
    pcm.build()
    coords = pcm.surface["grid_coords"]
    exponents = pcm.surface["charge_exp"]**2

    compiled = pcm_integrals.surface_charge_ao_coulomb(mol, coords, exponents)
    monkeypatch.setattr(pcm_integrals, "_rys_cy", None)
    fallback = pcm_integrals.surface_charge_ao_coulomb(mol, coords, exponents)

    np.testing.assert_allclose(compiled, fallback, atol=1e-10, rtol=1e-10)


def test_surface_pair_contractions_mixed_shells(monkeypatch):
    if pcm_integrals._rys_cy is None:
        pytest.skip("Compiled PCM Rys kernel is not available.")
    # Vary the site width independently of the AO pair and include both d-shell types.
    basis = [
        pcm_integrals.ContractedGaussian(origin=[0.1*i, 0.2, -0.3], shell=shell,
                                        exps=[0.4, 1.7], coefs=[0.8, -0.2])
        for i, shell in enumerate([(0, 0, 0), (0, 1, 0), (2, 0, 0), (0, 1, 1)])
    ]
    mol = SimpleNamespace(_bas_cart=basis)
    coords = np.array([[0., 0.2, -0.3], [0.7, -1., 0.5], [-2., 1., 3.]])
    exps = np.array([0.2, 1.6, 20.])
    compiled = pcm_integrals.surface_charge_ao_coulomb(mol, coords, exps)
    monkeypatch.setattr(pcm_integrals, "_rys_cy", None)
    reference = pcm_integrals.surface_charge_ao_coulomb(mol, coords, exps)
    np.testing.assert_allclose(compiled, reference, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("method", ["C-PCM", "COSMO", "IEF-PCM", "SS(V)PE"])
def test_cached_charge_solve_matches_forward_and_adjoint(method):
    mol = Molecule(atom="H 0 0 0; H 0 0 1.4", unit="bohr", basis="sto-3g")
    mol.build(eri="s8")
    pcm = PCM(mol)
    pcm.method = method
    pcm.lebedev_order = 3
    for eps in (80.0, 2.0):
        pcm.eps = eps
        pcm.build()
        data = pcm._intermediates
        if method in ("C-PCM", "COSMO"):
            assert data["D"] is None and data["R"] is None
            denominator = eps + 0.5 if method == "COSMO" else eps
            rhs = -(eps - 1) / denominator * np.eye(len(data["K"]))
        else:
            rhs = data["R"]
        response = np.linalg.solve(data["K"], rhs)
        v = np.random.default_rng(9).normal(size=(3, len(response)))
        for potential in (v, 0.5 * v):
            q, q_sym = pcm._surface_charges(potential)
            np.testing.assert_allclose(q, potential @ response.T, atol=1e-12)
            np.testing.assert_allclose(q_sym, potential @ ((response + response.T) / 2), atol=1e-12)

        tensor = pcm._surface_coulomb_tensor()
        dms = np.random.default_rng(7).normal(size=(4, mol.nao, mol.nao))[::2]
        potentials = np.einsum("nij,ijL->nL", dms, tensor)
        charges = potentials @ ((response + response.T) / 2)
        expected = np.einsum("nL,ijL->nij", charges, tensor)
        np.testing.assert_allclose(pcm._B_dot_x(dms), expected, atol=1e-12, rtol=0)
