"""Infinite-system SU(2) growth, independently checked in small Hilbert spaces."""
import numpy as np
import pytest

from examples.mps.hubbard_2d_dmrg import build_2d_hubbard_mpo, calculate, normalized_energy
from examples.mps.hubbard_2d_ed import hubbard_2d_hamiltonian
from pyqed.mps.nonabelian.idmrg import infinite_system_warmup


@pytest.fixture(autouse=True)
def require_reduced_kernel():
    pytest.importorskip("pyqed.mps.nonabelian._su2_kernel")


def test_untruncated_chain_growth_matches_ed_and_preserves_outer_blocks():
    from scipy.sparse.linalg import eigsh
    snapshots = []
    def builder(indices, sites):
        snapshots.append([s.copy() for s in sites])
        return build_2d_hubbard_mpo(sites, 6, 1, hopping_t=1., onsite_u=4.,
                                    active_sites=indices)
    result = infinite_system_warmup(6, builder, max_bond=64)
    assert [h["length"] for h in result["history"]] == [2, 4, 6]
    for step in result["history"]:
        h, _ = hubbard_2d_hamiltonian(step["length"], 1,
            nup=step["length"]//2, ndown=step["length"]//2, t=1., u=4.)
        exact = eigsh(h, k=1, which="SA", return_eigenvectors=False)[0]
        assert step["energy"] == pytest.approx(exact, abs=1e-8)
        assert step["local_energy"] == pytest.approx(exact, abs=1e-8)
        assert step["residual"] < 1e-7
        assert step["trunc_err"] < 1e-12
    # Existing outer block isometries do not undergo finite-system sweeps.
    for key, block in snapshots[1][0].data.items():
        np.testing.assert_array_equal(block, snapshots[2][0].data[key])
    for (l, p, r), block in snapshots[1][-1].data.items():
        from pyqed.mps.nonabelian.states import spatial_target_sector
        shift = lambda q: spatial_target_sector(q.charge+2, q.irrep.two_j)
        np.testing.assert_array_equal(block, snapshots[2][-1].data[(shift(l), p, shift(r))])
    mpo = builder(list(range(6)), result["sites"])
    energy, norm = normalized_energy(result["sites"], mpo)
    assert energy == pytest.approx(result["energy"], abs=1e-10)
    assert norm == pytest.approx(1., abs=1e-10)


def test_idmrg_default_is_deterministic_and_enforces_multiplet_cap():
    first = calculate(2, 2, D=4, nsweeps=2, verbose=0)
    second = calculate(2, 2, D=4, nsweeps=2, seed=101, verbose=0)
    assert first["initializer"] == "idmrg"
    assert first["validated"] and second["validated"]
    assert first["initial_energy"] == pytest.approx(second["initial_energy"], abs=1e-12)
    assert all(h["kept"] <= 4 for h in first["initialization_history"])
    assert first["energy"] <= first["initial_energy"] + 1e-10


def test_invalid_growth_is_rejected():
    with pytest.raises(ValueError, match="even"):
        infinite_system_warmup(3, None)
    for nelec in (-2, 1, 9):
        with pytest.raises(ValueError, match="nelec"):
            infinite_system_warmup(4, None, nelec=nelec)


@pytest.mark.parametrize("nelec", [0, 2, 4, 6, 8])
def test_doped_plaquette_matches_exact_reference(nelec):
    result = calculate(2, 2, nelec=nelec, D=16, nsweeps=2, verbose=0)
    h, _ = hubbard_2d_hamiltonian(2, 2, nup=nelec//2, ndown=nelec//2, t=1., u=4.)
    exact = np.linalg.eigvalsh(h.toarray())[0]
    assert result["initializer"] == "idmrg"
    assert result["validated"]
    assert result["initialization_history"][-1]["nelec"] == nelec
    assert result["energy"] == pytest.approx(exact, abs=1e-8)


@pytest.mark.parametrize("nelec", [2, 4, 6, 8, 10])
def test_direct_growth_agrees_with_recursive_reference(nelec):
    def builder(indices, sites):
        return build_2d_hubbard_mpo(sites, 6, 1, hopping_t=1., onsite_u=4.,
                                    active_sites=indices)
    direct = infinite_system_warmup(6, builder, nelec=nelec, max_bond=8)
    reference = infinite_system_warmup(6, builder, nelec=nelec, max_bond=8,
                                      contractions="reference")
    assert direct["target_nelec"] == nelec
    counts = [s["nelec"] for s in direct["history"]]
    assert all(n % 2 == 0 for n in counts)
    assert all(b-a in (0, 2, 4) for a,b in zip([0]+counts, counts))
    np.testing.assert_allclose([h["energy"] for h in direct["history"]],
                               [h["energy"] for h in reference["history"]], atol=2e-7)
    np.testing.assert_allclose([h["trunc_err"] for h in direct["history"]],
                               [h["trunc_err"] for h in reference["history"]], atol=2e-8)


def test_square_lattice_center_solve_matches_reference_in_same_retained_blocks():
    from pyqed.mps.nonabelian.hubbard import lattice_site_order
    from pyqed.mps.nonabelian.idmrg import _direct_step, _reference_step
    order = lattice_site_order(4, 4, ordering="snake")
    snapshots = []
    def builder(indices, sites):
        snapshots.append([s.copy() for s in sites])
        return build_2d_hubbard_mpo(sites, 4, 4, hopping_t=1., onsite_u=4.,
                                    active_sites=[order[i] for i in indices])
    infinite_system_warmup(8, builder, max_bond=16)
    sites = snapshots[-1]
    settings = dict(max_bond=16, max_bond_mode="reduced", cutoff=1e-10,
                    residual_tol=1e-7, itermax=500, max_space=96)
    results = [step(sites, builder(list(range(8)), sites), 3, settings)[3]
               for step in (_direct_step, _reference_step)]
    assert results[0]["local_energy"] == pytest.approx(results[1]["local_energy"], abs=2e-7)
    assert results[0]["energy"] == pytest.approx(results[1]["energy"], abs=2e-7)


def test_onsite_vector_reproduces_dense_interactions_and_removes_pair_channels():
    from pyqed.mps.nonabelian._su2_kernel import SU2MovingEnvironment
    from pyqed.mps.nonabelian import build_random_reduced_spatial_mps
    from pyqed.qchem.dmrg.backends.reduced import build_su2_normal_complementary_mpo

    h = np.diag([.1, -.2, .3, -.4])
    h[0, 3] = h[3, 0] = -1.
    interactions = np.array([2., -1., 0., 3.])
    dense = np.zeros((4,)*4)
    ids = np.arange(4)
    dense[ids, ids, ids, ids] = interactions
    sites = build_random_reduced_spatial_mps(4, seed=7, cap_multiplicity=True)
    energies = []
    for eri in (dense, interactions):
        owner = SU2MovingEnvironment(h, eri, 4)
        mpo = build_su2_normal_complementary_mpo(owner, fully_reduced=True)
        for factor in mpo:
            object.__setattr__(factor, "normal_complementary_right_dual", True)
        energies.append(normalized_energy(sites, mpo)[0])
    assert energies[1] == pytest.approx(energies[0], abs=1e-12, rel=0.)
    assert owner.system_stats["stored_integral_elements"] == 4**2 + 4
    assert len(owner.normal_complementary_plan(3)["left_channel_quantum_numbers"]) == 2+2*4


def test_cuda_center_growth_matches_cpu_at_fixed_multiplet_budget():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("Requires a CUDA device")
    from pyqed.tensor_execution import tensor_execution

    def builder(indices, sites):
        return build_2d_hubbard_mpo(sites, 6, 1, hopping_t=1., onsite_u=4.,
                                    active_sites=indices)

    cpu = infinite_system_warmup(6, builder, max_bond=8)
    with tensor_execution("cuda") as ctx:
        gpu = infinite_system_warmup(6, builder, max_bond=8)
        assert ctx.operations["cuda_growth_centers"] == 3
    for ref, actual in zip(cpu["history"], gpu["history"]):
        assert actual["local_energy"] == pytest.approx(ref["local_energy"], abs=2e-7)
        assert actual["energy"] == pytest.approx(ref["energy"], abs=2e-7)
        assert actual["kept"] <= 8
    mpo = builder(list(range(6)), gpu["sites"])
    assert normalized_energy(gpu["sites"], mpo)[0] == pytest.approx(gpu["energy"], abs=1e-9)
