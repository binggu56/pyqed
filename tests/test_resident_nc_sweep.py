"""Compare completed resident sweeps with the independent compiled CPU path."""

import numpy as np
import pytest

from examples.qchem.validate_finite_nc import model
from pyqed.mps.nonabelian.multiplet_dmrg import MultipletDMRG
from pyqed.mps.nonabelian.resident_sweep import ResidentSweep
from pyqed.tensor_execution import tensor_execution


def test_multiplet_device_configuration_persists_between_runs():
    h, v, opts = model("C1", "A", "A", shells=2)
    solver = MultipletDMRG.from_integrals(h, v, device="cpu", **opts)
    for _ in range(2):
        solver.run(nsweeps=1)
        assert solver.execution_stats["device"] == "cpu"
    solver.device = None
    with tensor_execution("cpu", min_elements=7) as execution:
        solver.run(nsweeps=1)
        assert solver.execution_stats == execution.snapshot()
    with pytest.raises(TypeError, match="constructing the solver"):
        solver.run(nsweeps=1, device="cpu")


@pytest.mark.parametrize("algorithm", ["one_site", "two_site", "one_site_cbe"])
@pytest.mark.parametrize("device", ["numpy", "cuda"])
def test_resident_sweeps(algorithm, device, monkeypatch):
    if device == "cuda":
        cp = pytest.importorskip("cupy")
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("A CUDA device is required")
    h, v, opts = model("C1", "A", "A", shells=3)

    def make_solver():
        solver = MultipletDMRG.from_integrals(h, v, **opts)
        solver.vectors[0] *= 1 + 0.2j
        return solver

    options = dict(algorithm=algorithm, nsweeps=2, min_sweeps=2, cbe_expansion=2)
    reference = make_solver().run(**options)
    solver = make_solver()
    if device == "cuda":
        observed = []
        finish = ResidentSweep._finish_cycle

        def checked_finish(self, h, n):
            assert all(isinstance(v, cp.ndarray) for v in self.vectors)
            assert all(isinstance(v, cp.ndarray) for env in (h, n) for v in env.values())
            observed.append(len(self.history))
            finish(self, h, n)

        transfers = []
        asnumpy = cp.asnumpy

        def checked_download(value, *args, **kwargs):
            if value.ndim:
                assert len(observed) == 2
                transfers.append(value.shape)
            return asnumpy(value, *args, **kwargs)

        monkeypatch.setattr(cp, "asnumpy", checked_download)
        monkeypatch.setattr(ResidentSweep, "_finish_cycle", checked_finish)
        with tensor_execution("cuda") as execution:
            solver.run(**options)
        assert observed == [0, 1]
        assert transfers == [v.shape for v in solver.vectors]
        assert execution.operations["resident_nc_sweeps"] == 2
        assert all(isinstance(v, np.ndarray) for v in solver.vectors)
        energy = solver.energy
        np.testing.assert_allclose(
            solver._state_energy(solver.states[0]), energy, atol=1e-9, rtol=0
        )
    else:
        solver._configure_sweeps(2, algorithm, 1e-9, 2, "per_sector")
        solver._cbe_expansion = 2 if algorithm == "one_site_cbe" else 0
        solver._cbe_preselection = None
        sweep = ResidentSweep(solver, np)
        sweep.run(algorithm, 2, 1e-9, 1e-10, 1e-11, 0)
        energy = sweep.energy
    np.testing.assert_allclose(energy, reference.energy, rtol=0, atol=1e-9)


@pytest.mark.parametrize("nroots", [1, 2])
@pytest.mark.parametrize("device", ["numpy", "cuda"])
def test_spin_owner_keeps_active_roots(device, nroots):
    from pyqed.mps.nonabelian.states import build_random_reduced_spatial_mps, spatial_target_sector
    from pyqed.mps.nonabelian.mps import MPS
    from pyqed.mps.nonabelian.spin_sweep import run_spin_sweeps
    from pyqed.mps.nonabelian.sweep import run_sweeps
    from pyqed.mps.nonabelian.sweep_control import SweepControl
    from pyqed.qchem.dmrg.backends.reduced import build_spatial_reduced_hamiltonian_mpo
    from pyqed.mps.nonabelian.hubbard import normalized_energy

    if device == "cuda":
        cp = pytest.importorskip("cupy")
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("A CUDA device is required")
    h, v, _ = model("C1", "A", "A", shells=3)
    ham = build_spatial_reduced_hamiltonian_mpo(
        h, v[None, None], fully_reduced=True, n_elec=2, ecore=0.9
    )
    target = spatial_target_sector(2, 0)
    sites = build_random_reduced_spatial_mps(3, target_sector=target, bond_multiplicity=2, seed=7)
    options = dict(
        local_solver_kwargs=dict(tol_residual=1e-11, nstates=nroots),
        start_direction="lr",
        alternate=True,
        max_bond=12,
        cutoff=1e-12,
        retain_sector_topology=False,
        local_solver_schedule=None,
        measure=None,
        converge_on_full_sweeps=True,
        cbe_expansion=2,
        cbe_preselection=None,
        verbose=0,
    )
    if device == "cuda":
        with tensor_execution("cuda") as ctx:
            result = run_sweeps(
                MPS(sites, target_sector=target),
                su2_moving_environment=ham.moving_environment,
                mpo_factors=ham.mpo,
                nsweeps=4,
                conv_tol=1e-9,
                **options,
            )
        assert ctx.operations["resident_su2_half_sweeps"] == 4
    else:
        result = run_spin_sweeps(
            ham.moving_environment, sites, SweepControl(4, tolerance=1e-9), np, **options
        )
    energies = result["state_energies"] if nroots > 1 else [result["best_energy"]]
    states = result["root_mps"] if nroots > 1 else [result["mps"]]
    # Independent energy contractions through the spin-only compiled owner.
    np.testing.assert_allclose(
        energies,
        [
            normalized_energy(state.tensors, ham.mpo, moving_environment=ham.moving_environment)[0]
            for state in states
        ],
        atol=1e-10,
        rtol=0,
    )
    np.testing.assert_allclose(
        energies, [0.6547954872222278, 0.7017419435363227][:nroots], atol=1e-10, rtol=0
    )


def test_device_boundary_blocks_and_sparse_halves():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("A CUDA device is required")
    from pyqed.mps.nonabelian.resident_sweep import _operator_half
    import cupyx.scipy.sparse as sparse

    h, v, opts = model("D3h", "E'", "E'", shells=2)
    solver = MultipletDMRG.from_integrals(h, v, **opts)
    rng = np.random.default_rng(159)
    solver.vectors = [v * (1 + 1j * rng.normal(size=v.shape)) for v in solver.vectors]
    sweep = ResidentSweep(solver, cp)
    for direction in ("lr", "rl"):
        actual = sweep._boundaries(direction)
        expected = solver._boundaries(direction)
        for stack, reference in zip(actual, expected):
            for block, ref in zip(stack, reference):
                assert block.keys() == ref.keys()
                for key in ref:
                    np.testing.assert_allclose(
                        cp.asnumpy(block[key]), ref[key], atol=1e-10, rtol=1e-10
                    )
    piece = cp.asarray([[1 + 2j, 3], [4, 5]])
    pieces = [(slice(1, 5, 2), slice(2, 8, 3), 2, piece)] * 2
    lhs = _operator_half(cp, (80, 80), pieces, True)
    assert sparse.isspmatrix_csr(lhs)
    reference = np.zeros((80, 80), complex)
    reference[1:5:2, 2:8:3] = 4 * cp.asnumpy(piece)
    np.testing.assert_allclose(lhs.toarray().get(), reference)


def test_cuda_checkpoint_resumes_on_cpu(tmp_path):
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("A CUDA device is required")
    h, v, opts = model("D3h", "E'", "E'", shells=2)
    solver = MultipletDMRG.from_integrals(h, v, device="cuda:0", **opts)
    solver.run(nsweeps=2, min_sweeps=2)
    checkpoint = solver.save_checkpoint(tmp_path / "cuda.npz")
    restored = MultipletDMRG.from_integrals(h, v, device="cpu", **opts)
    restored.load_checkpoint(checkpoint)
    np.testing.assert_allclose(restored.energy, solver.energy, atol=1e-10, rtol=0)
    restored.run(nsweeps=1)
    assert restored.completed_sweeps == 3
    np.testing.assert_allclose(restored.e_tot, solver.e_tot, atol=1e-10, rtol=0)


def test_batched_pair_action_with_large_sparse_channels():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip("A CUDA device is required")
    from cupyx.scipy.sparse import csr_matrix
    from pyqed.mps.nonabelian.nc_transfers import pair_action

    rng = np.random.default_rng(7)

    def array(shape):
        return cp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))

    matrices = {0: array((3, 2)), 1: array((34, 5))}
    weights = {q: abs(m) + 1 for q, m in matrices.items()}
    spans = {0: slice(0, 6), 1: slice(6, 176)}
    halves = {
        (0, 0, 0): (array((3, 3)), array((2, 2))),
        (0, 1, 0): (csr_matrix(array((3, 34))), array((2, 5))),
        (1, 1, 1): (array((34, 34)), csr_matrix(array((5, 5)))),
    }
    x = array(176)
    apply = pair_action(cp, matrices, spans, halves, weights)
    expected = {q: np.zeros(m.shape, complex) for q, m in matrices.items()}
    for (out, inp, _), (lhs, rhs) in halves.items():
        lhs = lhs.toarray() if isinstance(lhs, csr_matrix) else lhs
        rhs = rhs.toarray() if isinstance(rhs, csr_matrix) else rhs
        block = x[spans[inp]].reshape(matrices[inp].shape) / weights[inp]
        expected[out] += lhs.get() @ block.get() @ rhs.get().T
    ref = np.concatenate([(m / weights[q].get()).ravel() for q, m in expected.items()])
    np.testing.assert_allclose(apply(x).get(), ref, rtol=1e-12, atol=1e-12)


def test_packed_norm_weights_follow_physical_and_bond_multiplicities():
    from types import SimpleNamespace
    from pyqed.mps.nonabelian import _su2_kernel
    from pyqed.mps.nonabelian.multiplet_sites import OrbitalMultipletSite
    from pyqed.mps.nonabelian.nc_transfers import pair_weights

    site = OrbitalMultipletSite("C1", "A")
    sector = site.leg.sectors[1]
    key = (sector, sector, sector)
    layouts = {sector: ({key: (slice(0, 4), (2, 2, 1))}, {key: (slice(0, 6), (1, 2, 3))})}
    matrices = {sector: np.empty((4, 6))}
    spans = {sector: slice(0, 24)}
    envs = [
        {key: np.diag(values).astype(complex)[:, None, :]}
        for values in ([3.0, 5.0], [2.0, 7.0, 11.0])
    ]
    sweep = SimpleNamespace(xp=np, metric_plans={}, sym=site.symmetry, sites=[site])
    for scale in (1, 2):
        envs[0][key] *= scale
        expected = _su2_kernel.spatial_nc_pair_weights(sweep, matrices, layouts, *envs)
        actual = pair_weights(sweep, 0, matrices, layouts, envs, spans)
        np.testing.assert_allclose(actual[sector], expected[sector])
    envs[1][key][0, 0, 1] = 1e-8j
    with pytest.raises(ValueError, match="diagonal"):
        pair_weights(sweep, 0, matrices, layouts, envs, spans)
