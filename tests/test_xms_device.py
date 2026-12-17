import numpy as np
import pytest
from pyqed.qchem import XMSCASPT2
from benchmarks.xms_device import singlet_reference


@pytest.mark.parametrize("transpose_view", [False, True])
@pytest.mark.parametrize("compact_diagonal", [False, True])
def test_gpu_retained_fock_products(transpose_view, compact_diagonal):
    cp = pytest.importorskip("cupy")
    from types import SimpleNamespace
    from pyqed.qchem.mcscf.pt2_device import FockDevice
    from pyqed.qchem.mcscf.fic_fock_action import apply_compact_fock_graph

    rng = np.random.default_rng(718)
    groups = {"a": range(3), "b": range(4), "c": range(2)}
    templates = {p: SimpleNamespace(rank=r) for p, r in zip(groups, (3, 2, 4))}
    slices = {"a": slice(0, 9), "b": slice(9, 17), "c": slice(17, 25)}
    terms = [
        (
            "a",
            "b",
            np.array([0, 0, 1, 3, 3]),
            np.array([0, 0, 1, 2, 2]),
            np.array([[0, 1, 2, 3, 0]]),
            np.array([[0.2], [-0.3], [0.0], [1e-15]]),
            rng.normal(size=(2, 3)),
        ),
        (
            "b",
            "c",
            np.array([0, 1, 1]),
            np.array([3, 1, 1]),
            np.array([[0, 1, 1], [1, 0, 1]]),
            rng.normal(size=(2, 2)),
            rng.normal(size=(4, 2)),
        ),
    ]
    diagonal = rng.normal(size=25)
    diagonal[:4] = [-0.2, -0.2 - 1e-14, -0.2 + 1e-14, 0.0]

    def diagonal_values(shifted):
        value = diagonal.copy()
        if shifted:
            value += 0.2
            near = abs(value) < 1e-12
            value[near] = np.copysign(1e-12, value[near])
            value += 0.25**2 / value
        return value

    def diagonals(shifted):
        yield slice(None), diagonal_values(shifted)

    with pytest.raises(MemoryError):
        FockDevice(groups, templates, slices, terms, diagonals, 25, 1)
    plan = FockDevice(
        groups,
        templates,
        slices,
        terms,
        diagonals,
        25,
        2**20,
        real_shift=-0.2,
        imaginary_shift=0.25,
        transpose_view=transpose_view,
        compact_diagonal=compact_diagonal,
    )
    assert plan.diagonal_bytes == (8 if compact_diagonal else 16) * 25
    if transpose_view:
        for _, _, graph, transpose, _ in plan.terms:
            for field in ("data", "indices", "indptr"):
                assert (
                    getattr(graph, field).data.ptr == getattr(transpose, field).data.ptr
                )
    # The fixed buffers survive repeated actions; only their contents change.
    pointers = None

    def unpack(v):
        return {
            p: v[slices[p]].reshape(len(groups[p]), templates[p].rank) for p in groups
        }

    for shifted in (False, True):
        for initial in (None, rng.normal(size=25)):
            x = rng.normal(size=25)
            expected = x * diagonal_values(shifted)
            if initial is not None:
                expected += initial
            apply_compact_fock_graph(
                unpack(x), unpack(expected), terms, np.empty(1000), np.empty(1000)
            )
            dx, got = plan.apply(x, shifted, initial)
            current = (dx.data.ptr, got.data.ptr)
            if pointers is None:
                pointers = current
            assert current == pointers
            np.testing.assert_allclose(
                cp.asnumpy(got), expected, atol=2e-13, rtol=2e-13
            )

    from pyqed.qchem.mcscf.pt2_device import ActionWorkspace

    # Isolate live array bytes from the process-wide cached allocator blocks.
    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        work = ActionWorkspace(100000)
        source = np.arange(work.size, dtype=float)
        x, y = work.load(source, copy_output=True)
        reserved = pool.used_bytes()
        assert 16 * work.size <= reserved <= 16 * work.size + 1024
        for value in (source[::-1].copy(), source):
            dx, dy = work.load(value, copy_output=True)
            assert dx is x and dy is y
            np.testing.assert_array_equal(cp.asnumpy(dx), value)
            np.testing.assert_array_equal(cp.asnumpy(dy), value)
            assert pool.used_bytes() == reserved
        with pytest.raises(ValueError, match="size changed"):
            work.load(source[:-1])


def test_gpu_integral_resident_and_streamed_xms(monkeypatch):
    mc = singlet_reference()
    options = dict(
        roots=(0, 1),
        use_cholesky=True,
        ic_basis_backend="direct",
        direct_build_backend="shared",
        ic_convention="molcas",
        fock_contraction="rdm",
        imaginary_shift=0.25,
        eliminate_external_doubles=True,
        direct_workers=1,
    )
    reference = XMSCASPT2(mc, **options)
    reference.run()
    cp = pytest.importorskip("cupy")
    from pyqed.qchem.mcscf.perturber_templates import _ExternalDoubles
    import copy

    original_apply = _ExternalDoubles.apply
    checked = []

    def audited_apply(self, pattern, holes, tile, x, result, rhs, shifted):
        if self.xp is np:
            return original_apply(self, pattern, holes, tile, x, result, rhs, shifted)
        cpu = copy.copy(self)
        cpu.xp = np
        cpu.fock = cp.asnumpy(self.fock)
        cpu.edges = {
            p: [(s, h, v, cp.asnumpy(b)) for s, h, v, b in edges]
            for p, edges in self.edges.items()
        }
        output = {p: cp.asnumpy(v) for p, v in result.items()}
        state = None if x is None else {p: cp.asnumpy(v) for p, v in x.items()}
        expected = original_apply(
            cpu,
            pattern,
            holes,
            tile,
            state,
            output,
            cp.asnumpy(rhs),
            cp.asnumpy(shifted),
        )
        got = original_apply(self, pattern, holes, tile, x, result, rhs, shifted)
        for a, b in zip(got, expected):
            np.testing.assert_allclose(cp.asnumpy(a), b, atol=1e-11, rtol=1e-11)
        for p in result:
            np.testing.assert_allclose(
                cp.asnumpy(result[p]), output[p], atol=1e-11, rtol=1e-11
            )
        checked.append(1)
        return got

    monkeypatch.setattr(_ExternalDoubles, "apply", audited_apply)
    from pyqed.qchem.mcscf.pt2_device import DoublesDevice

    launch = DoublesDevice._launch_pair
    from pyqed.qchem.mcscf.pt2_device import FockDevice

    fock_workspaces = []
    fock_init = FockDevice.__init__
    doubles_init = DoublesDevice.__init__

    def audited_fock_init(self, *args, **kwargs):
        fock_init(self, *args, **kwargs)
        fock_workspaces.append(self.workspace)

    def audited_doubles_init(self, *args, **kwargs):
        doubles_init(self, *args, **kwargs)
        if kwargs.get("workspace") is not None:
            assert self.workspace is fock_workspaces[-1]

    monkeypatch.setattr(FockDevice, "__init__", audited_fock_init)
    monkeypatch.setattr(DoublesDevice, "__init__", audited_doubles_init)

    def audited_launch(
        self, pair, x, y, integrals, projections, diagnostics, nbra, phase
    ):
        value = launch(
            self, pair, x, y, integrals, projections, diagnostics, nbra, phase
        )
        d = self.reference
        holes = tuple(cp.asnumpy(self.schur.data[0][pair]) + d.frozen_core)
        state = None if phase == 1 else self.unpack(cp.asnumpy(x))
        output = self.unpack(np.zeros(x.size))
        observed = cp.asnumpy(diagnostics)
        for pattern, h, tile, _, shifted, raw in d.tiles(self.host_coefficients):
            if h != holes:
                continue
            rhs = d.templates[pattern].project_rhs(raw)
            amp, applied = original_apply(
                d, pattern, h, tile, state, output, rhs, shifted
            )
            a, b = tile[2]
            index = (a - d.nocc) * d.nvirt + b - d.nocc
            np.testing.assert_allclose(
                observed[6 + nbra : 6 + nbra + amp.shape[1], index].T,
                amp,
                atol=1e-11,
                rtol=1e-11,
            )
            np.testing.assert_allclose(
                observed[8 + nbra : 8 + nbra + amp.shape[1], index].T,
                applied,
                atol=1e-11,
                rtol=1e-11,
            )
        checked.append(1)
        return value

    monkeypatch.setattr(DoublesDevice, "_launch_pair", audited_launch)
    from pyqed.qchem.mcscf.pt2_device import RetainedRHSDevice

    batches = RetainedRHSDevice.batches

    def audited_batches(self, template, groups):
        reference_batches = iter(template.rhs_batches(groups, self.host_coefficients))
        for rows, raw in batches(self, template, groups):
            expected_rows, expected = next(reference_batches)
            assert rows == expected_rows
            np.testing.assert_allclose(
                cp.asnumpy(raw), expected, atol=1e-12, rtol=1e-12
            )
            checked.append(1)
            yield rows, raw

    monkeypatch.setattr(RetainedRHSDevice, "batches", audited_batches)
    for memory, fb, db in [
        (32.0, "cpu", "cpu"),
        (0.001, "cpu", "cpu"),
        (32.0, "gpu", "cpu"),
        (32.0, "cpu", "gpu"),
        (32.0, "gpu", "gpu"),
    ]:
        candidate = XMSCASPT2(
            mc,
            schur_backend="gpu",
            integral_backend="gpu",
            integral_memory_mb=memory,
            fock_backend=fb,
            doubles_backend=db,
            rhs_backend=db,
            **options,
        )
        candidate.run()
        np.testing.assert_allclose(
            candidate.effective_hamiltonian,
            reference.effective_hamiltonian,
            atol=1e-10,
            rtol=0.0,
        )
        for root in candidate.state_specific:
            assert root.work_estimate["regularized_relative_residual"] < 1e-9
            assert root.work_estimate["integral_device_bytes"] <= memory * 2**20
            assert root.timings["krylov_s"] <= root.timings["solve_s"]

    assert checked
