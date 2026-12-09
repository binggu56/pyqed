"""Resident SU(2) sweeps over the compiled molecular integral owner.

One orbital per shell gives the spin-only NC schedule. Virtual XOR labels and
spin multiplicities map bijectively to product-group irreps. The original
orbital order, initial MPS and spin-sector truncation budget are retained.
"""

from time import perf_counter

import numpy as np

from pyqed.mps.su2 import SpinChargeSector, SU2Irrep
from pyqed.symmetry import Irrep, IrrepTensor, Leg, PointGroupSymmetry
from . import _su2_kernel as kernels
from .fusion import TensorFusionMap
from .linalg import select_kept_singular_values
from .mps import MPS
from .multiplet_operator import dimension
from .multiplet_sites import OrbitalMultipletSite
from .nc_multiplet import NCMultipletDMRG
from .nc_spatial_environment import SpatialNCEnvironment
from .resident_sweep import ResidentSweep


def _orbital_labels(codes):
    group = "D2h" if any(codes) else "C1"
    symmetry = PointGroupSymmetry(group)
    labels = {0: symmetry.identity}
    for code in sorted(set(codes)):
        if code in labels:
            continue
        label = next((q for q in symmetry.group.irrep_names if q not in labels.values()), None)
        if label is None:
            raise ValueError("Molecular orbital XOR labels exceed three independent generators.")
        labels.update({k ^ code: symmetry.fuse(q, label)[0] for k, q in labels.items()})
    return group, labels


class SpinSweep(ResidentSweep):
    def __init__(self, owner, sites, xp, max_bond, control, cutoff, retain):
        codes = [next(q.point_group for q in t.qns[1] if q.charge == 1) for t in sites]
        group, labels = _orbital_labels(codes)
        self.codes = {label: code for code, label in labels.items()}

        def irrep(q):
            return Irrep((q.charge, q.two_j, labels[q.point_group]))

        src = NCMultipletDMRG()
        src.sites = [OrbitalMultipletSite(group, labels[code]) for code in codes]
        src.nsites = len(sites)
        src.fusion_maps, src.vectors = [], []
        for t, site in zip(sites, src.sites):
            legs = [
                Leg({irrep(q): m for q, m in t.legs[axis].dims.items()}, symmetry=site.symmetry)
                for axis in (0, 2)
            ]
            fusion = TensorFusionMap(legs[0], site.leg, legs[1])
            vector = np.zeros(fusion.parameter_count, dtype=complex)
            for keys, block in t.data.items():
                span, shape = fusion.blocks[tuple(map(irrep, keys))]
                if block.shape != shape:
                    raise ValueError("The CUDA SU(2) owner requires multiplicity-only site blocks.")
                vector[span] = block.ravel()
            src.fusion_maps.append(fusion)
            src.vectors.append(vector)
        src.bond_legs = [f.legs[0] for f in src.fusion_maps] + [src.fusion_maps[-1].legs[2]]
        src.nc = SpatialNCEnvironment.from_owner(
            owner, src.sites, [leg for f in src.fusion_maps for leg in f.legs]
        )
        src._initialize_identity()
        src.D, src.ecore, src.energy = max_bond, 0.0, 0.0
        src._previous, src.diagnostics = [], control.diagnostics()
        super().__init__(src, xp)
        self.cutoff = cutoff
        self.control = control
        self.retain = retain
        self.target = sites[-1].qns[-1][0]
        self.noise = 0.0

    def import_blocks(self, site):
        labels = {v: k for k, v in self.codes.items()}
        return {
            tuple(Irrep((q.charge, q.two_j, labels[q.point_group])) for q in keys): self.xp.asarray(
                v, dtype=complex
            )
            for keys, v in site.data.items()
        }

    def pair_problem(self, *args):
        apply, diagonal, guess, unpack, layouts = super().pair_problem(*args)
        if self.noise:
            offset = 0
            for rows, cols in layouts.values():
                size = sum(s.stop - s.start for s, _ in rows.values()) * sum(
                    s.stop - s.start for s, _ in cols.values()
                )
                view = guess[offset : offset + size]
                if not self.xp.any(view):
                    view[:] = self.noise * self.random.standard_normal(size)
                offset += size
        return apply, diagonal, guess, unpack, layouts

    def kept_ranks(self, factors):
        items, topology = [], []
        spectra = [s for _, s, _, _ in factors.values()]
        if self.xp is not np and spectra:
            ends = np.cumsum([s.size for s in spectra])
            values = self.xp.concatenate(spectra).get()
            spectra = np.split(values, ends[:-1])
        for q, values in zip(factors, spectra):
            weight = dimension(self.sym, q)
            entries = [(float(v), q, i, weight) for i, v in enumerate(values)]
            items.extend(item for item in entries if item[0] > self.cutoff)
            if self.retain and entries:
                topology.append(entries[0])
        items.sort(reverse=True, key=lambda item: item[3] * item[0] ** 2)
        mode, budget = self.control.max_bond_mode, self.D
        selected = select_kept_singular_values(items, budget, mode=mode)
        if topology:
            topology.sort(reverse=True, key=lambda item: item[3] * item[0] ** 2)
            if mode == "per_sector":
                selected = list(dict.fromkeys(topology + selected))
            else:
                required = select_kept_singular_values(topology, budget, mode=mode)
                used = sum(item[3] if mode == "states" else 1 for item in required)
                extra = [item for item in items if item not in required]
                selected = required + (
                    select_kept_singular_values(
                        extra, None if budget is None else budget - used, mode=mode
                    )
                    if budget is None or used < budget
                    else []
                )
        if not selected:
            raise ValueError("All SU(2) singular values were truncated.")
        ranks = {}
        for _, q, idx, _ in selected:
            ranks[q] = max(ranks.get(q, 0), idx + 1)
        return ranks

    def export(self, center, center_vector=None, *, keep_complex=False):
        def sector(key):
            n, j, label = key.charge
            return SpinChargeSector(n, SU2Irrep(j), point_group=self.codes[label])

        sites = []
        for i, (fusion, v) in enumerate(zip(self.fusion_maps, self.vectors)):
            if i == center and center_vector is not None:
                v = center_vector
            values = self.xp.asnumpy(v) if self.xp is not np else v
            blocks = {
                tuple(map(sector, key)): (b if keep_complex else np.real_if_close(b)).copy()
                for key, b in fusion.unpack(values).items()
            }
            legs = [
                [sector(q) for q in leg.sectors for _ in range(leg.dims[q])] for leg in fusion.legs
            ]
            sites.append(
                IrrepTensor(
                    blocks, legs, [-1, 1, 1], metadata={"physical_basis": "fully_reduced_su2"}
                )
            )
        return MPS(sites, center=center, target_sector=self.target)

    def canonicalize(self, direction):
        if direction == "lr":
            for i in range(self.nsites - 1, 0, -1):
                self.move_center(i, "rl")
        else:
            for i in range(self.nsites - 1):
                self.move_center(i, "lr")

    def half(self, direction, fixed, options):
        records = []
        tol = options.get("tol_residual") or np.sqrt(options.get("tol", 1e-10))
        self.solve_options = dict(
            max_space=options.get("max_space") or 48,
            maxiter=options.get("itermax"),
            workspace_budget_bytes=options.get("workspace_budget_bytes"),
            accept_unconverged=options.get("allow_unconverged_roots", False),
        )
        if self.control.algorithm == "two_site":
            fixed, h, n = kernels.spatial_nc_pair_pass(
                self, direction, fixed, records, tol, type(self).optimize_pair
            )
        else:
            fixed, h, n = kernels.spatial_nc_site_pass(
                self,
                direction,
                fixed,
                records,
                options.get("lindep", 1e-12),
                tol,
                type(self).optimize_site,
                type(self).move_center,
                type(self).expand_bond,
                type(self).truncate_bond,
            )
        norm = next(iter(n.values())).item().real
        if norm <= 0:
            raise ArithmeticError("Zero norm in SU(2) CUDA sweep.")
        center = self.nsites - 1 if direction == "lr" else 0
        self.vectors[center] /= np.sqrt(norm)
        energy = (next(iter(h.values()))[0, int(direction == "rl"), 0].item() / norm).real
        updates = [
            dict(
                bond=r["site"],
                trunc_err=r.get("discarded_weight", 0.0),
                local_objective=dict(r, residual=r["residual_norm"], metric=r["residual_norm"]),
            )
            for r in records
        ]
        return (
            fixed,
            center,
            dict(
                direction=direction,
                energy=energy,
                updates=updates,
                backend="cuda",
                su2_kernel_backend_actual="cuda",
                local_solver_kwargs=options,
            ),
        )


def run_spin_sweeps(
    owner,
    sites,
    control,
    xp,
    *,
    start_direction,
    alternate,
    max_bond,
    cutoff,
    retain_sector_topology,
    local_solver_kwargs,
    local_solver_schedule,
    measure,
    converge_on_full_sweeps,
    cbe_expansion,
    cbe_preselection,
    verbose,
    on_pass=None,
    on_pass_every=1,
    initial_root_sites=None,
    mixer_zero_block_noise_scale=0.0,
    mixer_nsweeps=1,
    mixer_zero_block_noise_seed=None,
):
    from .sweep import (
        _resolve_local_solver_schedule,
        _default_sweep_measure,
        _state_average_weights,
        _state_average_energy_delta,
        _summarize_objectives,
        _infer_converged_from_objectives,
    )
    from .multiroot import MultiRootMPS

    options = local_solver_kwargs or {}
    nroots = int(options.get("nstates", len(initial_root_sites) if initial_root_sites else 1))
    if nroots > 1 and control.algorithm != "two_site":
        raise ValueError("State-averaged spin sweeps require the two-site algorithm.")
    cls = SpinSweep if nroots == 1 else StateAveragedSpinSweep
    sweep = cls(owner, sites, xp, max_bond, control, cutoff, retain_sector_topology)
    if mixer_zero_block_noise_scale:
        sweep.random = xp.random.default_rng(mixer_zero_block_noise_seed)
    direction = start_direction
    sweep.canonicalize(direction)
    sweep._cbe_expansion = cbe_expansion if control.algorithm == "one_site_cbe" else 0
    sweep._cbe_preselection = cbe_preselection
    if nroots > 1:
        sweep.weights = _state_average_weights(options, nroots)
        sweep.center = 0 if direction == "lr" else sweep.nsites - 1
        sweep.centers = []
        if initial_root_sites:
            sweep.previous = [[sweep.import_blocks(t) for t in root] for root in initial_root_sites]
            sweep.centers = [r.conj() for r in sweep.overlap_rows(sweep.center)]
            sweep.previous = []
    history, fixed = [], None
    best, best_vectors = np.inf, None
    for step in control.steps:
        options = dict(local_solver_kwargs or {})
        options.update(
            _resolve_local_solver_schedule(
                local_solver_schedule, sweep_idx=step, direction=direction, history=history
            )
        )
        sweep.noise = mixer_zero_block_noise_scale if step < mixer_nsweeps else 0.0
        pass_start = perf_counter()
        fixed, center, row = sweep.half(direction, fixed, options)
        row["seconds"] = perf_counter() - pass_start
        metric = (measure or _default_sweep_measure)(row)
        prior = next(
            (
                r
                for r in reversed(history)
                if not converge_on_full_sweeps or direction == r["direction"]
            ),
            None,
        )
        for key, value in _summarize_objectives(row["updates"]).items():
            row.setdefault(key, value)
        delta = None if prior is None else _state_average_energy_delta(prior, row)
        row.update(metric=metric, sweep=step)
        done = control.finish(
            row,
            step=step + 1,
            metric=None if nroots > 1 else metric,
            energy_delta=delta,
            boundary=delta is not None
            and (not converge_on_full_sweeps or direction != start_direction),
            local_converged=all(r["local_objective"]["converged"] for r in row["updates"]),
        )
        history.append(row)
        if on_pass is not None and (step + 1) % on_pass_every == 0:
            on_pass(sweep.export(center).tensors, row)
        if verbose:
            print(f"SU(2) CUDA half sweep {step + 1} {direction}  {row['energy']:.12f}", flush=True)
        if nroots > 1 or row["energy"] < best:
            best = row["energy"]
            best_vectors = list(sweep.vectors), list(sweep.fusion_maps), center
        if done:
            break
        if alternate:
            direction = "rl" if direction == "lr" else "lr"
        else:
            fixed = None
            sweep.canonicalize(direction)
            if nroots > 1:
                sweep.centers = []
    if control.tolerance is None:
        done = _infer_converged_from_objectives(history)
    sweep.vectors, sweep.fusion_maps, center = best_vectors
    mps = sweep.export(center)
    roots = None if nroots == 1 else [mps] + [sweep.export(center, v) for v in sweep.centers[1:]]
    root_sites = None if roots is None else [state.tensors for state in roots]
    multi = (
        None
        if roots is None
        else MultiRootMPS.from_root_sites(
            root_sites, weights=sweep.weights, center=center, target_sector=sweep.target
        )
    )
    return dict(
        sites=mps.tensors,
        mps=mps,
        history=history,
        ncompleted=len(history),
        best_energy=best,
        state_energies=history[-1].get("state_energies"),
        root_mps=roots,
        multiroot_mps=multi,
        root_sites=root_sites,
        root_center_tensor=None,
        last_direction=history[-1]["direction"],
        converged=done,
        moving_environment_stats=None,
        diagnostics=dict(control.diagnostics(), device_resident_sweeps=True),
    )


def _lowest_roots(xp, apply, diagonal, guesses, nroots, tol, options):
    """Block Davidson on the device, retaining orthogonal Ritz vectors on restart."""
    n = diagonal.size
    if n < nroots:
        raise ValueError("The bond space is smaller than the number of target states.")
    capacity = min(n, max(2 * nroots, options.get("max_space") or 48))
    budget = options.get("workspace_budget_bytes")
    if budget is not None:
        capacity = min(capacity, max(0, int(budget) // (3 * n * 16)))
        if capacity < min(2 * nroots, n):
            raise MemoryError("Insufficient SU(2) block Davidson workspace.")
    basis, images = (xp.empty((n, capacity), complex) for _ in range(2))
    count = calls = 0

    # Independent starting columns prevent coincident warm guesses from
    # collapsing two roots onto a single vector.
    def append(column):
        nonlocal count, calls
        v = basis[:, :count]
        column = column.copy()
        for _ in range(2):
            column -= v @ (v.conj().T @ column)
        norm = xp.linalg.norm(column).item()
        if norm < 1e-14:
            return
        column /= norm
        basis[:, count], images[:, count] = column, apply(column)
        count += 1
        calls += 1

    for g in guesses[:nroots]:
        append(g)
    order = xp.argsort(diagonal.real)
    for i in range(n):
        if count >= nroots:
            break
        trial = xp.zeros(n, complex)
        trial[order[i]] = 1.0
        append(trial)
    for iteration in range(1, int(options.get("itermax") or 300) + 1):
        v, hv = basis[:, :count], images[:, :count]
        reduced = v.conj().T @ hv
        e, u = xp.linalg.eigh((reduced + reduced.conj().T) * 0.5)
        e, u = e[:nroots], u[:, :nroots]
        roots, hroots = v @ u, hv @ u
        residuals = hroots - roots * e
        norms = xp.linalg.norm(residuals, axis=0)
        largest = norms.max().item()
        if largest <= tol:
            break
        if count + nroots > capacity:
            basis[:, :nroots], images[:, :nroots] = roots, hroots
            count = nroots
        before = count
        for j in range(nroots):
            if norms[j].item() <= tol:
                continue
            delta = e[j] - diagonal.real
            original = count
            append(residuals[:, j] / xp.where(abs(delta) > 1e-12, delta, 1.0))
            if count == original:
                append(residuals[:, j])
        if before == count:
            break
    if largest > tol and not options.get("allow_unconverged_roots", False):
        raise ArithmeticError(f"SU(2) block Davidson residual {largest:g} exceeds {tol:g}.")
    return (
        e,
        roots,
        dict(
            local_solver="block_davidson",
            residual_norm=largest,
            iterations=iteration,
            matvec_calls=calls,
            converged=largest <= tol,
            accepted=True,
        ),
    )


class StateAveragedSpinSweep(SpinSweep):
    def optimize_pair(self, bond, direction, left, right, nl, nr, tol):
        xp = self.xp
        apply, diagonal, guess, unpack, layouts = self.pair_problem(bond, left, right, nl, nr)
        nroots = len(self.weights)
        guesses = [guess]
        # All roots share the outer isometries and differ only at the center.
        if self.centers:
            originals = self.vectors[self.center]
            for center in self.centers[1:]:
                self.vectors[self.center] = center
                matrices, _, _, _ = kernels.multiplet_pair(self, bond, xp)
                weights = kernels.spatial_nc_pair_weights(self, matrices, layouts, nl, nr, xp)
                guesses.append(
                    xp.concatenate([(m * weights[q]).ravel() for q, m in matrices.items()])
                )
            self.vectors[self.center] = originals
        energies, roots, info = _lowest_roots(
            xp, apply, diagonal, guesses, nroots, tol, self.options
        )
        blocks = [unpack(roots[:, i]) for i in range(nroots)]
        factors = {}
        for q in layouts:
            matrices = [state[q] for state in blocks]
            metric = xp.empty(matrices[0].shape[1])
            for key, (span, _) in layouts[q][1].items():
                metric[span] = np.sqrt(dimension(self.sym, key[2]) / dimension(self.sym, q))
            joint = xp.concatenate(
                [np.sqrt(w) * m * metric for w, m in zip(self.weights, matrices)],
                axis=1 if direction == "lr" else 0,
            )
            u, s, vh = xp.linalg.svd(joint, full_matrices=False)
            factors[q] = u, s, vh, metric
        ranks = self.kept_ranks(factors)
        self.center = bond + 1 if direction == "lr" else bond
        self.centers = []
        discarded = sum(
            dimension(self.sym, q) * xp.sum(s[ranks.get(q, 0) :] ** 2)
            for q, (_, s, _, _) in factors.items()
        ).item()
        for state in blocks:
            left_values, right_values = {}, {}
            for q, (u, _, vh, metric) in factors.items():
                keep = ranks.get(q, 0)
                if direction == "lr":
                    basis = u[:, :keep]
                    left_values[q], right_values[q] = basis, basis.conj().T @ state[q]
                else:
                    r = vh[:keep]
                    left_values[q], right_values[q] = (state[q] * metric) @ r.conj().T, r / metric
            kernels.install_multiplet_pair(self, bond, layouts, left_values, right_values, xp)
            self.centers.append(self.vectors[self.center])
        self.vectors[self.center] = self.centers[0]
        return dict(
            info,
            site=bond,
            energy=energies[0].item(),
            parameters=guess.size,
            discarded_weight=discarded,
            state_energies=[e.item() for e in energies],
        )

    def half(self, direction, fixed, options):
        self.options = options
        fixed, center, row = super().half(direction, fixed, options)
        energy = [row["energy"]]
        for vector in self.centers[1:]:
            self.vectors[center] = vector
            parent = center if direction == "lr" else center + 1
            h, n = self._advance(center, fixed[0][parent], fixed[1][parent], direction)
            norm = next(iter(n.values())).item().real
            if norm <= 0:
                raise ArithmeticError("SU(2) truncation removed an entire target root.")
            energy.append((next(iter(h.values()))[0, int(direction == "rl"), 0].item() / norm).real)
            vector /= np.sqrt(norm)
        self.vectors[center] = self.centers[0]
        row.update(
            state_energies=energy,
            state_average_weights=self.weights.tolist(),
            state_average_energy=float(np.dot(self.weights, energy)),
        )
        return fixed, center, row


def run_cuda_spin_sweeps(
    owner,
    state,
    control,
    *,
    initial_root_sites,
    **kwargs,
):
    import cupy
    import cupyx
    from pyqed.tensor_execution import current_execution
    from .multiroot import MultiRootMPS

    execution = current_execution()
    if isinstance(state, MultiRootMPS):
        initial_root_sites = state.root_site_lists()
        sites = state.sites
    else:
        sites = state.tensors if isinstance(state, MPS) else state
    with cupy.cuda.Device(execution.device_id), cupyx.errstate(linalg="raise"):
        result = run_spin_sweeps(
            owner, sites, control, cupy, initial_root_sites=initial_root_sites, **kwargs
        )
    result["diagnostics"]["sweep_device"] = f"cuda:{execution.device_id}"
    execution.operations["resident_su2_half_sweeps"] += result["ncompleted"]
    return result
