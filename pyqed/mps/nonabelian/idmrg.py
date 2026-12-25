"""Infinite-system warm-up in charge × SU(2) reduced block bases.

Adaptation of White, Phys. Rev. B 48, 10345 (1993),
https://doi.org/10.1103/PhysRevB.48.10345: insert two central sites, optimize
the superblock, and retain Schmidt multiplets for both enlarged blocks.
This grows finite superblocks; it is not a uniform-MPS
fixed-point solver and makes no thermodynamic-limit convergence claim.
"""
import numpy as np
from numbers import Integral
from time import perf_counter

from pyqed.symmetry import IrrepTensor
from .contraction import merge_mps_sites, mps_site_from_packed
from .decompose import svd_two_site
from .environment import BlockSparseEnvironmentChain, contract_chain_expectation
from .solver import solve_local_two_site, pack_two_site_state
from .states import FullyReducedSpatialOrbitalSite, spatial_target_sector, _fuse_spatial_sectors
from .sweep import _identity_mpo_factors_for_sites_and_mpo


def _site_tensor(tensor):
    # A growth step changes the neighboring site, so its previous two-site
    # fusion-layout annotations must not be reused at the new interface.
    return IrrepTensor({key: value.copy() for key, value in tensor.data.items()},
                      [list(q) for q in tensor.qns], list(tensor.dirs),
                      metadata={"physical_basis": "fully_reduced_su2"})


def _shift_charge(tensor, offset):
    def shift(q):
        return spatial_target_sector(q.charge + offset, q.irrep.two_j)
    return IrrepTensor(
        {(shift(l), p, shift(r)): a.copy() for (l, p, r), a in tensor.data.items()},
        [[shift(q) for q in tensor.qns[0]], list(tensor.qns[1]),
         [shift(q) for q in tensor.qns[2]]], tensor.dirs,
        metadata={"physical_basis": "fully_reduced_su2"})


def _center_pair(left, right):
    """Expose every allowed fusion path between the retained block bases."""
    physical = list(FullyReducedSpatialOrbitalSite().qn)
    middle = sorted({m for l in left for p in physical
                     for m in _fuse_spatial_sectors(l, p)
                     if any(r in _fuse_spatial_sectors(m, q)
                            for q in physical for r in right)})
    pair = []
    for ls, rs in ((left, middle), (middle, right)):
        data = {(l, p, r): np.ones((ls.count(l), 1, rs.count(r)))
                for l in sorted(set(ls)) for p in physical for r in sorted(set(rs))
                if r in _fuse_spatial_sectors(l, p)}
        pair.append(IrrepTensor(data, [list(ls), physical, list(rs)], [-1, 1, 1],
                               metadata={"physical_basis": "fully_reduced_su2"}))
    return pair


def _right_isometry(tensor, singular_values):
    data = {}
    for (l, p, r), block in tensor.data.items():
        values = np.asarray(singular_values[l])
        if np.any(values <= 0):
            raise RuntimeError("An iDMRG block retained a null Schmidt vector.")
        data[l, p, r] = block / values[:, None, None]
    return IrrepTensor(data, [list(q) for q in tensor.qns], list(tensor.dirs),
                      metadata={"physical_basis": "fully_reduced_su2"})


def _reference_step(sites, mpo, bond, settings):
    identity = _identity_mpo_factors_for_sites_and_mpo(sites, mpo)
    merged = merge_mps_sites(*sites[bond:bond+2])
    h = BlockSparseEnvironmentChain.build(sites, mpo, target_bond=bond).bond_operator(bond, merged)
    norm = BlockSparseEnvironmentChain.build(sites, identity, target_bond=bond).bond_operator(bond, merged)
    optimized, info = solve_local_two_site(
        merged, h, norm_operator=norm, couple_physical=False,
        tol=1e-10, tol_residual=settings["residual_tol"],
        itermax=settings["itermax"], max_space=settings["max_space"])
    a, b, singular, discarded, kept = svd_two_site(
        optimized, absorb="right", max_bond=settings["max_bond"],
        max_bond_mode=settings["max_bond_mode"], cutoff=settings["cutoff"])
    a, b = map(_site_tensor, (a, b))
    v = _right_isometry(b, {q: np.diag(s) for q, s in singular.items()})
    vector, _ = pack_two_site_state(merge_mps_sites(a, b), layout=h.basis)
    norm_action = norm.packed_matvec or norm.aux_packed_matvec
    h_action = h.packed_matvec or h.aux_packed_matvec
    metric = float(np.vdot(vector, norm_action(vector)).real)
    energy = float((np.vdot(vector, h_action(vector)) / metric).real)
    return a, b, v, dict(energy=energy, local_energy=float(info["energy"]),
                        residual=float(info["residual"]), converged=bool(info["davidson_converged"]),
                        trunc_err=float(discarded), kept=int(kept), norm=metric)


def _direct_step(sites, mpo, bond, settings):
    owner = getattr(mpo[0], "normal_complementary_owner", None)
    if owner is None or not hasattr(owner, "prepare_infinite_system_bond"):
        raise RuntimeError("Direct iDMRG requires the updated SU(2) moving-environment kernel.")
    owner.install_mps(sites)
    try:
        owner.prepare_infinite_system_bond(bond)
        info = owner.solve_active_bond_canonical(
            prepare_owned=True, left_boundary_bond=bond, right_boundary_bond=bond+1,
            dual_right_basis=True, davidson_tolerance=settings["residual_tol"],
            max_iterations=settings["itermax"], max_space=settings["max_space"],
            accept_unconverged=False)
        if not info["compatible"] or not info["accepted"]:
            raise RuntimeError("The direct iDMRG center problem was not accepted.")
        split = owner.split_active_bond_solution(
            cutoff=settings["cutoff"], max_bond=settings["max_bond"],
            max_bond_mode=settings["max_bond_mode"], install_and_stage=False)
        topology = split["bond_labels"], split["bond_dims"]
        a = _site_tensor(mps_site_from_packed(sites[bond], split["left"], right_bond=topology))
        b = _site_tensor(mps_site_from_packed(sites[bond+1], split["right"], left_bond=topology))
        offsets = split["singular_offsets"]
        singular = {spatial_target_sector(int(q[0]), int(q[1])):
                    split["singular_values"][offsets[i]:offsets[i+1]]
                    for i, q in enumerate(split["bond_labels"])}
        v = _right_isometry(b, singular)
        owner.install_split_site(bond, a)
        owner.install_split_site(bond+1, b)
        energy, metric = owner.active_pair_expectation()
    finally:
        owner.abort_half_sweep()
    return a, b, v, dict(energy=energy, local_energy=float(info["energy"]),
                        residual=float(info["residual_norm"]), converged=bool(info["converged"]),
                        trunc_err=float(split["truncation_error"]),
                        kept=int(np.sum(split["bond_dims"])), norm=metric)


def _cuda_step(sites, mpo, bond, settings):
    """Contract both fixed blocks, solve the center and split it on CUDA."""
    import cupy as cp
    import cupyx
    from pyqed.tensor_execution import current_execution
    from .resident_sweep import _lowest
    from .spin_sweep import SpinSweep
    from .sweep_control import SweepControl

    ctx = current_execution()
    with cp.cuda.Device(ctx.device_id), cupyx.errstate(linalg="raise"):
        sweep = SpinSweep(mpo[0].normal_complementary_owner, sites, cp,
                          settings["max_bond"], SweepControl(1, max_bond_mode=settings["max_bond_mode"]),
                          settings["cutoff"], False)
        sweep.pack_boundaries = True
        h, n = sweep._edge()
        for i in range(bond):
            h, n = sweep._advance(i, h, n, "lr")
        rh, rn = sweep._edge(True)
        for i in range(len(sites)-1, bond+1, -1):
            rh, rn = sweep._advance(i, rh, rn, "rl")
        apply, diagonal, guess, unpack, layouts = sweep.pair_problem(bond, h, rh, n, rn)
        local, vector, info = _lowest(cp, apply, diagonal, guess, settings["residual_tol"],
                                     max_space=settings["max_space"], maxiter=settings["itermax"])
        singular = {}
        discarded = sweep.split(bond, "lr", unpack(vector), layouts, singular_values=singular)
        for i in range(bond, len(sites)):
            h, n = sweep._advance(i, h, n, "lr")
        norm = next(iter(n.values())).item().real
        energy = next(iter(h.values()))[0, 0, 0].item().real / norm
        a, b = sweep.export(bond+1).tensors[bond:bond+2]
        values = {spatial_target_sector(q.charge[0], q.charge[1]): s.get()
                  for q, s in singular.items()}
        ctx.operations["cuda_growth_centers"] += 1
        return a, b, _right_isometry(b, values), dict(
            energy=energy, local_energy=local, residual=info["residual_norm"],
            converged=info["converged"], trunc_err=discarded, kept=sum(map(len, values.values())),
            norm=norm)


def _unique_step(sites, mpo, bond):
    # Vacuum and full occupancy each span one singlet: no eigensolve or SVD.
    a, b = sites[bond:bond+2]
    energy = float(contract_chain_expectation(sites, mpo).real)
    return a, b, b.copy(), dict(energy=energy, local_energy=energy, residual=0.,
                              converged=True, trunc_err=0., kept=1, norm=1.)


def infinite_system_warmup(nsites, mpo_builder, *, nelec=None, max_bond=30,
                          max_bond_mode="reduced", cutoff=1e-10,
                          residual_tol=1e-7, itermax=500, max_space=96,
                          contractions="direct", on_growth=None):
    """Grow a fixed-particle-number singlet by two-site infinite-system DMRG.

    ``mpo_builder(indices, sites)`` supplies the reduced Hamiltonian induced
    on ordered target-chain indices. At length 2k those indices are 0..2k-1.
    Insertion translates the retained right block two sites to the right.
    Existing block isometries stay fixed during each
    superblock solve; only the two inserted center sites are optimized.
    Schmidt truncation enlarges both retained blocks. Reduced recursive
    Hamiltonian and norm contractions include every currently present bond.

    Follows White, PRB 48, 10345 (1993), doi:10.1103/PhysRevB.48.10345,
    adapted to inhomogeneous/long-range finite target Hamiltonians. No finite
    sweeps or uniform fixed-point test are performed here. For a 2D snake
    embedding, intermediate superblocks can contain incomplete rows; their
    operators are rebuilt for that geometry. Finite sweeps are needed afterward.
    ``nelec`` defaults to half filling. At each length choose the nearest even
    electron count to the requested density, keeping at least one electron
    pair and one hole pair for nonempty, nonfull targets. This avoids freezing
    the earliest blocks into vacuum/full states. The final count is exact.
    Only even site counts and even-electron singlets are supported.
    ``contractions='direct'`` uses the compiled reduced center solver and SVD;
    In a CUDA execution context the direct path uses device contractions,
    Davidson iteration and Schmidt SVD at each nontrivial center. Reduced
    site blocks are staged on the host between superblocks; the changing
    geometry requires new operator schedules.
    ``'reference'`` uses independent reduced MPO actions for validation.
    ``on_growth(sites, record)`` can checkpoint each completed superblock;
    it must not modify the supplied tensors.
    """
    if not isinstance(nsites, Integral) or nsites < 2 or nsites % 2:
        raise ValueError("Infinite-system warm-up requires a positive even site count.")
    nelec = nsites if nelec is None else nelec
    if not isinstance(nelec, Integral) or nelec % 2 or not 0 <= nelec <= 2*nsites:
        raise ValueError("nelec must be an even integer within the lattice capacity.")
    if max_bond < 1:
        raise ValueError("max_bond must be positive.")
    if contractions not in {"direct", "reference"}:
        raise ValueError("contractions must be 'direct' or 'reference'.")
    settings = dict(max_bond=max_bond, max_bond_mode=max_bond_mode, cutoff=cutoff,
                    residual_tol=residual_tol, itermax=itermax, max_space=max_space)
    step = _direct_step if contractions == "direct" else _reference_step
    from pyqed.tensor_execution import cuda_active
    if contractions == "direct" and cuda_active():
        step = _cuda_step
    started = perf_counter()
    left, right, history, previous_nelec = [], [], [], 0
    for length in range(2, nsites + 1, 2):
        k = length // 2
        indices = list(range(length))
        count = 2*((nelec*length + nsites)//(2*nsites))
        if 0 < nelec < 2*nsites:
            count = min(2*length-2, nelec, max(2, count, nelec-2*(nsites-length)))
        added = count - previous_nelec
        if added not in (0, 2, 4):
            raise RuntimeError("Invalid iDMRG particle-number growth schedule.")
        right = [_shift_charge(t, added) for t in right]
        pair = _center_pair(left[-1].qns[2] if left else [spatial_target_sector(0)],
                            right[0].qns[0] if right else [spatial_target_sector(count)])
        sites = left + pair + right
        mpo = mpo_builder(indices, sites)
        a, b, v, info = (_unique_step(sites, mpo, k-1) if count in (0, 2*length)
                         else step(sites, mpo, k-1, settings))
        if not info["converged"] or info["residual"] > residual_tol:
            raise RuntimeError(f"iDMRG local solve failed at {length} sites: {info['residual']}")
        state = left + [a, b] + right
        if not np.isfinite(info["norm"]) or info["norm"] <= 0 or not np.isfinite(info["energy"]):
            raise RuntimeError(f"Invalid iDMRG state at {length} sites.")
        history.append(dict(length=length, nelec=count, added_nelec=added,
                            indices=indices, **info))
        if on_growth is not None:
            on_growth(state, dict(history[-1]))
        left, right = left + [a], [v] + right
        previous_nelec = count
    return {"sites": state, "history": history, "energy": history[-1]["energy"],
            "algorithm": "infinite_system_dmrg", "target_nelec": nelec,
            "contractions": contractions, "total_s": perf_counter()-started}
