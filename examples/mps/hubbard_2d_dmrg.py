#!/usr/bin/env python3
"""Reduced SU(2) two-site DMRG for a finite spinful Hubbard lattice.

Adaptation of White, Phys. Rev. Lett. 69, 2863 (1992),
https://doi.org/10.1103/PhysRevLett.69.2863, with SU(2) multiplet truncation
and normal/complementary operators. This is a finite-bond variational
calculation, not an exact reproduction or a convergence guarantee. Open or
periodic lattice bonds are mapped to an open MPS. D counts total multiplets by default, or multiplicities per sector with
``--max-bond-mode per_sector``;
one sweep here is one directional pass. The local norm is explicitly retained.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from pyqed.mps.nonabelian import (
    build_random_reduced_spatial_mps, merge_mps_sites, svd_two_site,
    spatial_target_sector,
)
from pyqed.mps.nonabelian.hubbard import (
    build_2d_hubbard_mpo, lattice_site_order, normalized_energy,
)
from pyqed.mps.nonabelian.sweep import (
    run_sweeps,
)



def calculate(lx=6, ly=6, *, D=30, nsweeps=1, hopping=1., onsite_u=4.,
              mu=0., ordering="snake", periodic_x=False, periodic_y=False,
              seed=7, bond_multiplicity=2, cutoff=1e-10, n_threads=None,
              itermax=500, max_space=96, residual_tol=1e-7, verbose=2,
              max_bond_mode="reduced", nelec=None, energy_tol=None, energy_only=False,
              initial_sites=None, initializer=None, on_growth=None, on_pass=None, on_pass_every=1):
    """Run metric-aware reduced sweeps and verify energy/local residuals.

    Two-site SU(2) adaptation of White, PRL 69, 2863 (1992),
    doi:10.1103/PhysRevLett.69.2863. Finite multiplet truncation and local
    residual tolerances do not guarantee convergence to the ground state.
    ``nelec`` selects an even-electron singlet (default half filling).
    ``energy_tol`` checks the total-energy change between full sweeps and,
    unless energy_only is selected, the discarded weight; it does not establish convergence in D or
    across total-spin sectors.

    Calculations default to infinite-system DMRG warm-up (White,
    PRB 48, 10345, 1993, doi:10.1103/PhysRevB.48.10345) at the requested
    even electron count. Pass ``initializer='random'``
    to request it explicitly, or ``initial_sites`` to reuse an optimized MPS.
    """
    started = time.perf_counter()
    nelec = lx * ly if nelec is None else int(nelec)
    if nelec % 2 or not 0 <= nelec <= 2 * lx * ly:
        raise ValueError("This singlet driver requires an even electron count within the lattice capacity.")
    growth = None
    initializer = initializer or "idmrg"
    if initializer not in {"idmrg", "random"}:
        raise ValueError("initializer must be 'idmrg' or 'random'.")
    if initial_sites is None and initializer == "idmrg":
        from pyqed.mps.nonabelian.idmrg import infinite_system_warmup
        order = lattice_site_order(lx, ly, ordering=ordering)
        def build_growth_mpo(indices, tensors):
            return build_2d_hubbard_mpo(
                tensors, lx, ly, hopping_t=hopping, onsite_u=onsite_u,
                chemical_potential=mu, periodic_x=periodic_x, periodic_y=periodic_y,
                n_threads=n_threads, active_sites=[order[i] for i in indices])
        growth = infinite_system_warmup(
            lx*ly, build_growth_mpo, nelec=nelec, max_bond=D, max_bond_mode=max_bond_mode,
            cutoff=cutoff, residual_tol=residual_tol, itermax=itermax, max_space=max_space,
            on_growth=on_growth)
        sites = growth["sites"]
    elif initial_sites is None:
        sites = build_random_reduced_spatial_mps(
            lx*ly, seed=seed, bond_multiplicity=bond_multiplicity,
            cap_multiplicity=True, target_sector=spatial_target_sector(nelec, 0))
    else:
        sites = list(initial_sites)
        if len(sites) != lx*ly or sites[-1].qns[2] != [spatial_target_sector(nelec, 0)]:
            raise ValueError("Initial MPS must match the lattice and singlet sector.")
    # Initial-state compression deliberately truncates; canonical gauge moves
    # alone must preserve a state and therefore reject this use of a bond cap.
    bounded_seed = False
    if initial_sites is not None and max_bond_mode in {"reduced", "states"}:
        bounded_seed = D is None or all(
            sum(dim * (q.irrep.dim if max_bond_mode == "states" else 1)
                for q, dim in site.legs[2].dims.items()) <= D for site in sites[:-1])
    for bond in (range(len(sites)-2, -1, -1) if growth is None and not bounded_seed else ()):
        left, right, _, _, _ = svd_two_site(
            merge_mps_sites(sites[bond], sites[bond+1]), max_bond=D,
            max_bond_mode=max_bond_mode, cutoff=cutoff, absorb="left")
        sites[bond:bond+2] = [left, right]
    seed_name = "supplied" if initial_sites is not None else initializer
    print(f"Initial MPS prepared with {seed_name} at the requested multiplet budget", flush=True)
    mpo = build_2d_hubbard_mpo(
        sites, lx, ly, hopping_t=hopping, onsite_u=onsite_u,
        chemical_potential=mu, ordering=ordering, periodic_x=periodic_x,
        periodic_y=periodic_y, n_threads=n_threads)
    owner = mpo[0].normal_complementary_owner
    initial_energy = (growth["energy"] if growth is not None else
                      normalized_energy(sites, mpo, moving_environment=owner)[0])
    initialization_sites = [s.copy() for s in sites] if growth is not None else None
    setup_s = time.perf_counter() - started
    print(f"Setup {setup_s:.3f} s; initial E/t={initial_energy/hopping:.12f}", flush=True)
    tick = time.perf_counter()
    result = dict(sites=sites, converged=True, history=[dict(
        energy=initial_energy, direction="exact_sector", updates=[],
        energy_source="unique_particle_sector")]) if nelec in (0, 2*lx*ly) else run_sweeps(
        sites, nsweeps=nsweeps, mpo_factors=mpo, max_bond=D,
        max_bond_mode=max_bond_mode, cutoff=cutoff, canonical_local_norm=False,
        prefer_reduced_local_operator=True, su2_moving_environment=owner,
        compute_final_expectation=True, reuse_untruncated_terminal_energy=True,
        on_pass=on_pass, on_pass_every=on_pass_every,
        conv_tol=energy_tol, converge_on_full_sweeps=True, converge_on_energy_only=energy_only,
        local_solver_kwargs=dict(itermax=itermax, max_space=max_space,
                                 tol=1e-10, tol_residual=residual_tol,
                                 couple_physical=False),
        profile=True, verbose=verbose)
    sweep_s = time.perf_counter() - tick
    tick = time.perf_counter()
    energy, norm = normalized_energy(result["sites"], mpo)
    updates = [u for h in result["history"] for u in h["updates"]]
    objectives = [u["local_objective"] for u in updates]
    max_residual = max((float(o["residual"]) for o in objectives), default=0.)
    failed = [i for i, o in enumerate(objectives)
              if not o.get("davidson_converged", o.get("converged", False))
              or float(o["residual"]) > residual_tol]
    sweep_energy = float(result["best_energy"] if result["history"][-1].get("backend") == "cuda"
                         else result["history"][-1]["energy"])
    verification = dict(energy=energy, norm=norm, sweep_energy=sweep_energy,
                        energy_difference=abs(energy-sweep_energy),
                        max_local_residual=max_residual, failed_local_solves=failed,
                        max_kept=max(len(s.qns[2]) for s in result["sites"][:-1]),
                        max_sector_multiplicity=max(
                            max(s.legs[2].dims.values(), default=0)
                            for s in result["sites"][:-1]))
    result.update(verification)
    result.update(setup_s=setup_s, sweep_s=sweep_s,
                  verification_s=time.perf_counter()-tick,
                  total_s=time.perf_counter()-started,
                  initial_energy=initial_energy, threading=owner.threading_info)
    result["target_nelec"] = nelec
    result["initializer"] = seed_name
    result["initialization_history"] = [] if growth is None else growth["history"]
    result["initialization_sites"] = initialization_sites
    result["initialization_s"] = 0. if growth is None else growth["total_s"]
    result["execution"] = {key: sum(bool(o.get(key, False)) for o in objectives)
                           for key in ("cpp_davidson", "direct_complementary_action_executor",
                                       "cpp_owned_half_sweep", "no_python_bond_callbacks")}
    result["execution"]["local_solves"] = len(objectives)
    result["validated"] = not failed and abs(energy-sweep_energy) < 1e-8
    return result


def save_results(result, output, parameters):
    """Save a restart state, scalar diagnostics, and reproducible figures."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / "state.pkl").open("wb") as stream:
        pickle.dump(result["sites"], stream)
    if result.get("initialization_sites") is not None:
        with (output / "initial_state.pkl").open("wb") as stream:
            pickle.dump(result["initialization_sites"], stream)
    history = []
    for entry in result["history"]:
        updates = []
        for u in entry["updates"]:
            o = u["local_objective"]
            updates.append(dict(bond=int(u["bond"]), energy=float(o["energy"]),
                residual=float(o["residual"]), converged=bool(o.get("converged", o.get("davidson_converged"))),
                iterations=int(o.get("iterations", o.get("davidson_iterations"))), kept=u.get("kept"),
                trunc_err=float(u["trunc_err"])))
        history.append(dict(direction=entry["direction"], energy=float(entry["energy"]),
                            energy_source=entry.get("energy_source"), updates=updates))
    summary = {k: result[k] for k in (
        "energy", "norm", "sweep_energy", "energy_difference", "initial_energy",
        "max_local_residual", "failed_local_solves", "max_kept", "max_sector_multiplicity", "validated",
        "setup_s", "sweep_s", "verification_s", "total_s", "threading", "converged")}
    summary.update(parameters=parameters, history=history)
    summary.update(target_nelec=result["target_nelec"], execution=result["execution"])
    summary.update(initializer=result["initializer"], initialization_history=result["initialization_history"])
    summary["initialization_s"] = result["initialization_s"]
    (output / "results.json").write_text(json.dumps(summary, indent=2))
    plot_results(output)
    return summary


def plot_results(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = json.loads((output / "results.json").read_text())
    rows = [u for h in data["history"] for u in h["updates"]]
    x = np.arange(1, len(rows)+1)
    fig, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
    axes[0].plot(x, [u["energy"] for u in rows], "o-", ms=3, label="Local objective")
    axes[0].axhline(data["energy"], ls="--", color="gray", label="Verified final energy")
    axes[0].set_ylabel("Energy"); axes[0].legend(fontsize=8)
    axes[1].semilogy(x, np.maximum([u["residual"] for u in rows], 1e-16), "o-", ms=3)
    axes[1].set_ylabel("Local residual")
    axes[2].plot(x, [u["trunc_err"] for u in rows], "o-", ms=3)
    axes[2].set(xlabel="Bond update", ylabel="Discarded weight")
    p = data["parameters"]
    fig.suptitle(f"{p['lx']}×{p['ly']} SU(2) Hubbard, U/t={p['onsite_u']/p['hopping']:g}, "
                 f"D={p['D']} ({p.get('max_bond_mode', 'reduced')})\nSweep {data['sweep_s']:.2f} s; "
                 f"validated={data['validated']}; fixed-D converged={data['converged']}")
    fig.tight_layout()
    fig.savefig(output / "hubbard_su2_energy_residuals.png", dpi=160)
    plt.close(fig)
    growth = data.get("initialization_history", [])
    if growth:
        fig, axes = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
        sizes = [h["length"] for h in growth]
        axes[0].plot(sizes, [h["energy"]/h["length"] for h in growth], "o-")
        axes[0].set_ylabel("Growth energy / site")
        axes[1].semilogy(sizes, np.maximum([h["residual"] for h in growth], 1e-16), "o-")
        axes[1].set(xlabel="Superblock sites", ylabel="Local residual")
        fig.suptitle("Hubbard SU(2) infinite-system warm-up")
        fig.tight_layout()
        fig.savefig(output / "hubbard_idmrg_initialization.png", dpi=160)
        plt.close(fig)


def append_singlet_row(strip, row):
    """Tensor product in snake order, with cumulative charges on virtual legs."""
    from pyqed.symmetry import IrrepTensor

    offset = strip[-1].qns[2][0].charge

    def shift(q):
        return spatial_target_sector(q.charge + offset, q.irrep.two_j)

    sites = list(strip)
    for tensor in row:
        left, physical, right = tensor.qns
        sites.append(IrrepTensor(
            data={(shift(l), p, shift(r)): v.copy() for (l, p, r), v in tensor.data.items()},
            qns=[[shift(l) for l in left], physical, [shift(r) for r in right]],
            dirs=tensor.dirs, metadata={"physical_basis": "fully_reduced_su2"}))
    return sites


def grow_rows(lx, ly, output, **params):
    """Finite-system warm-up by appending an optimized half-filled singlet row.

    Adapted from finite DMRG block growth (White, PRL 69, 2863, 1992,
    doi:10.1103/PhysRevLett.69.2863). This uses finite strips.
    The seed couples consecutive singly occupied sites into spin singlets.
    Two full sweeps relax each intermediate strip. All physical hoppings
    enter as soon as both endpoints are present.
    """
    from pyqed.mps.nonabelian.states import FullyReducedSpatialOrbitalSite
    from pyqed.symmetry import IrrepTensor

    if lx % 2 or params.get("nelec") not in (None, lx*ly) or params.get("periodic_y"):
        raise ValueError("Row growth requires an even width, half filling and open y.")
    physical = list(FullyReducedSpatialOrbitalSite().qn)
    sites = []
    for n in range(lx):
        left = spatial_target_sector(n, n % 2)
        right = spatial_target_sector(n+1, (n+1) % 2)
        sites.append(IrrepTensor(
            data={(left, physical[1], right): np.ones((1, 1, 1))},
            qns=[[left], physical, [right]], dirs=[-1, 1, 1],
            metadata={"physical_basis": "fully_reduced_su2"}))
    expected = -params.get("mu", 0.) * lx
    for height in range(1, ly+1):
        settings = dict(params, nelec=lx*height)
        if height < ly:
            settings.update(nsweeps=32 if height == 1 else 4,
                            energy_tol=1e-9 if height == 1 else None)
        result = calculate(lx, height, initial_sites=sites, **settings)
        stage = output if height == ly else output / f"rows_{height}"
        save_results(result, stage, dict(settings, lx=lx, ly=height, initializer="row-growth"))
        if not result["validated"] or abs(result["initial_energy"]-expected) > 1e-7:
            raise RuntimeError(f"Row {height} failed energy validation.")
        if height == 1:
            row = result["sites"]
            row_energy = result["energy"]
        if height == ly:
            return result
        expected = result["energy"] + row_energy
        sites = append_singlet_row(result["sites"], row)
        if height + 1 == ly:
            with (output / "initial_state.pkl").open("wb") as stream:
                pickle.dump(sites, stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lx", type=int, default=4)
    parser.add_argument("--ly", type=int, default=4)
    parser.add_argument("-t", "--hopping", type=float, default=1.)
    parser.add_argument("-U", "--onsite-u", type=float, default=4.)
    parser.add_argument("--mu", type=float, default=0.)
    parser.add_argument("--periodic-x", action="store_true")
    parser.add_argument("--periodic-y", action="store_true")
    parser.add_argument("--ordering", choices=("row-major", "snake"), default="snake")
    parser.add_argument("--max-bond", dest="D", type=int, default=30)
    parser.add_argument("--max-bond-mode", choices=("reduced", "per_sector", "states"), default="reduced")
    parser.add_argument("--bond-multiplicity", type=int, default=2)
    parser.add_argument("--nsweeps", type=int, default=1)
    parser.add_argument("--nelec", type=int, help="Even electron count; defaults to half filling (singlet).")
    parser.add_argument("--energy-tol", type=float, help="Absolute full-sweep total-energy stopping tolerance; not bond-dimension convergence.")
    parser.add_argument("--energy-only", action="store_true", help="Use only the full-sweep energy change for stopping at fixed D.")
    parser.add_argument("--cutoff", type=float, default=1e-10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--n-threads", type=int)
    parser.add_argument("--itermax", type=int, default=500)
    parser.add_argument("--max-space", type=int, default=96)
    parser.add_argument("--residual-tol", type=float, default=1e-7)
    parser.add_argument("--verbose", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("/private/tmp/hubbard_su2_2d"))
    parser.add_argument("--grow-rows", action="store_true")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N")
    parser.add_argument("--initializer", choices=("idmrg", "random"),
                        help="Default: iDMRG at the requested electron count.")
    args = vars(parser.parse_args())
    output = args.pop("output")
    from pyqed.tensor_execution import tensor_execution
    device = args.pop("device")
    with tensor_execution(device) as execution:
        if args.pop("grow_rows"):
            grow_rows(output=output, **args)
            return
        result = calculate(**args)
        result["execution"].update(execution.snapshot())
    summary = save_results(result, output, dict(args, device=device))
    print(json.dumps({k:v for k,v in summary.items() if k != "history"}, indent=2), flush=True)
    if not result["validated"]:
        raise RuntimeError("Calculation failed local residual or final energy validation.")


if __name__ == "__main__":
    main()
