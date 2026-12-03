#!/usr/bin/env python3
"""Run and plot a compact Tully-model FSSH calculation."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pyqed.namd import FSSH, TullySimpleAvoidedCrossing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ntraj", type=int, default=200)
    parser.add_argument("--momentum", type=float, default=15.0)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--nt", type=int, default=2200)
    parser.add_argument("--nout", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("tully_fssh.png"))
    args = parser.parse_args()

    model = TullySimpleAvoidedCrossing()
    dynamics = FSSH(model, nstates=2, ndim=1, mass=2000.0, seed=args.seed)
    dynamics.sample(
        args.ntraj,
        position=-8.0,
        momentum=args.momentum,
        initial_state=0,
    ).run(dt=args.dt, nt=args.nt, nout=args.nout)

    energy_drift = dynamics.energy_history - dynamics.energy_history[0]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.0), sharex=True)
    for state in range(2):
        axes[0].plot(
            dynamics.times,
            dynamics.population_history[:, state],
            label=f"electronic state {state}",
        )
        axes[0].plot(
            dynamics.times,
            dynamics.surface_population_history[:, state],
            "--",
            label=f"active surface {state}",
        )
    axes[0].set_ylabel("population")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(ncol=2, fontsize=8)
    axes[1].plot(dynamics.times, np.mean(energy_drift, axis=1))
    axes[1].fill_between(
        dynamics.times,
        np.min(energy_drift, axis=1),
        np.max(energy_drift, axis=1),
        alpha=0.25,
        label="trajectory range",
    )
    axes[1].set_xlabel("time (a.u.)")
    axes[1].set_ylabel("energy drift (Hartree)")
    axes[1].legend()
    fig.suptitle(
        f"Tully model 1 FSSH: {dynamics.hop_count} accepted, "
        f"{dynamics.frustrated_hop_count} frustrated hops"
    )
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    np.savez(
        args.output.with_suffix(".npz"),
        times=dynamics.times,
        electronic_population=dynamics.population_history,
        surface_population=dynamics.surface_population_history,
        energy=dynamics.energy_history,
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
