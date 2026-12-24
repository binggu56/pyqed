"""Time PyQED LPA kinetic applications, excluding construction and electronic work.

Pass --surface with the full-valence NO2 surface.npz (two doublets, valence
distances in angstrom, angles in degrees, directed nearest-neighbor links).
The two synthetic cases reproduce the 15 x 15 x 21 kernel pilot. The random
complex input breaks oxygen exchange symmetry, so every grid line is timed.
"""
import argparse
import csv
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from pyqed import num_workers
from pyqed.dvr import DVR
from pyqed.ldr import LDR, _kernels, overlap
from pyqed.namd import Triatom
from pyqed.units import au2angstrom


def cases(mol, surface):
    rng = np.random.default_rng(102)
    bounds = (.85 / au2angstrom, 1.65 / au2angstrom)
    mol.set_dvr(npts=(15, 15, 21), domains=[bounds, bounds, (0, np.pi)],
                dvr_type=["sine", "sine", "sincot"])
    for n in (2, 5):
        links = overlap.nearest(mol.nx, lambda i, j: .99*np.eye(n) + .002*rng.normal(size=(n, n)))
        size = int(np.prod(mol.nx)) * n
        yield f"Synthetic · {n} states", n, links, rng.normal(size=size) + 1j*rng.normal(size=size)
    if surface is None:
        return
    with np.load(surface) as data:
        r = data["lengths"] / au2angstrom
        angle = np.deg2rad(data["angles"])
        field = data["links"]
    axes = (r, r, angle)
    domains = [(x[0] - (x[1]-x[0]), x[-1] + (x[-1]-x[-2])) for x in axes]
    mol.set_dvr(npts=tuple(map(len, axes)), domains=domains, dvr_type="sine")
    for x, ref in zip(mol.x, axes):
        np.testing.assert_allclose(x, ref, atol=1.e-12, rtol=0)
    links = {(a, q): field[a][q] for a, q, _, _ in overlap.layout(mol.nx)[2]}
    size = int(np.prod(mol.nx)) * 2
    yield "NO₂ EC · 2 states", 2, links, rng.normal(size=size) + 1j*rng.normal(size=size)


def measure(mol, states, links, vector, repeats):
    def build():
        dyn = LDR(DVR.from_axes(mol.dvrs), states, keo=mol._kinetic_products(), links=links)
        return dyn.kinetic_operator()

    with patch.object(_kernels, "linked_sweep", None):
        reference = build()
    compiled = build()
    if compiled.info["linked_sweep"] != "compiled":
        raise RuntimeError("Build the LDR extension first")
    expected, result = reference @ vector, compiled @ vector
    error = np.linalg.norm(result - expected) / np.linalg.norm(expected)
    if not error < 1.e-12:
        raise AssertionError(error)
    samples = np.empty((repeats, 2))
    for i in range(repeats):
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            op = (reference, compiled)[j]
            start = perf_counter()
            op @ vector
            samples[i, j] = 1000 * (perf_counter() - start)
    return samples, error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mol = Triatom([("O", (2.26, 0., 0.)), ("N", (0., 0., 0.)),
                   ("O", (-1.13, 1.13*np.sqrt(3.), 0.))],
                  spin=1, unit="bohr", body_frame="bisector")
    rows = []
    print("Worker budget", num_workers())
    with (args.out / "no2_lpa.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "grid", "repeat", "numpy_ms", "compiled_ms", "relative_error"])
        for name, states, links, vector in cases(mol, args.surface):
            samples, error = measure(mol, states, links, vector, 8)
            grid = "×".join(map(str, mol.nx))
            for i, pair in enumerate(samples):
                writer.writerow([name, grid, i, *pair, error])
            base, fast = np.median(samples, axis=0)
            print(name, grid, base, fast, base/fast, error, flush=True)
            rows.append((name, grid, base, fast))

    fig, ax = plt.subplots(figsize=(7.4, 3.5), layout="constrained")
    for i, (name, grid, base, fast) in enumerate(rows):
        for y, ms, color, label in [(i+.15, base, "#708198", "NumPy"),
                                     (i-.15, fast, "#00796c", "Compiled")]:
            ax.barh(y, ms, .24, color=color, label=label if i == 0 else None)
            ax.text(ms + 4, y, f"{ms:.1f} ms", va="center", fontsize=9)
        ax.text(1., i, f"{base/fast:.1f}×", transform=ax.get_yaxis_transform(),
                ha="right", va="center", color="#00675b", weight="bold")
    ax.set_yticks(range(len(rows)), [f"{a}\n{b}" for a, b, *_ in rows])
    ax.set_xlim(0, max(r[2] for r in rows)*1.47)
    ax.set_title("LPA kinetic action  ·  median of eight applications", loc="left", pad=12)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -.02), ncol=2, frameon=False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks([])
    fig.savefig(args.out / "no2_lpa.png", dpi=155)


if __name__ == "__main__":
    main()
