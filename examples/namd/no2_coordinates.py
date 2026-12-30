"""Draw NO2 in four triatomic coordinate conventions for a 120° test geometry."""
from pathlib import Path
import sys

import numpy as np

from pyqed.namd import Triatom


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    x, y = 1.13, 1.13 * np.sqrt(3)
    atoms = [("O", (x, -y, 0.)), ("N", (0., 0., 0.)), ("O", (x, y, 0.))]
    for name, options in [
        ("bisector", dict(body_frame="bisector")),
        ("bond", dict(body_frame="bond")),
        ("jacobi", dict(coordinates="jacobi", jacobi_atoms=(0, (1, 2)))),
        ("stretches", dict(coordinates="qs-qa-theta", body_frame="bisector")),
    ]:
        mol = Triatom(atom=atoms, spin=1, unit="bohr", **options)
        fig = mol.plot_coordinates()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"no2_{name}.{ext}", dpi=155, bbox_inches="tight")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd())
