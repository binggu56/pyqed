"""Two-state singlet H2 validation, in angstrom. Optimize the three CAS(2,2) CSFs."""

from types import SimpleNamespace
import numpy as np
import json
from pathlib import Path
from scipy.optimize import linear_sum_assignment, minimize
from pyqed.qchem import Molecule, RHF, XMSCASPT2


def calculate(distance, charge=0, shift=0.2):
    import torch as t

    symbol = "He" if charge else "H"
    mol = Molecule(
        atom=f"{symbol} 0 0 0; H 0 0 {distance}",
        charge=charge,
        basis="6-31g",
        unit="angstrom",
    ).build()
    mf = RHF(mol).run()
    c = mf.mo_coeff
    n = c.shape[1]
    h = t.as_tensor(mf.get_hcore_mo())
    g = t.as_tensor(mf.get_eri_mo(notation="chem"))
    csf = t.tensor(
        [[1.0, 0, 0, 0], [0, 2**-0.5, 2**-0.5, 0], [0, 0, 0, 1]], dtype=t.double
    )

    def objective(x, final=False):
        y = t.tensor(x, requires_grad=True)
        k = t.zeros((n, n), dtype=t.double)
        k[2:, :2] = y.view(-1, 2)
        u = t.matrix_exp(k - k.T)
        a = u[:, :2]
        h1 = a.T @ h @ a
        one = t.kron(h1.contiguous(), t.eye(2, dtype=t.double))
        two = t.einsum("pqrs,pi,qk,rj,sl->ijkl", g, a, a, a, a).reshape(4, 4)
        e, v = t.linalg.eigh(
            csf
            @ (one + one.reshape(2, 2, 2, 2).permute(1, 0, 3, 2).reshape(4, 4) + two)
            @ csf.T
        )
        if final:
            return (
                c @ u.detach().numpy(),
                e[:2].detach().numpy() + mf.energy_nuc(),
                (v[:, :2].T @ csf).detach().numpy(),
            )
        loss = e[:2].mean()
        return loss.item(), t.autograd.grad(loss, y)[0].numpy()

    result = minimize(
        objective,
        np.zeros((n - 2) * 2),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-11},
    )
    if np.linalg.norm(result.jac) > 1e-8:
        raise RuntimeError(result.message)
    mo, e, ci = objective(result.x, True)
    occ = np.eye(2, dtype=np.int8)
    binary = np.stack((np.repeat(occ, 2, axis=0), np.tile(occ, (2, 1))), axis=1)
    mc = SimpleNamespace(
        mf=mf,
        mo_coeff=mo,
        binary=binary,
        ncore=0,
        ncas=2,
        e_tot=e,
        ci=ci,
        weights=[0.5, 0.5],
        converged=True,
    )
    pt = XMSCASPT2(mc, ic_basis_backend="dense", imaginary_shift=shift)
    pt.run()
    return pt


def molcas(distance, charge):
    """Reoptimize the same SA2 singlet calculation in a fresh directory."""
    import tempfile, subprocess, os, re

    atom = "He" if charge else "H"
    deck = f"""&GATEWAY
Coord
2
singlet regression
{atom}1 0 0 0
H2 0 0 {distance}
Basis=6-31G
Group=Nosym
&SEWARD
&SCF
Charge={charge}
&RASSCF
Spin=1
Nactel=2 0 0
Inactive=0
Ras2=2
CIRoot=2 2 1
Thrs=1e-11 1e-8 1e-8
&CASPT2
Frozen=0
XMultistate=all
IPEA=0
Imaginary=0.2
"""
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "point.input").write_text(deck)
        proc = subprocess.run(
            ["pymolcas", "point.input"],
            cwd=tmp,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, WorkDir=tmp + "/scratch", MOLCAS_NPROCS="1"),
        )
        log = proc.stdout
        if proc.returncode or "Happy landing!" not in log:
            raise RuntimeError(log[-1500:])

    def energies(tag):
        return np.array(
            [
                float(s)
                for s in re.findall(tag + r"\s+\d+\s+Total energy:\s+([-\d.]+)", log)
            ]
        ).reshape(2)

    return energies("RASSCF root number"), energies("XMS-CASPT2 Root")


MEV = 27211.386245988


def match_fe(path=Path(__file__).with_name("xms_fe.json")):
    """Match model states, retaining the sign of the identity-tracked gap."""
    d = json.loads(Path(path).read_text())
    overlap = (
        np.asarray(d["mixing"]).T
        @ np.asarray(d["cas_overlap"])
        @ np.asarray(d["rotation"])
    )
    rows, cols = linear_sum_assignment(-abs(overlap))
    pair = cols[4:6]
    sv = np.linalg.svd(overlap[4:6, pair], compute_uv=False)
    if sv.min() < 0.99 or abs(overlap[rows, cols]).min() < 0.9:
        raise ValueError("Ambiguous Fe state assignment")
    return (
        cols,
        abs(overlap[rows, cols]),
        sv,
        MEV
        * np.array([np.diff(d["py"][4:6])[0], np.diff(np.asarray(d["mo"])[pair])[0]]),
    )


def run(refresh=False):
    points = json.loads(Path(__file__).with_name("xms_pairs.json").read_text())
    for point in points:
        r, z = point["distance"], point["charge"]
        p = calculate(r, z)
        if refresh:
            a, b = molcas(r, z)
            point.update(mocas=a.tolist(), mo=b.tolist())
        d = p.gradient()[:, 1, 2]
        delta = 0.0001
        fd = (
            (calculate(r + delta, z).e_tot - calculate(r - delta, z).e_tot)
            * 0.529177210903
            / (2 * delta)
        )
        point.update(
            py=p.e_tot.tolist(),
            pycas=p.mc.e_tot.tolist(),
            gradient=d.tolist(),
            difference=fd.tolist(),
        )
        np.testing.assert_allclose(p.mc.e_tot, point["mocas"], atol=2e-8, rtol=0)
        np.testing.assert_allclose(p.e_tot, point["mo"], atol=5e-7, rtol=0)
        np.testing.assert_allclose(d, fd, atol=3e-7, rtol=0)
        print(
            r,
            z,
            "gap error (meV)",
            MEV * (np.diff(p.e_tot) - np.diff(point["mo"]))[0],
            "gradient error",
            d - fd,
        )
    return points


def plot(points, out):
    import matplotlib.pyplot as plt

    cols, over, sv, gaps = match_fe()
    print(
        "Fe assignments, overlaps, pair singular values and signed gaps (meV)",
        cols,
        over,
        sv,
        gaps,
    )
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    labels = ["H₂\n0.8", "H₂\n1.2", "H₂\n2.0", "HeH⁺\n1.2"]
    x = np.arange(len(points))
    for ax, (a, b, title) in zip(
        axes,
        [
            ("py", "mo", "XMS energy error (hartree)"),
            ("gradient", "difference", "Gradient error (hartree/bohr)"),
        ],
    ):
        err = np.abs([np.subtract(p[a], p[b]) for p in points])
        for i, color in enumerate(("#17678a", "#c75722")):
            ax.scatter(
                x + 0.1 * (2 * i - 1), err[:, i], color=color, label=f"S{i}", zorder=3
            )
        ax.set_xticks(x, labels)
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.25)
        ax.set_title(title)
        ax.set_xlabel("Bond length (Å)")
        ax.legend(ncols=2, fontsize=8)
    ax = axes[2]
    ax.bar(["PyQED", "OpenMolcas"], gaps, color=["#17678a", "#c75722"], width=0.6)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_title("Fe(CO)₅ matched gap (meV)")
    ax.set_xlabel("States tracked by overlap")
    ax.set_ylim(-0.58, 0.36)
    for i, g in enumerate(gaps):
        ax.text(i, g + 0.04 * np.sign(g), f"{g:+.3f}", ha="center", va="center")
    fig.savefig(out, dpi=160)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--openmolcas",
        action="store_true",
        help="Recompute the four diatomic references",
    )
    parser.add_argument("--output", default="xms_validation.png")
    args = parser.parse_args()
    plot(run(args.openmolcas), args.output)
