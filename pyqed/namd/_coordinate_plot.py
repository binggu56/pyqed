"""Labeled views of body-fixed internal coordinates."""

import numpy as np
import ultraplot as uplt
from matplotlib.font_manager import findfont
from matplotlib.patches import Circle


ink, muted, bend = "#162e47", "#537089", "#00796e"


def _style():
    findfont("Arial", fallback_to_default=False)
    return uplt.rc.context({"font.family": "Arial", "font.sans-serif": ["Arial"],
                            "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                            "mathtext.it": "Arial:italic"})


def text(ax, position, label, color=ink, size=12, **kwargs):
    ax.text(*position, label, color=color, fontsize=size, fontfamily="Arial",
            ha="center", va="center", **kwargs)


def point(angle):
    return np.array([np.cos(angle), np.sin(angle)])


def frame(ax, up, normal, outward, origin=(-1.36, .83)):
    origin = np.asarray(origin)
    for label, direction in zip(("+x", up), np.eye(2)):
        ax.annotate("", xy=origin+.31*direction, xytext=origin,
                    arrowprops=dict(arrowstyle="-|>", color=muted, lw=1.3, shrinkB=0))
        text(ax, origin+.405*direction, label, muted, 10)
    # The normal points out of the xy view and into the xz view.
    ax.add_patch(Circle(origin, .061, fc="white", ec=muted, lw=1.2, zorder=4))
    if outward:
        ax.add_patch(Circle(origin, .022, fc=muted, zorder=5))
    else:
        for sign in (-1, 1):
            delta = .042*np.array([1, sign])
            ax.plot(*np.stack((origin-delta, origin+delta)).T, color=muted, lw=1.1, zorder=5)
    text(ax, origin + (0, -.15), normal, muted, 10)


def arc(ax, angle, start, radius, label, color, *, center=(0., 0.)):
    t = np.linspace(start, start + angle, 101)
    xy = np.asarray(center)[:, None] + radius * point(t)
    ax.plot(*xy, color=color, lw=1.6)
    if abs(angle) > .15:
        ax.annotate("", xy=xy[:, -1], xytext=xy[:, -6],
                    arrowprops=dict(arrowstyle="-|>", color=color, shrinkA=0, shrinkB=0))
    pos = (radius+.21)*point(start + angle/2)
    if abs(angle) < .45:
        pos[1] += .17 if angle >= 0 else -.17
    text(ax, pos + center, label, color, 13)


def atom(ax, pos, letter):
    ax.add_patch(Circle(pos, .115, fc=ink, ec="white", lw=1.4, zorder=4))
    text(ax, pos, letter, "white", weight="bold", zorder=5)


def plot_triatom(mol):
    """Draw the actual xy scan embedding, including the chosen Jacobi partition."""
    q = mol.xyz_to_internal()
    xy = mol.internal_to_xyz(*q)[:, :2]
    jacobi = mol.coordinates == "jacobi"
    a, b, c = mol._jacobi_atoms if jacobi else (0, 1, 2)
    # Fit both projections with one scale so the physical angle is preserved.
    scale = max(np.ptp(xy[:, 0])/2.1, np.ptp(xy[:, 1])/1.7)
    origin = np.array([.14, 0.]) - (xy.min(axis=0)+xy.max(axis=0))/(2*scale)
    xy = xy/scale + origin
    names = ("$r_1$", "$r_2$", "$θ$")
    title = "Valence coordinates"
    if jacobi:
        names = ("$r$", "$R$", "$γ$")
        title = f"Jacobi coordinates   {'ABC'[a]} + {'ABC'[b]}{'ABC'[c]}"
    elif mol.coordinates == "qs-qa-theta":
        names = ("$q_s$", "$q_a$", "$θ$")
        title = "Symmetric and antisymmetric stretches"

    with _style():
        fig, axes = uplt.subplots(refwidth=4.8, refaspect=1.22)
        ax = axes[0]
        ax.set_axis_off()
        ax.set_aspect("equal")
        ax.set_xlim(-1.85, 1.85)
        ax.set_ylim(-1.65, 1.49)
        frame(ax, "+y", "+z", outward=True, origin=(-1.65, .73))
        text(ax, (0, 1.35), title, weight="bold")
        if jacobi:
            lines = [(xy[b], xy[c], "$r$"), (origin, xy[a], "$R$")]
            ax.add_patch(Circle(origin, .045, fc=bend, ec="white", zorder=4))
            text(ax, origin + (0., -.17), "COM", bend, 9)
            start = 0.
        else:
            lines = [(origin, xy[a], "$r_1$"), (origin, xy[c], "$r_2$")]
            start = np.arctan2(*(xy[a]-origin)[::-1])
        for i, (tail, head, label) in enumerate(lines):
            ax.plot(*np.stack((tail, head)).T, color=ink, lw=2.2)
            delta = head-tail
            normal = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
            pos = tail + .58*delta + (.18 if i else -.18)*normal
            if jacobi and i == 0:
                end = tail if origin[0]-tail[0] > head[0]-origin[0] else head
                pos = (origin+end)/2 + (0., -.17)
            text(ax, pos, label, size=14)
        radius = .37 * min(np.linalg.norm(xy[a]-origin), np.linalg.norm(xy[c]-origin))
        arc(ax, q[2], start, min(.46, radius), names[2], bend, center=origin)
        for pos, letter in zip(xy, "ABC"):
            atom(ax, pos, letter)
        text(ax, (0, -1.19), "       ".join(f"{a} = {s}" for a, s in zip("ABC", mol.atom_symbols())),
             muted, 10)
        for i, (name, value) in enumerate(zip(names, q)):
            unit = "rad" if i == 2 else "bohr"
            text(ax, (1.18*(i-1), -1.49), f"{name}  {value:.3f} {unit}", bend if i == 2 else ink, 11)
    return fig
