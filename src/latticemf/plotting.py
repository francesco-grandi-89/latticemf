"""Real-space pictures in the style of the paper's figures."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from itertools import product
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize

from .lattice import Bond, Lattice

if TYPE_CHECKING:  # pragma: no cover
    from .meanfield import MeanFieldResult
    from .symmetry import BondPattern

__all__ = ["plot_pattern", "plot_meanfield", "window_bonds"]

Window = tuple[float, float, float, float]


def _default_window(lattice: Lattice) -> Window:
    # about 4 x 2.5 hexagons, like the panels of the paper
    a = np.linalg.norm(lattice.parent.vectors[0]) if getattr(lattice, "parent", None) else np.linalg.norm(lattice.vectors[0])
    return (-0.25 * a, 4.25 * a, -0.15 * a, 2.0 * a * np.sqrt(3) + 0.15 * a)


def window_bonds(
    lattice: Lattice, bonds: Sequence[Bond], window: Window
) -> Iterator[tuple[Bond, np.ndarray, np.ndarray]]:
    """All periodic images of ``bonds`` whose midpoint lies inside ``window``.

    Yields ``(bond, r_tail, r_head)`` with Cartesian end points.
    """
    x0, x1, y0, y1 = window
    corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]])
    frac = lattice.to_fractional(corners)
    lo = np.floor(frac.min(axis=0)).astype(int) - 1
    hi = np.ceil(frac.max(axis=0)).astype(int) + 1
    for n in product(*(range(a, b + 1) for a, b in zip(lo, hi))):
        shift = np.asarray(n, float) @ lattice.vectors
        for bond in bonds:
            r0 = lattice.basis[bond.i] + shift
            r1 = lattice.position(bond.j, bond.R) + shift
            mid = 0.5 * (r0 + r1)
            if x0 <= mid[0] <= x1 and y0 <= mid[1] <= y1:
                yield bond, r0, r1


def _window_sites(lattice: Lattice, window: Window) -> Iterator[tuple[int, np.ndarray]]:
    x0, x1, y0, y1 = window
    frac = lattice.to_fractional(np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]]))
    lo = np.floor(frac.min(axis=0)).astype(int) - 1
    hi = np.ceil(frac.max(axis=0)).astype(int) + 1
    eps = 1e-6
    for n in product(*(range(a, b + 1) for a, b in zip(lo, hi))):
        for s in range(lattice.n_sites):
            r = lattice.position(s, n)
            if x0 - eps <= r[0] <= x1 + eps and y0 - eps <= r[1] <= y1 + eps:
                yield s, r


def _arrow(ax: Axes, r0: np.ndarray, r1: np.ndarray, size: float, color: str = "k", lw: float = 1.2) -> None:
    """Small open arrow head at the bond midpoint pointing from r0 to r1."""
    d = (r1 - r0) / np.linalg.norm(r1 - r0)
    mid = 0.5 * (r0 + r1) + 0.5 * size * d
    perp = np.array([-d[1], d[0]])
    wing = 0.8 * size
    pts = np.array([mid - size * d + wing * perp, mid, mid - size * d - wing * perp])
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, solid_capstyle="round", zorder=4)


def plot_pattern(
    pattern: BondPattern,
    delta: Sequence[complex],
    ax: Axes | None = None,
    window: Window | None = None,
    tol: float = 1e-9,
) -> Axes:
    """Draw a bond pattern like panels (a-c) of the paper.

    Solid (dashed) lines: positive (negative) real part. Arrows point along
    the direction in which the imaginary part is positive.
    """
    ax = ax or plt.gca()
    lattice = pattern.lattice
    window = window or _default_window(lattice)
    values = pattern.values(delta)
    for bond, r0, r1 in window_bonds(lattice, list(values), window):
        v = values[bond]
        style = "-" if v.real > tol else (":" if v.real < -tol else "-")
        lw = 1.6 if v.real > tol else 1.0
        ax.plot(*np.c_[r0, r1], ls=style, color="k", lw=lw, zorder=1)
        if abs(v.imag) > tol:
            _arrow(ax, *((r0, r1) if v.imag > 0 else (r1, r0)), size=0.12)
    pos = np.array([r for _, r in _window_sites(lattice, window)])
    ax.scatter(pos[:, 0], pos[:, 1], s=36, c="k", zorder=5)
    _finish(ax, window)
    return ax


def plot_meanfield(
    result: MeanFieldResult,
    ax: Axes | None = None,
    window: Window | None = None,
    cmap: str = "coolwarm",
    arrow_scale: float = 0.22,
    show_currents: bool = True,
) -> Axes:
    """Draw densities, bond strengths and currents like panels (d-f).

    Site colour: total occupation ``<n_i>``; bond colour: ``|<c^dagger_i c_j>|``
    (summed over spin); arrow size proportional to the bond current.
    """
    ax = ax or plt.gca()
    lattice = result.lattice
    window = window or _default_window(lattice)
    bonds = list(result.bonds)
    strength = np.abs(result.bond_correlation)
    currents = result.currents
    norm_b = _symmetric_norm(strength)
    norm_n = _symmetric_norm(result.density)
    cm = plt.get_cmap(cmap)

    segs, cols = [], []
    for bond, r0, r1 in window_bonds(lattice, bonds, window):
        b = bonds.index(bond)
        segs.append([r0, r1])
        cols.append(cm(norm_b(strength[b])))
        if show_currents and np.abs(currents).max() > 1e-8:
            jmax = np.abs(currents).max()
            if abs(currents[b]) > 1e-3 * jmax:
                size = arrow_scale * (0.35 + 0.65 * abs(currents[b]) / jmax) * 0.6
                _arrow(ax, *((r0, r1) if currents[b] > 0 else (r1, r0)), size=size, lw=1.0)
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=2.2, zorder=1))
    sites = list(_window_sites(lattice, window))
    pos = np.array([r for _, r in sites])
    ax.scatter(pos[:, 0], pos[:, 1], s=40, c=[cm(norm_n(result.density[s])) for s, _ in sites], zorder=5)
    _finish(ax, window)
    return ax


def _symmetric_norm(x: np.ndarray) -> Normalize:
    """Colour scale centred on the mean, so uniform values look neutral."""
    mean, spread = float(np.mean(x)), float(np.ptp(x))
    spread = max(spread, 1e-9 * max(abs(mean), 1.0))
    return Normalize(mean - 0.55 * spread, mean + 0.55 * spread)


def _finish(ax: Axes, window: Window) -> None:
    ax.set_xlim(window[0], window[1])
    ax.set_ylim(window[2], window[3])
    ax.set_aspect("equal")
    ax.axis("off")
