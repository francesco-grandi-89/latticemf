"""Reproduce Figs. 1-3 (panels a-f) and the 2x2 entries of Table II of

    F. Grandi, A. Consiglio, M. A. Sentef, R. Thomale, D. M. Kennes,
    "Theory of nematic charge orders in kagome metals",
    Phys. Rev. B 107, 155131 (2023), arXiv:2302.01615.

Usage::

    python examples/reproduce_paper.py --out figures

For each figure the top row shows the bond pattern (bold/dashed: sign of the
real part, arrows: direction of positive imaginary part; drawn with
representative values, see DISPLAY_DELTA) and the bottom row
the zero-temperature mean-field solution at U = 1.5, V = 0.8 and filling 5/6
(site colour: occupation, bond colour: |<c^dagger_i c_j>|, arrows: currents).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from latticemf import ExtendedHubbard, MeanFieldSolver  # noqa: E402
from latticemf.analysis import point_symmetries  # noqa: E402
from latticemf.kagome_patterns import PAPER_CONFIGS, TABLE_II, pattern  # noqa: E402
from latticemf.plotting import plot_meanfield, plot_pattern  # noqa: E402

U, V = 1.5, 0.8

# Value used only to *draw* the patterns of panels (a-c), chosen as in the
# paper (the mean-field panels of Figs. 1-2 use purely imaginary Delta, for
# which solid vs dashed would carry no information). Bold (dashed) lines mark
# a positive (negative) real part, arrows a positive imaginary part.
DISPLAY_DELTA = np.exp(3j * np.pi / 4) * np.ones(3)

# Same field of view as the paper: the C6 axis (hexagon centre at x = 1/2)
# sits in the middle of each panel, the labelled triangles below it.
WINDOW = (-3.9, 4.9, -0.95, 6.15)

FIGURES = {
    1: "Hexagonal CBO",
    2: "Tri-hexagonal CBO",
    3: "Star of David CBO",
}


def solve(panel: str, nk: int):
    name, psi, phi = PAPER_CONFIGS[panel]
    p = pattern(name)
    delta = p.polar(psi, phi)
    model = ExtendedHubbard(p.lattice, t=1.0, U=U, V=V, field=p.tight_binding(delta))
    solver = MeanFieldSolver(model, electrons_per_site=5 / 6, nk=nk, temperature=1e-3)
    return p, delta, solver.solve()  # symmetric (non-interacting) initial guess


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument("--nk", type=int, default=24, help="k-points per direction of the supercell BZ")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for fig, title in FIGURES.items():
        f, axes = plt.subplots(2, 3, figsize=(13, 7.2))
        for col, letter in enumerate("def"):
            panel = f"{fig}{letter}"
            t0 = time.perf_counter()
            p, delta, res = solve(panel, args.nk)
            plot_pattern(p, DISPLAY_DELTA, ax=axes[0, col], window=WINDOW)
            plot_meanfield(res, ax=axes[1, col], window=WINDOW)
            axes[0, col].set_title(f"({'abc'[col]}) {p.name}", loc="left")
            axes[1, col].set_title(f"({letter})", loc="left")
            sym = point_symmetries(res, tol=1e-4)
            rows.append((panel, p.name, res, sym))
            print(
                f"{panel}: {p.name:6s} converged={res.converged} ({res.n_iter} it, "
                f"{time.perf_counter() - t0:.1f} s)  F = {res.free_energy:.6f}  {sym}"
            )
        f.suptitle(f"Fig. {fig} - {title}  (U = {U}, V = {V})")
        f.tight_layout()
        f.savefig(args.out / f"fig{fig}.png", dpi=150)
        plt.close(f)

    mark = {True: "✓", False: "✗"}
    lines = [
        "| panel | pattern | mirror | C3 | C2 | matches Table II |",
        "|---|---|---|---|---|---|",
    ]
    for panel, name, _, sym in rows:
        ok = "yes" if sym == TABLE_II[panel] else "**no**"
        lines.append(
            f"| {panel} | `{name}` | {mark[sym['mirror']]} | {mark[sym['C3']]} | {mark[sym['C2']]} | {ok} |"
        )
    table = "\n".join(lines)
    (args.out / "table_II.md").write_text(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
