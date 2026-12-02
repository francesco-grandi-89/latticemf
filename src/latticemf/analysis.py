"""Point-group analysis of mean-field solutions (Table II of the paper).

A solution is invariant under a point operation ``g`` if densities, bond
strengths and bond currents are mapped onto themselves; a current on
``i -> j`` is carried to ``g(i) -> g(j)``. Because the order of the
supercell is not known a priori, all candidate centres (sites, bond
midpoints, triangle and hexagon centres) and mirror lines through them are
tried.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from .lattice import Bond, Lattice
from .meanfield import MeanFieldResult

__all__ = ["is_invariant", "point_symmetries"]


def _rotation(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def _mirror(theta: float) -> np.ndarray:
    """Reflection through a line forming angle ``theta`` with the x axis."""
    c, s = np.cos(2 * theta), np.sin(2 * theta)
    return np.array([[c, s], [s, -c]])


def _site_map(lattice: Lattice, matrix: np.ndarray, center: np.ndarray) -> list[tuple[int, tuple]] | None:
    out = []
    for s in range(lattice.n_sites):
        r = matrix @ (lattice.basis[s] - center) + center
        try:
            out.append(lattice.locate(r, tol=1e-5))
        except ValueError:
            return None
    return out


def is_invariant(
    result: MeanFieldResult,
    matrix: np.ndarray,
    center: np.ndarray,
    tol: float = 1e-5,
    currents: bool = True,
) -> bool:
    """True if the solution is invariant under ``r -> matrix (r - c) + c``.

    With ``currents=False`` only the time-reversal-even quantities (charge
    density and bond strength, i.e. the CDW and CBO) are compared.
    """
    lat = result.lattice
    smap = _site_map(lat, matrix, np.asarray(center, float))
    if smap is None:
        return False
    n = result.density
    if not np.allclose([n[t] for t, _ in smap], n, atol=tol):
        return False
    index = {b: k for k, b in enumerate(result.bonds)}
    strength, current = np.abs(result.bond_correlation), result.currents
    for k, b in enumerate(result.bonds):
        ti, Ri = smap[b.i]
        r_head = matrix @ (lat.position(b.j, b.R) - center) + center
        tj, Rj = lat.locate(r_head, tol=1e-5)
        image, flipped = Bond(ti, tj, tuple(np.subtract(Rj, Ri))).canonical()
        m = index[image]
        sign = -1.0 if flipped else 1.0
        if abs(strength[m] - strength[k]) > tol:
            return False
        if currents and abs(sign * current[m] - current[k]) > tol:
            return False
    return True


def _candidate_centers(lattice: Lattice) -> np.ndarray:
    """Sites, bond midpoints and triangle/hexagon centres in one supercell."""
    pts = list(lattice.basis)
    bonds = lattice.nearest_neighbors()
    for b in bonds:
        pts.append(0.5 * (lattice.basis[b.i] + lattice.position(b.j, b.R)))
    # Triangle centres sit at a/sqrt(3) from a site along 30 + 60k degrees,
    # hexagon centres at distance a along 60k degrees (for the kagome lattice;
    # superfluous candidates simply fail the test).
    a = np.linalg.norm(lattice.position(bonds[0].j, bonds[0].R) - lattice.basis[bonds[0].i])
    for s, (n1, n2) in product(range(lattice.n_sites), product((-1, 0, 1), repeat=2)):
        r = lattice.position(s, (n1, n2))
        for ang in np.arange(6) * np.pi / 3:
            tri = ang + np.pi / 6
            pts.append(r + a * np.array([np.cos(tri), np.sin(tri)]) / np.sqrt(3))  # triangle centres
            pts.append(r + a * np.array([np.cos(ang), np.sin(ang)]))  # hexagon centres (and sites)
    pts = np.array(pts)
    frac = lattice.to_fractional(pts) % 1.0
    frac = np.round(frac, 6) % 1.0
    _, idx = np.unique(frac, axis=0, return_index=True)
    return (frac[np.sort(idx)]) @ lattice.vectors


def point_symmetries(result: MeanFieldResult, tol: float = 1e-5, currents: bool = True) -> dict[str, bool]:
    """Whether the solution keeps a mirror line, a C3 axis and a C2 axis."""
    centers = _candidate_centers(result.lattice)
    ops = {
        "mirror": [_mirror(k * np.pi / 6) for k in range(6)],
        "C3": [_rotation(2 * np.pi / 3)],
        "C2": [_rotation(np.pi)],
    }
    return {
        name: any(is_invariant(result, m, c, tol, currents) for m in mats for c in centers)
        for name, mats in ops.items()
    }
