"""Charge-bond-order patterns of Grandi et al., PRB 107, 155131 (2023).

Each pattern is generated from the labelled bonds of the corresponding figure
and the generating symmetries listed in its caption (see
:mod:`latticemf.symmetry`). Lengths are in units of the nearest-neighbour
distance; sublattices are A=(0,0), B=(1,0), C=(1/2, sqrt(3)/2), so that A-B-C
is an up triangle. The C6 axis passes through the centre of the hexagon
sitting above the down triangle C-B'-A' (green dot in the figures).

Available patterns (keys of :data:`PATTERNS`):

====== ========================= ======= ==================================
key    figure                    cell    Ginzburg-Landau potential
====== ========================= ======= ==================================
hex_a  Fig. 1a (p6)              2x2     F_Hex, Eq. (1)
hex_b  Fig. 1b (p31m)            2x2     F_Hex, Eq. (1)
hex_c  Fig. 1c (p6)              2x2     F_Hex, Eq. (1)
trh_a  Fig. 2a (p6)              2x2     F^a_TrH, Eq. (4)
trh_b  Fig. 2b (p31m)            2x2     F^b_TrH, Eq. (5)
trh_c  Fig. 2c (p6)              2x2     F^b_TrH, Eq. (5)
sod_a  Fig. 3a (p6)              2x2     F^a_SoD, Eq. (6)
sod_b  Fig. 3b (p31m)            2x2     F^b_SoD, Eq. (7)
sod_c  Fig. 3c (p6)              2x2     F^b_SoD, Eq. (7)
====== ========================= ======= ==================================

The patterns were checked bond by bond against the published figures (line
style = sign of the real part, arrow = sign of the imaginary part).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

import numpy as np

from .lattice import Lattice, Supercell, kagome
from .symmetry import BondPattern, SymmetryOp, mirror, rotation, translation

__all__ = ["PATTERNS", "PAPER_CONFIGS", "TABLE_II", "pattern", "supercell_2x2"]

_S = np.sqrt(3) / 2
A, B, C = (0.0, 0.0), (1.0, 0.0), (0.5, _S)  # up triangle
B_, A_ = (0.0, 2 * _S), (1.0, 2 * _S)  # down triangle above C: C - B' - A'
HEX = (0.5, 3 * _S)  # rotation centre and mirror line x = 1/2

#: Matrix (in units of the primitive vectors) of the 2x2 supercell.
MATRIX_2x2 = [[2, 0], [0, 2]]


@cache
def supercell_2x2() -> Supercell:
    return kagome().supercell(MATRIX_2x2)


def _c6(delta_map: str) -> SymmetryOp:
    return rotation(np.pi / 3, HEX, delta_map, name="C6")


def _mp(delta_map: str) -> SymmetryOp:
    return mirror((1.0, 0.0), HEX, delta_map, name="MP")


_UP = [(C, B, "1"), (B, A, "2"), (A, C, "3")]  # Delta_1, Delta_2, Delta_3
_MP = "3*, 2*, 1*"
_CYC, _CYC_CONJ = "3, 1, 2", "3*, 1*, 2*"


def _trh(t1: str, t2: str, c6: str) -> tuple:
    a1, a2 = kagome().vectors
    ops = [translation(a1, t1, "R1"), translation(a2, t2, "R2"), _c6(c6), _mp(_MP)]
    return supercell_2x2, _UP, ops


def _six(d4: str, d5: str, d6: str, c6: str) -> tuple:
    """Figs. 1 and 3: two triangles sharing site C.

    The bonds Delta_4, Delta_5, Delta_6 of the down triangle are not
    independent; the captions express them through Delta_1-3, e.g.
    ``(D4, D5, D6) -> (D1, -D2*, D3)``. We attach these values directly to
    the seed bonds, so that the relation propagates to the whole symmetry
    orbit of each bond (orientations: C->B', B'->A', A'->C).
    """
    down = [(C, B_, d4), (B_, A_, d5), (A_, C, d6)]
    return supercell_2x2, _UP + down, [_c6(c6), _mp(_MP)]


_SPECS: dict[str, Callable[[], tuple]] = {
    # Fig. 1 - hexagonal CBO
    "hex_a": lambda: _six("1", "-2*", "3", _CYC),
    # Fig. 1b: the caption prints D5 -> D2*; the drawn figure (bold hexagon,
    # arrows) is reproduced by -D2* along A'->B', i.e. the same relation as
    # panels (a) and (c). For the purely imaginary Delta of Fig. 1e both
    # choices give the same Hamiltonian.
    "hex_b": lambda: _six("1", "-2", "3", _CYC_CONJ),
    "hex_c": lambda: _six("1*", "-2*", "3*", _CYC),
    # Fig. 2 - tri-hexagonal CBO
    "trh_a": lambda: _trh("-1*, 2, -3*", "-1*, -2*, 3", _CYC),
    "trh_b": lambda: _trh("-1, 2, -3", "-1, -2, 3", _CYC_CONJ),
    "trh_c": lambda: _trh("-1, 2, -3", "-1, -2, 3", _CYC),
    # Fig. 3 - star of David CBO
    # Fig. 3a: Delta_5 = -Delta_2 (the caption prints -Delta_2*); with
    # -Delta_2* a purely imaginary Delta_2 (Fig. 3d) gives a translation-
    # invariant field and no tri-hexagonal modulation.
    "sod_a": lambda: _six("-1*", "-2", "-3*", _CYC),
    "sod_b": lambda: _six("-1*", "-2", "-3*", _CYC_CONJ),
    "sod_c": lambda: _six("-1", "-2*", "-3", _CYC),
}

PATTERNS = tuple(_SPECS)


@cache
def pattern(name: str) -> BondPattern:
    """Return the bond pattern ``name`` (one of :data:`PATTERNS`)."""
    if name not in _SPECS:
        raise KeyError(f"unknown pattern '{name}', choose from {PATTERNS}")
    lattice_factory, seeds, ops = _SPECS[name]()
    lattice: Lattice = lattice_factory()
    return BondPattern.generate(lattice, seeds, ops, n_params=3, name=name)


# ----------------------------------------------------------------------------
# Parameters of the mean-field panels (d-f) of Figs. 1-3 (U = 1.5, V = 0.8).
# ----------------------------------------------------------------------------
_PI = np.pi
_FULL = ([0.3] * 3, [_PI / 2] * 3)

#: ``panel -> (pattern, psi, phi)`` with ``Delta_j = psi_j exp(i phi_j)``.
PAPER_CONFIGS: dict[str, tuple[str, list[float], list[float]]] = {
    "1d": ("hex_a", *_FULL),
    "1e": ("hex_b", *_FULL),
    "1f": ("hex_c", *_FULL),
    "2d": ("trh_a", *_FULL),
    "2e": ("trh_b", [0.3] * 3, [2.4, 0.7, 0.7]),
    "2f": ("trh_c", [0.3] * 3, [2.4, 0.7, 0.7]),
    "3d": ("sod_a", [0.0, 0.3, 0.0], [0.0, _PI / 2, 0.0]),
    "3e": ("sod_b", [0.35, 0.20, 0.35], [0.0, _PI / 2, _PI]),
    "3f": ("sod_c", [0.35, 0.20, 0.35], [0.0, _PI / 2, _PI]),
}

#: Table II (2x2 panels): whether each solution keeps (True) a mirror, C3 and C2 (inversion).
TABLE_II: dict[str, dict[str, bool]] = {
    k: dict(zip(("mirror", "C3", "C2"), v))
    for k, v in {
        "1d": (False, True, True),
        "1e": (True, True, False),
        "1f": (False, True, True),
        "2d": (False, True, True),
        "2e": (True, False, False),
        "2f": (False, False, True),
        "3d": (False, False, True),
        "3e": (False, False, False),
        "3f": (False, False, True),
    }.items()
}
