"""Periodic lattices defined by Bravais vectors and a basis of atoms.

A :class:`Lattice` is the only geometric object of the package. Everything
else (bonds, tight-binding models, mean-field solvers) is built on top of it,
so a new lattice only requires the primitive vectors and the atomic positions.

Conventions
-----------
* ``vectors[i]`` is the i-th primitive vector (rows), in Cartesian units.
* ``basis[s]`` is the Cartesian position of sublattice ``s`` inside the cell.
* A site is identified by ``(s, R)`` with ``R`` an integer vector of cell
  coordinates; its position is ``basis[s] + R @ vectors``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["Bond", "Lattice", "kagome"]


@dataclass(frozen=True, order=True)
class Bond:
    """Directed bond from site ``(i, 0)`` to site ``(j, R)``.

    The operator associated with the bond is ``c^dagger_{i,0} c_{j,R}``;
    its Hermitian conjugate corresponds to :meth:`reversed`.
    """

    i: int
    j: int
    R: tuple[int, ...]

    def reversed(self) -> Bond:
        return Bond(self.j, self.i, tuple(-r for r in self.R))

    def canonical(self) -> tuple[Bond, bool]:
        """Return the canonical orientation and whether it was flipped.

        Every undirected bond has exactly one canonical representative,
        which lets bonds be used as dictionary keys.
        """
        rev = self.reversed()
        return (self, False) if self <= rev else (rev, True)


@dataclass
class Lattice:
    """Bravais lattice with a basis.

    Parameters
    ----------
    vectors:
        ``(d, d)`` array, one primitive vector per row.
    basis:
        ``(n_sites, d)`` Cartesian positions of the atoms in the unit cell.
    labels:
        Optional names of the sublattices (used only for printing).
    """

    vectors: NDArray[np.float64]
    basis: NDArray[np.float64]
    labels: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.vectors = np.atleast_2d(np.asarray(self.vectors, dtype=float))
        self.basis = np.atleast_2d(np.asarray(self.basis, dtype=float))
        d = self.dim
        if self.vectors.shape != (d, d):
            raise ValueError("`vectors` must be a square (d, d) array")
        if self.basis.shape[1] != d:
            raise ValueError("`basis` positions must have the lattice dimension")
        if abs(np.linalg.det(self.vectors)) < 1e-12:
            raise ValueError("primitive vectors are linearly dependent")
        if not self.labels:
            self.labels = [str(s) for s in range(self.n_sites)]

    # ------------------------------------------------------------------ basics
    @classmethod
    def from_fractional(cls, vectors: ArrayLike, frac_basis: ArrayLike, **kw) -> Lattice:
        """Build a lattice with atomic positions in fractional coordinates."""
        vectors = np.atleast_2d(np.asarray(vectors, dtype=float))
        basis = np.atleast_2d(np.asarray(frac_basis, dtype=float)) @ vectors
        return cls(vectors, basis, **kw)

    @property
    def dim(self) -> int:
        return self.vectors.shape[0]

    @property
    def n_sites(self) -> int:
        return self.basis.shape[0]

    @property
    def cell_volume(self) -> float:
        return float(abs(np.linalg.det(self.vectors)))

    @property
    def reciprocal_vectors(self) -> NDArray[np.float64]:
        """Rows ``b_i`` with ``a_i . b_j = 2 pi delta_ij``."""
        return 2 * np.pi * np.linalg.inv(self.vectors).T

    def position(self, s: int, R: ArrayLike) -> NDArray[np.float64]:
        return self.basis[s] + np.asarray(R, dtype=float) @ self.vectors

    def bond_vector(self, bond: Bond) -> NDArray[np.float64]:
        return self.position(bond.j, bond.R) - self.basis[bond.i]

    def to_fractional(self, r: ArrayLike) -> NDArray[np.float64]:
        return np.asarray(r, dtype=float) @ np.linalg.inv(self.vectors)

    def locate(self, r: ArrayLike, tol: float = 1e-6) -> tuple[int, tuple[int, ...]]:
        """Return ``(s, R)`` of the site sitting at Cartesian position ``r``."""
        r = np.asarray(r, dtype=float)
        for s in range(self.n_sites):
            frac = self.to_fractional(r - self.basis[s])
            R = np.rint(frac)
            if np.allclose(frac, R, atol=tol):
                return s, tuple(int(x) for x in R)
        raise ValueError(f"no lattice site at position {r}")

    # --------------------------------------------------------------- neighbours
    def neighbor_shells(self, n_shells: int = 1, search: int = 2, tol: float = 1e-6) -> list[list[Bond]]:
        """Bonds grouped by distance: ``shells[0]`` are nearest neighbours.

        Each undirected bond appears once, in its canonical orientation.
        """
        found: dict[Bond, float] = {}
        for R in product(range(-search, search + 1), repeat=self.dim):
            for i in range(self.n_sites):
                for j in range(self.n_sites):
                    if i == j and not any(R):
                        continue
                    bond, _ = Bond(i, j, tuple(R)).canonical()
                    found[bond] = float(np.linalg.norm(self.bond_vector(bond)))
        distances = np.unique(np.round(sorted(found.values()), int(-np.log10(tol))))
        if len(distances) < n_shells:
            raise ValueError("increase `search`: not enough neighbour shells found")
        shells = []
        for dist in distances[:n_shells]:
            shells.append(sorted(b for b, d in found.items() if abs(d - dist) < tol))
        return shells

    def nearest_neighbors(self) -> list[Bond]:
        return self.neighbor_shells(1)[0]

    # ---------------------------------------------------------------- supercell
    def supercell(self, matrix: ArrayLike) -> Supercell:
        """Supercell whose vectors are ``matrix @ vectors``.

        ``matrix`` is an integer ``(d, d)`` array, e.g. ``2 * np.eye(2)`` for a
        2x2 cell or ``[[1, 1], [-1, 2]]`` for a sqrt(3) x sqrt(3) cell.
        """
        return Supercell.build(self, np.asarray(matrix, dtype=int))

    # -------------------------------------------------------------- k-space
    def kmesh(self, n: int | ArrayLike, shift: bool = False) -> NDArray[np.float64]:
        """Uniform Monkhorst-Pack mesh of the Brillouin zone, shape ``(Nk, d)``."""
        ns = np.broadcast_to(np.asarray(n, dtype=int), (self.dim,))
        axes = [(np.arange(m) + (0.5 if shift else 0.0)) / m for m in ns]
        frac = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, self.dim)
        return frac @ self.reciprocal_vectors


@dataclass
class Supercell(Lattice):
    """A lattice obtained by enlarging a parent lattice.

    ``parent_site[s]`` and ``parent_cell[s]`` give, for each supercell site,
    the sublattice index and cell of the parent lattice it comes from.
    """

    parent: Lattice | None = None
    matrix: NDArray[np.int_] | None = None
    parent_site: NDArray[np.int_] | None = None
    parent_cell: NDArray[np.int_] | None = None

    @classmethod
    def build(cls, parent: Lattice, matrix: NDArray[np.int_]) -> Supercell:
        n_cells = int(round(abs(np.linalg.det(matrix))))
        if n_cells == 0:
            raise ValueError("singular supercell matrix")
        vectors = matrix @ parent.vectors
        inv = np.linalg.inv(vectors)
        span = int(np.abs(matrix).sum())
        cells = []
        for R in product(range(-span, span + 1), repeat=parent.dim):
            frac = (np.asarray(R, float) @ parent.vectors) @ inv
            if np.all(frac > -1e-9) and np.all(frac < 1 - 1e-9):
                cells.append(R)
        assert len(cells) == n_cells, "failed to enumerate supercell cells"
        basis, site, cell, labels = [], [], [], []
        for R in cells:
            for s in range(parent.n_sites):
                basis.append(parent.position(s, R))
                site.append(s)
                cell.append(R)
                labels.append(f"{parent.labels[s]}{R}")
        return cls(
            vectors,
            np.array(basis),
            labels,
            parent=parent,
            matrix=matrix,
            parent_site=np.array(site),
            parent_cell=np.array(cell),
        )


def kagome(a: float = 1.0) -> Lattice:
    """Kagome lattice with nearest-neighbour distance ``a``.

    Sublattices: A at the origin, B at ``a1/2``, C at ``a2/2``. With this
    choice A-B-C form an *up* triangle; bond A-B is horizontal.
    """
    vectors = 2 * a * np.array([[1.0, 0.0], [0.5, np.sqrt(3) / 2]])
    return Lattice.from_fractional(vectors, [[0, 0], [0.5, 0], [0, 0.5]], labels=["A", "B", "C"])
