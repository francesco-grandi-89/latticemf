"""Quadratic (tight-binding) Hamiltonians on a :class:`~latticemf.lattice.Lattice`.

A model is stored in real space as a dictionary ``{Bond: amplitude}`` where the
amplitude multiplies ``c^dagger_{i,0} c_{j,R}``; the Hermitian conjugate is
always added, so each undirected bond is stored once. The Bloch Hamiltonian
uses the *cell* gauge::

    c_{j,R} = N^{-1/2} sum_k exp(i k.R) c_{j,k}
    H(k)_{ij} = sum_R t_{i0,jR} exp(i k.R)
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .lattice import Bond, Lattice

__all__ = ["TightBinding", "fermi", "correlations"]


@dataclass
class TightBinding:
    """Non-interacting single-particle Hamiltonian.

    Parameters
    ----------
    lattice:
        The (super)lattice the model lives on.
    hoppings:
        ``{Bond: amplitude}`` for the operator ``c^dagger_i c_j`` (+ h.c.).
    onsite:
        Real on-site energies, one per site of the unit cell.
    """

    lattice: Lattice
    hoppings: dict[Bond, complex] = field(default_factory=dict)
    onsite: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        if self.onsite is None:
            self.onsite = np.zeros(self.lattice.n_sites)
        self.onsite = np.asarray(self.onsite, dtype=float)
        terms, self.hoppings = dict(self.hoppings), {}
        self.add_hoppings(terms)

    # -------------------------------------------------------------- building
    @classmethod
    def uniform(cls, lattice: Lattice, t: float = 1.0, shell: int = 0) -> TightBinding:
        """``H = -t sum_<ij> (c^dagger_i c_j + h.c.)`` on a neighbour shell."""
        bonds = lattice.neighbor_shells(shell + 1)[shell]
        return cls(lattice, {b: -t for b in bonds})

    def add_hopping(self, bond: Bond, amplitude: complex) -> None:
        """Add ``amplitude c^dagger_i c_j + h.c.``; amplitudes accumulate."""
        key, flipped = bond.canonical()
        amp = np.conj(amplitude) if flipped else amplitude
        self.hoppings[key] = self.hoppings.get(key, 0.0) + complex(amp)

    def add_hoppings(self, terms: Mapping[Bond, complex] | Iterable[tuple[Bond, complex]]) -> None:
        items = terms.items() if isinstance(terms, Mapping) else terms
        for bond, amp in items:
            self.add_hopping(bond, amp)

    def hopping(self, bond: Bond) -> complex:
        """Amplitude of ``c^dagger_i c_j`` for a bond in any orientation."""
        key, flipped = bond.canonical()
        amp = self.hoppings.get(key, 0.0)
        return complex(np.conj(amp) if flipped else amp)

    def copy(self) -> TightBinding:
        return TightBinding(self.lattice, dict(self.hoppings), self.onsite.copy())

    def __add__(self, other: TightBinding) -> TightBinding:
        if other.lattice is not self.lattice:
            raise ValueError("models live on different lattices")
        out = self.copy()
        out.add_hoppings(other.hoppings)
        out.onsite = out.onsite + other.onsite
        return out

    # -------------------------------------------------------------- k-space
    def bloch(self, kpts: ArrayLike) -> NDArray[np.complex128]:
        """Bloch Hamiltonians for all k-points, shape ``(Nk, n, n)``."""
        k = np.atleast_2d(np.asarray(kpts, dtype=float))
        n = self.lattice.n_sites
        H = np.zeros((k.shape[0], n, n), dtype=complex)
        H[:, np.arange(n), np.arange(n)] = self.onsite
        for bond, amp in self.hoppings.items():
            R = np.asarray(bond.R, float) @ self.lattice.vectors
            phase = amp * np.exp(1j * k @ R)
            H[:, bond.i, bond.j] += phase
            H[:, bond.j, bond.i] += np.conj(phase)
        return H

    def bands(self, kpts: ArrayLike) -> NDArray[np.float64]:
        return np.linalg.eigvalsh(self.bloch(kpts))


def fermi(energy: ArrayLike, mu: float, temperature: float) -> NDArray[np.float64]:
    """Fermi-Dirac distribution; ``temperature = 0`` gives a step function."""
    x = np.asarray(energy) - mu
    if temperature <= 0:
        return np.where(x < 0, 1.0, np.where(x > 0, 0.0, 0.5))
    return 0.5 * (1.0 - np.tanh(0.5 * x / temperature))


def correlations(
    lattice: Lattice,
    kpts: NDArray[np.float64],
    vecs: NDArray[np.complex128],
    occ: NDArray[np.float64],
    bonds: Iterable[Bond],
) -> NDArray[np.complex128]:
    """``<c^dagger_{i,0} c_{j,R}>`` for each bond (Eq. 26 of the paper).

    ``vecs[k]`` holds the eigenvectors as columns, ``occ[k, m]`` the occupation
    of band ``m``. On-site densities are obtained with ``Bond(i, i, (0, 0))``.
    """
    bonds = list(bonds)
    # G_k[i, j] = sum_m conj(V_im) V_jm f_m  = <c^dagger_ik c_jk>
    G = np.einsum("kim,km,kjm->kij", vecs.conj(), occ, vecs, optimize=True)
    i = np.array([b.i for b in bonds])
    j = np.array([b.j for b in bonds])
    R = np.array([b.R for b in bonds], dtype=float) @ lattice.vectors
    phase = np.exp(1j * kpts @ R.T)  # (Nk, Nb)
    return np.mean(G[:, i, j] * phase, axis=0)
