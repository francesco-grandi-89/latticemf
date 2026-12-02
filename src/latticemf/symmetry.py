"""Bond-order patterns generated from symmetry operations.

The figures of the paper specify a charge-bond order (CBO) by a few labelled
bonds (``Delta_1, Delta_2, ...``) and by the generating symmetries of the
pattern, each acting on the vector of order parameters, e.g.::

    C6 : (D1, D2, D3) -> (D3, D1, D2)
    R1 : (D1, D2, D3) -> (-D1*, D2, -D3*)

This module turns exactly that information into the full real-space pattern:
starting from the seed bonds, every symmetry is applied repeatedly until the
whole (super)cell is covered. If two different paths assign incompatible
values to the same bond a :class:`PatternConflict` is raised, which makes the
construction self-checking (e.g. the mirror plane can be added as a test).

Conventions
-----------
A value ``v`` attached to the directed bond ``a -> b`` (the arrow in the
figures) represents the term ``v c^dagger_b c_a + h.c.``, i.e. ``v`` is the
amplitude for hopping along the arrow. Reversing the arrow conjugates ``v``.

A symmetry ``g`` with order-parameter map ``T`` leaves the pattern invariant
when the value on bond ``g(b)`` evaluated at ``T(Delta)`` equals the value on
``b`` evaluated at ``Delta``.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .hamiltonian import TightBinding
from .lattice import Bond, Lattice

__all__ = [
    "Term",
    "DeltaMap",
    "SymmetryOp",
    "BondPattern",
    "PatternConflict",
    "rotation",
    "mirror",
    "translation",
]


_ITEM = re.compile(r"\s*([+-]?)\s*(\d+)\s*(\*?)\s*")


class PatternConflict(ValueError):
    """Raised when the symmetry operations are mutually inconsistent."""


# --------------------------------------------------------------------- algebra
@dataclass(frozen=True)
class Term:
    """``coeff * Delta_index`` (or ``coeff * conj(Delta_index)`` if ``conj``)."""

    index: int
    coeff: complex = 1.0
    conj: bool = False

    def __call__(self, delta: Sequence[complex]) -> complex:
        d = delta[self.index]
        return complex(self.coeff * (np.conj(d) if self.conj else d))

    @classmethod
    def parse(cls, value: Term | str | int) -> Term:
        """``Term``, 0-based index, or string like ``"-2*"`` (= ``-Delta_2^*``)."""
        if isinstance(value, Term):
            return value
        if isinstance(value, (int, np.integer)):
            return cls(int(value))
        m = _ITEM.fullmatch(value)
        if m is None:
            raise ValueError(f"cannot parse '{value}'")
        return cls(int(m.group(2)) - 1, -1.0 if m.group(1) == "-" else 1.0, m.group(3) == "*")

    def conjugate(self) -> Term:
        return Term(self.index, complex(np.conj(self.coeff)), not self.conj)

    def isclose(self, other: Term, tol: float = 1e-9) -> bool:
        return (
            self.index == other.index
            and self.conj == other.conj
            and abs(self.coeff - other.coeff) < tol
        )

    def __str__(self) -> str:
        sign = "-" if np.isclose(self.coeff, -1) else ("" if np.isclose(self.coeff, 1) else f"{self.coeff}*")
        return f"{sign}D{self.index + 1}{'*' if self.conj else ''}"


@dataclass(frozen=True)
class DeltaMap:
    """Action of a symmetry on the order parameters.

    ``(T Delta)_k = sign[k] * Delta_{source[k]}`` (conjugated if ``conj[k]``).
    Build it from the notation of the paper with :meth:`parse`.
    """

    source: tuple[int, ...]
    sign: tuple[complex, ...]
    conj: tuple[bool, ...]

    @classmethod
    def parse(cls, text: str) -> DeltaMap:
        """Parse e.g. ``"-1*, 2, -3*"`` meaning ``(-D1*, D2, -D3*)``."""
        source, sign, conj = [], [], []
        for item in text.replace("(", "").replace(")", "").split(","):
            m = _ITEM.fullmatch(item)
            if m is None:
                raise ValueError(f"cannot parse '{item}' in '{text}'")
            sign.append(-1.0 if m.group(1) == "-" else 1.0)
            source.append(int(m.group(2)) - 1)
            conj.append(m.group(3) == "*")
        if sorted(source) != list(range(len(source))):
            raise ValueError(f"'{text}' is not a permutation of the order parameters")
        return cls(tuple(source), tuple(sign), tuple(conj))

    @classmethod
    def identity(cls, n: int) -> DeltaMap:
        return cls(tuple(range(n)), (1.0,) * n, (False,) * n)

    def __call__(self, delta: Sequence[complex]) -> NDArray[np.complex128]:
        return np.array(
            [s * (np.conj(delta[k]) if c else delta[k]) for k, s, c in zip(self.source, self.sign, self.conj)]
        )

    def transport(self, term: Term) -> Term:
        """Value on ``g(b)`` given the value ``term`` on ``b``.

        If ``(T D)_k' = s D_k^(c)`` then ``D_k = (D'_k' / s)^(c)``; inserting
        this in ``term`` expresses the new value through ``D' = T D``.
        """
        kp = self.source.index(term.index)
        s, c = self.sign[kp], self.conj[kp]
        inv = 1.0 / (np.conj(s) if term.conj else s)
        return Term(kp, complex(term.coeff * inv), c != term.conj)


# -------------------------------------------------------------- symmetry ops
@dataclass(frozen=True)
class SymmetryOp:
    """Affine map ``r -> matrix @ (r - origin) + origin + shift`` with its
    action ``delta_map`` on the order parameters."""

    name: str
    matrix: NDArray[np.float64]
    origin: NDArray[np.float64]
    shift: NDArray[np.float64]
    delta_map: DeltaMap

    def __call__(self, r: ArrayLike) -> NDArray[np.float64]:
        r = np.asarray(r, dtype=float)
        return self.matrix @ (r - self.origin) + self.origin + self.shift


def rotation(angle: float, center: ArrayLike, delta_map: str | DeltaMap, name: str = "C") -> SymmetryOp:
    """Counter-clockwise rotation by ``angle`` (radians) around ``center``."""
    c, s = np.cos(angle), np.sin(angle)
    return SymmetryOp(name, np.array([[c, -s], [s, c]]), np.asarray(center, float), np.zeros(2), _dm(delta_map))


def mirror(normal: ArrayLike, point: ArrayLike, delta_map: str | DeltaMap, name: str = "MP") -> SymmetryOp:
    """Reflection through the line (plane) containing ``point`` orthogonal to ``normal``."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    matrix = np.eye(len(n)) - 2 * np.outer(n, n)
    return SymmetryOp(name, matrix, np.asarray(point, float), np.zeros(len(n)), _dm(delta_map))


def translation(vector: ArrayLike, delta_map: str | DeltaMap, name: str = "R") -> SymmetryOp:
    v = np.asarray(vector, float)
    return SymmetryOp(name, np.eye(len(v)), np.zeros(len(v)), v, _dm(delta_map))


def _dm(delta_map: str | DeltaMap) -> DeltaMap:
    return DeltaMap.parse(delta_map) if isinstance(delta_map, str) else delta_map


# ---------------------------------------------------------------- patterns
@dataclass
class BondPattern:
    """Order-parameter field on the bonds of a (super)lattice.

    ``terms[bond]`` is the value along the canonical orientation of ``bond``
    (``bond.i -> bond.j`` in the arrow convention of the module docstring).
    """

    lattice: Lattice
    terms: dict[Bond, Term]
    n_params: int
    name: str = ""

    # ------------------------------------------------------------ generation
    @classmethod
    def generate(
        cls,
        lattice: Lattice,
        seeds: Sequence[tuple[ArrayLike, ArrayLike, Term | str | int]],
        operations: Sequence[SymmetryOp],
        n_params: int,
        name: str = "",
        require_complete: bool = True,
    ) -> BondPattern:
        """Build the pattern from seed bonds and generating symmetries.

        Parameters
        ----------
        seeds:
            ``(tail, head, value)``: Cartesian positions of the two sites and
            the value along the arrow, either a :class:`Term`, a string such
            as ``"-2*"`` (meaning ``-Delta_2^*``) or a 0-based index.
        operations:
            Generating symmetries; their closure must map the lattice onto
            itself.
        n_params:
            Number of independent order parameters.
        """
        terms: dict[Bond, Term] = {}
        queue: deque[tuple[Bond, Term]] = deque()

        def assign(bond: Bond, term: Term) -> None:
            key, flipped = bond.canonical()
            term = term.conjugate() if flipped else term
            if key in terms:
                if not terms[key].isclose(term):
                    raise PatternConflict(f"{name}: bond {key} gets both {terms[key]} and {term}")
                return
            terms[key] = term
            queue.append((key, term))

        for tail, head, value in seeds:
            assign(_directed_bond(lattice, tail, head), Term.parse(value))
        while queue:
            bond, term = queue.popleft()
            tail = lattice.basis[bond.i]
            head = lattice.position(bond.j, bond.R)
            for op in operations:
                assign(_directed_bond(lattice, op(tail), op(head)), op.delta_map.transport(term))

        if require_complete:
            missing = [b for b in lattice.nearest_neighbors() if b not in terms]
            if missing:
                raise PatternConflict(f"{name}: {len(missing)} bonds not reached by the symmetries")
        return cls(lattice, terms, n_params, name)

    # ------------------------------------------------------------ evaluation
    def values(self, delta: Sequence[complex]) -> dict[Bond, complex]:
        """Complex value on each canonical bond for the given order parameters."""
        delta = np.asarray(delta, dtype=complex)
        if delta.shape != (self.n_params,):
            raise ValueError(f"expected {self.n_params} order parameters, got {delta.shape}")
        return {b: t(delta) for b, t in self.terms.items()}

    def tight_binding(self, delta: Sequence[complex]) -> TightBinding:
        """The term ``sum_bonds Delta . O`` of Eq. (3) as a :class:`TightBinding`.

        Value ``v`` on ``i -> j`` means ``v c^dagger_j c_i``, i.e. the
        amplitude ``conj(v)`` for the stored operator ``c^dagger_i c_j``.
        """
        return TightBinding(self.lattice, {b: np.conj(v) for b, v in self.values(delta).items()})

    @staticmethod
    def polar(psi: Sequence[float], phi: Sequence[float]) -> NDArray[np.complex128]:
        """``Delta_j = psi_j exp(i phi_j)``."""
        return np.asarray(psi, float) * np.exp(1j * np.asarray(phi, float))

    def check(self, op: SymmetryOp) -> bool:
        """True if the pattern is invariant under ``op`` (useful for tests)."""
        try:
            for bond, term in self.terms.items():
                tail = self.lattice.basis[bond.i]
                head = self.lattice.position(bond.j, bond.R)
                image = _directed_bond(self.lattice, op(tail), op(head))
                key, flipped = image.canonical()
                new = op.delta_map.transport(term)
                new = new.conjugate() if flipped else new
                if key not in self.terms or not self.terms[key].isclose(new):
                    return False
        except ValueError:
            return False
        return True


def _directed_bond(lattice: Lattice, tail: ArrayLike, head: ArrayLike) -> Bond:
    s1, R1 = lattice.locate(_wrap(lattice, tail))
    s2, R2 = lattice.locate(np.asarray(head) - np.asarray(tail) + _wrap(lattice, tail))
    return Bond(s1, s2, tuple(b - a for a, b in zip(R1, R2)))


def _wrap(lattice: Lattice, r: ArrayLike) -> NDArray[np.float64]:
    """Translate ``r`` back into the home cell (positions only, not sites)."""
    frac = lattice.to_fractional(r)
    return (frac - np.floor(frac + 1e-7)) @ lattice.vectors
