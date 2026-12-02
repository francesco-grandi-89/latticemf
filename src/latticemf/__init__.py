"""latticemf: lattices, tight-binding models and Hartree-Fock on any 2D lattice.

The package is organised in independent layers:

* :mod:`latticemf.lattice`      - Bravais lattice + basis, supercells, neighbours
* :mod:`latticemf.hamiltonian`  - real-space tight-binding models and Bloch matrices
* :mod:`latticemf.symmetry`     - bond patterns generated from symmetry operations
* :mod:`latticemf.meanfield`    - self-consistent Hartree-Fock (extended Hubbard)
* :mod:`latticemf.analysis`     - point-group analysis of mean-field solutions
* :mod:`latticemf.plotting`     - real-space pictures
* :mod:`latticemf.kagome_patterns` - the charge-bond orders of Grandi et al. (2023)
"""

from .hamiltonian import TightBinding, correlations, fermi
from .lattice import Bond, Lattice, Supercell, kagome
from .meanfield import ExtendedHubbard, MeanFieldResult, MeanFieldSolver
from .symmetry import BondPattern, DeltaMap, PatternConflict, SymmetryOp, Term, mirror, rotation, translation

__all__ = [
    "Bond",
    "BondPattern",
    "DeltaMap",
    "ExtendedHubbard",
    "Lattice",
    "MeanFieldResult",
    "MeanFieldSolver",
    "PatternConflict",
    "Supercell",
    "SymmetryOp",
    "Term",
    "TightBinding",
    "correlations",
    "fermi",
    "kagome",
    "mirror",
    "rotation",
    "translation",
]

__version__ = "0.1.0"
