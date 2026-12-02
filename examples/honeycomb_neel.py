"""The same machinery on a different lattice: Neel order of the honeycomb
Hubbard model at half filling (Hartree-Fock critical value U_c ~ 2.23 t).

    python examples/honeycomb_neel.py
"""

import numpy as np

from latticemf import ExtendedHubbard, Lattice, MeanFieldSolver

# Primitive vectors and the two atoms of the honeycomb lattice (fractional).
vectors = np.array([[1.5, np.sqrt(3) / 2], [1.5, -np.sqrt(3) / 2]])
honeycomb = Lattice.from_fractional(vectors, [[1 / 3, 1 / 3], [2 / 3, 2 / 3]], labels=["A", "B"])

print(" U/t   staggered magnetisation")
for U in np.arange(1.5, 4.01, 0.5):
    model = ExtendedHubbard(honeycomb, t=1.0, U=U)
    solver = MeanFieldSolver(model, electrons_per_site=1.0, nk=48, temperature=1e-3)
    result = solver.solve(noise=0.05, seed=1)  # small random spin imbalance as a seed
    m = result.magnetization
    print(f"{U:4.1f}   {0.5 * abs(m[0] - m[1]):.4f}   (converged: {result.converged})")
