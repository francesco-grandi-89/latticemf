# latticemf — charge-bond orders of kagome metals

Clean, tested Python code that reproduces the mean-field results of

> F. Grandi, A. Consiglio, M. A. Sentef, R. Thomale, D. M. Kennes,
> **Theory of nematic charge orders in kagome metals**,
> [Phys. Rev. B 107, 155131 (2023)](https://doi.org/10.1103/PhysRevB.107.155131) · [arXiv:2302.01615](https://arxiv.org/abs/2302.01615)

The code is written as a small, general library: lattices are defined only by
their primitive vectors and atomic positions, so the same tight-binding and
Hartree-Fock machinery works on any 2D lattice (the kagome patterns of the
paper are one application; a honeycomb example is included).

![Fig. 2 — tri-hexagonal charge-bond order](figures/fig2.png)

## What it does

* **Lattice & Hamiltonian** — `Lattice(vectors, basis)` builds neighbour shells,
  arbitrary supercells (`2x2`, `√3x√3`, …) and Monkhorst-Pack meshes;
  `TightBinding` stores a real-space model as `{Bond: amplitude}` and returns
  vectorised Bloch Hamiltonians.
* **Symmetry-generated bond orders** — a charge-bond order (CBO) is specified
  exactly as in the figure captions of the paper: a few labelled bonds plus the
  generating symmetries and their action on the order parameters, e.g.
  `C6: (Δ1, Δ2, Δ3) → (Δ3, Δ1, Δ2)`, `R1: (Δ1, Δ2, Δ3) → (−Δ1*, Δ2, −Δ3*)`.
  The whole pattern is generated automatically, and the construction is
  self-checking: inconsistent symmetry data raise a `PatternConflict`.
* **Mean-field solver** — self-consistent Hartree-Fock for the extended Hubbard
  model (Eqs. 2-3 and Supplemental Eqs. 22-28): on-site `U`, nearest-neighbour
  `V` with Hartree and Fock (bond) channels, spin-resolved, fixed filling,
  free energy, bond currents.
* **Analysis & plots** — automatic point-group analysis of a solution (mirror,
  C3, C2 with and without currents) and real-space figures in the style of the
  paper.

## Installation

```bash
git clone https://github.com/francesco-grandi-89/latticemf.git
cd latticemf
pip install -e ".[dev]"
pytest            # 35 tests, ~15 s
```

Requirements: Python ≥ 3.10, NumPy, SciPy, Matplotlib.

## Quick start

```python
import numpy as np
from latticemf import Lattice, TightBinding, ExtendedHubbard, MeanFieldSolver

# Any lattice: primitive vectors (rows) + atomic positions (fractional)
kagome = Lattice.from_fractional(
    [[2.0, 0.0], [1.0, np.sqrt(3)]],
    [[0, 0], [0.5, 0], [0, 0.5]],
)
cell = kagome.supercell([[2, 0], [0, 2]])        # 12 sites, 24 bonds

tb = TightBinding.uniform(kagome, t=1.0)          # H0 = -t Σ c†c
bands = tb.bands(kagome.kmesh(60))               # (Nk, 3)

model = ExtendedHubbard(cell, t=1.0, U=1.5, V=0.8)
result = MeanFieldSolver(model, electrons_per_site=5/6, nk=24).solve()
print(result.density, result.free_energy)
```

A charge-bond order from the paper, with its mean-field solution:

```python
from latticemf.kagome_patterns import pattern
from latticemf.plotting import plot_meanfield

p = pattern("trh_c")                               # Fig. 2c
delta = p.polar(psi=[0.3, 0.3, 0.3], phi=[2.4, 0.7, 0.7])
model = ExtendedHubbard(p.lattice, U=1.5, V=0.8, field=p.tight_binding(delta))
result = MeanFieldSolver(model).solve()
plot_meanfield(result)                             # Fig. 2f
```

Defining a new pattern takes a few lines — this is the whole definition of the
tri-hexagonal order of Fig. 2a:

```python
from latticemf import BondPattern, rotation, mirror, translation

a1, a2 = kagome.vectors
s = np.sqrt(3) / 2
hexagon_centre = (0.5, 3 * s)
trh_a = BondPattern.generate(
    cell,
    seeds=[((0.5, s), (1.0, 0.0), "1")],          # one bond carrying +Δ1
    operations=[
        translation(a1, "-1*, 2, -3*"),
        translation(a2, "-1*, -2*, 3"),
        rotation(np.pi / 3, hexagon_centre, "3, 1, 2"),
        mirror((1, 0), hexagon_centre, "3*, 2*, 1*"),
    ],
    n_params=3,
)
```

## Reproducing the paper

```bash
python examples/reproduce_paper.py --out figures   # ~20 s
```

writes `figures/fig1.png … fig3.png` (top row: pattern; bottom row: occupation,
bond strength and currents at `U = 1.5`, `V = 0.8`, filling 5/6) and
`figures/table_II.md`, which compares the point symmetries of every solution
with the 2x2 entries of Table II of the paper:

| panel | pattern | mirror | C3 | C2 | matches Table II |
|---|---|---|---|---|---|
| 1d | `hex_a` | ✗ | ✓ | ✓ | yes |
| 1e | `hex_b` | ✓ | ✓ | ✗ | yes |
| 1f | `hex_c` | ✗ | ✓ | ✓ | yes |
| 2d | `trh_a` | ✗ | ✓ | ✓ | yes |
| 2e | `trh_b` | ✓ | ✗ | ✗ | yes |
| 2f | `trh_c` | ✗ | ✗ | ✓ | yes |
| 3d | `sod_a` | ✗ | ✗ | ✓ | yes |
| 3e | `sod_b` | ✗ | ✗ | ✗ | yes |
| 3f | `sod_c` | ✗ | ✗ | ✓ | yes |

`examples/honeycomb_neel.py` runs the same solver on the honeycomb Hubbard
model and recovers the Hartree-Fock Néel transition at `U ≈ 2.2 t`.

## Conventions and notes

* Hopping: `H0 = −t Σ (c†_i c_j + h.c.)` with `t = 1`; a value `v` on the arrow
  `a → b` adds `v c†_b c_a + h.c.` (positive imaginary part along the arrow, as
  in the figures). The Bloch Hamiltonian uses the cell gauge.
* All nine patterns were checked bond by bond against the published
  figures (line style = sign of the real part, arrow = sign of the imaginary
  part), using the same field of view as the paper.
* The relations between `Δ4, Δ5, Δ6` and `Δ1, Δ2, Δ3` in the captions of Figs. 1
  and 3 are attached to the seed bonds and propagate to their whole symmetry
  orbit. (Applying them label by label is not compatible with C6 and would
  break the C3 symmetry of Figs. 1e-f reported in Table II.) For Fig. 1b the
  drawn figure requires `Δ5 → −Δ2*` (along A'→B'), as in panels (a) and (c);
  the caption prints `Δ2*`. For the purely imaginary `Δ` of Fig. 1e the two
  are identical.
* Fig. 3a: we use `Δ5 = −Δ2` instead of the `−Δ2*` printed in the caption.
  With `−Δ2*`, the purely imaginary `Δ2` of Fig. 3d gives a
  translation-invariant field (all horizontal bonds equal) and no
  tri-hexagonal modulation; with `−Δ2` the 2x2 tri-hexagonal state of Fig. 3d
  is recovered. (This reverses the drawn arrows on the orbit of the `Δ5` bond
  in panel 3a.)
* Some mean-field panels of the paper are drawn with a different origin
  (e.g. 1d and 2d are translated by the primitive vector `a2` with respect to
  1a and 2a); the solutions are the same up to that lattice translation.
* The Hartree-Fock equations have several stationary solutions. The script
  starts from the symmetric (non-interacting) state; `MeanFieldSolver.solve_best`
  adds random initial guesses and returns the lowest free energy. Some panels
  have lower free-energy solutions that break further symmetries
  spontaneously; the figures show the solutions reached from the symmetric
  start, as in the paper.
* Numerics: `T = 10⁻³` smearing and `nk = 24` per direction of the supercell
  Brillouin zone. Meshes containing both the M and K points (e.g. `nk = 12, 18`)
  put degenerate levels exactly at the Fermi energy and can spuriously break
  the symmetry at very low temperature; use `nk = 15, 24` or a larger `T`.

## Layout

```
src/latticemf/
  lattice.py          Lattice, Supercell, Bond, neighbour shells, k-meshes
  hamiltonian.py      TightBinding, Bloch matrices, Fermi function, <c†c>
  symmetry.py         DeltaMap, SymmetryOp, BondPattern.generate
  meanfield.py        ExtendedHubbard, MeanFieldSolver, MeanFieldResult
  analysis.py         point-group analysis of solutions
  plotting.py         pattern / mean-field figures
  kagome_patterns.py  the nine 2x2 patterns and parameters of the paper
examples/             reproduce_paper.py, honeycomb_neel.py
tests/                pytest suite
```

## Citation

If you use this code, please cite the paper above.

## License

MIT
