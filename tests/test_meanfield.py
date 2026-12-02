import numpy as np
import pytest

from latticemf import ExtendedHubbard, Lattice, MeanFieldSolver, TightBinding, kagome
from latticemf.analysis import point_symmetries
from latticemf.kagome_patterns import PAPER_CONFIGS, TABLE_II, pattern


def test_noninteracting_limit():
    lat = kagome().supercell(2 * np.eye(2))
    res = MeanFieldSolver(ExtendedHubbard(lat), nk=16).solve()
    assert res.converged
    assert np.allclose(res.density, 5 / 6, atol=1e-10)
    assert abs(res.mu) < 1e-3  # p-type van Hove singularity at E = 0


def test_filling_and_free_energy_without_interaction():
    lat = kagome()
    solver = MeanFieldSolver(ExtendedHubbard(lat), electrons_per_site=0.5, nk=24, temperature=1e-3)
    res = solver.solve()
    assert np.isclose(res.density.sum(), 0.5 * lat.n_sites, atol=1e-8)
    # Without interaction F equals the band energy of the occupied states.
    e = TightBinding.uniform(lat).bands(solver.kpts)
    occ = 0.5 * (1 - np.tanh(0.5 * (e - res.mu) / 1e-3))
    assert np.isclose(res.free_energy, 2 * np.sum(e * occ) / len(solver.kpts), atol=1e-3)


def test_honeycomb_neel_order():
    """Generic lattice: Hartree-Fock Neel state of graphene for U > 2.23 t."""
    a = np.array([[1.5, np.sqrt(3) / 2], [1.5, -np.sqrt(3) / 2]])
    honeycomb = Lattice.from_fractional(a, [[1 / 3, 1 / 3], [2 / 3, 2 / 3]])
    res = MeanFieldSolver(ExtendedHubbard(honeycomb, U=4.0), electrons_per_site=1.0, nk=36).solve(noise=0.05, seed=1)
    m = res.magnetization
    assert res.converged
    assert np.isclose(m[0], -m[1]) and abs(m[0]) > 0.3


@pytest.mark.parametrize("panel", ["1e", "2e", "3d"])
def test_table_II(panel):
    """Point symmetries of selected mean-field solutions (Table II)."""
    name, psi, phi = PAPER_CONFIGS[panel]
    p = pattern(name)
    model = ExtendedHubbard(p.lattice, U=1.5, V=0.8, field=p.tight_binding(p.polar(psi, phi)))
    # nk = 15: meshes containing both M and K (e.g. 12, 18) put degenerate
    # levels exactly at the Fermi energy, which can break the symmetry at T -> 0.
    res = MeanFieldSolver(model, nk=15).solve()
    assert res.converged
    assert np.isclose(res.density.mean(), 5 / 6)
    assert point_symmetries(res, tol=1e-4) == TABLE_II[panel]


def test_currents_are_conserved():
    """Kirchhoff: the net current out of every site vanishes."""
    name, psi, phi = PAPER_CONFIGS["2e"]
    p = pattern(name)
    model = ExtendedHubbard(p.lattice, U=1.5, V=0.8, field=p.tight_binding(p.polar(psi, phi)))
    res = MeanFieldSolver(model, nk=12).solve()
    net = np.zeros(p.lattice.n_sites)
    for b, j in zip(res.bonds, res.currents):
        net[b.i] -= j
        net[b.j] += j
    assert np.abs(res.currents).max() > 1e-2
    assert np.allclose(net, 0, atol=1e-6)


def test_solve_best_finds_lower_free_energy():
    """The multi-start search never returns a higher free energy (Fig. 1d)."""
    name, psi, phi = PAPER_CONFIGS["1d"]
    p = pattern(name)
    model = ExtendedHubbard(p.lattice, U=1.5, V=0.8, field=p.tight_binding(p.polar(psi, phi)))
    solver = MeanFieldSolver(model, nk=15, max_iter=4000)
    sym, best = solver.solve(), solver.solve_best(n_starts=4, seed=0)
    assert best.converged
    assert best.free_energy <= sym.free_energy + 1e-10
