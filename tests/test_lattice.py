import numpy as np
import pytest

from latticemf import Bond, Lattice, kagome


def honeycomb() -> Lattice:
    a = np.array([[1.5, np.sqrt(3) / 2], [1.5, -np.sqrt(3) / 2]])
    return Lattice.from_fractional(a, [[1 / 3, 1 / 3], [2 / 3, 2 / 3]])


def test_reciprocal_vectors():
    lat = kagome()
    assert np.allclose(lat.vectors @ lat.reciprocal_vectors.T, 2 * np.pi * np.eye(2))


@pytest.mark.parametrize(
    "lattice, n_bonds, coordination",
    [(kagome(), 6, 4), (honeycomb(), 3, 3)],
)
def test_nearest_neighbours(lattice, n_bonds, coordination):
    bonds = lattice.nearest_neighbors()
    assert len(bonds) == n_bonds
    count = np.zeros(lattice.n_sites)
    for b in bonds:
        count[b.i] += 1
        count[b.j] += 1
        assert np.isclose(np.linalg.norm(lattice.bond_vector(b)), np.linalg.norm(lattice.bond_vector(bonds[0])))
    assert np.all(count == coordination)


def test_bonds_are_canonical_and_unique():
    bonds = kagome().neighbor_shells(2)
    flat = [b for shell in bonds for b in shell]
    assert len(flat) == len(set(flat))
    assert all(b.canonical()[0] == b for b in flat)


def test_canonical_orientation():
    b = Bond(1, 0, (1, 0))
    key, flipped = b.canonical()
    assert flipped and key == Bond(0, 1, (-1, 0))


@pytest.mark.parametrize("matrix, n_sites, n_bonds", [([[2, 0], [0, 2]], 12, 24), ([[2, -1], [1, 1]], 9, 18)])
def test_supercells(matrix, n_sites, n_bonds):
    sc = kagome().supercell(matrix)
    assert sc.n_sites == n_sites
    assert len(sc.nearest_neighbors()) == n_bonds
    assert np.isclose(sc.cell_volume, kagome().cell_volume * n_sites / 3)


def test_locate_roundtrip():
    sc = kagome().supercell(2 * np.eye(2))
    for s in range(sc.n_sites):
        R = (1, -2)
        assert sc.locate(sc.position(s, R)) == (s, R)
    with pytest.raises(ValueError):
        sc.locate([0.1, 0.1])
