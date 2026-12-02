import numpy as np

from latticemf import Bond, TightBinding, kagome
from latticemf.hamiltonian import fermi


def test_bloch_is_hermitian():
    lat = kagome().supercell(2 * np.eye(2))
    tb = TightBinding.uniform(lat)
    tb.add_hopping(lat.nearest_neighbors()[3], 0.3j)
    H = tb.bloch(lat.kmesh(5))
    assert np.allclose(H, np.conj(np.swapaxes(H, 1, 2)))


def test_kagome_band_structure():
    lat = kagome()
    tb = TightBinding.uniform(lat, t=1.0)
    e = tb.bands(lat.kmesh(30))
    assert np.isclose(e.min(), -4.0)  # bottom of the band at Gamma
    assert np.allclose(e[:, 2], 2.0)  # flat band
    M = 0.5 * lat.reciprocal_vectors[0]
    assert np.allclose(tb.bands(M), [[-2.0, 0.0, 2.0]])  # van Hove points at M


def test_supercell_preserves_spectrum():
    """Folding: the 2x2 supercell has the same density of states."""
    prim, sc = kagome(), kagome().supercell(2 * np.eye(2))
    e_prim = np.sort(TightBinding.uniform(prim).bands(prim.kmesh(16)).ravel())
    e_sc = np.sort(TightBinding.uniform(sc).bands(sc.kmesh(8)).ravel())
    assert np.allclose(e_prim, e_sc)


def test_hopping_orientation():
    tb = TightBinding(kagome())
    b = Bond(0, 1, (0, 0))
    tb.add_hopping(b.reversed(), 1j)
    assert np.isclose(tb.hopping(b), -1j)
    assert np.isclose(tb.hopping(b.reversed()), 1j)


def test_fermi_limits():
    assert np.allclose(fermi([-1, 0, 1], 0.0, 0.0), [1, 0.5, 0])
    assert np.allclose(fermi([-1, 1], 0.0, 1e-3), [1, 0])
