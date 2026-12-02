import numpy as np
import pytest

from latticemf import BondPattern, DeltaMap, PatternConflict, Term, kagome, rotation, translation
from latticemf.kagome_patterns import HEX, PATTERNS, _SPECS, pattern


def test_delta_map_parse_and_apply():
    T = DeltaMap.parse("(-1*, 2, -3*)")
    d = np.array([1 + 2j, 3 + 4j, 5 + 6j])
    assert np.allclose(T(d), [-(1 - 2j), 3 + 4j, -(5 - 6j)])


def test_transport_is_consistent_with_the_map():
    """t_{g b}(T D) must equal t_b(D) for random D."""
    rng = np.random.default_rng(0)
    for text in ["3, 1, 2", "3*, 1*, 2*", "-1*, 2, -3*", "-2, 3*, 1"]:
        T = DeltaMap.parse(text)
        for term in [Term(0), Term(1, -1.0, True), Term(2, 1j, False)]:
            d = rng.normal(size=3) + 1j * rng.normal(size=3)
            assert np.isclose(T.transport(term)(T(d)), term(d))


def test_term_parse():
    assert Term.parse("-2*") == Term(1, -1.0, True)
    assert Term.parse(0) == Term(0)


@pytest.mark.parametrize("name", PATTERNS)
def test_patterns_cover_the_cell_and_are_symmetric(name):
    p = pattern(name)
    assert set(p.terms) == set(p.lattice.nearest_neighbors())
    _, _, ops = _SPECS[name]()
    assert all(p.check(op) for op in ops)


def test_wrong_rotation_sense_is_detected():
    """Fig. 2a only closes for the counter-clockwise C6 of the caption."""
    lat = kagome().supercell(2 * np.eye(2))
    a1, a2 = kagome().vectors
    s = np.sqrt(3) / 2
    seeds = [((0.5, s), (1.0, 0.0), "1")]
    ops = [translation(a1, "-1*, 2, -3*"), translation(a2, "-1*, -2*, 3")]
    BondPattern.generate(lat, seeds, ops + [rotation(np.pi / 3, HEX, "3, 1, 2")], 3)
    with pytest.raises(PatternConflict):
        BondPattern.generate(lat, seeds, ops + [rotation(-np.pi / 3, HEX, "3, 1, 2")], 3)


def test_time_reversal_conjugates_the_field():
    p = pattern("trh_a")
    d = p.polar([0.3] * 3, [0.4, 1.1, 2.0])
    h1, h2 = p.tight_binding(d), p.tight_binding(np.conj(d))
    for b in p.terms:
        assert np.isclose(h1.hopping(b), np.conj(h2.hopping(b)))
