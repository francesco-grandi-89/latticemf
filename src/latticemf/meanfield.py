"""Self-consistent Hartree-Fock for the extended Hubbard model.

Model (Eqs. 2-3 of the paper)::

    H = sum_<ij>,s h_ij c^dagger_is c_js + U sum_i n_i,up n_i,dn + V sum_<ij> n_i n_j

where ``h_ij`` contains the uniform hopping ``-t`` plus any external bond field
(e.g. a charge-bond-order pattern). The interactions are decoupled as in
Eqs. (22)-(23) of the Supplemental Material, keeping spin-diagonal averages:

* Hartree:  ``U <n_i,-s>`` and ``V sum_j <n_j>`` on site ``i``;
* Fock:     ``-V <c^dagger_js c_is>`` as an extra hopping on each bond.

The variational parameters are the densities ``<n_is>`` and the bond averages
``<c^dagger_is c_js>`` on the nearest-neighbour bonds of the unit cell; for the
2x2 kagome cell these are 24 real + 48 complex numbers, as in the paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from .hamiltonian import TightBinding, correlations, fermi
from .lattice import Bond, Lattice

__all__ = ["ExtendedHubbard", "MeanFieldSolver", "MeanFieldResult"]


@dataclass
class ExtendedHubbard:
    """Extended Hubbard model with an optional external bond field.

    Parameters
    ----------
    lattice:
        Lattice (typically a supercell) defining the unit cell.
    t:
        Nearest-neighbour hopping, ``H_0 = -t sum (c^dagger c + h.c.)``.
    U, V:
        On-site and nearest-neighbour density-density interactions.
    field:
        Extra single-particle terms, e.g. ``pattern.tight_binding(delta)``.
    """

    lattice: Lattice
    t: float = 1.0
    U: float = 0.0
    V: float = 0.0
    field: TightBinding | None = None

    def __post_init__(self) -> None:
        self.bonds: list[Bond] = self.lattice.nearest_neighbors()
        kinetic = TightBinding.uniform(self.lattice, self.t)
        self.kinetic = kinetic + self.field if self.field is not None else kinetic
        # neighbour list for the Hartree term of V
        n = self.lattice.n_sites
        self._incidence = np.zeros((n, n))
        for b in self.bonds:
            self._incidence[b.i, b.j] += 1
            self._incidence[b.j, b.i] += 1


@dataclass
class MeanFieldResult:
    """Converged (or last) mean-field state."""

    model: ExtendedHubbard
    density_spin: NDArray[np.float64]  # (2, n_sites)
    bond_spin: NDArray[np.complex128]  # (2, n_bonds): <c^dagger_is c_js>
    mu: float
    free_energy: float
    converged: bool
    n_iter: int
    history: list[float] = field(default_factory=list)

    @property
    def lattice(self) -> Lattice:
        return self.model.lattice

    @property
    def bonds(self) -> list[Bond]:
        return self.model.bonds

    @property
    def density(self) -> NDArray[np.float64]:
        """Total occupation ``<n_i>`` per site."""
        return self.density_spin.sum(axis=0)

    @property
    def magnetization(self) -> NDArray[np.float64]:
        return 0.5 * (self.density_spin[0] - self.density_spin[1])

    @property
    def bond_correlation(self) -> NDArray[np.complex128]:
        """``sum_s <c^dagger_is c_js>`` on each bond."""
        return self.bond_spin.sum(axis=0)

    @property
    def currents(self) -> NDArray[np.float64]:
        """Particle current from ``bond.i`` to ``bond.j`` (summed over spin).

        ``J_{i->j} = 2 Im(h_ij <c^dagger_i c_j>)``; the Fock part of the
        hopping does not contribute since ``-V <c^dagger_j c_i><c^dagger_i c_j>``
        is real.
        """
        h = np.array([self.model.kinetic.hopping(b) for b in self.bonds])
        return 2 * np.imag(h * self.bond_correlation)


class MeanFieldSolver:
    """Fixed-point iteration of the Hartree-Fock equations at fixed filling.

    Parameters
    ----------
    model:
        The :class:`ExtendedHubbard` model.
    electrons_per_site:
        Average number of electrons per site (5/6 at the p-type van Hove
        filling of the kagome lattice: 2.5 electrons every three sites).
    nk:
        k-points per reciprocal direction of the (super)cell Brillouin zone.
    temperature:
        Smearing temperature (use a small value to mimic T = 0).
    mixing:
        Linear mixing parameter ``x_new = (1 - mixing) x_old + mixing x_out``.
    """

    def __init__(
        self,
        model: ExtendedHubbard,
        electrons_per_site: float = 5 / 6,
        nk: int = 24,
        temperature: float = 1e-3,
        mixing: float = 0.5,
        tol: float = 1e-8,
        max_iter: int = 2000,
    ) -> None:
        self.model = model
        self.lattice = model.lattice
        self.n_electrons = electrons_per_site * self.lattice.n_sites
        self.kpts = self.lattice.kmesh(nk)
        self.temperature = temperature
        self.mixing = mixing
        self.tol = tol
        self.max_iter = max_iter
        self._h0 = model.kinetic.bloch(self.kpts)  # (Nk, n, n), spin independent
        R = np.array([b.R for b in model.bonds], float) @ self.lattice.vectors
        self._phase = np.exp(1j * self.kpts @ R.T)  # (Nk, n_bonds)
        self._bi = np.array([b.i for b in model.bonds])
        self._bj = np.array([b.j for b in model.bonds])

    # ----------------------------------------------------------- one step
    def bloch(self, density_spin: NDArray, bond_spin: NDArray) -> NDArray[np.complex128]:
        """Mean-field Bloch Hamiltonians, shape ``(2, Nk, n, n)``."""
        m = self.model
        n_tot = density_spin.sum(axis=0)
        H = np.repeat(self._h0[None], 2, axis=0)
        n = self.lattice.n_sites
        for s in range(2):
            onsite = m.U * density_spin[1 - s] + m.V * self.model._incidence @ n_tot
            diag = np.arange(n)
            H[s][:, diag, diag] += onsite
            # Fock: -V <c^dagger_j c_i> c^dagger_i c_j  =  -V conj(chi_ij) c^dagger_i c_j
            amp = -m.V * np.conj(bond_spin[s])[None, :] * self._phase  # (Nk, nb)
            np.add.at(H[s], (slice(None), self._bi, self._bj), amp)
            np.add.at(H[s], (slice(None), self._bj, self._bi), np.conj(amp))
        return H

    def _chemical_potential(self, energies: NDArray) -> float:
        T = max(self.temperature, 1e-12)

        def excess(mu: float) -> float:
            return fermi(energies, mu, T).sum() / len(self.kpts) - self.n_electrons

        lo, hi = energies.min() - 1.0, energies.max() + 1.0
        return brentq(excess, lo, hi, xtol=1e-13)

    def step(self, density_spin: NDArray, bond_spin: NDArray):
        """One application of the self-consistency map (Eq. 26)."""
        H = self.bloch(density_spin, bond_spin)
        energies, vecs = np.linalg.eigh(H)  # (2, Nk, n), (2, Nk, n, n)
        mu = self._chemical_potential(energies)
        occ = fermi(energies, mu, self.temperature)
        new_n = np.empty_like(density_spin)
        new_b = np.empty_like(bond_spin)
        for s in range(2):
            dens = np.einsum("kim,km,kim->i", vecs[s].conj(), occ[s], vecs[s], optimize=True).real
            new_n[s] = dens / len(self.kpts)
            new_b[s] = correlations(self.lattice, self.kpts, vecs[s], occ[s], self.model.bonds)
        free = self._free_energy(energies, mu, density_spin, bond_spin)
        return new_n, new_b, mu, free

    def _free_energy(self, energies, mu, density_spin, bond_spin) -> float:
        """Eqs. (27)-(28): grand potential + mu N + double-counting terms."""
        T = self.temperature
        x = energies - mu
        if T > 0:
            omega = np.minimum(x, 0) - T * np.log1p(np.exp(-np.abs(x) / T))
        else:
            omega = np.minimum(x, 0)
        m = self.model
        n_tot = density_spin.sum(axis=0)
        f_mf = (
            -m.U * np.sum(density_spin[0] * density_spin[1])
            - m.V * np.sum(n_tot[self._bi] * n_tot[self._bj])
            + m.V * np.sum(np.abs(bond_spin) ** 2)
        )
        return float(omega.sum() / len(self.kpts) + mu * self.n_electrons + f_mf)

    # ------------------------------------------------------------ driver
    def initial_guess(self, noise: float = 0.0, seed: int | None = None) -> tuple[NDArray, NDArray]:
        """Non-interacting solution of the model, optionally perturbed."""
        free = ExtendedHubbard(self.lattice, self.model.t, 0.0, 0.0, self.model.field)
        solver = MeanFieldSolver(free, self.n_electrons / self.lattice.n_sites, temperature=self.temperature)
        solver.kpts, solver._h0, solver._phase = self.kpts, self._h0, self._phase
        zeros_n = np.zeros((2, self.lattice.n_sites))
        zeros_b = np.zeros((2, len(self.model.bonds)), complex)
        n0, b0, *_ = solver.step(zeros_n, zeros_b)
        if noise:
            rng = np.random.default_rng(seed)
            n0 = n0 + noise * rng.standard_normal(n0.shape)
            b0 = b0 + noise * (rng.standard_normal(b0.shape) + 1j * rng.standard_normal(b0.shape))
        return n0, b0

    def solve(
        self,
        initial: tuple[NDArray, NDArray] | None = None,
        noise: float = 0.0,
        seed: int | None = None,
        verbose: bool = False,
    ) -> MeanFieldResult:
        """Iterate to self-consistency and return the final state."""
        n, b = initial if initial is not None else self.initial_guess(noise, seed)
        n, b = np.array(n, float), np.array(b, complex)
        history: list[float] = []
        converged = False
        mu = free = np.nan
        for it in range(1, self.max_iter + 1):
            n_out, b_out, mu, free = self.step(n, b)
            err = max(np.abs(n_out - n).max(), np.abs(b_out - b).max())
            history.append(float(err))
            if verbose and (it % 50 == 0 or err < self.tol):
                print(f"iter {it:4d}  residual {err:.2e}  F = {free:.10f}")
            n = (1 - self.mixing) * n + self.mixing * n_out
            b = (1 - self.mixing) * b + self.mixing * b_out
            if err < self.tol:
                converged = True
                n, b = n_out, b_out
                break
        # free energy and mu of the final state
        _, _, mu, free = self.step(n, b)
        return MeanFieldResult(self.model, n, b, mu, free, converged, it, history)

    def solve_best(
        self,
        n_starts: int = 8,
        noise: float = 0.05,
        seed: int = 0,
        include_symmetric: bool = True,
    ) -> MeanFieldResult:
        """Lowest free-energy solution among several initial guesses.

        The Hartree-Fock equations have many stationary points: starting from
        the symmetric (non-interacting) state the iteration keeps all of its
        symmetries, while the true minimum may break some of them
        spontaneously. This runs the symmetric start plus ``n_starts``
        randomly perturbed ones and returns the converged state with the
        lowest free energy (Eq. 27).
        """
        rng = np.random.default_rng(seed)
        candidates = [self.solve()] if include_symmetric else []
        for _ in range(n_starts):
            candidates.append(self.solve(noise=noise, seed=int(rng.integers(2**31))))
        converged = [r for r in candidates if r.converged] or candidates
        return min(converged, key=lambda r: r.free_energy)
