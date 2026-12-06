"""Tests for Simulation calculations: density of states and edge states."""

import numpy as np
import pytest

from gsim.ham import DisorderType, Hamiltonian
from gsim.sim import Simulation
from gsim.solvers import Solver


def radial_dos(ham, energies, sigma, q_max_qc=4.0, points=20000):
    """
    Reference DOS for an isotropic spectrum (no field): integrate
    2 pi q dq / (2 pi)^2 along one direction, same Gaussian broadening.
    """
    q = np.linspace(0, q_max_qc * ham.qc, points)
    dq = q[1] - q[0]
    evals = Solver(ham).evals_at(q, np.zeros_like(q)) / ham.hop[1]
    weight = (q * dq * ham.a**2 / (2 * np.pi))[:, None]
    gauss = np.exp(-0.5 * ((energies[:, None, None] - evals) / sigma) ** 2)
    return (weight * gauss).sum(axis=(1, 2)) / (sigma * np.sqrt(2 * np.pi))


# --- Density of states ---------------------------------------------------


def test_dos_runs_and_returns_grid():
    # Regression: dos() used to raise AttributeError on ham.gamma_1.
    dos = Simulation(Hamiltonian(n=2)).dos(energy_range=0.5, steps=51, q_steps=51)
    assert dos.energies.shape == dos.dos.shape == (51,)
    assert dos.energies[0] == -0.5 and dos.energies[-1] == 0.5
    assert dos.max_e == 0.5
    assert np.all(dos.dos >= 0)


def test_dos_monolayer_is_linear():
    # Single layer: g = |eps| (q_c a)^2 / (2 pi) in units of 1 / (gamma_1 a^2).
    ham = Hamiltonian(n=1)
    dos = Simulation(ham).dos(energy_range=1.0, steps=101)
    mask = np.abs(dos.energies) > 0.3
    expected = np.abs(dos.energies[mask]) * (ham.qc * ham.a) ** 2 / (2 * np.pi)
    np.testing.assert_allclose(dos.dos[mask], expected, rtol=0.01)


def test_dos_bilayer_low_energy():
    # Low band of a bilayer: eps = sqrt(1/4 + k^2) - 1/2 with k = q / q_c,
    # so g = (1 + 2 eps) (q_c a)^2 / (4 pi).
    ham = Hamiltonian(n=2)
    dos = Simulation(ham).dos(energy_range=1.0, steps=101)
    mask = (dos.energies > 0.1) & (dos.energies < 0.4)
    eps = dos.energies[mask]
    expected = (1 + 2 * eps) * (ham.qc * ham.a) ** 2 / (4 * np.pi)
    np.testing.assert_allclose(dos.dos[mask], expected, rtol=0.01)


@pytest.mark.parametrize("n", [3, 6])
def test_dos_matches_radial_reference(n):
    ham = Hamiltonian(n=n)
    dos = Simulation(ham).dos(energy_range=1.0, steps=101)
    reference = radial_dos(ham, dos.energies, sigma=0.02)
    mask = np.abs(dos.energies) > 0.05
    rel_err = np.abs(dos.dos[mask] / reference[mask] - 1)
    # q-grid sampling leaves a small ripple on top of the exact result
    assert rel_err.max() < 0.01
    assert rel_err.mean() < 0.003


def test_dos_is_symmetric_with_chiral_symmetry():
    ham = Hamiltonian(n=4, mag=np.array([50.0, 0.0]))
    dos = Simulation(ham).dos(energy_range=1.0, steps=101, q_steps=151)
    np.testing.assert_allclose(dos.dos, dos.dos[::-1], rtol=1e-6, atol=1e-12)


def test_dos_does_not_change_q():
    q = np.array([1e8, 0.0])
    ham = Hamiltonian(n=3, q=q)
    Simulation(ham).dos(energy_range=0.5, steps=21, q_steps=31)
    np.testing.assert_array_equal(ham.q, q)


def test_dos_with_disorder_draws_new_realisations():
    np.random.seed(0)
    ham = Hamiltonian(n=3, disorder_type=DisorderType.ONSITE, disorder_strength=0.1)
    before = ham.onsite_disorder_array.copy()
    dos = Simulation(ham).dos(energy_range=0.5, steps=21, q_steps=31, r=2)
    assert not np.allclose(ham.onsite_disorder_array, before)
    assert np.all(np.isfinite(dos.dos))


# --- Edge states ---------------------------------------------------------


def test_prob_edge_default_is_two_pairs():
    # Regression: defaults used to give zero_energy_states(2, 0), i.e. nothing.
    states = Simulation(Hamiltonian(n=6)).prob_edge()
    assert len(states.vecs) == len(states.energies) == 4


@pytest.mark.parametrize("start, end, count", [(0, 0, 2), (1, 2, 4), (0, 2, 6)])
def test_prob_edge_start_end(start, end, count):
    ham = Hamiltonian(n=6)
    states = Simulation(ham).prob_edge(start=start, end=end)
    expected_vecs, expected_e = Solver(ham).zero_energy_states(start, end)
    assert len(states.vecs) == count
    np.testing.assert_allclose(states.energies, expected_e)


def test_prob_edge_resets_q_and_uses_given_hamiltonian():
    sim = Simulation(Hamiltonian(n=6))
    other = Hamiltonian(n=4, q=np.array([1e8, 1e8]), mag=np.array([30.0, 0.0]))
    states = sim.prob_edge(other, 0, 0)
    np.testing.assert_array_equal(other.q, [0.0, 0.0])
    assert states.info.n == 4
    assert states.info.bx == 30.0
    assert states.vecs[0].shape == (8,)


# --- Trigonal warping ----------------------------------------------------


def test_trig_warp_matches_point_by_point():
    ham = Hamiltonian(n=4, extra_hop=True, mag=np.array([40.0, 0.0]))
    tw = Simulation(ham).trig_warp(ham, points=5, max_q_qc=1.0)
    qs = np.linspace(-ham.qc, ham.qc, 5)
    solver = Solver(ham)
    for i, qx in enumerate(qs):
        for j, qy in enumerate(qs):
            ham.update_q(np.array([qx, qy]))
            np.testing.assert_allclose(tw.energies[i, j], solver.evals(), atol=1e-12)
    np.testing.assert_allclose(tw.qx, np.linspace(-1, 1, 5))
    assert tw.band_index == 4
