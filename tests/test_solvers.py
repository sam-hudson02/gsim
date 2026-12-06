"""Tests for the Solver class."""

import numpy as np
import pytest

from gsim.ham import DisorderType, Hamiltonian
from gsim.solvers import Solver

Q = np.array([1e8, 2e8])
MAG = np.array([50.0, 10.0])


# --- Solvers -------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"q": Q, "mag": MAG},
        {"q": Q, "onsite": 0.04, "bernal_fault": True, "bernal_layer": 2},
    ],
)
def test_eigh_solves_eigenproblem(kwargs):
    ham = Hamiltonian(n=6, **kwargs)
    m = ham.matrix()
    evals, evecs = Solver(ham).eigh()
    assert np.all(np.diff(evals) >= 0)
    np.testing.assert_allclose(evecs.conj().T @ evecs, np.eye(12), atol=1e-12)
    np.testing.assert_allclose(m @ evecs, evecs * evals, atol=1e-12)


def test_evals_and_evecs_match_eigh():
    solver = Solver(Hamiltonian(n=5, q=Q, mag=MAG))
    evals, evecs = solver.eigh()
    np.testing.assert_allclose(solver.evals(), evals)
    np.testing.assert_allclose(solver.evecs(), evecs)


# --- Spectrum ------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"q": Q},
        {"q": Q, "mag": MAG},
        {"q": Q, "bernal_fault": True, "bernal_layer": 3},
        {
            "q": Q,
            "disorder_type": DisorderType.HOPPING,
            "disorder_strength": 0.1,
        },
    ],
)
def test_spectrum_is_chiral_symmetric(kwargs):
    # Every term couples an A site to a B site, so eigenvalues come in +-E pairs.
    evals = Solver(Hamiltonian(n=7, **kwargs)).evals()
    np.testing.assert_allclose(evals, -evals[::-1], atol=1e-12)


def test_staggered_onsite_keeps_spectrum_symmetric():
    # A +delta / -delta mass gaps the spectrum but keeps +-E pairs.
    evals = Solver(Hamiltonian(n=7, q=Q, onsite=0.05)).evals()
    np.testing.assert_allclose(evals, -evals[::-1], atol=1e-12)


def test_onsite_disorder_breaks_spectrum_symmetry():
    # Disorder shifts both sublattices of a layer the same way.
    np.random.seed(7)
    evals = Solver(Hamiltonian(
        n=7, q=Q, disorder_type=DisorderType.ONSITE, disorder_strength=0.1
    )).evals()
    assert not np.allclose(evals, -evals[::-1])


def test_pristine_spectrum_at_q_zero():
    # At q = 0 only the B_i A_{i+1} dimers are coupled: n-1 pairs at +-gamma_1,
    # plus two zero modes on the uncoupled A_1 and B_N sites.
    n = 6
    ham = Hamiltonian(n=n)
    solver = Solver(ham)
    gamma_1 = ham.hop[1]
    expected = np.sort(
        np.concatenate([[-gamma_1] * (n - 1), [0.0, 0.0], [gamma_1] * (n - 1)])
    )
    np.testing.assert_allclose(solver.evals(), expected, atol=1e-12)


def test_zero_modes_localised_on_outer_sites():
    n = 6
    vecs, energies = Solver(Hamiltonian(n=n)).zero_energy_states()
    np.testing.assert_allclose(energies, 0, atol=1e-12)
    weight = sum(np.abs(v) ** 2 for v in vecs)
    # Total weight of the two zero modes sits entirely on A_1 and B_N.
    assert weight[0] == pytest.approx(1)
    assert weight[2 * n - 1] == pytest.approx(1)
    assert weight.sum() == pytest.approx(2)


def test_bernal_fault_adds_zero_modes_at_q_zero():
    # The fault decouples B_i and A_{i+1}, giving two extra zero modes.
    n, layer = 8, 3
    evals = Solver(Hamiltonian(n=n, bernal_fault=True, bernal_layer=layer)).evals()
    assert np.sum(np.isclose(evals, 0, atol=1e-12)) == 4


# --- Zero-energy states and gap ------------------------------------------


def test_zero_energy_states_order_and_count():
    n = 6
    solver = Solver(Hamiltonian(n=n, q=Q, onsite=0.03))
    evals, evecs = solver.eigh()
    vecs, energies = solver.zero_energy_states(start=0, end=2)
    assert len(vecs) == len(energies) == 6
    for k in range(3):
        assert energies[2 * k] == evals[n + k]
        assert energies[2 * k + 1] == evals[n - 1 - k]
        np.testing.assert_allclose(vecs[2 * k], evecs[:, n + k])
        np.testing.assert_allclose(vecs[2 * k + 1], evecs[:, n - 1 - k])


def test_egap_is_zero_for_pristine_q_zero():
    assert Solver(Hamiltonian(n=6)).egap() == pytest.approx(0, abs=1e-12)


def test_egap_equals_twice_onsite_at_q_zero():
    # Staggered onsite energy puts +delta on A_1 and -delta on B_N.
    onsite = 0.04
    solver = Solver(Hamiltonian(n=6, onsite=onsite))
    assert solver.egap() == pytest.approx(2 * onsite)


def test_egap_matches_middle_eigenvalues():
    n = 6
    solver = Solver(Hamiltonian(n=n, q=Q, mag=MAG, onsite=0.02))
    evals = solver.evals()
    assert solver.egap() == pytest.approx(evals[n] - evals[n - 1])


def test_solver_tracks_hamiltonian_updates():
    ham = Hamiltonian(n=5)
    solver = Solver(ham)
    ham.update_q(Q)
    np.testing.assert_allclose(solver.evals(), np.linalg.eigvalsh(ham.matrix()))


# --- Batched eigenvalues -------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"mag": MAG, "onsite": 0.03},
        {"mag": MAG, "extra_hop": True, "bernal_fault": True, "bernal_layer": 2},
        {"disorder_type": DisorderType.BOTH, "disorder_strength": 0.1},
    ],
)
def test_evals_at_matches_single_q(kwargs):
    ham = Hamiltonian(n=6, **kwargs)
    solver = Solver(ham)
    rng = np.random.default_rng(0)
    qs = rng.uniform(-2, 2, size=(5, 2)) * ham.qc
    batched = solver.evals_at(qs[:, 0], qs[:, 1], chunk=2)
    for q, evals in zip(qs, batched):
        ham.update_q(q)
        np.testing.assert_allclose(evals, solver.evals(), atol=1e-12)


def test_evals_at_keeps_shape_and_q():
    ham = Hamiltonian(n=4, q=Q)
    qx, qy = np.meshgrid(np.linspace(0, 1e8, 3), np.linspace(0, 1e8, 5))
    evals = Solver(ham).evals_at(qx, qy)
    assert evals.shape == (5, 3, 8)
    np.testing.assert_array_equal(ham.q, Q)
    np.testing.assert_allclose(ham.matrix(), Hamiltonian(n=4, q=Q).matrix())
