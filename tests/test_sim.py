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



# --- Local density of states ---------------------------------------------

LDOS_FAST = dict(energy_range=150.0, steps=151, broadening=5.0, temperature=0.0)


def test_ldos_layers_sum_to_dos():
    ham = Hamiltonian(n=4, mag=np.array([30.0, 0.0]))
    sim = Simulation(ham)
    kw = dict(LDOS_FAST, max_q_qc=3.0)
    total = sum(sim.ldos(layer=l, **kw).ldos for l in range(ham.n))
    g1 = ham.hop[1] * 1e3
    dos = sim.dos(energy_range=150 / g1, steps=151, broadening=5 / g1, q_steps=601, max_q_qc=3.0)
    reference = dos.dos / ham.hop[1]  # 1/(gamma_1 a^2) -> 1/(eV a^2)
    assert np.max(np.abs(total - reference)) / reference.max() < 0.01


def test_ldos_interpolation_converged():
    import gsim.sim as sim_module

    ham = Hamiltonian(n=4, bernal_fault=True, bernal_layer=1, mag=np.array([40.0, 0.0]))
    coarse = Simulation(ham).ldos(**LDOS_FAST)
    fine = Simulation(ham).ldos(**LDOS_FAST, q_steps=4 * 81)
    assert np.max(np.abs(coarse.ldos - fine.ldos)) / fine.ldos.max() < 0.02
    assert sim_module.COARSE_DQ_QC > 0


def test_ldos_surface_peak_at_zero_energy():
    r = Simulation(Hamiltonian(n=8)).ldos(energy_range=60.0, steps=121, broadening=2.0)
    assert abs(r.energies[np.argmax(r.ldos)]) < 1.0


def test_ldos_temperature_smears_peak():
    ham = Hamiltonian(n=8)
    cold = Simulation(ham).ldos(energy_range=60.0, steps=121, temperature=0.0)
    hot = Simulation(ham).ldos(energy_range=60.0, steps=121, temperature=30.0)
    assert hot.ldos.max() < cold.ldos.max()


def test_ldos_rejects_layer_outside_stack():
    with pytest.raises(ValueError, match="layer"):
        Simulation(Hamiltonian(n=4)).ldos(layer=4)


def test_ldos_maps_leave_hamiltonian_unchanged():
    ham = Hamiltonian(n=4, bernal_fault=True, bernal_layer=1, mag=np.array([5.0, 1.0]))
    before = ham.matrix().copy()
    sim = Simulation(ham)
    sim.ldos_field_map([0.0, 20.0], **LDOS_FAST)
    sim.ldos_fault_map([None, 0, 2], **LDOS_FAST)
    np.testing.assert_array_equal(ham.matrix(), before)


def test_ldos_fault_map_columns_match_single_runs():
    ham = Hamiltonian(n=4)
    m = Simulation(ham).ldos_fault_map([None, 1], **LDOS_FAST)
    assert m.values == (None, 1) and m.ldos.shape == (2, 151)
    np.testing.assert_allclose(m.ldos[0], Simulation(Hamiltonian(n=4)).ldos(**LDOS_FAST).ldos)
    faulted = Hamiltonian(n=4, bernal_fault=True, bernal_layer=1)
    np.testing.assert_allclose(m.ldos[1], Simulation(faulted).ldos(**LDOS_FAST).ldos)


def test_ldos_field_map_thresholds_in_range():
    ham = Hamiltonian(n=6)
    m = Simulation(ham).ldos_field_map([0.0, 500.0], **LDOS_FAST)  # soliton ~431 T
    from gsim import utils

    assert m.thresholds == {"soliton_threshold": pytest.approx(utils.soliton_threshold(ham))}


def test_ldos_map_in_processes_matches_serial_with_seed():
    from concurrent.futures import ProcessPoolExecutor

    def run(executor):
        ham = Hamiltonian(n=4, disorder_type=DisorderType.ONSITE, disorder_strength=0.02)
        np.random.seed(7)
        return Simulation(ham).ldos_field_map([0.0, 20.0], executor=executor, **LDOS_FAST)

    serial = run(None)
    with ProcessPoolExecutor(2) as pool:
        parallel = run(pool)
    np.testing.assert_allclose(parallel.ldos, serial.ldos)


def test_update_fault_moves_and_removes_fault():
    ham = Hamiltonian(n=5)
    ham.update_fault(2)
    assert ham.bernal_fault and ham.bernal_layer == 2
    np.testing.assert_array_equal(
        ham.matrix(), Hamiltonian(n=5, bernal_fault=True, bernal_layer=2).matrix()
    )
    ham.update_fault(None)
    np.testing.assert_array_equal(ham.matrix(), Hamiltonian(n=5).matrix())


def test_ldos_all_layers_is_sum_of_layers():
    sim = Simulation(Hamiltonian(n=3, mag=np.array([20.0, 0.0])))
    total = sim.ldos(layer=None, **LDOS_FAST).ldos
    parts = sum(sim.ldos(layer=l, **LDOS_FAST).ldos for l in range(3))
    np.testing.assert_allclose(total, parts, rtol=1e-9, atol=1e-12)
