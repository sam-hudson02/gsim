"""Tests for the update methods, magnetic field coupling and extra hopping
terms of the Hamiltonian class.
"""

import numpy as np
import pytest
from scipy.constants import e as eC
from scipy.constants import hbar as hbar_SI

from gsim.ham import DisorderType, Hamiltonian
from gsim.utils import fermi_v

Q = np.array([1e8, 2e8])
MAG = np.array([50.0, 10.0])


# --- Update methods ------------------------------------------------------


def test_update_q_matches_fresh_construction():
    ham = Hamiltonian(n=5, mag=MAG, onsite=0.02)
    returned = ham.update_q(Q)
    fresh = Hamiltonian(n=5, q=Q, mag=MAG, onsite=0.02)
    np.testing.assert_array_equal(ham.q, Q)
    np.testing.assert_allclose(ham.matrix(), fresh.matrix())
    np.testing.assert_allclose(returned, ham.matrix())


def test_update_mag_matches_fresh_construction():
    ham = Hamiltonian(n=5, q=Q, bernal_fault=True, bernal_layer=1)
    returned = ham.update_mag(MAG)
    fresh = Hamiltonian(n=5, q=Q, mag=MAG, bernal_fault=True, bernal_layer=1)
    np.testing.assert_array_equal(ham.mag, MAG)
    np.testing.assert_allclose(ham.matrix(), fresh.matrix())
    np.testing.assert_allclose(returned, ham.matrix())


def test_disorder_persists_across_updates():
    np.random.seed(3)
    ham = Hamiltonian(n=5, disorder_type=DisorderType.BOTH, disorder_strength=0.1)
    onsite = ham.onsite_disorder_array.copy()
    hopping = ham.hopping_disorder_array.copy()
    ham.update_q(Q)
    ham.update_mag(MAG)
    np.testing.assert_array_equal(ham.onsite_disorder_array, onsite)
    np.testing.assert_array_equal(ham.hopping_disorder_array, hopping)
    np.testing.assert_allclose(np.diag(ham.matrix()), np.repeat(onsite, 2))


def test_update_disorder_redraws_arrays():
    np.random.seed(4)
    ham = Hamiltonian(n=5, disorder_type=DisorderType.BOTH, disorder_strength=0.1)
    old_onsite = ham.onsite_disorder_array.copy()
    old_hopping = ham.hopping_disorder_array.copy()
    ham.update_disorder()
    assert not np.allclose(ham.onsite_disorder_array, old_onsite)
    assert not np.allclose(ham.hopping_disorder_array, old_hopping)
    np.testing.assert_allclose(
        np.diag(ham.matrix()), np.repeat(ham.onsite_disorder_array, 2)
    )


def test_update_disorder_changes_type_and_strength():
    np.random.seed(5)
    n = 5
    ham = Hamiltonian(n=n)
    ham.update_disorder(disorder_type=DisorderType.HOPPING, disorder_strength=0.2)
    assert ham.disorder_type == DisorderType.HOPPING
    assert ham.disorder_strength == 0.2
    assert np.all(np.abs(ham.hopping_disorder_array) <= 0.2)
    m = ham.matrix()
    # Hopping disorder only: diagonal stays zero, dimer couplings shift.
    np.testing.assert_allclose(np.diag(m), 0)
    for i in range(n - 1):
        expected = ham.hop[1] + ham.hopping_disorder_array[i]
        assert m[2 * i + 1, 2 * i + 2] == pytest.approx(expected)


def test_update_disorder_with_zero_strength_matches_clean():
    ham = Hamiltonian(n=5, q=Q, disorder_type=DisorderType.BOTH, disorder_strength=0.1)
    ham.update_disorder(disorder_strength=0.0)
    np.testing.assert_allclose(ham.matrix(), Hamiltonian(n=5, q=Q).matrix())


def test_bernal_fault_keeps_disordered_hopping():
    np.random.seed(6)
    n, layer = 6, 2
    ham = Hamiltonian(
        n=n,
        disorder_type=DisorderType.HOPPING,
        disorder_strength=0.1,
        bernal_fault=True,
        bernal_layer=layer,
    )
    expected = ham.hop[1] + ham.hopping_disorder_array[layer]
    i = layer
    assert ham.matrix()[2 * i, 2 * (i + 1) + 1] == pytest.approx(expected)


# --- Magnetic field ------------------------------------------------------


def test_get_pi_without_field_is_q():
    ham = Hamiltonian(n=5)
    for i in range(5):
        assert ham._get_pi(Q, np.zeros(2), i) == Q[0] + 1j * Q[1]


def test_get_pi_field_shift_formula():
    n = 5
    ham = Hamiltonian(n=n)
    bx, by = MAG
    for i in range(n):
        zn = (i - (n - 1) / 2) * ham.d
        shift = eC * zn / hbar_SI
        expected = (Q[0] + shift * by) + 1j * (Q[1] - shift * bx)
        assert ham._get_pi(Q, MAG, i) == pytest.approx(expected)


def test_get_pi_field_shift_is_antisymmetric_about_centre():
    n = 5
    ham = Hamiltonian(n=n)
    q_complex = Q[0] + 1j * Q[1]
    # Middle layer sits at z = 0 and feels no shift.
    assert ham._get_pi(Q, MAG, 2) == pytest.approx(q_complex)
    for i in range(n):
        shift_i = ham._get_pi(Q, MAG, i) - q_complex
        shift_mirror = ham._get_pi(Q, MAG, n - 1 - i) - q_complex
        assert shift_i == pytest.approx(-shift_mirror)


def test_get_pi_mag_dep_false_ignores_field():
    ham = Hamiltonian(n=5)
    assert ham._get_pi(Q, MAG, 0, mag_dep=False) == Q[0] + 1j * Q[1]


def test_field_enters_intralayer_terms():
    n = 4
    ham = Hamiltonian(n=n, q=Q, mag=MAG)
    m = ham.matrix()
    for i in range(n):
        pi = ham._get_pi(Q, MAG, i)
        assert m[2 * i + 1, 2 * i] == pytest.approx(ham.hbar_ev * ham.v * pi)
        assert m[2 * i, 2 * i + 1] == pytest.approx(
            ham.hbar_ev * ham.v * np.conj(pi)
        )


# --- Extra hopping -------------------------------------------------------


@pytest.mark.parametrize("mag_dep", [True, False])
def test_extra_hopping_vanishes_at_q_zero_without_field(mag_dep):
    # All extra terms are proportional to pi, which is zero here.
    plain = Hamiltonian(n=5)
    extra = Hamiltonian(n=5, extra_hop=True, mag_dep=mag_dep)
    np.testing.assert_allclose(extra.matrix(), plain.matrix())


def test_extra_hopping_changes_matrix_at_finite_q():
    plain = Hamiltonian(n=5, q=Q)
    extra = Hamiltonian(n=5, q=Q, extra_hop=True)
    assert not np.allclose(extra.matrix(), plain.matrix())


def test_extra_hopping_mag_dep_controls_field_coupling():
    # With q = 0 and mag_dep=False, extra terms see no field and vanish.
    plain = Hamiltonian(n=5, mag=MAG)
    no_dep = Hamiltonian(n=5, mag=MAG, extra_hop=True, mag_dep=False)
    with_dep = Hamiltonian(n=5, mag=MAG, extra_hop=True, mag_dep=True)
    np.testing.assert_allclose(no_dep.matrix(), plain.matrix())
    assert not np.allclose(with_dep.matrix(), plain.matrix())


def test_extra_hopping_matrix_elements():
    n = 4
    ham = Hamiltonian(n=n, q=Q, mag=MAG, extra_hop=True)
    m = ham.matrix()
    _, gamma_3, gamma_4 = ham.extra_hop_terms
    v_3, v_4 = fermi_v(gamma_3), fermi_v(gamma_4)
    for i in range(n - 1):
        pi_half = ham._get_pi(Q, MAG, i + 0.5)
        # gamma_4: A_i A_{i+1} and B_i B_{i+1}
        assert m[2 * i, 2 * i + 2] == pytest.approx(
            -ham.hbar_ev * v_4 * np.conj(pi_half)
        )
        assert m[2 * i + 1, 2 * i + 3] == pytest.approx(
            -ham.hbar_ev * v_4 * np.conj(pi_half)
        )
        # gamma_3: A_i B_{i+1}
        assert m[2 * i, 2 * i + 3] == pytest.approx(ham.hbar_ev * v_3 * pi_half)
