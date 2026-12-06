"""Basic construction tests for the Hamiltonian class."""

import numpy as np
import pytest

from gsim.ham import DisorderType, Hamiltonian


@pytest.mark.parametrize("n", [2, 3, 5, 10])
def test_matrix_shape_and_dtype(n):
    ham = Hamiltonian(n=n)
    m = ham.matrix()
    assert m.shape == (2 * n, 2 * n)
    assert np.iscomplexobj(m)


def test_constructor_stores_parameters():
    q = np.array([1e8, -2e8])
    hop = np.array([3.0, 0.4])
    mag = np.array([5.0, 0.0])
    ham = Hamiltonian(n=4, q=q, hop=hop, mag=mag, onsite=0.01, d=0.3e-9)
    assert ham.n == 4
    np.testing.assert_array_equal(ham.q, q)
    np.testing.assert_array_equal(ham.hop, hop)
    np.testing.assert_array_equal(ham.mag, mag)
    assert ham.onsite_energy == 0.01
    assert ham.d == 0.3e-9
    assert ham.disorder_type == DisorderType.NONE
    assert ham.bernal_fault is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"q": np.array([1e8, 2e8])},
        {"q": np.array([1e8, 2e8]), "mag": np.array([50.0, 10.0])},
        {"onsite": 0.05},
        {"bernal_fault": True, "bernal_layer": 2},
        {"extra_hop": True, "q": np.array([1e8, 2e8])},
        {"disorder_type": DisorderType.BOTH, "disorder_strength": 0.1},
    ],
)
def test_matrix_is_hermitian(kwargs):
    ham = Hamiltonian(n=6, **kwargs)
    m = ham.matrix()
    np.testing.assert_allclose(m, m.conj().T)


def test_default_matrix_has_only_interlayer_hopping():
    # q = 0, no field, no onsite energy: only gamma_1 dimer couplings remain.
    n = 4
    ham = Hamiltonian(n=n)
    gamma_1 = ham.hop[1]
    expected = np.zeros((2 * n, 2 * n), dtype=complex)
    for i in range(n - 1):
        expected[2 * i + 1, 2 * i + 2] = gamma_1
        expected[2 * i + 2, 2 * i + 1] = gamma_1
    np.testing.assert_allclose(ham.matrix(), expected)


def test_onsite_energy_is_staggered_on_diagonal():
    n = 3
    onsite = 0.05
    ham = Hamiltonian(n=n, onsite=onsite)
    expected = np.tile([onsite, -onsite], n)
    np.testing.assert_allclose(np.diag(ham.matrix()), expected)


def test_intralayer_term_at_finite_q_without_field():
    n = 3
    q = np.array([1e8, 2e8])
    ham = Hamiltonian(n=n, q=q)
    m = ham.matrix()
    # Upper element is hbar * v * pi^dagger, lower is hbar * v * pi.
    expected = ham.hbar_ev * ham.v * (q[0] - 1j * q[1])
    for i in range(n):
        assert m[2 * i, 2 * i + 1] == pytest.approx(expected)
        assert m[2 * i + 1, 2 * i] == pytest.approx(np.conj(expected))


def test_bernal_fault_moves_hopping_to_other_sublattices():
    n = 5
    layer = 2
    ham = Hamiltonian(n=n, bernal_fault=True, bernal_layer=layer)
    m = ham.matrix()
    gamma_1 = ham.hop[1]
    i = layer
    # Original dimer coupling between layers i and i+1 is removed.
    assert m[2 * i + 1, 2 * (i + 1)] == 0
    assert m[2 * (i + 1), 2 * i + 1] == 0
    # It is replaced by coupling between the other sublattices.
    assert m[2 * i, 2 * (i + 1) + 1] == pytest.approx(gamma_1)
    assert m[2 * (i + 1) + 1, 2 * i] == pytest.approx(gamma_1)


@pytest.mark.parametrize("layer", [-1, 4, 10])
def test_bernal_fault_out_of_bounds_raises(layer):
    with pytest.raises(ValueError):
        Hamiltonian(n=5, bernal_fault=True, bernal_layer=layer)


def test_no_disorder_leaves_disorder_arrays_unset():
    ham = Hamiltonian(n=4)
    assert ham.onsite_disorder_array is None
    assert ham.hopping_disorder_array is None


def test_disorder_arrays_created_with_correct_size_and_bounds():
    np.random.seed(0)
    n = 6
    strength = 0.2
    ham = Hamiltonian(
        n=n, disorder_type=DisorderType.BOTH, disorder_strength=strength
    )
    assert ham.onsite_disorder_array.shape == (n,)
    assert ham.hopping_disorder_array.shape == (n - 1,)
    assert np.all(np.abs(ham.onsite_disorder_array) <= strength)
    assert np.all(np.abs(ham.hopping_disorder_array) <= strength)


def test_onsite_disorder_is_added_once():
    np.random.seed(1)
    n = 5
    ham = Hamiltonian(
        n=n, disorder_type=DisorderType.ONSITE, disorder_strength=0.1
    )
    expected = np.repeat(ham.onsite_disorder_array, 2)
    np.testing.assert_allclose(np.diag(ham.matrix()), expected)


def test_hopping_disorder_is_added_once():
    np.random.seed(2)
    n = 5
    ham = Hamiltonian(
        n=n, disorder_type=DisorderType.HOPPING, disorder_strength=0.1
    )
    m = ham.matrix()
    for i in range(n - 1):
        expected = ham.hop[1] + ham.hopping_disorder_array[i]
        assert m[2 * i + 1, 2 * i + 2] == pytest.approx(expected)
