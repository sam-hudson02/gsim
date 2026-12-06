"""Tests for the analytic formulas and helpers in utils."""

import numpy as np
import pytest
from scipy.constants import e as eC
from scipy.constants import h

from gsim import utils
from gsim.ham import DisorderType, Hamiltonian

FLUX_0 = h / eC


# --- Analytic quantities -------------------------------------------------


def test_fermi_v():
    ham = Hamiltonian(n=3)
    assert utils.fermi_v(ham.hop[0]) == pytest.approx(ham.v)
    assert utils.fermi_v(3.16) == pytest.approx(np.sqrt(3) * 3.16 * ham.a / (2 * ham.hbar_ev))


def test_flux_all():
    n = 10
    ham = Hamiltonian(n=n, mag=np.array([40.0, 7.0]))
    assert utils.flux_all(ham) == pytest.approx(ham.a * ham.d * (n - 1) * 40.0)


def test_soliton_threshold_flux():
    # At the threshold the flux through the stack is 2 gamma_1 Phi_0 / (sqrt(3) pi gamma_0).
    ham = Hamiltonian(n=10)
    ham.update_mag(np.array([utils.soliton_threshold(ham), 0.0]))
    gamma_0, gamma_1 = ham.hop
    expected = 2 * gamma_1 * FLUX_0 / (np.sqrt(3) * np.pi * gamma_0)
    assert utils.flux_all(ham) == pytest.approx(expected)


@pytest.mark.parametrize("n", [3, 10, 50])
def test_zero_energy_threshold_is_n_times_soliton_threshold(n):
    ham = Hamiltonian(n=n)
    assert utils.zero_energy_threshold(ham) == pytest.approx(n * utils.soliton_threshold(ham))


def test_zero_energy_threshold_bernal_matches_sub_stacks():
    # Each side of the fault behaves like an independent stack.
    n, layer = 20, 7
    ham = Hamiltonian(n=n, bernal_fault=True, bernal_layer=layer)
    bx_1, bx_2 = utils.zero_energy_threshold_bernal(ham)
    n_1, n_2 = n - (layer + 1), layer + 1
    assert bx_1 == pytest.approx(utils.zero_energy_threshold(Hamiltonian(n=n_1)))
    assert bx_2 == pytest.approx(utils.zero_energy_threshold(Hamiltonian(n=n_2)))


def test_soliton_collision_threshold():
    n, layer = 20, 7
    ham = Hamiltonian(n=n, bernal_fault=True, bernal_layer=layer)
    z = ((layer + 1) - (n - 1) / 2) * ham.d
    expected = FLUX_0 * ham.qc / abs(2 * np.pi * z)
    assert utils.soliton_collision_threshold(ham) == pytest.approx(expected)


def test_constants_match_hamiltonian():
    ham = Hamiltonian(n=3)
    assert ham.hbar_ev == utils.HBAR_EV
    assert ham.a == utils.LATTICE_CONSTANT


# --- Naming helpers ------------------------------------------------------


def test_file_path():
    assert utils.file_path(Hamiltonian(n=4)) == "n_4_no_bernal"
    ham = Hamiltonian(n=4, bernal_fault=True, bernal_layer=1)
    assert utils.file_path(ham) == "n_4_bernal_1"


@pytest.mark.parametrize(
    "disorder_type, expected",
    [
        (DisorderType.NONE, "no_disorder"),
        (DisorderType.ONSITE, "onsite_disorder_0.10"),
        (DisorderType.HOPPING, "hopping_disorder_0.10"),
        (DisorderType.BOTH, "both_disorder_0.10"),
    ],
)
def test_disorder_text(disorder_type, expected):
    ham = Hamiltonian(n=4, disorder_type=disorder_type, disorder_strength=0.1)
    assert utils.disorder_text(ham) == expected
