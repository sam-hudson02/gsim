"""Physical constants, analytic formulas and naming helpers for Hamiltonian."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.constants import e as eC
from scipy.constants import h
from scipy.constants import hbar as hbar_SI

if TYPE_CHECKING:
    from gsim.ham import Hamiltonian

HBAR_EV = hbar_SI / eC  # reduced Planck constant in eV s
LATTICE_CONSTANT = 0.246e-9  # graphene lattice constant in meters
FLUX_QUANTUM = h / eC  # magnetic flux quantum in Wb


def fermi_v(hop: float, a: float = LATTICE_CONSTANT) -> float:
    """Calculate the Fermi velocity for a given intralayer hopping parameter.
    Args:
        hop (float): The intralayer hopping parameter in eV.
        a (float): The lattice constant in meters.
    Returns:
        float: The Fermi velocity in m/s.
    """
    return (np.sqrt(3) * hop * a) / (2 * HBAR_EV)


# --- Analytic quantities -------------------------------------------------


def flux_all(ham: Hamiltonian) -> float:
    """
    Calculate the magnetic flux through the multilayer system.
    Returns:
        float: The magnetic flux in Weber.
    """
    bx, _ = ham.mag
    return ham.a * ham.d * (ham.n - 1) * bx


def soliton_threshold(ham: Hamiltonian) -> float:
    """
    Calculate the soliton formation threshold magnetic field.
    Returns:
        float: The threshold magnetic field in Tesla.
    """
    gamma_0, gamma_1 = ham.hop
    frac = (FLUX_QUANTUM * 2 * gamma_1) / (np.sqrt(3) * np.pi * gamma_0)
    return frac / (ham.a * ham.d * (ham.n - 1))


def soliton_collision_threshold(ham: Hamiltonian) -> float:
    """
    Calculate the magnetic field at which the soliton collides with the
    zero-energy states at the stacking fault.
    Returns:
        float: The threshold magnetic field in Tesla.
    """
    print(
        f"Calculating soliton collision threshold for Bernal layer {ham.bernal_layer} and total layers {ham.n}"
    )
    layer_offset = (ham.bernal_layer + 1) - ((ham.n - 1) / 2)
    layer_position = layer_offset * ham.d
    print(f"Layer offset from center: {layer_offset}")
    num = FLUX_QUANTUM * ham.qc
    denom = np.abs(layer_position * 2 * np.pi)
    print(f"Numerator: {num:.2e}, Denominator: {denom:.2e}")
    return num / denom


def _zero_energy_threshold(n: int, ham: Hamiltonian) -> float:
    gamma_0, gamma_1 = ham.hop
    frac = (2 * gamma_1 * FLUX_QUANTUM * n) / (np.sqrt(3) * np.pi * gamma_0)
    return frac / (ham.a * ham.d * (n - 1))


def zero_energy_threshold(ham: Hamiltonian) -> float:
    """
    Calculate the magnetic field at which zero-energy states disappear.
    Returns:
        float: The threshold magnetic field in Tesla.
    """
    return _zero_energy_threshold(ham.n, ham)


def zero_energy_threshold_bernal(ham: Hamiltonian) -> tuple[float, float]:
    """
    Calculate the magnetic field at which zero-energy states disappear for
    each of the two stacks either side of the Bernal fault.
    Returns:
        tuple[float, float]: Threshold fields in Tesla for the stack above and
        below the fault.
    """
    n_1 = ham.n - (ham.bernal_layer + 1)
    n_2 = ham.bernal_layer + 1
    return _zero_energy_threshold(n_1, ham), _zero_energy_threshold(n_2, ham)


# --- Naming helpers ------------------------------------------------------


def file_path(ham: Hamiltonian) -> str:
    bernal_str = f"bernal_{ham.bernal_layer}" if ham.bernal_fault else "no_bernal"
    return f"n_{ham.n}_{bernal_str}"


def disorder_text(ham: Hamiltonian) -> str:
    # e.g. "onsite_disorder_0.10"; DisorderType.NONE gives "no_disorder".
    if ham.disorder_type.name == "NONE":
        return "no_disorder"
    return f"{ham.disorder_type.name.lower()}_disorder_{ham.disorder_strength:.2f}"
