"""Momentum-conserving tunnelling from a graphene electrode into the stack.

The device: a graphene monolayer electrode, an hBN tunnel barrier, then the
rhombohedral stack, with the electrode facing layer 0. The electrode's
lattice is aligned with the stack's, so in-plane momentum is conserved when
an electron tunnels (the standard picture for graphene/hBN/graphene
resonant-tunnelling devices).

An in-plane field B shifts the momentum of a state at height z by
e z B / hbar (the same gauge the Hamiltonian uses for its layers), so the
electrode's Dirac cone is displaced from layer 0's states by
e * separation * B / hbar. Sweeping the field slides the electrode's cone
across the stack's surface spectral weight in momentum: a tunnelling
conductance map against bias and field reads out the dispersion and the
layer structure of the surface states.

Bardeen's transfer Hamiltonian with a sublattice-diagonal coupling
(A to A, B to B) gives, up to a constant |t|^2,

    I(V) = sum_k sum_{m,n} |<phi_m(k) | psi_n(k) on layer 0>|^2
           * delta(eV - (E_n(k) - eps_m(k) + E_F))
           * [f(E_n - eV) - f(E_n)],

with phi_m the electrode's two Dirac-cone states, eps_m their energies
measured from the electrode's Dirac point, E_F the electrode's Fermi
energy measured from its Dirac point, and the stack at charge neutrality
(Fermi level 0). The overlap carries the pseudospin of both sides, so
chirality matters, as it does in real graphene tunnelling. Positive bias
raises the electrode's Fermi level by eV. Electrostatics (the bias also
shifting the bands through the gate capacitances) is left out: bias here
is the energy offset between the two sides.
"""

import numpy as np
from scipy.constants import Boltzmann as kB_SI
from scipy.constants import e as eC
from scipy.constants import hbar as hbar_SI

from gsim.ham import Hamiltonian

# q-spacing, in units of q_c, of the grid diagonalised for tunnelling. The
# electrode's Dirac cone is sharper than the stack's flat band, so finer
# than the LDOS grid.
COARSE_DQ_QC = 0.02

# Separation between the electrode and layer 0 through a three-layer hBN
# barrier: four van der Waals gaps of about 0.335 nm.
DEFAULT_SEPARATION_NM = 1.34


def electrode_shift(ham: Hamiltonian, separation: float) -> tuple[float, float]:
    """
    (qx, qy) at which the electrode's Dirac point sits, in 1/m, for an
    electrode `separation` metres outside layer 0, in ham's gauge.
    """
    if not ham.mag_dep:
        return 0.0, 0.0
    z0 = (0 - (ham.n - 1) / 2) * ham.d
    shift = eC * (z0 - separation) / hbar_SI
    bx, by = ham.mag
    # Matches Hamiltonian._get_pi: pi = (qx + shift By) + i (qy - shift Bx).
    return -shift * by, shift * bx


def electrode_states(
    ham: Hamiltonian, qx: np.ndarray, qy: np.ndarray, separation: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    The electrode's Dirac-cone states at each momentum.

    The electrode is a monolayer with the stack's Fermi velocity and the
    same intralayer block [[0, hbar v pi^*], [hbar v pi, 0]]; its states are
    eps = -/+ hbar v |pi| with spinors (1, -/+ pi / |pi|) / sqrt 2.
    Returns:
        (energies in eV from the Dirac point, shape qx.shape + (2,), lower
         band first; spinors on (A, B), shape qx.shape + (2, 2), probe
         index last).
    """
    x0, y0 = electrode_shift(ham, separation)
    pi = (qx - x0) + 1j * (qy - y0)
    size = np.abs(pi)
    phase = np.where(size > 0, pi / np.where(size > 0, size, 1), 1.0)
    energy = ham.hbar_ev * ham.v * size
    energies = np.stack([-energy, energy], axis=-1)
    spinors = np.empty(qx.shape + (2, 2), dtype=complex)
    spinors[..., 0, :] = 1 / np.sqrt(2)
    spinors[..., 1, 0] = -phase / np.sqrt(2)
    spinors[..., 1, 1] = phase / np.sqrt(2)
    return energies, spinors


def fermi_window(energy: np.ndarray, bias: np.ndarray, kT: float) -> np.ndarray:
    """f(E - eV) - f(E), energies and kT in the same units."""
    if kT <= 0:
        return (
            ((energy > 0) & (energy < bias)).astype(float)
            - ((energy < 0) & (energy > bias)).astype(float)
        )

    def f(x):
        return 0.5 * (1 - np.tanh(x / (2 * kT)))

    return f(energy - bias) - f(energy)


def conductance_from_current(biases: np.ndarray, current: np.ndarray) -> np.ndarray:
    return np.gradient(current, biases)


def kT_mev(temperature: float) -> float:
    return kB_SI * temperature / eC * 1e3
