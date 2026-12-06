"""Data returned by Simulation and consumed by plotting.

Each result carries a RunInfo snapshot of the Hamiltonian taken when the
result was computed, so later updates to the Hamiltonian (e.g. a new field
in a sweep) do not change how an older result is labelled or saved.
"""

from dataclasses import dataclass

import numpy as np

from gsim import utils
from gsim.ham import Hamiltonian


@dataclass(frozen=True, eq=False)
class RunInfo:
    n: int
    mag: np.ndarray
    gamma_1: float
    bernal_fault: bool
    file_label: str
    disorder_label: str

    @classmethod
    def from_ham(cls, ham: Hamiltonian) -> "RunInfo":
        return cls(
            n=ham.n,
            # copy so later update_mag calls do not change this snapshot;
            # dtype kept so file names match the old ones (e.g. "Bx50")
            mag=np.array(ham.mag),
            gamma_1=float(ham.hop[1]),
            bernal_fault=ham.bernal_fault,
            file_label=utils.file_path(ham),
            disorder_label=utils.disorder_text(ham),
        )

    @property
    def bx(self) -> float:
        return self.mag[0]

    @property
    def by(self) -> float:
        return self.mag[1]


@dataclass(frozen=True, eq=False)
class BandStructure:
    info: RunInfo
    qx: np.ndarray  # in units of q_c, shape (samples,)
    energies: np.ndarray  # in units of gamma_1, shape (samples, 2n), sorted per row


@dataclass(frozen=True, eq=False)
class EnergyGapSweep:
    info: RunInfo
    disorder_strengths: np.ndarray  # eV
    onsite_mean: np.ndarray  # eV
    onsite_err: np.ndarray  # eV
    hopping_mean: np.ndarray  # eV
    hopping_err: np.ndarray  # eV


@dataclass(frozen=True, eq=False)
class States:
    info: RunInfo
    vecs: list[np.ndarray]
    energies: list[float]  # eV


@dataclass(frozen=True, eq=False)
class EvalsComparison:
    info: RunInfo
    disorder_strengths: list[float]
    evals: list[list[float]]  # eV, one group per disorder strength


@dataclass(frozen=True, eq=False)
class DensityOfStates:
    info: RunInfo
    energies: np.ndarray  # in units of gamma_1
    dos: np.ndarray
    max_e: float


@dataclass(frozen=True, eq=False)
class LocalDensityOfStates:
    """
    Density of states on one layer, as an STM tip on that layer would see
    it: broadened by disorder (Gaussian) and temperature (Fermi function).
    """

    info: RunInfo
    energies: np.ndarray  # meV
    ldos: np.ndarray  # 1 / (eV a^2), one spin and one valley
    layer: int | None  # 0 is the outermost layer on one side; None: all layers
    broadening: float  # Gaussian standard deviation, meV
    temperature: float  # K


@dataclass(frozen=True, eq=False)
class LdosMap:
    """
    Local density of states on one layer for a series of systems, e.g. a
    range of B_x or of stacking-fault positions. Row k of `ldos` belongs to
    values[k].
    """

    info: RunInfo  # the system at the first value
    axis: str  # "bx": values are B_x in T; "fault": fault layer m, None for no fault
    values: tuple
    energies: np.ndarray  # meV
    ldos: np.ndarray  # shape (len(values), len(energies)), 1 / (eV a^2)
    layer: int
    broadening: float  # meV
    temperature: float  # K
    # Characteristic B_x values (T) inside the map's range, by name;
    # empty for a fault map.
    thresholds: dict[str, float]


@dataclass(frozen=True, eq=False)
class TunnellingSpectrum:
    """
    Tunnelling from a graphene electrode into layer 0 (see tunnelling.py):
    current and differential conductance against bias.
    """

    info: RunInfo
    biases: np.ndarray  # mV
    current: np.ndarray  # arb. units (proportional to |t|^2)
    conductance: np.ndarray  # dI/dV, arb. units
    separation: float  # electrode to layer 0, nm
    electrode_fermi: float  # electrode Fermi energy from its Dirac point, meV
    broadening: float  # meV
    temperature: float  # K


@dataclass(frozen=True, eq=False)
class TunnellingMap:
    """
    Tunnelling spectra for a series of systems, e.g. a range of B_x or of
    stacking-fault positions. Row k of current and conductance belongs to
    values[k].
    """

    info: RunInfo  # the system at the first value
    axis: str  # "bx" or "fault", as for LdosMap
    values: tuple
    biases: np.ndarray  # mV
    current: np.ndarray  # shape (len(values), len(biases)), arb. units
    conductance: np.ndarray  # dI/dV, same shape
    separation: float  # nm
    electrode_fermi: float  # meV
    broadening: float  # meV
    temperature: float  # K
    thresholds: dict[str, float]  # characteristic B_x in range; empty for faults


@dataclass(frozen=True, eq=False)
class TrigWarp:
    info: RunInfo
    qx: np.ndarray  # in units of q_c
    qy: np.ndarray  # in units of q_c
    energies: np.ndarray  # eV, shape (len(qx), len(qy), 2n)
    band_index: int
