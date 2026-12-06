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
class TrigWarp:
    info: RunInfo
    qx: np.ndarray  # in units of q_c
    qy: np.ndarray  # in units of q_c
    energies: np.ndarray  # eV, shape (len(qx), len(qy), 2n)
    band_index: int
