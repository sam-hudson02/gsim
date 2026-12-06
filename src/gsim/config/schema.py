"""Config schema: one dataclass per TOML table.

Every field has a default, so a config file only needs the values it
changes. A calculation runs only if its table is present in the file
(e.g. an empty ``[dos]`` table runs the DOS with defaults).

Units follow the code: momenta in 1/m, fields in T, energies in eV, except
where a name ends in ``_qc`` (units of q_c) or a docstring says gamma_1.
"""

from dataclasses import dataclass, field
from typing import Literal

DisorderName = Literal["none", "onsite", "hopping", "both"]

# Named field values that sweeps may use instead of a number; resolved from
# the Hamiltonian by config.build.resolve_bx.
THRESHOLD_NAMES = (
    "soliton_threshold",
    "soliton_collision_threshold",
    "zero_energy_threshold",
)


class ConfigError(ValueError):
    """Invalid config. The message starts with the offending key path."""


@dataclass
class HamiltonianConfig:
    n: int = 20
    q: tuple[float, float] = (0.0, 0.0)
    hop: tuple[float, float] = (3.16, 0.381)  # (gamma_0, gamma_1) in eV
    mag: tuple[float, float] = (0.0, 0.0)  # (B_x, B_y) in T
    onsite: float = 0.0
    d: float = 0.346e-9
    bernal_layer: int | None = None  # leave out for no stacking fault
    extra_hop: bool = False
    mag_dep: bool = True

    def validate(self, path: str) -> None:
        if self.n < 1:
            raise ConfigError(f"{path}.n: must be at least 1, got {self.n}")
        if self.d <= 0:
            raise ConfigError(f"{path}.d: must be positive, got {self.d}")
        if self.bernal_layer is not None and not 0 <= self.bernal_layer <= self.n - 2:
            raise ConfigError(
                f"{path}.bernal_layer: must be in [0, {self.n - 2}] for n={self.n}, "
                f"got {self.bernal_layer}"
            )


@dataclass
class DisorderConfig:
    type: DisorderName = "none"
    strength: float = 0.0  # eV
    seed: int | None = None  # numpy random seed, for reproducible runs

    def validate(self, path: str) -> None:
        _non_negative(path, "strength", self.strength)


@dataclass
class SweepConfig:
    # Values of B_x to run every calculation at. Each is a number in T or one
    # of THRESHOLD_NAMES. Empty means a single run at hamiltonian.mag.
    bx: list[float | str] = field(default_factory=list)

    def validate(self, path: str) -> None:
        for i, value in enumerate(self.bx):
            if isinstance(value, str) and value not in THRESHOLD_NAMES:
                raise ConfigError(
                    f"{path}.bx[{i}]: unknown name {value!r}, "
                    f"expected a number or one of {', '.join(THRESHOLD_NAMES)}"
                )


@dataclass
class BandStructureConfig:
    samples: int = 400
    max_qx_qc: float = 1.5
    hitrate: int = 1  # plot one band pair in every `hitrate`
    band_index: list[int] = field(default_factory=list)  # pairs to highlight

    def validate(self, path: str) -> None:
        _positive(path, "samples", self.samples)
        _positive(path, "max_qx_qc", self.max_qx_qc)
        _positive(path, "hitrate", self.hitrate)
        for i, index in enumerate(self.band_index):
            if index < 0:
                raise ConfigError(f"{path}.band_index[{i}]: must be >= 0, got {index}")


@dataclass
class EnergyGapConfig:
    max_disorder_strength: float = 0.01  # eV
    samples: int = 1000

    def validate(self, path: str) -> None:
        _positive(path, "samples", self.samples)
        _non_negative(path, "max_disorder_strength", self.max_disorder_strength)


@dataclass
class DosConfig:
    energy_range: float = 1.0  # gamma_1
    steps: int = 500
    r: int = 1
    max_q_qc: float | None = None
    q_steps: int = 301
    broadening: float = 0.02  # gamma_1

    def validate(self, path: str) -> None:
        _positive(path, "energy_range", self.energy_range)
        _positive(path, "r", self.r)
        _positive(path, "broadening", self.broadening)
        if self.steps < 2:
            raise ConfigError(f"{path}.steps: must be at least 2, got {self.steps}")
        if self.q_steps < 2:
            raise ConfigError(f"{path}.q_steps: must be at least 2, got {self.q_steps}")
        if self.max_q_qc is not None:
            _positive(path, "max_q_qc", self.max_q_qc)


@dataclass
class ProbEdgeConfig:
    start: int = 0
    end: int = 1

    def validate(self, path: str) -> None:
        if self.start < 0:
            raise ConfigError(f"{path}.start: must be >= 0, got {self.start}")
        if self.end < self.start:
            raise ConfigError(
                f"{path}.end: must be >= start ({self.start}), got {self.end}"
            )


@dataclass
class EvalsComparisonConfig:
    max_disorder_strength: float = 50.0
    samples: int = 200
    passes: int = 400

    def validate(self, path: str) -> None:
        _positive(path, "samples", self.samples)
        _positive(path, "passes", self.passes)
        _non_negative(path, "max_disorder_strength", self.max_disorder_strength)


@dataclass
class TrigWarpConfig:
    band_index: int | None = None  # defaults to n, the lowest positive band
    points: int = 500  # grid points per q axis
    max_q_qc: float = 1.5  # grid half-width

    def validate(self, path: str) -> None:
        if self.points < 3:
            raise ConfigError(f"{path}.points: must be at least 3, got {self.points}")
        _positive(path, "max_q_qc", self.max_q_qc)


@dataclass
class OutputConfig:
    dir: str = "./plots"
    dpi: int = 300  # raster resolution; also used for rasterised layers in pdf/svg
    format: Literal["png", "pdf", "svg"] = "png"

    def validate(self, path: str) -> None:
        _positive(path, "dpi", self.dpi)


@dataclass
class Config:
    hamiltonian: HamiltonianConfig = field(default_factory=HamiltonianConfig)
    disorder: DisorderConfig = field(default_factory=DisorderConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    # Calculations: None means "do not run".
    band_structure: BandStructureConfig | None = None
    energy_gap: EnergyGapConfig | None = None
    dos: DosConfig | None = None
    prob_edge: ProbEdgeConfig | None = None
    evals_comparison: EvalsComparisonConfig | None = None
    trig_warp: TrigWarpConfig | None = None

    def validate(self, path: str = "") -> None:
        # Checks that involve more than one table.
        names = {v for v in self.sweep.bx if isinstance(v, str)}
        n, layer = self.hamiltonian.n, self.hamiltonian.bernal_layer
        if self.trig_warp is not None and self.trig_warp.band_index is not None:
            if not 0 <= self.trig_warp.band_index < 2 * n:
                raise ConfigError(
                    f"trig_warp.band_index: must be in [0, {2 * n - 1}] for n={n}, "
                    f"got {self.trig_warp.band_index}"
                )
        if names and n < 2:
            raise ConfigError(
                f"sweep.bx: field thresholds need hamiltonian.n >= 2, got {n}"
            )
        if "soliton_collision_threshold" in names:
            if layer is None:
                raise ConfigError(
                    "sweep.bx: soliton_collision_threshold needs hamiltonian.bernal_layer"
                )
            if layer + 1 == (n - 1) / 2:
                raise ConfigError(
                    "sweep.bx: soliton_collision_threshold is infinite when the fault "
                    f"is at the centre of the stack (bernal_layer={layer}, n={n})"
                )

    @property
    def calculations(self) -> list[str]:
        """Names of the calculation tables present, in file-independent order."""
        return [name for name in CALCULATIONS if getattr(self, name) is not None]


CALCULATIONS = (
    "band_structure",
    "energy_gap",
    "dos",
    "prob_edge",
    "evals_comparison",
    "trig_warp",
)


def _non_negative(path: str, name: str, value: float) -> None:
    if value < 0:
        raise ConfigError(f"{path}.{name}: must be >= 0, got {value}")


def _positive(path: str, name: str, value: float) -> None:
    if value <= 0:
        raise ConfigError(f"{path}.{name}: must be positive, got {value}")
