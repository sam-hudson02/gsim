"""Run the calculations a Config asks for and save their plots.

For every B_x in the sweep and every calculation table present in the
config: build the Hamiltonian, compute, plot, save. Each calculation gets a
fresh Hamiltonian, because some calculations change it as they go
(e.g. energy_gap switches the disorder type) and that must not leak into
the next one. With disorder.seed set, every fresh Hamiltonian draws the
same disorder.
"""

from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from gsim import plotting
from gsim.config import CALCULATIONS, Config, dumps, make_hamiltonian, resolve_bx
from gsim.parallel import default_workers
from gsim.sim import Simulation

@dataclass(frozen=True)
class Calculation:
    """
    How to run, plot and name one calculation.

    calculate(sim, ham, table, executor, progress) returns the result
    object (from results.py); only calculations in PARALLEL use executor
    and progress. plot(result, table) draws the publication figure, and
    path(result, root, ext) is where it is saved.
    """

    calculate: Callable[..., Any]
    plot: Callable[[Any, Any], Figure]
    path: Callable[[Any, str, str], str]


def _ldos_args(c) -> dict:
    return {
        "energy_range": c.energy_range,
        "steps": c.steps,
        "layer": c.layer,
        "broadening": c.broadening,
        "temperature": c.temperature,
        "r": c.r,
        "max_q_qc": c.max_q_qc,
        "q_steps": c.q_steps,
    }


def _tunnelling_args(c) -> dict:
    return {
        "bias_range": c.bias_range,
        "steps": c.steps,
        "separation": c.separation,
        "electrode_fermi": c.electrode_fermi,
        "broadening": c.broadening,
        "temperature": c.temperature,
        "r": c.r,
        "q_steps": c.q_steps,
    }


def fault_layers(c, n: int) -> list[int | None]:
    """Fault positions an [ldos_fault] or [tunnelling_fault] table asks for, None for no fault."""
    layers: list[int | None] = list(c.layers) or list(range(n - 1))
    return [None, *layers] if c.include_pristine else layers


CALCS: dict[str, Calculation] = {
    "band_structure": Calculation(
        lambda sim, ham, c, ex, pr: sim.band_structure(
            samples=c.samples, max_qx_qc=c.max_qx_qc
        ),
        lambda r, c: plotting.plot_band_structure(
            r, hitrate=c.hitrate, band_index=c.band_index
        ),
        plotting.band_structure_path,
    ),
    "energy_gap": Calculation(
        lambda sim, ham, c, ex, pr: sim.eg_disorder(
            max_disorder_strength=c.max_disorder_strength, samples=c.samples
        ),
        lambda r, c: plotting.plot_energy_gap(r),
        plotting.energy_gap_path,
    ),
    "dos": Calculation(
        lambda sim, ham, c, ex, pr: sim.dos(
            energy_range=c.energy_range,
            steps=c.steps,
            r=c.r,
            max_q_qc=c.max_q_qc,
            q_steps=c.q_steps,
            broadening=c.broadening,
        ),
        lambda r, c: plotting.plot_dos(r),
        plotting.dos_path,
    ),
    "prob_edge": Calculation(
        lambda sim, ham, c, ex, pr: sim.prob_edge(ham, start=c.start, end=c.end),
        lambda r, c: plotting.plot_multi_prob_dist(r),
        plotting.multi_prob_dist_path,
    ),
    "evals_comparison": Calculation(
        lambda sim, ham, c, ex, pr: sim.compare_evals(
            max_disorder_strength=c.max_disorder_strength,
            samples=c.samples,
            passes=c.passes,
        ),
        lambda r, c: plotting.plot_evals_comparison(r),
        plotting.evals_comparison_path,
    ),
    "trig_warp": Calculation(
        lambda sim, ham, c, ex, pr: sim.trig_warp(
            ham, band_index=c.band_index, points=c.points, max_q_qc=c.max_q_qc
        ),
        lambda r, c: plotting.plot_trig_warp(r),
        plotting.trig_warp_path,
    ),
    "ldos_field": Calculation(
        lambda sim, ham, c, ex, pr: sim.ldos_field_map(
            np.linspace(c.bx_min, c.bx_max, c.bx_steps), ex, pr, **_ldos_args(c)
        ),
        lambda r, c: plotting.plot_ldos_field_map(r),
        plotting.ldos_field_map_path,
    ),
    "ldos_fault": Calculation(
        lambda sim, ham, c, ex, pr: sim.ldos_fault_map(
            fault_layers(c, ham.n), ex, pr, **_ldos_args(c)
        ),
        lambda r, c: plotting.plot_ldos_fault_map(r),
        plotting.ldos_fault_map_path,
    ),
    "tunnelling_field": Calculation(
        lambda sim, ham, c, ex, pr: sim.tunnelling_field_map(
            np.linspace(c.bx_min, c.bx_max, c.bx_steps), ex, pr, **_tunnelling_args(c)
        ),
        lambda r, c: plotting.plot_tunnelling_field_map(r),
        plotting.tunnelling_field_map_path,
    ),
    "tunnelling_fault": Calculation(
        lambda sim, ham, c, ex, pr: sim.tunnelling_fault_map(
            fault_layers(c, ham.n), ex, pr, **_tunnelling_args(c)
        ),
        lambda r, c: plotting.plot_tunnelling_fault_map(r),
        plotting.tunnelling_fault_map_path,
    ),
}
assert tuple(CALCS) == CALCULATIONS

# Calculations made of many independent columns; they take an executor to
# spread the columns over, and a progress callback.
PARALLEL = frozenset({"ldos_field", "ldos_fault", "tunnelling_field", "tunnelling_fault"})

# Calculations that sweep B_x themselves. They run once per config, at the
# configured B_y, whatever [sweep] says.
OWN_FIELD_AXIS = frozenset({"ldos_field", "tunnelling_field"})


def calculate(
    cfg: Config,
    name: str,
    bx: float | None = None,
    executor=None,
    progress: Callable[[int, int], None] | None = None,
) -> Any:
    """
    Run one calculation on a fresh Hamiltonian and return its result.

    Args:
        cfg: Validated config. Its [name] table must be present.
        name: Calculation name from CALCULATIONS.
        bx: B_x in T. Default: hamiltonian.mag[0]. B_y is always
            hamiltonian.mag[1].
        executor: For calculations in PARALLEL, a concurrent.futures
            executor to spread their columns over. Ignored by the others.
        progress: For calculations in PARALLEL, called as
            progress(done, total) as columns finish.
    """
    ham = make_hamiltonian(cfg)
    if bx is not None:
        ham.update_mag(np.array([bx, cfg.hamiltonian.mag[1]]))
    table = getattr(cfg, name)
    return CALCS[name].calculate(Simulation(ham), ham, table, executor, progress)


def figure(cfg: Config, name: str, result: Any) -> Figure:
    """The publication figure for a result of calculation name."""
    return CALCS[name].plot(result, getattr(cfg, name))


def output_path(cfg: Config, name: str, result: Any) -> str:
    """Where the figure for a result is saved under cfg.output."""
    return CALCS[name].path(result, cfg.output.dir, cfg.output.format)


def compute(
    cfg: Config,
    name: str,
    bx: float | None = None,
    executor=None,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[Figure, str]:
    """
    calculate, then plot: (figure, path it would be saved to). Arguments
    as for calculate.
    """
    result = calculate(cfg, name, bx, executor, progress)
    return figure(cfg, name, result), output_path(cfg, name, result)


def run(
    cfg: Config,
    only: Iterable[str] | None = None,
    log: Callable[[str], None] = print,
    workers: int | None = None,
) -> list[Path]:
    """
    Run the calculations in cfg and save their plots under cfg.output.dir.

    Args:
        cfg: Validated config.
        only: Run just these calculations (names from CALCULATIONS). Their
            tables must be present in cfg. Default: every table present.
        log: Called with one line per step.
        workers: Worker processes for the calculations in PARALLEL.
            Default: default_workers(); 1 runs everything in this process.
    Returns:
        Paths written: the plots, then a copy of the config used.
    """
    names = list(only) if only is not None else cfg.calculations
    for name in names:
        if name not in CALCS:
            raise ValueError(f"unknown calculation {name!r}")
        if getattr(cfg, name) is None:
            raise ValueError(f"calculation {name!r} has no [{name}] table in the config")
    if not names:
        log("Nothing to run: the config has no calculation tables.")
        return []

    bx_values = resolve_bx(cfg, make_hamiltonian(cfg))
    workers = workers or default_workers()
    pool = (
        ProcessPoolExecutor(workers)
        if workers > 1 and any(n in PARALLEL for n in names)
        else None
    )
    written = []

    def save(fig: Figure, path: str) -> None:
        written.append(Path(plotting.save_figure(fig, path, dpi=cfg.output.dpi)))

    try:
        for bx in bx_values:
            for name in names:
                if name in OWN_FIELD_AXIS:
                    continue
                log(f"B_x = {bx:.2f} T: {name}")
                save(*compute(cfg, name, bx, executor=pool))
        for name in names:
            if name in OWN_FIELD_AXIS:
                log(f"{name} (its own B_x range)")
                save(*compute(cfg, name, executor=pool))
    finally:
        if pool is not None:
            pool.shutdown()

    written.append(save_config(cfg, Path(cfg.output.dir) / "configs"))
    return written


def save_config(cfg: Config, folder: Path) -> Path:
    """Write cfg as TOML to folder/<timestamp>.toml and return the path."""
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = folder / f"{stamp}.toml"
    path.write_text(dumps(cfg))
    return path
