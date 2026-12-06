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
from datetime import datetime
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from gsim import plotting
from gsim.config import CALCULATIONS, Config, dumps, make_hamiltonian, resolve_bx
from gsim.ham import Hamiltonian
from gsim.parallel import default_workers
from gsim.sim import Simulation

# A step computes one calculation and returns (figure, output path); ext is the
# file format from output.format.
Step = Callable[[Simulation, Hamiltonian, object, str, str], tuple[Figure, str]]


def _band_structure(sim, ham, c, root, ext):
    bands = sim.band_structure(samples=c.samples, max_qx_qc=c.max_qx_qc)
    fig = plotting.plot_band_structure(bands, hitrate=c.hitrate, band_index=c.band_index)
    return fig, plotting.band_structure_path(bands, root, ext)


def _energy_gap(sim, ham, c, root, ext):
    sweep = sim.eg_disorder(max_disorder_strength=c.max_disorder_strength, samples=c.samples)
    return plotting.plot_energy_gap(sweep), plotting.energy_gap_path(sweep, root, ext)


def _dos(sim, ham, c, root, ext):
    result = sim.dos(
        energy_range=c.energy_range,
        steps=c.steps,
        r=c.r,
        max_q_qc=c.max_q_qc,
        q_steps=c.q_steps,
        broadening=c.broadening,
    )
    return plotting.plot_dos(result), plotting.dos_path(result, root, ext)


def _prob_edge(sim, ham, c, root, ext):
    states = sim.prob_edge(ham, start=c.start, end=c.end)
    path = plotting.multi_prob_dist_path(states, root, ext)
    return plotting.plot_multi_prob_dist(states), path


def _evals_comparison(sim, ham, c, root, ext):
    cmp = sim.compare_evals(
        max_disorder_strength=c.max_disorder_strength, samples=c.samples, passes=c.passes
    )
    path = plotting.evals_comparison_path(cmp, root, ext)
    return plotting.plot_evals_comparison(cmp), path


def _trig_warp(sim, ham, c, root, ext):
    tw = sim.trig_warp(ham, band_index=c.band_index, points=c.points, max_q_qc=c.max_q_qc)
    return plotting.plot_trig_warp(tw), plotting.trig_warp_path(tw, root, ext)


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


def _ldos_field(sim, ham, c, root, ext, executor=None, progress=None):
    bx_values = np.linspace(c.bx_min, c.bx_max, c.bx_steps)
    m = sim.ldos_field_map(bx_values, executor, progress, **_ldos_args(c))
    return plotting.plot_ldos_field_map(m), plotting.ldos_field_map_path(m, root, ext)


def _ldos_fault(sim, ham, c, root, ext, executor=None, progress=None):
    layers = list(c.layers) or list(range(ham.n - 1))
    if c.include_pristine:
        layers = [None, *layers]
    m = sim.ldos_fault_map(layers, executor, progress, **_ldos_args(c))
    return plotting.plot_ldos_fault_map(m), plotting.ldos_fault_map_path(m, root, ext)


STEPS: dict[str, Step] = {
    "band_structure": _band_structure,
    "energy_gap": _energy_gap,
    "dos": _dos,
    "prob_edge": _prob_edge,
    "evals_comparison": _evals_comparison,
    "trig_warp": _trig_warp,
    "ldos_field": _ldos_field,
    "ldos_fault": _ldos_fault,
}

# Calculations made of many independent columns; their steps take an
# executor to spread the columns over, and a progress callback.
PARALLEL = frozenset({"ldos_field", "ldos_fault"})

# Calculations that sweep B_x themselves. They run once per config, at the
# configured B_y, whatever [sweep] says.
OWN_FIELD_AXIS = frozenset({"ldos_field"})
assert tuple(STEPS) == CALCULATIONS


def compute(
    cfg: Config,
    name: str,
    bx: float | None = None,
    executor=None,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[Figure, str]:
    """
    Run one calculation on a fresh Hamiltonian and plot it, without saving.

    Args:
        cfg: Validated config. Its [name] table must be present.
        name: Calculation name from CALCULATIONS.
        bx: B_x in T. Default: hamiltonian.mag[0]. B_y is always
            hamiltonian.mag[1].
        executor: For calculations in PARALLEL, a concurrent.futures
            executor to spread their columns over. Ignored by the others.
        progress: For calculations in PARALLEL, called as
            progress(done, total) as columns finish.
    Returns:
        (figure, path the figure would be saved to under cfg.output.dir)
    """
    ham = make_hamiltonian(cfg)
    if bx is not None:
        ham.update_mag(np.array([bx, cfg.hamiltonian.mag[1]]))
    args = (Simulation(ham), ham, getattr(cfg, name), cfg.output.dir, cfg.output.format)
    if name in PARALLEL:
        return STEPS[name](*args, executor=executor, progress=progress)
    return STEPS[name](*args)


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
        if name not in STEPS:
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
