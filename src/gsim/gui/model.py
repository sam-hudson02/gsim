"""GUI logic that does not need Streamlit: config in, results and figures out.

Kept apart from app.py so it can be tested without a browser session.
"""

import copy
import io
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from pathlib import PurePath
from typing import Any

import numpy as np

from gsim import runner, utils
from gsim.config import Config, ConfigError, build_config, make_hamiltonian, parse_config

# Calculations the GUI offers, in tab order, with their tab titles.
TABS = {
    "band_structure": "Band structure",
    "prob_edge": "Edge states",
    "dos": "Density of states",
    "energy_gap": "Energy gap",
    "evals_comparison": "Eigenvalues vs disorder",
    "ldos_field": "LDOS vs field",
    "ldos_fault": "LDOS vs fault",
    "tunnelling_field": "Tunnelling vs field",
    "tunnelling_fault": "Tunnelling vs fault",
}

# Lighter than the schema defaults, so a first click returns in seconds.
# Anything changed in the GUI, or loaded from a config file, wins.
QUICK_DEFAULTS = {
    "band_structure": {"samples": 300},
    "dos": {"q_steps": 201, "steps": 400},
    "energy_gap": {"samples": 100},
    "evals_comparison": {"max_disorder_strength": 0.2, "samples": 50, "passes": 50},
    "ldos_field": {"steps": 301, "bx_steps": 11},
    "ldos_fault": {"steps": 301},
    "tunnelling_field": {"steps": 301, "bx_steps": 16},
    "tunnelling_fault": {"steps": 301},
}

# Settings shared by the two LDOS maps. Their q-grid settings (max_q_qc,
# q_steps) are left to the automatic defaults.
LDOS_KEYS = ("energy_range", "steps", "layer", "broadening", "temperature", "r")
TUNNELLING_KEYS = (
    "bias_range", "steps", "separation", "electrode_fermi", "broadening", "temperature", "r",
)
# Tables with a text list of fault positions, "layers".
FAULT_TABLES = ("ldos_fault", "tunnelling_fault")

# Widget keys per calculation table: plain scalar fields, one widget each.
# band_index, ldos_fault.layers and dos.max_q_qc need converting and are
# handled separately.
TABLE_KEYS = {
    "band_structure": ("samples", "max_qx_qc", "hitrate"),
    "prob_edge": ("start", "end"),
    "dos": ("energy_range", "steps", "r", "q_steps", "broadening"),
    "energy_gap": ("max_disorder_strength", "samples"),
    "evals_comparison": ("max_disorder_strength", "samples", "passes"),
    "ldos_field": (*LDOS_KEYS, "bx_min", "bx_max", "bx_steps"),
    "ldos_fault": (*LDOS_KEYS, "include_pristine"),
    "tunnelling_field": (*TUNNELLING_KEYS, "bx_min", "bx_max", "bx_steps"),
    "tunnelling_fault": (*TUNNELLING_KEYS, "include_pristine"),
}
assert set(TABLE_KEYS) == set(TABS)

NM = 1e-9  # the interlayer distance is shown in nm and stored in m

MAX_FRAMES = 201  # cap on a sweep's evenly spaced B_x values

THRESHOLD_LABELS = {
    "soliton_threshold": "Soliton",
    "soliton_collision_threshold": "Soliton collision",
    "zero_energy_threshold": "Zero energy",
}


@dataclass(frozen=True, eq=False)
class Frame:
    """
    One B_x value of a computed run: the field, its label, the result
    object the calculation returned, and the single-field config that made
    it. The page draws an interactive chart from the result; the
    publication figure (PNG, PDF) is drawn from it only when downloaded.
    """

    bx: float
    label: str  # e.g. "43.94 T" or "113.33 T (soliton)"
    result: Any
    toml: str
    stem: str  # file name without extension, from the CLI's naming scheme


def defaults() -> Config:
    """Schema defaults with every GUI table present and the quick settings."""
    return build_config({name: dict(QUICK_DEFAULTS.get(name, {})) for name in TABS})


def state_from_config(cfg: Config) -> dict[str, Any]:
    """
    Widget values that show cfg. Keys are "table.field", plus a few GUI-only
    keys (hamiltonian.fault, disorder.fixed_seed, dos.auto_q) for values the
    config expresses by leaving a key out. Tables missing from cfg take the
    GUI defaults.
    """
    h, dis, base = cfg.hamiltonian, cfg.disorder, defaults()
    state: dict[str, Any] = {
        "hamiltonian.n": h.n,
        "hamiltonian.fault": h.bernal_layer is not None,
        "hamiltonian.bernal_layer": h.bernal_layer if h.bernal_layer is not None else 0,
        "hamiltonian.bx": float(h.mag[0]),
        "hamiltonian.by": float(h.mag[1]),
        "hamiltonian.gamma_0": float(h.hop[0]),
        "hamiltonian.gamma_1": float(h.hop[1]),
        "hamiltonian.onsite": float(h.onsite),
        "hamiltonian.d_nm": h.d / NM,
        "hamiltonian.extra_hop": h.extra_hop,
        "hamiltonian.mag_dep": h.mag_dep,
        "disorder.type": dis.type,
        "disorder.strength": float(dis.strength),
        "disorder.fixed_seed": dis.seed is not None,
        "disorder.seed": dis.seed if dis.seed is not None else 0,
        **_sweep_state(cfg),
    }
    tables = {name: getattr(cfg, name) or getattr(base, name) for name in TABS}
    for name, keys in TABLE_KEYS.items():
        types = {f.name: f.type for f in fields(tables[name])}
        for key in keys:
            value = getattr(tables[name], key)
            state[f"{name}.{key}"] = float(value) if types[key] is float else value
    state["dos.auto_q"] = tables["dos"].max_q_qc is None
    state["dos.max_q_qc"] = float(tables["dos"].max_q_qc or 3.0)
    state["band_structure.band_index"] = ", ".join(
        str(i) for i in tables["band_structure"].band_index
    )
    for name in FAULT_TABLES:
        state[f"{name}.layers"] = ", ".join(str(m) for m in tables[name].layers)
    return state


def _sweep_state(cfg: Config) -> dict[str, Any]:
    """
    Sweep widgets for cfg.sweep.bx. The GUI sweeps evenly spaced values plus,
    optionally, the named thresholds, so an arbitrary list of numbers from a
    file is shown as the even sweep over the same range and count.
    """
    numbers = [float(v) for v in cfg.sweep.bx if not isinstance(v, str)]
    names = [v for v in cfg.sweep.bx if isinstance(v, str)]
    if not cfg.sweep.bx:
        bx = float(cfg.hamiltonian.mag[0])
        return {
            "field.mode": "single",
            "sweep.start": bx,
            "sweep.stop": bx + 100.0,
            "sweep.steps": 21,
            "sweep.thresholds": False,
        }
    return {
        "field.mode": "sweep",
        "sweep.start": min(numbers, default=0.0),
        "sweep.stop": max(numbers, default=0.0),
        "sweep.steps": min(max(len(numbers), 1), MAX_FRAMES),
        "sweep.thresholds": bool(names),
    }


def config_from_state(state: Mapping[str, Any], names: Iterable[str] = ()) -> Config:
    """
    The config the widgets describe: the system tables, plus the
    calculation tables in names. Raises ConfigError for invalid values.
    """
    ham = {
        "n": state["hamiltonian.n"],
        "mag": [state["hamiltonian.bx"], state["hamiltonian.by"]],
        "hop": [state["hamiltonian.gamma_0"], state["hamiltonian.gamma_1"]],
        "onsite": state["hamiltonian.onsite"],
        "d": state["hamiltonian.d_nm"] * NM,
        "extra_hop": state["hamiltonian.extra_hop"],
        "mag_dep": state["hamiltonian.mag_dep"],
    }
    if state["hamiltonian.fault"]:
        ham["bernal_layer"] = state["hamiltonian.bernal_layer"]
    disorder = {"type": state["disorder.type"], "strength": state["disorder.strength"]}
    if state["disorder.fixed_seed"]:
        disorder["seed"] = state["disorder.seed"]
    data: dict[str, Any] = {"hamiltonian": ham, "disorder": disorder}
    if state["field.mode"] == "sweep":
        data["sweep"] = {"bx": sweep_values(state)}
    for name in names:
        table = {key: state[f"{name}.{key}"] for key in TABLE_KEYS[name]}
        if name == "band_structure":
            text = state["band_structure.band_index"].replace(",", " ").split()
            try:
                table["band_index"] = [int(t) for t in text]
            except ValueError:
                raise ConfigError(
                    "band_structure.band_index: expected whole numbers separated by commas"
                ) from None
        if name in FAULT_TABLES:
            text = state[f"{name}.layers"].replace(",", " ").split()
            try:
                table["layers"] = [int(t) for t in text]
            except ValueError:
                raise ConfigError(
                    f"{name}.layers: expected whole numbers separated by commas"
                ) from None
        if name == "dos" and not state["dos.auto_q"]:
            table["max_q_qc"] = state["dos.max_q_qc"]
        data[name] = table
    return build_config(data)


def sweep_values(state: Mapping[str, Any]) -> list[float | str]:
    """
    sweep.bx for the sweep widgets: evenly spaced values from start to stop
    (one value if start equals stop), then the threshold names if asked for.
    Names are resolved later, against the Hamiltonian, by frame_fields.
    """
    start, stop = float(state["sweep.start"]), float(state["sweep.stop"])
    steps = 1 if start == stop else int(state["sweep.steps"])
    if not 1 <= steps <= MAX_FRAMES:
        raise ConfigError(f"sweep.steps: must be in [1, {MAX_FRAMES}], got {steps}")
    values: list[float | str] = [
        round(float(v), 4) for v in np.linspace(start, stop, steps)
    ]
    if state["sweep.thresholds"]:
        values += applicable_thresholds(state)
    return values


def applicable_thresholds(state: Mapping[str, Any]) -> list[str]:
    """Threshold names that exist for the stack the widgets describe."""
    n = state["hamiltonian.n"]
    if n < 2:
        return []
    names = ["soliton_threshold", "zero_energy_threshold"]
    layer = state["hamiltonian.bernal_layer"]
    if state["hamiltonian.fault"] and layer + 1 != (n - 1) / 2:
        names.insert(1, "soliton_collision_threshold")
    return names


def frame_fields(cfg: Config) -> list[tuple[float, str]]:
    """
    (B_x, label) for every frame cfg describes, in increasing B_x. Without a
    sweep this is the single field hamiltonian.mag[0]. Threshold names
    resolve against the stack; ones that do not apply to it, or fall
    outside the range of the numeric values, are dropped. Repeats (to
    0.01 T) are merged, keeping the threshold's label.
    """
    if not cfg.sweep.bx:
        bx = float(cfg.hamiltonian.mag[0])
        return [(bx, f"{bx:.2f} T")]
    numbers = [float(v) for v in cfg.sweep.bx if not isinstance(v, str)]
    lo, hi = min(numbers, default=-np.inf), max(numbers, default=np.inf)
    frames = {round(v, 2): (v, f"{v:.2f} T") for v in numbers}
    named = [v for v in cfg.sweep.bx if isinstance(v, str)]
    if named:
        found = thresholds(cfg)
        for name in named:
            value = found[name]
            if value is not None and lo - 1e-9 <= value <= hi + 1e-9:
                label = f"{value:.2f} T ({THRESHOLD_LABELS[name].lower()})"
                frames[round(value, 2)] = (value, label)
    return [frames[k] for k in sorted(frames)]


def frame_config(cfg: Config, bx: float) -> Config:
    """cfg as a single run at B_x = bx (B_y unchanged), without the sweep."""
    out = copy.deepcopy(cfg)
    out.sweep.bx = []
    out.hamiltonian.mag = (float(bx), float(cfg.hamiltonian.mag[1]))
    return out


def frames_zip(frames: Iterable[Frame], name: str, config_toml: str, dpi: int = 200) -> bytes:
    """Every frame's publication figure as PNG, plus the config, zipped."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for frame in frames:
            z.writestr(f"{frame.stem}.png", figure_bytes(frame, name, "png", dpi))
        z.writestr("config.toml", config_toml)
    return buf.getvalue()


def thresholds(cfg: Config) -> dict[str, float | None]:
    """
    Characteristic B_x values (T) for the configured stack. None where a
    threshold does not apply: n < 2, no stacking fault for the collision,
    or a fault at the centre of the stack (infinite collision field).
    """
    out: dict[str, float | None] = dict.fromkeys(THRESHOLD_LABELS)
    h = cfg.hamiltonian
    if h.n < 2:
        return out
    ham = make_hamiltonian(cfg)
    out["soliton_threshold"] = float(utils.soliton_threshold(ham))
    out["zero_energy_threshold"] = float(utils.zero_energy_threshold(ham))
    if h.bernal_layer is not None and h.bernal_layer + 1 != (h.n - 1) / 2:
        out["soliton_collision_threshold"] = float(utils.soliton_collision_threshold(ham))
    return out


def calculate(cfg: Config, name: str, executor=None, progress=None) -> Any:
    """
    Run one calculation at hamiltonian.mag and return its result.
    executor and progress go to runner.calculate (LDOS maps only).
    """
    return runner.calculate(cfg, name, executor=executor, progress=progress)


def make_frame(bx: float, label: str, result: Any, toml: str, name: str) -> Frame:
    stem = PurePath(runner.output_path(parse_config(toml), name, result)).stem
    return Frame(bx, label, result, toml, stem)


def figure_bytes(frame: Frame, name: str, fmt: str, dpi: int = 200) -> bytes:
    """The publication (matplotlib) figure of a frame, as png or pdf bytes."""
    fig = runner.figure(parse_config(frame.toml), name, frame.result)
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi)
    return buf.getvalue()
