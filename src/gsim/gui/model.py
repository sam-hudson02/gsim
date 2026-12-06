"""GUI logic that does not need Streamlit: config in, rendered figures out.

Kept apart from app.py so it can be tested without a browser session.
"""

import io
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from pathlib import PurePath
from typing import Any

from matplotlib.figure import Figure

from gsim import runner, utils
from gsim.config import Config, ConfigError, build_config, make_hamiltonian

# Calculations the GUI offers, in tab order, with their tab titles.
TABS = {
    "band_structure": "Band structure",
    "prob_edge": "Edge states",
    "dos": "Density of states",
    "energy_gap": "Energy gap",
    "evals_comparison": "Eigenvalues vs disorder",
}

# Lighter than the schema defaults, so a first click returns in seconds.
# Anything changed in the GUI, or loaded from a config file, wins.
QUICK_DEFAULTS = {
    "band_structure": {"samples": 300},
    "dos": {"q_steps": 201, "steps": 400},
    "energy_gap": {"samples": 100},
    "evals_comparison": {"max_disorder_strength": 0.2, "samples": 50, "passes": 50},
}

# Widget keys per calculation table: plain scalar fields, one widget each.
# band_index and max_q_qc need converting and are handled separately.
TABLE_KEYS = {
    "band_structure": ("samples", "max_qx_qc", "hitrate"),
    "prob_edge": ("start", "end"),
    "dos": ("energy_range", "steps", "r", "q_steps", "broadening"),
    "energy_gap": ("max_disorder_strength", "samples"),
    "evals_comparison": ("max_disorder_strength", "samples", "passes"),
}
assert set(TABLE_KEYS) == set(TABS)

NM = 1e-9  # the interlayer distance is shown in nm and stored in m

THRESHOLD_LABELS = {
    "soliton_threshold": "Soliton",
    "soliton_collision_threshold": "Soliton collision",
    "zero_energy_threshold": "Zero energy",
}


@dataclass(frozen=True)
class Rendered:
    """A finished plot, as the bytes the page shows and offers for download."""

    png: bytes
    pdf: bytes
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
    return state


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
        if name == "dos" and not state["dos.auto_q"]:
            table["max_q_qc"] = state["dos.max_q_qc"]
        data[name] = table
    return build_config(data)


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


def render(cfg: Config, name: str, dpi: int = 200) -> Rendered:
    """Compute one calculation at hamiltonian.mag and render it."""
    fig, path = runner.compute(cfg, name)
    return Rendered(
        png=_to_bytes(fig, "png", dpi),
        pdf=_to_bytes(fig, "pdf", dpi),
        stem=PurePath(path).stem,
    )


def _to_bytes(fig: Figure, fmt: str, dpi: int) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi)
    return buf.getvalue()
