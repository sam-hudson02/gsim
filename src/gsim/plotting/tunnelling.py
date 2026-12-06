"""Tunnelling conductance maps: dI/dV against bias and field or fault.

dI/dV changes sign (aligned graphene tunnelling has negative differential
conductance just past each resonance), so the colour is diverging: blue for
positive, orange for negative, a neutral grey-white at zero, scaled
symmetrically so equal colours mean equal magnitudes.
"""

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator

from gsim.plotting.common import PLOTS_DIR, get_axes
from gsim.plotting.ldos import THRESHOLD_NAMES
from gsim.plotting.style import (
    SERIES,
    SINGLE_COLUMN_TALL,
    SURFACE,
    TICK_SIZE,
    annotate,
    field_label,
    format_number,
    style_axes,
    styled,
)
from gsim.results import TunnellingMap

DIVERGING = LinearSegmentedColormap.from_list(
    "gsim_diverging", [SERIES[1], "#f7f7f7", SERIES[0]]
)


def _settings_label(m: TunnellingMap) -> str:
    return (
        f"$d = {format_number(m.separation)}$ nm, "
        rf"$E_F = {format_number(m.electrode_fermi)}$ meV, "
        rf"$\sigma = {format_number(m.broadening, 1)}$ meV"
    )


def _draw(ax: Axes, m: TunnellingMap, x) -> None:
    g = m.conductance.T
    top = float(np.abs(g).max()) or 1.0
    mesh = ax.pcolormesh(
        x, m.biases, g, cmap=DIVERGING, norm=TwoSlopeNorm(0, -top, top),
        shading="nearest", rasterized=True,
    )
    bar = ax.figure.colorbar(mesh, ax=ax, pad=0.02, fraction=0.06)
    bar.set_label(r"$dI/dV$ (arb.)")
    bar.outline.set_linewidth(0.6)
    bar.ax.tick_params(labelsize=TICK_SIZE, width=0.6, length=2.5, direction="in")
    bar.formatter.set_powerlimits((-2, 2))
    ax.set_ylabel(r"$V$ (mV)")
    ax.set_ylim(m.biases[0], m.biases[-1])


@styled
def plot_tunnelling_field_map(m: TunnellingMap, ax: Axes | None = None) -> Figure:
    """dI/dV against B_x and bias, with the stack's characteristic fields."""
    if m.axis != "bx":
        raise ValueError(f"expected a field map, got axis {m.axis!r}")
    fig, ax = get_axes(ax, SINGLE_COLUMN_TALL)
    bx = np.asarray(m.values, float)
    _draw(ax, m, bx)
    ax.set_xlabel(r"$B_x$ (T)")
    for name, value in sorted(m.thresholds.items(), key=lambda kv: kv[1]):
        ax.axvline(value, color="#4d4d4d", lw=0.6, ls=(0, (3, 2)), zorder=3)
        ax.text(value, 0.985, f" {THRESHOLD_NAMES[name]}", transform=ax.get_xaxis_transform(),
                rotation=90, ha="right", va="top", fontsize=TICK_SIZE - 1, color="#4d4d4d")
    style_axes(ax)
    annotate(ax, _settings_label(m), loc="lower right")
    return fig


@styled
def plot_tunnelling_fault_map(m: TunnellingMap, ax: Axes | None = None) -> Figure:
    """dI/dV against stacking-fault position and bias, at one field."""
    if m.axis != "fault":
        raise ValueError(f"expected a fault map, got axis {m.axis!r}")
    fig, ax = get_axes(ax, SINGLE_COLUMN_TALL)
    k = len(m.values)
    _draw(ax, m, np.arange(k))
    labels = ["none" if v is None else str(v) for v in m.values]
    every = max(1, int(np.ceil(k / 12)))
    ticks = [i for i in range(k) if i % every == 0 or m.values[i] is None]
    ax.set_xticks(ticks, [labels[i] for i in ticks])
    ax.set_xlabel(r"Fault between layers $m$ and $m+1$")
    ax.set_xlim(-0.5, k - 0.5)
    if None in m.values:
        ax.axvline(m.values.index(None) + 0.5, color=SURFACE, lw=1.2, zorder=3)
    style_axes(ax)
    ax.xaxis.set_minor_locator(NullLocator())
    annotate(ax, field_label(m.info), loc="upper right")
    annotate(ax, _settings_label(m), loc="lower right")
    return fig


def tunnelling_field_map_path(m: TunnellingMap, root: str = PLOTS_DIR, ext: str = "png") -> str:
    lo, hi = min(m.values), max(m.values)
    return (
        f"{root}/{m.info.file_label}/tunnelling/tunnelling_field_Bx{lo:.0f}-{hi:.0f}"
        f"_EF{m.electrode_fermi:g}_{m.info.disorder_label}.{ext}"
    )


def tunnelling_fault_map_path(m: TunnellingMap, root: str = PLOTS_DIR, ext: str = "png") -> str:
    return (
        f"{root}/{m.info.file_label}/tunnelling/tunnelling_fault_Bx{m.info.bx:.2f}"
        f"_EF{m.electrode_fermi:g}_{m.info.disorder_label}.{ext}"
    )
