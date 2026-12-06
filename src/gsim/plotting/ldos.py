"""Local density of states maps: what an STM tip on one layer would measure.

Both maps put energy on the y axis, as scanning tunnelling spectroscopy
does (sample bias in mV), and the LDOS as colour on the one-hue sequential
ramp. The colour scale is a square root by default: the surface flat band
gives a peak many times higher than the bulk bands, and on a linear scale
the bulk subbands, where the fault and the field leave their marks, all but
vanish.
"""

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import Normalize, PowerNorm
from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator

from gsim.plotting.common import PLOTS_DIR, get_axes
from gsim.plotting.style import (
    SEQUENTIAL,
    SINGLE_COLUMN_TALL,
    SURFACE,
    TICK_SIZE,
    annotate,
    field_label,
    format_number,
    style_axes,
    styled,
)
from gsim.results import LdosMap

THRESHOLD_NAMES = {
    "soliton_threshold": "soliton",
    "soliton_collision_threshold": "collision",
    "zero_energy_threshold": "zero energy",
}


def _settings_label(m: LdosMap) -> str:
    return (
        f"{'all layers' if m.layer is None else f'layer {m.layer}'}, $T = {format_number(m.temperature, 1)}$ K, "
        rf"$\sigma = {format_number(m.broadening, 1)}$ meV"
    )


def _draw(ax: Axes, m: LdosMap, x_edges: np.ndarray, gamma: float | None):
    """pcolormesh of the map on the given x cell edges, with a colourbar."""
    e = m.energies
    de = e[1] - e[0]
    y_edges = np.concatenate([e - de / 2, [e[-1] + de / 2]])
    norm = Normalize(vmin=0) if gamma is None else PowerNorm(gamma, vmin=0)
    mesh = ax.pcolormesh(
        x_edges, y_edges, m.ldos.T, cmap=SEQUENTIAL, norm=norm, rasterized=True
    )
    bar = ax.figure.colorbar(mesh, ax=ax, pad=0.02, fraction=0.06)
    bar.set_label(r"LDOS (eV$^{-1}$ $a^{-2}$)")
    bar.outline.set_linewidth(0.6)
    bar.ax.tick_params(labelsize=TICK_SIZE, width=0.6, length=2.5, direction="in")
    ax.set_ylabel(r"$E$ (meV)")
    ax.set_ylim(e[0], e[-1])
    return bar


@styled
def plot_ldos_field_map(
    m: LdosMap, ax: Axes | None = None, gamma: float | None = 0.5
) -> Figure:
    """
    LDOS on one layer against B_x and energy, with the stack's
    characteristic fields marked.

    Args:
        gamma: Colour scale exponent (0.5 is a square root); None for linear.
    """
    if m.axis != "bx":
        raise ValueError(f"expected a field map, got axis {m.axis!r}")
    fig, ax = get_axes(ax, SINGLE_COLUMN_TALL)
    bx = np.asarray(m.values, float)
    step = bx[1] - bx[0] if len(bx) > 1 else 1.0
    x_edges = np.concatenate([bx - step / 2, [bx[-1] + step / 2]])
    _draw(ax, m, x_edges, gamma)
    ax.set_xlabel(r"$B_x$ (T)")
    ax.set_xlim(x_edges[0], x_edges[-1])
    for name, value in sorted(m.thresholds.items(), key=lambda kv: kv[1]):
        ax.axvline(value, color=SURFACE, lw=0.6, ls=(0, (3, 2)), zorder=3)
        ax.text(
            value,
            0.985,
            f" {THRESHOLD_NAMES[name]}",
            transform=ax.get_xaxis_transform(),
            rotation=90,
            ha="right",
            va="top",
            fontsize=TICK_SIZE - 1,
            color=SURFACE,
            zorder=4,
        )
    style_axes(ax)
    if m.info.by:
        annotate(ax, rf"$B_y = {format_number(m.info.by)}\,\mathrm{{T}}$")
    annotate(ax, _settings_label(m), loc="lower right")
    return fig


@styled
def plot_ldos_fault_map(
    m: LdosMap, ax: Axes | None = None, gamma: float | None = 0.5
) -> Figure:
    """
    LDOS on one layer against stacking-fault position and energy. Column m
    has the fault between layers m and m + 1; a column marked "none" has no
    fault.

    Args:
        gamma: Colour scale exponent (0.5 is a square root); None for linear.
    """
    if m.axis != "fault":
        raise ValueError(f"expected a fault map, got axis {m.axis!r}")
    fig, ax = get_axes(ax, SINGLE_COLUMN_TALL)
    k = len(m.values)
    _draw(ax, m, np.arange(k + 1) - 0.5, gamma)
    labels = ["none" if v is None else str(v) for v in m.values]
    # Thin out labels on long axes so they do not collide.
    every = max(1, int(np.ceil(k / 12)))
    ticks = [i for i in range(k) if i % every == 0 or m.values[i] is None]
    ax.set_xticks(ticks, [labels[i] for i in ticks])
    ax.set_xlabel(r"Fault between layers $m$ and $m+1$")
    ax.set_xlim(-0.5, k - 0.5)
    if None in m.values:
        # Separate the no-fault reference column from the fault positions.
        ax.axvline(m.values.index(None) + 0.5, color=SURFACE, lw=1.2, zorder=3)
    style_axes(ax)
    ax.xaxis.set_minor_locator(NullLocator())  # columns are discrete
    annotate(ax, field_label(m.info), loc="upper right")
    annotate(ax, _settings_label(m), loc="lower right")
    return fig


def ldos_field_map_path(m: LdosMap, root: str = PLOTS_DIR, ext: str = "png") -> str:
    info = m.info
    lo, hi = min(m.values), max(m.values)
    return (
        f"{root}/{info.file_label}/ldos/ldos_field_Bx{lo:.0f}-{hi:.0f}"
        f"_layer{m.layer}_{info.disorder_label}.{ext}"
    )


def ldos_fault_map_path(m: LdosMap, root: str = PLOTS_DIR, ext: str = "png") -> str:
    info = m.info
    return (
        f"{root}/{info.file_label}/ldos/ldos_fault_Bx{info.bx:.2f}"
        f"_layer{m.layer}_{info.disorder_label}.{ext}"
    )
