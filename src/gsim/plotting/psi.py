"""Wavefunction amplitude on each sublattice, per cell."""

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from gsim.plotting.common import PLOTS_DIR, get_axes
from gsim.plotting.style import (
    SERIES,
    SINGLE_COLUMN,
    annotate,
    field_label,
    style_axes,
    styled,
    zero_line,
)
from gsim.results import RunInfo


@styled
def plot_psi(psi: np.ndarray, info: RunInfo, ax: Axes | None = None) -> Figure:
    """
    Plot the real part of a wavefunction as bars, with the A and B sites of
    each cell (layer) side by side.
    """
    fig, ax = get_axes(ax, SINGLE_COLUMN)
    m = np.arange(1, info.n + 1)  # cell index
    width = 0.4
    ax.bar(m - width / 2, np.real(psi[0::2]), width=width, color=SERIES[0], lw=0,
           label=r"$A$ sites")
    ax.bar(m + width / 2, np.real(psi[1::2]), width=width, color=SERIES[1], lw=0,
           label=r"$B$ sites")
    zero_line(ax)

    limit = 1.25 * max(np.abs(np.real(psi)).max(), 1e-12)
    ax.set_ylim(-limit, limit)
    ax.set_xlim(0.4, info.n + 0.6)
    ax.set_xlabel(r"Layer $m$")
    ax.set_ylabel(r"$\mathrm{Re}\,\psi$")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, steps=[1, 2, 5, 10]))
    style_axes(ax)
    ax.xaxis.set_minor_locator(MaxNLocator(nbins="auto", integer=True, steps=[1]))
    ax.legend(loc="lower left", ncols=2)
    annotate(ax, field_label(info))
    return fig


def psi_path(info: RunInfo, i: int, root: str = PLOTS_DIR, ext: str = "png") -> str:
    return f"{root}/psi_edge/edge_state_Bx{info.bx}_N{info.n}_{i}.{ext}"
