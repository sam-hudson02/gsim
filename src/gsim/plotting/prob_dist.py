"""Probability density |psi|^2 against atomic site, for one or several states."""

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from gsim.plotting.common import PLOTS_DIR, get_axes
from gsim.plotting.style import (
    SERIES,
    SINGLE_COLUMN,
    SURFACE,
    annotate,
    field_label,
    sci,
    style_axes,
    styled,
)
from gsim.results import RunInfo, States


def _site_axis(ax: Axes, n: int) -> None:
    ax.set_xlabel(r"Site $j$")
    ax.set_ylabel(r"$|\psi_j|^2$")
    ax.set_xlim(0, 2 * n + 1)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, steps=[1, 2, 5, 10]))
    style_axes(ax)


@styled
def plot_prob_dist(psi: np.ndarray, info: RunInfo, ax: Axes | None = None) -> Figure:
    """Plot |psi|^2 against atomic site j = 1 .. 2n (A_1 = 1, B_1 = 2, ...)."""
    fig, ax = get_axes(ax, SINGLE_COLUMN)
    j = np.arange(1, 2 * info.n + 1)
    ax.bar(j, np.abs(psi) ** 2, width=0.8, color=SERIES[0], lw=0)
    _site_axis(ax, info.n)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.12)  # headroom for the field label
    annotate(ax, field_label(info))
    return fig


def prob_dist_path(info: RunInfo, i: int, root: str = PLOTS_DIR, ext: str = "png") -> str:
    return f"{root}/edge_state_Bx{info.bx}_N{info.n}_{i}.{ext}"


@styled
def plot_multi_prob_dist(states: States, ax: Axes | None = None) -> Figure:
    """
    Plot |psi|^2 of several states stacked on top of each other, one series
    colour per state, labelled with its energy. Beyond the two series
    colours, states cycle through lighter tints of the same two hues.
    """
    fig, ax = get_axes(ax, SINGLE_COLUMN)
    info = states.info
    j = np.arange(1, 2 * info.n + 1)
    bottom = np.zeros(2 * info.n)
    for i, psi in enumerate(states.vecs):
        psi_sq = np.abs(psi) ** 2
        e = states.energies[i] / info.gamma_1
        ax.bar(
            j,
            psi_sq,
            width=0.8,
            bottom=bottom,
            color=SERIES[i % len(SERIES)],
            alpha=1.0 if i < len(SERIES) else 0.55,
            edgecolor=SURFACE,
            lw=0.3,  # hairline gap between stacked segments
            label=rf"$\varepsilon/\gamma_1 = {sci(e)}$",
        )
        bottom += psi_sq
    _site_axis(ax, info.n)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.3)  # headroom for legend and label
    ax.legend(loc="upper left")
    annotate(ax, field_label(info))
    return fig


def multi_prob_dist_path(states: States, root: str = PLOTS_DIR, ext: str = "png") -> str:
    info = states.info
    return f"{root}/{info.file_label}/prob_dist/prob_dist_Bx{info.bx:.2f}.{ext}"
