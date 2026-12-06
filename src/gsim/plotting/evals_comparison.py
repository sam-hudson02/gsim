"""Eigenvalues against disorder strength, as a scatter."""

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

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
from gsim.results import EvalsComparison


@styled
def plot_evals_comparison(cmp: EvalsComparison, ax: Axes | None = None) -> Figure:
    """
    Every eigenvalue from every disorder realisation, in units of gamma_1,
    at its disorder strength in meV.
    """
    fig, ax = get_axes(ax, SINGLE_COLUMN)
    for ds, evals in zip(cmp.disorder_strengths, cmp.evals):
        evals = np.asarray(evals)
        points = ax.scatter(
            np.full(len(evals), ds * 1e3),
            evals / cmp.info.gamma_1,
            color=SERIES[0],
            s=1.5,
            alpha=0.35,
            lw=0,
        )
        points.set_rasterized(True)  # thousands of points: keep vector output small
    zero_line(ax)
    ax.set_xlabel(r"Disorder strength $\delta$ (meV)")
    ax.set_ylabel(r"$\varepsilon / \gamma_1$")
    style_axes(ax)
    annotate(ax, field_label(cmp.info))
    return fig


def evals_comparison_path(
    cmp: EvalsComparison, root: str = PLOTS_DIR, ext: str = "png"
) -> str:
    return f"{root}/evals_comparison/evals_Bx{cmp.info.bx}_N{cmp.info.n}.{ext}"
