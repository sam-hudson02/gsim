"""Contour plot of one band over (q_x, q_y), with local extrema marked."""

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from gsim.plotting.common import PLOTS_DIR, get_axes
from gsim.plotting.style import (
    FONT,
    INK,
    SEQUENTIAL,
    SINGLE_COLUMN_TALL,
    SURFACE,
    annotate,
    field_label,
    style_axes,
    styled,
)
from gsim.results import TrigWarp


def find_local_extrema(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Find strict local minima and maxima of a 2D array against all 8 neighbours.
    Edge points are never reported.
    Returns:
        (minima, maxima): integer index arrays of shape (k, 2).
    """
    rows, cols = z.shape
    centre = z[1:-1, 1:-1]
    neighbours = [
        z[1 + di : rows - 1 + di, 1 + dj : cols - 1 + dj]
        for di in (-1, 0, 1)
        for dj in (-1, 0, 1)
        if (di, dj) != (0, 0)
    ]
    is_min = np.all([centre < nb for nb in neighbours], axis=0)
    is_max = np.all([centre > nb for nb in neighbours], axis=0)
    return np.argwhere(is_min) + 1, np.argwhere(is_max) + 1


def _levels(z: np.ndarray, step: float, offset: float = 0.0) -> np.ndarray:
    """Contour levels at offset + k * step inside the data range."""
    lo = np.ceil((z.min() - offset) / step) * step + offset
    return np.arange(lo, z.max(), step)


@styled
def plot_trig_warp(tw: TrigWarp, ax: Axes | None = None) -> Figure:
    """
    Isoenergy contours of one band over (q_x, q_y), in units of gamma_1.
    Thin contours every 0.05, labelled contours every 0.2; local minima
    marked with downward triangles, maxima with upward ones.
    """
    fig, ax = get_axes(ax, SINGLE_COLUMN_TALL)
    QX, QY = np.meshgrid(tw.qx, tw.qy, indexing="ij")
    Z = tw.energies[:, :, tw.band_index] / tw.info.gamma_1

    filled = ax.contourf(QX, QY, Z, levels=128, cmap=SEQUENTIAL)
    filled.set_rasterized(True)  # keeps vector output small
    ax.contour(QX, QY, Z, levels=_levels(Z, 0.05), colors=INK, linewidths=0.3,
               alpha=0.45)
    labelled = ax.contour(QX, QY, Z, levels=_levels(Z, 0.2), colors=INK,
                          linewidths=0.7)
    for text in ax.clabel(labelled, inline=True, fontsize=7, fmt="%.1f"):
        text.set_fontfamily(FONT)

    minima, maxima = find_local_extrema(Z)
    for idx, marker in ((minima, "v"), (maxima, "^")):
        if len(idx):
            ax.plot(
                QX[idx[:, 0], idx[:, 1]],
                QY[idx[:, 0], idx[:, 1]],
                ls="none",
                marker=marker,
                markersize=5,
                color=INK,
                markeredgecolor=SURFACE,
                markeredgewidth=0.6,
                zorder=5,
            )

    bar = fig.colorbar(filled, ax=ax, fraction=0.05, pad=0.03)
    bar.set_label(r"$\varepsilon / \gamma_1$")
    bar.locator = MaxNLocator(nbins=5)
    bar.update_ticks()
    bar.ax.minorticks_off()
    style_axes(bar.ax, minor=False)
    bar.ax.tick_params(top=False, left=False, right=True, direction="out")
    bar.outline.set_linewidth(0.6)

    ax.set_xlabel(r"$q_x / q_c$")
    ax.set_ylabel(r"$q_y / q_c$")
    ax.set_aspect("equal")
    style_axes(ax)
    annotate(ax, field_label(tw.info), loc="upper left")
    return fig


def trig_warp_path(tw: TrigWarp, root: str = PLOTS_DIR, ext: str = "png") -> str:
    return f"{root}/{tw.info.file_label}/trig_warp/trig_warp_Bx{tw.info.bx}.{ext}"
