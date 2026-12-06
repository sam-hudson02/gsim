"""Shared helpers: output root, creating axes, saving figures."""

import os

from matplotlib.axes import Axes
from matplotlib.figure import Figure

PLOTS_DIR = "./plots"


def get_axes(ax: Axes | None, figsize: tuple[float, float]) -> tuple[Figure, Axes]:
    """Return (figure, ax) for ax, or a new standalone Figure with one Axes."""
    if ax is not None:
        return ax.figure, ax
    fig = Figure(figsize=figsize, layout="constrained")
    return fig, fig.add_subplot()


def save_figure(fig: Figure, path: str, dpi: float | None = None) -> str:
    """Save a figure, creating parent directories as needed. Returns the path."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    print(f"Saving figure as {path}")
    if dpi is None:
        fig.savefig(path)
    else:
        fig.savefig(path, dpi=dpi)
    return path
