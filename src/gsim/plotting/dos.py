"""Density of states plot."""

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
)
from gsim.results import DensityOfStates


@styled
def plot_dos(dos: DensityOfStates, ax: Axes | None = None) -> Figure:
    """Density of states against energy, both in units built from gamma_1."""
    fig, ax = get_axes(ax, SINGLE_COLUMN)
    ax.fill_between(dos.energies, dos.dos, color=SERIES[0], alpha=0.12, lw=0)
    ax.plot(dos.energies, dos.dos, color=SERIES[0], lw=1.0)
    ax.set_xlabel(r"$\varepsilon / \gamma_1$")
    ax.set_ylabel(r"$g(\varepsilon)$ $(\gamma_1^{-1} a^{-2})$")
    ax.set_xlim(-dos.max_e, dos.max_e)
    ax.set_ylim(0, dos.dos.max() * 1.15)
    style_axes(ax)
    annotate(ax, field_label(dos.info))
    return fig


def dos_path(dos: DensityOfStates, root: str = PLOTS_DIR, ext: str = "png") -> str:
    info = dos.info
    return (
        f"{root}/{info.file_label}/dos/dos_Bx{info.bx:.2f}_{info.disorder_label}.{ext}"
    )
