"""Band structure plot: energy against q_x for each band pair."""

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from gsim.plotting.common import PLOTS_DIR, get_axes
from gsim.plotting.style import (
    NEUTRAL,
    SERIES,
    SINGLE_COLUMN,
    annotate,
    field_label,
    style_axes,
    styled,
    zero_line,
)
from gsim.results import BandStructure


@styled
def plot_band_structure(
    bands: BandStructure,
    hitrate: int = 10,
    band_index: list[int] | None = None,
    ax: Axes | None = None,
) -> Figure:
    """
    Plot every ``hitrate``-th band pair, counted outwards from zero energy.
    Highlighted pairs are drawn in the first series colour on top of grey
    bulk bands.
    Args:
        bands: Result of Simulation.band_structure.
        hitrate: Plot one pair out of every ``hitrate`` pairs.
        band_index: Indices (in plotted-pair order) to highlight.
            Defaults to [0, 1] with a Bernal fault, otherwise none.
        ax: Axes to draw on.
    """
    fig, ax = get_axes(ax, SINGLE_COLUMN)
    if not band_index:
        # highlight the two pairs closest to zero energy if bernal fault is present
        band_index = [0, 1] if bands.info.bernal_fault else []

    energies = bands.energies
    to_plot = energies.shape[1] // (2 * hitrate)
    mid = energies.shape[1] // 2
    bulk = {"color": NEUTRAL, "lw": 0.6, "zorder": 1}
    highlight = {"color": SERIES[0], "lw": 1.2, "zorder": 2}
    for n in range(to_plot):
        band = n * hitrate
        style = highlight if n in band_index else bulk
        ax.plot(bands.qx, energies[:, mid + band], **style)
        ax.plot(bands.qx, energies[:, mid - band - 1], **style)

    zero_line(ax)
    ax.set_xlabel(r"$q_x / q_c$")
    ax.set_ylabel(r"$\varepsilon / \gamma_1$")
    ax.set_xlim(0, 1.5)
    ax.set_ylim(-2, 2)
    style_axes(ax)
    annotate(ax, field_label(bands.info))
    return fig


def band_structure_path(
    bands: BandStructure, root: str = PLOTS_DIR, ext: str = "png"
) -> str:
    info = bands.info
    return (
        f"{root}/{info.file_label}/band_structure/"
        f"band_structure_Bx{info.bx:.2f}_{info.disorder_label}.{ext}"
    )
