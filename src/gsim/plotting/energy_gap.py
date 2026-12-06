"""Energy gap against disorder strength, onsite and hopping."""

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from gsim.plotting.common import PLOTS_DIR, get_axes
from gsim.plotting.style import (
    SERIES,
    SINGLE_COLUMN,
    SURFACE,
    annotate,
    field_label,
    style_axes,
    styled,
)
from gsim.results import EnergyGapSweep


@styled
def plot_energy_gap(sweep: EnergyGapSweep, ax: Axes | None = None) -> Figure:
    """
    Mean energy gap against disorder strength, both in meV, with standard
    errors. Onsite disorder: triangles; hopping disorder: circles.
    """
    fig, ax = get_axes(ax, SINGLE_COLUMN)
    to_mev = 1e3
    strengths = sweep.disorder_strengths * to_mev
    series = [
        ("On-site disorder", sweep.onsite_mean, sweep.onsite_err, "^", SERIES[0]),
        ("Hopping disorder", sweep.hopping_mean, sweep.hopping_err, "o", SERIES[1]),
    ]
    for label, mean, err, marker, color in series:
        ax.errorbar(
            strengths,
            mean * to_mev,
            yerr=err * to_mev,
            fmt=marker,
            color=color,
            markersize=4.5,
            markeredgecolor=SURFACE,  # ring keeps overlapping markers apart
            markeredgewidth=0.5,
            ecolor=color,
            elinewidth=0.8,
            capsize=2,
            capthick=0.8,
            label=label,
        )
    ax.set_xlabel(r"Disorder strength $\delta$ (meV)")
    ax.set_ylabel(r"$E_g$ (meV)")
    style_axes(ax)
    ax.margins(x=0.05, y=0.2)
    ax.legend(loc="lower left")
    annotate(ax, field_label(sweep.info))
    return fig


def energy_gap_path(sweep: EnergyGapSweep, root: str = PLOTS_DIR, ext: str = "png") -> str:
    return f"{root}/{sweep.info.file_label}/eg_disorder/EG_RMG_{sweep.info.bx}.{ext}"
