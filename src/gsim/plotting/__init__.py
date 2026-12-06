"""Plots for Simulation results, one module per kind of plot.

Each plot_* function draws a result onto a matplotlib Axes and returns the
Figure. Pass ``ax`` to draw into an existing figure (subplots, a GUI canvas);
leave it out to get a new standalone Figure. Nothing here saves or shows a
figure: call save_figure with the matching *_path function for that.

Figures are created with matplotlib.figure.Figure rather than pyplot, so no
GUI backend or global pyplot state is involved.
"""

from gsim.plotting.common import PLOTS_DIR, get_axes, save_figure
from gsim.plotting.style import label_panels
from gsim.plotting.band_structure import plot_band_structure, band_structure_path
from gsim.plotting.energy_gap import plot_energy_gap, energy_gap_path
from gsim.plotting.psi import plot_psi, psi_path
from gsim.plotting.prob_dist import (
    multi_prob_dist_path,
    plot_multi_prob_dist,
    plot_prob_dist,
    prob_dist_path,
)
from gsim.plotting.dos import plot_dos, dos_path
from gsim.plotting.tunnelling import (
    plot_tunnelling_fault_map,
    plot_tunnelling_field_map,
    tunnelling_fault_map_path,
    tunnelling_field_map_path,
)
from gsim.plotting.ldos import (
    ldos_fault_map_path,
    ldos_field_map_path,
    plot_ldos_fault_map,
    plot_ldos_field_map,
)
from gsim.plotting.evals_comparison import plot_evals_comparison, evals_comparison_path
from gsim.plotting.trig_warp import find_local_extrema, plot_trig_warp, trig_warp_path

__all__ = [
    "PLOTS_DIR",
    "get_axes",
    "save_figure",
    "label_panels",
    "plot_band_structure",
    "band_structure_path",
    "plot_energy_gap",
    "energy_gap_path",
    "plot_psi",
    "psi_path",
    "plot_prob_dist",
    "prob_dist_path",
    "plot_multi_prob_dist",
    "multi_prob_dist_path",
    "plot_dos",
    "dos_path",
    "plot_evals_comparison",
    "evals_comparison_path",
    "find_local_extrema",
    "plot_trig_warp",
    "trig_warp_path",
]
