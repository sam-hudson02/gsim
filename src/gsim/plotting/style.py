"""House style for every plot: journal-sized figures, STIX text, quiet axes.

Sizes follow two-column physics journals (APS, IOP): single column is
3.4 in wide, double column 7.0 in. Text is STIX (Times-like) in both plain
text and maths, at 8-9 pt, so figures match a typeset paper at 100% scale.

Colour roles:
- INK / INK_SECONDARY: text, axes, ticks.
- NEUTRAL: context marks (bulk bands), recessive so highlights stand out.
- SERIES: categorical slots, always used in this order. Blue then orange
  passes colour-vision-deficiency checks; orange is under 3:1 contrast
  on white, so it always comes with a legend and a different marker or
  position, never colour alone.
- SEQUENTIAL: one-hue blue ramp, light (low) to dark (high).
- REFERENCE: dashed reference lines (zero energy, zero amplitude).
"""

import functools
from collections.abc import Callable, Iterable

import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import AutoMinorLocator

from gsim.results import RunInfo

SINGLE_COLUMN = (3.4, 2.55)
SINGLE_COLUMN_TALL = (3.4, 2.9)
DOUBLE_COLUMN = (7.0, 2.8)

INK = "#191919"
INK_SECONDARY = "#666666"
NEUTRAL = "#9a9a9a"
REFERENCE = "#b5b5b5"
SURFACE = "#ffffff"
SERIES = ("#257de0", "#f47230")  # blue, orange
SEQUENTIAL_COLOURS = (
    "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e",
)
SEQUENTIAL = LinearSegmentedColormap.from_list("gsim_blues", list(SEQUENTIAL_COLOURS))

FONT = "STIXGeneral"
FONT_SIZE = 9
TICK_SIZE = 8
LINE_WIDTH = 1.0
AXES_WIDTH = 0.6

RC = {
    "font.family": FONT,
    "mathtext.fontset": "stix",
    "font.size": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "axes.titlesize": FONT_SIZE,
    "legend.fontsize": TICK_SIZE,
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "axes.linewidth": AXES_WIDTH,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.labelpad": 3,
    "lines.linewidth": LINE_WIDTH,
    "legend.frameon": False,
    "legend.handlelength": 1.4,
    "legend.borderaxespad": 0.4,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,  # embed TrueType so text stays editable in the PDF
    "svg.fonttype": "none",
}


def styled(plot: Callable) -> Callable:
    """Run a plot function with the house rcParams active."""

    @functools.wraps(plot)
    def wrapper(*args, **kwargs):
        with mpl.rc_context(RC):
            return plot(*args, **kwargs)

    return wrapper


def style_axes(ax: Axes, minor: bool = True) -> None:
    """
    Frame, ticks and tick labels in the house style. Applied explicitly
    (not only through rcParams) so it also holds for axes the caller made,
    and for tick labels, which matplotlib creates at draw time.
    """
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(AXES_WIDTH)
    ax.tick_params(
        which="both",
        direction="in",
        top=True,
        right=True,
        colors=INK,
        width=AXES_WIDTH,
        labelsize=TICK_SIZE,
        labelfontfamily=FONT,
        pad=3,
    )
    # Axis labels exist from the moment the axes are made, so a caller's axes
    # keep matplotlib's default font unless it is set here.
    for label in (ax.xaxis.label, ax.yaxis.label):
        label.set_fontfamily(FONT)
        label.set_fontsize(FONT_SIZE)
        label.set_math_fontfamily("stix")
        label.set_color(INK)
    ax.tick_params(which="major", length=3.5)
    ax.tick_params(which="minor", length=1.8)
    if minor:
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.grid(False)


def zero_line(ax: Axes, axis: str = "y") -> None:
    """Dashed reference line at zero, drawn under the data."""
    line = ax.axhline if axis == "y" else ax.axvline
    line(0, color=REFERENCE, lw=0.5, ls=(0, (4, 3)), zorder=0)


def format_number(value: float, digits: int = 2) -> str:
    """43.94 -> '43.94', 50.0 -> '50', 2197.18 -> '2197.18'."""
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def sci(value: float, digits: int = 2) -> str:
    """Scientific notation as mathtext: 6.14e-04 -> '6.14\\times10^{-4}'."""
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    exponent = int(exponent)
    if -2 <= exponent <= 2:
        return format_number(value, digits + max(0, -exponent))
    return rf"{mantissa}\times10^{{{exponent}}}"


def field_label(info: RunInfo) -> str:
    text = rf"$B_x = {format_number(info.bx)}\,\mathrm{{T}}$"
    if info.by:
        text += rf", $B_y = {format_number(info.by)}\,\mathrm{{T}}$"
    return text


def annotate(ax: Axes, text: str, loc: str = "upper right") -> None:
    """Small label inside a corner of the axes, e.g. the field strength."""
    x = 0.97 if "right" in loc else 0.03
    y = 0.95 if "upper" in loc else 0.05
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha="right" if "right" in loc else "left",
        va="top" if "upper" in loc else "bottom",
        fontsize=TICK_SIZE,
        color=INK,
        fontfamily=FONT,
        math_fontfamily="stix",
        bbox={"boxstyle": "square,pad=0.15", "fc": SURFACE, "ec": "none", "alpha": 0.85},
        zorder=10,
    )


def label_panels(axes: Iterable[Axes], labels: str = "abcdefghij") -> None:
    """
    Mark panels (a), (b), ... above the top-left corner of each frame.

    The letter's left edge sits on the left edge of the panel's y-axis
    label, so it lines up with the outermost text of its panel, and its
    baseline sits just above the frame, so letters in one row share a
    baseline. Positions resolve at draw time, after layout.
    """
    for ax, letter in zip(axes, labels):
        # x from the y-label's bounding box, y in axes fraction. Without a
        # y-label, fall back to a fixed offset left of the frame.
        x_coords = ax.yaxis.label if ax.get_ylabel() else "axes fraction"
        ax.annotate(
            f"({letter})",
            xy=(0 if ax.get_ylabel() else -0.12, 1),
            xycoords=(x_coords, "axes fraction"),
            xytext=(0, 4),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=FONT_SIZE + 1,
            fontfamily=FONT,
            color=INK,
            annotation_clip=False,
        )
