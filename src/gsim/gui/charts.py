"""Interactive Plotly charts for the GUI, drawn from the same result
objects as the publication figures in gsim.plotting.

The charts share the figures' colour roles (grey context bands, blue then
orange highlights, the one-hue blue ramp) but leave fonts, background and
grid to Streamlit's theme, so they follow light and dark mode. Labels use
Plotly's HTML subset (<sub>, <sup>) since Plotly has no LaTeX here.
"""

import numpy as np
import plotly.graph_objects as go

from gsim.plotting.style import NEUTRAL, REFERENCE, SEQUENTIAL_COLOURS, SERIES

# Diverging scale for signed quantities (dI/dV): orange negative, blue
# positive, near-white zero, as in plotting.tunnelling.
DIVERGING = [[0, SERIES[1]], [0.5, "#f7f7f7"], [1, SERIES[0]]]
from gsim.results import (
    BandStructure,
    DensityOfStates,
    EnergyGapSweep,
    EvalsComparison,
    LdosMap,
    RunInfo,
    States,
    TunnellingMap,
)

EPS = "ε/γ<sub>1</sub>"
HEIGHT = 500
COLOURSCALE = [
    [i / (len(SEQUENTIAL_COLOURS) - 1), c] for i, c in enumerate(SEQUENTIAL_COLOURS)
]
LDOS_UNITS = "eV<sup>-1</sup> a<sup>-2</sup>"
THRESHOLD_NAMES = {
    "soliton_threshold": "soliton",
    "soliton_collision_threshold": "collision",
    "zero_energy_threshold": "zero energy",
}


def number(value: float, digits: int = 3) -> str:
    """Compact number for labels: 6.14e-04 -> '6.14×10<sup>-4</sup>'."""
    if value == 0:
        return "0"
    exponent = int(np.floor(np.log10(abs(value))))
    if -2 <= exponent <= 3:
        return f"{value:.{max(digits - 1 - exponent, 0)}f}".rstrip("0").rstrip(".")
    mantissa = value / 10.0**exponent
    return f"{mantissa:.{digits - 1}f}×10<sup>{exponent}</sup>"


def field_text(info: RunInfo) -> str:
    text = f"B<sub>x</sub> = {number(float(info.bx), 4)} T"
    if info.by:
        text += f", B<sub>y</sub> = {number(float(info.by), 4)} T"
    return text


def _base(fig: go.Figure, x_title: str, y_title: str, key: str, note: str = "") -> go.Figure:
    """
    Shared layout. uirevision keeps zoom and pan when the data changes,
    e.g. when a sweep slider swaps in the next field, as long as key stays
    the same.
    """
    # The note (field, LDOS settings) is a left-aligned title, clear of the
    # toolbar at the top right; the legend sits inside the plot, top right.
    fig.update_layout(
        height=HEIGHT,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
        title={"text": note, "x": 0, "xanchor": "left", "font": {"size": 14}},
        xaxis_title=x_title,
        yaxis_title=y_title,
        uirevision=key,
        hovermode="closest",
        legend={"x": 0.99, "xanchor": "right", "y": 0.99, "yanchor": "top",
                "bgcolor": "rgba(255,255,255,0.7)"},
    )
    fig.update_xaxes(showline=True, mirror=True, ticks="inside", zeroline=False)
    fig.update_yaxes(showline=True, mirror=True, ticks="inside", zeroline=False)
    return fig


def _zero_line(fig: go.Figure) -> None:
    fig.add_hline(y=0, line={"color": REFERENCE, "width": 1, "dash": "dash"}, layer="below")


def band_structure(
    bands: BandStructure, hitrate: int = 1, band_index: list[int] | None = None
) -> go.Figure:
    """Same bands and highlights as plotting.plot_band_structure."""
    if not band_index:
        band_index = [0, 1] if bands.info.bernal_fault else []
    e = bands.energies
    mid = e.shape[1] // 2
    pairs = e.shape[1] // (2 * hitrate)
    gap = np.array([np.nan])
    bulk_x, bulk_y = [], []
    fig = go.Figure()
    hover = f"q<sub>x</sub>/q<sub>c</sub> = %{{x:.4f}}<br>{EPS} = %{{y:.5g}}<extra>%{{fullData.name}}</extra>"
    for n in range(pairs):
        band = n * hitrate
        upper, lower = e[:, mid + band], e[:, mid - band - 1]
        if n in band_index:
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([bands.qx, gap, bands.qx]),
                    y=np.concatenate([upper, gap, lower]),
                    mode="lines",
                    line={"color": SERIES[0], "width": 2.5},
                    name=f"pair {n}",
                    hovertemplate=hover,
                )
            )
        else:
            bulk_x += [bands.qx, gap, bands.qx, gap]
            bulk_y += [upper, gap, lower, gap]
    if bulk_x:
        fig.add_trace(
            go.Scatter(
                x=np.concatenate(bulk_x), y=np.concatenate(bulk_y), mode="lines",
                line={"color": NEUTRAL, "width": 1}, name="bulk bands",
                hovertemplate=hover,
            )
        )
        fig.data = fig.data[-1:] + fig.data[:-1]  # bulk underneath highlights
    _zero_line(fig)
    fig.update_xaxes(range=[0, 1.5])
    fig.update_yaxes(range=[-2, 2])
    return _base(fig, "q<sub>x</sub>/q<sub>c</sub>", EPS, "band_structure", field_text(bands.info))


def prob_edge(states: States) -> go.Figure:
    """Stacked |psi_j|^2 per state, as plotting.plot_multi_prob_dist."""
    info = states.info
    sites = np.arange(1, 2 * info.n + 1)
    fig = go.Figure()
    for i, psi in enumerate(states.vecs):
        e = states.energies[i] / info.gamma_1
        fig.add_trace(
            go.Bar(
                x=sites,
                y=np.abs(psi) ** 2,
                name=f"{EPS} = {number(float(np.real(e)))}",
                marker={"color": SERIES[i % len(SERIES)], "opacity": 1 if i < 2 else 0.55},
                hovertemplate="site %{x}<br>|ψ|² = %{y:.4f}<extra>%{fullData.name}</extra>",
            )
        )
    fig.update_layout(barmode="stack", bargap=0.15)
    return _base(fig, "Site j", "|ψ<sub>j</sub>|<sup>2</sup>", "prob_edge", field_text(info))


def dos(result: DensityOfStates) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=result.energies, y=result.dos, mode="lines", fill="tozeroy",
            line={"color": SERIES[0], "width": 1.5}, name="DOS",
            hovertemplate=f"{EPS} = %{{x:.4f}}<br>g = %{{y:.4g}}<extra></extra>",
        )
    )
    fig.update_xaxes(range=[-result.max_e, result.max_e])
    return _base(
        fig, EPS, "g(ε) (γ<sub>1</sub><sup>-1</sup> a<sup>-2</sup>)", "dos", field_text(result.info)
    )


def energy_gap(sweep: EnergyGapSweep) -> go.Figure:
    x = sweep.disorder_strengths * 1e3
    fig = go.Figure()
    for name, mean, err, symbol, colour in (
        ("On-site disorder", sweep.onsite_mean, sweep.onsite_err, "triangle-up", SERIES[0]),
        ("Hopping disorder", sweep.hopping_mean, sweep.hopping_err, "circle", SERIES[1]),
    ):
        fig.add_trace(
            go.Scatter(
                x=x, y=mean * 1e3, mode="markers", name=name,
                error_y={"type": "data", "array": err * 1e3, "color": colour, "thickness": 1},
                marker={"symbol": symbol, "color": colour, "size": 8,
                        "line": {"color": "white", "width": 0.5}},
                hovertemplate="δ = %{x:.3g} meV<br>E<sub>g</sub> = %{y:.4g} meV<extra>%{fullData.name}</extra>",
            )
        )
    return _base(fig, "Disorder strength δ (meV)", "E<sub>g</sub> (meV)", "energy_gap",
                 field_text(sweep.info))


def evals_comparison(cmp: EvalsComparison) -> go.Figure:
    xs, ys = [], []
    for ds, evals in zip(cmp.disorder_strengths, cmp.evals):
        evals = np.asarray(evals)
        xs.append(np.full(len(evals), ds * 1e3))
        ys.append(evals / cmp.info.gamma_1)
    fig = go.Figure(
        go.Scattergl(
            x=np.concatenate(xs), y=np.concatenate(ys), mode="markers",
            marker={"color": SERIES[0], "size": 3, "opacity": 0.35}, name="eigenvalues",
            hovertemplate=f"δ = %{{x:.3g}} meV<br>{EPS} = %{{y:.4g}}<extra></extra>",
        )
    )
    _zero_line(fig)
    return _base(fig, "Disorder strength δ (meV)", EPS, "evals_comparison", field_text(cmp.info))


def _sqrt_colourbar(values: np.ndarray) -> dict:
    """Colour bar ticks in LDOS units for a heatmap coloured by sqrt(LDOS)."""
    top = float(values.max()) or 1.0
    ticks = np.array([t for t in _nice_ticks(top) if t <= top])
    return {
        "title": {"text": f"LDOS<br>({LDOS_UNITS})", "side": "right"},
        "tickvals": np.sqrt(ticks),
        "ticktext": [number(float(t), 2) for t in ticks],
    }


def _nice_ticks(top: float) -> list[float]:
    step = 10.0 ** np.floor(np.log10(top / 5))
    for factor in (1, 2, 2.5, 5, 10):
        if top / (step * factor) <= 6:
            step *= factor
            break
    return list(np.arange(0, top + step / 2, step))


def _ldos_heatmap(m: LdosMap, x, x_hover: str) -> go.Heatmap:
    """
    Colour is sqrt(LDOS), as in the publication figure, so the bulk bands
    stay visible next to the surface peak; hover shows the LDOS itself.
    """
    return go.Heatmap(
        x=x,
        y=m.energies,
        z=np.sqrt(np.clip(m.ldos.T, 0, None)),
        customdata=m.ldos.T,
        colorscale=COLOURSCALE,
        zmin=0,
        colorbar=_sqrt_colourbar(m.ldos),
        hovertemplate=f"{x_hover}<br>E = %{{y:.2f}} meV<br>LDOS = %{{customdata:.4g}}<extra></extra>",
    )


def _ldos_note(m: LdosMap) -> str:
    return (
        f"{'all layers' if m.layer is None else f'layer {m.layer}'}, T = {number(m.temperature, 3)} K, "
        f"σ = {number(m.broadening, 3)} meV"
    )


def ldos_field(m: LdosMap) -> go.Figure:
    fig = go.Figure(_ldos_heatmap(m, list(m.values), "B<sub>x</sub> = %{x:.2f} T"))
    for name, value in sorted(m.thresholds.items(), key=lambda kv: kv[1]):
        fig.add_vline(
            x=value, line={"color": "white", "width": 1, "dash": "dash"},
            annotation_text=THRESHOLD_NAMES[name], annotation_position="top left",
            annotation_font_color="white",
        )
    note = _ldos_note(m)
    if m.info.by:
        note = f"B<sub>y</sub> = {number(float(m.info.by), 4)} T, " + note
    return _base(fig, "B<sub>x</sub> (T)", "E (meV)", "ldos_field", note)


def fault_label(value) -> str:
    return "none" if value is None else str(value)


def ldos_fault(m: LdosMap) -> go.Figure:
    labels = [fault_label(v) for v in m.values]
    fig = go.Figure(_ldos_heatmap(m, labels, "fault m = %{x}"))
    fig.update_xaxes(type="category")
    return _base(
        fig, "Fault between layers m and m+1", "E (meV)", "ldos_fault",
        f"{field_text(m.info)}, {_ldos_note(m)}",
    )


def column_label(m, index: int) -> str:
    """Label of one column of an LDOS or tunnelling map."""
    value = m.values[index]
    if m.axis == "bx":
        return f"B<sub>x</sub> = {number(float(value), 4)} T"
    return "no fault" if value is None else f"fault m = {value}"


def _cuts(m, rows: np.ndarray, x: np.ndarray, indices, x_title, y_title, hover_y, key):
    """
    Rows of a map, chosen by index, overlaid as lines. Columns are an
    ordered quantity (field, depth), so they take colours along the blue
    ramp, light to dark, rather than unrelated hues; no-fault is grey.
    """
    fig = go.Figure()
    ramp = SEQUENTIAL_COLOURS[2:]  # the lightest steps are too faint for lines
    ordered = sorted(indices)
    for k, i in enumerate(ordered):
        if m.values[i] is None:
            colour = NEUTRAL
        elif len(ordered) == 1:
            colour = SERIES[0]
        else:
            colour = ramp[round(k * (len(ramp) - 1) / (len(ordered) - 1))]
        fig.add_trace(
            go.Scatter(
                x=x, y=rows[i], mode="lines", name=column_label(m, i),
                line={"color": colour, "width": 1.8},
                hovertemplate=f"%{{x:.2f}}<br>{hover_y} = %{{y:.4g}}<extra>%{{fullData.name}}</extra>",
            )
        )
    fig.update_layout(height=360)
    return _base(fig, x_title, y_title, key)


def ldos_cuts(m: LdosMap, indices: list[int]) -> go.Figure:
    """LDOS(E) of the chosen columns of an LDOS map."""
    return _cuts(m, m.ldos, m.energies, indices, "E (meV)", f"LDOS ({LDOS_UNITS})",
                 "LDOS", f"{m.axis}_cuts")


def tunnelling_cuts(m: TunnellingMap, indices: list[int]) -> go.Figure:
    """dI/dV(V) of the chosen columns of a tunnelling map."""
    fig = _cuts(m, m.conductance, m.biases, indices, "V (mV)", "dI/dV (arb.)", "dI/dV",
                f"tunnelling_{m.axis}_cuts")
    _zero_line(fig)
    return fig


def _tunnelling_heatmap(m: TunnellingMap, x, x_hover: str) -> go.Heatmap:
    top = float(np.abs(m.conductance).max()) or 1.0
    return go.Heatmap(
        x=x, y=m.biases, z=m.conductance.T, colorscale=DIVERGING,
        zmid=0, zmin=-top, zmax=top,
        colorbar={"title": {"text": "dI/dV<br>(arb.)", "side": "right"},
                  "exponentformat": "power"},
        hovertemplate=f"{x_hover}<br>V = %{{y:.1f}} mV<br>dI/dV = %{{z:.3g}}<extra></extra>",
    )


def _tunnelling_note(m: TunnellingMap) -> str:
    return (
        f"d = {number(m.separation, 3)} nm, E<sub>F</sub> = {number(m.electrode_fermi, 3)} meV, "
        f"σ = {number(m.broadening, 3)} meV"
    )


def tunnelling_field(m: TunnellingMap) -> go.Figure:
    fig = go.Figure(_tunnelling_heatmap(m, list(m.values), "B<sub>x</sub> = %{x:.2f} T"))
    for name, value in sorted(m.thresholds.items(), key=lambda kv: kv[1]):
        fig.add_vline(
            x=value, line={"color": "#4d4d4d", "width": 1, "dash": "dash"},
            annotation_text=THRESHOLD_NAMES[name], annotation_position="top left",
        )
    return _base(fig, "B<sub>x</sub> (T)", "V (mV)", "tunnelling_field", _tunnelling_note(m))


def tunnelling_fault(m: TunnellingMap) -> go.Figure:
    labels = [fault_label(v) for v in m.values]
    fig = go.Figure(_tunnelling_heatmap(m, labels, "fault m = %{x}"))
    fig.update_xaxes(type="category")
    return _base(fig, "Fault between layers m and m+1", "V (mV)", "tunnelling_fault",
                 f"{field_text(m.info)}, {_tunnelling_note(m)}")


BUILDERS = {
    "band_structure": lambda r, c: band_structure(r, c.hitrate, c.band_index),
    "prob_edge": lambda r, c: prob_edge(r),
    "dos": lambda r, c: dos(r),
    "energy_gap": lambda r, c: energy_gap(r),
    "evals_comparison": lambda r, c: evals_comparison(r),
    "ldos_field": lambda r, c: ldos_field(r),
    "ldos_fault": lambda r, c: ldos_fault(r),
    "tunnelling_field": lambda r, c: tunnelling_field(r),
    "tunnelling_fault": lambda r, c: tunnelling_fault(r),
}

# Map tabs and the chart of their line cuts.
CUTS = {
    "ldos_field": ldos_cuts,
    "ldos_fault": ldos_cuts,
    "tunnelling_field": tunnelling_cuts,
    "tunnelling_fault": tunnelling_cuts,
}


def chart(name: str, result, table) -> go.Figure:
    """Interactive chart for a result of calculation name, table its config."""
    return BUILDERS[name](result, table)


def animated(
    figs: list[go.Figure],
    labels: list[str],
    prefix: str = "B<sub>x</sub> = ",
    fps: float = 24.0,
) -> go.Figure:
    """
    One figure holding every frame of a sweep, with Plotly's own slider
    (and play/pause) to move between them.

    The slider runs in the browser, so the chart follows it while it is
    dragged, with no round trip to the server. All frames must have the
    same traces in the same order, as the builders above give for one
    calculation and config. Axis ranges and heatmap colour scales are made
    common to every frame, so frames compare by eye and nothing jumps.

    Args:
        figs: One chart per frame, from chart() or ldos_cuts().
        labels: Slider label per frame, e.g. "43.94 T (soliton)".
        prefix: Shown before the current label.
        fps: Frames per second when playing. This is a target: Plotly
            cannot draw large frames (big heatmaps, many points) faster than
            the browser renders them.
    """
    base = go.Figure(figs[0])
    _shared_ranges(base, figs)
    _shared_colour(base, figs)
    base.frames = [
        go.Frame(
            data=fig.data,
            name=str(i),
            layout={"title": {"text": fig.layout.title.text}},
        )
        for i, fig in enumerate(figs)
    ]
    # Full redraw: without it Plotly skips each frame's layout, so the title
    # naming the field would not change, and heatmaps would not update.
    redraw = True
    animate = {"mode": "immediate", "frame": {"duration": 0, "redraw": redraw},
               "transition": {"duration": 0}}
    play = {
        **animate,
        "frame": {"duration": round(1000 / fps), "redraw": redraw},
        "fromcurrent": True,
    }
    base.update_layout(
        height=base.layout.height + 90,
        margin={"b": 10},
        sliders=[{
            "active": 0,
            "steps": [
                {"method": "animate", "label": label, "args": [[str(i)], animate]}
                for i, label in enumerate(labels)
            ],
            # Mid grey reads on light and dark themes alike.
            "currentvalue": {"prefix": prefix, "font": {"size": 14, "color": "#8a8a8a"}},
            # Step labels collide when there are many; the current value
            # above the slider names the frame instead.
            "font": {"color": "rgba(0,0,0,0)"},
            "pad": {"t": 40, "l": 70},
            "len": 0.92,
            "x": 0.08,
        }],
        updatemenus=[{
            "type": "buttons",
            "direction": "left",
            "showactive": False,
            "x": 0,
            "xanchor": "left",
            "y": 0,
            "yanchor": "top",
            "pad": {"t": 75},
            "buttons": [
                {"label": "▶", "method": "animate", "args": [None, play]},
                {"label": "❚❚", "method": "animate", "args": [[None], animate]},
            ],
        }],
    )
    return base


def _finite(values) -> np.ndarray:
    if values is None:
        return np.array([])
    arr = np.asarray(values, dtype=object).ravel()
    out = np.array([v for v in arr if isinstance(v, (int, float, np.number))], float)
    return out[np.isfinite(out)]


def _shared_ranges(base: go.Figure, figs: list[go.Figure]) -> None:
    """Fix x and y ranges to cover every frame, where a builder left them free."""
    if any(isinstance(t, go.Heatmap) for t in base.data):
        return  # heatmap axes come from their fixed x and y grids
    stacked = base.layout.barmode == "stack"
    xs, ys = [], []
    for fig in figs:
        if stacked:
            total = np.sum([np.asarray(t.y, float) for t in fig.data], axis=0)
            ys.append(np.array([0.0, total.max()]))
        for t in fig.data:
            xs.append(_finite(t.x))
            if not stacked:
                y = _finite(t.y)
                err = getattr(t, "error_y", None)
                if err is not None and err.array is not None and len(y):
                    e = _finite(err.array)
                    if len(e) == len(y):
                        y = np.concatenate([y - e, y + e])
                ys.append(y)
    for axis, data in (("xaxis", xs), ("yaxis", ys)):
        if getattr(base.layout, axis).range is not None:
            continue
        values = np.concatenate([d for d in data if len(d)]) if data else np.array([])
        if not len(values):
            continue
        lo, hi = values.min(), values.max()
        pad = 0.05 * (hi - lo or abs(hi) or 1.0)
        base.layout[axis].range = [lo - pad, hi + pad]


def _shared_colour(base: go.Figure, figs: list[go.Figure]) -> None:
    """
    One colour scale for every frame's heatmap: from the largest LDOS for
    the sqrt-scaled LDOS maps, symmetric about zero for diverging ones.
    """
    heatmaps = [t for f in figs for t in f.data if isinstance(t, go.Heatmap)]
    if not heatmaps:
        return
    if heatmaps[0].zmid is not None:  # diverging
        top = max(float(np.abs(np.asarray(t.z)).max()) for t in heatmaps) or 1.0
        for fig in [base, *figs]:
            for t in fig.data:
                if isinstance(t, go.Heatmap):
                    t.zmin, t.zmax = -top, top
        return
    top = max(float(np.max(t.customdata)) for t in heatmaps)
    colourbar = _sqrt_colourbar(np.array([top]))
    for fig in [base, *figs]:
        for t in fig.data:
            if isinstance(t, go.Heatmap):
                t.zmax = np.sqrt(top)
                t.colorbar = colourbar
