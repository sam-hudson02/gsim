"""Tests for the interactive Plotly charts of the GUI."""

import numpy as np
import pytest

pytest.importorskip("plotly")

from gsim.gui import charts  # noqa: E402
from gsim.ham import Hamiltonian  # noqa: E402
from gsim.plotting.style import NEUTRAL, SERIES  # noqa: E402
from gsim.results import (  # noqa: E402
    BandStructure,
    DensityOfStates,
    EnergyGapSweep,
    EvalsComparison,
    LdosMap,
    RunInfo,
    States,
)

N = 4


def info(**kw):
    return RunInfo.from_ham(Hamiltonian(n=N, mag=np.array([25.0, 0.0]), **kw))


def bands(**kw):
    qx = np.linspace(0, 1.5, 5)
    energies = np.tile(np.arange(-N, N, dtype=float), (5, 1)) + qx[:, None]
    return BandStructure(info=info(**kw), qx=qx, energies=energies)


def ldos_map(axis, values, thresholds=None):
    e = np.linspace(-50, 50, 11)
    ldos = np.outer(1 + np.arange(len(values)), np.exp(-(e / 10) ** 2))
    return LdosMap(info=info(), axis=axis, values=values, energies=e, ldos=ldos,
                   layer=0, broadening=2.0, temperature=4.2, thresholds=thresholds or {})


def test_number_format():
    assert charts.number(0) == "0"
    assert charts.number(43.94) == "43.9"
    assert charts.number(6.14e-4) == "6.14×10<sup>-4</sup>"


def test_band_structure_bulk_grey_under_highlights():
    fig = charts.band_structure(bands(), hitrate=1, band_index=[0])
    assert [t.line.color for t in fig.data] == [NEUTRAL, SERIES[0]]
    assert fig.data[1].name == "pair 0"
    assert fig.layout.uirevision == "band_structure"


def test_band_structure_defaults_highlight_with_fault():
    fig = charts.band_structure(bands(bernal_fault=True, bernal_layer=1))
    assert [t.name for t in fig.data] == ["bulk bands", "pair 0", "pair 1"]


def test_prob_edge_stacks_states():
    psi = np.ones(2 * N) / np.sqrt(2 * N)
    fig = charts.prob_edge(States(info=info(), vecs=[psi, psi], energies=[1e-4, -1e-4]))
    assert fig.layout.barmode == "stack"
    assert [t.marker.color for t in fig.data] == list(SERIES)
    np.testing.assert_allclose(fig.data[0].y, psi**2)


def test_dos_energy_gap_evals_build():
    i = info()
    charts.dos(DensityOfStates(info=i, energies=np.linspace(-1, 1, 5), dos=np.ones(5), max_e=1))
    gap = charts.energy_gap(EnergyGapSweep(
        info=i, disorder_strengths=np.array([0, 0.01]), onsite_mean=np.ones(2),
        onsite_err=np.ones(2), hopping_mean=np.ones(2), hopping_err=np.ones(2)))
    assert [t.marker.symbol for t in gap.data] == ["triangle-up", "circle"]
    ev = charts.evals_comparison(EvalsComparison(info=i, disorder_strengths=[0, 0.1],
                                                 evals=[[-0.1, 0.1], [-0.2, 0.2]]))
    assert len(ev.data[0].x) == 4


def test_ldos_heatmap_colours_by_sqrt_and_hovers_ldos():
    m = ldos_map("bx", (0.0, 50.0, 100.0), {"soliton_threshold": 60.0})
    fig = charts.ldos_field(m)
    heat = fig.data[0]
    np.testing.assert_allclose(heat.z, np.sqrt(m.ldos.T))
    np.testing.assert_allclose(heat.customdata, m.ldos.T)
    ticks = np.asarray(heat.colorbar.tickvals) ** 2
    assert ticks.max() <= m.ldos.max() + 1e-12
    assert any(s.x0 == 60.0 for s in fig.layout.shapes)


def test_ldos_fault_categories_include_none():
    fig = charts.ldos_fault(ldos_map("fault", (None, 0, 1)))
    assert list(fig.data[0].x) == ["none", "0", "1"]


def test_ldos_cuts_colour_ordered_columns():
    m = ldos_map("fault", (None, 0, 1, 2))
    fig = charts.ldos_cuts(m, [3, 0, 1])
    assert [t.name for t in fig.data] == ["no fault", "fault m = 0", "fault m = 2"]
    assert fig.data[0].line.color == NEUTRAL
    single = charts.ldos_cuts(ldos_map("bx", (0.0, 10.0)), [1])
    assert single.data[0].line.color == SERIES[0]


def test_every_gui_tab_has_a_chart():
    from gsim.gui import model

    assert set(model.TABS) <= set(charts.BUILDERS)


# --- Sweeps --------------------------------------------------------------


def test_animated_has_a_frame_and_slider_step_per_field():
    figs = [charts.band_structure(bands()) for _ in range(3)]
    fig = charts.animated(figs, ["0 T", "10 T", "20 T"])
    assert [f.name for f in fig.frames] == ["0", "1", "2"]
    steps = fig.layout.sliders[0].steps
    assert [s.label for s in steps] == ["0 T", "10 T", "20 T"]
    assert all(s.args[1]["frame"]["duration"] == 0 for s in steps)  # instant
    assert len(fig.layout.updatemenus[0].buttons) == 2  # play, pause


def test_animated_frames_carry_their_titles():
    a = charts.band_structure(bands())
    b = charts.band_structure(bands())
    b.update_layout(title_text="B<sub>x</sub> = 50 T")
    fig = charts.animated([a, b], ["25 T", "50 T"])
    assert fig.frames[1].layout.title.text == "B<sub>x</sub> = 50 T"


def test_animated_shares_ranges_across_frames():
    i = info()
    small = charts.dos(DensityOfStates(info=i, energies=np.linspace(-1, 1, 5),
                                       dos=np.ones(5), max_e=1))
    big = charts.dos(DensityOfStates(info=i, energies=np.linspace(-1, 1, 5),
                                     dos=np.full(5, 4.0), max_e=1))
    fig = charts.animated([small, big], ["a", "b"])
    lo, hi = fig.layout.yaxis.range
    assert lo <= 1 and hi >= 4
    assert list(fig.layout.xaxis.range) == [-1, 1]  # builder's range kept


def test_animated_stacked_bars_range_covers_the_stack():
    psi = np.ones(2 * N) / np.sqrt(2 * N)
    s = States(info=info(), vecs=[psi, psi], energies=[1e-4, -1e-4])
    fig = charts.animated([charts.prob_edge(s), charts.prob_edge(s)], ["a", "b"])
    assert fig.layout.yaxis.range[1] >= 2 * psi[0] ** 2


def test_animated_heatmaps_share_one_colour_scale():
    a = ldos_map("fault", (None, 0))
    b = LdosMap(**{**a.__dict__, "ldos": a.ldos * 3})
    fig = charts.animated([charts.ldos_fault(a), charts.ldos_fault(b)], ["a", "b"])
    top = np.sqrt(b.ldos.max())
    assert fig.data[0].zmax == pytest.approx(top)
    assert all(f.data[0].zmax == pytest.approx(top) for f in fig.frames)


def test_animated_play_speed():
    figs = [charts.band_structure(bands()) for _ in range(2)]
    play = charts.animated(figs, ["a", "b"]).layout.updatemenus[0].buttons[0].args[1]
    assert play["frame"]["duration"] == 42  # 24 fps by default
    slow = charts.animated(figs, ["a", "b"], fps=10).layout.updatemenus[0].buttons[0].args[1]
    assert slow["frame"]["duration"] == 100


def test_animated_redraws_so_titles_and_heatmaps_change():
    m = ldos_map("fault", (None, 0))
    for fig in (charts.animated([charts.ldos_fault(m)] * 2, ["a", "b"]),
                charts.animated([charts.band_structure(bands())] * 2, ["a", "b"])):
        assert fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["redraw"] is True
