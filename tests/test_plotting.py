"""Tests for plotting.py and the split between computing and plotting."""

import os
import warnings

import numpy as np
import pytest
from matplotlib.container import BarContainer, ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.image import imread

from gsim import plotting
from gsim.plotting.style import FONT, NEUTRAL, SERIES, format_number, sci
from gsim.ham import DisorderType, Hamiltonian
from gsim.results import (
    LdosMap,
    BandStructure,
    DensityOfStates,
    EnergyGapSweep,
    EvalsComparison,
    RunInfo,
    States,
    TrigWarp,
)
from gsim.sim import Simulation

N = 6
GAMMA_1 = 0.381


def make_info(bx=25, by=0, n=N, **kwargs) -> RunInfo:
    ham = Hamiltonian(n=n, mag=np.array([bx, by]), **kwargs)
    return RunInfo.from_ham(ham)


def make_bands(info=None, samples=5) -> BandStructure:
    info = info or make_info()
    qx = np.linspace(0, 1.5, samples)
    # Distinct, sorted energies so every column is identifiable.
    energies = np.tile(np.arange(-info.n, info.n, dtype=float), (samples, 1))
    energies += qx[:, None]
    return BandStructure(info=info, qx=qx, energies=energies)


def blue_lines(ax):
    return [line for line in ax.get_lines() if line.get_color() == SERIES[0]]


def annotations(ax):
    return [t.get_text() for t in ax.texts]


# --- Common behaviour ----------------------------------------------------


def all_plots():
    info = make_info()
    psi = np.linspace(-0.5, 0.5, 2 * N) + 0.1j
    states = States(info=info, vecs=[psi, psi[::-1]], energies=[0.01, -0.01])
    qx = np.linspace(-1.5, 1.5, 9)
    q2 = qx[:, None] ** 2 + qx[None, :] ** 2
    trig_energies = np.repeat(q2[:, :, None], 2 * N, axis=2)
    return {
        "band_structure": lambda ax=None: plotting.plot_band_structure(
            make_bands(info), hitrate=1, ax=ax
        ),
        "energy_gap": lambda ax=None: plotting.plot_energy_gap(
            EnergyGapSweep(
                info=info,
                disorder_strengths=np.linspace(0, 0.01, 3),
                onsite_mean=np.array([1e-3, 2e-3, 3e-3]),
                onsite_err=np.full(3, 1e-4),
                hopping_mean=np.array([1e-3, 1.5e-3, 2e-3]),
                hopping_err=np.full(3, 1e-4),
            ),
            ax=ax,
        ),
        "psi": lambda ax=None: plotting.plot_psi(psi, info, ax=ax),
        "prob_dist": lambda ax=None: plotting.plot_prob_dist(psi, info, ax=ax),
        "multi_prob_dist": lambda ax=None: plotting.plot_multi_prob_dist(states, ax=ax),
        "dos": lambda ax=None: plotting.plot_dos(
            DensityOfStates(
                info=info,
                energies=np.linspace(-1, 1, 11),
                dos=np.linspace(0, 1, 11),
                max_e=1.0,
            ),
            ax=ax,
        ),
        "evals_comparison": lambda ax=None: plotting.plot_evals_comparison(
            EvalsComparison(
                info=info, disorder_strengths=[0.0, 0.1], evals=[[-0.1, 0.1], [-0.2, 0.2]]
            ),
            ax=ax,
        ),
        "trig_warp": lambda ax=None: plotting.plot_trig_warp(
            TrigWarp(info=info, qx=qx, qy=qx, energies=trig_energies, band_index=N),
            ax=ax,
        ),
        "ldos_field_map": lambda ax=None: plotting.plot_ldos_field_map(
            make_ldos_map("bx", (0.0, 50.0, 100.0), {"soliton_threshold": 60.0}), ax=ax
        ),
        "ldos_fault_map": lambda ax=None: plotting.plot_ldos_fault_map(
            make_ldos_map("fault", (None, 0, 1, 2)), ax=ax
        ),
    }


def make_ldos_map(axis, values, thresholds=None) -> LdosMap:
    energies = np.linspace(-50, 50, 21)
    ldos = np.exp(-(energies[None, :] / 10) ** 2) * (1 + np.arange(len(values)))[:, None]
    return LdosMap(
        info=make_info(), axis=axis, values=values, energies=energies, ldos=ldos,
        layer=0, broadening=2.0, temperature=4.2, thresholds=thresholds or {},
    )


@pytest.mark.parametrize("name", list(all_plots()))
def test_plot_returns_figure(name):
    fig = all_plots()[name]()
    assert isinstance(fig, Figure)
    assert fig.axes


@pytest.mark.parametrize("name", list(all_plots()))
def test_plot_draws_onto_given_axes(name):
    fig = Figure()
    axes = fig.subplots(1, 2)
    returned = all_plots()[name](ax=axes[1])
    assert returned is fig
    assert axes[1].has_data()
    assert not axes[0].has_data()


@pytest.mark.parametrize("name", list(all_plots()))
def test_plot_can_be_rendered(name, tmp_path):
    fig = all_plots()[name]()
    plotting.save_figure(fig, str(tmp_path / f"{name}.png"))
    assert (tmp_path / f"{name}.png").stat().st_size > 0


# --- Band structure ------------------------------------------------------


@pytest.mark.parametrize("hitrate, pairs", [(1, N), (2, N // 2), (3, N // 3)])
def test_band_structure_number_of_lines(hitrate, pairs):
    fig = plotting.plot_band_structure(make_bands(), hitrate=hitrate)
    ax = fig.axes[0]
    # two lines per plotted pair, plus the zero-energy line
    assert len(ax.get_lines()) == 2 * pairs + 1


def test_band_structure_plots_bands_outwards_from_zero():
    bands = make_bands()
    ax = plotting.plot_band_structure(bands, hitrate=2).axes[0]
    lines = ax.get_lines()
    mid = 2 * N // 2
    for k in range(N // 2):
        band = 2 * k
        np.testing.assert_array_equal(lines[2 * k].get_xdata(), bands.qx)
        np.testing.assert_array_equal(
            lines[2 * k].get_ydata(), bands.energies[:, mid + band]
        )
        np.testing.assert_array_equal(
            lines[2 * k + 1].get_ydata(), bands.energies[:, mid - band - 1]
        )


def test_band_structure_highlights_requested_pairs():
    ax = plotting.plot_band_structure(make_bands(), hitrate=1, band_index=[2]).axes[0]
    lines = ax.get_lines()
    assert blue_lines(ax) == [lines[4], lines[5]]


def test_band_structure_default_highlight_without_bernal():
    ax = plotting.plot_band_structure(make_bands(), hitrate=1).axes[0]
    assert blue_lines(ax) == []


def test_band_structure_default_highlight_with_bernal():
    info = make_info(bernal_fault=True, bernal_layer=2)
    ax = plotting.plot_band_structure(make_bands(info), hitrate=1).axes[0]
    lines = ax.get_lines()
    assert blue_lines(ax) == lines[:4]


def test_band_structure_labels_and_limits():
    ax = plotting.plot_band_structure(make_bands(make_info(bx=25))).axes[0]
    assert ax.get_title() == ""
    assert r"$B_x = 25\,\mathrm{T}$" in annotations(ax)
    assert ax.get_xlabel() == r"$q_x / q_c$"
    assert ax.get_ylabel() == r"$\varepsilon / \gamma_1$"
    assert ax.get_xlim() == (0, 1.5)
    assert ax.get_ylim() == (-2, 2)


# --- Energy gap ----------------------------------------------------------


def test_energy_gap_plots_both_disorder_types_in_mev():
    sweep = EnergyGapSweep(
        info=make_info(bx=50),
        disorder_strengths=np.array([0.0, 0.005, 0.01]),
        onsite_mean=np.array([1e-3, 2e-3, 3e-3]),
        onsite_err=np.array([1e-4, 2e-4, 3e-4]),
        hopping_mean=np.array([4e-3, 5e-3, 6e-3]),
        hopping_err=np.array([1e-4, 1e-4, 1e-4]),
    )
    ax = plotting.plot_energy_gap(sweep).axes[0]
    containers = [c for c in ax.containers if isinstance(c, ErrorbarContainer)]
    assert len(containers) == 2
    onsite, hopping = containers
    np.testing.assert_allclose(onsite.lines[0].get_xdata(), [0, 5, 10])
    np.testing.assert_allclose(onsite.lines[0].get_ydata(), [1, 2, 3])
    np.testing.assert_allclose(hopping.lines[0].get_ydata(), [4, 5, 6])
    assert onsite.lines[0].get_marker() == "^"
    assert hopping.lines[0].get_marker() == "o"
    assert onsite.lines[0].get_color() == SERIES[0]
    assert hopping.lines[0].get_color() == SERIES[1]
    labels = ax.get_legend_handles_labels()[1]
    assert labels == ["On-site disorder", "Hopping disorder"]
    assert r"$B_x = 50\,\mathrm{T}$" in annotations(ax)


# --- Wavefunctions -------------------------------------------------------


def bar_heights(container: BarContainer) -> np.ndarray:
    return np.array([patch.get_height() for patch in container.patches])


def test_psi_bars_show_real_part_of_each_sublattice():
    psi = np.arange(2 * N) / 20 + 0.3j
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no ComplexWarning from casting
        ax = plotting.plot_psi(psi, make_info()).axes[0]
    a_bars, b_bars = [c for c in ax.containers if isinstance(c, BarContainer)]
    np.testing.assert_allclose(bar_heights(a_bars), psi.real[0::2])
    np.testing.assert_allclose(bar_heights(b_bars), psi.real[1::2])
    assert len(a_bars) == len(b_bars) == N


def test_prob_dist_bars_are_probability_density():
    psi = (np.arange(2 * N) + 1j) / 10
    ax = plotting.plot_prob_dist(psi, make_info()).axes[0]
    (bars,) = ax.containers
    np.testing.assert_allclose(bar_heights(bars), np.abs(psi) ** 2)
    np.testing.assert_allclose(
        [p.get_x() + p.get_width() / 2 for p in bars.patches], np.arange(1, 2 * N + 1)
    )


def test_multi_prob_dist_stacks_states():
    psi_1 = np.full(2 * N, 0.2)
    psi_2 = np.full(2 * N, 0.3j)
    states = States(info=make_info(), vecs=[psi_1, psi_2], energies=[0.0381, -0.0381])
    ax = plotting.plot_multi_prob_dist(states).axes[0]
    first, second = ax.containers
    np.testing.assert_allclose(bar_heights(first), 0.04)
    np.testing.assert_allclose(bar_heights(second), 0.09)
    # second state sits on top of the first
    np.testing.assert_allclose([p.get_y() for p in second.patches], 0.04)
    labels = ax.get_legend_handles_labels()[1]
    assert labels == [r"$\varepsilon/\gamma_1 = 0.1$", r"$\varepsilon/\gamma_1 = -0.1$"]


# --- Density of states ---------------------------------------------------


def test_dos_line_and_limits():
    energies = np.linspace(-0.5, 0.5, 21)
    values = np.exp(-(energies**2))
    dos = DensityOfStates(info=make_info(), energies=energies, dos=values, max_e=0.5)
    ax = plotting.plot_dos(dos).axes[0]
    (line,) = ax.get_lines()
    np.testing.assert_array_equal(line.get_xdata(), energies)
    np.testing.assert_array_equal(line.get_ydata(), values)
    assert ax.get_xlim() == (-0.5, 0.5)


# --- Eigenvalues vs disorder ---------------------------------------------


def test_evals_comparison_scatter_positions():
    info = make_info()
    cmp = EvalsComparison(
        info=info,
        disorder_strengths=[0.0, 0.2],
        evals=[[-0.381, 0.381], [-0.762, 0.0, 0.762]],
    )
    ax = plotting.plot_evals_comparison(cmp).axes[0]
    first, second = ax.collections
    # x in meV, y in units of gamma_1
    np.testing.assert_allclose(first.get_offsets(), [[0.0, -1.0], [0.0, 1.0]])
    np.testing.assert_allclose(
        second.get_offsets(), [[200.0, -2.0], [200.0, 0.0], [200.0, 2.0]]
    )


# --- Trigonal warping ----------------------------------------------------


def brute_force_extrema(z):
    """Loop version of the original extrema search in Simulation.trig_warp."""
    minima, maxima = [], []
    for i in range(1, z.shape[0] - 1):
        for j in range(1, z.shape[1] - 1):
            neighbours = [
                z[i - 1, j - 1], z[i - 1, j], z[i - 1, j + 1],
                z[i, j - 1], z[i, j + 1],
                z[i + 1, j - 1], z[i + 1, j], z[i + 1, j + 1],
            ]  # fmt: skip
            if all(z[i, j] < nb for nb in neighbours):
                minima.append((i, j))
            elif all(z[i, j] > nb for nb in neighbours):
                maxima.append((i, j))
    return minima, maxima


def test_find_local_extrema_paraboloid():
    x = np.linspace(-1, 1, 11)
    z = x[:, None] ** 2 + x[None, :] ** 2
    minima, maxima = plotting.find_local_extrema(z)
    assert minima.tolist() == [[5, 5]]
    assert maxima.tolist() == []
    minima, maxima = plotting.find_local_extrema(-z)
    assert minima.tolist() == []
    assert maxima.tolist() == [[5, 5]]


def test_find_local_extrema_ignores_edges_and_ties():
    z = np.zeros((5, 5))
    assert plotting.find_local_extrema(z)[0].size == 0
    z[0, 0] = -1  # edge point is never an extremum
    z[2, 2] = 0  # tie with neighbours is not strict
    minima, maxima = plotting.find_local_extrema(z)
    assert minima.size == 0 and maxima.size == 0


def test_find_local_extrema_matches_brute_force():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(30, 25))
    minima, maxima = plotting.find_local_extrema(z)
    expected_min, expected_max = brute_force_extrema(z)
    assert [tuple(p) for p in minima] == expected_min
    assert [tuple(p) for p in maxima] == expected_max


def test_trig_warp_marks_minimum_and_adds_colorbar():
    info = make_info()
    q = np.linspace(-1.5, 1.5, 11)
    band = q[:, None] ** 2 + q[None, :] ** 2
    energies = np.zeros((11, 11, 2 * N))
    energies[:, :, N] = band
    tw = TrigWarp(info=info, qx=q, qy=q, energies=energies, band_index=N)
    fig = plotting.plot_trig_warp(tw)
    ax = fig.axes[0]
    assert len(fig.axes) == 2  # plot and colorbar
    markers = [line for line in ax.get_lines() if line.get_marker() == "v"]
    assert len(markers) == 1
    np.testing.assert_allclose(markers[0].get_xdata(), [0.0], atol=1e-12)
    np.testing.assert_allclose(markers[0].get_ydata(), [0.0], atol=1e-12)
    assert not [line for line in ax.get_lines() if line.get_marker() == "^"]


# --- Saving and paths ----------------------------------------------------


def test_save_figure_creates_directories(tmp_path):
    fig = Figure(figsize=(7, 5))
    fig.add_subplot().plot([0, 1], [0, 1])
    path = str(tmp_path / "a" / "b" / "plot.png")
    assert plotting.save_figure(fig, path, dpi=50) == path
    image = imread(path)
    assert image.shape[:2] == (250, 350)


def test_path_functions_match_original_file_names():
    info = make_info(
        bx=50,
        bernal_fault=True,
        bernal_layer=2,
        disorder_type=DisorderType.ONSITE,
        disorder_strength=0.1,
    )
    root = "./plots"
    label = "n_6_bernal_2"
    dis = "onsite_disorder_0.10"
    bands = make_bands(info)
    states = States(info=info, vecs=[], energies=[])
    assert plotting.band_structure_path(bands) == (
        f"{root}/{label}/band_structure/band_structure_Bx50.00_{dis}.png"
    )
    sweep = EnergyGapSweep(info, *(np.zeros(1),) * 5)
    assert plotting.energy_gap_path(sweep) == f"{root}/{label}/eg_disorder/EG_RMG_50.png"
    assert plotting.psi_path(info, 1) == f"{root}/psi_edge/edge_state_Bx50_N6_1.png"
    assert plotting.prob_dist_path(info, 0) == f"{root}/edge_state_Bx50_N6_0.png"
    assert plotting.multi_prob_dist_path(states) == (
        f"{root}/{label}/prob_dist/prob_dist_Bx50.00.png"
    )
    dos = DensityOfStates(info, np.zeros(1), np.zeros(1), 1.0)
    assert plotting.dos_path(dos) == f"{root}/{label}/dos/dos_Bx50.00_{dis}.png"
    cmp = EvalsComparison(info, [], [])
    assert plotting.evals_comparison_path(cmp) == (
        f"{root}/evals_comparison/evals_Bx50_N6.png"
    )
    tw = TrigWarp(info, np.zeros(1), np.zeros(1), np.zeros((1, 1, 1)), 0)
    assert plotting.trig_warp_path(tw) == f"{root}/{label}/trig_warp/trig_warp_Bx50.png"


def test_path_functions_accept_root():
    bands = make_bands()
    assert plotting.band_structure_path(bands, root="out").startswith("out/")


# --- Simulation results --------------------------------------------------


def test_run_info_is_a_snapshot():
    ham = Hamiltonian(n=N, mag=np.array([10.0, 0.0]))
    info = RunInfo.from_ham(ham)
    ham.update_mag(np.array([99.0, 0.0]))
    assert info.bx == 10.0
    assert info.gamma_1 == pytest.approx(GAMMA_1)


def test_simulation_does_not_write_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sim = Simulation(Hamiltonian(n=N, mag=np.array([20.0, 0.0])))
    sim.band_structure(samples=5)
    sim.edge_states()
    assert os.listdir(tmp_path) == []


def test_simulation_band_structure_result():
    ham = Hamiltonian(n=N, mag=np.array([20.0, 0.0]))
    bands = Simulation(ham).band_structure(samples=7, max_qx_qc=1.0)
    assert bands.energies.shape == (7, 2 * N)
    np.testing.assert_allclose(bands.qx, np.linspace(0, 1.0, 7))
    assert np.all(np.diff(bands.energies, axis=1) >= 0)
    assert bands.info.bx == 20.0
    fig = plotting.plot_band_structure(bands, hitrate=1)
    assert len(fig.axes[0].get_lines()) == 2 * N + 1


def test_simulation_edge_states_result():
    ham = Hamiltonian(n=N)
    states = Simulation(ham).edge_states()
    assert len(states.vecs) == len(states.energies) == 2
    np.testing.assert_allclose(states.energies, 0, atol=1e-12)
    fig = plotting.plot_multi_prob_dist(states)
    assert len(fig.axes[0].containers) == 2


# --- House style ---------------------------------------------------------


@pytest.mark.parametrize("name", list(all_plots()))
def test_plot_uses_house_font_even_on_callers_axes(name):
    fig = Figure()
    ax = fig.add_subplot()  # made outside the style context
    all_plots()[name](ax=ax)
    for text in (ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels()):
        assert text.get_fontfamily() == [FONT]


@pytest.mark.parametrize("name", list(all_plots()))
def test_plot_has_no_title_and_labels_the_field(name):
    if name in ("psi", "prob_dist"):
        pytest.skip("single-state plots take a RunInfo; covered below")
    if name == "ldos_field_map":
        pytest.skip("B_x is the x axis of this map")
    ax = all_plots()[name]().axes[0]
    assert ax.get_title() == ""
    assert any(t.startswith("$B_x") for t in annotations(ax))


def test_field_label_includes_by_only_when_set():
    psi = np.ones(2 * N) / np.sqrt(2 * N)
    ax = plotting.plot_prob_dist(psi, make_info(bx=10, by=0)).axes[0]
    assert annotations(ax) == [r"$B_x = 10\,\mathrm{T}$"]
    ax = plotting.plot_prob_dist(psi, make_info(bx=10, by=2.5)).axes[0]
    assert annotations(ax) == [r"$B_x = 10\,\mathrm{T}$, $B_y = 2.5\,\mathrm{T}$"]


def test_bulk_bands_are_neutral():
    ax = plotting.plot_band_structure(make_bands(), hitrate=1).axes[0]
    data_lines = ax.get_lines()[:-1]  # last line is the zero reference
    assert {line.get_color() for line in data_lines} == {NEUTRAL}


def test_label_panels():
    fig = Figure()
    axes = fig.subplots(1, 3)
    plotting.label_panels(axes)
    assert [ax.texts[0].get_text() for ax in axes] == ["(a)", "(b)", "(c)"]


@pytest.mark.parametrize(
    "value, expected",
    [(50.0, "50"), (43.94, "43.94"), (2197.18, "2197.18"), (0.0, "0"), (-0.001, "0")],
)
def test_format_number(value, expected):
    assert format_number(value) == expected


@pytest.mark.parametrize(
    "value, expected",
    [
        (6.14e-4, r"6.14\times10^{-4}"),
        (-1.96e-8, r"-1.96\times10^{-8}"),
        (0.1, "0.1"),
        (0.588, "0.588"),
        (0.0, "0"),
        (12345.0, r"1.23\times10^{4}"),
    ],
)
def test_sci(value, expected):
    assert sci(value) == expected


@pytest.mark.parametrize("ext", ["pdf", "svg"])
def test_vector_output(tmp_path, ext):
    fig = all_plots()["trig_warp"]()
    path = plotting.save_figure(fig, str(tmp_path / f"plot.{ext}"))
    head = open(path, "rb").read(5)
    assert head == (b"%PDF-" if ext == "pdf" else b"<?xml")


def test_path_functions_take_extension():
    bands = make_bands()
    assert plotting.band_structure_path(bands, ext="pdf").endswith(".pdf")



# --- LDOS maps -----------------------------------------------------------


def test_ldos_field_map_marks_thresholds_in_range():
    fig = plotting.plot_ldos_field_map(
        make_ldos_map("bx", (0.0, 50.0, 100.0), {"soliton_threshold": 60.0})
    )
    ax = fig.axes[0]
    assert any(t.get_text().strip() == "soliton" for t in ax.texts)
    assert ax.get_ylabel() == r"$E$ (meV)"
    assert len(fig.axes) == 2  # map and colourbar


def test_ldos_fault_map_labels_columns():
    fig = plotting.plot_ldos_fault_map(make_ldos_map("fault", (None, 0, 1, 2)))
    labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert labels == ["none", "0", "1", "2"]


def test_ldos_maps_reject_the_wrong_axis():
    with pytest.raises(ValueError, match="field map"):
        plotting.plot_ldos_field_map(make_ldos_map("fault", (0, 1)))
    with pytest.raises(ValueError, match="fault map"):
        plotting.plot_ldos_fault_map(make_ldos_map("bx", (0.0, 1.0)))


def test_ldos_paths():
    m = make_ldos_map("bx", (0.0, 50.0, 100.0))
    assert plotting.ldos_field_map_path(m, "out").endswith(
        "/ldos/ldos_field_Bx0-100_layer0_no_disorder.png"
    )
    f = make_ldos_map("fault", (None, 1))
    assert plotting.ldos_fault_map_path(f, "out", "pdf").endswith(
        "/ldos/ldos_fault_Bx25.00_layer0_no_disorder.pdf"
    )
