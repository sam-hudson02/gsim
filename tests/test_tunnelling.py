"""Tests for tunnelling from a graphene electrode into the stack."""

import numpy as np
import pytest
from scipy.constants import e, hbar

from gsim import tunnelling as tun
from gsim.ham import Hamiltonian
from gsim.sim import Simulation
from gsim.solvers import Solver

FAST = dict(bias_range=80.0, steps=161, broadening=1.0, temperature=0.0)


def onset_mv(ham, B, separation_nm=tun.DEFAULT_SEPARATION_NM):
    """hbar v dK for the electrode's cone offset at field B, in meV."""
    return ham.hbar_ev * ham.v * e * separation_nm * 1e-9 * B / hbar * 1e3


def test_overlaps_sum_to_probe_norm():
    # Completeness: sum_n |<phi|psi_n>|^2 = <phi|phi> for a probe on 2 sites.
    ham = Hamiltonian(n=4, mag=np.array([20.0, 0.0]))
    q = np.array([0.1, 0.3]) * ham.qc
    probes = np.zeros((2, 2, 1), complex)
    probes[:, :, 0] = [1 / np.sqrt(2), 1j / np.sqrt(2)]
    energies, overlaps = Solver(ham).overlaps_at(q, q[::-1], [0, 1], probes)
    assert energies.shape == (2, 8) and overlaps.shape == (2, 1, 8)
    np.testing.assert_allclose(overlaps.sum(axis=-1), 1.0)


def test_electrode_states_are_monolayer_eigenstates():
    ham = Hamiltonian(n=1, mag=np.array([15.0, 4.0]))
    qx, qy = np.array([0.2 * ham.qc]), np.array([-0.1 * ham.qc])
    energies, spinors = tun.electrode_states(ham, qx, qy, separation=0.0)
    h = Hamiltonian(n=1, q=np.array([qx[0], qy[0]]), mag=np.array([15.0, 4.0])).matrix()
    for m in range(2):
        phi = spinors[0, :, m]
        np.testing.assert_allclose(h @ phi, energies[0, m] * phi, atol=1e-12)


def test_electrode_shift_matches_layer_gauge():
    # With no separation, a monolayer electrode sits exactly on layer 0.
    ham = Hamiltonian(n=1, mag=np.array([30.0, 0.0]))
    assert tun.electrode_shift(ham, 0.0) == (0.0, 0.0)
    _, y = tun.electrode_shift(ham, 1e-9)
    assert y == pytest.approx(-e * 1e-9 * 30.0 / hbar)


def test_no_field_shift_when_field_dependence_off():
    ham = Hamiltonian(n=3, mag=np.array([30.0, 0.0]), mag_dep=False)
    assert tun.electrode_shift(ham, 1e-9) == (0.0, 0.0)


@pytest.mark.parametrize("B", [10.0, 30.0])
def test_monolayer_current_switches_on_at_field_offset(B):
    # Two undoped aligned monolayers: momentum conservation blocks tunnelling
    # until the bias spans the cones' offset, |eV| = hbar v e d B / hbar.
    ham = Hamiltonian(n=1, mag=np.array([B, 0.0]))
    r = Simulation(ham).tunnelling(**FAST)
    edge = onset_mv(ham, B)
    inside = np.abs(r.biases) < edge - 4  # 4 sigma: Gaussian tails of the onset
    outside = np.abs(r.biases) > edge + 3
    assert np.abs(r.current[inside]).max() < 1e-3 * np.abs(r.current).max()
    assert np.all(np.abs(r.current[outside]) > 0)


def test_current_is_odd_in_bias_with_particle_hole_symmetry():
    r = Simulation(Hamiltonian(n=3, mag=np.array([40.0, 0.0]))).tunnelling(**FAST)
    np.testing.assert_allclose(r.current, -r.current[::-1], atol=1e-6 * np.abs(r.current).max())


def test_doped_electrode_resonance_at_its_fermi_energy():
    # At B = 0 aligned cones resonate when the electrode's Dirac point lines
    # up with the sample's, i.e. at eV = E_F; the conductance peaks there.
    r = Simulation(Hamiltonian(n=1)).tunnelling(**FAST, electrode_fermi=40.0)
    peak = r.biases[np.argmax(np.abs(r.conductance))]
    assert abs(abs(peak) - 40.0) < 3.0


def test_fault_near_surface_changes_spectrum_deep_fault_does_not():
    kw = dict(FAST, bias_range=120.0, steps=121, broadening=2.0)
    spectra = {
        m: Simulation(
            Hamiltonian(n=10, bernal_fault=m is not None, bernal_layer=m or 0,
                        mag=np.array([150.0, 0.0]))
        ).tunnelling(**kw).conductance
        for m in (None, 1, 7)
    }
    scale = np.linalg.norm(spectra[None])
    assert np.linalg.norm(spectra[1] - spectra[None]) / scale > 0.3
    assert np.linalg.norm(spectra[7] - spectra[None]) / scale < 0.1


def test_maps_leave_hamiltonian_unchanged_and_match_single_runs():
    ham = Hamiltonian(n=3, mag=np.array([10.0, 0.0]))
    before = ham.matrix().copy()
    sim = Simulation(ham)
    m = sim.tunnelling_field_map([0.0, 30.0], **FAST)
    f = sim.tunnelling_fault_map([None, 0], **FAST)
    np.testing.assert_array_equal(ham.matrix(), before)
    single = Simulation(Hamiltonian(n=3, mag=np.array([30.0, 0.0]))).tunnelling(**FAST)
    np.testing.assert_allclose(m.conductance[1], single.conductance)
    assert m.axis == "bx" and f.axis == "fault" and f.values == (None, 0)


# --- Config, runner, plots, charts ---------------------------------------

from gsim import plotting, runner  # noqa: E402
from gsim.config import ConfigError, parse_config  # noqa: E402
from gsim.results import RunInfo, TunnellingMap  # noqa: E402


def make_map(axis, values):
    v = np.linspace(-50, 50, 11)
    g = np.outer(np.arange(1, len(values) + 1), np.sin(v / 10))
    return TunnellingMap(
        info=RunInfo.from_ham(Hamiltonian(n=4, mag=np.array([20.0, 0.0]))),
        axis=axis, values=values, biases=v, current=np.cumsum(g, axis=1), conductance=g,
        separation=1.34, electrode_fermi=0.0, broadening=2.0, temperature=4.2,
        thresholds={"soliton_threshold": 30.0} if axis == "bx" else {},
    )


@pytest.mark.parametrize(
    "text, message",
    [
        ("[tunnelling_field]\nbx_min = 5\nbx_max = 5", "tunnelling_field.bx_max"),
        ("[tunnelling_field]\nseparation = 0", "tunnelling_field.separation"),
        ("[hamiltonian]\nn = 4\n[tunnelling_fault]\nlayers = [3]", r"tunnelling_fault.layers\[0\]"),
        ("[tunnelling_fault]\nsteps = 2", "tunnelling_fault.steps"),
    ],
)
def test_tunnelling_tables_validated(text, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(text)


def test_runner_writes_tunnelling_maps(tmp_path):
    cfg = parse_config(f"""
[hamiltonian]
n = 3
[output]
dir = "{tmp_path}"
dpi = 20
[tunnelling_field]
bias_range = 40.0
steps = 21
bx_steps = 2
bx_max = 20.0
[tunnelling_fault]
bias_range = 40.0
steps = 21
""")
    written = runner.run(cfg, log=lambda _: None, workers=1)
    names = sorted(p.name for p in written if p.suffix == ".png")
    assert names == [
        "tunnelling_fault_Bx0.00_EF0_no_disorder.png",
        "tunnelling_field_Bx0-20_EF0_no_disorder.png",
    ]


def test_tunnelling_plots_and_paths():
    field = plotting.plot_tunnelling_field_map(make_map("bx", (0.0, 20.0, 40.0)))
    assert any(t.get_text().strip() == "soliton" for t in field.axes[0].texts)
    fault = plotting.plot_tunnelling_fault_map(make_map("fault", (None, 0, 1)))
    assert [t.get_text() for t in fault.axes[0].get_xticklabels()] == ["none", "0", "1"]
    with pytest.raises(ValueError):
        plotting.plot_tunnelling_field_map(make_map("fault", (None, 0)))
    assert plotting.tunnelling_field_map_path(make_map("bx", (0.0, 40.0)), "o").endswith(
        "/tunnelling/tunnelling_field_Bx0-40_EF0_no_disorder.png"
    )


def test_tunnelling_charts_diverge_about_zero():
    pytest.importorskip("plotly")
    from gsim.gui import charts

    m = make_map("bx", (0.0, 20.0, 40.0))
    heat = charts.tunnelling_field(m).data[0]
    assert heat.zmid == 0 and heat.zmin == -heat.zmax
    cuts = charts.tunnelling_cuts(m, [0, 2])
    assert [t.name for t in cuts.data] == ["B<sub>x</sub> = 0 T", "B<sub>x</sub> = 40 T"]
    a, b = make_map("fault", (None, 0)), make_map("fault", (None, 0))
    b = TunnellingMap(**{**b.__dict__, "conductance": b.conductance * 5})
    anim = charts.animated([charts.tunnelling_fault(a), charts.tunnelling_fault(b)], ["a", "b"])
    top = np.abs(b.conductance).max()
    assert anim.data[0].zmax == pytest.approx(top) and anim.data[0].zmin == pytest.approx(-top)
