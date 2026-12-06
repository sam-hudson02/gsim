"""Tests for runner.run: config in, plots and a config copy out."""

import numpy as np
import pytest

from gsim import runner
from gsim.config import CALCULATIONS, load_config, parse_config
from gsim.ham import DisorderType

SMALL = """
[hamiltonian]
n = 4
[output]
dir = "{out}"
dpi = 20
"""


def small_config(tmp_path, extra="", overrides=()):
    return parse_config(SMALL.format(out=tmp_path) + extra, overrides)


def pngs(tmp_path):
    return sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.png"))


def test_nothing_to_run(tmp_path):
    messages = []
    assert runner.run(small_config(tmp_path), log=messages.append) == []
    assert "Nothing to run" in messages[0]
    assert list(tmp_path.iterdir()) == []


def test_runs_every_calculation_at_every_field(tmp_path):
    cfg = small_config(
        tmp_path,
        """
        [sweep]
        bx = [0, 30]
        [band_structure]
        samples = 5
        [prob_edge]
        """,
    )
    written = runner.run(cfg, log=lambda _: None)
    assert pngs(tmp_path) == [
        "n_4_no_bernal/band_structure/band_structure_Bx0.00_no_disorder.png",
        "n_4_no_bernal/band_structure/band_structure_Bx30.00_no_disorder.png",
        "n_4_no_bernal/prob_dist/prob_dist_Bx0.00.png",
        "n_4_no_bernal/prob_dist/prob_dist_Bx30.00.png",
    ]
    assert len(written) == 5
    assert all(p.exists() for p in written)


def test_saves_config_that_reloads_identically(tmp_path):
    cfg = small_config(tmp_path, "[band_structure]\nsamples = 5", ["disorder.seed=3"])
    written = runner.run(cfg, log=lambda _: None)
    saved = written[-1]
    assert saved.parent == tmp_path / "configs"
    assert saved.suffix == ".toml"
    assert load_config(saved) == cfg


def test_only_runs_selected(tmp_path):
    cfg = small_config(tmp_path, "[band_structure]\nsamples = 5\n[prob_edge]")
    runner.run(cfg, only=["prob_edge"], log=lambda _: None)
    assert pngs(tmp_path) == ["n_4_no_bernal/prob_dist/prob_dist_Bx0.00.png"]


def test_only_needs_table_in_config(tmp_path):
    with pytest.raises(ValueError, match=r"no \[dos\] table"):
        runner.run(small_config(tmp_path), only=["dos"])


def test_only_rejects_unknown_name(tmp_path):
    with pytest.raises(ValueError, match="unknown calculation 'bands'"):
        runner.run(small_config(tmp_path), only=["bands"])


def test_without_sweep_uses_hamiltonian_field(tmp_path, monkeypatch):
    cfg = small_config(tmp_path, "[prob_edge]", ["hamiltonian.mag=[12, 3]"])
    seen = []
    original = runner.CALCS["prob_edge"]

    def record(sim, ham, c, ex, pr):
        seen.append(ham.mag.copy())
        return original.calculate(sim, ham, c, ex, pr)

    monkeypatch.setitem(
        runner.CALCS, "prob_edge", runner.Calculation(record, original.plot, original.path)
    )
    runner.run(cfg, log=lambda _: None)
    np.testing.assert_array_equal(seen, [[12.0, 3.0]])


def test_each_calculation_gets_a_fresh_hamiltonian(tmp_path, monkeypatch):
    # energy_gap leaves the Hamiltonian with hopping disorder; the next
    # calculation must still see the configured onsite disorder and seed.
    cfg = small_config(
        tmp_path,
        """
        [disorder]
        type = "onsite"
        strength = 0.1
        seed = 1
        [energy_gap]
        samples = 2
        max_disorder_strength = 0.01
        [prob_edge]
        """,
    )
    seen = {}
    original = runner.CALCS["prob_edge"]

    def record(sim, ham, c, ex, pr):
        seen["type"] = ham.disorder_type
        seen["onsite"] = ham.onsite_disorder_array.copy()
        return original.calculate(sim, ham, c, ex, pr)

    monkeypatch.setitem(
        runner.CALCS, "prob_edge", runner.Calculation(record, original.plot, original.path)
    )
    runner.run(cfg, log=lambda _: None)
    np.random.seed(1)
    expected = np.random.uniform(-0.1, 0.1, size=4)
    assert seen["type"] == DisorderType.ONSITE
    np.testing.assert_array_equal(seen["onsite"], expected)


def test_calcs_cover_every_calculation():
    assert tuple(runner.CALCS) == CALCULATIONS


@pytest.mark.parametrize(
    "table, expected",
    [
        ("[energy_gap]\nsamples = 2", "n_4_no_bernal/eg_disorder/EG_RMG_0.0.png"),
        ("[dos]\nsteps = 11\nq_steps = 21", "n_4_no_bernal/dos/dos_Bx0.00_no_disorder.png"),
        (
            "[evals_comparison]\nsamples = 2\npasses = 2",
            "evals_comparison/evals_Bx0.0_N4.png",
        ),
    ],
)
def test_other_calculations_write_their_plot(tmp_path, table, expected):
    runner.run(small_config(tmp_path, table), log=lambda _: None)
    assert pngs(tmp_path) == [expected]


def test_trig_warp_writes_plot(tmp_path):
    runner.run(small_config(tmp_path, "[trig_warp]\npoints = 7"), log=lambda _: None)
    assert pngs(tmp_path) == ["n_4_no_bernal/trig_warp/trig_warp_Bx0.0.png"]


def test_output_format_pdf(tmp_path):
    cfg = small_config(tmp_path, "[band_structure]\nsamples = 5", ['output.format="pdf"'])
    written = runner.run(cfg, log=lambda _: None)
    assert written[0].suffix == ".pdf"
    assert written[0].read_bytes()[:5] == b"%PDF-"



def test_ldos_maps_write_plots_once_field_map_ignores_sweep(tmp_path):
    cfg = small_config(
        tmp_path,
        """
        [sweep]
        bx = [0, 30]
        [ldos_field]
        steps = 11
        bx_steps = 2
        energy_range = 50.0
        [ldos_fault]
        steps = 11
        energy_range = 50.0
        layers = [1]
        """,
    )
    runner.run(cfg, log=lambda _: None, workers=1)
    assert pngs(tmp_path) == [
        "n_4_no_bernal/ldos/ldos_fault_Bx0.00_layer0_no_disorder.png",
        "n_4_no_bernal/ldos/ldos_fault_Bx30.00_layer0_no_disorder.png",
        "n_4_no_bernal/ldos/ldos_field_Bx0-100_layer0_no_disorder.png",
    ]
