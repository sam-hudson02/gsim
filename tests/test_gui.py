"""Tests for the Streamlit GUI: the model layer directly, the page via AppTest."""

import pytest

from gsim.config import ConfigError, build_config, parse_config
from gsim.gui import APP, model

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

SMALL = {"hamiltonian.n": 4}


def app(**state) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    for key, value in state.items():
        at.session_state[key] = value
    if state:
        at.run()
    assert not at.exception, at.exception
    return at


def button(at: AppTest, key: str):
    return next(b for b in at.button if b.key == key)


# --- model ----------------------------------------------------------------------


def test_tabs_are_calculations():
    from gsim.config import CALCULATIONS

    assert set(model.TABS) <= set(CALCULATIONS)


def test_quick_defaults_are_valid():
    build_config({name: dict(v) for name, v in model.QUICK_DEFAULTS.items()})


def test_thresholds_without_fault():
    t = model.thresholds(build_config({"hamiltonian": {"n": 10}}))
    assert t["soliton_threshold"] > 0
    assert t["zero_energy_threshold"] > 0
    assert t["soliton_collision_threshold"] is None


def test_thresholds_with_fault():
    t = model.thresholds(build_config({"hamiltonian": {"n": 10, "bernal_layer": 2}}))
    assert t["soliton_collision_threshold"] > 0


def test_thresholds_fault_at_centre_has_no_collision():
    t = model.thresholds(build_config({"hamiltonian": {"n": 9, "bernal_layer": 3}}))
    assert t["soliton_collision_threshold"] is None


def test_thresholds_single_layer():
    t = model.thresholds(build_config({"hamiltonian": {"n": 1}}))
    assert set(t.values()) == {None}


def test_render_gives_png_pdf_and_cli_file_name():
    cfg = build_config({"hamiltonian": {"n": 4, "mag": [10, 0]}, "band_structure": {"samples": 5}})
    r = model.render(cfg, "band_structure", dpi=20)
    assert r.png[:8] == b"\x89PNG\r\n\x1a\n"
    assert r.pdf[:5] == b"%PDF-"
    assert r.stem == "band_structure_Bx10.00_no_disorder"


# --- page -----------------------------------------------------------------------


def test_page_loads_with_defaults():
    at = app()
    assert at.session_state["hamiltonian.n"] == 20
    assert [t.label for t in at.tabs] == list(model.TABS.values())
    assert len(at.error) == 0


def test_compute_shows_plot_and_downloads():
    at = app(**SMALL, **{"band_structure.samples": 5})
    button(at, "run.band_structure").click().run()
    assert not at.exception
    rendered, used = at.session_state["result.band_structure"]
    assert rendered.png.startswith(b"\x89PNG")
    assert parse_config(used).hamiltonian.n == 4


def test_changed_settings_mark_plot_stale():
    at = app(**SMALL, **{"band_structure.samples": 5})
    button(at, "run.band_structure").click().run()
    assert not any("changed" in w.value for w in at.warning)
    at.session_state["hamiltonian.bx"] = 12.0
    at.run()
    assert any("changed" in w.value for w in at.warning)


def test_threshold_button_sets_bx():
    at = app(**SMALL)
    button(at, "use.soliton_threshold").click().run()
    expected = model.thresholds(build_config({"hamiltonian": {"n": 4}}))["soliton_threshold"]
    assert at.session_state["hamiltonian.bx"] == pytest.approx(expected, abs=0.005)


def test_fault_layer_clamped_when_stack_shrinks():
    at = app(**{"hamiltonian.fault": True, "hamiltonian.bernal_layer": 10})
    at.session_state["hamiltonian.n"] = 5
    at.run()
    assert not at.exception
    assert at.session_state["hamiltonian.bernal_layer"] == 3


def test_invalid_table_value_shows_error_in_tab():
    at = app(**SMALL, **{"prob_edge.start": 3, "prob_edge.end": 1})
    assert any("prob_edge.end" in e.value for e in at.error)


def test_state_round_trips_config():
    cfg = build_config(
        {
            "hamiltonian": {"n": 7, "bernal_layer": 2, "mag": [33.0, 1.0], "d": 0.35e-9},
            "disorder": {"type": "onsite", "strength": 0.01, "seed": 4},
            "dos": {"max_q_qc": 2.5},
            "band_structure": {"band_index": [1, 3]},
            "prob_edge": {"start": 1, "end": 2},
        }
    )
    back = model.config_from_state(model.state_from_config(cfg), model.TABS)
    assert back.hamiltonian.d == pytest.approx(cfg.hamiltonian.d)
    back.hamiltonian.d = cfg.hamiltonian.d
    for name in ("hamiltonian", "disorder", "dos", "band_structure", "prob_edge"):
        assert getattr(back, name) == getattr(cfg, name)


def test_state_leaves_out_unset_optionals():
    state = model.state_from_config(model.defaults())
    cfg = model.config_from_state(state, ["dos"])
    assert cfg.hamiltonian.bernal_layer is None
    assert cfg.disorder.seed is None
    assert cfg.dos.max_q_qc is None


def test_bad_band_index_is_a_config_error():
    state = model.state_from_config(model.defaults())
    state["band_structure.band_index"] = "1, two"
    with pytest.raises(ConfigError, match="band_index"):
        model.config_from_state(state, ["band_structure"])


def test_loaded_state_drives_the_page():
    cfg = build_config({"hamiltonian": {"n": 6, "bernal_layer": 1, "mag": [20.0, 0.0]}})
    at = app(**model.state_from_config(cfg))
    assert at.session_state["hamiltonian.fault"] is True
    assert at.number_input(key="hamiltonian.bernal_layer").value == 1
    assert at.number_input(key="hamiltonian.bx").value == 20.0


@pytest.mark.parametrize("name", list(model.TABS))
def test_every_tab_computes(name):
    small = {
        "band_structure.samples": 5,
        "dos.steps": 11,
        "dos.q_steps": 21,
        "energy_gap.samples": 2,
        "evals_comparison.samples": 2,
        "evals_comparison.passes": 2,
    }
    at = app(**SMALL, **small)
    button(at, f"run.{name}").click().run()
    assert not at.exception, at.exception
    assert at.session_state[f"result.{name}"][0].png.startswith(b"\x89PNG")
