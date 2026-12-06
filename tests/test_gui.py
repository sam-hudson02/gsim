"""Tests for the Streamlit GUI: the model layer directly, the page via AppTest."""

import pytest

import numpy as np

from gsim.config import ConfigError, build_config, dumps, parse_config
from gsim.results import BandStructure
from gsim.gui import APP, frames, model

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


def test_frame_gives_png_pdf_and_cli_file_name():
    cfg = build_config({"hamiltonian": {"n": 4, "mag": [10, 0]}, "band_structure": {"samples": 5}})
    result = model.calculate(cfg, "band_structure")
    frame = model.make_frame(10.0, "10.00 T", result, dumps(cfg), "band_structure")
    assert model.figure_bytes(frame, "band_structure", "png", dpi=20)[:8] == b"\x89PNG\r\n\x1a\n"
    assert model.figure_bytes(frame, "band_structure", "pdf")[:5] == b"%PDF-"
    assert frame.stem == "band_structure_Bx10.00_no_disorder"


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
    frames, used = at.session_state["result.band_structure"]
    assert len(frames) == 1
    assert isinstance(frames[0].result, BandStructure)
    assert not at.select_slider  # one field, nothing to pan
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
        **LDOS_SMALL,
    }
    at = app(**SMALL, **small)
    button(at, f"run.{name}").click().run()
    assert not at.exception, at.exception
    frames, _ = at.session_state[f"result.{name}"]
    assert frames[0].result is not None
    assert at.get("plotly_chart")


# --- sweeps ---------------------------------------------------------------------


def sweep_state(**changes):
    state = model.state_from_config(build_config({"hamiltonian": {"n": 6}}))
    state.update({"field.mode": "sweep", "sweep.start": 0.0, "sweep.stop": 40.0,
                  "sweep.steps": 5, "sweep.thresholds": False})
    state.update(changes)
    return state


def test_sweep_values_even_spacing():
    assert model.sweep_values(sweep_state()) == [0.0, 10.0, 20.0, 30.0, 40.0]


def test_sweep_single_value_when_start_equals_stop():
    assert model.sweep_values(sweep_state(**{"sweep.stop": 0.0})) == [0.0]


def test_sweep_too_many_steps_is_a_config_error():
    with pytest.raises(ConfigError, match="sweep.steps"):
        model.sweep_values(sweep_state(**{"sweep.steps": model.MAX_FRAMES + 1}))


def test_sweep_thresholds_only_those_that_apply():
    no_fault = model.sweep_values(sweep_state(**{"sweep.thresholds": True}))
    assert "soliton_collision_threshold" not in no_fault
    assert "soliton_threshold" in no_fault
    fault = model.sweep_values(
        sweep_state(**{"sweep.thresholds": True, "hamiltonian.fault": True,
                       "hamiltonian.bernal_layer": 1})
    )
    assert "soliton_collision_threshold" in fault


def test_sweep_config_round_trips_through_state():
    cfg = model.config_from_state(sweep_state(**{"sweep.thresholds": True}))
    assert cfg.sweep.bx[:5] == [0.0, 10.0, 20.0, 30.0, 40.0]
    back = model.config_from_state(model.state_from_config(cfg))
    assert back.sweep == cfg.sweep


def test_frame_fields_sorted_with_thresholds_in_range():
    cfg = model.config_from_state(sweep_state(**{"sweep.stop": 1000.0, "sweep.thresholds": True}))
    found = model.thresholds(cfg)
    fields_ = model.frame_fields(cfg)
    values = [bx for bx, _ in fields_]
    assert values == sorted(values)
    soliton = found["soliton_threshold"]
    assert soliton < 1000  # n=6 soliton field is inside the range
    assert any(abs(bx - soliton) < 1e-9 and "(soliton)" in label for bx, label in fields_)
    # zero-energy field for n=6 is far above 1000 T: dropped
    assert all("zero energy" not in label for _, label in fields_)


def test_frame_fields_single_field():
    cfg = build_config({"hamiltonian": {"mag": [12.5, 0]}})
    assert model.frame_fields(cfg) == [(12.5, "12.50 T")]


def test_frame_config_is_single_run_at_field():
    cfg = model.config_from_state(sweep_state(**{"hamiltonian.by": 3.0}))
    one = model.frame_config(cfg, 25.0)
    assert one.sweep.bx == [] and one.hamiltonian.mag == (25.0, 3.0)
    assert cfg.sweep.bx  # original untouched


def small_sweep(steps=3):
    cfg = model.config_from_state(sweep_state(**{"sweep.steps": steps}), ["band_structure"])
    cfg.band_structure.samples = 4
    return cfg


def test_compute_frames_one_per_field_with_progress():
    calls = []
    result = frames.compute_frames(
        small_sweep(), "band_structure", progress=lambda d, t, label: calls.append((d, t)),
    )
    assert [f.bx for f in result] == [0.0, 20.0, 40.0]
    assert calls == [(0, 3), (1, 3), (2, 3), (3, 3)]
    assert result[1].stem == "band_structure_Bx20.00_no_disorder"
    assert parse_config(result[1].toml).hamiltonian.mag == (20.0, 0.0)
    assert len({f.result.info.bx for f in result}) == 3


@pytest.fixture(scope="module")
def pool():
    workers = frames.Workers(2)
    yield workers
    workers.shutdown()


def test_compute_frames_in_parallel_matches_serial(pool):
    serial = frames.compute_frames(small_sweep(), "band_structure")
    parallel = frames.compute_frames(small_sweep(), "band_structure", workers=pool)
    assert [f.bx for f in parallel] == [f.bx for f in serial]
    assert [f.toml for f in parallel] == [f.toml for f in serial]
    assert [f.stem for f in parallel] == [f.stem for f in serial]
    for a, b in zip(parallel, serial):
        np.testing.assert_allclose(a.result.energies, b.result.energies)
    assert not pool.broken


def test_compute_frames_reuses_cache():
    cache = frames.FrameCache()
    first = frames.compute_frames(small_sweep(2), "band_structure", cache=cache)
    assert len(cache) == 2
    calls = []
    wider = frames.compute_frames(
        small_sweep(3), "band_structure", cache=cache,
        progress=lambda d, t, label: calls.append(d),
    )
    # 0 and 40 T are cached from the first sweep; only 20 T is new.
    assert calls == [2, 3]
    assert wider[0].result is first[0].result
    assert len(cache) == 3


def test_frame_cache_evicts_least_recently_used():
    cache = frames.FrameCache(max_entries=2)
    a, b, c = (object() for _ in range(3))
    cache.put(("a", "x"), a)
    cache.put(("b", "x"), b)
    cache.get(("a", "x"))
    cache.put(("c", "x"), c)
    assert cache.get(("b", "x")) is None
    assert cache.get(("a", "x")) is a and cache.get(("c", "x")) is c


def test_broken_pool_falls_back_to_this_process():
    class Broken:
        broken = False

        class pool:
            @staticmethod
            def submit(*args):
                from concurrent.futures.process import BrokenProcessPool

                raise BrokenProcessPool("worker died")

    workers = Broken()
    result = frames.compute_frames(small_sweep(), "band_structure", workers=workers)
    assert len(result) == 3
    assert workers.broken


def test_default_workers_env(monkeypatch):
    monkeypatch.setenv("GSIM_WORKERS", "3")
    assert frames.default_workers() == 3
    monkeypatch.delenv("GSIM_WORKERS")
    assert frames.default_workers() >= 1


def test_frames_zip_holds_every_frame_and_config():
    import io
    import zipfile

    result = frames.compute_frames(small_sweep(2), "band_structure")
    data = model.frames_zip(result, "band_structure", "x = 1\n", dpi=20)
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert sorted(names) == sorted([f"{f.stem}.png" for f in result] + ["config.toml"])


@pytest.fixture(autouse=True)
def few_workers(monkeypatch):
    monkeypatch.setenv("GSIM_WORKERS", "2")


def test_page_sweep_shows_one_animated_chart_and_picks_download_field():
    import json

    state = sweep_state(**{"sweep.steps": 3, "band_structure.samples": 4})
    at = app(**{k: v for k, v in state.items() if not k.startswith("dos.")})
    assert not at.number_input(key="sweep.start").disabled
    button(at, "run.band_structure").click().run()
    assert not at.exception, at.exception
    frames, used = at.session_state["result.band_structure"]
    assert [f.bx for f in frames] == [0.0, 20.0, 40.0]
    assert parse_config(used).sweep.bx == [0.0, 20.0, 40.0]
    spec = json.loads(at.get("plotly_chart")[0].proto.spec)
    assert len(spec["frames"]) == 3
    assert [s["label"] for s in spec["layout"]["sliders"][0]["steps"]] == [
        "0.00 T", "20.00 T", "40.00 T",
    ]
    pick = at.selectbox(key="frame.band_structure")
    pick.set_value(2).run()
    assert not at.exception
    assert at.session_state["frame.band_structure"] == 2


def test_page_sweep_hides_single_field_and_threshold_buttons():
    at = app(**sweep_state())
    keys = {n.key for n in at.number_input}
    assert "hamiltonian.bx" not in keys and "sweep.start" in keys
    assert not any(b.key and b.key.startswith("use.") for b in at.button)


def test_unseeded_disorder_sweep_uses_one_realisation():
    state = sweep_state(**{"sweep.steps": 2, "disorder.type": "onsite",
                           "disorder.strength": 0.05, "prob_edge.end": 0})
    at = app(**state)
    button(at, "run.prob_edge").click().run()
    assert not at.exception, at.exception
    frames, _ = at.session_state["result.prob_edge"]
    assert len(frames) == 2


def test_hidden_values_survive_being_hidden():
    at = app(**{"hamiltonian.fault": True, "hamiltonian.bernal_layer": 2})
    at.checkbox(key="hamiltonian.fault").uncheck().run()
    at.checkbox(key="hamiltonian.fault").check().run()
    assert not at.exception, at.exception
    assert at.number_input(key="hamiltonian.bernal_layer").value == 2


def test_single_field_value_survives_a_sweep():
    at = app(**{"hamiltonian.bx": 42.0})
    at.session_state["field.mode"] = "sweep"
    at.run()
    at.session_state["field.mode"] = "single"
    at.run()
    assert not at.exception, at.exception
    assert at.number_input(key="hamiltonian.bx").value == 42.0


def test_workers_start_without_running_main(tmp_path, monkeypatch):
    # Stand-in for the Streamlit page: a __main__ whose import leaves a mark.
    import sys
    import types

    marker = tmp_path / "imported"
    script = tmp_path / "page.py"
    script.write_text(f"open({str(marker)!r}, 'w').close()\n")
    fake = types.ModuleType("__main__")
    fake.__file__ = str(script)
    monkeypatch.setitem(sys.modules, "__main__", fake)
    workers = frames.Workers(2)
    try:
        assert len(frames.compute_frames(small_sweep(), "band_structure", workers=workers)) == 3
    finally:
        workers.shutdown()
    assert not workers.broken
    assert not marker.exists()


# --- LDOS tabs ------------------------------------------------------------------

LDOS_SMALL = {
    "ldos_field.steps": 21, "ldos_field.bx_steps": 2, "ldos_field.energy_range": 50.0,
    "ldos_fault.steps": 21, "ldos_fault.energy_range": 50.0,
}


def test_ldos_state_round_trips():
    cfg = build_config(
        {
            "hamiltonian": {"n": 6},
            "ldos_field": {"bx_min": 10.0, "bx_max": 30.0, "bx_steps": 3, "layer": 2},
            "ldos_fault": {"layers": [1, 3], "include_pristine": False, "temperature": 1.5},
        }
    )
    back = model.config_from_state(model.state_from_config(cfg), ["ldos_field", "ldos_fault"])
    assert back.ldos_field == cfg.ldos_field
    assert back.ldos_fault == cfg.ldos_fault


def test_ldos_fault_layers_text_must_be_numbers():
    state = model.state_from_config(model.defaults())
    state["ldos_fault.layers"] = "1, deep"
    with pytest.raises(ConfigError, match="ldos_fault.layers"):
        model.config_from_state(state, ["ldos_fault"])


def test_ldos_field_is_one_frame_even_in_a_sweep(pool):
    cfg = model.config_from_state(
        sweep_state(**{"sweep.steps": 3, **LDOS_SMALL}), ["ldos_field"]
    )
    calls = []
    result = frames.compute_frames(
        cfg, "ldos_field", workers=pool, progress=lambda d, t, text: calls.append(text)
    )
    assert len(result) == 1
    assert any("2 of 2 columns" in text for text in calls)  # columns reported


def test_ldos_fault_sweep_gives_one_map_per_field():
    cfg = model.config_from_state(
        sweep_state(**{"sweep.steps": 2, **LDOS_SMALL, "ldos_fault.layers": "1"}),
        ["ldos_fault"],
    )
    result = frames.compute_frames(cfg, "ldos_fault")
    assert [f.bx for f in result] == [0.0, 40.0]


def test_ldos_layer_clamped_when_stack_shrinks():
    at = app(**{"hamiltonian.n": 8, "ldos_field.layer": 7})
    at.session_state["hamiltonian.n"] = 4
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["ldos_field.layer"] == 3
