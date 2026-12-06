"""Tests for config.loader: reading TOML, type checks, unknown keys, overrides."""

import pytest

from gsim.config import ConfigError, apply_override, load_config, parse_config
from gsim.config.schema import (
    BandStructureConfig,
    Config,
    DisorderConfig,
    DosConfig,
    HamiltonianConfig,
)


def error_message(text: str, overrides=()) -> str:
    with pytest.raises(ConfigError) as info:
        parse_config(text, overrides)
    return str(info.value)


# --- Defaults and basic loading ------------------------------------------


def test_empty_config_gives_defaults():
    cfg = parse_config("")
    assert cfg == Config()
    assert cfg.calculations == []


def test_values_override_defaults():
    cfg = parse_config(
        """
        [hamiltonian]
        n = 12
        mag = [50, 0]
        bernal_layer = 3

        [disorder]
        type = "hopping"
        strength = 0.05
        """
    )
    assert cfg.hamiltonian == HamiltonianConfig(n=12, mag=(50.0, 0.0), bernal_layer=3)
    assert cfg.disorder == DisorderConfig(type="hopping", strength=0.05)


def test_ints_accepted_for_floats_and_converted():
    cfg = parse_config("[hamiltonian]\nmag = [50, 0]\nonsite = 1")
    assert cfg.hamiltonian.mag == (50.0, 0.0)
    assert all(isinstance(v, float) for v in cfg.hamiltonian.mag)
    assert isinstance(cfg.hamiltonian.onsite, float)


def test_empty_calculation_table_enables_it_with_defaults():
    cfg = parse_config("[dos]\n[band_structure]\nsamples = 10")
    assert cfg.dos == DosConfig()
    assert cfg.band_structure == BandStructureConfig(samples=10)
    assert cfg.calculations == ["band_structure", "dos"]


def test_calculations_in_fixed_order():
    cfg = parse_config("[trig_warp]\n[prob_edge]\n[band_structure]")
    assert cfg.calculations == ["band_structure", "prob_edge", "trig_warp"]


def test_sweep_mixes_numbers_and_names():
    cfg = parse_config('[sweep]\nbx = [0, 12.5, "soliton_threshold"]')
    assert cfg.sweep.bx == [0.0, 12.5, "soliton_threshold"]


def test_load_config_from_file(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text("[hamiltonian]\nn = 7\n")
    assert load_config(path).hamiltonian.n == 7
    assert load_config(str(path)).hamiltonian.n == 7


# --- Errors --------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("[hamiltonian]\nn = 'x'", "hamiltonian.n: expected an integer, got str 'x'"),
        ("[hamiltonian]\nn = 2.5", "hamiltonian.n: expected an integer"),
        ("[hamiltonian]\nextra_hop = 1", "hamiltonian.extra_hop: expected a boolean"),
        ("[hamiltonian]\nonsite = true", "hamiltonian.onsite: expected a number"),
        ("[hamiltonian]\nmag = [1]", "hamiltonian.mag: expected a list of 2 values"),
        ("[hamiltonian]\nmag = 5", "hamiltonian.mag: expected a list of 2 values"),
        ("[hamiltonian]\nmag = [1, 'a']", "hamiltonian.mag[1]: expected a number"),
        ("[band_structure]\nband_index = [0, 1.5]", "band_structure.band_index[1]"),
        ("[disorder]\ntype = 'foo'", "disorder.type: expected one of 'none', 'onsite'"),
        ("hamiltonian = 3", "hamiltonian: expected a table, got int 3"),
        ("[sweep]\nbx = [1, true]", "sweep.bx[1]: expected a number or a string"),
    ],
)
def test_type_errors_name_the_key(text, expected):
    assert error_message(text).startswith(expected)


def test_unknown_key_lists_valid_keys():
    message = error_message("[hamiltonian]\nlayers = 3")
    assert message.startswith("hamiltonian.layers: unknown key")
    assert "n, q, hop, mag" in message


def test_unknown_table():
    assert error_message("[bands]").startswith("bands: unknown key")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("[hamiltonian]\nn = 0", "hamiltonian.n: must be at least 1"),
        ("[hamiltonian]\nd = -1e-9", "hamiltonian.d: must be positive"),
        ("[hamiltonian]\nn = 5\nbernal_layer = 4", "hamiltonian.bernal_layer: must be in [0, 3]"),
        ("[disorder]\nstrength = -0.1", "disorder.strength: must be >= 0"),
        ("[dos]\nsteps = 1", "dos.steps: must be at least 2"),
        ("[dos]\nbroadening = 0", "dos.broadening: must be positive"),
        ("[dos]\nmax_q_qc = -1", "dos.max_q_qc: must be positive"),
        ("[band_structure]\nhitrate = 0", "band_structure.hitrate: must be positive"),
        ("[prob_edge]\nstart = 2\nend = 1", "prob_edge.end: must be >= start"),
        ("[output]\ndpi = 0", "output.dpi: must be positive"),
        ("[output]\nformat = 'jpg'", "output.format: expected one of 'png', 'pdf', 'svg'"),
        ("[sweep]\nbx = ['nope']", "sweep.bx[0]: unknown name 'nope'"),
        ("[band_structure]\nband_index = [0, -1]", "band_structure.band_index[1]: must be >= 0"),
        ("[energy_gap]\nmax_disorder_strength = -1", "energy_gap.max_disorder_strength: must be >= 0"),
        ("[evals_comparison]\nmax_disorder_strength = -1", "evals_comparison.max_disorder_strength"),
        ("[hamiltonian]\nn = 4\n[trig_warp]\nband_index = 8", "trig_warp.band_index: must be in [0, 7]"),
        ("[trig_warp]\nband_index = -1", "trig_warp.band_index: must be in"),
        ("[trig_warp]\npoints = 2", "trig_warp.points: must be at least 3"),
    ],
)
def test_value_errors_name_the_key(text, expected):
    assert error_message(text).startswith(expected)


def test_collision_threshold_needs_bernal_layer():
    message = error_message('[sweep]\nbx = ["soliton_collision_threshold"]')
    assert "needs hamiltonian.bernal_layer" in message


def test_collision_threshold_rejects_centre_fault():
    text = '[hamiltonian]\nn = 9\nbernal_layer = 3\n[sweep]\nbx = ["soliton_collision_threshold"]'
    assert "infinite" in error_message(text)


def test_thresholds_need_more_than_one_layer():
    text = '[hamiltonian]\nn = 1\n[sweep]\nbx = ["soliton_threshold"]'
    assert "n >= 2" in error_message(text)


def test_invalid_toml():
    assert error_message("[hamiltonian\nn = 3").startswith("invalid TOML")


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="file not found"):
        load_config(tmp_path / "missing.toml")


def test_invalid_toml_file_names_the_file(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text("n = ")
    with pytest.raises(ConfigError, match="bad.toml: invalid TOML"):
        load_config(path)


# --- Overrides -----------------------------------------------------------


@pytest.mark.parametrize(
    "assignment, key, value",
    [
        ("hamiltonian.n=30", "n", 30),
        ("hamiltonian.onsite=1e-3", "onsite", 0.001),
        ("hamiltonian.extra_hop=true", "extra_hop", True),
        ("hamiltonian.mag=[50, 0]", "mag", [50, 0]),
        ("hamiltonian.n = 30", "n", 30),
    ],
)
def test_override_values_are_parsed_as_toml(assignment, key, value):
    data = {"hamiltonian": {"n": 20}}
    apply_override(data, assignment)
    assert data["hamiltonian"][key] == value


def test_override_bare_word_is_a_string():
    data = {}
    apply_override(data, "disorder.type=onsite")
    assert data == {"disorder": {"type": "onsite"}}


def test_override_quoted_string():
    data = {}
    apply_override(data, 'output.dir="out dir"')
    assert data == {"output": {"dir": "out dir"}}


def test_override_creates_tables_and_enables_calculation():
    cfg = parse_config("", ["dos.r=5"])
    assert cfg.dos == DosConfig(r=5)


def test_override_empty_table_enables_with_defaults():
    cfg = parse_config("", ["band_structure={}"])
    assert cfg.band_structure == BandStructureConfig()


def test_overrides_apply_in_order_and_after_file():
    cfg = parse_config("[hamiltonian]\nn = 10", ["hamiltonian.n=12", "hamiltonian.n=14"])
    assert cfg.hamiltonian.n == 14


def test_overrides_are_validated():
    assert error_message("", ["hamiltonian.n=0"]).startswith("hamiltonian.n: must be")
    assert error_message("", ["hamiltonian.typo=1"]).startswith("hamiltonian.typo: unknown")


@pytest.mark.parametrize("bad", ["hamiltonian.n", "=3", "hamiltonian..n=3", ".n=3"])
def test_malformed_override(bad):
    with pytest.raises(ConfigError, match="override"):
        apply_override({}, bad)


def test_override_through_non_table():
    with pytest.raises(ConfigError, match="hamiltonian.n is not a table"):
        apply_override({"hamiltonian": {"n": 3}}, "hamiltonian.n.x=1")



@pytest.mark.parametrize(
    "text, message",
    [
        ("[hamiltonian]\nn = 4\n[ldos_field]\nlayer = 4", "ldos_field.layer"),
        ("[hamiltonian]\nn = 4\n[ldos_fault]\nlayers = [3]", r"ldos_fault.layers\[0\]"),
        ("[ldos_field]\nbx_min = 5\nbx_max = 5", "ldos_field.bx_max"),
        ("[ldos_fault]\ntemperature = -1", "ldos_fault.temperature"),
        ("[ldos_field]\nbroadening = 0", "ldos_field.broadening"),
    ],
)
def test_ldos_tables_validated(text, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(text)
