"""Tests for config.writer: Config back to TOML."""

import math
import tomllib

import pytest

from gsim.config import dumps, parse_config, to_dict
from gsim.config.schema import (
    Config,
    DisorderConfig,
    DosConfig,
    HamiltonianConfig,
    SweepConfig,
    TrigWarpConfig,
)


def test_default_config_round_trips():
    assert parse_config(dumps(Config())) == Config()


def test_full_config_round_trips():
    cfg = Config(
        hamiltonian=HamiltonianConfig(
            n=12, q=(1e8, -2e8), mag=(50.0, 3.0), d=3.3e-10, bernal_layer=4, extra_hop=True
        ),
        disorder=DisorderConfig(type="both", strength=0.1, seed=7),
        sweep=SweepConfig(bx=[0.0, 25.5, "zero_energy_threshold"]),
        dos=DosConfig(max_q_qc=2.5, r=3),
        trig_warp=TrigWarpConfig(),
    )
    assert parse_config(dumps(cfg)) == cfg


def test_none_values_and_tables_are_left_out():
    data = to_dict(Config())
    assert "bernal_layer" not in data["hamiltonian"]
    assert "seed" not in data["disorder"]
    assert "dos" not in data
    assert list(data) == ["hamiltonian", "disorder", "sweep", "output"]


def test_enabled_table_with_only_none_values_is_kept():
    # [trig_warp] with band_index unset must still appear, or it would turn off.
    text = dumps(Config(trig_warp=TrigWarpConfig()))
    assert "[trig_warp]" in text
    assert parse_config(text).trig_warp == TrigWarpConfig()


def test_output_is_valid_toml_with_tuples_as_lists():
    data = tomllib.loads(dumps(Config()))
    assert data["hamiltonian"]["mag"] == [0.0, 0.0]
    assert data["hamiltonian"]["extra_hop"] is False


def test_strings_are_escaped():
    cfg = parse_config('[output]\ndir = "a \\"quoted\\" path\\\\x"')
    assert parse_config(dumps(cfg)).output.dir == cfg.output.dir


@pytest.mark.parametrize("value", [1e-30, 1.5, 3.46e-10, 1e22, math.inf, -math.inf])
def test_floats_round_trip_exactly(value):
    cfg = Config(hamiltonian=HamiltonianConfig(onsite=value))
    assert parse_config(dumps(cfg)).hamiltonian.onsite == value


def test_nan_is_written():
    cfg = Config(hamiltonian=HamiltonianConfig(onsite=math.nan))
    assert math.isnan(parse_config(dumps(cfg)).hamiltonian.onsite)
