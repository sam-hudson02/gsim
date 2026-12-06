"""Tests for config.build: Config to Hamiltonian and field sweep values."""

from pathlib import Path

import numpy as np
import pytest

from gsim import utils
from gsim.config import load_config, make_hamiltonian, parse_config, resolve_bx
from gsim.ham import DisorderType, Hamiltonian

EXAMPLE = Path(__file__).parents[2] / "configs" / "example.toml"


def test_default_config_matches_default_hamiltonian():
    ham = make_hamiltonian(parse_config(""))
    np.testing.assert_allclose(ham.matrix(), Hamiltonian(n=20).matrix())
    assert ham.bernal_fault is False


def test_hamiltonian_fields_are_passed_through():
    cfg = parse_config(
        """
        [hamiltonian]
        n = 6
        q = [1e8, 2e8]
        hop = [3.0, 0.4]
        mag = [30, 5]
        onsite = 0.02
        d = 0.33e-9
        bernal_layer = 2
        extra_hop = true
        mag_dep = false
        """
    )
    ham = make_hamiltonian(cfg)
    expected = Hamiltonian(
        n=6,
        q=np.array([1e8, 2e8]),
        hop=np.array([3.0, 0.4]),
        mag=np.array([30.0, 5.0]),
        onsite=0.02,
        d=0.33e-9,
        bernal_fault=True,
        bernal_layer=2,
        extra_hop=True,
        mag_dep=False,
    )
    np.testing.assert_allclose(ham.matrix(), expected.matrix())
    assert ham.bernal_fault and ham.bernal_layer == 2


@pytest.mark.parametrize(
    "name, expected",
    [
        ("none", DisorderType.NONE),
        ("onsite", DisorderType.ONSITE),
        ("hopping", DisorderType.HOPPING),
        ("both", DisorderType.BOTH),
    ],
)
def test_disorder_type_mapping(name, expected):
    cfg = parse_config(f'[hamiltonian]\nn = 4\n[disorder]\ntype = "{name}"\nstrength = 0.1')
    ham = make_hamiltonian(cfg)
    assert ham.disorder_type == expected
    assert ham.disorder_strength == 0.1


def test_seed_makes_disorder_reproducible():
    text = '[hamiltonian]\nn = 5\n[disorder]\ntype = "both"\nstrength = 0.1\nseed = 3'
    first = make_hamiltonian(parse_config(text))
    second = make_hamiltonian(parse_config(text))
    np.testing.assert_array_equal(first.matrix(), second.matrix())
    other = make_hamiltonian(parse_config(text, ["disorder.seed=4"]))
    assert not np.allclose(first.matrix(), other.matrix())


def test_resolve_bx_without_sweep_uses_hamiltonian_field():
    cfg = parse_config("[hamiltonian]\nn = 4\nmag = [42, 0]")
    assert resolve_bx(cfg, make_hamiltonian(cfg)) == [42.0]


def test_resolve_bx_numbers_and_thresholds():
    cfg = parse_config(
        """
        [hamiltonian]
        n = 10
        bernal_layer = 2
        [sweep]
        bx = [0, 12.5, "soliton_threshold", "zero_energy_threshold",
              "soliton_collision_threshold"]
        """
    )
    ham = make_hamiltonian(cfg)
    values = resolve_bx(cfg, ham)
    assert values[:2] == [0.0, 12.5]
    assert values[2] == pytest.approx(utils.soliton_threshold(ham))
    assert values[3] == pytest.approx(utils.zero_energy_threshold(ham))
    assert values[4] == pytest.approx(utils.soliton_collision_threshold(ham))
    assert all(isinstance(v, float) for v in values)


def test_example_config_loads_and_builds():
    cfg = load_config(EXAMPLE)
    assert cfg.calculations == ["band_structure", "prob_edge"]
    ham = make_hamiltonian(cfg)
    assert ham.n == 20 and ham.bernal_fault and ham.bernal_layer == 7
    assert ham.disorder_type == DisorderType.ONSITE
    assert len(resolve_bx(cfg, ham)) == 14
